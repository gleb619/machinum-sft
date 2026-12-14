"""Build the held-out summarize ruler: eight held-out chapters at three item counts.

The ruler grades ``item_count`` and ``summary_ratio``. No gold summary exists for the held-out
prose: the model never trained on these chapters, and the teacher bullet list that sits beside
each chapter in ``data/slices/w7/v7/summaries.jsonl`` is not a reference for a different N.
Every case therefore carries ``reference: ""``, and ``msft eval`` reads only ``task``,
``prompt_logged``, ``expected_lines`` and ``body_words``, which for a summarize case are the
requested bullet count and the word count of the embedded chapter body.

The item counts are 6, 8 and 10: the product's ``writeSummaries`` rejects a summary over 25 % of
the chapter body, and these chapters carry 748-905 body words, so a 20-words-per-note reply fits
only at 6-10 (kanban T611). The N=15 arm graded a configuration the product rejects. Each case
also carries ``note_budget_words = round(0.25 * body_words / N)`` so a grader can see which
shapes the product rejects without recomputing the cap.

Provenance of the prompt: the teacher prompt is copied byte for byte from
``data/slices/w4/cases/summarize.jsonl`` with each literal ``exactly 10`` replaced by
``exactly <N>``. The passage is the ``<context>`` body of the chapter, verbatim, taken from the
``user`` turn of ``data/slices/w7/v7/summaries.jsonl`` (21 chapter windows, six repeats each).

Case ids carry the chapter and a letter for the item count and never the count itself.

Usage: .venv/bin/python scripts/build-summarize-holdout.py [--out PATH] [--print-markers]
       .venv/bin/python scripts/build-summarize-holdout.py --check-config CONFIG [--check-config …]

The default build asserts, and exits non-zero unless all hold:

1. 24 cases, three distinct item counts, every ``expected_lines`` equal to the count its prompt
   asks for, and every ``note_budget_words`` equal to ``round(0.25 * body_words / N)``.
2. Every held-out chapter carries at least 700 body words.
3. The count appears in the prompt and never in the case id outside the chapter token (chapter 8
   carries the digits of an N=8 arm, so the comparison removes ``ch08`` first).
4. Positive control: the overlap check against ``data/slices/w10``, a slice that leaks the
   held-out chapter bodies, reports a non-zero overlap count, so the check is known to be live.

``--check-config`` rebuilds a config's dataset into a temporary directory and exits non-zero when
any case passage shares a 200-character window with a train or val user turn. ``--print-markers``
prints the ``exclude_context_markers`` lines a config adopts to keep the chapters out of training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

CASES_OUT = Path("docs/eval/summarize-holdout.jsonl")
TEMPLATE_CASES = Path("data/slices/w4/cases/summarize.jsonl")
SUMMARIES = Path("data/slices/w7/v7/summaries.jsonl")
HELD_OUT_CHAPTERS = (4, 8, 11, 12, 16, 17, 19, 21)
ITEM_COUNTS = (6, 8, 10)
POSITIVE_CONTROL_SLICE = Path("data/slices/w10")
TEACHER_ITEM_COUNT = 10
WINDOW = 200
CASE_LETTERS = "abcdefghij"
EXPECTED_CASES = len(HELD_OUT_CHAPTERS) * len(ITEM_COUNTS)
MIN_HELD_OUT_BODY_WORDS = 700
NOTE_BUDGET_RATIO = 0.25
CONTEXT_HEAD = "<context>"
CONTEXT_TAIL = "</context>"
MARKER_KEY_INDENT = "  "
MARKER_ITEM_INDENT = "    "
CHAPTER_RE = re.compile(r"^# Chapter (\d+): .+$")
COUNT_RE = re.compile(r"exactly (\d+)")


def read_jsonl(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(body, encoding="utf-8")


def teacher_template() -> tuple[str, str]:
    """Return the teacher prompt's ``<context>`` prefix and its trailing instruction line."""
    prompts = [row["prompt"] for row in read_jsonl(TEMPLATE_CASES)]
    prefixes = {prompt[: prompt.index(CONTEXT_HEAD)] for prompt in prompts}
    suffixes = {prompt[prompt.rindex(CONTEXT_TAIL) :] for prompt in prompts}
    if len(prefixes) != 1 or len(suffixes) != 1:
        raise SystemExit(f"template cases disagree on the prompt shape: {TEMPLATE_CASES}")
    prefix, suffix = prefixes.pop(), suffixes.pop()
    for part in (prefix, suffix):
        if part.count(f"exactly {TEACHER_ITEM_COUNT}") != 1:
            raise SystemExit(f"template part does not hold exactly one item count: {part[-80:]!r}")
    return prefix, suffix


def chapter_passages() -> dict[int, tuple[str, str]]:
    """The ``<context>`` body of every held-out chapter, keyed by chapter number."""
    passages: dict[int, tuple[str, str]] = {}
    for record in read_jsonl(SUMMARIES):
        user = next(m["content"] for m in record["messages"] if m["role"] == "user")
        body = user.split(CONTEXT_HEAD + "\n", 1)[1].rsplit("\n" + CONTEXT_TAIL, 1)[0]
        heading = body.split("\n", 1)[0]
        match = CHAPTER_RE.match(heading)
        if not match:
            raise SystemExit(f"summary user turn has no chapter heading: {heading[:60]!r}")
        chapter = int(match.group(1))
        if chapter not in HELD_OUT_CHAPTERS:
            continue
        if passages.setdefault(chapter, (heading, body))[1] != body:
            raise SystemExit(f"chapter {chapter} has more than one distinct passage")
    missing = sorted(set(HELD_OUT_CHAPTERS) - set(passages))
    if missing:
        raise SystemExit(f"summaries hold no passage for chapter(s) {missing}")
    return passages


def swap_count(part: str, count: int) -> str:
    """Replace the teacher's ``exactly 10`` with ``exactly <count>``, once per prompt part."""
    return part.replace(f"exactly {TEACHER_ITEM_COUNT}", f"exactly {count}", 1)


def build_prompt(prefix: str, suffix: str, body: str, count: int) -> str:
    return f"{swap_count(prefix, count)}{CONTEXT_HEAD}\n{body}\n{swap_count(suffix, count)}"


def note_budget_words(body_words: int, count: int) -> int:
    """The R6 cap for a reply at ``count`` notes: 25 % of the body, divided over the notes."""
    return round(NOTE_BUDGET_RATIO * body_words / count)


def case_id(chapter: int, count: int) -> str:
    letter = CASE_LETTERS[ITEM_COUNTS.index(count)]
    return f"sum-hold-ch{chapter:02d}-{letter}"


def build_cases() -> tuple[list[dict], dict[int, tuple[str, str]]]:
    """The 24 cases plus ``(heading, body)`` for each held-out chapter."""
    prefix, suffix = teacher_template()
    passages = chapter_passages()
    cases = []
    for chapter in sorted(passages):
        heading, body = passages[chapter]
        body_words = len(body.split())
        for count in ITEM_COUNTS:
            cases.append(
                {
                    "case": case_id(chapter, count),
                    "task": "summarize",
                    "prompt": build_prompt(prefix, suffix, body, count),
                    "expected_lines": count,
                    "requested_items": count,
                    "body_words": body_words,
                    "note_budget_words": note_budget_words(body_words, count),
                    "chapter": chapter,
                    "source": f"{SUMMARIES} :: {heading}",
                    "reference": "",
                }
            )
    return cases, passages


def render_markers(passages: dict[int, tuple[str, str]]) -> list[str]:
    """The ``exclude_context_markers`` YAML lines for the held-out chapters."""
    lines = [f"{MARKER_KEY_INDENT}exclude_context_markers:"]
    for chapter in sorted(passages):
        heading = passages[chapter][0]
        lines.append(f"{MARKER_ITEM_INDENT}- {json.dumps(heading, ensure_ascii=False)}")
    return lines


def marker_failures(passages: dict[int, tuple[str, str]]) -> list[str]:
    """Every held-out chapter must render exactly one distinct heading marker."""
    failures = []
    headings = [heading for heading, _ in passages.values()]
    if len(set(headings)) != len(headings):
        failures.append("held-out chapter headings repeat")
    for chapter, (heading, body) in sorted(passages.items()):
        if heading not in body:
            failures.append(f"chapter {chapter}: heading is not in its own body")
        match = CHAPTER_RE.match(heading)
        if match is None or int(match.group(1)) != chapter:
            failures.append(f"chapter {chapter}: heading does not name the chapter: {heading!r}")
    rendered = render_markers(passages)
    if len(rendered) != len(passages) + 1:
        failures.append("marker list does not carry one line per held-out chapter")
    return failures


def body_word_failures(passages: dict[int, tuple[str, str]]) -> list[str]:
    failures = []
    for chapter, (_, body) in sorted(passages.items()):
        words = len(body.split())
        if words < MIN_HELD_OUT_BODY_WORDS:
            failures.append(
                f"chapter {chapter}: {words} body words, below the {MIN_HELD_OUT_BODY_WORDS} floor"
            )
    return failures


def numeric_tokens(text: str) -> set[int]:
    """Every number that stands alone in ``text``; ``ch16`` yields 16, never a bare 6."""
    return {int(token) for token in re.findall(r"\d+", text)}


def count_leaks(case_name: str, chapter: int, count: int) -> bool:
    """Whether the item count shows up in a case id outside its chapter token."""
    return count in numeric_tokens(case_name.replace(f"ch{chapter:02d}", ""))


def read_user_turns(paths: tuple[Path, ...]) -> list[str]:
    turns: list[str] = []
    for path in paths:
        for record in read_jsonl(path):
            messages = record.get("messages")
            if not isinstance(messages, list):
                continue
            turns.extend(m.get("content") or "" for m in messages if m.get("role") == "user")
    return turns


def shared_windows(passages: dict[int, tuple[str, str]], turns: list[str]) -> dict[int, int]:
    """Per chapter, how many of its 200-character windows appear in some user turn."""
    haystack = ("\x00" * WINDOW).join(turns)
    shared = {}
    for chapter, (_, body) in passages.items():
        windows = {body[i : i + WINDOW] for i in range(len(body) - WINDOW + 1)}
        shared[chapter] = sum(1 for window in windows if window in haystack)
    return shared


def passage_failures(cases: list[dict], passages: dict[int, tuple[str, str]]) -> list[str]:
    """Every prompt must carry its chapter's ``<context>`` body unchanged."""
    failures = []
    for case in cases:
        _, _, rest = case["prompt"].partition(CONTEXT_HEAD + "\n")
        passage, _, _ = rest.rpartition("\n" + CONTEXT_TAIL)
        body = passages[case["chapter"]][1]
        if passage != body:
            failures.append(f"{case['case']}: passage is not the chapter body verbatim")
        if case["body_words"] != len(body.split()):
            failures.append(f"{case['case']}: body_words is not the chapter body's word count")
    return failures


def case_failures(cases: list[dict]) -> list[str]:
    failures = []
    for case in cases:
        name, prompt, count = case["case"], case["prompt"], case["expected_lines"]
        asked = {int(value) for value in COUNT_RE.findall(prompt)}
        if count not in ITEM_COUNTS:
            failures.append(f"{name}: item count {count} is outside {ITEM_COUNTS}")
        if asked != {count}:
            failures.append(f"{name}: prompt asks {sorted(asked)}, expected_lines is {count}")
        if case["requested_items"] != count:
            failures.append(f"{name}: requested_items {case['requested_items']} != {count}")
        stated = COUNT_RE.findall(prompt)
        if len(stated) != 2:
            failures.append(f"{name}: prompt states the item count {len(stated)}x")
        if prompt.count(CONTEXT_HEAD) != 1 or prompt.count(CONTEXT_TAIL) != 1:
            failures.append(f"{name}: prompt does not open and close exactly one <context>")
        if count_leaks(name, case["chapter"], count):
            failures.append(f"{name}: case id leaks the item count {count}")
        if count not in numeric_tokens(prompt):
            failures.append(f"{name}: prompt never states the item count {count}")
        if case["task"] != "summarize" or case["reference"] != "":
            failures.append(f"{name}: task/reference not a reference-free summarize case")
        expected_budget = note_budget_words(case["body_words"], count)
        if case["note_budget_words"] != expected_budget:
            failures.append(
                f"{name}: note_budget_words {case['note_budget_words']} != {expected_budget}"
            )
    names = [case["case"] for case in cases]
    if len(set(names)) != len(names):
        failures.append(f"case ids repeat: {names}")
    return failures


def resolve_base_dir(raw_config: dict, config_path: Path) -> Path:
    """The config's ``base_dir``, made absolute against the config file's own directory."""
    base = Path(str(raw_config.get("base_dir") or "."))
    return base if base.is_absolute() else (config_path.parent / base).resolve()


def rewritten_config(raw_config: dict, config_path: Path, build_dir: Path) -> dict:
    """Absolutise ``base_dir`` and redirect the dataset output into ``build_dir``."""
    config = json.loads(json.dumps(raw_config))
    name = str(config.get("name") or config_path.stem)
    config["base_dir"] = str(resolve_base_dir(raw_config, config_path))
    config["output_dir"] = str(build_dir)
    quantize = dict(config.get("quantize") or {})
    quantize["output"] = str(build_dir / f"model-{name}.gguf")
    config["quantize"] = quantize
    return config


def msft_executable() -> str:
    """The ``msft`` CLI beside the running interpreter, or the one on ``PATH``."""
    candidate = Path(sys.executable).with_name("msft")
    if candidate.exists():
        return str(candidate)
    found = shutil.which("msft")
    if found:
        return found
    raise SystemExit("cannot find the msft executable next to the interpreter or on PATH")


def build_config_dataset(config_path: Path, workdir: Path) -> Path:
    """Run ``msft data build --execute`` for a rewritten copy of ``config_path``; return its dir."""
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise SystemExit(f"{config_path} does not hold a mapping at the top level")
    build_dir = workdir / "build"
    temp_config = workdir / config_path.name
    temp_config.write_text(
        yaml.safe_dump(rewritten_config(raw_config, config_path, build_dir), sort_keys=False),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [msft_executable(), "data", "build", "--config", str(temp_config), "--execute"],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise SystemExit(
            f"msft data build failed for {config_path} (rc={completed.returncode})\n"
            f"{completed.stdout}{completed.stderr}"
        )
    return build_dir / "dataset"


def config_overlap(config_path: Path, passages: dict[int, tuple[str, str]]) -> list[tuple]:
    """Overlap of every held-out passage against a rebuilt config's train and val user turns."""
    workdir = Path(tempfile.mkdtemp(prefix="summarize-holdout-"))
    try:
        dataset = build_config_dataset(config_path, workdir)
        rows = []
        for split in ("train", "val"):
            path = dataset / f"{split}.jsonl"
            turns = read_user_turns((path,)) if path.exists() else []
            rows.append((split, len(turns), shared_windows(passages, turns)))
        return rows
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def check_config_failures(
    config_path: Path, passages: dict[int, tuple[str, str]]
) -> tuple[list[str], list[str]]:
    """Fail when a rebuilt config leaks a passage; return the failures and report lines."""
    rows = config_overlap(config_path, passages)
    total = sum(sum(shared.values()) for _, _, shared in rows)
    failures: list[str] = []
    lines: list[str] = [f"config {config_path}: {total} shared 200-char window(s)"]
    for split, turns, shared in rows:
        lines.append(
            f"  {split}: {turns} user turn(s), {sum(shared.values())} shared window(s)"
        )
        for chapter, count in sorted(shared.items()):
            if count:
                lines.append(f"    chapter {chapter}: {count} shared window(s)")
    if total:
        failures.append(f"{config_path}: {total} window(s) shared with its rebuilt dataset")
    return failures, lines


def report(
    cases: list[dict],
    passages: dict[int, tuple[str, str]],
    control_turns: list[str],
    control_shared: dict[int, int],
) -> list[str]:
    counts = sorted({case["expected_lines"] for case in cases})
    matched = sum(
        1
        for case in cases
        if {int(value) for value in COUNT_RE.findall(case["prompt"])} == {case["expected_lines"]}
    )
    clean = sum(
        1
        for case in cases
        if not count_leaks(case["case"], case["chapter"], case["expected_lines"])
    )
    budgets = sorted({case["note_budget_words"] for case in cases})
    lines = [
        f"cases {len(cases)} (expected {EXPECTED_CASES})",
        f"held-out chapters {sorted(passages)}",
        f"distinct item counts {counts}",
        f"expected_lines matches prompt count in {matched}/{len(cases)} case(s)",
        f"case ids clean of the item count in {clean}/{len(cases)} case(s)",
        f"note_budget_words span {budgets[0]}-{budgets[-1]}",
        "positive control overlap: "
        f"{len(control_turns)} user turn(s) compared, "
        f"{sum(control_shared.values())} shared 200-char window(s)",
    ]
    for chapter, count in sorted(control_shared.items()):
        lines.append(f"  control chapter {chapter}: {count} shared window(s)")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the held-out summarize ruler.")
    parser.add_argument("--out", type=Path, default=CASES_OUT)
    parser.add_argument(
        "--check-config",
        type=Path,
        action="append",
        default=[],
        help="rebuild this config and fail on any 200-char overlap with a case passage "
        "(repeatable)",
    )
    parser.add_argument(
        "--print-markers",
        action="store_true",
        help="print the exclude_context_markers YAML lines for the held-out chapters and exit",
    )
    args = parser.parse_args(argv)

    cases, passages = build_cases()

    if args.print_markers:
        failures = marker_failures(passages)
        for line in render_markers(passages):
            print(line)
        for failure in failures:
            print(f"FAIL {failure}", file=sys.stderr)
        return 1 if failures else 0

    control_turns = read_user_turns(tuple(sorted(POSITIVE_CONTROL_SLICE.glob("*.jsonl"))))
    control_shared = shared_windows(passages, control_turns)

    failures = (
        case_failures(cases)
        + passage_failures(cases, passages)
        + marker_failures(passages)
        + body_word_failures(passages)
    )
    if len(cases) != EXPECTED_CASES:
        failures.append(f"{len(cases)} case(s) built, expected {EXPECTED_CASES}")
    if len({case["expected_lines"] for case in cases}) != len(ITEM_COUNTS):
        failures.append(f"item counts are not {ITEM_COUNTS}")
    if sum(control_shared.values()) == 0:
        failures.append("positive control reports 0 shared windows; the overlap check is dead")

    report_lines = report(cases, passages, control_turns, control_shared)
    for config_path in args.check_config:
        config_failures, config_lines = check_config_failures(config_path, passages)
        failures.extend(config_failures)
        report_lines.extend(config_lines)

    write_jsonl(args.out, cases)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    for line in report_lines:
        print(line)
    for line in render_markers(passages):
        print(line)
    print(f"wrote {args.out} sha256={digest}")
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
