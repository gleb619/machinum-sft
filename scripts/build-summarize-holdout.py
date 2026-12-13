"""Build the T592 held-out summarize ruler: six held-out chapters at three item counts.

The ruler grades ``item_count`` and ``summary_ratio``. No gold summary exists for the held-out
prose: the model never trained on these chapters, and the teacher bullet list that sits beside
each chapter in ``data/slices/w7/v7/summaries.jsonl`` is not a reference for a different N.
Every case therefore carries ``reference: ""``, and ``msft eval`` reads only ``task``,
``prompt_logged``, ``expected_lines`` and ``body_words``, which for a summarize case are the
requested bullet count and the word count of the embedded chapter body.

The item counts are 6, 8 and 10: the product's ``writeSummaries`` rejects a summary over 25 % of
the chapter body, and these chapters carry 748-905 body words, so a 20-words-per-note reply fits
only at 6-10 (kanban T611). The N=15 arm graded a configuration the product rejects.

Provenance of the prompt: the teacher prompt is copied byte for byte from
``data/slices/w4/cases/summarize.jsonl`` with each literal ``exactly 10`` replaced by
``exactly <N>``. The passage is the ``<context>`` body of the chapter, verbatim, taken from the
``user`` turn of ``data/slices/w7/v7/summaries.jsonl`` (21 chapter windows, six repeats each).

Case ids carry the chapter and a letter for the item count and never the count itself.

Usage: .venv/bin/python scripts/build-summarize-holdout.py [--out PATH]

The script asserts, and exits non-zero unless all hold:

1. 18 cases, three distinct item counts, every ``expected_lines`` equal to the count its prompt asks
   for.
2. The count appears in the prompt and never in the case id outside the chapter token (chapter 8
   carries the digits of an N=8 arm, so the comparison removes ``ch08`` first).
3. Zero overlap: no case passage shares a 200-character window with any user turn of the held-out
   build (``out/w9/dataset/train.jsonl`` plus ``out/w9/dataset/val.jsonl``).
4. Positive control: the same check against ``out/w8/dataset/train.jsonl``, the build without the
   chapter holdout, reports a non-zero overlap count, so check 3 is known to be live.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

CASES_OUT = Path("docs/eval/summarize-holdout.jsonl")
TEMPLATE_CASES = Path("data/slices/w4/cases/summarize.jsonl")
SUMMARIES = Path("data/slices/w7/v7/summaries.jsonl")
HELD_OUT_CHAPTERS = (4, 8, 12, 16, 19, 21)
ITEM_COUNTS = (6, 8, 10)
HELD_OUT_CORPUS = (Path("out/w9/dataset/train.jsonl"), Path("out/w9/dataset/val.jsonl"))
CONTROL_CORPUS = (Path("out/w8/dataset/train.jsonl"),)
TEACHER_ITEM_COUNT = 10
WINDOW = 200
CASE_LETTERS = "abcdefghij"
EXPECTED_CASES = len(HELD_OUT_CHAPTERS) * len(ITEM_COUNTS)
CONTEXT_HEAD = "<context>"
CONTEXT_TAIL = "</context>"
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


def case_id(chapter: int, count: int) -> str:
    letter = CASE_LETTERS[ITEM_COUNTS.index(count)]
    return f"sum-hold-ch{chapter:02d}-{letter}"


def build_cases() -> tuple[list[dict], dict[int, str]]:
    """The 18 cases plus the passage of each held-out chapter, for the overlap checks."""
    prefix, suffix = teacher_template()
    passages = chapter_passages()
    cases = []
    for chapter in sorted(passages):
        heading, body = passages[chapter]
        for count in ITEM_COUNTS:
            cases.append(
                {
                    "case": case_id(chapter, count),
                    "task": "summarize",
                    "prompt": build_prompt(prefix, suffix, body, count),
                    "expected_lines": count,
                    "requested_items": count,
                    "body_words": len(body.split()),
                    "chapter": chapter,
                    "source": f"{SUMMARIES} :: {heading}",
                    "reference": "",
                }
            )
    return cases, {chapter: body for chapter, (_, body) in passages.items()}


def numeric_tokens(text: str) -> set[int]:
    """Every number that stands alone in ``text``; ``ch16`` yields 16, never a bare 6."""
    return {int(token) for token in re.findall(r"\d+", text)}


def count_leaks(case_name: str, chapter: int, count: int) -> bool:
    """Whether the item count shows up in a case id outside its chapter token."""
    return count in numeric_tokens(case_name.replace(f"ch{chapter:02d}", ""))


def user_turns(paths: tuple[Path, ...]) -> list[str]:
    turns = []
    for path in paths:
        for record in read_jsonl(path):
            turns.extend(m["content"] for m in record["messages"] if m["role"] == "user")
    return turns


def shared_windows(passages: dict[int, str], turns: list[str]) -> dict[int, int]:
    """Per chapter, how many of its 200-character windows appear in some user turn."""
    haystack = ("\x00" * WINDOW).join(turns)
    shared = {}
    for chapter, body in passages.items():
        windows = {body[i : i + WINDOW] for i in range(len(body) - WINDOW + 1)}
        shared[chapter] = sum(1 for window in windows if window in haystack)
    return shared


def passage_failures(cases: list[dict], bodies: dict[int, str]) -> list[str]:
    """Every prompt must carry its chapter's ``<context>`` body unchanged."""
    failures = []
    for case in cases:
        _, _, rest = case["prompt"].partition(CONTEXT_HEAD + "\n")
        passage, _, _ = rest.rpartition("\n" + CONTEXT_TAIL)
        if passage != bodies[case["chapter"]]:
            failures.append(f"{case['case']}: passage is not the chapter body verbatim")
        if case["body_words"] != len(bodies[case["chapter"]].split()):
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
    names = [case["case"] for case in cases]
    if len(set(names)) != len(names):
        failures.append(f"case ids repeat: {names}")
    return failures


def report(
    cases: list[dict],
    held_out: tuple[list[str], dict[int, int]],
    control: tuple[list[str], dict[int, int]],
) -> list[str]:
    counts = sorted({case["expected_lines"] for case in cases})
    matched = sum(
        1
        for case in cases
        if {int(value) for value in COUNT_RE.findall(case["prompt"])} == {case["expected_lines"]}
    )
    clean = sum(1 for case in cases if case["expected_lines"] not in numeric_tokens(case["case"]))
    held_out_turns, held_out_shared = held_out
    control_turns, control_shared = control
    lines = [
        f"cases {len(cases)} (expected {EXPECTED_CASES})",
        f"distinct item counts {counts}",
        f"expected_lines matches prompt count in {matched}/{len(cases)} case(s)",
        f"case ids clean of the item count in {clean}/{len(cases)} case(s)",
        "held-out overlap: "
        f"{len(held_out_turns)} user turn(s) compared, "
        f"{sum(held_out_shared.values())} shared 200-char window(s)",
        "positive control overlap: "
        f"{len(control_turns)} user turn(s) compared, "
        f"{sum(control_shared.values())} shared 200-char window(s)",
    ]
    for chapter, count in sorted(held_out_shared.items()):
        lines.append(f"  chapter {chapter}: {count} shared window(s)")
    for chapter, count in sorted(control_shared.items()):
        lines.append(f"  control chapter {chapter}: {count} shared window(s)")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the held-out summarize ruler.")
    parser.add_argument("--out", type=Path, default=CASES_OUT)
    args = parser.parse_args(argv)

    cases, bodies = build_cases()
    held_out_turns = user_turns(HELD_OUT_CORPUS)
    control_turns = user_turns(CONTROL_CORPUS)
    held_out = (held_out_turns, shared_windows(bodies, held_out_turns))
    control = (control_turns, shared_windows(bodies, control_turns))

    failures = case_failures(cases) + passage_failures(cases, bodies)
    if len(cases) != EXPECTED_CASES:
        failures.append(f"{len(cases)} case(s) built, expected {EXPECTED_CASES}")
    if len({case["expected_lines"] for case in cases}) != len(ITEM_COUNTS):
        failures.append(f"item counts are not {ITEM_COUNTS}")
    held_out_overlap = sum(held_out[1].values())
    if held_out_overlap:
        failures.append(f"{held_out_overlap} window(s) shared with the held-out build")
    if sum(control[1].values()) == 0:
        failures.append("positive control reports 0 shared windows; the overlap check is dead")

    write_jsonl(args.out, cases)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    for line in report(cases, held_out, control):
        print(line)
    print(f"wrote {args.out} sha256={digest}")
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
