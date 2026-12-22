"""Protocol gates for logged model replies: pure text checks, no LLM call.

The shapes being checked come from the pipeline prompts (`llm.format.xml.md`,
`llm.format.properties.md`, `llm.format.plain.md`, `translate.system.md`):
one output unit per input line, `<result><id>N</id>...` blocks or `N=text` pairs with
contiguous 1-based ids, and an optional trailing `<terms>[...]</terms>` JSON array. A summary
is a bullet list, and its note count is checked against the reference's item count
(``item_count``) and its length against 25 % of the chapter body (``summary_ratio``).

Which checks apply is a property of the case's ``task``, not of the reply: the translation
contract above is scored only for ``translate`` (and for a missing or unknown task, which keeps
the old behaviour); ``summarize``/``ner``/``proofread``/``typofix`` are scored on the checks
``protocols.TASK_GATES`` lists for them. A check that does not apply reports ``None`` and
cannot fail a case.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import MsftError
from .metrics import script_leaks
from .protocols import gates_for, task_label

GATES = (
    "no_chatter",
    "script_purity",
    "xml_shape",
    "properties_shape",
    "line_parity",
    "block_id_coverage",
    "second_line_content",
    "item_count",
    "summary_ratio",
    "terms_block",
)

#: R6 in the pipeline's `writeSummaries`: a chapter summary may not exceed this body fraction.
SUMMARY_RATIO_CAP = 0.25

#: Outcome of one check: ``None`` means "not applicable to this case".
Outcome = tuple[bool | None, str]

_RESULT_RE = re.compile(r"<result\b[^>]*>(.*?)</result>", re.S)
_ID_RE = re.compile(r"<id>\s*(\d+)\s*</id>")
_TRANSLATED_RE = re.compile(r"<translated>(.*?)(?:</[a-z][\w-]*>|$)", re.S | re.I)
_TERMS_RE = re.compile(r"<terms>\s*(.*?)\s*</terms>", re.S)
# The product's `cleanTranslation` strips reasoning and report markup before counting lines.
_THINK_TERMINATED_RE = re.compile(r"<think[\s\S]*?</think>", re.I)
_THINK_PREFIX_RE = re.compile(r"^\s*[\s\S]*?</think>(?=\s*\S)", re.I)
_THINK_TRAILING_RE = re.compile(r"\s*</think>\s*$", re.I)
_THINK_UNTERMINATED_RE = re.compile(r"<think[\s\S]*$", re.I)
_TERMS_UNTERMINATED_RE = re.compile(r"<terms>\s*[\[{][\s\S]*$", re.I)
_TERMS_LINE_RE = re.compile(r"^\s*<terms>[\s\S]*$", re.I | re.M)
# `<term id="t1">Grog</term>` keeps its inner text, as the product's `stripTerms` does.
_TERM_TAG_RE = re.compile(r'<term id="[^"]*">([\s\S]*?)</term>')
_PROPERTIES_RE = re.compile(r"^\s*(\d+)\s*=(.*)$")
#: One markdown list item, the three markers `metrics._BULLET_RE` accepts (`- `, `* `, `1. `).
_ITEM_RE = re.compile(r"^(?:[-*]\s+|\d{1,3}\.\s+)")
_ITEM_MARKER_RE = re.compile(r"^\s*(?:[-*]\s+|\d{1,3}\.\s+)")
_FENCE_RE = re.compile(r"```|~~~")
_META_RE = re.compile(
    r"переводится как|список терминов|на русский язык|было переведено|не в словаре"
    r"|в оригинале|примечани|terms",
    re.I,
)
_CHATTER_RE = re.compile(
    r"^(?:sure|certainly|of course|here(?:'s| is| are)|below is"
    r"|thinking process|think\b|analy[sz]e the request|the user wants|let me "
    r"|вот |конечно|перевод:|хорошо,)",
    re.I,
)
# A reasoning transcript can appear anywhere, not only as the first line.
_THINK_BLOCK_RE = re.compile(r"(?:^|\n)\s*(?:thinking process\b|think\s*:)", re.I)
#: `translated` is the field the product's xml output contract asks for, so a real block reply
#: carries it; `translation` is the older name and stays accepted for the recorded arms.
_XML_TERMS = ("text", "origin", "translation", "translated", "proofread")


@dataclass
class GateResult:
    """One protocol gate: did every applicable case pass, and at what rate."""

    gate: str
    passed: bool
    detail: str
    value: float | None = None


def _detect_mode(prompt: str, reply: str) -> str:
    """Pick the prompt's output mode from the logged prompt, falling back to the reply shape."""
    low = prompt.lower()
    if "xml mode" in low:
        return "xml"
    if "properties mode" in low:
        return "properties"
    if "plain mode" in low:
        return "plain"
    if "<result" in reply:
        return "xml"
    if any(_PROPERTIES_RE.match(line) for line in reply.splitlines() if line.strip()):
        return "properties"
    return "plain"


def _clean_reply(reply: str) -> str:
    """Strip reasoning blocks and report markup exactly as the product's `cleanTranslation` does.

    Mirrors `machinum-pipeline/.../normalization/translation-prompt.ts:349-367`: terminated and
    unterminated ``<terms>`` blocks are metadata, an unterminated one swallowing the rest of the
    reply, and ``<term id="..">..</term>`` keeps its inner text (`stripTerms`).
    """
    cleaned = _THINK_TERMINATED_RE.sub("", reply)
    cleaned = _THINK_PREFIX_RE.sub("", cleaned)
    cleaned = _THINK_TRAILING_RE.sub("", cleaned)
    cleaned = _THINK_UNTERMINATED_RE.sub("", cleaned)
    cleaned = _TERMS_RE.sub("", cleaned)
    cleaned = _TERMS_UNTERMINATED_RE.sub("", cleaned)
    cleaned = _TERMS_LINE_RE.sub("", cleaned)
    return _TERM_TAG_RE.sub(r"\1", cleaned)


def _split_terms(reply: str) -> tuple[str, list[str]]:
    """Return the cleaned reply plus the raw `<terms>` block bodies for `_check_terms`."""
    return _clean_reply(reply), _TERMS_RE.findall(reply)


def _first_content_line(reply: str, mode: str) -> tuple[int, str]:
    """Index and text of the first line that looks like the mode's expected first token."""
    lines = reply.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if mode == "xml" and stripped.startswith("<"):
            return idx, stripped
        if mode == "properties" and _PROPERTIES_RE.match(stripped):
            return idx, stripped
        if mode == "plain":
            return idx, stripped
    return -1, ""


def _check_no_chatter(reply: str, mode: str) -> Outcome:
    """Fail on empty replies, code fences, chatty openers, think blocks and preamble text."""
    if not reply.strip():
        return False, "reply is empty"
    match = _FENCE_RE.search(reply)
    if match:
        return False, f"reply contains a code fence at offset {match.start()}"
    think = _THINK_BLOCK_RE.search(reply)
    if think:
        excerpt = reply[think.start() : think.start() + 60]
        return False, f"reasoning transcript at offset {think.start()}: {excerpt!r}"
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    if lines and _CHATTER_RE.match(lines[0]):
        return False, f"chatty opener: {lines[0][:60]!r}"
    idx, token = _first_content_line(reply, mode)
    if idx < 0:
        return False, "no output line found"
    head = [line.strip() for line in reply.splitlines()[:idx] if line.strip()]
    if head:
        return False, f"{len(head)} preamble line(s) before {token[:40]!r}"
    return True, "no fences, no opener, no preamble"


def _check_script_purity(reply: str) -> Outcome:
    """Fail a reply carrying a CJK, replacement or control character; every case is judged."""
    audit = script_leaks(reply)
    if audit.first is None:
        return True, "no non-Russian script characters"
    hit = audit.first
    detail = (
        f"{hit.kind} x{audit.counts[hit.kind]} (total {audit.total}) "
        f"at offset {hit.index}: {hit.context!r}"
    )
    return False, detail


def _check_xml_shape(reply: str, mode: str) -> Outcome:
    """Check `<result>` blocks: ids contiguous from 1, no duplicates, content child present."""
    stripped, _ = _split_terms(reply)
    blocks = _RESULT_RE.findall(stripped)
    if not blocks:
        if mode == "xml":
            return False, "no <result> blocks in the reply"
        return None, "not an xml case"
    ids: list[int] = []
    for pos, body in enumerate(blocks, 1):
        id_match = _ID_RE.search(body)
        if not id_match:
            return False, f"result block #{pos} has no <id>"
        ids.append(int(id_match.group(1)))
        if not any(f"<{field}>" in body for field in _XML_TERMS):
            return False, (
                f"result block #{pos} has no content child "
                f"({'|'.join(_XML_TERMS)})"
            )
    dupes = sorted({value for value in ids if ids.count(value) > 1})
    if dupes:
        return False, f"duplicate id(s): {dupes}"
    expected = list(range(1, len(ids) + 1))
    if ids != expected:
        return False, f"ids {ids[:10]} are not contiguous 1..{len(ids)}"
    return True, f"{len(ids)} result block(s) with ids 1..{len(ids)}"


def _check_properties_shape(reply: str, mode: str) -> Outcome:
    """Check `N=text` lines: every non-empty line parses and ids run 1..N in order."""
    if mode != "properties":
        return None, "not a properties case"
    stripped, _ = _split_terms(reply)
    ids: list[int] = []
    for line in stripped.splitlines():
        if not line.strip():
            continue
        match = _PROPERTIES_RE.match(line)
        if not match:
            return False, f"line is not of the form N=text: {line.strip()[:60]!r}"
        ids.append(int(match.group(1)))
    if not ids:
        return False, "no N=text lines in the reply"
    expected = list(range(1, len(ids) + 1))
    if ids != expected:
        return False, f"ids {ids[:10]} are not contiguous 1..{len(ids)}"
    return True, f"{len(ids)} N=text line(s)"


def _check_line_parity(reply: str, expected: Any) -> Outcome:
    """Compare the number of non-empty output lines with the expected count."""
    if expected is None:
        return None, "expected_lines not set"
    if isinstance(expected, bool) or not isinstance(expected, int):
        return False, f"expected_lines is not an integer: {expected!r}"
    want = expected
    stripped, _ = _split_terms(reply)
    got = len([line for line in stripped.splitlines() if line.strip()])
    if got != want:
        return False, f"expected {want} line(s), got {got}"
    return True, f"{got} line(s)"


def _check_block_id_coverage(reply: str, expected_ids: Any) -> Outcome:
    """Check a block reply covers exactly its expected ids, each with one intact translation.

    The product pays for a reply that misses, duplicates, renumbers or fuses an ``<id>`` entry
    as ``fallbackLines`` and one extra request per line, so this gate scores that shape directly.
    """
    if expected_ids is None:
        return None, "expected_ids not set"
    if (
        not isinstance(expected_ids, list)
        or not expected_ids
        or any(isinstance(value, bool) or not isinstance(value, int) for value in expected_ids)
    ):
        return False, f"expected_ids is not a non-empty list of ints: {expected_ids!r}"
    stripped, _ = _split_terms(reply)
    blocks = _RESULT_RE.findall(stripped)
    bodies: dict[int, str] = {}
    seen: list[int] = []
    for pos, body in enumerate(blocks, 1):
        id_match = _ID_RE.search(body)
        if not id_match:
            return False, f"result block #{pos} has no <id>"
        value = int(id_match.group(1))
        if value not in expected_ids:
            return False, f"id {value} is outside expected_ids {expected_ids}"
        seen.append(value)
        bodies.setdefault(value, body)
    for want in expected_ids:
        count = seen.count(want)
        if count == 0:
            return False, f"id {want} missing"
        if count > 1:
            return False, f"id {want} appears {count} times"
    for want in expected_ids:
        translated = _TRANSLATED_RE.search(bodies[want])
        if not translated:
            return False, f"id {want} has no <translated>"
        value = translated.group(1).strip()
        if not value:
            return False, f"id {want} has an empty <translated>"
        if "\n" in value:
            spans = value.count("\n") + 1
            return False, f"id {want} <translated> spans {spans} lines"
    return True, f"{len(expected_ids)}/{len(expected_ids)} id(s) covered"


def _cyrillic_share(text: str) -> float:
    """Fraction of the text's letters that are Cyrillic."""
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    cyrillic = sum("Ѐ" <= char <= "ӿ" for char in letters)
    return cyrillic / len(letters)


def _check_second_line_content(reply: str, source: Any) -> Outcome:
    """Judge the second line as prose against the source's second paragraph.

    A decode grammar that forces two lines reaches line parity with a duplicate, a
    meta-commentary or a fragment; the line count alone cannot tell those from a translation.
    """
    if not isinstance(source, str) or not source.strip():
        return None, "source not set"
    paragraphs = [line.strip() for line in source.splitlines() if line.strip()]
    if len(paragraphs) < 2:
        return None, "source has fewer than 2 paragraphs"
    stripped, _ = _split_terms(reply)
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) < 2:
        return False, f"{len(lines)} rendered line(s) for a 2-paragraph source"
    first, second, target = lines[0], lines[1], paragraphs[1]
    similarity = difflib.SequenceMatcher(None, first, second).ratio()
    ratio = len(second) / max(len(target), 1)
    share = _cyrillic_share(second)
    reasons: list[str] = []
    if similarity >= 0.9:
        reasons.append("second line repeats the first")
    if not 0.5 <= ratio <= 1.8:
        reasons.append("second line is a fragment or a paragraph of its own")
    if share < 0.5:
        reasons.append("second line is not Russian")
    if _META_RE.search(second):
        reasons.append("second line is meta commentary")
    detail = f"{ratio:.2f} of the source paragraph, similarity {similarity:.2f}"
    if reasons:
        return False, "; ".join([*reasons, detail])
    return True, detail


def _without_code_fence(text: str) -> str:
    """Drop a surrounding ``` fence, the shape both summary reply formats may arrive in."""
    lines = text.strip().splitlines()
    fenced = len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```"
    return "\n".join(lines[1:-1]) if fenced else text.strip()


def _json_note_count(reply: str) -> int | None:
    """Count the notes of a `{"notes": [...]}` reply, or None when the reply is another shape."""
    try:
        parsed = json.loads(_without_code_fence(reply))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    notes = parsed.get("notes")
    if not isinstance(notes, list):
        return None
    return len(notes)


def _check_item_count(reply: str, expected: Any) -> Outcome:
    """Count a summarize reply's list items against the expected note count.

    The summarize prompt asks for exactly N notes and the reference is N bullet lines, so
    ``expected_lines`` is the note count for this task. Neither ``line_parity`` (not scored
    for summarize) nor ``no_chatter`` sees a list of the right shape that is twice as long:
    W6's ``w4-summarize-val-1`` answered 19 items for "exactly 10" and still passed.

    The guarded json route answers ``{"notes": [...]}`` instead of bullets, so a reply of that
    shape is counted by its array length; every other reply keeps the bullet count.
    """
    if expected is None:
        return None, "expected_lines not set"
    if isinstance(expected, bool) or not isinstance(expected, int):
        return False, f"expected_lines is not an integer: {expected!r}"
    want = expected
    stripped, _ = _split_terms(reply)
    counted = _json_note_count(stripped)
    if counted is None:
        counted = len([line for line in stripped.splitlines() if _ITEM_RE.match(line.strip())])
    if counted != want:
        return False, f"expected {want} item(s), got {counted}"
    return True, f"{counted} item(s)"


def _summary_words(reply: str) -> int:
    """The prose words of a summary reply: list markers and JSON syntax are not words.

    The product strips the leading `- ` before it counts (`writeSummaries`, R6), so counting
    markers here marked a reply over the cap that the product accepts.
    """
    stripped, _ = _split_terms(reply)
    try:
        parsed = json.loads(_without_code_fence(stripped))
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("notes"), list):
        notes = [str(note) for note in parsed["notes"] if isinstance(note, str)]
        return sum(len(note.split()) for note in notes)
    text = _clean_reply(reply)
    return sum(
        len(_ITEM_MARKER_RE.sub("", line).split()) for line in text.splitlines() if line.strip()
    )


def _check_summary_ratio(reply: str, body_words: Any) -> Outcome:
    """Fail a summary whose word count exceeds 25 % of the chapter body's word count.

    The pipeline's `writeSummaries` rejects the whole chapter on this cap, so a ruler that
    counts items only grades a configuration the product will not ship (kanban T611).
    """
    if not isinstance(body_words, int) or isinstance(body_words, bool) or body_words <= 0:
        return None, "body_words not set"
    ratio = _summary_words(reply) / body_words
    detail = f"{ratio:.3f} of body (cap {SUMMARY_RATIO_CAP})"
    return ratio <= SUMMARY_RATIO_CAP, detail


def _check_terms(reply: str) -> Outcome:
    """Check for exactly one `<terms>` block whose body is a JSON array of term objects."""
    bodies = _TERMS_RE.findall(reply)
    if len(bodies) > 1:
        return False, f"{len(bodies)} <terms> blocks; expected at most one"
    if not bodies:
        if "<terms>" in reply:
            return False, "unterminated <terms> block"
        return False, "no <terms> block; write <terms>[]</terms> when nothing to report"
    body = bodies[0].strip()
    if not body:
        return False, "empty <terms> block; write <terms>[]</terms> when nothing to report"
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        return False, f"<terms> is not valid JSON: {exc}"
    if not isinstance(data, list):
        return False, f"<terms> must be a JSON array, got {type(data).__name__}"
    for pos, item in enumerate(data, 1):
        if not isinstance(item, dict):
            return False, f"<terms> entry #{pos} is not an object"
        term = item.get("term")
        if not isinstance(term, str) or not term.strip():
            return False, f"<terms> entry #{pos} has no non-empty 'term' string"
    return True, f"<terms> array with {len(data)} entr{'y' if len(data) == 1 else 'ies'}"


def _check_terms_applicable(reply: str, expect_terms: Any) -> Outcome:
    """Grade `<terms>` only when the case's prompt asked for one.

    The product's block-mode render carries no `<terms>` slot, so a block case that omits the
    report is compliant; demanding it would score the prompt, not the reply.
    """
    if expect_terms is False:
        return None, "case declares expect_terms: false"
    return _check_terms(reply)


def _mask(outcomes: dict[str, Outcome], task: str) -> dict[str, Outcome]:
    """Blank the checks the case's task is not scored on, so they cannot fail it."""
    scored = gates_for(task)
    return {
        gate: outcome if gate in scored else (None, f"not a {task} gate")
        for gate, outcome in outcomes.items()
    }


def _evaluate_case(record: dict[str, Any], index: int) -> tuple[str, dict[str, Outcome]]:
    """Run every applicable check on one record, never raising."""
    name = str(record.get("case") or f"case {index}")
    task = task_label(record.get("task"))
    if "_error" in record:
        message = str(record["_error"])
        return name, _mask({gate: (False, message) for gate in GATES}, task)
    reply = record.get("reply")
    if not isinstance(reply, str):
        return name, _mask(
            {gate: (False, "'reply' is missing or not a string") for gate in GATES}, task
        )
    prompt = record.get("prompt_logged")
    if not isinstance(prompt, str):
        prompt = ""
    try:
        record_mode = record.get("mode")
        if record_mode in ("plain", "xml", "properties"):
            mode = record_mode
        else:
            mode = _detect_mode(prompt, reply)
        outcomes: dict[str, Outcome] = {
            "no_chatter": _check_no_chatter(reply, mode),
            "script_purity": _check_script_purity(reply),
            "xml_shape": _check_xml_shape(reply, mode),
            "properties_shape": _check_properties_shape(reply, mode),
            "line_parity": _check_line_parity(reply, record.get("expected_lines")),
            "block_id_coverage": _check_block_id_coverage(reply, record.get("expected_ids")),
            "second_line_content": _check_second_line_content(reply, record.get("source")),
            "item_count": _check_item_count(reply, record.get("expected_lines")),
            "summary_ratio": _check_summary_ratio(reply, record.get("body_words")),
            "terms_block": _check_terms_applicable(reply, record.get("expect_terms")),
        }
    except Exception as exc:  # a malformed case must become a failed gate, not a traceback
        message = f"{type(exc).__name__}: {exc}"
        return name, _mask({gate: (False, message) for gate in GATES}, task)
    return name, _mask(outcomes, task)


def _load_cases(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into records; a bad line becomes a record that fails every gate."""
    cases: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            cases.append({"case": f"line {lineno}", "_error": f"invalid JSON: {exc}"})
            continue
        if not isinstance(record, dict):
            cases.append(
                {
                    "case": f"line {lineno}",
                    "_error": f"expected a JSON object, got {type(record).__name__}",
                }
            )
            continue
        cases.append(record)
    return cases


def _summarise(name: str, rows: list[tuple[str, bool, str]]) -> GateResult:
    """Collapse per-case outcomes into one gate result with the pass fraction as its value."""
    applicable = [(case, ok, detail) for case, ok, detail in rows if ok is not None]
    if not applicable:
        return GateResult(gate=name, passed=True, detail="not applicable in any case", value=None)
    failures = [(case, detail) for case, ok, detail in applicable if not ok]
    fraction = (len(applicable) - len(failures)) / len(applicable)
    if len(applicable) == 1:
        case, ok, detail = applicable[0]
        return GateResult(
            gate=name,
            passed=bool(ok),
            detail=f"{case}: {detail}"[:400],
            value=round(fraction, 4),
        )
    if failures:
        shown = "; ".join(f"{case}: {detail}" for case, detail in failures[:3])
        more = f" (+{len(failures) - 3} more)" if len(failures) > 3 else ""
        detail = f"{len(failures)}/{len(applicable)} case(s) failed: {shown}{more}"
    else:
        detail = f"{len(applicable)}/{len(applicable)} case(s) passed"
    return GateResult(
        gate=name,
        passed=not failures,
        detail=detail[:400],
        value=round(fraction, 4),
    )


def run_gates(predictions: Path, *, as_json: bool = False) -> list[GateResult]:
    """Check a JSONL of `case`/`prompt_logged`/`reply` records and return one result per gate."""
    path = Path(predictions)
    if not path.exists():
        raise MsftError(f"predictions not found: {path}")
    cases = _load_cases(path)
    rows: dict[str, list[tuple[str, bool, str]]] = {gate: [] for gate in GATES}
    passed_cases = 0
    failed_names: list[str] = []
    for index, record in enumerate(cases, 1):
        name, outcomes = _evaluate_case(record, index)
        applicable = [ok for ok, _ in outcomes.values() if ok is not None]
        if applicable and all(applicable):
            passed_cases += 1
        else:
            failed_names.append(name)
        for gate, (ok, detail) in outcomes.items():
            rows.setdefault(gate, []).append((name, ok, detail))

    results = [_summarise(gate, rows[gate]) for gate in GATES]
    total = len(cases)
    fraction = passed_cases / total if total else 0.0
    if not total:
        detail = f"no prediction cases in {path.name}"
    elif failed_names:
        shown = ", ".join(failed_names[:5])
        more = f" (+{len(failed_names) - 5} more)" if len(failed_names) > 5 else ""
        detail = (
            f"{passed_cases}/{total} case(s) pass every applicable gate; "
            f"failing: {shown}{more}"
        )
    else:
        detail = f"{passed_cases}/{total} case(s) pass every applicable gate"
    results.append(
        GateResult(
            gate="schema_validity",
            passed=bool(total) and passed_cases == total,
            detail=detail,
            value=round(fraction, 4),
        )
    )

    if as_json:
        payload = {
            "predictions": str(path),
            "ok": all(result.passed for result in results),
            "schema_validity": round(fraction, 4),
            "cases": total,
            "gates": [asdict(result) for result in results],
        }
        print(json.dumps(payload, ensure_ascii=False))
    return results
