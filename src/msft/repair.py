"""Deterministic sentence-end split for a reply that merged two source paragraphs.

The decoder sometimes answers a two-paragraph source with one line. The text is whole — the
reply already carries the translation — so the repair is one newline at the sentence end
nearest the source's own paragraph break. Nothing else in the reply changes: the caller keeps
the raw body and the ``<terms>`` tail byte-identical apart from that inserted newline.
"""

from __future__ import annotations

from .evaluate import _clean_reply

_SENTENCE_ENDING = ".!?…"
_MIN_NON_SPACE_PER_SIDE = 20
_TERMS_OPENER = "<terms>"


def _body_region(reply: str) -> str:
    """The raw reply up to the last ``<terms>`` opener."""
    cut = reply.rfind(_TERMS_OPENER)
    return reply if cut < 0 else reply[:cut]


def _source_paragraphs(source: str | None) -> list[str]:
    """Non-empty stripped lines of the source, in order."""
    if not isinstance(source, str):
        return []
    return [line.strip() for line in source.splitlines() if line.strip()]


def _non_empty_line_count(text: str) -> int:
    """Count the lines that carry text."""
    return sum(1 for line in text.splitlines() if line.strip())


def _line_bounds(body: str, index: int) -> tuple[int, int]:
    """Start and end offsets of the line that holds ``index``."""
    start = body.rfind("\n", 0, index) + 1
    end = body.find("\n", index)
    return start, len(body) if end < 0 else end


def _is_boundary(body: str, index: int) -> bool:
    """A sentence end with enough text on both sides of it on the same line."""
    if body[index] not in _SENTENCE_ENDING:
        return False
    if index + 1 >= len(body) or not body[index + 1].isspace():
        return False
    start, end = _line_bounds(body, index)
    before = sum(1 for char in body[start:index] if not char.isspace())
    after = sum(1 for char in body[index + 1 : end] if not char.isspace())
    return before >= _MIN_NON_SPACE_PER_SIDE and after >= _MIN_NON_SPACE_PER_SIDE


def _nearest_boundary(body: str, target: int) -> int | None:
    """Index of the usable sentence end closest to ``target``, earliest on a tie."""
    candidates = [index for index in range(len(body)) if _is_boundary(body, index)]
    if not candidates:
        return None
    return min(candidates, key=lambda index: (abs(index - target), index))


def _with_newline(body: str, index: int) -> str:
    """Replace the whitespace run after ``index`` with one newline."""
    run_end = index + 1
    while run_end < len(body) and body[run_end].isspace():
        run_end += 1
    return body[: index + 1] + "\n" + body[run_end:]


def _non_whitespace(text: str) -> str:
    """The text with every whitespace character removed."""
    return "".join(char for char in text if not char.isspace())


def split_merged_paragraphs(
    reply: str, expected_lines: int | None, source: str | None
) -> tuple[str, str]:
    """Insert one newline at the sentence end nearest the source's paragraph break.

    Returns ``(repaired_reply, note)``; the note is ``split@<offset>`` on a repair and an
    ``unchanged:*`` reason otherwise.
    """
    body = _body_region(reply)
    if _clean_reply(body).strip() != body.strip():
        return reply, "unchanged:body-not-clean"
    if isinstance(expected_lines, bool) or not isinstance(expected_lines, int):
        return reply, "unchanged:no-expected"
    if expected_lines < 2:
        return reply, "unchanged:no-expected"
    paragraphs = _source_paragraphs(source)
    if len(paragraphs) < 2:
        return reply, "unchanged:no-source"
    present = _non_empty_line_count(body)
    if present >= expected_lines:
        return reply, "unchanged:count-matches"
    if present < expected_lines - 1:
        return reply, "unchanged:gap-not-one"
    first_fraction = len(paragraphs[0]) / len("".join(paragraphs))
    target = round(first_fraction * len(body))
    index = _nearest_boundary(body, target)
    if index is None:
        return reply, "unchanged:no-sentence-end"
    repaired_body = _with_newline(body, index)
    assert _non_whitespace(repaired_body) == _non_whitespace(body)
    return repaired_body + reply[len(body) :], f"split@{index + 1}"
