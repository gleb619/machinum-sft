"""Deterministic builder for the block (xml) held-out set: 50 book2 three-paragraph windows.

A paragraph is a blank-line-separated block; blocks starting with '#' are dropped. Each case is
three consecutive paragraphs of one chapter, rendered as the product's xml-mode input and paired
with the block system prompt (every {{N}} replaced by 3). No expected_lines or source: a block
reply is XML, so line parity and second-line content stay not applicable. The render carries no
`<terms>` slot, so each case declares `expect_terms: false` and that gate stays not applicable.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PATH = REPO_ROOT / "docs" / "eval" / "block-system.xml.txt"
OUT = REPO_ROOT / "docs" / "eval" / "block-50.jsonl"
BOOK = Path(
    os.environ.get("MSFT_BOOK2", "/home/boris/WORKSPACE/machinum-sft-loop/books/book2")
)
WINDOW = 3
LONGEST = 8
CHAPTERS = 21
CASES = 50


def chapters() -> list[tuple[int, list[str]]]:
    """The book's chapters sorted by number, each as its list of prose paragraphs."""
    items: list[tuple[int, list[str]]] = []
    for path in BOOK.glob("chapter-*.en.md"):
        number = int(path.name.split("-")[1].split(".")[0])
        blocks = [block.strip() for block in path.read_text(encoding="utf-8").split("\n\n")]
        paragraphs = [block for block in blocks if block and not block.startswith("#")]
        items.append((number, paragraphs))
    return sorted(items, key=lambda item: item[0])


def starts_for(paragraph_count: int, is_longest: bool) -> list[int]:
    """Window starts for one chapter: two, or a third when the chapter is one of the longest."""
    starts = [0, (paragraph_count - WINDOW) // 2]
    if is_longest:
        starts.append(((paragraph_count - WINDOW) * 3) // 4)
    return starts


def render_user_turn(window: list[str]) -> str:
    """The product's xml-mode user turn: a `<context>` of `<result>` blocks, one per paragraph."""
    lines = ["<context>"]
    for position, paragraph in enumerate(window, 1):
        block = f"<result><id>{position}</id><origin>{paragraph}</origin></result>"
        lines.append(block)
    lines.append("</context>")
    return "\n".join(lines)


def main() -> None:
    system = SYSTEM_PATH.read_text(encoding="utf-8").replace("{{N}}", str(WINDOW))
    chapter_list = chapters()
    assert len(chapter_list) == CHAPTERS, len(chapter_list)
    prose_chars = {
        number: sum(len(paragraph) for paragraph in paragraphs)
        for number, paragraphs in chapter_list
    }
    longest = sorted(prose_chars, key=lambda number: (-prose_chars[number], number))[:LONGEST]
    rows = []
    for number, paragraphs in chapter_list:
        starts = starts_for(len(paragraphs), number in longest)
        assert len(set(starts)) == len(starts), (number, starts)
        for k, start in enumerate(starts, 1):
            window = paragraphs[start : start + WINDOW]
            assert len(window) == WINDOW, (number, start)
            user_turn = render_user_turn(window)
            rows.append(
                {
                    "case": f"book2-c{number}-{k}",
                    "task": "translate",
                    "mode": "xml",
                    "prompt": user_turn,
                    "prompt_logged": user_turn,
                    "system": system,
                    "expected_ids": list(range(1, WINDOW + 1)),
                    "expect_terms": False,
                    "tags": ["heldout", "book2", "block"],
                }
            )
    assert len(rows) == CASES, len(rows)
    OUT.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"cases={len(rows)} sha256={digest}")


if __name__ == "__main__":
    main()
