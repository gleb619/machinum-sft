"""Deterministic builder for the block (xml) held-out set: 50 book2 three-paragraph windows.

A paragraph is a blank-line-separated block; blocks starting with '#' are dropped. Each case is
three consecutive paragraphs of one chapter, rendered as the product's xml-mode input and paired
with the block system prompt (every {{N}} replaced by 3). No expected_lines or source: a block
reply is XML, so line parity and second-line content stay not applicable. The render carries no
`<terms>` slot, so each case declares `expect_terms: false` and that gate stays not applicable.

    .venv/bin/python scripts/build-block-cases.py                      # docs/eval/block-50.jsonl
    .venv/bin/python scripts/build-block-cases.py --window 6 \
        --out docs/eval/block6-50.jsonl          # the product's blockLines = 6
"""

from __future__ import annotations

import argparse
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


def starts_for(paragraph_count: int, is_longest: bool, window: int = WINDOW) -> list[int]:
    """Window starts for one chapter: two, or a third when the chapter is one of the longest."""
    starts = [0, (paragraph_count - window) // 2]
    if is_longest:
        starts.append(((paragraph_count - window) * 3) // 4)
    return starts


def render_user_turn(window: list[str]) -> str:
    """The product's xml-mode user turn: a `<context>` of `<result>` blocks, one per paragraph."""
    lines = ["<context>"]
    for position, paragraph in enumerate(window, 1):
        block = f"<result><id>{position}</id><origin>{paragraph}</origin></result>"
        lines.append(block)
    lines.append("</context>")
    return "\n".join(lines)




def build(system: str, window: int, cases: int, out: Path) -> None:
    chapter_list = chapters()
    assert len(chapter_list) == CHAPTERS, len(chapter_list)
    prose_chars = {
        number: sum(len(paragraph) for paragraph in paragraphs)
        for number, paragraphs in chapter_list
    }
    longest = sorted(prose_chars, key=lambda number: (-prose_chars[number], number))[:LONGEST]
    rows = []
    for number, paragraphs in chapter_list:
        starts = starts_for(len(paragraphs), number in longest, window)
        assert len(set(starts)) == len(starts), (number, starts)
        for k, start in enumerate(starts, 1):
            unit = paragraphs[start : start + window]
            assert len(unit) == window, (number, start)
            user_turn = render_user_turn(unit)
            rows.append(
                {
                    "case": f"book2-c{number}-{k}",
                    "task": "translate",
                    "mode": "xml",
                    "prompt": user_turn,
                    "prompt_logged": user_turn,
                    "system": system,
                    "expected_ids": list(range(1, window + 1)),
                    "expect_terms": False,
                    "tags": ["heldout", "book2", "block"],
                }
            )
    assert len(rows) == cases, len(rows)
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"cases={len(rows)} sha256={digest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--cases", type=int, default=CASES)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    system = SYSTEM_PATH.read_text(encoding="utf-8").replace("{{N}}", str(args.window))
    build(system, args.window, args.cases, args.out)


if __name__ == "__main__":
    main()
