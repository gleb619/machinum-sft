"""Tests for `scripts/build-block-cases.py` — the block ruler's shape and determinism."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from msft.evaluate import _check_block_id_coverage

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build-block-cases.py"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_block_cases", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_book(root: Path, chapters: int, paragraphs: int) -> Path:
    book = root / "book2"
    book.mkdir()
    for number in range(1, chapters + 1):
        body = [f"# Chapter {number}"]
        for index in range(paragraphs):
            body.append(f"Paragraph {index} of chapter {number}, one sentence of prose.")
        (book / f"chapter-{number}.en.md").write_text("\n\n".join(body), encoding="utf-8")
    return book


@pytest.mark.parametrize("window", [3, 6])
def test_the_builder_writes_one_case_per_window_with_the_window_s_own_ids(
    tmp_path: Path, window: int
) -> None:
    """A window-6 ruler asks for six ids, and its own system renders six."""
    builder = load_builder()
    builder.BOOK = write_book(tmp_path, builder.CHAPTERS, 16)
    out = tmp_path / f"block{window}.jsonl"
    system = "Render for {{N}}".replace("{{N}}", str(window))
    builder.build(system, window, 50, out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 50
    for row in rows:
        assert row["expected_ids"] == list(range(1, window + 1))
        assert row["system"] == system
        assert row["mode"] == "xml"
        assert row["expect_terms"] is False
        assert row["prompt"].count("<origin>") == window
        assert len(set(row["case"] for row in rows)) == 50


def test_a_block_six_case_passes_the_gate_on_a_block_six_reply(tmp_path: Path) -> None:
    """The ruler is usable: a well-formed six-entry reply covers its ids."""
    builder = load_builder()
    builder.BOOK = write_book(tmp_path, builder.CHAPTERS, 16)
    out = tmp_path / "block6.jsonl"
    builder.build("sys", 6, 50, out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    reply = "\n".join(
        f"<result><id>{index}</id><translated>Строка {index}.</translated></result>"
        for index in range(1, 7)
    )
    for row in rows:
        ok, detail = _check_block_id_coverage(reply, row["expected_ids"])
        assert ok, detail


def test_two_runs_of_the_builder_write_the_same_bytes(tmp_path: Path) -> None:
    """Determinism: the same book and window give the same sha256 twice."""
    builder = load_builder()
    builder.BOOK = write_book(tmp_path, builder.CHAPTERS, 16)
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    builder.build("sys", 6, 50, first)
    builder.build("sys", 6, 50, second)
    assert first.read_bytes() == second.read_bytes()


def test_the_window_starts_stay_inside_the_chapter() -> None:
    """Every start leaves room for the whole window, for both rulers' sizes."""
    builder = load_builder()
    for window in (3, 6):
        for count in (13, 16):
            starts = builder.starts_for(count, True, window)
            assert len(set(starts)) == len(starts)
            assert all(start >= 0 and start + window <= count for start in starts)
