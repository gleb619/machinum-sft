"""Property tests for ``scripts/build-summarize-holdout.py`` — stdlib only, no ``data/`` tree."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build-summarize-holdout.py"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_summarize_holdout", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")
    return path


def chapter_body(chapter: int, filler_words: int) -> str:
    heading = f"# Chapter {chapter}: Title {chapter}"
    filler = " ".join(f"token-{chapter}-{index}" for index in range(filler_words))
    return f"{heading}\n{filler}"


def summary_record(chapter: int, filler_words: int) -> dict:
    user = (
        "Summarize the chapter.\n\n"
        f"<context>\n{chapter_body(chapter, filler_words)}\n</context>\n"
        "Give exactly 10 notes."
    )
    return {
        "messages": [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": "- a note"},
        ]
    }


def template_record() -> dict:
    prompt = (
        "Write exactly 10 notes.\n\n"
        "<context>\nPLACEHOLDER BODY\n</context>\n\n"
        "Write exactly 10 notes, one per line."
    )
    return {"prompt": prompt}


@pytest.fixture
def builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    module = load_builder()
    filler_words = {chapter: 740 + chapter for chapter in module.HELD_OUT_CHAPTERS}
    summaries = write_jsonl(
        tmp_path / "summaries.jsonl",
        [summary_record(chapter, words) for chapter, words in filler_words.items()],
    )
    template = write_jsonl(tmp_path / "summarize.jsonl", [template_record()])
    monkeypatch.setattr(module, "SUMMARIES", summaries)
    monkeypatch.setattr(module, "TEMPLATE_CASES", template)
    return module


def test_case_count_is_eight_chapters_by_three_counts(builder) -> None:
    cases, passages = builder.build_cases()
    assert len(builder.HELD_OUT_CHAPTERS) == 8
    assert len(passages) == 8
    assert len(cases) == 8 * 3
    assert len(cases) == builder.EXPECTED_CASES
    assert {case["chapter"] for case in cases} == set(builder.HELD_OUT_CHAPTERS)
    assert sorted({case["expected_lines"] for case in cases}) == sorted(builder.ITEM_COUNTS)
    assert builder.case_failures(cases) == []


def test_note_budget_is_the_quarter_cap_divided_over_the_notes(builder) -> None:
    cases, _ = builder.build_cases()
    for case in cases:
        expected = round(0.25 * case["body_words"] / case["expected_lines"])
        assert case["note_budget_words"] == expected
    # The N=15 shape the product rejects would exceed what a body-sized reply allows.
    assert min(case["note_budget_words"] for case in cases) > 0


def test_overlap_check_reports_windows_on_a_leaking_corpus(builder, tmp_path: Path) -> None:
    _, passages = builder.build_cases()
    leaking = write_jsonl(
        tmp_path / "leaking.jsonl",
        [{"messages": [{"role": "user", "content": body}]} for _, body in passages.values()],
    )
    leaking_shared = builder.shared_windows(passages, builder.read_user_turns((leaking,)))
    assert sum(leaking_shared.values()) > 0

    clean = write_jsonl(
        tmp_path / "clean.jsonl",
        [{"messages": [{"role": "user", "content": "unrelated text " * 80}]}],
    )
    clean_shared = builder.shared_windows(passages, builder.read_user_turns((clean,)))
    assert sum(clean_shared.values()) == 0


def test_marker_rendering_matches_the_chapter_list(builder) -> None:
    _, passages = builder.build_cases()
    lines = builder.render_markers(passages)
    assert lines[0].strip() == "exclude_context_markers:"
    rendered = [json.loads(line.split("- ", 1)[1]) for line in lines[1:]]
    assert len(rendered) == len(builder.HELD_OUT_CHAPTERS)
    for chapter, marker in zip(sorted(builder.HELD_OUT_CHAPTERS), rendered, strict=True):
        assert marker == passages[chapter][0]
        assert marker.startswith(f"# Chapter {chapter}: ")
    assert builder.marker_failures(passages) == []


def test_report_counts_chapter_8_ids_clean(builder) -> None:
    cases, passages = builder.build_cases()
    assert any(case["chapter"] == 8 and case["expected_lines"] == 8 for case in cases)
    lines = builder.report(cases, passages, [], {})
    clean_line = next(line for line in lines if line.startswith("case ids clean"))
    assert clean_line == (
        f"case ids clean of the item count in {len(cases)}/{len(cases)} case(s)"
    )


def test_body_word_floor_rejects_short_held_out_chapters(builder) -> None:
    _, passages = builder.build_cases()
    assert builder.body_word_failures(passages) == []
    _, body = passages[builder.HELD_OUT_CHAPTERS[0]]
    trimmed = {builder.HELD_OUT_CHAPTERS[0]: ("# Chapter 4: Short", "word " * 100)}
    assert builder.body_word_failures(trimmed) != []
    assert builder.MIN_HELD_OUT_BODY_WORDS == 700
    assert len(body.split()) >= builder.MIN_HELD_OUT_BODY_WORDS


def test_rewritten_config_redirects_output_and_keeps_base_absolute(tmp_path: Path) -> None:
    module = load_builder()
    config = tmp_path / "sub" / "arm.yaml"
    config.parent.mkdir()
    raw = {
        "name": "arm",
        "base_dir": "..",
        "output_dir": "out",
        "quantize": {"output": "out/model-arm.gguf"},
    }
    rewritten = module.rewritten_config(raw, config, tmp_path / "build")
    assert Path(rewritten["base_dir"]).is_absolute()
    assert rewritten["base_dir"] == str(config.parent.parent.resolve())
    assert rewritten["output_dir"] == str(tmp_path / "build")
    assert rewritten["quantize"]["output"] == str(tmp_path / "build" / "model-arm.gguf")

    absolute = dict(raw, base_dir=str(tmp_path))
    assert module.resolve_base_dir(absolute, config) == tmp_path
