"""Tests for `msft probe`: the request it sends and the predictions it writes.

No network: `_post_json` is replaced with a dict lookup keyed on the user turn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from msft import probe


def write_cases(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write case records as JSONL and return the path."""
    path = tmp_path / "cases.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    return path


def install(monkeypatch: pytest.MonkeyPatch, replies: dict[str, str]) -> None:
    """Replace the HTTP POST with a lookup on the user message, recording each request."""

    def post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        user = payload["messages"][-1]["content"]
        return {"message": {"content": replies[user]}}

    monkeypatch.setattr(probe, "_post_json", post)


def test_probe_carries_the_task_into_the_predictions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A ner gold reply must pass `msft eval` through the probe too, so `task` has to survive."""
    cases = write_cases(
        tmp_path,
        [
            {"case": "n1", "task": "ner", "prompt": "Extract the terms.", "expected_lines": 1},
            {"case": "t1", "task": "typofix", "prompt": "Fix the typos.", "expected_lines": 2},
        ],
    )
    install(
        monkeypatch,
        {
            "Extract the terms.": '[{"name": "Nadia"}]',
            "Fix the typos.": "He walked in.\nShe nodded.",
        },
    )
    result = probe.run("http://ollama.test:11434", "m:1", cases, system="sys")
    written = [
        json.loads(line)
        for line in Path(result["predictions"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["task"] for row in written] == ["ner", "typofix"]
    assert result["ok"] is True
    assert result["request"]["think"] is False


def test_probe_without_task_keeps_the_translate_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A case with no `task` is still scored as translate: no task key, terms required."""
    cases = write_cases(
        tmp_path, [{"case": "x1", "prompt": "Translate this line.", "expected_lines": 1}]
    )
    install(monkeypatch, {"Translate this line.": "1=Привет."})
    result = probe.run("http://ollama.test:11434", "m:1", cases, system="sys")
    written = [
        json.loads(line)
        for line in Path(result["predictions"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert "task" not in written[0]
    assert result["ok"] is False
    terms = next(gate for gate in result["gates"] if gate["gate"] == "terms_block")
    assert terms["passed"] is False


def test_probe_carries_body_words_so_the_summary_ratio_gate_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A dropped `body_words` makes the R6 gate report "not applicable" and grade nothing."""
    cases = write_cases(
        tmp_path,
        [
            {
                "case": "s1",
                "task": "summarize",
                "prompt": "Summarize.",
                "expected_lines": 2,
                "body_words": 200,
            }
        ],
    )
    install(monkeypatch, {"Summarize.": "- one\n- two"})
    result = probe.run("http://ollama.test:11434", "m:1", cases, system="sys")
    ratio = next(gate for gate in result["gates"] if gate["gate"] == "summary_ratio")
    assert ratio["detail"] != "not applicable in any case"
    assert ratio["value"] == 1.0


SOURCE_PASSAGE = (
    "The archive stood above the harbor, and the rain came sideways off the bay.\n"
    "Nadia heard the boots on the stairs before she saw the coat, and set the reel down."
)


def test_probe_stamps_the_source_so_the_second_line_gate_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A dropped `source` disables `second_line_content`; the user turn is the passage to judge."""
    cases = write_cases(
        tmp_path,
        [
            {
                "case": "t1",
                "task": "translate",
                "prompt": SOURCE_PASSAGE,
                "expected_lines": 2,
            }
        ],
    )
    duplicate = "Один и тот же абзац целиком.\nОдин и тот же абзац целиком.\n<terms>[]</terms>"
    install(monkeypatch, {SOURCE_PASSAGE: duplicate})
    result = probe.run("http://ollama.test:11434", "m:1", cases, system="sys")
    written = [
        json.loads(line)
        for line in Path(result["predictions"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert written[0]["source"] == SOURCE_PASSAGE
    content = next(gate for gate in result["gates"] if gate["gate"] == "second_line_content")
    assert content["detail"] != "not applicable in any case"
    assert content["passed"] is False
    assert "repeats the first" in content["detail"]


def test_probe_keeps_an_explicit_source_and_leaves_other_tasks_without_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicit `source` outranks the prompt, and a summary turn is not a source passage."""
    cases = write_cases(
        tmp_path,
        [
            {
                "case": "t1",
                "task": "translate",
                "prompt": "Translate the passage.",
                "source": SOURCE_PASSAGE,
                "expected_lines": 2,
            },
            {
                "case": "s1",
                "task": "summarize",
                "prompt": "Sum up the chapter.",
                "expected_lines": 2,
            },
        ],
    )
    install(
        monkeypatch,
        {
            "Translate the passage.": "Первый абзац.\nВторой абзац.\n<terms>[]</terms>",
            "Sum up the chapter.": "- one\n- two",
        },
    )
    result = probe.run("http://ollama.test:11434", "m:1", cases, system="sys")
    written = [
        json.loads(line)
        for line in Path(result["predictions"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert written[0]["source"] == SOURCE_PASSAGE
    assert "source" not in written[1]


def test_source_passage_never_invents_a_passage_for_another_task() -> None:
    """Only a translate case falls back to its user turn; every other task reports no source."""
    assert probe.source_passage({"task": "translate"}, "passage") == "passage"
    assert probe.source_passage({"task": "summarize"}, "chapter") is None
    assert probe.source_passage({}, "passage") == "passage"
    explicit = probe.source_passage({"source": "explicit", "task": "summarize"}, "chapter")
    assert explicit == "explicit"
    assert probe.source_passage({"source": "   "}, "passage") == "passage"
    block = {"task": "translate", "expected_ids": [1, 2, 3]}
    assert probe.source_passage(block, "<context><result><id>1</id><origin>hi</origin>") is None


def test_probe_uses_a_case_system_and_carries_mode_and_expected_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A block case carries its own system and the fields its gate needs; both must survive."""
    sent: list[str] = []

    def post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        sent.append(payload["messages"][0]["content"])
        return {"message": {"content": "<context></context>"}}

    monkeypatch.setattr(probe, "_post_json", post)
    cases = write_cases(
        tmp_path,
        [
            {
                "case": "b1",
                "task": "translate",
                "mode": "xml",
                "system": "BLOCK SYSTEM",
                "prompt": "BLOCK CONTEXT",
                "expected_ids": [1, 2, 3],
            },
            {"case": "b2", "task": "translate", "prompt": "RUN CONTEXT"},
        ],
    )
    result = probe.run("http://ollama.test:11434", "m:1", cases, system="RUN SYSTEM")
    written = [
        json.loads(line)
        for line in Path(result["predictions"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sent == ["BLOCK SYSTEM", "RUN SYSTEM"]
    assert written[0]["mode"] == "xml"
    assert written[0]["expected_ids"] == [1, 2, 3]
    assert written[0]["prompt_logged"] == "BLOCK CONTEXT"
    assert "mode" not in written[1]
    assert "expected_ids" not in written[1]


def test_probe_carries_expect_terms_false_so_the_gate_is_not_applicable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A block reply carries no <terms> block, so the case's flag must reach the gate."""
    cases = write_cases(
        tmp_path,
        [
            {
                "case": "b1",
                "task": "translate",
                "mode": "xml",
                "prompt": "BLOCK CONTEXT",
                "expected_ids": [1, 2],
                "expect_terms": False,
            }
        ],
    )
    reply = (
        "<result><id>1</id><translated>Раз.</translated></result>\n"
        "<result><id>2</id><translated>Два.</translated></result>"
    )
    install(monkeypatch, {"BLOCK CONTEXT": reply})
    result = probe.run("http://ollama.test:11434", "m:1", cases, system="sys")
    written = [
        json.loads(line)
        for line in Path(result["predictions"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert written[0]["expect_terms"] is False
    gates = {gate["gate"]: gate for gate in result["gates"]}
    assert gates["terms_block"]["passed"] is True
    assert gates["terms_block"]["detail"] == "not applicable in any case"
    assert gates["block_id_coverage"]["passed"] is True
