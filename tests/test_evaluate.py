"""Tests for the protocol gates: tiny offline fixtures, no model, no network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from msft.config import MsftError
from msft.evaluate import GateResult, _check_block_id_coverage, _evaluate_case, run_gates

XML_PROMPT = (
    "## Input format (xml mode)\n"
    "Each line is wrapped in a <result> block with <id> and <text>."
)
PROPS_PROMPT = "## Input format (properties mode)\nEach line is provided as a `N=text` pair."

GOOD_XML = (
    "<result><id>1</id><translation>Привет, мир.</translation></result>\n"
    "<result><id>2</id><translation>Как дела?</translation></result>\n"
    "<terms>[]</terms>"
)


def write_predictions(
    tmp_path: Path, records: list[dict[str, Any]], name: str = "predictions.jsonl"
) -> Path:
    """Write records as JSONL and return the file path."""
    path = tmp_path / name
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def by_gate(results: list[GateResult]) -> dict[str, GateResult]:
    """Index gate results by gate name."""
    return {result.gate: result for result in results}


def record(reply: str, prompt: str = XML_PROMPT, **extra: Any) -> dict[str, Any]:
    """Build one prediction record."""
    return {"case": "tiny", "prompt_logged": prompt, "reply": reply, **extra}


def test_good_xml_passes_every_gate(tmp_path: Path) -> None:
    path = write_predictions(tmp_path, [record(GOOD_XML, expected_lines=2)])
    gates = by_gate(run_gates(path))
    failing = sorted(name for name, gate in gates.items() if not gate.passed)
    assert failing == []
    assert gates["schema_validity"].value == 1.0
    assert "2 result block(s)" in gates["xml_shape"].detail

def test_broken_ids_fail_xml_shape(tmp_path: Path) -> None:
    reply = (
        "<result><id>1</id><translation>а</translation></result>\n"
        "<result><id>3</id><translation>б</translation></result>"
    )
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply)])))
    assert gates["xml_shape"].passed is False
    assert "contiguous" in gates["xml_shape"].detail
    assert gates["no_chatter"].passed is True
    assert gates["schema_validity"].passed is False
    assert gates["schema_validity"].value == 0.0


def test_duplicate_ids_fail_xml_shape(tmp_path: Path) -> None:
    reply = (
        "<result><id>1</id><translation>а</translation></result>\n"
        "<result><id>1</id><translation>б</translation></result>"
    )
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply)])))
    assert gates["xml_shape"].passed is False
    assert "duplicate" in gates["xml_shape"].detail


def test_chatter_fails_no_chatter(tmp_path: Path) -> None:
    reply = "Here is the translation:\n" + GOOD_XML
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply)])))
    assert gates["no_chatter"].passed is False
    assert "opener" in gates["no_chatter"].detail or "preamble" in gates["no_chatter"].detail
    assert gates["xml_shape"].passed is True


def test_code_fence_fails_no_chatter(tmp_path: Path) -> None:
    reply = "```xml\n" + GOOD_XML + "\n```"
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply)])))
    assert gates["no_chatter"].passed is False
    assert "fence" in gates["no_chatter"].detail


def test_bad_terms_fail_terms_block(tmp_path: Path) -> None:
    reply = (
        "<result><id>1</id><translation>Привет.</translation></result>\n"
        "<terms>[{oops]</terms>"
    )
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply)])))
    assert gates["terms_block"].passed is False
    assert "JSON" in gates["terms_block"].detail
    assert gates["xml_shape"].passed is True


def test_double_terms_block_fails_terms_block(tmp_path: Path) -> None:
    reply = GOOD_XML + "\n<terms>[{\"term\":\"Grog\"}]</terms>"
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply)])))
    assert gates["terms_block"].passed is False
    assert "at most one" in gates["terms_block"].detail


def test_missing_terms_block_fails_terms_block(tmp_path: Path) -> None:
    """The product prompt asks for one block; a reply that omits it is not compliant."""
    reply = (
        "<result><id>1</id><translation>Привет.</translation></result>\n"
        "<result><id>2</id><translation>Как дела?</translation></result>"
    )
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply, expected_lines=2)])))
    assert gates["terms_block"].passed is False
    assert "no <terms> block" in gates["terms_block"].detail
    assert gates["xml_shape"].passed is True
    assert gates["schema_validity"].passed is False


def test_empty_terms_body_fails_terms_block(tmp_path: Path) -> None:
    """`<terms></terms>` must not be read as an array the model never wrote."""
    reply = GOOD_XML.replace("<terms>[]</terms>", "<terms></terms>")
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply, expected_lines=2)])))
    assert gates["terms_block"].passed is False
    assert "empty <terms> block" in gates["terms_block"].detail
    assert gates["schema_validity"].passed is False


def test_literal_empty_array_passes_terms_block(tmp_path: Path) -> None:
    """`[]` is the product's own "nothing to report" form, so it must stay green."""
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(GOOD_XML, expected_lines=2)])))
    assert gates["terms_block"].passed is True
    assert "0 entries" in gates["terms_block"].detail
    assert gates["schema_validity"].value == 1.0


def test_wrong_line_count_fails_line_parity(tmp_path: Path) -> None:
    reply = "1=Первая строка.\n2=Вторая строка."
    gates = by_gate(
        run_gates(write_predictions(tmp_path, [record(reply, PROPS_PROMPT, expected_lines=3)]))
    )
    assert gates["line_parity"].passed is False
    assert "expected 3" in gates["line_parity"].detail
    assert gates["properties_shape"].passed is True
    assert gates["xml_shape"].passed is True  # not an xml case: skipped, not failed


def test_properties_ids_must_be_contiguous(tmp_path: Path) -> None:
    reply = "1=Первая.\n3=Третья."
    gates = by_gate(
        run_gates(write_predictions(tmp_path, [record(reply, PROPS_PROMPT, expected_lines=2)]))
    )
    assert gates["properties_shape"].passed is False
    assert "contiguous" in gates["properties_shape"].detail
    assert gates["line_parity"].passed is True


def test_empty_reply_fails_no_chatter_and_xml_shape(tmp_path: Path) -> None:
    gates = by_gate(run_gates(write_predictions(tmp_path, [record("")])))
    assert gates["no_chatter"].passed is False
    assert "empty" in gates["no_chatter"].detail
    assert gates["xml_shape"].passed is False
    assert gates["schema_validity"].passed is False


def test_malformed_jsonl_line_is_a_failed_gate_not_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    path.write_text(
        '{"case": "ok", "reply": "1=а\\n<terms>[]</terms>"}\nnot json at all\n', encoding="utf-8"
    )
    gates = by_gate(run_gates(path))
    assert gates["schema_validity"].passed is False
    assert gates["schema_validity"].value == 0.5
    assert "invalid JSON" in gates["no_chatter"].detail


def test_record_without_reply_fails_cleanly(tmp_path: Path) -> None:
    path = write_predictions(tmp_path, [{"case": "no-reply"}])
    gates = by_gate(run_gates(path))
    assert gates["schema_validity"].passed is False
    assert "reply" in gates["no_chatter"].detail


def test_missing_file_raises_msft_error(tmp_path: Path) -> None:
    with pytest.raises(MsftError):
        run_gates(tmp_path / "absent.jsonl")


def test_as_json_prints_one_object(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_predictions(tmp_path, [record(GOOD_XML)])
    results = run_gates(path, as_json=True)
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(results, list)
    assert payload["ok"] is True
    assert payload["cases"] == 1
    assert [gate["gate"] for gate in payload["gates"]][-1] == "schema_validity"
    assert payload["schema_validity"] == 1.0

def test_thinking_chatter_is_caught() -> None:
    """A small model that narrates its reasoning is chatter, even with no preamble."""
    from msft.evaluate import _CHATTER_RE

    for opening in (
        "Thinking Process:\n1. Analyze the Request: the user wants a translation",
        "Let me translate this properly.",
        "The user wants the text normalised, so I will",
    ):
        assert _CHATTER_RE.match(opening), opening


def test_russian_chatter_openers_are_caught() -> None:
    """The real model answered in Russian: `Вот перевод:` passed every gate before this."""
    from msft.evaluate import _CHATTER_RE

    for opening in (
        "Вот перевод:",
        "Конечно, вот перевод.",
        "Перевод:\n<result><id>1</id>",
        "Хорошо, я перевёл текст.",
    ):
        assert _CHATTER_RE.match(opening), opening


def test_russian_preamble_before_the_first_result_fails(tmp_path: Path) -> None:
    reply = "Конечно, вот перевод.\n" + GOOD_XML
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply, expected_lines=2)])))
    assert gates["no_chatter"].passed is False
    assert "chatty opener" in gates["no_chatter"].detail


def test_think_block_anywhere_in_the_reply_fails(tmp_path: Path) -> None:
    """A reasoning transcript after a plausible first line is still a transcript."""
    reply = "<result><id>1</id><text>x</text></result>\nThink: I should have used id 2\n"
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply, expected_lines=2)])))
    assert gates["no_chatter"].passed is False
    assert "reasoning transcript" in gates["no_chatter"].detail


@pytest.mark.parametrize("expected", [2.7, True, "2"])
def test_non_integer_expected_lines_fails(tmp_path: Path, expected: Any) -> None:
    """2.7 and True both compare equal to a line count without this guard."""
    path = write_predictions(tmp_path, [record(GOOD_XML, expected_lines=expected)])
    gate = by_gate(run_gates(path))["line_parity"]
    assert gate.passed is False
    assert "not an integer" in gate.detail


def test_unterminated_terms_block_does_not_add_lines(tmp_path: Path) -> None:
    """The product drops an unclosed `<terms>` opener through to the end of the reply."""
    reply = 'a\nb\n<terms>[{"term": "x"}]'
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply, expected_lines=2)])))
    assert gates["line_parity"].passed is True
    assert "2 line(s)" in gates["line_parity"].detail


def test_terminated_terms_block_is_not_counted(tmp_path: Path) -> None:
    """A properly closed `<terms>` block was already metadata and stays that way."""
    reply = 'a\nb\n<terms>[{"term": "x"}]</terms>'
    gates = by_gate(run_gates(write_predictions(tmp_path, [record(reply, expected_lines=2)])))
    assert gates["line_parity"].passed is True
    assert "2 line(s)" in gates["line_parity"].detail


def test_think_block_and_term_tag_are_stripped_for_parity(tmp_path: Path) -> None:
    """Reasoning blocks vanish and a `<term id="..">` wrapper keeps its inner text."""
    reply = '<think planning>secret</think>\n1=<term id="t1">Grog</term> says hi.'
    gates = by_gate(
        run_gates(write_predictions(tmp_path, [record(reply, PROPS_PROMPT, expected_lines=1)]))
    )
    assert gates["line_parity"].passed is True
    assert "1 line(s)" in gates["line_parity"].detail


def test_genuine_merge_still_fails_line_parity(tmp_path: Path) -> None:
    """Two source lines collapsed into one is a real failure, not a metadata artifact."""
    reply = "1=Он вошёл. Она кивнула."
    gates = by_gate(
        run_gates(write_predictions(tmp_path, [record(reply, PROPS_PROMPT, expected_lines=2)]))
    )
    assert gates["line_parity"].passed is False
    assert "expected 2" in gates["line_parity"].detail


# --- task-aware applicability (W4d, kanban T9) -----------------------------
#
# Measured before the fix: the gold reference of every W4 protocol failed `terms_block` and
# therefore `schema_validity` (ner 0/6, proofread 0/6, summarize 0/6, typofix 0/6) for a
# contract those prompts never ask for. The table lives in `protocols.TASK_GATES`.

PLAIN_PROMPT = "## Input format (plain mode)\nReturn the corrected text only."

GOLD_REPLIES = {
    "summarize": "- Nadia visits the pier at night.\n- Fiona brings four boxes to the archive.",
    "ner": '[\n  {"name": "Nadia", "category": "Character", "description": "the archivist"}\n]',
    "proofread": "<result><id>1</id><proofread>He walked in.</proofread></result>",
    "typofix": "He walked in.\nShe nodded.",
}


@pytest.mark.parametrize("task", sorted(GOLD_REPLIES))
def test_gold_reply_per_protocol_scores_schema_validity_1(
    tmp_path: Path, task: str
) -> None:
    """A protocol's own gold answer must pass, and the translation gates must not apply."""
    gold = GOLD_REPLIES[task]
    lines = len([line for line in gold.splitlines() if line.strip()])
    row = record(gold, PLAIN_PROMPT, task=task, expected_lines=lines)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["schema_validity"].passed is True
    assert gates["schema_validity"].value == 1.0
    assert gates["no_chatter"].passed is True
    assert gates["terms_block"].value is None
    _, outcomes = _evaluate_case(row, 1)
    assert outcomes["terms_block"] == (None, f"not a {task} gate")


def test_translate_task_missing_terms_still_fails_terms_block(tmp_path: Path) -> None:
    """The fix must not weaken the translation contract it was carved out of."""
    reply = (
        "<result><id>1</id><translation>Привет.</translation></result>\n"
        "<result><id>2</id><translation>Как дела?</translation></result>"
    )
    gates = by_gate(
        run_gates(
            write_predictions(
                tmp_path, [record(reply, expected_lines=2, task="translate")]
            )
        )
    )
    assert gates["terms_block"].passed is False
    assert "no <terms> block" in gates["terms_block"].detail
    assert gates["schema_validity"].passed is False


@pytest.mark.parametrize("task", [None, "dub", "", 7])
def test_unknown_or_missing_task_keeps_the_old_behaviour(
    tmp_path: Path, task: Any
) -> None:
    """An unlabelled case is scored as translate: all five checks, as before W4d."""
    reply = GOLD_REPLIES["summarize"]
    extra = {} if task is None else {"task": task}
    row = record(reply, PLAIN_PROMPT, expected_lines=2, **extra)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["terms_block"].passed is False
    assert gates["schema_validity"].passed is False


@pytest.mark.parametrize("task", ["proofread", "typofix"])
def test_line_parity_is_scored_for_line_preserving_tasks(
    tmp_path: Path, task: str
) -> None:
    gold = GOLD_REPLIES[task]
    row = record(gold, PLAIN_PROMPT, task=task, expected_lines=3)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["line_parity"].passed is False
    assert "expected 3" in gates["line_parity"].detail
    assert gates["schema_validity"].passed is False


@pytest.mark.parametrize("task", ["summarize", "ner"])
def test_line_parity_is_not_scored_for_reshaping_tasks(
    tmp_path: Path, task: str
) -> None:
    """A summary and a glossary are not one-output-unit-per-line; line_parity is off."""
    gold = GOLD_REPLIES[task]
    lines = len([line for line in gold.splitlines() if line.strip()])
    row = record(gold, PLAIN_PROMPT, task=task, expected_lines=lines)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["line_parity"].value is None
    assert gates["schema_validity"].passed is True


def test_summarize_item_count_matches_the_reference(tmp_path: Path) -> None:
    """A summary's reference is N bullet lines, so `expected_lines` is its note count."""
    row = record(GOLD_REPLIES["summarize"], PLAIN_PROMPT, task="summarize", expected_lines=2)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].passed is True
    assert "2 item(s)" in gates["item_count"].detail


def test_summarize_over_run_fails_item_count(tmp_path: Path) -> None:
    """W6 answered 19 dash items for 'exactly 10' and passed every gate (kanban T16)."""
    reply = "\n".join(f"- note {number}" for number in range(1, 20))
    row = record(reply, PLAIN_PROMPT, task="summarize", expected_lines=10)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].passed is False
    assert "expected 10 item(s), got 19" in gates["item_count"].detail
    assert gates["no_chatter"].passed is True, "the over-run is not chatter; that is the bug"
    assert gates["schema_validity"].passed is False


def test_summarize_numbered_items_are_counted(tmp_path: Path) -> None:
    """`1. ` is a list marker in the pipeline prompts too, not only `- `."""
    reply = "1. first\n2. second\n3. third"
    row = record(reply, PLAIN_PROMPT, task="summarize", expected_lines=3)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].passed is True
    assert "3 item(s)" in gates["item_count"].detail


def test_summarize_json_notes_are_counted(tmp_path: Path) -> None:
    """The guarded json route answers `{"notes": [...]}`; item_count must read that shape."""
    reply = '{"notes": ["first", "second", "third"]}'
    row = record(reply, PLAIN_PROMPT, task="summarize", expected_lines=3)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].passed is True
    assert "3 item(s)" in gates["item_count"].detail


def test_summarize_fenced_json_notes_are_counted(tmp_path: Path) -> None:
    """A fenced json reply is the same shape to the tool's validator, so it counts."""
    reply = '```json\n{"notes": ["first", "second"]}\n```'
    row = record(reply, PLAIN_PROMPT, task="summarize", expected_lines=2)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].passed is True
    assert "2 item(s)" in gates["item_count"].detail


def test_summarize_json_notes_over_run_fails_item_count(tmp_path: Path) -> None:
    """A json reply with 16 notes for 'exactly 10' fails the same way a bullet over-run does."""
    reply = json.dumps({"notes": [f"note {number}" for number in range(1, 17)]})
    row = record(reply, PLAIN_PROMPT, task="summarize", expected_lines=10)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].passed is False
    assert "expected 10 item(s), got 16" in gates["item_count"].detail


def test_summarize_json_without_a_notes_array_counts_bullets(tmp_path: Path) -> None:
    """Any other reply keeps the bullet path; a json object with no notes array has 0 items."""
    reply = '{"other": ["first", "second"]}'
    row = record(reply, PLAIN_PROMPT, task="summarize", expected_lines=2)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].passed is False
    assert "got 0" in gates["item_count"].detail


def test_summarize_without_items_fails_item_count(tmp_path: Path) -> None:
    """A paragraph where the prompt asked for a bullet list has zero items, not N."""
    row = record("A short paragraph.", PLAIN_PROMPT, task="summarize", expected_lines=10)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].passed is False
    assert "got 0" in gates["item_count"].detail


def test_item_count_is_skipped_without_an_expected_count(tmp_path: Path) -> None:
    """No `expected_lines` means no count to check; the case cannot fail on it."""
    row = record(GOLD_REPLIES["summarize"], PLAIN_PROMPT, task="summarize")
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].value is None
    assert gates["schema_validity"].passed is True


def words_reply(count: int) -> str:
    """A reply of exactly ``count`` whitespace-separated words."""
    return " ".join(f"note{number}" for number in range(1, count + 1))


def test_summary_ratio_at_the_cap_passes(tmp_path: Path) -> None:
    """R6 rejects a summary over 25 % of the chapter body; exactly 25 % is legal."""
    row = record(
        words_reply(25), PLAIN_PROMPT, task="summarize", body_words=100
    )
    gate = by_gate(run_gates(write_predictions(tmp_path, [row])))["summary_ratio"]
    assert gate.passed is True
    assert "0.250 of body (cap 0.25)" in gate.detail


def test_summary_ratio_one_word_over_the_cap_fails(tmp_path: Path) -> None:
    row = record(
        words_reply(26), PLAIN_PROMPT, task="summarize", body_words=100
    )
    gate = by_gate(run_gates(write_predictions(tmp_path, [row])))["summary_ratio"]
    assert gate.passed is False
    assert "0.260 of body (cap 0.25)" in gate.detail


def test_summary_ratio_is_skipped_without_body_words(tmp_path: Path) -> None:
    """Older prediction files carry no body_words; the gate cannot grade them."""
    row = record(words_reply(25), PLAIN_PROMPT, task="summarize")
    _, outcomes = _evaluate_case(row, 1)
    assert outcomes["summary_ratio"] == (None, "body_words not set")
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["summary_ratio"].value is None
    assert gates["schema_validity"].passed is True


def test_summary_ratio_measures_json_notes_reply_by_its_own_words(tmp_path: Path) -> None:
    """A `{"notes": [...]}` reply is word-counted on its note strings, not on its JSON syntax."""
    row = record('{"notes": ["a b c"]}', PLAIN_PROMPT, task="summarize", body_words=12)
    gate = by_gate(run_gates(write_predictions(tmp_path, [row])))["summary_ratio"]
    assert gate.passed is True
    assert "0.250 of body (cap 0.25)" in gate.detail
    tighter = record('{"notes": ["a b c"]}', PLAIN_PROMPT, task="summarize", body_words=11)
    gate = by_gate(run_gates(write_predictions(tmp_path, [tighter])))["summary_ratio"]
    assert gate.passed is False
    assert "0.273 of body (cap 0.25)" in gate.detail


def test_summary_ratio_does_not_count_bullet_markers_as_words(tmp_path: Path) -> None:
    """The product strips the leading `- ` before R6, so a 6-word list on 24 words is at the cap."""
    reply = "- a b c\n- d e f"
    row = record(reply, PLAIN_PROMPT, task="summarize", body_words=24, expected_lines=2)
    gate = by_gate(run_gates(write_predictions(tmp_path, [row])))["summary_ratio"]
    assert gate.passed is True
    assert "0.250 of body (cap 0.25)" in gate.detail


@pytest.mark.parametrize("task", ["translate", "ner", "proofread", "typofix"])
def test_summary_ratio_is_not_scored_for_other_tasks(tmp_path: Path, task: str) -> None:
    gold = GOLD_REPLIES.get(task, GOOD_XML)
    row = record(gold, PLAIN_PROMPT, task=task, body_words=100)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["summary_ratio"].value is None


@pytest.mark.parametrize("task", ["translate", "ner", "proofread", "typofix"])
def test_item_count_is_not_scored_for_other_tasks(tmp_path: Path, task: str) -> None:
    gold = GOLD_REPLIES.get(task, GOOD_XML)
    row = record(gold, PLAIN_PROMPT, task=task, expected_lines=1)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["item_count"].value is None


@pytest.mark.parametrize("expected", [2.7, True, "10"])
def test_non_integer_expected_lines_fails_item_count(
    tmp_path: Path, expected: Any
) -> None:
    """The count guard has to hold for the summarize gate too, not only for line_parity."""
    row = record(GOLD_REPLIES["summarize"], PLAIN_PROMPT, task="summarize",
                 expected_lines=expected)
    gate = by_gate(run_gates(write_predictions(tmp_path, [row])))["item_count"]
    assert gate.passed is False
    assert "not an integer" in gate.detail


@pytest.mark.parametrize("task", sorted(GOLD_REPLIES))
def test_no_chatter_applies_to_every_protocol(tmp_path: Path, task: str) -> None:
    """The fix removes contracts, not the universal one: chatter still fails any task."""
    reply = "Sure, here you go:\n" + GOLD_REPLIES[task]
    lines = len([line for line in GOLD_REPLIES[task].splitlines() if line.strip()])
    row = record(reply, PLAIN_PROMPT, task=task, expected_lines=lines)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["no_chatter"].passed is False
    assert gates["schema_validity"].passed is False


def test_mixed_file_scores_each_case_on_its_own_task(tmp_path: Path) -> None:
    """A translate case with terms and a ner case in one file: 2/2; drop one term block, 1/2."""
    translate = GOOD_XML
    rows = [
        record(translate, expected_lines=2, task="translate"),
        record(GOLD_REPLIES["ner"], PLAIN_PROMPT, task="ner", expected_lines=3),
    ]
    gates = by_gate(run_gates(write_predictions(tmp_path, rows)))
    assert gates["terms_block"].passed is True
    assert gates["schema_validity"].value == 1.0

    rows[0] = record(translate.replace("<terms>[]</terms>", ""), expected_lines=2,
                     task="translate")
    gates = by_gate(run_gates(write_predictions(tmp_path, rows, name="mixed.jsonl")))
    assert gates["terms_block"].passed is False
    assert gates["schema_validity"].value == 0.5


def test_error_record_still_fails_and_is_not_excused_by_its_task(tmp_path: Path) -> None:
    """A malformed case with task=ner fails on what does apply; it does not pass by masking."""
    path = write_predictions(
        tmp_path, [{"case": "broken", "task": "ner", "_error": "invalid JSON: boom"}]
    )
    gates = by_gate(run_gates(path))
    assert gates["no_chatter"].passed is False
    assert "boom" in gates["no_chatter"].detail
    assert gates["terms_block"].value is None
    assert gates["schema_validity"].passed is False


# --- second-line content (T619) --------------------------------------------

TWO_PARAGRAPH_SOURCE = (
    "Мира проснулась до рассвета и долго слушала, как дождь стучит по крыше старого дома.\n"
    "\n"
    "Потом она надела плащ, взяла фонарь и вышла на улицу, где ещё спали соседи."
)

REAL_SECOND_LINE = (
    "Мира проснулась до рассвета и слушала, как дождь стучит по крыше.\n"
    "Потом она надела плащ, взяла фонарь и вышла на улицу.\n"
    "<terms>[]</terms>"
)

LONG_SOURCE = (
    "Первая строка источника.\n"
    "Второй абзац источника намеренно сделан очень длинным, потому что проверка длины "
    "должна отклонить короткую вторую строку ответа; слов здесь много, и они продолжаются, "
    "пока абзац не станет достаточно большим для этого теста, и ещё немного, чтобы длина "
    "уверенно перевалила за триста символов с хорошим запасом."
)


def test_second_line_duplicate_fails_second_line_content(tmp_path: Path) -> None:
    line = "Мира проснулась до рассвета и слушала дождь."
    reply = f"{line}\n{line}\n<terms>[]</terms>"
    row = record(reply, PLAIN_PROMPT, task="translate", expected_lines=2,
                 source=TWO_PARAGRAPH_SOURCE)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["line_parity"].passed is True, "the count alone is satisfied by the duplicate"
    assert gates["second_line_content"].passed is False
    assert "repeats the first" in gates["second_line_content"].detail
    assert gates["schema_validity"].passed is False


def test_second_line_real_paragraph_passes(tmp_path: Path) -> None:
    row = record(REAL_SECOND_LINE, PLAIN_PROMPT, task="translate", expected_lines=2,
                 source=TWO_PARAGRAPH_SOURCE)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["second_line_content"].passed is True
    assert "of the source paragraph" in gates["second_line_content"].detail
    assert gates["schema_validity"].passed is True
    assert gates["schema_validity"].value == 1.0


def test_second_line_meta_commentary_fails(tmp_path: Path) -> None:
    reply = (
        "Мира проснулась до рассвета и слушала дождь.\n"
        "Это было переведено на русский язык.\n"
        "<terms>[]</terms>"
    )
    row = record(reply, PLAIN_PROMPT, task="translate", expected_lines=2,
                 source=TWO_PARAGRAPH_SOURCE)
    gate = by_gate(run_gates(write_predictions(tmp_path, [row])))["second_line_content"]
    assert gate.passed is False
    assert "meta commentary" in gate.detail


def test_second_line_fragment_fails(tmp_path: Path) -> None:
    second = "Ещё одна короткая строка ответа здесь."
    assert len(second) == 38
    reply = f"Мира проснулась до рассвета.\n{second}\n<terms>[]</terms>"
    row = record(reply, PLAIN_PROMPT, task="translate", expected_lines=2, source=LONG_SOURCE)
    gate = by_gate(run_gates(write_predictions(tmp_path, [row])))["second_line_content"]
    assert gate.passed is False
    assert "fragment or a paragraph of its own" in gate.detail


def test_second_line_missing_fails(tmp_path: Path) -> None:
    reply = "Мира проснулась до рассвета.\n<terms>[]</terms>"
    row = record(reply, PLAIN_PROMPT, task="translate", expected_lines=1,
                 source=TWO_PARAGRAPH_SOURCE)
    gate = by_gate(run_gates(write_predictions(tmp_path, [row])))["second_line_content"]
    assert gate.passed is False
    assert "1 rendered line(s) for a 2-paragraph source" in gate.detail


@pytest.mark.parametrize("source", [None, "", "Один абзац без разрыва."])
def test_second_line_content_is_not_applicable_without_two_source_paragraphs(
    tmp_path: Path, source: Any
) -> None:
    extra = {} if source is None else {"source": source}
    row = record(GOOD_XML, expected_lines=2, task="translate", **extra)
    _, outcomes = _evaluate_case(row, 1)
    assert outcomes["second_line_content"][0] is None
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["second_line_content"].passed is True
    assert gates["schema_validity"].passed is True


def test_second_line_content_is_not_scored_for_summarize(tmp_path: Path) -> None:
    row = record(
        GOLD_REPLIES["summarize"], PLAIN_PROMPT, task="summarize", expected_lines=2,
        source=TWO_PARAGRAPH_SOURCE,
    )
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["second_line_content"].value is None
    assert gates["schema_validity"].passed is True


# --- script purity (T616) --------------------------------------------------
#
# `script_flags.mixed_script_tokens` saw only a whitespace token that mixes scripts, so a
# standalone ideograph, U+FFFD or a control character scored zero and no gate read it. The four
# w4 reply files carry real mid-word insertions; `tests/fixtures/script-leak/` keeps an excerpt.

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "script-leak"


@pytest.mark.parametrize(
    ("reply", "kind"),
    [
        ("Мира открыла дверь 甲 и вошла.", "cjk_ideograph"),
        ("Мира открыла дверь � и вошла.", "replacement"),
        ("Мира открыла дверь \x07 и вошла.", "control"),
    ],
)
def test_non_russian_script_fails_script_purity(
    tmp_path: Path, reply: str, kind: str
) -> None:
    row = record(reply, PLAIN_PROMPT)
    _, outcomes = _evaluate_case(row, 1)
    ok, detail = outcomes["script_purity"]
    assert ok is False
    assert kind in detail
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["script_purity"].passed is False
    assert gates["schema_validity"].passed is False


def test_clean_two_line_russian_passes_script_purity() -> None:
    reply = "Мира открыла дверь и вошла.\nПотом она закрыла её за собой."
    _, outcomes = _evaluate_case(record(reply, PLAIN_PROMPT), 1)
    assert outcomes["script_purity"] == (True, "no non-Russian script characters")


def test_latin_brand_name_passes_script_purity() -> None:
    reply = "Он включил Revox A77 и прислушался к ленте."
    _, outcomes = _evaluate_case(record(reply, PLAIN_PROMPT), 1)
    assert outcomes["script_purity"][0] is True


@pytest.mark.parametrize("task", ["translate", "summarize", "ner", "proofread", "typofix"])
def test_script_purity_is_scored_for_every_task(task: str) -> None:
    """A reply is Russian text or it is not: the gate never reports "not applicable"."""
    _, outcomes = _evaluate_case(
        record("Чистый русский текст.", PLAIN_PROMPT, task=task), 1
    )
    assert outcomes["script_purity"][0] is True


@pytest.mark.parametrize(
    "name", ["w4-mixed.txt", "w4-arm-b.txt", "w4-arm-a.txt", "w4-union.txt"]
)
def test_leaking_excerpts_fail_script_purity(name: str) -> None:
    reply = (FIXTURE_DIR / name).read_text(encoding="utf-8")
    ok, detail = _evaluate_case(record(reply, PLAIN_PROMPT), 1)[1]["script_purity"]
    assert ok is False, name
    assert "cjk_ideograph" in detail, detail


def test_clean_excerpt_passes_script_purity() -> None:
    reply = (FIXTURE_DIR / "clean-w10.txt").read_text(encoding="utf-8")
    assert _evaluate_case(record(reply, PLAIN_PROMPT), 1)[1]["script_purity"][0] is True


# --- block id coverage (T7) ------------------------------------------------
#
# The block (xml) request shape can fail in a way the product pays for: a reply that misses,
# duplicates, renumbers or fuses an `<id>` entry costs `fallbackLines` and one extra request
# per line. `block_id_coverage` reads the case's `expected_ids` and scores that directly.


def block_reply(entries: list[tuple[int, str]]) -> str:
    """A block reply of `<result><id>/<translated>` entries."""
    return "\n".join(
        f"<result><id>{id_}</id><translated>{text}</translated></result>"
        for id_, text in entries
    )


def test_block_id_coverage_accepts_three_covered_ids() -> None:
    reply = block_reply([(1, "Один."), (2, "Два."), (3, "Три.")])
    assert _check_block_id_coverage(reply, [1, 2, 3]) == (True, "3/3 id(s) covered")


def test_block_id_coverage_names_a_missing_id() -> None:
    reply = block_reply([(1, "Один."), (3, "Три.")])
    assert _check_block_id_coverage(reply, [1, 2, 3]) == (False, "id 2 missing")


def test_block_id_coverage_fails_a_duplicate_id() -> None:
    reply = block_reply([(1, "Один."), (1, "Два."), (2, "Три."), (3, "Четыре.")])
    ok, detail = _check_block_id_coverage(reply, [1, 2, 3])
    assert ok is False
    assert "id 1 appears 2 times" in detail


def test_block_id_coverage_fails_an_id_outside_expected() -> None:
    reply = block_reply([(1, "Один."), (2, "Два."), (4, "Четыре.")])
    ok, detail = _check_block_id_coverage(reply, [1, 2, 3])
    assert ok is False
    assert "id 4 is outside" in detail


def test_block_id_coverage_fails_a_fused_translation() -> None:
    """A `<translated>` spanning two lines is the fusion the product falls back on."""
    reply = block_reply([(1, "Один."), (2, "Два\nабзаца."), (3, "Три.")])
    ok, detail = _check_block_id_coverage(reply, [1, 2, 3])
    assert ok is False
    assert detail == "id 2 <translated> spans 2 lines"


def test_block_id_coverage_fails_a_missing_translated() -> None:
    reply = (
        "<result><id>1</id><translated>Один.</translated></result>\n"
        "<result><id>2</id></result>\n"
        "<result><id>3</id><translated>Три.</translated></result>"
    )
    assert _check_block_id_coverage(reply, [1, 2, 3]) == (False, "id 2 has no <translated>")


def test_block_id_coverage_accepts_a_mistyped_closing_tag() -> None:
    """The product ends a `<translated>` value at any closing tag; score that shape."""
    reply = (
        "<result><id>1</id><translated>Один.</translation></result>\n"
        "<result><id>2</id><translated>Два.</translation></result>\n"
        "<result><id>3</id><translated>Три.</translation></result>"
    )
    assert _check_block_id_coverage(reply, [1, 2, 3]) == (True, "3/3 id(s) covered")


def test_block_id_coverage_fails_a_non_list_expected_ids() -> None:
    reply = block_reply([(1, "Один.")])
    ok, detail = _check_block_id_coverage(reply, "1,2,3")
    assert ok is False
    assert "non-empty list of ints" in detail


def test_block_id_coverage_is_not_applicable_without_expected_ids() -> None:
    reply = block_reply([(1, "Один.")])
    assert _check_block_id_coverage(reply, None) == (None, "expected_ids not set")


def test_block_id_coverage_is_applicable_for_a_translate_case() -> None:
    row = {
        "case": "b1",
        "task": "translate",
        "mode": "xml",
        "prompt_logged": "context",
        "reply": block_reply([(1, "Один."), (2, "Два."), (3, "Три.")]),
        "expected_ids": [1, 2, 3],
    }
    _, outcomes = _evaluate_case(row, 1)
    assert outcomes["block_id_coverage"] == (True, "3/3 id(s) covered")


def test_stored_plain_record_keeps_block_id_coverage_not_applicable(tmp_path: Path) -> None:
    """A stored plain prediction carries no `expected_ids`, so its numbers must not move."""
    row = record(GOOD_XML, expected_lines=2)
    gates = by_gate(run_gates(write_predictions(tmp_path, [row])))
    assert gates["block_id_coverage"].value is None
    assert gates["block_id_coverage"].passed is True
    assert gates["schema_validity"].passed is True


def test_record_mode_overrides_reply_shape_detection() -> None:
    """A block user turn carries no 'xml mode' phrase; `mode: xml` must drive the checks."""
    row = {"case": "b1", "mode": "xml", "prompt_logged": "context", "reply": "x"}
    _, outcomes = _evaluate_case(row, 1)
    assert outcomes["xml_shape"] == (False, "no <result> blocks in the reply")


def test_product_block_reply_passes_xml_shape() -> None:
    """The product's xml contract asks for `<translated>`, so a real block reply is well-shaped."""
    row = {
        "case": "b1",
        "task": "translate",
        "mode": "xml",
        "prompt_logged": "context",
        "reply": block_reply([(1, "Один."), (2, "Два."), (3, "Три.")]),
        "expected_ids": [1, 2, 3],
    }
    _, outcomes = _evaluate_case(row, 1)
    assert outcomes["xml_shape"][0] is True


def test_terms_block_is_not_applicable_when_the_case_declares_none() -> None:
    """A prompt without a `<terms>` slot must not be graded on one."""
    row = {
        "case": "b1",
        "task": "translate",
        "mode": "xml",
        "prompt_logged": "context",
        "reply": block_reply([(1, "Один.")]),
        "expect_terms": False,
    }
    _, outcomes = _evaluate_case(row, 1)
    assert outcomes["terms_block"] == (None, "case declares expect_terms: false")


def test_absent_expect_terms_still_requires_the_terms_block() -> None:
    """Stored arms carry no flag; their `terms_block` numbers must not move."""
    row = {
        "case": "b1",
        "task": "translate",
        "mode": "xml",
        "prompt_logged": "context",
        "reply": block_reply([(1, "Один.")]),
    }
    _, outcomes = _evaluate_case(row, 1)
    assert outcomes["terms_block"][0] is False


def test_block_arm_of_correct_replies_scores_schema_validity_1(tmp_path: Path) -> None:
    """The block ruler must be able to go green: a correct arm passes every applicable gate."""
    rows = [
        {
            "case": f"book2-c{number}-1",
            "task": "translate",
            "mode": "xml",
            "prompt_logged": "<context>",
            "reply": block_reply([(1, "Один."), (2, "Два."), (3, "Три.")]),
            "expected_ids": [1, 2, 3],
            "expect_terms": False,
        }
        for number in (1, 2, 3)
    ]
    gates = by_gate(run_gates(write_predictions(tmp_path, rows)))
    assert gates["block_id_coverage"].value == 1.0
    assert gates["xml_shape"].value == 1.0
    assert gates["terms_block"].value is None
    assert gates["line_parity"].value is None
    assert gates["schema_validity"].value == 1.0
    assert gates["schema_validity"].passed is True
