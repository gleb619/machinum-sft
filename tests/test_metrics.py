"""Tests for `msft.metrics`: pure functions, hand-computed values, no network."""

from __future__ import annotations

import pytest

from msft import metrics

# --- chrf -----------------------------------------------------------------


def test_chrf_identical_is_100_and_disjoint_is_0() -> None:
    assert metrics.chrf("привет мир", "привет мир") == 100.0
    assert metrics.chrf("abc", "xyz") == 0.0


def test_chrf_hand_computed_pair() -> None:
    # abcd/abce: P1=R1=0.75, P2=R2=2/3, P3=R3=0.5, P4=0; the mean is 23/48.
    assert metrics.chrf("abcd", "abce") == pytest.approx(47.9167, abs=1e-4)
    # ab/ac: only unigrams and bigrams survive; P=R=0.25, F=0.25.
    assert metrics.chrf("ab", "ac") == pytest.approx(25.0, abs=1e-4)


def test_chrf_ignores_whitespace() -> None:
    assert metrics.chrf("the cat\nsat", "the\tcat sat") == 100.0
    assert metrics.chrf(" a b ", "ab") == 100.0


def test_chrf_empty_input_and_short_pairs() -> None:
    assert metrics.chrf("", "abc") == 0.0
    assert metrics.chrf("abc", "") == 0.0
    assert metrics.chrf("", "") == 0.0
    # Two characters cannot form orders 3..6; the surviving orders still average to 100.
    assert metrics.chrf("ab", "ab") == 100.0
    assert metrics.chrf("a", "a", max_n=1) == 100.0


# --- bleu -----------------------------------------------------------------


def test_bleu_hand_computed_corpus_with_brevity_penalty() -> None:
    # c=6, r=8 -> BP=exp(-1/3); p=(4/6, 3/5, 2/3, 1) -> 100*BP*exp(mean(ln p)).
    score = metrics.bleu(
        ["the cat sat", "the the the"],
        ["the cat sat on the mat", "the dog"],
    )
    assert score == pytest.approx(51.4905, abs=1e-4)


def test_bleu_zero_unigram_match_is_zero() -> None:
    assert metrics.bleu(["q"], ["z"]) == 0.0
    assert metrics.bleu([], []) == 0.0


def test_bleu_requires_paired_lists() -> None:
    with pytest.raises(ValueError):
        metrics.bleu(["a"], [])


# --- script flags ---------------------------------------------------------


def test_script_flags_cjk_token_inside_cyrillic() -> None:
    flags = metrics.script_flags("палубный甲板 стоит", "the deck stands")
    assert flags["mixed_script_tokens"] == 1
    assert flags["cyrillic_ratio"] == pytest.approx(13 / 15, abs=1e-4)
    assert flags["source_leak_lines"] == 0
    assert flags["length_ratio"] == pytest.approx(16 / 15, abs=1e-4)


def test_script_flags_counts_a_copied_source_line() -> None:
    flags = metrics.script_flags(
        "The deck stands\nпалуба и мачта", "The deck stands\nпалуба и мачта"
    )
    assert flags["source_leak_lines"] == 2
    assert flags["mixed_script_tokens"] == 0


def test_script_flags_without_letters() -> None:
    flags = metrics.script_flags("123 456", "")
    assert flags["cyrillic_ratio"] == 0.0
    assert flags["mixed_script_tokens"] == 0
    assert flags["source_leak_lines"] == 0
    assert flags["length_ratio"] == 0.0


# --- script leaks (T616) ---------------------------------------------------


def test_script_leaks_standalone_ideograph_is_not_a_mixed_token() -> None:
    """`mixed_script_tokens` needs a whitespace token; a standalone ideograph scores there 0."""
    text = "Он открыл 甲 дверь."
    audit = metrics.script_leaks(text)
    assert audit.total == 1
    assert audit.counts["cjk_ideograph"] == 1
    assert audit.first is not None
    assert audit.first.kind == "cjk_ideograph"
    assert audit.first.char == "甲"
    assert "甲" in audit.first.context


def test_script_leaks_replacement_and_control_classes() -> None:
    replacement = metrics.script_leaks("текст� ещё")
    assert replacement.counts["replacement"] == 1
    assert replacement.first is not None and replacement.first.kind == "replacement"

    control = metrics.script_leaks("текст\x07 ещё")
    assert control.counts["control"] == 1
    assert control.first is not None and control.first.kind == "control"


def test_script_leaks_ignores_newline_tab_and_carriage_return() -> None:
    """A normal multi-line reply must stay clean: those three are not control characters."""
    audit = metrics.script_leaks("Первая строка.\nВторая строка.\r\n\tТретья.")
    assert audit.total == 0
    assert audit.first is None


def test_script_leaks_clean_russian_with_a_latin_brand_is_clean() -> None:
    audit = metrics.script_leaks("Он включил Revox A77 и прислушался.")
    assert audit.total == 0
    assert all(count == 0 for count in audit.counts.values())


def test_script_leaks_counts_each_class_and_keeps_the_first_hit() -> None:
    text = "Надий的手指 甲 � \x07"
    audit = metrics.script_leaks(text)
    assert audit.counts["cjk_ideograph"] == 4
    assert audit.counts["replacement"] == 1
    assert audit.counts["control"] == 1
    assert audit.total == 6
    assert audit.first is not None
    assert audit.first.index == text.index("的")
    assert len(audit.first.context) <= 60


def test_script_leaks_context_is_about_sixty_characters() -> None:
    text = "а" * 100 + "甲" + "б" * 100
    audit = metrics.script_leaks(text)
    assert audit.first is not None
    assert 50 <= len(audit.first.context) <= 60
    assert "甲" in audit.first.context



# --- glossary -------------------------------------------------------------


def test_glossary_hits_hit_miss_and_no_terms() -> None:
    terms = [{"src": "deck", "tgt": "палуба"}, {"src": "mast", "tgt": "мачта"}]
    assert metrics.glossary_hits("палуба и всё", terms) == 0.5
    assert metrics.glossary_hits("палуба и мачта", terms) == 1.0
    assert metrics.glossary_hits("ничего", terms) == 0.0
    assert metrics.glossary_hits("палуба", []) is None


# --- judge parsing --------------------------------------------------------


def test_parse_judge_clean_json() -> None:
    assert metrics.parse_judge('{"fidelity": 4, "fluency": 5}') == {
        "fidelity": 4,
        "fluency": 5,
    }


def test_parse_judge_fenced_and_chatty() -> None:
    fenced = '```json\n{"fidelity": 3, "fluency": 4}\n```'
    assert metrics.parse_judge(fenced) == {"fidelity": 3, "fluency": 4}
    chatty = 'Sure! Here is my rating: {"fidelity": 5, "fluency": 5} Done.'
    assert metrics.parse_judge(chatty) == {"fidelity": 5, "fluency": 5}


def test_parse_judge_string_and_integral_float_scores() -> None:
    assert metrics.parse_judge('{"fidelity": "4", "fluency": 5.0}') == {
        "fidelity": 4,
        "fluency": 5,
    }


def test_parse_judge_ignores_braces_inside_strings() -> None:
    text = '{"fidelity": 4, "fluency": 5, "note": "a } brace"}'
    assert metrics.parse_judge(text) == {"fidelity": 4, "fluency": 5}


def test_parse_judge_rejects_out_of_range_missing_and_garbage() -> None:
    assert metrics.parse_judge('{"fidelity": 6, "fluency": 3}') is None
    assert metrics.parse_judge('{"fidelity": 0, "fluency": 3}') is None
    assert metrics.parse_judge('{"fidelity": 4}') is None
    assert metrics.parse_judge("no json here") is None
    assert metrics.parse_judge('{"fidelity": true, "fluency": 3}') is None
