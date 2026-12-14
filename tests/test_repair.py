"""Tests for the deterministic sentence-end split: offline, no model, no recorded fixtures."""

from __future__ import annotations

import random
import re

import pytest

from msft.repair import split_merged_paragraphs

WORDS = (
    "дождь",
    "берег",
    "архив",
    "бумага",
    "коробка",
    "тележка",
    "навес",
    "камень",
    "перчатка",
    "папка",
    "карандаш",
    "прилив",
    "тетрадь",
    "библиотека",
    "наводнение",
    "лодка",
    "стекло",
    "башня",
    "термос",
    "бочка",
)

SOURCE = (
    "Дождь шёл с залива всё утро, и Фиона Доул приехала к двери погрузки на улице Фенвик.\n"
    "Надя встретила её под бетонным навесом с тележкой и куском пластика. Архив занимал "
    "подвал старой библиотеки Карнеги, и его запах поднимался по ступеням, чтобы встретить "
    "их: влажный камень, холодная бумага, химическое дыхание осушителей, работавших день и "
    "ночь."
)


def random_sentence(rng: random.Random, words: int) -> str:
    """One punctuation-terminated sentence of Cyrillic words."""
    return " ".join(rng.choice(WORDS) for _ in range(words)) + rng.choice(".!?")


def collapsed(text: str) -> str:
    """The text with every whitespace run replaced by one space."""
    return re.sub(r"\s+", " ", text)


def non_empty_lines(text: str) -> int:
    """Count the text's non-empty lines."""
    return sum(1 for line in text.splitlines() if line.strip())


@pytest.mark.parametrize("seed", range(8))
def test_matching_line_count_is_byte_identical(seed: int) -> None:
    rng = random.Random(seed)
    expected = rng.randint(1, 3)
    body = "\n".join(random_sentence(rng, rng.randint(5, 9)) for _ in range(expected))
    tail = '\n\n<terms>[{"term": "Gus", "ru": "Гас", "type": "character"}]</terms>'
    reply = body + tail if seed % 2 else body

    repaired, note = split_merged_paragraphs(reply, expected, SOURCE)

    assert repaired == reply
    if expected >= 2:
        assert note == "unchanged:count-matches"


@pytest.mark.parametrize("seed", range(12))
def test_repair_adds_one_line_and_keeps_the_text(seed: int) -> None:
    rng = random.Random(100 + seed)
    sentences = [random_sentence(rng, rng.randint(5, 9)) for _ in range(rng.randint(3, 8))]
    body = " ".join(sentences)
    reply = body

    repaired, note = split_merged_paragraphs(reply, 2, SOURCE)

    assert note.startswith("split@"), note
    assert non_empty_lines(repaired) == non_empty_lines(reply) + 1
    assert collapsed(repaired) == collapsed(reply)


@pytest.mark.parametrize("seed", range(6))
def test_no_sentence_end_means_no_change(seed: int) -> None:
    rng = random.Random(200 + seed)
    body = " ".join(rng.choice(WORDS) for _ in range(20))

    repaired, note = split_merged_paragraphs(body, 2, SOURCE)

    assert repaired == body
    assert note == "unchanged:no-sentence-end"


@pytest.mark.parametrize("seed", range(8))
def test_second_call_reports_the_count_match(seed: int) -> None:
    rng = random.Random(300 + seed)
    body = " ".join(random_sentence(rng, rng.randint(5, 9)) for _ in range(rng.randint(3, 8)))

    repaired, first_note = split_merged_paragraphs(body, 2, SOURCE)
    again, second_note = split_merged_paragraphs(repaired, 2, SOURCE)

    assert first_note.startswith("split@")
    assert again == repaired
    assert second_note == "unchanged:count-matches"


def test_split_lands_near_the_source_break_fraction() -> None:
    first = "Первый абзац источника заметно короче второго абзаца."
    second = " ".join(["слово"] * 30)
    source = f"{first}\n{second}"
    fraction = len(first) / (len(first) + len(second))
    assert 0.18 <= fraction <= 0.28

    rng = random.Random(11)
    body = " ".join(random_sentence(rng, 7) for _ in range(8))
    repaired, note = split_merged_paragraphs(body, 2, source)

    offset = int(note.split("@")[1])
    target = round(fraction * len(body))
    assert abs((offset - 1) - target) < 40
    assert repaired[offset] == "\n"


def test_terms_tail_survives_verbatim() -> None:
    body = " ".join(random_sentence(random.Random(5), 7) for _ in range(6))
    tail = '\n\n<terms>[{"term": "Gus", "ru": "Гас", "type": "character"}]</terms>'
    reply = body + tail

    repaired, note = split_merged_paragraphs(reply, 2, SOURCE)

    assert note.startswith("split@")
    assert repaired.endswith(tail)
    repaired_body = repaired[: len(repaired) - len(tail)]
    assert collapsed(repaired_body) == collapsed(body)


def test_missing_expected_count_and_source_change_nothing() -> None:
    body = " ".join(random_sentence(random.Random(9), 7) for _ in range(4))

    assert split_merged_paragraphs(body, None, SOURCE) == (body, "unchanged:no-expected")
    assert split_merged_paragraphs(body, 2, None) == (body, "unchanged:no-source")
    assert split_merged_paragraphs(body, 2, "Один абзац без второго.") == (
        body,
        "unchanged:no-source",
    )
