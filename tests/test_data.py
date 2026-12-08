"""Tests for msft.data: reading, normalisation, filtering, dedupe and deterministic splits."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msft.config import DataCfg, MsftError, RunConfig  # noqa: E402
from msft.data import (  # noqa: E402
    build_dataset,
    iter_records,
    normalize_record,
    render_chat,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MESSAGES = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]


def cfg_for(tmp_path: Path, input_path: Path | str = FIXTURES, **data: Any) -> RunConfig:
    """Build a RunConfig that reads input_path and writes under tmp_path."""
    return RunConfig(
        name="test",
        data=DataCfg(input=str(input_path), **data),
        base_dir=str(tmp_path),
        output_dir="out",
    )


def write_jsonl(path: Path, records: list[dict]) -> Path:
    """Write records as JSONL, UTF-8, one object per line."""
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    return path


def digest_of(record: dict) -> str:
    """Recompute the documented dedupe/split digest independently of the module."""
    payload = json.dumps(
        record["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file back into dicts."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# --------------------------------------------------------------------------- reading


def test_iter_records_reads_jsonl_file() -> None:
    records = list(iter_records(FIXTURES / "book_pairs.jsonl"))
    assert len(records) == 4
    assert records[0]["source"] == "translate"
    assert "reply" in records[0]


def test_iter_records_reads_json_array() -> None:
    records = list(iter_records(FIXTURES / "array.json"))
    assert len(records) == 3
    assert records[0]["source"] == "array/translate"


def test_iter_records_walks_directory_recursively() -> None:
    records = list(iter_records(FIXTURES))
    # 17 training fixtures + the 2 W4 eval cases under fixtures/w4-cases/.
    assert len(records) == 19
    assert all(isinstance(r, dict) for r in records)


def test_iter_records_skips_other_suffixes(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("not a record", encoding="utf-8")
    write_jsonl(tmp_path / "one.jsonl", [{"user": "u", "reply": "a"}])
    assert len(list(iter_records(tmp_path))) == 1


def test_iter_records_rejects_unknown_file_type(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(MsftError, match=r"must be \.jsonl or \.json"):
        list(iter_records(path))


def test_iter_records_reports_bad_json_with_line_number(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"user": "u", "reply": "a"}\n{broken\n', encoding="utf-8")
    with pytest.raises(MsftError, match=r"bad\.jsonl:2: invalid JSON"):
        list(iter_records(path))


def test_iter_records_missing_path(tmp_path: Path) -> None:
    with pytest.raises(MsftError, match="data input not found"):
        list(iter_records(tmp_path / "nope"))


# ----------------------------------------------------------------------- normalising


def test_normalize_fields_builds_messages() -> None:
    record = normalize_record(
        {"system": "s", "user": "u", "reply": "a", "source": "book", "prompt_hash": "deadbeef"}
    )
    assert record == {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
        ],
        "source": "book",
    }


def test_normalize_without_system_and_without_source() -> None:
    assert normalize_record({"user": "u", "reply": "a"}) == {
        "messages": MESSAGES,
        "source": "",
    }


def test_normalize_drops_empty_and_unknown_turns_but_keeps_tool_results() -> None:
    raw = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "   "},
            {"role": "developer", "content": "ignored"},
            {"role": "tool", "content": "call"},
            {"role": " ASSISTANT ", "content": "a"},
        ]
    }
    assert normalize_record(raw) == {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "tool", "content": "call"},
            {"role": "assistant", "content": "a"},
        ],
        "source": "",
    }


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"system": "s"},
        {"user": "u"},
        {"reply": "a"},
        {"messages": []},
        {"messages": "not a list"},
        {"user": "u", "reply": "  \n\t "},
        {"user": "u", "reply": "```python\n```"},
        {"notes": "unknown shape"},
    ],
)
def test_normalize_rejects_unusable_records(raw: dict) -> None:
    assert normalize_record(raw) is None


def test_normalize_rejects_non_dict() -> None:
    assert normalize_record(["user", "assistant"]) is None  # type: ignore[arg-type]


def test_normalize_keeps_fence_with_code_body() -> None:
    raw = {"user": "u", "reply": "```python\nprint('hi')\n```"}
    assert normalize_record(raw) is not None


def test_normalize_falls_back_to_fields_when_messages_are_empty() -> None:
    raw = {"messages": [], "user": "u", "reply": "a"}
    assert normalize_record(raw) == {"messages": MESSAGES, "source": ""}


# -------------------------------------------------------------------------- stats


def test_build_dataset_dry_run_stats(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path, val_ratio=0.34)
    stats = build_dataset(cfg)
    # 17 training fixtures plus the 2 W4 eval cases, which carry no trainable turn.
    assert stats.records_in == 19
    assert stats.records_out == 8
    assert stats.dropped == {
        "code_fence": 1,
        "duplicate": 1,
        "no_assistant": 4,
        "no_messages": 2,
        "no_user": 2,
        "too_short": 1,
    }
    assert stats.train + stats.val == stats.records_out
    assert stats.train > 0
    assert stats.val > 0
    assert stats.approx_tokens == math.ceil(stats.chars / 3.2)
    assert stats.approx_tokens_method == "ceil(chars/3.2)"
    assert sum(stats.sources.values()) == stats.records_out
    assert not cfg.dataset_path.exists()


def test_build_dataset_execute_writes_same_stats(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path, val_ratio=0.34)
    dry = build_dataset(cfg)
    stats = build_dataset(cfg, execute=True)
    assert stats.to_dict() == dry.to_dict()

    out = cfg.dataset_path
    train = read_jsonl(out / "train.jsonl")
    val = read_jsonl(out / "val.jsonl")
    assert len(train) == stats.train
    assert len(val) == stats.val
    assert len(train) + len(val) == stats.records_out == 8

    on_disk = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert on_disk == stats.to_dict()


def test_split_is_deterministic_by_hash(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path, val_ratio=0.34)
    build_dataset(cfg, execute=True)
    train = read_jsonl(cfg.dataset_path / "train.jsonl")
    val = read_jsonl(cfg.dataset_path / "val.jsonl")

    for bucket in (train, val):
        digests = [digest_of(record) for record in bucket]
        assert digests == sorted(digests)

    again = cfg_for(tmp_path / "again", val_ratio=0.34)
    build_dataset(again, execute=True)
    assert read_jsonl(again.dataset_path / "train.jsonl") == train
    assert read_jsonl(again.dataset_path / "val.jsonl") == val


@pytest.mark.parametrize("val_ratio", [0.0, 0.1, 0.5, 0.9, 1.0])
def test_windows_of_one_passage_land_on_the_same_side(
    tmp_path: Path, val_ratio: float
) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    # p1-3 and p4 touch, so they merge into one passage and cannot be split.
    write_jsonl(
        data_dir / "records.jsonl",
        [
            {"user": "first", "reply": "a" * 80, "source": "book1/chapter-1.en.md#p1-3"},
            {"user": "second", "reply": "b" * 80, "source": "book1/chapter-1.en.md#p4"},
        ],
    )

    stats = build_dataset(cfg_for(tmp_path, data_dir, val_ratio=val_ratio))
    assert (stats.train, stats.val) in ((2, 0), (0, 2))


@pytest.mark.parametrize("val_ratio", [0.5, 0.9, 0.95])
def test_overlapping_windows_are_merged_into_one_group(
    tmp_path: Path, val_ratio: float
) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    # p11 sits inside p7-11, so both share a group even though their own digests differ:
    # unmerged, ratio 0.5 would put one on each side.
    write_jsonl(
        data_dir / "records.jsonl",
        [
            {"user": "wide", "reply": "a" * 80, "source": "book1/chapter-1.en.md#p7-11"},
            {"user": "narrow", "reply": "b" * 80, "source": "book1/chapter-1.en.md#p11"},
        ],
    )

    stats = build_dataset(cfg_for(tmp_path, data_dir, val_ratio=val_ratio))
    assert (stats.train, stats.val) in ((2, 0), (0, 2))


def test_different_chapters_can_land_on_different_sides(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    write_jsonl(
        data_dir / "records.jsonl",
        [
            {"user": "first", "reply": "a" * 80, "source": "book1/chapter-1.en.md#p0"},
            {"user": "second", "reply": "b" * 80, "source": "book1/chapter-2.en.md#p0"},
        ],
    )

    stats = build_dataset(cfg_for(tmp_path, data_dir, val_ratio=0.35))
    assert (stats.train, stats.val) == (1, 1)


def test_source_without_a_window_gets_a_stable_side(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    write_jsonl(
        data_dir / "records.jsonl",
        [
            {"user": "no source", "reply": "a" * 80},
            {"user": "blank source", "reply": "b" * 80, "source": "   "},
            {"user": "window only", "reply": "c" * 80, "source": "#p7-9"},
        ],
    )

    first = cfg_for(tmp_path, data_dir, val_ratio=0.5)
    first.output_dir = "run_a"
    second = cfg_for(tmp_path, data_dir, val_ratio=0.5)
    second.output_dir = "run_b"
    first_stats = build_dataset(first, execute=True)
    second_stats = build_dataset(second, execute=True)

    assert first_stats.to_dict() == second_stats.to_dict()
    assert first_stats.train + first_stats.val == 3
    for name in ("train.jsonl", "val.jsonl"):
        left = (first.dataset_path / name).read_bytes()
        right = (second.dataset_path / name).read_bytes()
        assert left == right


def test_empty_val_split_names_the_ratio_and_group_count(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    write_jsonl(
        data_dir / "records.jsonl",
        [
            {"user": "first", "reply": "a" * 80, "source": "book1/chapter-1.en.md#p0-2"},
            {"user": "second", "reply": "b" * 80, "source": "book1/chapter-1.en.md#p2"},
        ],
    )

    # Both windows merge into passage p0-2, whose digest fraction is above 0.5, so no group
    # reaches val. A 138/0 build must not pass silently.
    with pytest.warns(UserWarning, match=r"val split is empty at val_ratio=0.5.*1 passage group"):
        build_dataset(cfg_for(tmp_path, data_dir, val_ratio=0.5))


def test_build_is_byte_identical_across_runs(tmp_path: Path) -> None:
    first = cfg_for(tmp_path, val_ratio=0.34)
    first.output_dir = "run_a"
    second = cfg_for(tmp_path, val_ratio=0.34)
    second.output_dir = "run_b"
    build_dataset(first, execute=True)
    build_dataset(second, execute=True)

    for name in ("train.jsonl", "val.jsonl", "stats.json"):
        left = (first.dataset_path / name).read_bytes()
        right = (second.dataset_path / name).read_bytes()
        assert left == right


def test_val_ratio_extremes(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    records = [{"user": f"u{i}", "reply": "a" * 80} for i in range(6)]
    write_jsonl(data_dir / "records.jsonl", records)

    all_train = build_dataset(cfg_for(tmp_path, data_dir, val_ratio=0.0))
    assert (all_train.train, all_train.val) == (6, 0)

    all_val = build_dataset(cfg_for(tmp_path, data_dir, val_ratio=1.0))
    assert (all_val.train, all_val.val) == (0, 6)


def test_dedupe_uses_normalised_messages(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    good = {"user": "u", "reply": "a" * 80, "source": "first"}
    write_jsonl(
        data_dir / "records.jsonl",
        [good, {**good, "source": "second"}, {"user": "v", "reply": "b" * 80}],
    )

    deduped = build_dataset(cfg_for(tmp_path, data_dir, val_ratio=0.0))
    assert deduped.records_out == 2
    assert deduped.dropped == {"duplicate": 1}

    kept = build_dataset(cfg_for(tmp_path, data_dir, val_ratio=0.0, dedupe=False))
    assert kept.records_out == 3
    assert "duplicate" not in kept.dropped


def test_char_bounds_are_inclusive_and_reported(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    write_jsonl(
        data_dir / "records.jsonl",
        [
            {"user": "u", "reply": "x" * 10},
            {"user": "u", "reply": "y" * 60},
            {"user": "u", "reply": "z" * 30},
        ],
    )

    cfg = cfg_for(tmp_path, data_dir, val_ratio=0.0, min_chars=10, max_chars=60)
    assert build_dataset(cfg).records_out == 3

    too_short = build_dataset(cfg_for(tmp_path, data_dir, val_ratio=0.0, min_chars=11))
    assert too_short.records_out == 2
    assert too_short.dropped == {"too_short": 1}

    too_long = build_dataset(
        cfg_for(tmp_path, data_dir, val_ratio=0.0, min_chars=1, max_chars=59)
    )
    assert too_long.records_out == 2
    assert too_long.dropped == {"too_long": 1}


def test_max_tokens_filter(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    write_jsonl(data_dir / "records.jsonl", [{"user": "u" * 10, "reply": "a" * 100}])

    assert build_dataset(cfg_for(tmp_path, data_dir, max_tokens=35)).records_out == 1
    dropped = build_dataset(cfg_for(tmp_path, data_dir, max_tokens=34))
    assert dropped.records_out == 0
    assert dropped.dropped == {"too_many_tokens": 1}


def test_empty_input_is_an_error(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    with pytest.raises(MsftError, match="no records found"):
        build_dataset(cfg_for(tmp_path, data_dir))


def test_relative_input_is_resolved_against_base_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    write_jsonl(data_dir / "records.jsonl", [{"user": "u", "reply": "a" * 80}])
    cfg = RunConfig(name="test", data=DataCfg(input="raw"), base_dir=str(tmp_path))
    assert build_dataset(cfg).records_out == 1


# ---------------------------------------------------------------------- rendering


def test_render_chat_uses_plain_role_markers() -> None:
    rendered = render_chat(
        {
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"},
            ]
        }
    )
    assert rendered == "<|system|>\ns\n<|user|>\nu\n<|assistant|>\na"


def test_render_chat_accepts_raw_fields_and_empty_records() -> None:
    assert render_chat({"user": "u", "reply": "a"}) == "<|user|>\nu\n<|assistant|>\na"
    assert render_chat({}) == ""

# ------------------------------------------------------------------- agentic efficiency


def _agentic(source: str, text: str, efficiency: dict | None = None, *, meta: bool = False) -> dict:
    """One OpenAI-shaped agent record, optionally carrying `at corpus` efficiency."""
    record: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": "fix the bug"},
            {"role": "assistant", "content": text},
        ],
        "source": source,
    }
    if efficiency is not None:
        if meta:
            record["meta"] = {"efficiency": efficiency}
        else:
            record["efficiency"] = efficiency
    return record


CLEAN = {
    "out_tokens": 100,
    "tool_calls": 4,
    "repeat_calls": 0,
    "repeat_ratio": 0.0,
    "clean_end": True,
}
REPEATY = {
    "out_tokens": 900,
    "tool_calls": 10,
    "repeat_calls": 5,
    "repeat_ratio": 0.5,
    "clean_end": True,
}
CUT = {
    "out_tokens": 4096,
    "tool_calls": 2,
    "repeat_calls": 0,
    "repeat_ratio": 0.0,
    "clean_end": False,
}


def test_agentic_efficiency_gate_drops_unclean_and_repeating_sessions(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_jsonl(
        corpus / "records.jsonl",
        [
            _agentic("sessions/a.jsonl#1", "fixed it", CLEAN),
            _agentic("sessions/b.jsonl#1", "fixed it", REPEATY),
            _agentic("sessions/c.jsonl#1", "partial", CUT),
            _agentic("sessions/d.jsonl#1", "legacy export, unmeasured"),
        ],
    )
    cfg = cfg_for(
        tmp_path,
        input_path=corpus,
        min_chars=0,
        max_chars=10_000,
        val_ratio=0.0,
        agentic_require_clean_end=True,
        agentic_max_repeat_ratio=0.2,
    )
    stats = build_dataset(cfg)

    assert stats.records_in == 4
    # The unmeasured record passes: unknown is not a violation.
    assert stats.records_out == 2
    assert stats.dropped == {"repeated_calls": 1, "unclean_session": 1}
    assert stats.efficiency == {
        "sessions": 1,
        "out_tokens": 100,
        "mean_out_tokens": 100.0,
        "mean_repeat_ratio": 0.0,
        "unclean_sessions": 0,
    }


def test_agentic_efficiency_is_off_by_default_and_reads_the_v1_meta_shape(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_jsonl(
        corpus / "records.jsonl",
        [
            _agentic("sessions/a.jsonl#1", "fixed it, clean session", CLEAN, meta=True),
            _agentic("sessions/b.jsonl#1", "fixed it, looping session", REPEATY, meta=True),
            _agentic("sessions/c.jsonl#1", "partial edit, cut at the output cap", CUT, meta=True),
        ],
    )
    stats = build_dataset(cfg_for(tmp_path, input_path=corpus, min_chars=0, val_ratio=0.0))
    assert stats.records_out == 3
    assert "unclean_session" not in stats.dropped
    assert stats.efficiency["sessions"] == 3
    assert stats.efficiency["unclean_sessions"] == 1
    assert stats.efficiency["out_tokens"] == 100 + 900 + 4096


# ------------------------------------------------------------ exclusion and val coverage


def row_for(user: str, source: str, reply: str = "r" * 80) -> dict:
    """One raw corpus row in the user/reply/source shape the builder accepts."""
    return {"user": user, "reply": reply, "source": source}


def ruler_corpus(tmp_path: Path) -> tuple[Path, Path, set[str]]:
    """A five-protocol corpus plus its exclusion directory, shaped like the W4 ruler.

    One file per protocol: the split groups records by the corpus file they came from, so a
    single `records.jsonl` would collapse all five protocols into one group.
    """
    corpus = tmp_path / "corpus"
    cases = tmp_path / "cases"
    corpus.mkdir()
    cases.mkdir()
    files = {
        "summarize": "summarize.jsonl",
        "ner": "ner.jsonl",
        "proofread": "book1-proofread-v1.jsonl",
        "typofix": "book1-typofix-v1.jsonl",
        "translate": "book1-parallel-v3.jsonl",
    }
    sources = {
        "summarize": ["summarize"] * 3,
        "ner": ["ner"] * 3,
        "proofread": ["proofread"] * 3,
        "typofix": ["typofix"] * 3,
        "translate": [
            "book1/chapter-1.en.md#p0",
            "book1/chapter-1.en.md#p2",
            "book1/chapter-1.en.md#p4",
        ],
    }
    excluded: set[str] = set()
    per_file: dict[str, list[dict]] = {name: [] for name in files.values()}
    for protocol, protocol_sources in sources.items():
        case_user = f"{protocol} ruler case"
        excluded.add(case_user)
        per_file[files[protocol]].append(row_for(case_user, protocol_sources[0]))
        for index in (1, 2):
            per_file[files[protocol]].append(
                row_for(f"{protocol} keep {index}", protocol_sources[index])
            )
    for name, rows in per_file.items():
        write_jsonl(corpus / name, rows)
    for protocol in ("summarize", "ner", "proofread", "translate"):
        write_jsonl(cases / f"{protocol}.jsonl", [{"user": f"{protocol} ruler case"}])
    # The weekend ruler names its prompt `prompt`, not `user`.
    write_jsonl(cases / "typofix.jsonl", [{"prompt": "typofix ruler case"}])
    return corpus, cases, excluded


def users_of(rows: list[dict]) -> set[str]:
    """The first user turn text of each normalised record."""
    return {
        next(m["content"] for m in record["messages"] if m["role"] == "user")
        for record in rows
    }


def test_exclusion_removes_ruler_cases_and_val_covers_every_protocol(tmp_path: Path) -> None:
    corpus, cases, excluded = ruler_corpus(tmp_path)
    cfg = cfg_for(tmp_path, corpus, val_ratio=0.5, exclude_cases=str(cases))
    stats = build_dataset(cfg, execute=True)

    assert stats.dropped == {"excluded_case": 5}
    assert stats.records_out == 10

    train = read_jsonl(cfg.dataset_path / "train.jsonl")
    val = read_jsonl(cfg.dataset_path / "val.jsonl")
    assert excluded.isdisjoint(users_of(train))
    assert excluded.isdisjoint(users_of(val))

    val_sources = {record["source"].split("#", 1)[0] for record in val}
    assert val_sources == {
        "summarize",
        "ner",
        "proofread",
        "typofix",
        "book1/chapter-1.en.md",
    }


def test_a_record_overlapping_a_case_prompt_on_either_side_is_excluded(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    cases = tmp_path / "cases"
    corpus.mkdir()
    cases.mkdir()
    case_text = "the harbour keeper counted every crate before dawn"
    write_jsonl(
        corpus / "book1-typofix-v1.jsonl",
        [
            row_for(f"Preamble sentence. {case_text}, and then he slept.", "book1/typofix#b1"),
            row_for(f"{case_text} and nothing else happened that night at all", "book1/typofix#b2"),
            row_for("an unrelated paragraph about the fog and the pier", "book1/typofix#b3"),
        ],
    )
    write_jsonl(cases / "typofix.jsonl", [{"prompt": case_text}])

    cfg = cfg_for(tmp_path, corpus, val_ratio=0.0, exclude_cases=str(cases))
    stats = build_dataset(cfg, execute=True)

    assert stats.dropped == {"excluded_case": 2}
    remaining = users_of(read_jsonl(cfg.dataset_path / "train.jsonl"))
    assert remaining == {"an unrelated paragraph about the fog and the pier"}


def test_context_marker_drops_every_count_over_a_held_out_chapter(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_jsonl(
        corpus / "book1-summaries-v1.jsonl",
        [
            row_for("# Chapter 4: The Pier\nExactly 6 bullets about the pier.", "book1#p1"),
            row_for("# Chapter 4: The Pier\nExactly 10 bullets about the pier.", "book1#p2"),
            row_for("# Chapter 45: The Rope\nExactly 6 bullets about the rope.", "book1#p3"),
            row_for("# Chapter 5: The Fog\nExactly 6 bullets about the fog.", "book1#p4"),
        ],
    )

    cfg = cfg_for(tmp_path, corpus, val_ratio=0.0, exclude_context_markers=["# Chapter 4:"])
    stats = build_dataset(cfg, execute=True)

    assert stats.dropped == {"excluded_context": 2}
    remaining = users_of(read_jsonl(cfg.dataset_path / "train.jsonl"))
    assert remaining == {
        "# Chapter 45: The Rope\nExactly 6 bullets about the rope.",
        "# Chapter 5: The Fog\nExactly 6 bullets about the fog.",
    }


def test_context_marker_and_exclude_cases_report_their_own_counters(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    cases = tmp_path / "cases"
    corpus.mkdir()
    cases.mkdir()
    write_jsonl(
        corpus / "book1-summaries-v1.jsonl",
        [
            row_for("# Chapter 4: The Pier\nExactly 10 bullets about the pier.", "book1#p1"),
            row_for("a ruler case the model must never train on", "book1#p2"),
            row_for("# Chapter 6: The Light\nExactly 6 bullets about the light.", "book1#p3"),
        ],
    )
    write_jsonl(cases / "summarize.jsonl", [{"user": "a ruler case the model must never train on"}])

    cfg = cfg_for(
        tmp_path,
        corpus,
        val_ratio=0.0,
        exclude_cases=str(cases),
        exclude_context_markers=["# Chapter 4:"],
    )
    stats = build_dataset(cfg, execute=True)

    assert stats.dropped == {"excluded_case": 1, "excluded_context": 1}
    remaining = users_of(read_jsonl(cfg.dataset_path / "train.jsonl"))
    assert remaining == {"# Chapter 6: The Light\nExactly 6 bullets about the light."}


def test_blank_context_marker_is_rejected() -> None:
    from msft.config import validate_config

    with pytest.raises(MsftError, match="exclude_context_markers"):
        validate_config(cfg_for(Path("/tmp"), exclude_context_markers=["# Chapter 4:", "   "]))


def test_unset_exclusion_preserves_the_digest_split(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    rows = [row_for(f"legacy {index}", "") for index in range(8)]
    write_jsonl(corpus / "records.jsonl", rows)

    cfg = cfg_for(tmp_path, corpus, val_ratio=0.5)
    stats = build_dataset(cfg, execute=True)
    assert stats.dropped == {}

    ordered = sorted(
        (normalize_record(raw) for raw in rows),
        key=lambda record: (
            digest_of(record),
            record["source"],
            json.dumps(record["messages"], ensure_ascii=False, sort_keys=True),
        ),
    )
    legacy_val = [
        record
        for record in ordered
        if int(digest_of(record)[:8], 16) / float(1 << 32) < 0.5
    ]
    legacy_train = [record for record in ordered if record not in legacy_val]

    assert read_jsonl(cfg.dataset_path / "val.jsonl") == legacy_val
    assert read_jsonl(cfg.dataset_path / "train.jsonl") == legacy_train


def test_blank_exclude_cases_is_rejected() -> None:
    from msft.config import validate_config

    with pytest.raises(MsftError, match="exclude_cases"):
        validate_config(cfg_for(Path("/tmp"), exclude_cases="   "))


def test_missing_exclude_cases_path_is_an_error(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_jsonl(corpus / "records.jsonl", [row_for("u", "")])
    cfg = cfg_for(tmp_path, corpus, exclude_cases=str(tmp_path / "absent"))
    with pytest.raises(MsftError, match="exclude_cases not found"):
        build_dataset(cfg)


def test_agentic_repeat_ratio_is_validated() -> None:
    from msft.config import validate_config

    with pytest.raises(MsftError, match="agentic_max_repeat_ratio"):
        validate_config(cfg_for(Path("/tmp"), agentic_max_repeat_ratio=1.5))

