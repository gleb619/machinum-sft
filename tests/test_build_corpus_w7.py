"""Tests for the W7 corpus builder's typofix `keep` parameter."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

BUILDER = Path(__file__).resolve().parents[1] / "scripts" / "build_corpus_w7.py"
COMMITTED_TYPOFIX_KEEP = 46


def load_builder():
    spec = importlib.util.spec_from_file_location("build_corpus_w7", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chat_record(source: str, reply: str) -> dict:
    return {
        "source": source,
        "messages": [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "user request"},
            {"role": "assistant", "content": reply},
        ],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def make_union(root: Path, typofix_count: int = 134) -> Path:
    union = root / "union"
    union.mkdir(parents=True)
    write_jsonl(union / "summaries.jsonl", [chat_record("s0", "- a"), chat_record("s1", "- b")])
    write_jsonl(union / "ner.jsonl", [chat_record("n0", "[]")])
    write_jsonl(union / "book1-proofread-v1.jsonl", [chat_record("p0", "ok")])
    typofix = [
        chat_record(f"tf-{index:04d}", f"line {index}") for index in range(typofix_count)
    ]
    write_jsonl(union / "book1-typofix-v1.jsonl", typofix)
    return union


def file_digests(directory: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.glob("*.jsonl"))
    }


def test_typofix_keep_parameter(tmp_path: Path) -> None:
    builder = load_builder()
    union = make_union(tmp_path)
    translate = tmp_path / "v3.jsonl"
    write_jsonl(translate, [chat_record("t0", "translated")])

    typofix_rows = builder.read_jsonl(union / "book1-typofix-v1.jsonl")

    kept_all = builder.even_stride(typofix_rows, len(typofix_rows))
    assert len(kept_all) == 134
    assert [row["source"] for row in kept_all] == [row["source"] for row in typofix_rows]

    kept_default = builder.even_stride(typofix_rows, COMMITTED_TYPOFIX_KEEP)
    assert len(kept_default) == COMMITTED_TYPOFIX_KEEP

    again = builder.even_stride(typofix_rows, COMMITTED_TYPOFIX_KEEP)
    assert [row["source"] for row in kept_default] == [row["source"] for row in again]

    full = builder.build(
        union=union, translate=translate, out=tmp_path / "arm-134", typofix_keep=134
    )
    assert full["files"]["book1-typofix-v1.jsonl"] == 134
    assert full["files"]["summaries.jsonl"] == 2 * builder.REPEATS["summaries.jsonl"]

    stride = builder.build(
        union=union, translate=translate, out=tmp_path / "arm-46", typofix_keep=46
    )
    assert stride["files"]["book1-typofix-v1.jsonl"] == COMMITTED_TYPOFIX_KEEP

    builder.build(union=union, translate=translate, out=tmp_path / "arm-46-again", typofix_keep=46)
    assert file_digests(tmp_path / "arm-46") == file_digests(tmp_path / "arm-46-again")
