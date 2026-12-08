"""Build the W7 corpus: the W6 misc union rebalanced by supervised weight, plus the terms pair set.

Decisions, each recorded in MANIFEST.json:
- summaries: drop any bullet past the tenth, and the record with 11 bullets teaches 11 where the
  instruction says "exactly 10"; the product renders only the first `count` notes
  (`packages/tools/src/normalization/schema/summary.ts`, `postProcess`), so the trim mirrors
  what production renders.
- typofix: keep an even stride of 46 of 134 records; it holds 72.8 % of the W6 supervised
  tokens.
- repeats: summaries x6, ner x2, proofread x3 bring the three misc protocols to ~35 k
  supervised tokens each, against 35 k for the stride-reduced typofix set (measured in
  out/agent-reports/B-corpus).
- translate: all 138 v3 pairs, the only corpus that carries a <terms> block (0 of 203 union
  records do).

Usage: .venv/bin/python scripts/build_corpus_w7.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

UNION = Path("data/slices/w4/union")
TRANSLATE = Path("data/v3/book1-parallel-v3.jsonl")
OUT = Path("data/slices/w7/v7")

SUMMARY_LIMIT = 10
REPEATS = {"summaries.jsonl": 6, "ner.jsonl": 2, "book1-proofread-v1.jsonl": 3}
TYPOFIX_SOURCE = "book1-typofix-v1.jsonl"
TYPOFIX_KEEP = 46


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def assistant_index(record: dict) -> int:
    return next(i for i, m in enumerate(record["messages"]) if m["role"] == "assistant")


def trim_notes(record: dict) -> tuple[dict, int]:
    index = assistant_index(record)
    lines = record["messages"][index]["content"].split("\n")
    bullets = [i for i, line in enumerate(lines) if line.strip().startswith("- ")]
    if len(bullets) <= SUMMARY_LIMIT:
        return record, 0
    kept = lines[: bullets[SUMMARY_LIMIT - 1] + 1]
    while kept and not kept[-1].strip():
        kept.pop()
    messages = [dict(m) for m in record["messages"]]
    messages[index]["content"] = "\n".join(kept)
    return {**record, "messages": messages}, len(bullets) - SUMMARY_LIMIT


def even_stride(rows: list[dict], keep: int) -> list[dict]:
    if len(rows) <= keep:
        return list(rows)
    step = len(rows) / keep
    return [rows[int(i * step)] for i in range(keep)]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest: dict = {"source_sha256": {}, "files": {}, "decisions": []}
    output: dict[str, list[dict]] = {}

    for name, repeat in REPEATS.items():
        path = UNION / name
        rows = read_jsonl(path)
        manifest["source_sha256"][str(path)] = sha256(path)
        if name == "summaries.jsonl":
            trimmed, extras = [], 0
            for row in rows:
                record, dropped = trim_notes(row)
                trimmed.append(record)
                extras += dropped
            rows = trimmed
            manifest["decisions"].append(f"summaries: dropped {extras} trailing bullet line(s)")
        output[name] = rows * repeat
        manifest["decisions"].append(f"{name}: {len(rows)} x {repeat} = {len(rows) * repeat}")

    typofix_path = UNION / TYPOFIX_SOURCE
    typofix = read_jsonl(typofix_path)
    manifest["source_sha256"][str(typofix_path)] = sha256(typofix_path)
    typofix = sorted(typofix, key=lambda row: row.get("source", ""))
    kept_typofix = even_stride(typofix, TYPOFIX_KEEP)
    output[TYPOFIX_SOURCE] = kept_typofix
    manifest["decisions"].append(
        f"{TYPOFIX_SOURCE}: even stride {len(kept_typofix)} of {len(typofix)} by source"
    )

    translate = read_jsonl(TRANSLATE)
    manifest["source_sha256"][str(TRANSLATE)] = sha256(TRANSLATE)
    output["book1-parallel-v3.jsonl"] = translate
    manifest["decisions"].append(f"translate: {len(translate)} v3 pairs, all carry <terms>")

    for name, rows in output.items():
        write_jsonl(OUT / name, rows)
        manifest["files"][name] = len(rows)

    manifest["total_records"] = sum(manifest["files"].values())
    (OUT.parent / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for name, count in manifest["files"].items():
        print(f"{name:32s} {count:5d}")
    print(f"{'total':32s} {manifest['total_records']:5d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
