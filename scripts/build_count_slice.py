#!/usr/bin/env python3
"""Build the count-spread summarize slice from one N=10 source plus per-count teacher exports.

    .venv/bin/python scripts/build_count_slice.py \
        --base data/slices/w7/v7/summaries.jsonl \
        --count 6:data/summaries-count6/summaries.jsonl \
        --count 15:data/summaries-count15/summaries.jsonl \
        --out data/slices/w10/summaries.jsonl

`--base` rows keep their `messages` byte-identical and only gain `requested_items`. Each `--count`
argument is `<items>:<path>`, one teacher export per count: its rows carry one row per prompt, so
each is repeated `--repeats` times to match the base slice's copies per prompt. The count is stated
here as well: a source that already declares `requested_items` must agree with it, and a source that
does not still lands on the right count. Exits non-zero unless each source covers the same number of
distinct prompts and every assistant target carries exactly its requested number of `- ` bullets.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

BASE_COUNT = 10
REPEATS = 6


def read_jsonl(path: Path) -> list[dict]:
    """Every non-blank line of `path` as a dict."""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def bullet_lines(text: str) -> list[str]:
    """The target's bullet lines, using the format the prompt asks for."""
    return [line for line in text.splitlines() if line.startswith("- ")]


COUNT_IN_PROMPT = re.compile(r"exactly \d+")


def prompt_key(row: dict) -> str:
    """The row's passage, with its requested count normalised away."""
    return COUNT_IN_PROMPT.sub("exactly N", row["messages"][1]["content"])


def with_requested_items(row: dict, count: int) -> dict:
    """A copy of `row` that carries the count its target was written for."""
    extra = set(row) - {"messages", "requested_items"}
    if extra:
        raise ValueError(f"unexpected keys in a source row: {sorted(extra)}")
    declared = row.get("requested_items")
    if declared is not None and declared != count:
        raise ValueError(f"row declares requested_items={declared}, source says {count}")
    return {"messages": row["messages"], "requested_items": count}


def check_source(name: str, rows: list[dict], count: int) -> None:
    """Refuse a source whose targets do not carry the bullets its count asks for."""
    if not rows:
        raise ValueError(f"{name}: no rows")
    for index, row in enumerate(rows):
        bullets = bullet_lines(row["messages"][2]["content"])
        if len(bullets) != count:
            raise ValueError(
                f"{name}: row {index} requests {count} items and carries {len(bullets)} bullets"
            )
    print(f"{name}: {len(rows)} rows, {len({prompt_key(row) for row in rows})} distinct prompts")


def build_slice(
    base_rows: list[dict],
    count_sources: list[tuple[int, str, list[dict]]],
    *,
    base_count: int = BASE_COUNT,
    repeats: int = REPEATS,
) -> tuple[list[dict], dict]:
    """The count slice and its accounting; raises ValueError when a source is unusable."""
    if not count_sources:
        raise ValueError("no --count source: the slice would have one count")
    check_source("base", base_rows, base_count)
    for count, name, rows in count_sources:
        check_source(name, rows, count)
    expected_prompts = {prompt_key(row) for row in base_rows}
    for _count, name, rows in count_sources:
        keys = {prompt_key(row) for row in rows}
        if keys != expected_prompts:
            raise ValueError(
                f"{name}: {len(keys)} distinct prompts, base has {len(expected_prompts)}; "
                "the slice must cover the same passages at every count"
            )
    slice_rows: list[dict] = [with_requested_items(row, base_count) for row in base_rows]
    for count, _name, rows in count_sources:
        for row in rows:
            slice_rows.extend(with_requested_items(row, count) for _ in range(repeats))
    distribution: dict[int, int] = {}
    for row in slice_rows:
        distribution[row["requested_items"]] = distribution.get(row["requested_items"], 0) + 1
        bullets = bullet_lines(row["messages"][2]["content"])
        if len(bullets) != row["requested_items"]:
            requested = row["requested_items"]
            raise ValueError(f"slice row carries {len(bullets)} bullets, not {requested}")
    return slice_rows, {"rows": len(slice_rows), "distribution": distribution}


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    """Write `rows` via a temp file in the same directory, then `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def parse_count_spec(value: str) -> tuple[int, Path]:
    """`<items>:<path>`, the count the export asked its teacher for."""
    items, separator, path = value.partition(":")
    if not separator or not path:
        raise argparse.ArgumentTypeError(f"expected <items>:<path>, got {value!r}")
    try:
        return int(items), Path(path)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"items is not an int in {value!r}") from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the count-spread summarize slice.")
    parser.add_argument("--base", type=Path, required=True, help="the N=10 slice to keep")
    parser.add_argument(
        "--count",
        type=parse_count_spec,
        action="append",
        default=[],
        metavar="ITEMS:PATH",
        help="one teacher export per count, repeatable",
    )
    parser.add_argument("--out", type=Path, required=True, help="the slice file to write")
    parser.add_argument("--base-count", type=int, default=BASE_COUNT)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_rows = read_jsonl(args.base)
    count_sources = [(count, str(path), read_jsonl(path)) for count, path in args.count]
    try:
        rows, accounting = build_slice(
            base_rows, count_sources, base_count=args.base_count, repeats=args.repeats
        )
    except (ValueError, KeyError, IndexError) as exc:
        print(f"REFUSE {exc}")
        return 2
    write_jsonl_atomic(args.out, rows)
    print(f"wrote {args.out}: {accounting['rows']} rows, distribution {accounting['distribution']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
