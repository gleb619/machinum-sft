#!/usr/bin/env python3
"""Scan prediction JSONL files for non-Russian script characters.

Usage: PYTHONPATH=src .venv/bin/python scripts/scan-scripts.py out

Walks ``*.jsonl`` under the root, sums ``metrics.script_leaks`` over every record's ``reply``,
and prints ``count path`` plus the first hit's context for each file that carries a hit. A file
that does not parse or carries no ``reply`` string is skipped, not counted as clean.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from msft.metrics import ScriptLeak, script_leaks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the directory to scan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory to walk for *.jsonl files")
    return parser.parse_args(argv)


def records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield every JSON object in a JSONL file, skipping blank and malformed lines."""
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            yield record


def scan_file(path: Path) -> tuple[int, ScriptLeak | None]:
    """Total leak characters in a file and the first hit across its records."""
    total = 0
    first: ScriptLeak | None = None
    for record in records(path):
        reply = record.get("reply")
        if not isinstance(reply, str):
            continue
        audit = script_leaks(reply)
        total += audit.total
        if first is None and audit.first is not None:
            first = audit.first
    return total, first


def main(argv: list[str] | None = None) -> int:
    """Scan the tree and print one line per file with a hit, then the total."""
    args = parse_args(argv)
    files = sorted(args.root.rglob("*.jsonl"))
    files_with_hits = 0
    characters = 0
    for path in files:
        total, first = scan_file(path)
        if total == 0:
            continue
        files_with_hits += 1
        characters += total
        print(f"{total} {path}")
        if first is not None:
            print(f"    {first.kind} at offset {first.index}: {first.context!r}")
    print(f"total: {len(files)} file(s), {files_with_hits} with hits, {characters} character(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
