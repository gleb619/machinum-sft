"""Prove the sentence-end repair over recorded translate predictions, offline.

Usage: PYTHONPATH=src .venv/bin/python scripts/prove-repair.py \\
    --predictions out/ruler/<run>/w10-heldout50/probe-predictions.jsonl \\
    --predictions out/ruler/<run>/w11-heldout50/probe-predictions.jsonl [--json]
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from msft.evaluate import _evaluate_case, run_gates
from msft.repair import split_merged_paragraphs

GATE_ORDER = ("line_parity", "terms_block", "second_line_content", "schema_validity")
BODY_TERMS_OPENER = "<terms>"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the prediction files and the optional JSON switch."""
    parser = argparse.ArgumentParser(description="Grade recorded replies with and without repair.")
    parser.add_argument("--predictions", action="append", required=True, type=Path)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into records."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def body_region(reply: str) -> str:
    """The raw reply up to the last ``<terms>`` opener."""
    cut = reply.rfind(BODY_TERMS_OPENER)
    return reply if cut < 0 else reply[:cut]


def non_whitespace(text: str) -> str:
    """The text with every whitespace character removed."""
    return "".join(char for char in text if not char.isspace())


def non_empty_lines(reply: str) -> int:
    """Count the reply body's non-empty lines."""
    return sum(1 for line in body_region(reply).splitlines() if line.strip())


def outcome_for(record: dict[str, Any], index: int, gate: str) -> tuple[bool | None, str]:
    """One case's outcome for one gate."""
    _, outcomes = _evaluate_case(record, index)
    return outcomes[gate]


def case_passed(record: dict[str, Any], index: int) -> bool:
    """Whether the case passes every applicable gate."""
    _, outcomes = _evaluate_case(record, index)
    applicable = [ok for ok, _ in outcomes.values() if ok is not None]
    return bool(applicable) and all(applicable)


def grade(records: list[dict[str, Any]], path: Path) -> list[Any]:
    """Grade one record list by writing it to ``path`` and running the gates."""
    text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    path.write_text(text, encoding="utf-8")
    return run_gates(path)


def repair_file(path: Path, workdir: Path) -> dict[str, Any]:
    """Grade one predictions file before and after the repair and describe the result."""
    records = read_records(path)
    baseline: list[dict[str, Any]] = []
    repaired: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    failures: list[str] = []

    for index, record in enumerate(records, 1):
        source = record.get("source") or record.get("prompt_logged")
        base = dict(record)
        base["source"] = source
        reply = record.get("reply")
        new_reply: str | None = None
        if isinstance(reply, str):
            new_reply, note = split_merged_paragraphs(reply, record.get("expected_lines"), source)
        else:
            note = "skipped:no-reply"
        rep = dict(base)
        rep["reply"] = new_reply if new_reply is not None else reply
        baseline.append(base)
        repaired.append(rep)

        name = str(record.get("case") or f"case {index}")
        changed = False
        if isinstance(reply, str) and new_reply is not None and new_reply != reply:
            changed = True
            body_changed = non_whitespace(body_region(new_reply)) != non_whitespace(
                body_region(reply)
            )
            if body_changed:
                failures.append(f"{name}: non-whitespace body changed")
            if case_passed(base, index):
                failures.append(f"{name}: a passing case's reply changed")
        events.append(
            {
                "case": name,
                "note": note,
                "changed": changed,
                "lines_before": non_empty_lines(reply) if isinstance(reply, str) else 0,
                "lines_after": non_empty_lines(new_reply) if new_reply is not None else 0,
                "line_parity_before": outcome_for(base, index, "line_parity"),
                "line_parity_after": outcome_for(rep, index, "line_parity"),
                "content_before": outcome_for(base, index, "second_line_content"),
                "content_after": outcome_for(rep, index, "second_line_content"),
            }
        )

    before = {result.gate: result for result in grade(baseline, workdir / "baseline.jsonl")}
    after = {result.gate: result for result in grade(repaired, workdir / "repaired.jsonl")}

    for event in events:
        if not event["changed"]:
            continue
        if event["line_parity_after"][0] is not True:
            failures.append(f"{event['case']}: line_parity still fails after repair")
        if event["content_after"][0] is not True:
            failures.append(f"{event['case']}: second_line_content still fails after repair")

    return {
        "file": str(path),
        "gates": {
            gate: {
                "before": before[gate].value,
                "after": after[gate].value,
                "before_passed": before[gate].passed,
                "after_passed": after[gate].passed,
            }
            for gate in GATE_ORDER
        },
        "events": events,
        "failures": failures,
    }


def show_fraction(value: float | None) -> str:
    """A gate fraction, or ``n/a`` when the gate applies to no case."""
    return "n/a" if value is None else f"{value:.2f}"


def show_outcome(outcome: tuple[bool | None, str]) -> str:
    """A one-word outcome."""
    ok, _ = outcome
    return "n/a" if ok is None else ("pass" if ok else "FAIL")


def print_report(result: dict[str, Any]) -> None:
    """Print the gate deltas and every repaired case."""
    print(result["file"])
    for gate in GATE_ORDER:
        values = result["gates"][gate]
        before = show_fraction(values["before"])
        after = show_fraction(values["after"])
        print(f"  {gate}: {before} -> {after}")
    for event in result["events"]:
        if not event["changed"]:
            continue
        content_before = show_outcome(event["content_before"])
        content_after = show_outcome(event["content_after"])
        print(
            f"  {event['case']} {event['note']} lines "
            f"{event['lines_before']} -> {event['lines_after']} "
            f"second_line_content {content_before} -> {content_after}"
        )
    for failure in result["failures"]:
        print(f"  FAIL {failure}")


def main(argv: list[str] | None = None) -> int:
    """Run every file, print the report and return the exit status."""
    args = parse_args(argv)
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="prove-repair-") as tmp:
        for position, path in enumerate(args.predictions):
            workdir = Path(tmp) / f"file-{position}"
            workdir.mkdir()
            results.append(repair_file(path, workdir))
    if args.json:
        payload = {"ok": not any(result["failures"] for result in results), "files": results}
        print(json.dumps(payload, ensure_ascii=False))
    else:
        for result in results:
            print_report(result)
    return 0 if not any(result["failures"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
