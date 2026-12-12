"""Tests for `scripts/build_count_slice.py` — torch-free, no network."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_count_slice.py"


def load_module():
    spec = importlib.util.spec_from_file_location("build_count_slice", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(passage: str, count: int, *, carry: bool = False) -> dict:
    target = "\n".join(f"- fact {index} of {passage}" for index in range(count))
    record = {
        "messages": [
            {"role": "system", "content": "SUMMARIZE"},
            {"role": "user", "content": f"Give exactly {count} notes.\n\n{passage}"},
            {"role": "assistant", "content": target},
        ]
    }
    if carry:
        record["requested_items"] = count
    return record


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return path


def args_for(
    tmp_path: Path, base: list[dict], counts: dict[int, list[dict]], repeats: int
) -> list[str]:
    base_path = write_jsonl(tmp_path / "base.jsonl", base)
    argv = ["--base", str(base_path), "--out", str(tmp_path / "o.jsonl")]
    if repeats:
        argv += ["--repeats", str(repeats)]
    for count, rows in counts.items():
        path = write_jsonl(tmp_path / f"c{count}.jsonl", rows)
        argv += ["--count", f"{count}:{path}"]
    return argv


def test_slice_keeps_base_messages_and_repeats_each_count(tmp_path: Path) -> None:
    module = load_module()
    base = [row("p1", 10), row("p2", 10)] * 2
    counts = {6: [row("p1", 6), row("p2", 6)], 15: [row("p1", 15), row("p2", 15)]}
    out = tmp_path / "o.jsonl"
    rc = module.main(args_for(tmp_path, base, counts, repeats=3))
    assert rc == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(base) + 3 * 4
    distribution = {}
    for item in rows:
        distribution[item["requested_items"]] = distribution.get(item["requested_items"], 0) + 1
    assert distribution == {10: len(base), 6: 6, 15: 6}
    assert [item["messages"] for item in rows[: len(base)]] == [item["messages"] for item in base]
    assert all(set(item) == {"messages", "requested_items"} for item in rows)


def test_a_target_with_the_wrong_bullet_count_is_refused(tmp_path: Path) -> None:
    module = load_module()
    broken = row("p1", 6)
    broken["messages"][2]["content"] = "- only one bullet"
    rc = module.main(args_for(tmp_path, [row("p1", 10)], {6: [broken]}, repeats=0))
    assert rc == 2
    assert not (tmp_path / "o.jsonl").exists()


def test_a_count_source_with_other_prompts_is_refused(tmp_path: Path) -> None:
    module = load_module()
    counts = {6: [row("p1", 6), row("p2", 6)]}
    rc = module.main(args_for(tmp_path, [row("p1", 10)], counts, repeats=0))
    assert rc == 2


def test_a_slice_without_a_count_source_is_refused(tmp_path: Path) -> None:
    module = load_module()
    rc = module.main(args_for(tmp_path, [row("p1", 10)], {}, repeats=0))
    assert rc == 2


def test_an_empty_base_is_refused(tmp_path: Path) -> None:
    module = load_module()
    rc = module.main(args_for(tmp_path, [], {6: [row("p1", 6)]}, repeats=0))
    assert rc == 2


def test_a_row_declaring_another_count_is_refused(tmp_path: Path) -> None:
    module = load_module()
    declared = row("p1", 6)
    declared["requested_items"] = 9
    rc = module.main(args_for(tmp_path, [row("p1", 10)], {6: [declared]}, repeats=0))
    assert rc == 2


@pytest.mark.parametrize("count", [6, 15])
def test_a_second_count_makes_the_spread(tmp_path: Path, count: int) -> None:
    module = load_module()
    out = tmp_path / "o.jsonl"
    rc = module.main(args_for(tmp_path, [row("p1", 10)], {count: [row("p1", count)]}, repeats=2))
    assert rc == 0
    requested = {json.loads(line)["requested_items"] for line in out.read_text().splitlines()}
    assert requested == {10, count}


def test_a_bad_count_spec_is_rejected_by_argparse(tmp_path: Path) -> None:
    module = load_module()
    with pytest.raises(SystemExit):
        module.parse_args(["--base", "b.jsonl", "--out", "o.jsonl", "--count", "six:c6.jsonl"])
