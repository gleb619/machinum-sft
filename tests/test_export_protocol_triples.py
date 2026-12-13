"""Tests for `scripts/export_protocol_triples.py` — torch-free, no network."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "export_protocol_triples.py"
SLICE_SCRIPT = REPO / "scripts" / "build_count_slice.py"
TL254 = Path(
    "/home/boris/WORKSPACE/machinum-pipeline/packages/tools/dist/modification/sft-triples.js"
)
PROMPTS = Path("/home/boris/WORKSPACE/machinum-pipeline/packages/tools/prompts")
NODE = shutil.which("node")
DEFAULT_USER_SHA256 = "72a2e6177f52072cfc22a6d003cb673a0842408774f42de761748b98f1d5c725"


def load_module():
    """Import the script by path (it is not a package module)."""
    spec = importlib.util.spec_from_file_location("export_protocol_triples", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_slice_module():
    """Import `scripts/build_count_slice.py` by path for the rebuild check."""
    spec = importlib.util.spec_from_file_location("build_count_slice", SLICE_SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def prompts(tmp_path: Path) -> Path:
    """A miniature prompt set with distinct blocks and both slot kinds."""
    root = tmp_path / "prompts"
    root.mkdir()
    files = {
        "summary.system.md": "SUMMARY SYSTEM",
        "llm.format.plain.md": "PLAIN FORMAT",
        "summary.output.bullets.md": "BULLET CONTRACT",
        "summary.user.md": "Give {{count}} notes.\n<context>\n{{text}}\n</context>\n"
        "count={{count}}",
        "glossary.system.md": "GLOSSARY SYSTEM",
        "glossary.user.md": "known={{known}} candidates={{candidates}} text={{text}}",
    }
    for name, body in files.items():
        (root / name).write_text(body, encoding="utf-8")
    return root


@pytest.fixture
def counted_prompts(tmp_path: Path) -> Path:
    """A prompt set whose user block states the count a rebuild normalises away."""
    root = tmp_path / "counted-prompts"
    root.mkdir()
    files = {
        "summary.system.md": "SUMMARY SYSTEM",
        "llm.format.plain.md": "PLAIN FORMAT",
        "summary.output.bullets.md": "BULLET CONTRACT",
        "summary.user.md": "Write exactly {{count}} notes.\n<context>\n{{text}}\n</context>",
        "glossary.system.md": "GLOSSARY SYSTEM",
        "glossary.user.md": "known={{known}} candidates={{candidates}} text={{text}}",
    }
    for name, body in files.items():
        (root / name).write_text(body, encoding="utf-8")
    return root


def test_summary_prompt_layout_matches_the_pipeline(prompts: Path) -> None:
    module = load_module()
    system, user = module.build_prompts("summary", prompts, "CHAPTER TEXT")
    assert system == "SUMMARY SYSTEM\n\nPLAIN FORMAT\n\nBULLET CONTRACT"
    assert user == "Give 10 notes.\n<context>\nCHAPTER TEXT\n</context>\ncount=10"


def test_ner_prompt_layout_uses_none_lists(prompts: Path) -> None:
    module = load_module()
    system, user = module.build_prompts("ner", prompts, "CHAPTER TEXT")
    assert system == "GLOSSARY SYSTEM"
    assert user == "known=none candidates=none text=CHAPTER TEXT"


def test_note_count_changes_only_the_summary_user_prompt(prompts: Path) -> None:
    module = load_module()
    default_system, default_user = module.build_prompts("summary", prompts, "CHAPTER TEXT")
    system, user = module.build_prompts("summary", prompts, "CHAPTER TEXT", note_count=15)
    assert system == default_system
    assert "Give 15 notes." in user
    assert "count=15" in user
    assert "count=10" not in user
    assert user != default_user

    ner_default = module.build_prompts("ner", prompts, "CHAPTER TEXT")
    assert module.build_prompts("ner", prompts, "CHAPTER TEXT", note_count=15) == ner_default


def test_cli_note_count_defaults_to_ten_and_accepts_a_flag() -> None:
    module = load_module()
    parser = module.build_parser()
    assert parser.parse_args([]).note_count == 10
    assert parser.parse_args(["--note-count", "15"]).note_count == 15


@pytest.mark.skipif(not PROMPTS.is_dir(), reason="the pipeline prompt blocks are needed")
def test_default_summary_user_prompt_is_byte_identical() -> None:
    """note_count=10 must render exactly the prompt the teacher export shipped before T594."""
    module = load_module()
    _system, user = module.build_prompts("summary", PROMPTS, "CHAPTER TEXT")
    assert hashlib.sha256(user.encode()).hexdigest() == DEFAULT_USER_SHA256
    assert user.count("exactly 10") == 2


@pytest.mark.skipif(not PROMPTS.is_dir(), reason="the pipeline prompt blocks are needed")
def test_summary_prompt_states_the_requested_note_count() -> None:
    module = load_module()
    system, user = module.build_prompts("summary", PROMPTS, "CHAPTER TEXT", note_count=15)
    assert user.count("exactly 15") == 2
    assert "exactly 10" not in user
    assert system == module.build_prompts("summary", PROMPTS, "CHAPTER TEXT")[0]


def test_render_leaves_unmatched_slots_untouched() -> None:
    module = load_module()
    assert module.render("a {{x}} b {{y}}", {"x": "1"}) == "a 1 b {{y}}"


def test_empty_and_prompt_echo_replies_are_rejected(prompts: Path) -> None:
    module = load_module()
    _system, user = module.build_prompts("summary", prompts, "CHAPTER TEXT")

    ok, reason = module.validate_reply("summary", "", user)
    assert not ok and "empty" in reason

    echoed = user.replace(" ", "\n").upper()
    ok, reason = module.validate_reply("summary", echoed, user)
    assert not ok and "prompt echo" in reason


def test_good_replies_pass() -> None:
    module = load_module()
    summary = "- one fact\n- two facts\n- three facts\n"
    ok, reason = module.validate_reply("summary", summary, "chapter text")
    assert ok, reason

    ner = json.dumps(
        [
            {
                "name": "Kael",
                "category": "Character",
                "description": "A villager.",
                "references": [],
            }
        ]
    )
    ok, reason = module.validate_reply("ner", ner, "chapter text")
    assert ok, reason


def test_fenced_ner_reply_is_cleaned_before_validation() -> None:
    module = load_module()
    fenced = '```json\n[{"name": "Kael", "category": "Character"}]\n```'
    cleaned = module.clean_reply("ner", fenced)
    assert cleaned == '[{"name": "Kael", "category": "Character"}]'
    ok, reason = module.validate_reply("ner", cleaned, "chapter text")
    assert ok, reason


@pytest.mark.parametrize(
    ("protocol", "reply", "needle"),
    [
        ("summary", "- only one line", "bullet lines"),
        ("ner", "not json", "invalid JSON"),
        ("ner", '{"name": "Kael"}', "not a JSON array"),
        ("ner", '[{"category": "Character"}]', "no name"),
        ("ner", "[]", "empty JSON array"),
    ],
)
def test_malformed_replies_are_rejected(protocol: str, reply: str, needle: str) -> None:
    module = load_module()
    ok, reason = module.validate_reply(protocol, reply, "chapter text")
    assert not ok and needle in reason


def test_parse_chapters_is_numeric_and_ignores_non_chapters(tmp_path: Path) -> None:
    module = load_module()
    for name in ("chapter-10.en.md", "chapter-2.en.md", "chapter-1.en.md", "index.md"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert [number for number, _ in module.parse_chapters(tmp_path)] == [1, 2, 10]
    assert [number for number, _ in module.parse_chapters(tmp_path, limit=2)] == [1, 2]


@pytest.mark.skipif(NODE is None or not TL254.is_file(), reason="node v22 and TL254 are needed")
def test_one_messages_line_per_accepted_item(tmp_path: Path, prompts: Path) -> None:
    """A full run with a fake teacher: three canonical messages per accepted chapter."""
    module = load_module()
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir()
    for number in (1, 2):
        (chapters_dir / f"chapter-{number}.en.md").write_text(
            f"chapter-{number} body", encoding="utf-8"
        )
    replies = {
        1: "- first fact\n- second fact\n- third fact\n",
        2: "- fourth fact\n- fifth fact\n- sixth fact\n",
    }

    def fake_chat(endpoint, teacher, system, user, timeout):
        for number, reply in replies.items():
            if f"chapter-{number} body" in user:
                return reply
        raise AssertionError("unexpected prompt")

    data_root = tmp_path / "data"
    result = module.export_protocol(
        "summary",
        module.parse_chapters(chapters_dir),
        prompts,
        "http://example.invalid:1",
        "fake:tag",
        0,
        tmp_path / "out",
        TL254,
        data_root,
        sleep=0,
        min_records=1,
        chat=fake_chat,
    )
    assert result["ok"], result

    path = data_root / "summaries-v1" / "summaries.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert set(row) == {"messages", "requested_items"}
        assert row["requested_items"] == 10
        assert [turn["role"] for turn in row["messages"]] == ["system", "user", "assistant"]
        assert row["messages"][-1]["content"]
        assert row["messages"][-1]["content"] != row["messages"][-2]["content"]

    raw_rows = [json.loads(line) for line in (raw_path(tmp_path)).read_text().splitlines()]
    assert [row["requested_items"] for row in raw_rows] == [10, 10]


def raw_path(tmp_path: Path, protocol: str = "summary") -> Path:
    return tmp_path / "out" / "export" / protocol / "raw.jsonl"


def test_exported_summary_rows_record_the_requested_count(tmp_path: Path, prompts: Path) -> None:
    """A non-default note count reaches both the prompt and the accepted raw row."""
    module = load_module()
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir()
    (chapters_dir / "chapter-1.en.md").write_text("chapter-1 body", encoding="utf-8")

    def fake_chat(endpoint, teacher, system, user, timeout):
        return "- first fact\n- second fact\n- third fact\n"

    data_root = tmp_path / "data"
    module.export_protocol(
        "summary",
        module.parse_chapters(chapters_dir),
        prompts,
        "http://example.invalid:1",
        "fake:tag",
        0,
        tmp_path / "out",
        tmp_path / "missing-sft-triples.js",
        data_root,
        sleep=0,
        min_records=1,
        chat=fake_chat,
        note_count=15,
    )

    rows = [json.loads(line) for line in raw_path(tmp_path).read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["requested_items"] == 15
    assert "Give 15 notes." in rows[0]["user"]
    assert not (data_root / "summaries-v1" / "summaries.jsonl").exists()


def test_triples_destination_defaults_to_the_shipped_path(tmp_path: Path) -> None:
    module = load_module()
    assert module.triples_destination("summary", None, tmp_path) == (
        tmp_path / "summaries-v1" / "summaries.jsonl"
    )
    assert module.triples_destination("ner", Path("slice"), tmp_path) == Path("slice") / "ner.jsonl"
    assert module.triples_destination("summary", Path("x/count6.jsonl"), tmp_path) == Path(
        "x/count6.jsonl"
    )


@pytest.mark.skipif(NODE is None or not TL254.is_file(), reason="node v22 and TL254 are needed")
def test_triples_out_file_is_written_instead_of_the_shipped_path(
    tmp_path: Path, prompts: Path
) -> None:
    module = load_module()
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir()
    (chapters_dir / "chapter-1.en.md").write_text("chapter-1 body", encoding="utf-8")

    def fake_chat(endpoint, teacher, system, user, timeout):
        return "- first fact\n- second fact\n- third fact\n"

    data_root = tmp_path / "data"
    target = tmp_path / "slice-count6" / "summaries.jsonl"
    result = module.export_protocol(
        "summary",
        module.parse_chapters(chapters_dir),
        prompts,
        "http://example.invalid:1",
        "fake:tag",
        0,
        tmp_path / "out",
        TL254,
        data_root,
        sleep=0,
        min_records=1,
        chat=fake_chat,
        triples_out=target,
    )
    assert result["ok"], result
    assert result["triples"] == target
    assert len(target.read_text(encoding="utf-8").splitlines()) == 1
    assert not (data_root / "summaries-v1" / "summaries.jsonl").exists()


def test_one_triples_file_with_two_protocols_is_refused(tmp_path: Path) -> None:
    module = load_module()
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir()
    (chapters_dir / "chapter-1.en.md").write_text("body", encoding="utf-8")
    rc = module.main(
        [
            "--protocol",
            "all",
            "--chapters",
            str(chapters_dir),
            "--triples-out",
            str(tmp_path / "one.jsonl"),
        ]
    )
    assert rc == 2


@pytest.mark.skipif(NODE is None or not TL254.is_file(), reason="node v22 and TL254 are needed")
def test_summarize_triple_carries_the_requested_count(tmp_path: Path, prompts: Path) -> None:
    """A `--note-count 15` summarize triple carries 15 and keeps TL254's `messages` bytes."""
    module = load_module()
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir()
    (chapters_dir / "chapter-1.en.md").write_text("chapter-1 body", encoding="utf-8")
    fifteen = "\n".join(f"- fact {index}" for index in range(1, 16))

    def fake_chat(endpoint, teacher, system, user, timeout):
        return fifteen

    data_root = tmp_path / "data"
    result = module.export_protocol(
        "summary",
        module.parse_chapters(chapters_dir),
        prompts,
        "http://example.invalid:1",
        "fake:tag",
        0,
        tmp_path / "out",
        TL254,
        data_root,
        sleep=0,
        min_records=1,
        chat=fake_chat,
        note_count=15,
    )
    assert result["ok"], result

    path = data_root / "summaries-v1" / "summaries.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["requested_items"] for line in lines] == [15]

    tl254_lines, _stats = module.run_tl254(raw_path(tmp_path), TL254)
    assert lines[0] == tl254_lines[0][:-1] + ',"requested_items":15}'


def test_triple_without_a_declared_count_gains_no_key() -> None:
    """A record with no `requested_items` keeps its line byte-identical and gains no key."""
    module = load_module()
    line = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer"},
            ]
        },
        separators=(",", ":"),
    )
    records = [{"system": "SUMMARY SYSTEM", "user": "question", "reply": "answer"}]

    carried = module.carry_requested_items([line], records, "summary")
    assert carried == [line]
    assert set(json.loads(carried[0])) == {"messages"}
    assert "requested_items" not in carried[0]


def test_ner_triples_never_gain_a_count() -> None:
    module = load_module()
    line = '{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]}'
    assert module.carry_requested_items([line], [{"requested_items": 10}], "ner") == [line]


@pytest.mark.skipif(NODE is None or not TL254.is_file(), reason="node v22 and TL254 are needed")
def test_rebuilding_from_triples_keeps_bullets_equal_to_the_count(
    tmp_path: Path, counted_prompts: Path
) -> None:
    """A corpus rebuilt from the triples carries the declared count and refuses a short target."""
    module = load_module()
    slice_module = load_slice_module()
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir()
    (chapters_dir / "chapter-1.en.md").write_text("chapter-1 body", encoding="utf-8")
    fifteen = "\n".join(f"- fact {index}" for index in range(1, 16))

    def fake_chat(endpoint, teacher, system, user, timeout):
        return fifteen

    target = tmp_path / "count15.jsonl"
    module.export_protocol(
        "summary",
        module.parse_chapters(chapters_dir),
        counted_prompts,
        "http://example.invalid:1",
        "fake:tag",
        0,
        tmp_path / "out",
        TL254,
        tmp_path / "data",
        sleep=0,
        min_records=1,
        chat=fake_chat,
        note_count=15,
        triples_out=target,
    )
    triples = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    assert [row["requested_items"] for row in triples] == [15]

    system, user = module.build_prompts("summary", counted_prompts, "chapter-1 body", note_count=10)
    base_rows = [
        {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {
                    "role": "assistant",
                    "content": "\n".join(f"- fact {index}" for index in range(1, 11)),
                },
            ]
        }
    ]
    rebuilt, accounting = slice_module.build_slice(base_rows, [(15, "count15", triples)], repeats=1)
    assert accounting["distribution"] == {10: 1, 15: 1}
    for row in rebuilt:
        bullets = slice_module.bullet_lines(row["messages"][2]["content"])
        assert len(bullets) == row["requested_items"]

    short = {
        "messages": [
            *triples[0]["messages"][:2],
            {"role": "assistant", "content": "\n".join(fifteen.splitlines()[:12])},
        ],
        "requested_items": 15,
    }
    with pytest.raises(ValueError, match="requests 15 items and carries 12 bullets"):
        slice_module.build_slice(base_rows, [(15, "count15", [short])], repeats=1)
