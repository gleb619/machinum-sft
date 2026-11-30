"""Pi agentic records: content blocks, tool calls, tool results and the tools array.

The fixtures are redacted copies of the shapes `at corpus build` writes (build id
143b9d65df3aaa55, 628 records): block-array content, `toolResult` turns, an assistant turn
that is nothing but a `toolCall`, and the pi-internal `tools` array.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msft.config import DataCfg, RunConfig  # noqa: E402
from msft.data import _normalize, build_dataset, normalize_record  # noqa: E402

TOOLS = [
    {
        "name": "read",
        "description": "Read a file.",
        "parameters": {
            "type": "object",
            "required": ["path"],
            "properties": {"path": {"type": "string"}},
        },
        "constrainedSampling": {"type": "json_schema", "strict": "prefer"},
    },
    {
        "name": "bash",
        "description": "Run a shell command.",
        "parameters": {
            "type": "object",
            "required": ["command"],
            "properties": {"command": {"type": "string"}},
        },
        "constrainedSampling": {"type": "json_schema", "strict": "prefer"},
    },
    {
        "name": "edit",
        "description": "Edit a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
    {
        "name": "write",
        "description": "Write a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
    {
        "name": "glob",
        "description": "List files by pattern.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}},
    },
    {
        "name": "grep",
        "description": "Search file contents.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}},
    },
]


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {"type": "toolCall", "id": call_id, "name": name, "arguments": arguments}


def _result(call_id: str, name: str, text: str) -> dict:
    return {
        "role": "toolResult",
        "toolCallId": call_id,
        "toolName": name,
        "content": [{"type": "text", "text": text}],
    }


PLAIN = {
    "messages": [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "Say hi."},
        {
            "role": "assistant",
            "content": "Hi! Tell me which file you would like me to look at first.",
        },
    ]
}

TOOL_TRACE = {
    "messages": [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": [{"type": "text", "text": "Add a test for slugify."}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me look at the tree."},
                _call("call_1", "bash", {"command": "ls src"}),
            ],
        },
        _result("call_1", "bash", "src/app.py\n"),
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Now I read the module."},
                _call("call_2", "read", {"path": "src/app.py"}),
            ],
        },
        _result("call_2", "read", "def slugify(text): ...\n"),
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Writing the test now."},
                _call("call_3", "write", {"path": "tests/test_app.py"}),
            ],
        },
        _result("call_3", "write", "ok\n"),
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Added tests/test_app.py with a slugify test; run pytest to check.",
                }
            ],
        },
    ],
    "tools": TOOLS,
    "meta": {"source": "sessions/redacted-1.jsonl#0"},
}

TOOL_ERROR = {
    "messages": [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": [{"type": "text", "text": "Show the config."}]},
        {"role": "assistant", "content": [_call("call_e", "read", {"path": "missing.toml"})]},
        _result("call_e", "read", "Error: ENOENT: no such file or directory"),
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "missing.toml is absent; the config lives in config/settings.toml.",
                }
            ],
        },
    ],
    "tools": TOOLS,
}

TOOL_CALL_TARGET = {
    "messages": [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": [{"type": "text", "text": "Run the test suite."}]},
        {"role": "assistant", "content": [_call("call_t", "bash", {"command": "pytest -q"})]},
    ],
    "tools": TOOLS,
}


def cfg_for(tmp_path: Path, records: list[dict], **data: Any) -> RunConfig:
    """A RunConfig over one JSONL file of `records`, writing under tmp_path."""
    path = tmp_path / "records.jsonl"
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return RunConfig(
        name="pi",
        data=DataCfg(input=str(path), val_ratio=0.0, **data),
        base_dir=str(tmp_path),
        output_dir="out",
    )


# --------------------------------------------------------------------- normalising


def test_normalize_keeps_every_turn_of_an_agentic_trace() -> None:
    record = normalize_record(TOOL_TRACE)
    assert record is not None
    assert [message["role"] for message in record["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert len(record["tools"]) == 6


def test_tool_result_becomes_a_tool_turn_with_its_id_and_name() -> None:
    record = normalize_record(TOOL_TRACE)
    assert record is not None
    assert record["messages"][3] == {
        "role": "tool",
        "content": "src/app.py\n",
        "tool_call_id": "call_1",
        "name": "bash",
    }


def test_content_blocks_flatten_and_keep_the_tool_call() -> None:
    record = normalize_record(TOOL_TRACE)
    assert record is not None
    turn = record["messages"][2]
    assert turn["content"] == "Let me look at the tree."
    assert turn["tool_calls"] == [
        {
            "type": "function",
            "function": {"name": "bash", "arguments": {"command": "ls src"}},
            "id": "call_1",
        }
    ]


def test_arguments_stay_a_mapping_for_the_chat_template() -> None:
    """Qwen's template iterates `tool_call.arguments|items`, which fails on a JSON string."""
    record = normalize_record(TOOL_ERROR)
    assert record is not None
    arguments = record["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(arguments, dict)


def test_string_arguments_are_parsed_to_a_mapping() -> None:
    raw = {
        "messages": [
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "content": [_call("c", "bash", {"command": "ls"})],
            },
        ]
    }
    raw["messages"][1]["content"][0]["arguments"] = '{"command": "ls"}'
    record = normalize_record(raw)
    assert record is not None
    assert record["messages"][-1]["tool_calls"][0]["function"]["arguments"] == {"command": "ls"}


def test_tools_are_normalized_to_the_wire_shape() -> None:
    record = normalize_record(TOOL_TRACE)
    assert record is not None
    assert record["tools"][0] == {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}},
            },
        },
    }
    assert "constrainedSampling" not in json.dumps(record["tools"])


def test_plain_records_carry_no_tools_key() -> None:
    record = normalize_record(PLAIN)
    assert record is not None
    assert "tools" not in record


def test_a_record_ending_on_a_tool_result_has_no_target() -> None:
    raw = {"messages": TOOL_TRACE["messages"][:4], "tools": TOOLS}
    record, reason = _normalize(raw)
    assert record is None
    assert reason == "no_target"


# ------------------------------------------------------------------- building


def test_build_keeps_every_agentic_shape(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path, [PLAIN, TOOL_TRACE, TOOL_ERROR, TOOL_CALL_TARGET])
    stats = build_dataset(cfg)
    assert stats.records_out == 4
    assert stats.dropped == {}


def test_a_tool_call_target_survives_min_chars(tmp_path: Path) -> None:
    """The target has no text at all; the call itself is the thing to learn."""
    cfg = cfg_for(tmp_path, [TOOL_CALL_TARGET], min_chars=50)
    stats = build_dataset(cfg)
    assert stats.records_out == 1
    assert stats.chars > 0  # the arguments count toward the token histogram


def test_min_chars_still_drops_a_short_text_reply(tmp_path: Path) -> None:
    short = {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "ok"}]}
    stats = build_dataset(cfg_for(tmp_path, [short], min_chars=50))
    assert stats.records_out == 0
    assert stats.dropped == {"too_short": 1}


def test_build_writes_the_tools_array_into_the_dataset(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path, [TOOL_TRACE])
    build_dataset(cfg, execute=True)
    row = json.loads((cfg.dataset_path / "train.jsonl").read_text(encoding="utf-8"))
    assert len(row["tools"]) == 6
    assert row["messages"][3]["role"] == "tool"
