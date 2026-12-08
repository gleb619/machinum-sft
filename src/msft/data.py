"""Dataset mining: read pipeline artifacts, normalise to chat turns, filter, dedupe, split.

The pipeline emits JSONL where a line is either ``{system, user, reply}`` or a
``messages`` array of ``{role, content}`` objects, plus ``.json`` files holding a list of
such records.  Agentic exports from pi add content-block arrays (text plus ``toolCall``),
``toolResult`` turns and a record-level ``tools`` array; those are normalised to the
OpenAI-ish shape a chat template expects.  Everything here is deterministic: records are
ordered by a SHA-256 digest of their normalised messages and split by the digest of their
passage key, with at least one component per protocol in val, never by ``random``.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from msft.config import MsftError, RunConfig

ROLES = ("system", "user", "assistant", "tool")
SUFFIXES = frozenset({".jsonl", ".json"})
APPROX_TOKENS_METHOD = "ceil(chars/3.2)"

_TAG = re.compile(r"^[A-Za-z0-9_+.#-]{1,32}$")
_WINDOW = re.compile(r"#p(?P<start>\d+)(?:-(?P<end>\d+))?$")


@dataclass
class DataStats:
    """What a dataset build read, kept and threw away."""

    records_in: int = 0
    records_out: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    train: int = 0
    val: int = 0
    chars: int = 0
    approx_tokens: int = 0
    sources: dict[str, int] = field(default_factory=dict)
    approx_tokens_method: str = APPROX_TOKENS_METHOD
    # Spend of the kept sessions, when the corpus carries `efficiency` blocks.
    efficiency: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready view of the stats."""
        return asdict(self)


# --------------------------------------------------------------------------- reading


def _input_files(path: Path) -> list[Path]:
    """Return the readable .jsonl/.json files for a file or directory input, sorted."""
    if path.is_file():
        if path.suffix.lower() not in SUFFIXES:
            raise MsftError(f"data input must be .jsonl or .json: {path}")
        return [path]
    if path.is_dir():
        return sorted(
            p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES
        )
    raise MsftError(f"data input not found: {path}")


def _read_jsonl(path: Path) -> Iterator[dict]:
    """Yield every JSON object in a JSONL file; blank lines and non-objects are skipped."""
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise MsftError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
            if isinstance(raw, dict):
                yield raw


def _read_json_array(path: Path) -> Iterator[dict]:
    """Yield the objects of a JSON array, or a single object, from a .json file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MsftError(f"{path}: invalid JSON: {exc.msg}") from exc
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise MsftError(f"{path}: expected a JSON list of records")
    for raw in data:
        if isinstance(raw, dict):
            yield raw


def iter_records(path: Path) -> Iterator[dict]:
    """Yield raw record dicts from one .jsonl/.json file or a directory tree, sorted by path."""
    for _, raw in iter_records_with_origin(path):
        yield raw


def iter_records_with_origin(path: Path) -> Iterator[tuple[Path, dict]]:
    """Yield ``(file, record)`` pairs so a caller can name the file a record came from."""
    for file in _input_files(Path(path)):
        reader = _read_json_array if file.suffix.lower() == ".json" else _read_jsonl
        for raw in reader(file):
            yield file, raw


# ---------------------------------------------------------------------- normalising


def _text(value: Any) -> str | None:
    """Return the string unchanged when it carries non-whitespace text, else None."""
    if not isinstance(value, str) or not value.strip():
        return None
    return value


def _is_fence_only(content: str) -> bool:
    """True when a reply is nothing but fence markers (optionally with a language tag)."""
    text = content.strip()
    if text == "```":
        return True
    if len(text) < 6 or not text.startswith("```") or not text.endswith("```"):
        return False
    inner = text[3:-3].strip()
    if not inner:
        return True
    lines = inner.splitlines()
    return len(lines) == 1 and bool(_TAG.match(lines[0]))


_TOOL_ROLES = frozenset({"tool", "toolresult", "tool_result"})
_PI_TOOL_CALL = "toolCall"


def _tool_call(block: dict) -> dict | None:
    """One pi ``toolCall`` block as an OpenAI-style call, or None when it carries no name.

    ``arguments`` stays a mapping: the Qwen chat template iterates
    ``tool_call.arguments|items``, which fails on the JSON string the OpenAI wire format
    uses, so a string is parsed here rather than passed through.
    """
    name = block.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    arguments = block.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            arguments = {"raw": arguments}
    if arguments is None:
        arguments = {}
    elif not isinstance(arguments, dict):
        arguments = {"value": arguments}
    function: dict[str, Any] = {"name": name.strip(), "arguments": arguments}
    call: dict[str, Any] = {"type": "function", "function": function}
    call_id = block.get("id")
    if isinstance(call_id, str) and call_id.strip():
        call["id"] = call_id.strip()
    return call


def _blocks(content: Any) -> tuple[str, list[dict]]:
    """Flatten a pi content-block array into ``(text, tool_calls)``; strings pass through."""
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return "", []
    texts: list[str] = []
    calls: list[dict] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
        elif kind == _PI_TOOL_CALL:
            call = _tool_call(block)
            if call is not None:
                calls.append(call)
    return "\n".join(texts), calls


def _from_messages(raw_messages: Any) -> list[dict] | None:
    """Turn a messages array into clean turns, flattening content blocks and tool turns."""
    if not isinstance(raw_messages, list):
        return None
    messages: list[dict] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if not isinstance(role, str):
            continue
        role = role.strip().lower()
        if role in _TOOL_ROLES:
            role = "tool"
        if role not in ROLES:
            continue
        text, calls = _blocks(item.get("content"))
        if role == "assistant":
            # A turn that only calls a tool has no text, but it is the target to learn.
            if not text.strip() and not calls:
                continue
            message: dict[str, Any] = {"role": role, "content": text}
            if calls:
                message["tool_calls"] = calls
        elif role == "tool":
            message = {"role": role, "content": text}
            call_id = item.get("toolCallId") or item.get("tool_call_id")
            if isinstance(call_id, str) and call_id.strip():
                message["tool_call_id"] = call_id.strip()
            name = item.get("toolName") or item.get("name")
            if isinstance(name, str) and name.strip():
                message["name"] = name.strip()
        else:
            if _text(text) is None:
                continue
            message = {"role": role, "content": text}
        messages.append(message)
    return messages


def _from_fields(raw: dict) -> list[dict] | None:
    """Turn system/user/reply fields into a message list; None when no field is usable."""
    system = _text(raw.get("system"))
    user = _text(raw.get("user"))
    reply = _text(raw.get("reply"))
    if user is None and reply is None:
        return None
    messages: list[dict] = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    if user is not None:
        messages.append({"role": "user", "content": user})
    if reply is not None:
        messages.append({"role": "assistant", "content": reply})
    return messages


def _from_tools(raw: Any) -> list[dict]:
    """Normalise a record-level tools array to the wire shape a chat template renders.

    pi stores its internal definitions (``name``/``description``/``parameters`` plus a
    ``constrainedSampling`` hint) but sends ``{"type": "function", "function": {...}}`` to
    the server, which is what the model saw in its prompt. Anything beyond the
    name/description/parameters trio is dropped so training matches inference.
    """
    if not isinstance(raw, list):
        return []
    tools: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        function = function if isinstance(function, dict) else item
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        spec: dict[str, Any] = {"name": name.strip()}
        description = function.get("description")
        if isinstance(description, str) and description.strip():
            spec["description"] = description
        parameters = function.get("parameters")
        if isinstance(parameters, dict):
            spec["parameters"] = parameters
        tools.append({"type": "function", "function": spec})
    return tools


def _reject(messages: list[dict]) -> str | None:
    """Name the reason a cleaned message list cannot be trained on, or None.

    The trainer masks everything before the last turn, so that turn has to be an assistant
    reply; a conversation that ends on a tool result has no target to learn.
    """
    if not any(m["role"] == "user" for m in messages):
        return "no_user"
    assistants = [m["content"] for m in messages if m["role"] == "assistant"]
    if not assistants:
        return "no_assistant"
    if messages[-1]["role"] != "assistant":
        return "no_target"
    if any(_is_fence_only(text) for text in assistants):
        return "code_fence"
    return None


def _normalize(raw: Any) -> tuple[dict | None, str | None]:
    """Normalise one raw record and say why it was rejected, if it was."""
    if not isinstance(raw, dict):
        return None, "invalid"
    messages = _from_messages(raw.get("messages")) or _from_fields(raw)
    if messages is None:
        return None, "no_messages"
    reason = _reject(messages)
    if reason is not None:
        return None, reason
    source = raw.get("source")
    source = source.strip() if isinstance(source, str) else ""
    record: dict[str, Any] = {"messages": messages, "source": source}
    tools = _from_tools(raw.get("tools"))
    if tools:
        record["tools"] = tools
    return record, None


def _efficiency_of(raw: dict) -> dict | None:
    """Per-session spend stamped by `at corpus export`; None when unmeasured.

    `data-v2` puts it at the top level and the v1 shape keeps it under `meta`, so both
    are read. A record from an older export has neither and stays unmeasured: unknown
    is not a violation, and treating it as one would empty every legacy corpus.
    """
    top = raw.get("efficiency")
    if isinstance(top, dict):
        return top
    meta = raw.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("efficiency"), dict):
        return meta["efficiency"]
    return None


def _efficiency_summary(rows: list[dict]) -> dict[str, Any]:
    """Aggregate the kept records' efficiency blocks; empty when nothing was measured."""
    if not rows:
        return {}
    tokens = [int(row.get("out_tokens") or 0) for row in rows]
    ratios = [float(row.get("repeat_ratio") or 0.0) for row in rows]
    return {
        "sessions": len(rows),
        "out_tokens": sum(tokens),
        "mean_out_tokens": round(sum(tokens) / len(rows), 1),
        "mean_repeat_ratio": round(sum(ratios) / len(rows), 4),
        "unclean_sessions": sum(1 for row in rows if row.get("clean_end") is not True),
    }


def normalize_record(raw: dict) -> dict | None:
    """Return ``{"messages": [...], "source": str[, "tools": [...]]}`` or None if unusable."""
    record, _ = _normalize(raw)
    return record


# ------------------------------------------------------------------------ rendering


def render_chat(record: dict) -> str:
    """Render a record with a plain ``<|role|>`` template when no chat template exists."""
    messages = record.get("messages")
    if not isinstance(messages, list):
        normalized = normalize_record(record)
        messages = normalized["messages"] if normalized else []
    blocks: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            continue
        blocks.append(f"<|{role.strip().lower()}|>\n{content}")
    return "\n".join(blocks)


# --------------------------------------------------------------------------- building


def _approx_tokens(chars: int) -> int:
    """Estimate tokens for Cyrillic-heavy text as ceil(chars/3.2), with no tokenizer."""
    # 1/3.2 == 5/16 exactly, so keep the arithmetic in integers and off the float edge.
    return (chars * 5 + 15) // 16


def _digest(messages: list[dict]) -> str:
    """Stable SHA-256 over the normalised messages, used for dedupe, order and split."""
    payload = json.dumps(
        messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _in_val(digest: str, val_ratio: float) -> bool:
    """Deterministically place a record in val by comparing its digest to val_ratio."""
    if val_ratio <= 0.0:
        return False
    return int(digest[:8], 16) / float(1 << 32) < val_ratio


def _window(source: str) -> tuple[str, int, int] | None:
    """Parse ``file#pSTART[-END]`` into ``(file, start, end)``; None when unusable.

    A source with no window, an empty file part (``#p7-9``) or a blank source gives None,
    so the caller can fall back to the record digest and stay deterministic.
    """
    text = source.strip()
    match = _WINDOW.search(text)
    if match is None:
        return None
    file = text[: match.start()].strip()
    if not file:
        return None
    start = int(match.group("start"))
    end = int(match.group("end") or start)
    return (file, min(start, end), max(start, end))


def _passage_keys(sources: list[str]) -> list[str | None]:
    """Return one passage key per record, merging overlapping or touching windows.

    Records whose windows overlap share paragraphs, so splitting them by their own digest
    would leak train text into val. Per source file we merge every window interval that
    overlaps or touches another into one maximal component; a record's key is the file plus
    that component's span, so a record and everything it overlaps get the same key.
    Records with no parsable window get None and are split by their record digest.
    """
    windows = [_window(source) for source in sources]
    by_file: dict[str, list[tuple[int, int, int]]] = {}
    for index, window in enumerate(windows):
        if window is not None:
            file, start, end = window
            by_file.setdefault(file, []).append((start, end, index))

    keys: list[str | None] = [None] * len(sources)
    for file, spans in by_file.items():
        spans.sort()
        merged: list[list[int]] = []
        for start, end, _ in spans:
            if merged and start <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        for start, _, index in spans:
            for low, high in merged:
                if low <= start <= high:
                    keys[index] = f"{file}#p{low}-{high}"
                    break
    return keys


def _key_digest(key: str) -> str:
    """SHA-256 of a passage key, so every window of one passage lands on the same side."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _bump(counter: dict[str, int], reason: str) -> None:
    """Increment one dropped-by-reason counter."""
    counter[reason] = counter.get(reason, 0) + 1


def _collapse(text: str) -> str:
    """One space between words, no leading or trailing space."""
    return " ".join(text.split())


def _exclusion_texts(path: Path) -> frozenset[str]:
    """Every case's user turn text in an exclusion file or directory.

    A case carries its prompt as ``user`` or, in the weekend ruler, as ``prompt``.
    """
    if not path.exists():
        raise MsftError(f"data.exclude_cases not found: {path}")
    texts: set[str] = set()
    for _, raw in iter_records_with_origin(path):
        for key in ("user", "prompt"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                texts.add(_collapse(value))
    return frozenset(texts)


def _is_excluded(text: str, excluded: frozenset[str]) -> bool:
    """True when a record's prompt equals a case prompt or overlaps one either way.

    Equality alone misses the neighbour windows: a held-out paragraph survives inside a
    longer training record that contains it, or around it. Over-drop is the safe side here.
    """
    if not excluded or not text:
        return False
    collapsed = _collapse(text)
    return any(
        collapsed == case or case in collapsed or collapsed in case for case in excluded
    )


def _first_user_text(messages: list[dict]) -> str:
    """The text of the first user turn, or an empty string when there is none."""
    return next((m["content"] for m in messages if m["role"] == "user"), "")


def _is_marked(text: str, markers: tuple[str, ...]) -> bool:
    """True when a record's prompt carries one of the held-out context markers."""
    if not markers or not text:
        return False
    return any(marker in text for marker in markers)


def _protocol(record: dict, origin: Path) -> str:
    """Protocol label for a record: the corpus file it came from.

    The file names the protocol (`book1-parallel-v3`, `book1-typofix-v1`, ...). The record's
    `source` must not be used: a translate source carries the chapter (`chapter-5.en.md`) and
    grouping on it would make every chapter its own protocol.
    """
    return origin.stem


def _target(messages: list[dict]) -> dict:
    """The turn the trainer learns: the last assistant message of a validated record."""
    return next(m for m in reversed(messages) if m["role"] == "assistant")


def _payload_chars(message: dict) -> int:
    """Characters a message carries, counting a tool call's name and its arguments."""
    chars = len(message.get("content") or "")
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        chars += len(str(function.get("name") or ""))
        chars += len(json.dumps(function.get("arguments") or {}, ensure_ascii=False))
    return chars


def _write_jsonl(path: Path, records: list[dict]) -> None:
    """Write records as UTF-8 JSONL, one object per line, keys sorted for stable diffs."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            line = json.dumps(record, ensure_ascii=False, sort_keys=True)
            handle.write(line + "\n")


def build_dataset(cfg: RunConfig, *, execute: bool = False) -> DataStats:
    """Filter, dedupe and split ``cfg.data.input``; write train/val/stats only when executing.

    ``stats.chars`` counts the characters of each kept target — the reply text plus any tool
    call's name and arguments; ``stats.approx_tokens`` is ``ceil(chars/3.2)`` because no
    tokenizer is available offline.
    """
    data = cfg.data
    root = Path(data.input)
    if not root.is_absolute():
        root = Path(cfg.base_dir) / root

    excluded: frozenset[str] = frozenset()
    if data.exclude_cases:
        cases = Path(data.exclude_cases)
        if not cases.is_absolute():
            cases = Path(cfg.base_dir) / cases
        excluded = _exclusion_texts(cases)
    markers = tuple(marker for marker in data.exclude_context_markers if marker.strip())

    dropped: dict[str, int] = {}
    kept: list[tuple[str, dict, int, Path]] = []
    measured: dict[str, dict] = {}
    seen: set[str] = set()
    records_in = 0

    for origin, raw in iter_records_with_origin(root):
        records_in += 1
        record, reason = _normalize(raw)
        if record is None:
            _bump(dropped, reason or "invalid")
            continue
        if _is_excluded(_first_user_text(record["messages"]), excluded):
            _bump(dropped, "excluded_case")
            continue
        if _is_marked(_first_user_text(record["messages"]), markers):
            _bump(dropped, "excluded_context")
            continue
        efficiency = _efficiency_of(raw)
        if efficiency is not None:
            if data.agentic_require_clean_end and efficiency.get("clean_end") is not True:
                _bump(dropped, "unclean_session")
                continue
            ratio = efficiency.get("repeat_ratio")
            if (
                data.agentic_max_repeat_ratio is not None
                and isinstance(ratio, (int, float))
                and not isinstance(ratio, bool)
                and ratio > data.agentic_max_repeat_ratio
            ):
                _bump(dropped, "repeated_calls")
                continue
        messages = record["messages"]
        target = _target(messages)
        answer = target.get("content") or ""
        # A tool call is a complete target even when its text is empty, so the lower bound
        # only guards degenerate text replies; the upper bound and the token estimate still
        # count the arguments a call carries.
        if not target.get("tool_calls") and len(answer) < data.min_chars:
            _bump(dropped, "too_short")
            continue
        if len(answer) > data.max_chars:
            _bump(dropped, "too_long")
            continue
        if data.max_tokens is not None:
            total = sum(_payload_chars(m) for m in messages)
            if _approx_tokens(total) > data.max_tokens:
                _bump(dropped, "too_many_tokens")
                continue
        digest = _digest(messages)
        if data.dedupe and digest in seen:
            _bump(dropped, "duplicate")
            continue
        seen.add(digest)
        kept.append((digest, record, _payload_chars(target), origin))
        if efficiency is not None:
            # One session can contribute many records; key by session, not by record,
            # or a 40-turn session is counted forty times in the spend summary.
            session_key = record["source"].split("#", 1)[0] or record["source"] or digest
            measured[session_key] = efficiency

    if records_in == 0:
        raise MsftError(f"no records found in {root}")

    kept.sort(
        key=lambda item: (
            item[0],
            item[1]["source"],
            json.dumps(item[1]["messages"], ensure_ascii=False, sort_keys=True),
        )
    )

    keys = _passage_keys([record["source"] for _, record, _, _ in kept])
    groups = len({key for key in keys if key is not None})
    groups += sum(1 for key in keys if key is None)

    component_digests: dict[str, str] = {}
    component_protocols: dict[str, str] = {}
    record_components: list[str] = []
    for (_digest_value, record, _chars, origin), key in zip(kept, keys, strict=True):
        component = key if key is not None else f"record:{_digest_value}"
        component_digests.setdefault(
            component, _key_digest(key) if key is not None else _digest_value
        )
        component_protocols.setdefault(component, _protocol(record, origin))
        record_components.append(component)

    val_components = {
        component
        for component, component_digest in component_digests.items()
        if _in_val(component_digest, data.val_ratio)
    }
    if data.val_ratio > 0.0:
        by_protocol: dict[str, list[str]] = {}
        for component, protocol in component_protocols.items():
            by_protocol.setdefault(protocol, []).append(component)
        for protocol_components in by_protocol.values():
            if len(protocol_components) < 2:
                continue
            if any(component in val_components for component in protocol_components):
                continue
            val_components.add(
                min(
                    protocol_components,
                    key=lambda component: (component_digests[component], component),
                )
            )

    train: list[dict] = []
    val: list[dict] = []
    chars = 0
    sources: dict[str, int] = {}
    for (_digest_value, record, answer_chars, _origin), component in zip(
        kept, record_components, strict=True
    ):
        chars += answer_chars
        name = record["source"] or "unknown"
        sources[name] = sources.get(name, 0) + 1
        (val if component in val_components else train).append(record)

    if data.val_ratio > 0.0 and not val and train:
        # Warning, not error: a tiny or one-passage corpus legitimately cannot fill val, and
        # failing the build would break the train-only path; but a 0-record val must be loud.
        warnings.warn(
            f"val split is empty at val_ratio={data.val_ratio}: none of the {groups} "
            f"passage group(s) hashed below the ratio, so all {len(train)} records are in "
            f"train. Raise val_ratio, or set val_ratio: 0.0 to train on everything.",
            UserWarning,
            stacklevel=2,
        )

    stats = DataStats(
        records_in=records_in,
        records_out=len(kept),
        dropped=dict(sorted(dropped.items())),
        train=len(train),
        val=len(val),
        chars=chars,
        approx_tokens=_approx_tokens(chars),
        sources=dict(sorted(sources.items())),
        approx_tokens_method=APPROX_TOKENS_METHOD,
        efficiency=_efficiency_summary(list(measured.values())),
    )

    if execute:
        out = cfg.dataset_path
        out.mkdir(parents=True, exist_ok=True)
        _write_jsonl(out / "train.jsonl", train)
        _write_jsonl(out / "val.jsonl", val)
        payload = json.dumps(stats.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)
        (out / "stats.json").write_text(payload + "\n", encoding="utf-8")

    return stats
