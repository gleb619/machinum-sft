# T48 — data: train on pi tool-call records (data-v2 + tools= in the chat template)

## Keywords

Keywords: data.py, train.py, apply_chat_template, tools, content blocks, tool_calls

## Goal

Make the training path able to consume agentic records, so the pi-shaped corpus that
`at corpus build` now produces (628 clean records, audit `ok:true`) can actually be trained on.
Today it cannot: the corpus is rejected whole, and the tool definitions never reach the prompt.

Evidence, measured 2026-11-30 on the real shard `/tmp/t73real` (build id `143b9d65df3aaa55`):

```
.venv/bin/python -c "from msft.data import normalize_record, _normalize, _from_messages; ..."
  reason: no_user
  _from_messages kept: 1 of 9      # only the system message survives
  roles kept: ['system']
  ROLES = ('system', 'user', 'assistant')
```

Three separate causes, each fatal on its own:

1. `_from_messages` keeps only `system|user|assistant`, so every `toolResult` turn is dropped.
2. `_text()` accepts strings only, so a `user`/`assistant` message whose `content` is pi's block
   array (`[{type:"text", text}, {type:"toolCall", name, arguments}]`) is dropped as empty.
   In the sample record that removes the only `user` turn — hence `no_user`.
3. `train.py` renders with `apply_chat_template(messages, tokenize=False, …)` and never passes
   `tools=`, so even a record that survives would train without the tool schema the model saw.

## Time

Planned: 2h

Spent: 19m24s (`ds-code`), plus operator verification. The run's own `--verify` exited 127 —
`ruff` is not on PATH here, it lives in `.venv/bin` — so the operator re-ran `ruff check .`
(clean) and `.venv/bin/python -m pytest -q` (0 failed, 0 errors).

Verified on the real shard by hand:

- `normalize_record` on a real pi record → `ok`, 6 tools carried in the wire shape
  (`{"type":"function","function":{…}}`, `constrainedSampling` dropped), roles
  `system, user, assistant, tool, assistant, tool, assistant, tool, assistant`, `tool_calls`
  present on all four assistant turns.
- `msft data build` on `/tmp/t73real/records.jsonl` → `{"records_in":628,"records_out":628,
  "dropped":{},"train":608,"val":20}`.
- 628/628 rows render with the upstream Qwen3.5 template: 0 rejected, 562 prompts change once
  `tools=` is passed.

Open for T49: real token counts (p50 10 837 / p95 42 340 / max 62 901) mean 611 of 628 prompts
exceed the shipped `max_seq_length: 4096`, and `sources` still reports `unknown` for every row.

## Steps

- [x] `src/msft/data.py`: flatten a content-block array to text, keep `toolCall` blocks as the
      turn's tool calls, map `toolResult` → role `tool` with `tool_call_id`/`name`, and carry the
      record-level `tools` array through `_normalize` instead of returning only
      `{messages, source}`. A record with tool turns stays trainable; only a record with no
      assistant turn is `no_assistant`, and only one with no user turn after tool expansion is
      `no_user`. Added one reason the plan did not name: `no_target`, for a record whose last
      turn is not an assistant (the trainer masks everything before the last turn, so a record
      ending on a tool result has nothing to learn). `tools` is written only when non-empty, so
      non-agentic records keep their exact old shape and digest.
- [x] `src/msft/train.py`: pass `tools=` to both `render_row` and `render_prompt` (from the
      record), so the prompt contains the same tool block the model saw at inference. The
      completion split stays `prompt = messages[:-1]` and passes the same `tools`, via a new
      `apply_template` helper.
- [x] Keep `completion_only_loss` masking the last assistant turn only; a test asserts
      `build_example` returns the full row's `input_ids` with `labels == [-100]*prompt_len +
      ids[prompt_len:]` for a tool-call target.
- [x] Tests in `tests/test_data_pi.py` (fixtures copied from the shard shapes and redacted: plain,
      full tool trace, tool error, tool-call-as-target) and `tests/test_train.py` (tools reach
      row and prompt, round-trip, script wiring).
- [x] `msft data build` on the 628-record shard; counts below.
- [x] `scripts/guard.sh --allow-dirty` → `GUARD OK` (ruff, pytest, `wrkflw validate` and
      `wrkflw run --runtime emulation` all green).

## Results (measured 2026-11-30, shard `/tmp/t73real/records.jsonl`, build 143b9d65df3aaa55)

Normalisation, one real record through the new code:

```
roles: ['system', 'user', 'assistant', 'tool', 'assistant', 'tool', 'assistant', 'tool',
        'assistant']
tools: 6   function keys: description, name, parameters   constrainedSampling: absent
```

All 628 records, rendered with the upstream Qwen3.5-4B `chat_template` (fetched
`tokenizer_config.json`, system `jinja2` 3.1.6) — the template shipped with the tokenizer, not a
hand-written one:

```
records 628 kept 628 rejected {}
plain-assistant targets 38, tool-call targets 590
prompts changed by passing tools 562   # the 66 records with tools=[] are unaffected
"# Tools" block missing 0   character-prefix failures 0   empty completions 0
```

`msft data build` (config copied from `configs/qwen3.5-4b-lora.yaml`, input the shard file):

| min_chars | records_in | records_out | dropped | train/val | chars | approx_tokens |
|-----------|-----------:|------------:|---------|-----------|------:|--------------:|
| 50 (shipped default) | 628 | 624 | `{too_short: 4}` | 605/19 | 217028 | 67822 |
| 0 (agentic) | 628 | 628 | `{}` | 608/20 | 217056 | 67830 |

The four `too_short` rows are text-only targets with no tool call — `"ok"`, `"Hi!"`,
`"FALLBACK-OK"`, `"DEFAULT-OK"` — i.e. the pre-existing lower bound doing its job, not a schema
rejection. A target that *is* a tool call is exempt from `min_chars` (its text is empty; the call
is the thing to learn); the bound still applies to text-only replies, pinned by a test.

Written rows carry `messages`, `source`, `tools`; one row parsed back has 6 tools and no
`constrainedSampling`.

Token counts, real Qwen3.5 `tokenizer.json` over all 628 rendered rows:

```
full row tokens:  min 21     p50 10837  p90 31686  p95 42340  max 62901
prompt tokens:    min 15     p50 10776  p90 31631  p95 42248  max 62743
target tokens:    min 5      p50 58     p90 266    p95 398    max 2773
over max_seq_length 4096:  612 full rows, 611 prompts
over 8192: 460 rows   over 16384: 218   over 32768: 60
```

**This is the blocker for the smoke train.** At the shipped `max_seq_length: 4096`, the prompt
alone exceeds the limit on 611 of 628 rows, so truncation removes the target and
completion-only loss has nothing to learn. The generated script now prints per-split row counts,
the longest row, and how many exceed `max_seq_length`, with a banner naming
`train.max_seq_length` and `data.max_tokens`. An agentic config needs `max_seq_length >= 16384`
(keeps ~410 rows) or a token filter / tool-output slicing; none of that is a code change, so it
belongs to the config task (`configs/` is outside this plan's scope).

Mask boundary, measured: `prompt` tokenises to exactly one more token than the common prefix with
the full row, on all 628 records. Cause is the Qwen3.5 thinking scaffold, not tools: the
generation prompt ends `<|im_start|>assistant\n<think\n` while the history rendering of that turn
continues `\n</think\n\n…`, so BPE merges the boundary newline. Pre-existing behaviour of this
template with the current renderer; the extra masked token is whitespace and the completion
starts at `</think`. Not changed here.

## Done when

- [x] `.venv/bin/python -c "from msft.data import normalize_record; ..."` on a real pi record
      returns `tools` (6 entries) and 9 messages with roles `system, user, assistant, tool,
      assistant, tool, assistant, tool, assistant`.
- [x] `msft data build` over `/tmp/t73real/records.jsonl` writes a dataset with `dropped: {}` at
      `min_chars: 0` (628/628), and at the shipped `min_chars: 50` drops nothing for a tool
      record — only 4 short text answers, listed above.
- [ ] 1-step smoke train: **not run here.** The local `.venv` has no `torch`/`unsloth`/
      `transformers`, and the cached Qwen3.5-4B snapshot has only `tokenizer.json` (no
      `tokenizer_config.json`), so the real-template proof above used upstream's template plus
      the `tokenizers` library. Run it on the box after fixing `max_seq_length`.
- [x] `scripts/guard.sh` → `GUARD OK`.

## Files changed

- `src/msft/data.py` — `_blocks`/`_tool_call`/`_from_tools`, `tool` role, `no_target`,
  payload-based target measurement.
- `src/msft/train.py` — `apply_template`, `tools=` through row/prompt/split, per-split length
  diagnostic.
- `tests/test_data.py` — tool turns are kept now.
- `tests/test_data_pi.py` — new: agentic normalisation and build.
- `tests/test_train.py` — new: tools reach the template, round-trip, script wiring, length report.
- `docs/plans/T48-…` — this file.

## Notes

- Nothing here changes the runtime serving path: llama.cpp on :5013 stays as it is.
- The 628 records are `oss 361 / scratch 267`, `over_ctx 67`, `dropped {tool_error 207, empty 3,
  deny_token 906}` — the deny-token drops are records whose text contained a client-repo token
  (SOLVA/bi_abs/`*client*`), dropped rather than redacted on purpose.
- Decisions that differ from a literal reading of the plan:
  - `tool_calls[].function.arguments` stays a **mapping**, not a JSON string: Qwen3.5's template
    does `tool_call.arguments|items`, which fails on a string. A string input is parsed.
  - Tools are normalised from pi's internal shape to `{"type": "function", "function":
    {name, description, parameters}}`. pi wraps them that way on the wire (checked in
    `dist/bundle`), and `constrainedSampling` is pi-only, so it is dropped to keep training and
    inference prompts identical.
  - `stats.chars` now counts the target payload (text + tool name + argument JSON), so the
    histogram is not zero for 590 tool-call targets.
- Open follow-ups (outside the file scope of this plan):
  - `configs/`: an agentic config with `min_chars: 0` and `max_seq_length >= 16384` (or a token
    filter) — required before the smoke train can produce a nonzero loss.
  - Records keep provenance in `meta.source` / `meta.cwd_class`; `_normalize` ignores them, so
    `stats.sources` is `{"unknown": 628}` and val splits by record digest (no passage windows).
    Mapping `meta.source` → `source` would restore per-session provenance.
  - `prompt` rendering could pass `enable_thinking=False`, matching the `think: false` clients
    (AGENTS rule 5); that would also remove the one-token boundary merge above.
  - Cache Qwen3.5-4B's `tokenizer_config.json` on this host so offline renders can use the real
    template.
