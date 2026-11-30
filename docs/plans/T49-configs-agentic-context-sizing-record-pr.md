# T49 — configs: agentic context sizing + record provenance for the pi corpus

## Keywords

Keywords: max_seq_length, tool output slicing, meta.source, enable_thinking, tokenizer_config

## Goal

Make the first real training run on the pi corpus fit the box and keep its provenance. T48 made
628 agentic records trainable; this is the configuration and the two small data defects that
would otherwise waste that run.

## Time

Planned: 1h30m

## Measured input (2026-11-30, real shard `/tmp/t73real`, build `143b9d65df3aaa55`)

- `msft data build --config /tmp/pi-corpus-check.yaml --json` →
  `{"records_in":628,"records_out":628,"dropped":{},"train":608,"val":20}` — the corpus now
  normalises whole (before T48 it was `reason: no_user`, 1 of 9 messages kept).
- Real Qwen3.5-template token counts: full rows **p50 10 837 / p95 42 340 / max 62 901** tokens.
  **611 of 628 prompts exceed the shipped `max_seq_length: 4096`**, and truncation removes the
  target — a run at 4 096 would train on almost nothing.

## Steps

- [ ] Pick `max_seq_length` from evidence, not habit: 16 384 keeps ~410 rows, 32 768 keeps all.
      Write the VRAM arithmetic for the intended base (4B vs 9B, QLoRA, 4-bit, grad checkpointing)
      into this plan before touching a config.
- [ ] Slice tool output before rendering: cap each `tool` message at a fixed character budget
      (start at 4 000 chars) and mark the slice, so a reviewer can tell truncation from a
      genuinely short result. Re-measure the histogram; p95 must fall well inside
      `max_seq_length` or no row is trained end to end.
- [ ] Add a `configs/pi-corpus-*` config (a new file, not a fork of an existing one) whose
      `quantize.output` contains the run name — `msft` refuses a shared GGUF path on purpose.
- [ ] `data.py`: map the corpus `meta.source` (`sessions/<id>.jsonl#<n>`) into the record `source`
      so `sources` stops reporting `{"unknown": 628}`; a run must be traceable to its sessions.
- [ ] Render with `enable_thinking=False` for this lane: it is served with `think:false`, and
      training with thinking blocks teaches a behaviour the runtime disables.
- [ ] Cache `tokenizer_config.json` next to the tokenizer so rendering needs no network fetch.

## Done when

- A plan-level table: `max_seq_length` vs rows kept vs estimated VRAM, numbers taken from the
  histogram above.
- `msft data build` on the shard reports `sources` naming real session files, not `unknown`.
- Post-slicing histogram: p95 under the chosen `max_seq_length`, printed in this plan.
- A 1-step smoke train on the box completes with a nonzero loss and its first sample contains the
  template's tool block (T48's acceptance, still unrun: the laptop venv has no `torch`).
- `scripts/guard.sh` → `GUARD OK`.

<!-- provenance: row=b85117cf18e5 -->
