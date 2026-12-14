# T615 — w11-linevol: supervise the translate protocol four times in the w10-counts corpus

## Keywords

machinum-4b-w11-linevol, line_parity, w10-counts, translate weight, Qwen3.5-4B, LoRA, QLoRA, heldout-50

## Goal

The served tag `machinum:4b-w10-counts` holds the summarize count (18/18 on the ruler, 21/21 on the
book2 product stage) but merges two-line passages into one line: 7 of 50 heldout-50 cases fail
`line_parity`, and every one of those failures is a 2-line passage answered with 1 line.

Measured 2026-12-14 by an independent classification of the recorded replies and the corpora:

- The corpus is line-faithful (268 source lines -> 268 reply lines, 0 merges), so the failure is not
  a shape the model never saw.
- Row share, not corpus size, tracks the gate: v7 spent 138 of 433 updates (31.9 %) on translate and
  scored 48/50; w8 spent 65 (14.9 %) and scored 44/50; w10 spends 65 of ~600 (10.8 %) and scores
  44/50 (ollama route).
- `schema_validity` adds no information here: it is the roll-up of every applicable gate, so each
  parity failure is automatically a schema failure.

w11 changes one thing: `book1-parallel-v3.jsonl` is repeated four times in `data/slices/w11`, so
translate carries 176 of 688 train rows (25.6 % of updates) against w10's 10.8 %. Hyperparameters,
seed, exclusion and quantisation are identical to the w10 arm.

## Time

Planned: 2h

## Pre-registered stopping number

Graded on `docs/eval/heldout-50.jsonl` through the same ollama route as the control, temperature 0,
`think: false`:

- **PASS**: `line_parity >= 47/50` **and** `schema_validity >= 45/50` **and** `terms_block >= 49/50`
  **and** the count axis does not regress (`item_count >= 16/18` on the 18-case ruler).
- **REFUTE**: `line_parity <= 45/50` says translate weight is not the lever at this corpus size.
- Between those two, report "not measurable with this case set" (the box's batching already moves
  1-2 cases between identical runs).

Per-case prediction, fixed before the run: `book2-c1-2`, `book2-c9-1`, `book2-c12-2`, `book2-c18-1`
turn green. `book2-c4-1` and `book2-c8-2` fail in every arm measured so far and are not expected to
flip.

## Steps

1. `data/slices/w11` = `data/slices/w10` with `book1-parallel-v3.jsonl` x4 (138 -> 552 rows).
   Measured build: 1145 records in, 784 out, 361 `excluded_case`, train 688, val 96, 258 steps.
2. Config `configs/machinum-4b-w11-linevol.local.yaml` (git-ignored, pushed by `scripts/configs.sh`).
3. Box chain: `data` -> `train` -> `merge`, quantise on the host through the
   `ghcr.io/ggml-org/llama.cpp:full-cuda` image (the worker image still has no llama.cpp, T584),
   export as `machinum:4b-w11-linevol` with `scripts/ollama-export.sh`.
4. Probe both arms on `docs/eval/heldout-50.jsonl` and on the 18-case count ruler in one window,
   `msft eval` each, then the 21-chapter book2 product stage for the count axis.

## Done when

The tag exists with a size that matches a 4B Q4_K_S (~2.63 GB), `ollama show` reports
`template source gguf_chat_template`, both rulers are graded in the same window, and
`docs/model-tags.md` records the verdict — promoted only if the bar above holds.

## Rules

One GPU job at a time; stop `vllm-coder` for the window and restore it with a real completion plus
per-card RSS. No commit from any experiment run. Both tags stay served whichever wins.

<!-- provenance: measured 2026-12-14, classification report out/w11/t585-report.md -->
