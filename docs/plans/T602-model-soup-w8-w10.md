# T602 — model soup: average the deltas of two checkpoints from one LoRA recipe

## Keywords

model soup, checkpoint averaging, delta W, SVD truncate, rank 32, w8, w10, summarize,
item_count, docs/eval/summarize-holdout.jsonl, material 2026-12-13

## Goal

Source: `docs/material/notes/2026-12-13/yb2698-status-2130655104604963221-d260cc85.md` (twitter,
score 0.58), distilled into `docs/material/experiments.md` 2026-12-13. The claim: averaging the
deltas `ΔW = B·A` of two checkpoints from one finished LoRA recipe 50/50 and SVD-truncating back to
rank 32 keeps the useful directions of both.

We now have the exact pair that makes this testable. `machinum:4b-w8-misc` and
`machinum:4b-w10-counts` are the same base, the same recipe and the same seed, and they differ on
one corpus axis: w8 holds the count at N=6 (5/6) and N=10 (6/6) but not at N=15 (0/6), w10 holds
6/6, 6/6, 2/6. A soup is the cheapest hypothesis that w8's prose and w10's count spread are both
recoverable at once.

## Time

Planned: 2h

## Steps

- [x] 1. Locate both deltas on the box: `out/w8/adapter` and `out/w10-counts/adapter`
  (`adapter_config.json` for rank/target modules), and assert both share one base revision and one
  rank. A pair with different target modules is not averageable — stop there and say so.
  **Checked 2026-12-13 08:20:** both `/share/machinum-sft-out/{w8,w10-counts}/adapter` carry
  `base_model_name_or_path Qwen/Qwen3.5-4B`, `r 32`, `lora_alpha 16`, the same `target_modules`
  regex and an identical `adapter_model.safetensors` size (169 907 160 B). Averageable.
- [x] 2. Write the soup offline, no GPU: `ΔW = B·A` per module, average 50/50, SVD-truncate to rank
  32, rebuild `A`/`B`, save as a new adapter directory. Assert the rebuilt delta's Frobenius norm is
  within 10 % of the averaged delta's, and that the adapter loads through peft.
  **Checked 2026-12-13 08:45:** `scripts/soup_adapters.py` (2.3 s, CPU, 128 modules) wrote
  `out/w8w10-soup/adapter` — 169 907 128 B, `r 32 / alpha 32` (scale 1.0), `norm_ratio 0.99874`,
  worst module 7.6 % (`layers.2.mlp.down_proj`), sampled rebuild error equal to its Eckart-Young
  prediction to 5e-6, `peft.load_peft_weights` loads all 256 tensors, no NaN.
- [x] 3. Merge the soup adapter into the base (reuse `msft merge`'s path), quantize Q4_K_S and
  export as a new tag `machinum:4b-w8w10-soup`. Never overwrite w8 or w10.
  **Checked 2026-12-13 09:35:** merged dir 9 342 819 437 B; the worker quantize died on T584
  (no `llama.cpp` in the image), so convert + quantize ran on the host in the llama.cpp image —
  29.4 s + 34.9 s, f16 8 665 617 152 B, Q4_K_S 2 635 700 992 B, tag `a37ac1a1150a`, `ollama show`
  `qwen35 4.3B Q4_K_S`, `template source gguf_chat_template`. w8 and w10 untouched.
- [x] 4. One GPU window: probe the soup on `docs/eval/summarize-holdout.jsonl` (18 cases) plus
  `docs/eval/heldout-50.jsonl`, same system prompt and flags as the 2026-12-13 round, and grade with
  `msft.evaluate._evaluate_case`.
  **Checked 2026-12-13 09:35:** `out/ruler/20261213T093329-t602/` — item_count **10/18**
  (N=6 6/6, N=10 4/6, N=15 0/6) against w10's 12/18 free on the same server; heldout-50 42/50
  parity, 42/50 schema, 50/50 terms. Stopping number not met: measured loser.

## Stopping number

`item_count >= 15/18` with `N=15 >= 4/6` on the 18-case ruler, with `heldout-50` at or above w10's
44/50 parity, 50/50 terms and 44/50 schema. Below both arms' best per-slice cell (w10 14/18), the
soup is recorded as a measured loser and the material claim is refuted for this pair.

## Done when

The soup's 18-case table exists beside w8's and w10's on the same case set and flags, the adapter
identity check (same base, same rank, same target modules) is recorded, and the artefact is verified
by size (`ls -l`) plus `ollama show`'s `template source gguf_chat_template`. Lane restored with a
real completion and per-card RSS.

## Rules

One GPU job at a time. No invented targets and no retrain: the soup is arithmetic on two existing
adapters. If the identity check in step 1 fails, close the row with that finding instead of
fabricating a pair. No commit from the experiment run; the loop reviews and commits.

## Outcome

Closed 2026-12-13 09:35 as a **measured loser**. The soup is a real artefact
(`machinum:4b-w8w10-soup`, 2 635 700 992 B) but it scores 10/18 on the count ruler against w10's
12/18 on the same server, and 42/50 on both heldout-50 format gates against w10's 44/50. An
average of two behaviours splits the difference; it cannot keep the count behaviour only w10 had.
Same-tag re-runs stay possible because both parent tags remain served.
