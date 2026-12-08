# T581 — the 4B misc arm on a weight-balanced five-protocol corpus (v7)

## Keywords

machinum-4b-w7-misc, data/slices/w7, <terms> block, supervised-token balance, arena, heldout-50,
scripts/build_corpus_w7.py, configs/machinum-4b-w7-misc.yaml

## Goal

`machinum:4b-w6-misc` holds every misc gate but lost one translate contract: `terms_block` 46/50
against 50/50 for `machinum:4b-v3`, on the same 50-case ruler and the same system prompt
(`out/weekend/W6/RESULT.md`). Two measured causes, one corpus change:

- **The `<terms>` protocol is absent from its corpus.** 0 of 203 union records carry the block;
  `data/v3` carries it in 138 of 138. The four failures are model behaviour, not a token cap: the
  reply ends on a complete JSON array and `done_reason: stop` one token before `</terms>`, and a
  replay with `num_predict: 1024` is byte-identical (`out/agent-reports/A-truncation/REPORT.md`).
- **Supervised weight is skewed.** Typofix is 72.8 % of the trained tokens, summaries 4.2 %, and
  3 of 21 summaries records teach 11 bullets where the instruction says "exactly 10"
  (`out/agent-reports/B-corpus/REPORT.md`). No record reaches 4096 tokens, so length is not a lever.

The arm keeps every W6 hyperparameter and changes only the corpus, so a difference is attributable.

## Time

Planned: 1h15m
Estimated: -

## Steps

- [x] Build `data/slices/w7/v7` with `scripts/build_corpus_w7.py`: summaries x6, ner x2, proofread x3,
      typofix even stride 46/134, plus all 138 v3 translate pairs. Verified: 433 rows, 138/138
      translate records carry `<terms>`, all 126 summaries rows have exactly 10 bullets.
- [ ] `msft data build` on the config: 433 rows kept, 0 val, 0 dropped by filter.
- [ ] Train on the box (`train`, `merge`, `quantize`), one job at a time, after `docker stop
      vllm-coder` and an empty `ollama ps`.
- [ ] Export `machinum:4b-w7-misc` from the Q4_K_S GGUF (~2.63 GB, check the size, not the rc).
- [ ] Probe the same 24-case misc ruler and the 50 held-out translate cases with the HEAD product
      prompt (`out/agent-reports/C-prompt/current-render.txt`, 2342 B).
- [ ] Grade against `machinum:4b-w6-misc` probed under the same prompt.

## Done when

Stopping numbers, pre-registered before the run:

- **Primary:** translate `terms_block` **50/50** (w6 46/50, v3 50/50) on `docs/eval/heldout-50.jsonl`.
- **Guards:** every applicable gate on the 24-case misc ruler at least as many passes as w6 (24/24
  today); translate `line_parity` >= w6's count under the same prompt; `schema_validity` >= 39/50.
- **Artefact:** `out/w7/model-machinum-4b-w7.gguf` present at ~2.63 GB, tokenizer loads, tag answers
  a completion.
- A miss on the primary number falsifies the corpus hypothesis and the row goes back with the
  measured reason, not a rerun.
<!-- provenance: manual campaign 2026-12-08 -->
