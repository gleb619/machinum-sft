# Model roles: `misc` and `translation`

Two models, two jobs, one box. A chapter of book prose is translated by the **translation**
model; everything else the pipeline does — summarisation into markdown bullets, NER / `<terms>`
extraction, glossary filling, proofreading and typo fixing, normalisation, short protocol
answers — runs on the **misc** model, the `machinum:4b` family this repo builds. A job that
needs both chains them in that order: translate on the big model, post-process on the 4B.
Neither model is asked to do the other's job.

The tag is a **deployment choice, not a property of the code**. It is written as a copyable
block once, under "How to wire it" below; every other page refers to a model by role and tag.

| role | tag | quant + size | resident VRAM | measured cost | what it is for | owned by |
| --- | --- | --- | --- | --- | --- | --- |
| `misc` | served: `machinum:4b-w10-counts`; family `machinum:4b`, `-v2-data`, `-v2-tuned`, `-heretic` | Q4_K_S, 2.63 GB | 3.2 GB at 8 192 ctx | ~40 s per chapter; 28–33 s on one 33-line chapter | bullet summaries, NER / `<terms>`, proofreading and typo fixing, normalisation, short protocol answers | this repo: built, trained, merged and quantised here |
| `translation` | `igorls/gemma-4-12B-it-heretic-GGUF:latest` | Q4_K_M, 7.4 GB | 8.4 GB at 32 768 ctx | ~60 s per chapter | EN→RU literary translation of book prose — and only that | an external GGUF served on the same box; this repo does not train it and must not imply it does |

Sizes, VRAM and per-chapter costs are `docs/model-candidates.md` ("How the two compare"); the
28–33 s figure is the 33-line chapter in `docs/pipeline-check.md`; the tag list and digests of
the 4B family are `docs/model-tags.md`.

## How to wire it

The model is chosen per **process invocation**, not per stage. A pipeline passes no backend —
"each LLM tool resolves the process backend at run time"
(`samples/sample2-practical/pipelines/preparation.ts:34`) — so the pipeline that wires the tool
decides which stage gets which instance. One block per role:

```bash
# misc — the 4B built here: summaries, NER / <terms>, glossary, preprocess, proofread
export MT_LLM_TOOL=ollama
export MT_OLLAMA_MODEL=machinum:4b-w10-counts
export MT_OLLAMA_URL=http://<gpu-host>:7869/v1
export MT_LLM_REASONING_EFFORT=none

# translation — the external 12B: EN->RU book prose, and only that
export MT_LLM_TOOL=ollama
export MT_OLLAMA_MODEL=igorls/gemma-4-12B-it-heretic-GGUF:latest
export MT_OLLAMA_URL=http://<gpu-host>:7869/v1
export MT_LLM_REASONING_EFFORT=none
```

Five things to check before copying, because the knobs are not the obvious ones:

- **`MT_OLLAMA_MODEL`, not `MT_LLM_MODEL`, selects the model on the ollama backend.**
  `resolveLlmConfig` resolves the model as input > tool > `meta.llm` > mt.json
  `settings.llm.model` > provider env (`MT_OLLAMA_MODEL`) > preset defaults > generic env
  (`MT_LLM_MODEL`) — `packages/tools/src/core/llm-config.ts:342-350`, and the ollama preset
  ships `gemma4:latest` as its own default (`packages/tools/src/core/ollama-tool.ts:13`), which
  therefore outranks a bare `MT_LLM_MODEL`.
- **`MT_LLM_MODEL_<STAGE>` is not on the product path.** `docs/roadmap.md:115` lists
  `MT_LLM_MODEL_SUMMARY|NER|PREPROCESS|TRANSLATE`, but the tools read only the flat `llm.model`,
  never `llm.model.<stage>` (`packages/tools/src/core/llm-config.ts:135-142`). Per-stage routing
  is the pipeline's job — a follow-up there, not in this repo.
- **`MT_LLM_REASONING_EFFORT=none` is mandatory.** On the OpenAI-compatible endpoint ollama
  ignores `think: false`; a thinking model then returns `content: ""` with the budget spent in
  `reasoning` (`docs/memory.md`, "`think: false` does nothing on the OpenAI-compatible
  endpoint").
- **`MT_OLLAMA_URL` must end in `/v1`** and, on this box, carries host port `7869`
  (`docs/memory.md`). Without `/v1` every call is a 404 from a server that answers `/api/tags`.
- **`MT_SUMMARY_NOTES_COUNT` is not something the operator exports any more.** The sample's
  summarize stage defaults to 6 strict json notes (`{"notes": [...]}`, `minItems = maxItems = 6`)
  and `pnpm run book` derives the count that fits R6 from the book's shortest chapter; set
  `MT_SUMMARY_NOTES_COUNT=N` to override and `MT_SUMMARY_NOTES_COUNT=bullets` to keep the
  markdown-bullet route. `writeSummaries` caps a summary at 25 % of the chapter body (R6), so
  N=6 is what 682–905-word chapters hold — evidence and the other gates: `docs/model-tags.md`,
  "The served tag".

## Changing the translation model

One edit: the `MT_OLLAMA_MODEL` line in the block above — or the same value as
`settings.llm.model` in the pipeline's `mt.json`. Nothing in this repo names it, so no code, no
config and no test here changes.

Then re-measure three things before believing the swap, in this order:

1. **Protocol gates** — `msft eval --predictions <recorded replies>`: `no_chatter`,
   `line_parity`, `schema_validity`. A model that fails one of these is a retry loop, not an
   upgrade.
2. **Line parity on a real chapter** — the pipeline's `chapterPairsLinter` plus
   `scripts/audit_translation.py`, which counts parity failures, metadata leaks, empty lines
   and foreign-script tokens over a finished book.
3. **tok/s and wall** — `msft arena` prints `tok/s`, `speed_index`, `p50 s`, `worst s` and
   `load s` side by side. A per-chapter time without the endpoint and the context size is not
   a number (`docs/arena.md`).

## What has not been measured

The 12B is a serving decision, not a measured artefact of this repo:

- **No `msft eval`.** There is no schema-validity, line-parity or chatter rate over a recorded
  reply set, so no gate result may be claimed for it.
- **No `msft arena`.** `docs/arena-cases.example.jsonl` holds 11 cases and none of them has
  been sent to this tag here: there is no BLEU, chrF, glossary, judge or `tok/s` number for it
  in this repo.
- **No wall-time table of its own.** The ~60 s per chapter is the single held-out chapter in
  `docs/model-candidates.md`, not a book-length run.

What does exist: that held-out chapter (book2 ch.1) at 17/17 lines, 0 metadata leaks, 0
foreign characters, Cyrillic share 0.79, and the three semantic examples — licorice drops,
the boats, the reel in the tin — all in `docs/model-candidates.md`. Quote those; do not derive
a quality score from them.

## Measured: the Strata / Inkling pilot (T45, 2026-12-09)

The coder lane was a **third** lane, not a role in the table above: pi's `qwen3-coder-30b-a3b`.
T45 asked whether Strata + Inkling-2-Mini SQ-15 + DFlash2 beats its 57 tok/s EXL3 build on this
box's 2 × RTX 4060 Ti. It runs, and the numbers are real, but **it is not adopted**: the lane it
was measured against no longer exists (pi moved to vLLM at 421 code / 351 bugfix / 92 prose,
`docs/lane.md:7-11`), and against that lane Strata loses on code and prose.

| arm (32 K ctx, parallel 1, temp 0) | bugfix | unittest | rename | codegen | prose |
| --- | --- | --- | --- | --- | --- |
| SQ-15 split over 2 cards, no draft | 177 | 90 | 123 | 82 | 54 |
| SQ-15 on one card (`--gpu 0`), no draft | 188 | 94 | 129 | 87 | 57 |
| SQ-15 on one card, **DFlash2 forced** (`--draft on`), 3 reps | **606** | **283** | **443** | **265** | **76** |
| + `STRATA_FUSE_CONVAB` / `ROUTE_TAIL_SKIP` / `GDN_TC_ANY_SMS` / `POOL_SPIN_US` | — | — | — | — | all four within 0.3 % of the no-draft split arm |

All values are decode tok/s from a streamed OpenAI request (`(completion_tokens-1) / (last chunk −
first chunk)`), 3 reps per prompt except the single-card no-draft and flag rows (1 rep each).
A fresh, uncached 256-token Russian prompt ran end-to-end at 55.9 tok/s, so the 76 is not a
conversation-cache artefact. Tool calling passed (`finish_reason=tool_calls`, `get_weather{city:
Kazan}`), and the bugfix and rename artifacts were correct by hand.

Three findings worth keeping:

- **DFlash2 does not run when the pack is split across cards on CUDA.** The engine says so and
  starts plain; forcing it on one card is what produces the 3-4× on code. The pack must sit on a
  single 16 GB card, which SQ-15 (14.35 GB) only just allows.
- **The four upstream `STRATA_*` flags from Habr 1117050 are Qwen/MoE kernel switches** and are
  no-ops on Inkling — the fork's per-flag deltas do not transfer, which is why the arm exists.
- **Strata's own auto-tuner is wrong on this card**: it measured "1.01x, plain decoding 37 tok/s"
  and turned drafting off, while forced-on measured 606 tok/s on bugfix and 56.7 no-draft on
  prose. Treat its drafting verdict as advisory, never as a result.

## See also

- [model-tags.md](model-tags.md) — every `machinum:*` tag: corpus, hyperparameters, digest.
- [model-candidates.md](model-candidates.md) — the two models side by side, and every
  discarded candidate with the measurement that eliminated it.
- [pipeline-check.md](pipeline-check.md), [score-improvement.md](score-improvement.md),
  [arena.md](arena.md) — 4B-as-translator records from before the split: the numbers stand,
  the role has changed.
