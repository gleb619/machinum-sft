# Model tags: what each one is, and which one to run

This page covers the 4B family only — every `machinum:*` tag is a `misc` model. Translation of
book prose is a different tag with a different owner: see `docs/model-roles.md`.

The box serves one ollama instance; the machinum family is several tags of the same base
(Qwen3.5-4B) with different provenance. A tag is only meaningful next to the corpus it learned
from and the surgery it was given, so this page records both.

## The served tag

**`machinum:4b-w10-counts`** (`592b9c637021`, Q4_K_S `2 635 701 120 B`) is the `misc` tag the
pipeline runs, promoted 2026-12-13 over `machinum:4b-w8-misc` (`3ac9862f7286`). It won on the
summarize count, and the count is the axis that matters for the product:

| gate | `w10-counts` | `w8-misc` (previous) |
| --- | --- | --- |
| `docs/eval/summarize-holdout.jsonl`, 24 cases over 8 held-out chapters (T614), free decode | **counts 24/24**, R6 21/24 | not run on the 24-case ruler |
| `docs/eval/summarize-holdout.jsonl`, re-based N 6/8/10, free decode (18 cases, superseded) | counts 18/18, R6 15/18 | counts 13/18, R6 14/18 |
| same ruler, guarded json route (T608) | **18/18**, 3.41 s mean, zero retries | not run — it fails the route |
| `docs/eval/heldout-50.jsonl` (parity · terms · schema) | 44/50 · **50/50** · 44/50 | 44/50 · 49/50 · 43/50 |
| `docs/eval/block-50.jsonl` (3-id block, `block_id_coverage`) | **50/50** | 50/50 |
| `docs/eval/block6-50.jsonl` (6-id block = the product's `blockLines: 6`) | **50/50** | 50/50 (base is 50/50 too) |
| product stage, 21 book2 chapters, N=6 (T609) | **21/21 exact**, 66 s, zero retries, max R6 0.216 | `expected 10 notes, got 15`, then `got 38` |

The 24-case ruler's eight held-out chapters (4, 8, 11, 12, 16, 17, 19, 21) are inside w10's own
training set: `data/slices/w10/summaries.jsonl` carries all 21 chapters and the w10 config lists
`exclude_cases` but no `exclude_context_markers`, so 126 rows of those chapters survive the build
and 16 of the 24 ruler prompts are byte-identical to slice prompts (T631). Read the count cell as
format retention, not as a held-out measurement; the next summarize arm carries the markers and is
the first honest held-out count.

The 18-case rows were measured while the ruler's chapters were still inside the arm's own training
set (100 of 556 train rows carried them, T614) — read them as a format-retention check. The 24-case
ruler holds out 8 chapters and requires `data.exclude_context_markers`; the control grades
**24/24 counts** on it, including the two chapters (11, 17) no arm had been graded on. Both rulers
put the same three N=10 cases over R6 (0.286 / 0.274 / 0.257 of body), so the breach is the shape
N=10 asks for, not the model.

The count row is the re-based ruler (T611): arms N ∈ {6, 8, 10} and R6 graded per case. It replaces
the N=15 arm, which no chapter can satisfy; the old 14/18 total was N=15-contaminated and is written
off. On this ruler `w10-counts` holds the count on **every** case, and both N=6 and N=8 stay inside
R6 (12/12); the N=10 boundary arm breaches it on 3 of 6 chapters (0.257-0.286 of body). `w8-misc`
misses 5 counts and 4 R6 caps.

The promotion is a **tag property, not a pipeline property**: `w10-counts` obeys
`minItems = maxItems = N` and `w8-misc` ignores it, so the strict schema needs this adapter.
Two limits come with it. The tag holds the count only on the json notes route, which the sample
selects by default (`MT_SUMMARY_NOTES_COUNT=6` unless overridden; `bullets` keeps the old route)
— `docs/model-roles.md`, "How to wire it". And `writeSummaries` caps a summary at 25 % of the
chapter body (R6), which puts the legal count at N ≈ 6–8 on 682–905-word chapters; N=10 died at
202 words against a 170-word cap (T611). The ruler's eight held-out chapters — 4, 8, 11, 12, 16,
17, 19, 21 (see `--print-markers`) — must be listed in `data.exclude_context_markers` by any arm
graded on it, or the arm trains on the chapters it is scored against.

Not promoted, measured: `machinum:4b-w8w10-soup` (`a37ac1a1150a`), a rank-32 average of the two
deltas, graded **10/18** (T602). Revert = point `MT_OLLAMA_MODEL` back at `machinum:4b-w8-misc`;
both tags stay on the box.

Not promoted, measured 2026-12-14: `machinum:4b-w11-linevol` (`4e0ee327c561`) is w10's corpus with
the translate protocol supervised four times (176 of 688 train updates, 25.6 %, against 10.8 %). It
fails **the same six heldout-50 cases, case for case** as the control — 44/50 parity, 44/50 schema,
50/50 terms, both arms — and loses one count case on the 24-case ruler (23/24 against 24/24). So
translate weight is not the line-parity lever; the merge is a decode defect (T65). The GGUF is
`2 635 701 120 B`, w10's size to the byte, and the tag stays served as a measured loser.

The `heldout-50` parity column grades a prompt the product never sends: all 50 cases are two- or
three-paragraph plain units, while the product translates one paragraph per request and refuses a
fused block entry into `fallbackLines` (`docs/run-2026-12-14.md` §17, `chapter.ts:49-66`,
`lines.ts:192-196`). Read the column as paragraph-break retention, not as a product defect. T7
replaces it with a block-shaped ruler.


| tag | role | id | size | what it is | corpus | how it was made |
| --- | --- | --- | --- | --- | --- | --- |
| `machinum:4b` | `misc` | `3337790d35d5` | 2.6 GB | the shipped artefact: protocol learned, language is the base model's | 49 single-line pairs | `configs/qwen3.5-4b-lora.yaml` -> merge -> Q4_K_S |
| `machinum:4b-v2-data` | `misc` | `7a379d95227a` | 2.6 GB | second run, data arm: same hyperparameters, 2.7x corpus with multi-line samples | 135 records (49 single + 86 grouped) | `configs/machinum-4b-v2-data.yaml` |
| `machinum:4b-v2-tuned` | `misc` | `f97436212f97` | 2.6 GB | second run, tuned arm: r=16, alpha=32, lr 1e-4 on the same corpus | same | `configs/machinum-4b-v2-tuned.yaml` |
| `machinum:4b-heretic` | `misc` | `204984f5f7d1` | 2.6 GB | `machinum:4b` with the refusal direction projected out | same as `machinum:4b` | `scripts/abliterate.py --execute`, then Q4_K_S |
| `machinum:4b-w6-misc` | `misc` | `f356506d5c46` | 2.6 GB | misc-corpus arm, superseded by `w8-misc` | misc corpus before the T582 split fix | `configs/machinum-4b-w6-misc.yaml` |
| `machinum:4b-w7-misc` | `misc` | `de48f73be1a5` | 2.6 GB | misc-corpus arm, superseded by `w8-misc` | as `w6-misc` | `configs/machinum-4b-w7-misc.yaml` |
| `machinum:4b-w8-misc` | `misc` | `3ac9862f7286` | 2.6 GB | previous served incumbent; ignores the strict notes schema | 433 rows less the T582 exclusion (140) | `configs/machinum-4b-w8-misc.yaml` |
| `machinum:4b-w9-tf92` | `misc` | `956588817317` | 2.6 GB | typofix-weight arm; at 33.5 % typofix it wrote 12 and 14 notes for "exactly 10" (T587) | typofix floor 92 (T583) | `configs/machinum-4b-w9-tf92.yaml` |
| `machinum:4b-w10-counts` | `misc` | `592b9c637021` | 2.6 GB | **the served incumbent** — count supervision at N 6/10/15 | count slice, 378 rows (T597) | the w10 config -> merge -> Q4_K_S, host quantize |
| `machinum:4b-w8w10-soup` | `misc` | `a37ac1a1150a` | 2.6 GB | rank-32 average of the w8 and w10 deltas; measured loser, 10/18 (T602) | w8 + w10 | `scripts/soup_adapters.py --rank 32`, then merge |
| `machinum:4b-w11-linevol` | `misc` | `4e0ee327c561` | 2.6 GB | translate supervised x4; measured loser — identical six parity failures to w10 (T615) | w10 slice with `book1-parallel-v3` x4, 688 train rows | `configs/machinum-4b-w11-linevol.local.yaml` -> merge -> host Q4_K_S |
| `machinum:4b-w12-held` | `misc` | `f81f05b2982f` | 2.6 GB | first arm the 24-case summarize ruler really holds out; measured loser — `item_count` 20/24, R6 20/24, schema 18/24 against w10's 24/24, 22/24, 22/24 (T631, T634) | w10 slice with `exclude_context_markers` for chapters 4, 8, 11, 12, 16, 17, 19, 21; train 422 / val 33 | `configs/machinum-4b-w12-held.local.yaml` -> merge -> host Q4_K_S |

`machinum:4b-fullseq` carries the same digest as `machinum:4b` — two tags, one set of weights.
`machinum:4b-cov2` is an earlier experiment and is not part of this comparison.

## Which to run

- **Pipeline / production:** `machinum:4b-w10-counts` — see "The served tag" above.
- **Not served, whatever the BLEU table says:** `machinum:4b-v2-data` was the 2026-11 candidate
  (more data, unchanged recipe) and it is referenced **0 times** in `machinum-pipeline`. The table
  below is the translation-era comparison: both leaderboards scored **4 of the 6 cases**
  (`n_ref` 4), so every BLEU delta there is directional, not a ranking.
- **Uncensored prose:** `machinum:4b-heretic`. Same translation behaviour, no refusal on content
  the base model declines.
- **Reproducing an old number:** `machinum:4b`, then quote `docs/index.md` alongside it.

## What the comparison actually showed

Six EN→RU cases, `gpt-oss:20b` judge, `--seed 7 --num-predict 4096`, default arena prompt:

| model | schema | chrF | BLEU | judge f/f |
| --- | --- | --- | --- | --- |
| `machinum:4b-heretic` | 0.833 | 62.7 | 45.4 | 3.67/3.50 |
| `machinum:4b-v2-tuned` | 0.833 | 61.0 | 41.5 | 4.33/4.00 |
| `machinum:4b-v2-data` | 0.667 | 63.3 | 43.5 | 4.33/4.33 |
| `machinum:4b` | 0.667 | 63.1 | 43.3 | 4.17/4.00 |

Same cases, same models, the corpus builder's own system prompt instead:

| model | schema | chrF | BLEU |
| --- | --- | --- | --- |
| `machinum:4b-v2-data` | **1.000** | 62.9 | **45.6** |
| `machinum:4b` | **1.000** | 61.9 | 42.5 |
| `machinum:4b-v2-tuned` | **1.000** | 60.5 | 43.2 |

Two conclusions, in order of importance:

1. **Line parity follows the prompt, not (only) the corpus.** Under the prompt the model was
   trained with, every tag answers multi-line input line for line; under the arena's default
   prompt the multi-line cases collapse again. The capability is in the weights, but the
   instruction that switches it on is part of the model's contract.
2. **Data beat the hyperparameter arm.** `v2-data` gains ~3 BLEU over `machinum:4b` with the same
   recipe; `v2-tuned` (r=16/alpha=32, lr 1e-4) gains nothing on chrF and slightly loses BLEU.
   On 135 records, the corpus is the constraint, not the rank.

Abliteration is not free: `machinum:4b-heretic` drops the judge's fidelity/fluency by 0.5/0.5
against its parent, and gains 2 BLEU. It is a content-policy trade, not a quality upgrade — use it
where refusals matter and keep `v2-data` for the pipeline.

## The next thing to fix

The product does not send either of those prompts. It sends
`packages/tools/prompts/translate.system.md` — literary guidelines, "output exactly one translated
line per input line; do not add, merge or drop lines", an optional glossary block and a trailing
`<terms>` block. The adapter has never seen that instruction, so the honest third run renders that
prompt (with the placeholders filled for English -> Russian and no glossary) into the corpus, and
`msft arena` grows a `--system-file` so the comparison uses it too.

## Reproducing a tag

```bash
# data -> training -> quantise, on the GPU box through the queue
python scripts/pairs_from_book.py --en <book dir> --out data/v2/corpus.jsonl --groups 2,3
msft data build --config configs/machinum-4b-v2-data.yaml --execute
msft remote sync --local data/v2 --execute
msft remote signal data     --config configs/machinum-4b-v2-data.yaml --id 10-data  --timeout 20m --execute
msft remote signal train    --config configs/machinum-4b-v2-data.yaml --id 20-train --timeout 40m --execute
msft remote signal merge    --config configs/machinum-4b-v2-data.yaml --id 30-merge --timeout 20m --execute
msft remote signal quantize --config configs/machinum-4b-v2-data.yaml --id 40-quant --timeout 30m --execute

# the heretic twin
python scripts/abliterate.py --model out/merged-qwen3.5-4b-lora --out out/abliterated-machinum-4b --execute
python /opt/llama.cpp/convert_hf_to_gguf.py out/abliterated-machinum-4b \
    --outfile out/model-machinum-4b-heretic-f16.gguf --outtype f16
/opt/llama.cpp/build/bin/llama-quantize out/model-machinum-4b-heretic-f16.gguf \
    out/model-machinum-4b-heretic.gguf Q4_K_S
OLLAMA_CONTAINER=ollama bash scripts/ollama-export.sh out/model-machinum-4b-heretic.gguf machinum:4b-heretic
```

Queue ids sort lexicographically by (mtime, name), so number them `10-`, `20-`, `30-` — a job that
must follow another one cannot rely on the order it was typed in.
