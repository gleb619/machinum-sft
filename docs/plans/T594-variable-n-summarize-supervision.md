# T594 — supervise the requested note count, not only `exactly 10`

## Keywords

summarize, item_count, variable N, note count, corpus shape, data/slices/w7/v7/summaries.jsonl,
docs/eval/summarize-holdout.jsonl, msft probe, msft data build, teacher, T592

## Goal

T592's 18-case held-out ruler measures what the six-case ruler could not: the models hold a
requested note count only near the value the corpus supervised. Across four arms and 72 requests
(`item_count`, temp 0, one request per case):

| arm | N=6 | N=10 | N=15 | total |
| --- | --- | --- | --- | --- |
| `machinum:4b-w8-misc` (incumbent) | 5/6 | 6/6 | 0/6 | 11/18 |
| `machinum:4b-w7-misc` | 4/6 | 5/6 | 2/6 | 11/18 |
| `machinum:4b-w9-tf92` | 4/6 | 4/6 | 1/6 | 9/18 |
| `machinum:4b-w6-misc` | 4/6 | 3/6 | 0/6 | 7/18 |
| **by N** | **17/24** | **18/24** | **3/24** | 47/72 |

Two facts follow. Prose generalises: the incumbent answers 6/6 at N=10 on chapters no training row
saw, so the six-case ruler's 6/6 was a real capability, not memorisation. The **count** does not:
`126 of 126` summarize rows carry one instruction (`exactly 10`), so every other request
over-produces (N=15 replies carried 16-31 notes). Production renders `{{count}}`
(`packages/tools/prompts/summary.user.md` in machinum-pipeline), so this is a product defect.

Deliverable: summarize rows whose requested count varies, built from real teacher replies, and a
trained arm that holds 15/18 on the ruler.

## Time

Planned: 2h

## Steps

- [x] 1. Pick the teacher and prove its own count adherence first: two held-out passages at N=6 and N=15,
  four requests, count the bullets. A teacher that misses its own instruction cannot supply
  targets; refute the row at this step rather than after a corpus build.
- [x] 2. Rebuild the summarize rows at N in {6, 10, 15} from the same teacher prompt: 21 chapter windows
  x 3 counts = 63 rows, each target a real reply, never invented. Keep the existing N=10 rows as
  they are so the arm changes one variable (count spread), not the prose.
- [x] 3. Rebuild the corpus (`exclude_context_markers` unchanged, typofix stride 92) and assert the
  count distribution is `{6: 21, 10: 21, 15: 21}` and that every target's bullet count equals its
  prompt's requested count.
- [x] 4. Train, merge, quantize to Q4_K_S, export as a new tag `machinum:4b-w10-counts`. Never overwrite
  `machinum:4b-w8-misc`, the incumbent.
- [ ] 5. Grade on `docs/eval/summarize-holdout.jsonl` with the product summarize system prompt
   (`out/weekend/W4/cases/summarize.system.json`), plus `docs/eval/heldout-50.jsonl` so the
   format rulers do not regress.

## Stopping number

`item_count` >= 15/18 on the held-out ruler, with the N=15 slice >= 4/6 (today 0/6 for the
incumbent). A total below 15/18 keeps w8-misc served and records the arm as a measured loser.

## Done when

A new tag exists whose 18-case `item_count` is >= 15/18 with N=15 >= 4/6, the corpus count
distribution and per-row bullet counts are asserted in the build, and the incumbent's numbers are
quoted beside it on the same case set and flags. Restore the coder lane before the report.

## Rules

One GPU job at a time; the worker queue is the lock. The coder lane may be stopped for the train
and must be restored with a real completion plus per-card RSS. No invented prose: every target is
a teacher reply. No commit from the experiment run; the loop reviews and commits.

## Result

**Step 2 blocker — measured 2026-12-12 16:00 (`eb0c2f8`).** The slice is not 63 rows. Grouping
`data/slices/w7/v7/summaries.jsonl` by `sha256(messages[1].content)` gives 21 distinct prompts with
**6 accepted copies each** (126 rows, all `exactly 10`), so a 3-count slice is 378 rows. And
`scripts/export_protocol_triples.py` writes triples only to `data/summaries-v1/summaries.jsonl`
(21 rows, key set `['messages']`), so a `--note-count 6` run overwrites the N=10 source this step
says to keep. Filed as T597 before spending a GPU window on 42 teacher requests.

**Step 1 (teacher adherence) — measured 2026-12-12.** Same four ruler cases (chapters 4 and 16,
N=6 and N=15, held out of every build), temp 0, `think: false`, product summarize system prompt:

| teacher | N=6 | N=15 | requests | wall |
| --- | --- | --- | --- | --- |
| `igorls/gemma-4-12B-it-heretic-GGUF:latest` | 2/2 exact | 2/2 exact | 4 | 42.8 s |
| `gpt-oss:20b` | 2/2 exact | 0/2 (14 of 15 twice) | 4 | 53.9 s |
| `machinum:4b` family (13:24 round, same ruler) | 17/24 | 3/24 (w8 emitted 16-31 notes) | 6 per arm | — |

Decision: the 4B teacher is refuted for this row — it over-produces every count above 10, so it
cannot supply N=15 targets. `gemma-4-12B-it-heretic` is the teacher for the 63 new rows; its 15
bullets are content-bearing (chapter 4 reply: 15 distinct plot facts, no padding). The existing
126 N=10 rows stay untouched, so the arm changes the supervised count set, not the N=10 prose.
Export flag and tests: child run `cyan-swift-altair-1dpzz` against
`out/agent-reports/T594/spec-step2a.md`. Lane: stopped 14:16, restored 14:24 with a real completion
(`OK!`) at 13 770 / 13 738 MiB per card.

<!-- provenance: measured by the 18-case ruler, 2026-12-12 -->

**Step 3 (corpus rebuild) — measured 2026-12-12 18:26.** `data/slices/w10` holds the 378-row
summarize slice plus the four v7-tf92 components copied byte-for-byte, so this arm differs from
`machinum-4b-w9-tf92` in the count spread alone. `data/slices` is git-ignored, so the directory
reaches the box only by hand (`tar czf - -C data/slices w10 | ssh … 'tar xzf -'`); a config push
does not carry it. `msft data build` on the box: 731 records in, 589 out, 142 dropped as
`excluded_case`, train 556 / val 33, 296 663 tokens. The ruler exclusion keeps the spread —
summarize rows 6:126, 10:90, 15:120 — and the bullet sums are 756 / 900 / 1 800, i.e. rows x
count exactly on every count, so no training target lost its shape. Train
`train-20261212T125103Z-f7da` (epochs 3, seed 42, unchanged) started with the lane stopped
(34 / 2 MiB free per card) and merge `merge-20261212T125218Z-cd74` queued behind it.
Quantize cannot run in the worker (no `/opt/llama.cpp`, T584), so it runs as
`ghcr.io/ggml-org/llama.cpp:full-cuda` on the host, the route the w9-tf92 export used.

**Steps 4-5 (quantize, export, grade) — measured 2026-12-13.** Quantize and export on the host
(`out/w10-counts/finish.sh`, `ghcr.io/ggml-org/llama.cpp:full-cuda`, 71 s): Q4_K_S
`2 635 701 120 B`, tag `machinum:4b-w10-counts` (`592b9c637021`, `template source
gguf_chat_template`). One GPU window, both arms, same system prompt and flags, temp 0, `think:
false`:

| arm | N=6 | N=10 | N=15 | item_count | schema_validity | heldout-50 parity / terms / schema |
| --- | --- | --- | --- | --- | --- | --- |
| `machinum:4b-w10-counts` | 6/6 | 6/6 | 2/6 | 14/18 | 14/18 | 44/50 · 50/50 · 44/50 |
| `machinum:4b-w8-misc` | 5/6 | 6/6 | 0/6 | 11/18 | 11/18 | 44/50 · 49/50 · 43/50 |

Stopping number `>= 15/18 with N=15 >= 4/6` is **missed** (14/18, 2/6), so the incumbent stays
served and this arm is recorded as measured — but it dominates w8 on every axis measured and its
`heldout-50` failures are a subset of w8's. Residual at N=15: replies of `15, 16, 15, 22, 16, 20`
for `exactly 15`, worst on the chapters with the most material, so the remaining lever is
decode-time, not another corpus round. Row closed; constraint filed as T601.
