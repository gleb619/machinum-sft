# T609 — wire the guarded json notes route into the pipeline

## Keywords

summarize, notesFormat, json schema, item_count, machinum-pipeline, eval gate, T608, T606, T607

## Context

T608 measured the shipped route on the 18-case summarize ruler in one lane window
(`machinum-sft out/ruler/20261213T092128Z-t608-guarded/report.json`):

| arm | N=6 | N=10 | N=15 | total | mean wall |
| --- | --- | --- | --- | --- | --- |
| bullets control, no constraint | 6/6 | 6/6 | 0/6 | 12/18 | 3.38 s |
| guarded json + schema (T606 guards, T607 block) | 6/6 | 6/6 | 6/6 | **18/18** | 3.41 s |

Every guarded reply passed on the first attempt, zero retries, longest element 161 chars against
the 320 cap. The mechanism is in `machinum-pipeline` (`notesFormat: 'json'`, `responseSchema`,
`validateNotesJson`); nothing yet asks the pipeline for it.

## Goal

A pipeline run asks for `{"notes": [...]}` with `minItems = maxItems = <requested count>`, and the
count gate reads that shape instead of bullet lines.

## Question

Does the sample's summarize stage, switched to `notesFormat: 'json'`, keep every other gate green
and return exactly the requested count on two chapters plus the assembled book?

## Time

Planned: 1h

## Result (2026-12-13) — the route is wired, proven on 21 chapters, and R6 sets N

Step 1 needed `machinum-pipeline`, not this repo: `createNotesSummaryTool` existed but the product
stage used `createSummaryWriter` → `createSummaryTool`. ds-code threaded `notesFormat` and a
caller-supplied `count` through `createSummaryWriter` (`book-outputs.ts`, tool 1.0.0 → 1.1.0) and the
sample selects the json route only when `MT_SUMMARY_NOTES_COUNT=N` is set. I re-ran the gate on the
tree it left: `pnpm --filter @mt/tools build` 0, `pnpm typecheck` 42/42, `@mt/tools` suite
**1649 passed / 4 skipped / 0 failed**, `pnpm lint` 8/8 GREEN, bullets pin unchanged at 4934 chars /
`4b152757`. Committed locally as `3900a517`; mt is not pushed (297 ahead, T636/T638 own the release).

Step 2 landed in `fix(eval)` `0607a38`: `_check_item_count` now counts a `{"notes": [...]}` reply by
its array length. Step 3 was proven on the box's ollama over **all 21** normalized chapters, not two:

| arm (same window, book2 `chapters/normalized`, 6 notes requested) | result |
| --- | --- |
| `machinum:4b-w10-counts` | **21/21 chapters, exactly 6 notes each**, 66 s, zero retries, max ratio 0.216 |
| `machinum:4b-w8-misc` (served incumbent) | failed: `expected 10 notes, got 15`, then `got 38` |

**The incumbent tag does not honour the schema.** w10 obeyed `minItems = maxItems` on all 21
chapters; w8-misc over-produced twice in three attempts and its first attempt also busted R6. So the
json route is a property of the tag, not of the route, and shipping it needs the w10 adapter (T594's
line) rather than a pipeline change.

**R6 caps the product count, and the ruler's N=15 sits above that cap.** `writeSummaries` rejects a
summary over 25 % of the chapter body. w10's notes run ~20 words each, so on 682-905-word book2
chapters the legal ceiling is N ≈ 6-8: the N=10 run failed at 202 words against a 170-word cap. The
ruler's own cases are 851-1008 prompt words, so its `N=15` arm needs ≤ 12-13 words per note to clear
R6 — a shape the measured replies do not have. `N=15 6/6` is therefore a real decode result for a
configuration the product rejects; the shipping number is the N=6 row.

Steps 3-4 done. The assembled `chapters/book/book.md` is a translation-stage artefact and this change
never touches that path, so the summary proof is the 21/21 file set instead.

## Steps

- [x] 1. Find the product caller of the notes tool (`grep -rn "createNotesSummaryTool\|summary-notes"
  samples packages`) and pass `notesFormat: 'json'` where a requested count exists; keep `count`
  wired to the request, not a constant. Done in mt `3900a517`, selected by `MT_SUMMARY_NOTES_COUNT`.
- [x] 2. Make the gate read the json reply: `validateNotesJson` already names the reasons; the
  eval/ruler path must count `notes.length`, not `- ` lines, when the arm is json. Done, `0607a38`.
- [x] 3. Prove it on `MT_ONLY_CHAPTERS=1,2` plus the assembled `chapters/book/book.md`; record the
  per-stage `calls=`/`fallbackLines=` line and the item count per chapter. Done on 21/21 chapters;
  the assemble stage is untouched by design.
- [x] 4. Confirm the bullets path is untouched: the default render stays 4934 chars /
  `4b152757` and `summary-notes` stays green. Confirmed after the mt build.

## Stopping number

Two chapters return exactly the requested count with `fallbackLines=0`, the assembled book exists,
and the bullets render hash is unchanged at `4b152757`.

## Done when

`pnpm build`, the touched package tests, `pnpm typecheck` and `pnpm lint` are green on the changed
tree; the run artefacts are quoted by path; nothing is committed by the run.

## Rules

No GPU: the sample stage can be proven against the box's ollama from the laptop. One model per run,
`MT_LLM_REASONING_EFFORT=none`, `MT_OLLAMA_URL` with `/v1`. Do not run the sample's `cleanup`.
