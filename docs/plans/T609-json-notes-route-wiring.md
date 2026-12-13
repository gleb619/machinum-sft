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

## Steps

- [ ] 1. Find the product caller of the notes tool (`grep -rn "createNotesSummaryTool\|summary-notes"
  samples packages`) and pass `notesFormat: 'json'` where a requested count exists; keep `count`
  wired to the request, not a constant.
- [ ] 2. Make the gate read the json reply: `validateNotesJson` already names the reasons; the
  eval/ruler path must count `notes.length`, not `- ` lines, when the arm is json. Add the branch
  and a test for both shapes.
- [ ] 3. Prove it on `MT_ONLY_CHAPTERS=1,2` plus the assembled `chapters/book/book.md`; record the
  per-stage `calls=`/`fallbackLines=` line and the item count per chapter.
- [ ] 4. Confirm the bullets path is untouched: the default render stays 4934 chars /
  `4b152757` and `summary-notes` stays green.

## Stopping number

Two chapters return exactly the requested count with `fallbackLines=0`, the assembled book exists,
and the bullets render hash is unchanged at `4b152757`.

## Done when

`pnpm build`, the touched package tests, `pnpm typecheck` and `pnpm lint` are green on the changed
tree; the run artefacts are quoted by path; nothing is committed by the run.

## Rules

No GPU: the sample stage can be proven against the box's ollama from the laptop. One model per run,
`MT_LLM_REASONING_EFFORT=none`, `MT_OLLAMA_URL` with `/v1`. Do not run the sample's `cleanup`.
