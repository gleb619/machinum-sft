# T588 — the summarize ruler is 6 cases, so `item_count` grades noise

## Keywords

item_count, summarize, ruler width, w4-summarize-val, out/weekend/W4/cases/summarize.jsonl, T587

## Goal

`item_count` is decided on **six** summarize cases. T587 measured four arms on them — v7 5/6, v8 6/6,
w6 5/6, w9-tf92 4/6 — a spread of two cases that the campaign doctrine calls noise below 30 cases.
Every later summarize decision (weight, data shape, prompt) therefore lands on an unreadable ruler.
Widen the set to >= 20 cases before any arm is compared on this gate again.

## Time

Planned: 1h

## Steps

1. Inventory the existing cases (`out/weekend/W4/cases/summarize.jsonl`, 6 rows, each asking
   `exactly 10` at 4,414–5,521 input chars) and where their text came from; discard any whose source
   is in `data/slices/w7/*` training text (the contamination rule of T582).
2. Build >= 20 cases from held-out prose with the same teacher prompt shape: an explicit
   `exactly N` instruction, N varied over at least 3 values (e.g. 6, 10, 15), each case carrying
   `expect.item_count = N`. Never invent prose — every input is a real passage from held-out text.
3. Store them under `docs/eval/` (tracked) with the build script beside `scripts/`, so the ruler is
   reproducible and reviewable; assert per case that N is present in the prompt and absent from the
   case id.
4. Re-grade the four recorded arms' summarize predictions on the new set with
   `.venv/bin/msft eval --predictions … --json` (0 GPU) and record the per-arm count.

## Done when

`>= 20` summarize cases exist under `docs/eval/`, a `msft eval` run over them reports `item_count`
per arm for at least the two arms already recorded (v8 and w9-tf92), and the entry states whether
the two-case gap T587 measured survives on the wider set. If it does not, T587's refutation stands
and no summarize arm is queued.

<!-- provenance: manual campaign 2026-12-08 -->
