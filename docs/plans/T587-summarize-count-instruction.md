# T587 — at 33.5 % typofix weight the summarize count instruction breaks

## Keywords

w4-summarize-val-1, w4-summarize-val-4, item_count, typofix weight, w9-tf92, T583, corpus balance

## Goal

`machinum:4b-w9-tf92` (typofix kept at 92 of 134 records, 33.5 % of supervised tokens) passes
`item_count` on only 4 of 6 excluded summarize cases: `w4-summarize-val-1` wrote **12** notes for
"exactly 10" and `w4-summarize-val-4` **14**. v7 (typofix 46, 20.5 %) showed the same over-run; v8
(46, exclusion list) and w6 (134) held the count. The ruler is honest — these cases are absent from
w9-tf92's training — so the instruction is degrading as the typofix share rises, not the data leaking.

## Time

Planned: 1h

## Steps

- [ ] Count how many summarize records in `data/slices/w7/v7-tf92` carry an explicit "exactly N"
      instruction and how many supervised tokens that slice holds, with `msft.protocols` as the
      classifier; print the arithmetic in `out/T587/SHARES.md`.
- [ ] Reproduce the defect from the recorded replies first:
      `msft eval --predictions out/w7/eval/w9-tf92/summarize/probe-predictions.jsonl --json` — it is
      0 GPU minutes and must show 2/6 failing before any corpus change.
- [ ] If the slice is thin, add summarize rows from the same teacher prompt (never invented prose) up
      to the same supervised share the w6 arm had, rebuild with `scripts/build_corpus_w7.py` and train
      one arm in a weekday window.
- [ ] Grade on the excluded cases only: `item_count` per case, plus heldout-50 `terms_block` to prove
      the typofix protocol does not regress while summarize is repaired.

## Result (2026-12-08 16:10, 0 GPU)

Refuted before any arm was trained; evidence in `out/T587/SHARES.md`.

- Defect reproduces from the recorded replies: `msft eval --predictions
  out/w7/eval/w9-tf92/summarize/probe-predictions.jsonl --json` → `item_count 0.6667`, exactly
  `w4-summarize-val-1` (12 notes) and `w4-summarize-val-4` (14).
- The slice is **not** thin: 126 of 126 summarize rows carry `exactly 10`, requested-N is `{10: 126}`,
  and 126/126 replies hold exactly 10 bullets — 34,956 supervised tokens, 16.6 % of the arm. Step 3
  ("if the slice is thin, add rows") does not fire.
- The premise has no monotone in weight: `item_count` is 5/6 at tf46 (v7), 6/6 at tf46+exclusion
  (v8), 5/6 at tf134 (w6) and 4/6 at tf92 (this arm). The one same-exclusion pair (v8 → tf92) is a
  two-case move on six cases.
- Verdict: the ruler cannot grade this gate. Widening it is T589; no summarize arm is queued.

## Done when

`item_count` is 6/6 on `out/weekend/W4/cases/summarize.jsonl` with `terms_block` still >= 46/50 on
heldout-50, and the two numbers sit beside the supervised share table. If no arm reaches 6/6, report
the count instruction as a measured frontier against typofix weight and close the row with it.

<!-- provenance: manual campaign 2026-12-08 -->
