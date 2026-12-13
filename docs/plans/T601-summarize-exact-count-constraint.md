# T601 — summarize: an exact-count decode constraint for the residual over-production

## Keywords

summarize, item_count, exact count, GBNF, grammar constraint, decode-time, N=15,
docs/eval/summarize-holdout.jsonl, machinum:4b-w10-counts, T594, T65

## Goal

T594 supervised the requested note count and moved the 18-case ruler from 11/18 to 14/18
(N=15 0/6 -> 2/6). The residual is over-production, not a supervision gap: four of six N=15 cases
answered 16, 16, 20, 22 for `exactly 15`, and the two worst chapters are the ones with the most
material. Three chapters that w8 had never held now land exact, so the corpus change worked and the
model is trading the count against coverage.

This row tests the other lever on the same axis: a decode-time exact-count constraint on the
summarize task. Nothing is retrained.

## Time

Planned: 1h

## Steps

- [ ] 1. Read how the product constrains decoding today (`grep -rn "grammar\|grammarGbnf\|GBNF"
  src packages 2>/dev/null` and the ollama client call), and whether T65's exact-count grammar can
  be reused verbatim.
- [ ] 2. Write the grammar for a summarize reply of exactly N bullet lines, generated per case from
  `expected_lines`, and prove it rejects a 16-item reply while accepting a 15-item one: a local
  check, no GPU (a grammar that accepts everything is the failure mode to kill first).
- [ ] 3. One GPU window: probe `machinum:4b-w10-counts` on `docs/eval/summarize-holdout.jsonl`
  with the constraint, same system prompt and flags as the 2026-12-13 round, and grade with
  `msft.evaluate._evaluate_case` (`item_count`). Record the wall time beside the unconstrained arm
  from the same day.
- [ ] 4. Grade the same arm on `docs/eval/heldout-50.jsonl` with the constraint off, so a constraint
  that leaks into the other protocols is visible.

## Stopping number

`item_count >= 15/18` with `N=15 >= 4/6` on the 18-case ruler, against the unconstrained w10 arm's
14/18 and 2/6 (2026-12-13), with `heldout-50` gates unchanged at 44/50 line parity, 50/50 terms and
44/50 schema. Below that, the row is closed with the number and the constraint is not shipped.

## Done when

The measured table exists for constrained vs unconstrained on the same case set and flags, the
`heldout-50` gates are quoted for both, and the grammar's own rejecting case is recorded. Restore
the coder lane before the report.

## Rules

One GPU job at a time; the lane may be stopped for the window and must be restored with a real
completion plus per-card RSS. No corpus rebuild and no retrain. No commit from the experiment run;
the loop reviews and commits.
