# T585 — after the exclusion, the lost protocol is line alignment, not the terms block

## Keywords

machinum-4b-w8-misc, line_parity, schema_validity, exclude_cases, heldout-50, T582, T583

## Goal

`machinum:4b-w8-misc` was trained on the honest split (T582: 140 of 433 rows excluded because they
overlap the 24 ruler cases; 260 train / 33 val). It scores **24/24** on the misc ruler and
**49/50** on heldout `terms_block` — better than v7's 22/24 and 48/50 — but `line_parity` fell from
v7's 48/50 to **44/50**, and `schema_validity` from 46/50 to **43/50**.

Those two numbers are the same defect: six of v8's seven schema failures are the same case ids as
its six line-parity failures (`book2-c1-2, c8-2, c9-1, c11-2, c12-1, c12-2, c18-1`). The model keeps
its JSON closed; it writes the wrong number of output lines.

The hypothesis to test: the exclusion removed proofread and translate rows whose value was the
one-output-line-per-input-line shape, so the corpus now under-represents line alignment. The
question is which protocol supplies that signal at 260 rows.

## Time

Planned: 1h

## Steps

1. Diff the excluded 140 rows by protocol (`excluded_case` breakdown) and count how many carried a
   line-for-line structure. Use the w8 build stats, not a new build.
2. Compare v8's six failing cases against their nearest train rows: is the failure a line-count
   mismatch (writes N-1 or N+1) or a merged/split paragraph? Classify each one; the answer decides
   whether the arm needs more rows or better rows.
3. Only if step 2 shows a shape signal: build one arm that restores proofread/translate line-aligned
   rows while keeping the exclusion, and train it in the loop's window.
4. Bar, fixed before the run: heldout `line_parity` >= 47/50 and `schema_validity` >= 45/50 with
   misc still >= 23/24.

## Done when

The six failing ids are classified with counts, and either an arm clears the bar or the entry
records why the corpus cannot carry both the exclusion and the line signal at this size.
