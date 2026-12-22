# T627 — the 24-case summarize ruler's chapters are in w10's training set

## Keywords

Keywords: summarize-holdout, exclude_context_markers, R6, held-out, model-tags, data build

## Time

Planned: 30m

## Goal

Stop quoting a 24/24 count cell that was measured on chapters the arm trained on, and make the
next summarize arm held out on the chapter body, not only on the exact prompt string.

## State before (measured by the lever audit, 2026-12-22)

- `data/slices/w10/summaries.jsonl` carries all 21 book2 chapters at N 6/10/15. The 24-case ruler
  holds out chapters 4, 8, 11, 12, 16, 17, 19 and 21, and the w10 config lists `exclude_cases`
  but **no** `exclude_context_markers` (`docs/run-2026-12-14.md` §1 found the same leak).
- `_is_excluded` compares the whole prompt text, so a chapter sent at a different `exactly N` is
  not matched: 126 rows of the eight chapters survive the w10 build, and 16/24 ruler prompts are
  byte-identical to slice prompts.
- So the w10 cells `counts 24/24`, `R6 22/24` are a format-retention result. The honest product
  evidence remains the T609 stage run (21 book2 chapters at N=6, 21/21 exact, max R6 0.216),
  which is also on the arm's own book.

## Steps

1. Label the `docs/model-tags.md` row: state that the 24-case ruler's eight chapters were inside
   w10's training set, and that the next arm is the first held-out measurement.
2. Add the eight `exclude_context_markers` to `configs/machinum-4b-w10-counts.local.yaml`
   (git-ignored) and prove the build drops them (rebuild, count train rows per chapter).
3. Decide the `_is_excluded` upgrade: key the exclusion on the `<context>` body when present, with
   a test that a chapter at a different `exactly N` is excluded.

## Done when

- The doc row names the leak and the next arm's config carries the markers.
- A rebuild with the markers shows 0 train rows from chapters 4, 8, 11, 12, 16, 17, 19, 21.
