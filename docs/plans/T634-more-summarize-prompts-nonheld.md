# T634 — w12 held is 4-6 cases short: the count needed the leaked chapters

## Keywords

Keywords: summarize-holdout, item_count, count slice, build_count_slice, teacher export,
w12-held, N=6, N=8, N=10

## Time

Planned: 90m

## Goal

Hold the strict note count on chapters the arm never trained on. w12-held is the first arm the
24-case ruler actually holds out, and it misses 4 counts and 4 R6 caps.

## State at 2026-12-22 09:40 (measured)

- `machinum:4b-w12-held` = w10's slices, recipe and quant with `data.exclude_context_markers`
  set to the eight ruler chapters. Build: `records_in 731 | records_out 455 | train 422 | val 33`
  — 134 fewer train rows than w10's 556, all of them summarize rows.
- Grade, one window, both arms on `docs/eval/summarize-holdout.jsonl`, summarize system from
  `out/weekend/W4/cases/summarize.system.json`, raw files
  `out/ruler/20261222T093323-w12-grade/`:

  | arm | `item_count` | `summary_ratio` (R6) | `schema_validity` |
  | --- | --- | --- | --- |
  | `machinum:4b-w12-held` | 20/24 | 20/24 | 18/24 |
  | `machinum:4b-w10-counts` (control) | 24/24 | 22/24 | 22/24 |

- w12 count misses: `sum-hold-ch16-c` 17 for 10, `ch17-c` 16 for 10, `ch19-a` 7 for 6, one more;
  R6 0.279 / 0.292 / 0.324 on `ch04-c`, `ch16-c`, `ch17-c`.
- Cause: `data/slices/w10/summaries.jsonl` has 378 rows = 21 chapters x 6 prompts x N in
  {6, 10, 15}. Excluding 8 chapters leaves 234 rows (102 after the compact filter used in the
  analysis, 234 as built), so count supervision drops 38 % while the ruler asks the same 24
  cases at 6/8/10.

## Steps

1. Export more real teacher replies on the **13 non-held** chapters (1-3, 5-7, 9-10, 13-15, 18,
   20): more prompts per chapter (12 instead of 6) at N in {6, 8, 10} — `msft` slice builder
   `scripts/build_count_slice.py` plus a teacher export against `machinum:4b-w10-counts`
   (`think: false`, temp 0), keeping every row's `<context>` inside the 13 chapters.
2. Build `data/slices/w13` with the same other slices as w10 and the new summaries file;
   `scripts/build-summarize-holdout.py --check-config` must exit 0 (no shared window with the
   ruler) and the build must show 0 rows from chapters 4, 8, 11, 12, 16, 17, 19, 21.
3. Train, merge, quantize, export `machinum:4b-w13-held`, grade on the same ruler in one window
   against w12-held and w10.
4. Promote only if `item_count >= 22/24` and `schema_validity >= 21/24` on the held-out ruler.

## Done when

- The w13 slice's build numbers and the 24-case ruler grade are quoted with the command.
- Either the arm is promoted (with the old tag kept as revert) or the row closes on the number.
