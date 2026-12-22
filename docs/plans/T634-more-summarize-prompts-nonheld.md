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

- Corrected at 11:45 from the built dataset (`out/w12-held/dataset/{train,val}.jsonl`):
  - `data/slices/w10/summaries.jsonl` holds **63 distinct prompts** (21 chapters x N in {6, 10,
    15}) with 6 byte-identical copies each. The recipe trains with `data.dedupe: false` — the
    built w12 train still carries every 6-copy group — so all 378 rows train: the copies are
    weight, not new supervision.
  - w12's built train holds **210 summarize rows of 422** (78 at N=6, 60 at N=10, 72 at N=15);
    val 6 of 33. Summarize is 50 % of the rows, i.e. 39 distinct prompts, not the 234 rows the
    378-row arithmetic suggests.
  - The 4 count misses are all over-production and spread over all three counts: ch16-c 17 for
    10, ch17-c 16 for 10, ch19-a 7 for 6, ch19-b 9 for 8. N=8 appears in no w10 or w12 training
    row yet passes on 7 of 8 held-out chapters, so missing N=8 supervision is not the cause.
  - There is one distinct prompt per (chapter, count) — `summary.user.md` has no variant slot —
    so "12 prompts per chapter" as copies is a reweighting (50 % -> 67 % of rows), not new data.
  - book1 is not extra text for this axis: 6 synthetic chapters of 162-474 words, chapter 6 is
    lorem ipsum; a 10-note target there teaches over-production.

## Steps (revised 11:45)

0. Cheapest falsifier first: the teacher's count adherence at a count w10 never trained. In one
   window ask `machinum:4b-w10-counts` (`think: false`, temp 0) at N in {7, 8, 9} on 3 non-held
   chapters (9 requests, ~2 min) and count the `- ` bullets. If it answers 10 to "exactly 7",
   a new-count export yields no conforming rows and the axis closes before a train.
   `scripts/export_protocol_triples.py --protocol summary --note-count N --triples-out <file>`
   accepts any reply with >= 3 bullets and `scripts/build_count_slice.py` refuses a source whose
   targets do not carry the requested count, so non-conforming rows need a filter before the
   slice build.
1. Probe conforms at >= 7/9: export the **13 non-held** chapters (1-3, 5-7, 9-10, 13-15, 18, 20)
   at counts 7, 8, 9, 11, 12, 13, 14 (91 requests), drop non-conforming rows, build w13 with
   counts 6..15 (130 distinct prompts). Probe fails: run the reweighting arm instead (2x copies
   on every count, base included — `--repeats` covers only the `--count` sources today), so one
   variable (summarize weight) is measured and the axis closes on a number.
2. Build `data/slices/w13` with the same other slices as w10 (`dedupe: false`, the same
   `exclude_context_markers`) and the new summaries file;
   `scripts/build-summarize-holdout.py --check-config` must exit 0 (no shared window with the
   ruler) and the build must show 0 rows from chapters 4, 8, 11, 12, 16, 17, 19, 21.
3. Train, merge, quantize, export `machinum:4b-w13-held`, grade on the same ruler in one window
   against w12-held and w10.
4. Promote only if `item_count >= 22/24` and `schema_validity >= 21/24` on the held-out ruler.

## Done when

- The w13 slice's build numbers and the 24-case ruler grade are quoted with the command.
- Either the arm is promoted (with the old tag kept as revert) or the row closes on the number.
