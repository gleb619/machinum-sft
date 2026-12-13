writeSummaries rejects a summary over 25 % of the chapter body. w10 notes run ~20 words each, so on 682-905-word book2 chapters the legal count is N 6-8 (N=10 died at 202 words against a 170-word cap, T609). The ruler's N=15 cases are 851-1008 prompt words, so they need <=12-13 words per note to be reachable. Re-base the ruler's count arms to 6/8/10 (or gate R6 alongside item_count) so a green ruler row is a configuration the product can ship.

## Re-base decided (2026-12-13, tick 16:40)

Do both halves; they are one change, not two alternatives. Measured, not estimated: the six held-out
ruler chapters carry **748-905 body words**, so R6 allows **187-226 words** of summary. The tag
writes ~20 words per note, so N=6 is 120 words (legal on every case), N=8 is 160 (legal), N=10 is
200 (legal only above 800-word chapters), N=15 is 300 (legal nowhere). Probe: `chapter_passages()`
from `scripts/build-summarize-holdout.py` over `docs/eval/summarize-holdout.jsonl`.

1. **Arms become N ∈ {6, 8}**; keep N=10 as a recorded boundary arm and drop the N=15 cases. A green
   row must be a configuration the product accepts.
2. **Grade R6 per case**: `summary words / body words <= 0.25`, reported beside `item_count`. Item
   count alone cannot see this, and `writeSummaries` rejects the whole chapter on it.

The builder is `scripts/build-summarize-holdout.py` (counts and the `requested_items` assertion) and
the ruler is `docs/eval/summarize-holdout.jsonl`; `tests/test_evaluate.py` carries the `item_count`
cases. A re-based ruler invalidates every earlier total: re-grade the served tag on it once before
quoting a number, and write the old totals off as N=15-contaminated.

