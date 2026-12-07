# T66 — pinned-name miss rate over the 3-chapter arm

## Keywords

Keywords: glossary, pinned-names, quality, ruler, offline


## Time

Planned: 40m

## Goal

Turn the glossary fix into a quality number: for each glossary term that has a Russian form, does
the finished chapter use the pinned form, and how often does it drift?

## Steps

1. Read `chapters/glossary.json` (53 terms with `ru` in the 3-chapter arm) and `chapters/ru/`.
2. For each term, count English occurrences in `chapters/normalized/chapter<N>.md` and check the
   Russian chapter for the pinned form; count misses per chapter and overall.
3. Run the same scan on the pre-fix arm (`runs/` copy from 2026-12-06 morning) as the control.

## Done when

- `out/weekend/T66/RESULT.md` carries the miss rate per name for both arms and the pair of totals.
- The measurement names its script path so the controller can re-run it in under a second.
- No GPU, no model call: this is a text scan over two directories.
