# T614 — the summarize ruler leaks against its own arm and is too narrow

## Keywords

summarize, item_count, ruler, holdout, exclude_context_markers, leak, w10-counts, build-summarize-holdout

## Goal

`docs/eval/summarize-holdout.jsonl` is the ruler that promoted `machinum:4b-w10-counts`. Measured
2026-12-14 by an independent audit: every one of its 18 case passages is byte-present in
`data/slices/w10/summaries.jsonl`, the w10 build sets no `exclude_context_markers` (unlike
`w9-misc`), and 100 of the w10 arm's 556 train rows carry the six held-out chapter bodies. The
builder's own overlap assertion only compares against `out/w9` and `out/w8`. Six cases per N also
move the rate 16.7 pp per case, and no build supervises `exactly 8`.

Consequence: the 18/18 count cell in `docs/model-tags.md` is a format-retention result, not quality
evidence. The promotion itself stands on a different artefact — the product stage on 21 book2
chapters (T609, 21/21 exact, zero retries) — but the ruler cannot grade another arm until it is
honest.

## Time

Planned: 1h30m

## Steps

1. Builder: 8 held-out chapters (24 cases), `note_budget_words` per case, `--check-config` that
   rebuilds an arm's dataset in a temp dir and fails on any 200-char overlap, `--print-markers`,
   and a live positive control that must report a non-zero overlap on `data/slices/w10`.
2. Regenerate `docs/eval/summarize-holdout.jsonl`; one sentence in the ruler docs naming the 8
   chapters and the `exclude_context_markers` requirement.
3. Property tests for case count, note budget, the overlap check (must fail on a leaking corpus)
   and the marker rendering.

## Stopping number

`--check-config` on the w10 config exits **1** with a non-zero overlap count (the check is live),
the same call on a config carrying the 8 markers exits 0, and the regenerated file holds 24 cases.

## Done when

The builder regenerates the file byte-identically on a second run, the property tests pass,
`ruff check .` passes, and `msft eval` grades a saved prediction file against the new cases without
a `not applicable` gate.

## Rules

Worktree only, no commit from the agent, no GPU, no edits under `src/` or `configs/`.

<!-- provenance: measured 2026-12-14 by the audit of docs/eval/summarize-holdout.jsonl -->
