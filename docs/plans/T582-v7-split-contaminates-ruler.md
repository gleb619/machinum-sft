# T582 — the v7 split puts every misc-ruler case into training

## Keywords

data/slices/w7, val_ratio, dedupe, held-out cases, out/weekend/W4/cases, T581, eval honesty

## Goal

`configs/machinum-4b-w7-misc.yaml` runs `dedupe: false` (required — the corpus balances by
repetition) and `val_ratio: 0.01` (required — the generated script hard-fails on an empty val,
`src/msft/train.py:441`). Two measured consequences on the built dataset:

- **The val split is pure translate**: `out/w7/dataset/val.jsonl` holds 46 rows, all 46 carrying a
  `<terms>` block; summaries, ner, proofread and typofix contribute 0. So
  `load_best_model_at_end` (which keys on `eval_loss`) selects the checkpoint on the translate
  protocol alone and the four misc protocols get no vote. Measured cause (independent recount,
  `out/agent-reports/E-recount/`): the split keys on the **source digest**, and the whole of
  `book1/chapter-5` — 46 translate paragraphs, a third of that protocol — hashed to one side, so
  `val_ratio: 0.01` produced 46 rows = 10.6 % of the corpus. Val is one chapter, not a sample.
- **The misc ruler is memorisation material**: 23 of the 24 cases in `out/weekend/W4/cases/*.jsonl`
  share text with a v7 train row (summarize 6/6, ner 6/6, proofread 6/6, typofix 5/6, measured by
  containment against `out/w7/dataset/train.jsonl`). The W4 split had held 10 of them out of W6's
  training; v7's own digest split put them back in.

A v7 misc score is therefore a format-retention check, not quality evidence. Only `heldout-50`
(book2, unseen) is honest for v7.

## Time

Planned: 30m
Estimated: -

## Steps

- [ ] Give the builder an explicit exclusion list: the 24 ruler cases' `user` texts never enter
      train, regardless of `val_ratio` or repeat count.
- [ ] Make val cover all five protocols: place components per protocol (at least one summaries,
      one ner, one proofread, one typofix, one translate component) instead of letting the digest
      hash land where it lands.
- [ ] Add a test: a corpus built from the W4 cases leaves every case's `user` out of train.
- [ ] Re-run the v8 arm only after this lands; quote the ruler's denominator as "unseen for v8"
      only when the exclusion list is empty for that ruler.

## Done when

`msft data build --config <v8>` prints a val split with at least 10 rows from >= 3 protocols, and a
containment recount over `out/weekend/W4/cases/*.jsonl` prints **0/24** shared with
`dataset/train.jsonl`. The v7 numbers keep their caveat in `docs/run-2026-12-08.md` — they are not
re-scored.
<!-- provenance: manual campaign 2026-12-08 -->
