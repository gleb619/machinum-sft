# T53 — the pinned glossary never reaches the translate prompt

Keywords: translate, glossary, slots, budget, names, parity

## Time

Planned: 2h

## Goal

Make a pinned name that occurs in the source arrive in the translation prompt, and prove it with an
assertion instead of eyeballing the output.

## Evidence (measured 2026-12-04, full book on llama.cpp -np 5)

- `[translate] chapter=N terms=0` on **21 of 21** chapters; the resolved slot list is
  `ner,vocab,priorTerms` — no `glossary`.
- Output keeps Latin names ("Fiona Doyle", "Nadia", "Fenwick Street") where the 2026-11-15 full book
  had «Файона Доул», «Надя», «Фенвик-стрит».
- `chapters/glossary.json` parses: 59 terms, 53 with a non-empty `ru`. So the artefact is fine and
  the *slot* is the defect.
- Suspected cause: `loadGlossaryAccounting` renders the whole glossary (59 lines, up to 1 024 tokens,
  priority 2) into every chunked part; the per-part budget (`budget.maxChars 24000`,
  `slotsReserve 3000`, `outputReserve 6000`) drops it, while the smaller `ner`, `vocab` and
  `priorTerms` blocks survive.
- `lint:parity` cannot see this: a Latin name inside Russian prose passes parity, Cyrillic share and
  foreign-script checks. Nothing in the current gate fails when pins are lost.

## Steps

- [ ] Reproduce on one chapter with the resolved-slot log: confirm which block is dropped and by
      which budget (add the measured char/token accounting for each slot to the log line).
- [ ] Decide the fix: render only the terms the chapter actually uses (the prompt builder already
      injects per-unit terms), or raise `slotsReserve` for the glossary, or shrink `budget.maxChars`.
      Prefer the first: a 59-line block in every part is the wrong shape.
- [ ] Add a regression: a test that a chapter whose source contains `Fiona Doyle` and whose glossary
      pins it must render a prompt containing `Fiona Doyle = Файона Доул`, and must fail loudly when
      the slot is dropped.
- [ ] Prove on a real 3-chapter window (`MT_ONLY_CHAPTERS=1,2,3`): `terms>0` per chapter and
      «Файона Доул» in `chapters/ru/chapter1.md`.
- [ ] Re-run `lint:parity` and the sample audit; both stay green.

## Done when

- The translate log shows `terms>0` for every chapter that has pinned names in its source.
- Chapter 1 of a real run contains «Файона Доул», «Надя» and «Фенвик-стрит».
- A test fails if the glossary slot is dropped again.
- `scripts/guard.sh` prints `GUARD OK` in the machinum-sft repo, and `pnpm test` plus `pnpm lint` are
  green in machinum-pipeline for the touched packages.

## Why not a retrain

The pins are prompt input, not a trained capability: no corpus change can fix a slot the budget
throws away.
