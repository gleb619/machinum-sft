# T59 — `lint:parity` counts the `terms:` frontmatter that translate-outputs writes

Keywords: translate, parity, frontmatter, terms, gate, sample2

## Goal

Make the parity gate usable when the `<terms>` report is enabled, or stop the reported terms from
reaching the chapter body file. Today `MT_TRANSLATE_TERMS=on` writes `---\nterms: …\n---` into
`chapters/ru/<n>.md`, and `lint:parity` counts those lines as prose.

## Time

Planned: 45m

## Evidence (measured 2026-12-05, fp8 vLLM TP2 seqs 12, full 21-chapter book)

Run `7072fa33-20261205-teal-56cd`, `MT_TRANSLATE_TERMS=on`, block 6, conc 12, cache off, temp 0:
`lint:parity` reports 7 `line-count` failures — chapters 3, 4, 6, 8, 12, 13, 17 with 46/34/36/46/38/40/36
RU lines against 33/27/29/33/31/33/29 prepared lines. The delta is exactly the frontmatter block (7
lines for one term, 13 for three). The same book with the switch off (`...-violet-rfkm`, 168.6 s)
passes `OK: 21 chapter(s)`, and restoring that tree also passes, so the text is not the cause.

Mechanism: `chapter-body-translator` collects `onTerms` into `pairs[].terms`
(`packages/tools/src/normalization/translation-stage/tool.ts:346`), the sample's outputs step renders
that as YAML frontmatter, and `lint:parity` compares that file line-by-line against
`chapters/prepared`.

## Steps

- [ ] Decide the owner of the fix: `lint:parity` should strip a YAML frontmatter block from both
      sides (it already ignores nothing), or the outputs step should write the terms to a sibling
      file instead of the chapter body.
- [ ] Implement the stripping with a regression test: a chapter whose only difference is a `terms:`
      frontmatter passes; a genuine line-count difference still fails.
- [ ] Re-run the terms-on book arm and confirm `lint:parity` reports 21/21 at the same 186.7 s.

## Done when

`MT_TRANSLATE_TERMS=on` produces `OK: 21 chapter(s)` with the terms frontmatter present, a regression
test covers the frontmatter case, and `docs/serving-decision.md` says whether terms stay off because
of tokens or because of the gate.
