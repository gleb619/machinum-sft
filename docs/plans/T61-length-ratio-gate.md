# T61 — no gate sees intra-line content loss in a translated chapter

Keywords: translate, gate, length-ratio, omission, parity, sample2, audit

## Goal

Add a per-chapter length-ratio check to the translate gate, so a chapter that loses a paragraph's
body while keeping its line count fails the run instead of passing `lint:parity`.

## Time

Planned: 60m

## Evidence (measured 2026-12-05, Qingqiu-MT-9B Q4_K_M, full 21-chapter book)

Run `7072fa33-20261205-violet-lpco`, block 6, conc 6, cache off, temp 0, reasoning off.
Chapter 8 reports `lines=16 calls=3 fallbackLines=0` and `lint:parity` reports 16/16 lines with
Cyrillic 0.99, but the two longest source paragraphs (433 and 350 chars: the detective's account of
the Anselm and of the declined inspections) came back as their opening question only
(`— А «Ансельм»?`, `— Кто их отклонил?`). Chapter 8 is 3 145 chars against 4 082 in
`chapters/normalized/chapter8.md` (ratio 0.77); the whole-book median ratio is 1.018, so the median
hides it. gemma-4-12B on the same source keeps 4 227 chars and both bodies.

`scripts/audit_translation.py` reports the same 0.77 as `ratio outliers` at the end of its output,
but nothing in the pipeline gate fails on it, and the auditor is a manual step.

## Steps

- [ ] Decide the owner: `packages/tools` translate stage assertion, or the sample's `lint:parity`.
- [ ] Flag a chapter whose target/source char ratio falls outside 0.85-1.15, and any chapter whose
      ratio moves more than 0.1 against the previous run of the same source.
- [ ] Make the message name the chapter, both counts and the ratio; keep it a hard error.
- [ ] Regress the Qingqiu chapter-8 shape with a small fixture (a two-paragraph reply collapsed to
      its opening sentence), and keep a clean 21-chapter run green.
- [ ] Re-run one full book on the fp8 gemma lane and confirm 21/21 with no new flags.

## Done when

- A book containing the chapter-8 shape fails the gate with chapter name and ratio.
- The clean 21-chapter gemma book still passes `lint:parity` and the audit.
- `pnpm typecheck`, `pnpm test` and `pnpm lint` are green; the change lands on `main` as one commit.
