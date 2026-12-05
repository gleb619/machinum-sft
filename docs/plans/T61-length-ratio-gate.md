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

## Evidence (measured 2026-12-05, adopted fp8 gemma-4-12B TP2 lane)

Run `7072fa33-20261205-green-vksa` (fp8 gemma-4-12B, `--max-num-seqs 12`, block 6, conc 12, cache
off, temp 0, reasoning off, 169.8 s wall, 63 calls, 0 fallback lines). Pairing all 310 block
entries with their own source lines finds **1 content loss in 310 (0.32 %)**: chapter 12 line 1,
253 -> 116 chars, ratio 0.46, the fog sentence gone. The source line is in the dumped block prompt,
so the model drops it. Chapter 18's loss from the 10:40 run did **not** reproduce in this run (its
sentence is present), so the omission is intermittent and a gate is its only detector.

A per-chapter ratio gate cannot see it: all 21 chapters sit inside 0.85-1.15, and chapter 12 reads
0.969 while missing a whole sentence. The per-chapter check remains useful for a collapsed chapter
(Qingqiu 0.77) and nothing finer.

Threshold measurement over the same 310 entries: `ratio < 0.60` flags 2 — the true loss plus
`"I've been sleeping badly."` -> «Я плохо сплю», a correct translation at ratio 0.56 (short source,
Russian shorter). `len(source) >= 120 chars and ratio < 0.70` flags exactly 1 and it is the true
loss. Acting on a flag costs one per-line re-ask (1 extra call against 63 for the book); per-line
mode is measured to return the dropped sentence in full.

## Steps

- [x] Decide the owner: `packages/tools` translate-stage assertion (per entry), with the sample's
      chapter check as a coarse secondary.
- [x] Assert per block entry: flag when `len(source) >= 120` and `len(translated)/len(source) <
      0.70`; re-ask the flagged entry in per-line mode and keep the longer answer.
- [x] Keep the per-chapter ratio at 0.85-1.15: it catches a collapsed chapter, not a dropped
      sentence (gemma chapter 12 reads 0.969).
- [x] Make the message name the chapter, the line index, both lengths and the ratio; a flag that
      survives the re-ask is a hard error (`ContentLossError`).
- [x] Regress both shapes (Qingqiu chapter-8 collapse, gemma chapter-12 single-sentence loss) and
      the 27-char line as a must-not-flag case: `packages/tools/tests/chapter-stage-content-loss.test.ts`.
- [x] Re-run one full book on the fp8 gemma lane and confirm 21/21 with no unrelieved flags:
      168 s, 64 calls, `fallbackLines` 1 (chapter 12, repaired), `lint:parity` OK 21, audit 0 parity
      failures / 0 leaks / 0 foreign chars. Branch `feat/t61`, commit `1a6e280a`.

## Done when

- A book containing the chapter-8 shape fails the gate with chapter name and ratio.
- The clean 21-chapter gemma book still passes `lint:parity` and the audit.
- `pnpm typecheck`, `pnpm test` and `pnpm lint` are green; the change lands on `main` as one commit.
