# T69 — four English fragments survive into ch12, and ch18 keeps `Put это`

## Keywords

quality, untranslated, latin fragments, chapters stage, heretic tag, prompt, audit blind spot

## Goal

Both T67 arms leave the same untranslated English inside Russian prose: chapter 12 carries
`«You're собираешься упасть в воду»`, `Somewhere в проливе прозвучал паровой гудок` and
`There's люди в этом городе` (four Latin-word lines, count 4 = 4 in control and arm), and chapter 18
keeps `«Put это, Оконкво»`. `scripts/audit_translation.py` reports 0 foreign chars and
`lintLineParity` allows Latin (brands), so no gate sees it — the same blind spot class as the Han
characters inside a Russian word in an earlier book run.

Question: is the surviving-Latin rate lower under a prompt line that forbids English words in the
reply, or is it the heretic tag's weights?

## Time

<!-- Planned: the planning agent's commitment (>= 2m per step). Estimated: written by `at kanban estimate` — do not edit. -->
Planned: 30m

## Steps

- [ ] Count first, on the artefacts that exist: per chapter, the number of Latin-script tokens
  inside Cyrillic sentences for `runs/t67llama` and `runs/t577a2` (they share one number today:
  4 in chapter 12). State the denominator (lines, chapters).
- [ ] Add the check to the auditor as a *report* line (Latin word runs of 2+ chars inside a line that
  is otherwise Cyrillic), so the next run measures instead of eyeballing.
- [ ] A/B in inference only, one variable: the same 21-chapter run with one prompt line appended to
  the translate prompt (worked example per the repo's rule — never a bare restatement), against the
  unchanged prompt, same session, same lane.
- [ ] If the two arms agree on failure, say so and stop: it is weights, and only a corpus change
  moves it.

## Stopping number

The prompt arm cuts surviving English from **4 lines in ch12 to <= 1** across the same 21 chapters
with parity 21/21 unchanged. If both arms keep the same four lines, the finding is "weights" and the
row closes without a prompt change.

## Done when

- The surviving-English count per chapter is recorded for `runs/t67llama` and `runs/t577a2` (number
  and denominator), and the auditor prints it as a report line.
- The A/B result is written into this plan's Result section: either the prompt arm wins on the
  stopping number, or both arms keep the same four lines and the row closes as "weights".
