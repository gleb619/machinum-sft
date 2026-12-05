# T63 — a tools merge leaves `dist` stale, so a book run measures the old parser

Keywords: pipeline, build, dist, freshness, translate, gate, t61

## Goal

Make a stale `packages/tools/dist` visible before a book run, so a measured book number cannot come
from a parser the source no longer has. `mt` executes `dist`, never `src`.

## Time

Planned: 30m

## Evidence (measured 2026-12-05, fp8 gemma-4-12B TP2 lane)

T61 (content-loss gate) merged to `machinum-pipeline` `main` at 13:06 UTC (`1a6e280a`).
`packages/tools/dist/normalization/translation-stage/lines.js` was built at 11:31 UTC and held no
`ContentLossError`. A full 21-chapter book run at 13:47 UTC (`7072fa33-20261205-teal-dd7y`, block 4,
conc 12, 125.3 s, 84 calls, 0 fallback lines) reported `lint:parity` 21/21 while chapter 12's line 3
came back at 134 chars against a 253-char source — the fog sentence was dropped and the parity
linter cannot see it.

`pnpm --filter @mt/tools build` (rc 0, 4 occurrences of `ContentLossError` in the emitted file) and a
re-run of the same arm (`amber-3l3s`, 121.9 s, 86 calls) repaired chapters 12 and 18 in place with 2
per-line re-asks and passed the audit at ratios 0.974-1.054.

## Steps

- [ ] Ask the running artefact, not the git log: compare `packages/tools/dist/**/*.js` mtimes with
      `packages/tools/src/**` and fail the book runner with one line naming the stale package.
- [ ] Add the same assertion to the sample's `runner:chapters` script (or a `preflight` step) so a
      timed arm cannot start on a pre-merge build.
- [ ] Regress it: touch a source file newer than dist and assert the preflight refuses.
- [ ] Document the check in `docs/memory.md` beside the existing "mt runs the built package" note.

## Done when

- A book run with a stale dist refuses before the first LLM request, naming the package and both
  mtimes.
- A rebuilt tree passes the preflight and the 21-chapter book still gates green.
- `pnpm typecheck`, `pnpm test` and `pnpm lint` are green on the change.
