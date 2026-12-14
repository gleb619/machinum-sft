# T65 — replay the line_parity failures behind an exact-count GBNF

## Keywords

Keywords: gbnf, line-parity, constrained-decoding, llama.cpp, eval

## Time

Planned: 1h

## Goal

Measure whether a per-request GBNF that forces one output line per input line raises
`line_parity` on the cases that fail it, without losing the trailing `<terms>` block or the
translation's content.

## State at 2026-12-14 09:10 (measured, not assumed)

T615 refuted the data lever: `machinum:4b-w11-linevol` fails the **same six** held-out-50 cases as
the w10 control, case for case — `book2-c1-2, c8-2, c9-1, c12-1, c12-2, c18-1`. Every one is a
2-line passage answered with 1 line (`expected 2 line(s), got 1` after `_split_terms` drops the
`<terms>` block). Both arms: `line_parity 44/50`, `terms_block 50/50`. Decode is the remaining
lever, so this row is the next experiment.

The row's original "12 failing cases" is superseded; the failing set is six.

## Steps

1. Serve the same artefact the `machinum:4b-w10-counts` tag holds
   (`/share/machinum-sft-out/w10-counts/model-machinum-4b-w10-counts.gguf`, 2 635 701 120 B, equal to
   the tag's blob) on `llama.cpp:full-cuda` with `-ngl 99 -np 1 --jinja -c 8192`. Co-residency with
   `vllm-coder` fails (T604: `cudaMalloc failed` for a 112 MiB buffer at 14.3 GiB/card), so the
   window stops the lane and restores it under a `trap`.
2. Paired design on **one engine**, so no engine difference can be credited to the grammar:
   - `free` — the product plain-mode render (`out/agent-reports/C-prompt/current-render.txt`), no constraint.
   - `grammar` — the same request with a GBNF pinning exactly `expected_lines` non-empty lines plus
     one trailing `<terms>…</terms>` block.
   Yesterday's ollama arm (44/50) is the cross-engine anchor; it is not re-measured.
3. Preflight each run: worker queue `pending 0 running 0`, lane `running`, one 1-line grammar request
   parsed before the 100-case round (an invalid GBNF fails on case 1 and the trap restores the lane).
4. Score with `msft eval --predictions` per arm, and with the round's own metric: `mean_break_delta`
   (distance between the source's line break and the reply's, as a share of text) and
   `mean_body_chars`. The scorer was calibrated offline: run on yesterday's ollama predictions it
   reproduces `44/50`, `50/50`, `mean_break_delta 0.0225` — the numbers in `docs/run-2026-12-14.md` §3.

Prepared runner: `out/ruler/t65-round.py` (git-ignored; `--grammar-only` prints the GBNF, plain run
is a dry run). Window: the weekday's single GPU window, 13:00–14:00.

## Done when

- `out/ruler/<stamp>-t65/{free,grammar}-predictions.jsonl` and `{free,grammar}-eval.txt` exist.
- `summary.json` carries both arms' `line_parity`, `terms_block`, `mean_break_delta`, `mean_body_chars`,
  plus a `paired` block computed on the cases both arms asked.
- The lane is back: `running/healthy`, a real completion, per-card RSS in the journal.

## Stopping number

A grammar arm is a **candidate** when `line_parity >= 49/50` (at least 5 of the 6 previously failing
cases recovered), `terms_block 50/50`, `mean_break_delta` no worse than this run's own free arm, and
`mean_body_chars >= 0.90` of that free arm — forced breaks at the wrong place show up as break delta,
and dropped content as fewer characters. The free arm of the same run is the reference; 0.0225 is
yesterday's ollama value and only a cross-engine anchor.

Read both bars from `summary.json`'s `paired` block, never from the two arms' own aggregates. The
grammar arm runs first and the 2400 s budget can truncate the free arm, so the two arms' aggregate
means can cover different case sets; `paired.body_char_ratio` and `paired.{grammar,free}_break_delta`
are computed on `paired.paired_cases`, the intersection. A `paired_cases` below 50 makes the ratio
the only honest comparison, and a `paired_cases` of 0 leaves no bar at all.

It is **refuted** when `line_parity <= 46/50`, or when parity rises but `mean_break_delta` is worse
than the same run's free arm or `mean_body_chars < 0.90` of free: that is a format trick costing
translation, not a fix.

## Rules

One GPU job; the queue must be idle; the experiment run does not commit; `RESULT: done|failed`.
