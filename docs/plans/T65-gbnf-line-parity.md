# T65 — replay the line_parity failures behind an exact-count GBNF

## Keywords

Keywords: gbnf, line-parity, constrained-decoding, llama.cpp, eval


## Time

Planned: 1h

## Goal

Measure whether a per-request GBNF that forces one `<result>` block per input line raises
`line_parity` on the cases that fail it, without costing chrF.

## Steps

1. Take the 12 held-out-50 cases where `line_parity` fails for `machinum:4b` and write them to
   `docs/material/.state/t65-cases.jsonl` (git-ignored).
2. Serve `machinum:4b` on llama.cpp with `--grammar-file` (Ollama honours `format`/GBNF on
   `/api/generate`; use the native API, not the OpenAI-compatible path).
3. Run each case twice at temperature 0, `think: false`: free, and behind the grammar that pins
   the block count to `expected_lines` and requires the closing tag.
4. Score both arms with `msft eval --predictions` and compare `line_parity`, `terms_block`, chrF.

## Done when

- Two prediction files exist and both pass through `msft eval`.
- The table in `out/weekend/T65/RESULT.md` reports the paired pass counts and the chrF delta.
- A grammar arm that raises parity and holds chrF is a candidate for the product path; a grammar
  arm that raises parity and drops chrF is recorded as a content problem, not a format fix.
