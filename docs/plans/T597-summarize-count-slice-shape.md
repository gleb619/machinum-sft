# T597 — the count slice is 6x the plan's row count, and the export has no output path

## Keywords

summarize, item_count, variable N, export_protocol_triples, data/slices/w7/v7,
data/summaries-v1, slice shape, T594

## Goal

T594 step 2 asks for "21 chapter windows x 3 counts = 63 rows". The corpus shape says otherwise,
and the tool that makes rows cannot write anywhere but the incumbent file.

Measured on the tree at `eb0c2f8` (2026-12-12):

- `data/slices/w7/v7/summaries.jsonl` holds **126** summarize rows for **21** distinct user
  prompts, i.e. 6 accepted copies per chapter — `sha256(messages[1].content)` groups as
  `Counter({6: 21})`. All 126 carry `exactly 10`.
- `scripts/export_protocol_triples.py` writes triples to `OUTPUT_PATHS[protocol]` only, which is
  `data/summaries-v1/summaries.jsonl` (21 rows, key set `['messages']`, so the shipped file also
  predates `requested_items`). A run at `--note-count 6` therefore **overwrites** the N=10 source
  the plan says to keep.

Consequence: a 3-count w10 slice is 378 rows, not 63, and the export as shipped cannot produce it
without clobbering its own input.

## Lever

Tooling, not model: one variable (corpus count spread) stays the T594 lever; this row only makes
the export able to emit a per-count slice.

## Time

Planned: 1h

## Steps

- [x] Add an output-path flag to `scripts/export_protocol_triples.py` (e.g. `--triples-out
      DIR/FILE`) that defaults to today's path, so the default run stays byte-identical; a test
      asserts the default destination is unchanged and the flag redirects both the file and the
      refusal messages. — `a2eee39`: `--triples-out` takes a `.jsonl` file or a directory, a
      `.jsonl` argument with two protocols is refused rc=2, refusal lines name the destination;
      `tests/test_export_protocol_triples.py` 21/21 (3 new), `GUARD OK` dirty and clean.
- [x] Add the merge step that builds a slice directory: N=10 rows copied untouched, N=6 and N=15
      rows from one teacher export each (21 requests per count), each accepted row duplicated 6x to
      match the shipped slice shape. — 17:15: `scripts/build_count_slice.py` (new, 9 tests) takes
      `--count <items>:<path>` because the teacher export's triples file keeps only `messages`, and
      writes `data/slices/w10/summaries.jsonl`. Both exports 21/21 accepted (N=6 128.8 s, N=15
      224.8 s, `igorls/gemma-4-12B-it-heretic`, temp 0, `think:false`).
- [x] Assert the slice: 378 rows, distribution `{6:126, 10:126, 15:126}`, every row has
      `requested_items`, and every target's bullet count equals its `requested_items`. —
      `wrote data/slices/w10/summaries.jsonl: 378 rows, distribution {10: 126, 6: 126, 15: 126}`,
      probe: `(6,6):126 (10,10):126 (15,15):126`, 21 distinct prompts per count, N=10 `messages`
      byte-identical to `data/slices/w7/v7`.

## Stopping number

A w10 slice with 378 rows, distribution `{6:126,10:126,15:126}`, zero rows missing
`requested_items`, and zero rows whose bullet count differs from the requested count.

## Done when

The flag and merge land with tests, the slice is built from real gemma-4-12B-it-heretic replies
(42 requests, no invented text), and T594 step 4 can point `data.input` at it.

## Rules

No GPU in this row (21 requests per count are the only spend, and they ride T594's window). No
invented prose. No commit of `data/`. The loop gates and commits.

<!-- provenance: measured 2026-12-12 on eb0c2f8 by the experiments loop -->
