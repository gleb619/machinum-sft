# T599 — the teacher export's triples file keeps only `messages`

## Keywords

Keywords: export, requested_items, count-slice


## Goal

`scripts/export_protocol_triples.py --note-count N` stamps `requested_items` on its **raw** records
(`out/export/<protocol>/raw.jsonl`), but the triples file it writes is TL254's `buildSftTriples`
output verbatim, which keeps only `messages`. Measured 2026-12-12: a `--note-count 6` run wrote 21
rows whose key set is `['messages']`, so the count never reaches the slice.

`scripts/build_count_slice.py` therefore takes the count explicitly (`--count <items>:<path>`) and
adds `requested_items` itself. That works, but the flag's own contract reads as if the count
survives the export.

## Lever

Tooling clarity, not model.

## Time

Planned: 30m

## Steps

- [ ] Either inject `requested_items` into each triples line (one key, `messages` untouched, default
      render byte-identical) or say in the module docstring that only `raw.jsonl` carries it.
- [ ] Assert the chosen shape in `tests/test_export_protocol_triples.py`.

## Stopping number

A `--note-count 6` export whose triples file either carries `requested_items: 6` on all rows or a
docstring line stating it does not; the file's `messages` byte-identical either way.

## Done when

The triples file and its docstring agree, `tests/test_export_protocol_triples.py` asserts the chosen
shape, and `GUARD OK` is green.

## Rules

No GPU: reuse an existing raw.jsonl fixture. No commit of `data/`. The loop gates and commits.
