# T603 — raw export stamps `requested_items` on records of protocols that have no count

## Keywords

export, raw.jsonl, requested_items, ner, summarize, scripts/export_protocol_triples.py, T599

## Goal

`export_protocol_triples.py` stamps `requested_items` into every `raw.jsonl` record it writes, so an
`ner` record (and any non-summarize protocol) carries a count field its prompt never asks for. T599
carried the field into the summarize *triples* and deliberately left the ner raw rows alone, because
changing them would alter an existing `raw.jsonl`.

The defect is small but it hides a real signal: a field that is always present cannot be used to
detect "this record declares a count", which is exactly the check `carry_requested_items` needs, and
a rebuilt corpus cannot tell a declared 10 from a stamped 10.

## Time

Planned: 30m

## Steps

- [ ] 1. Read `export_protocol`'s raw-record writer and list every protocol that reaches it
  (`summarize`, `ner`, and whatever `--protocol` accepts).
- [ ] 2. Stamp `requested_items` only when the protocol's own prompt carries a count; prove with a
  test per protocol that a `ner` record has no such key and a summarize record still has it.
- [ ] 3. Check every consumer of `raw.jsonl` in this repo (`grep -rn "requested_items" scripts src
  tests`) and state in the report which of them would see the key disappear.

## Stopping number

One test per protocol asserting the key's presence or absence, plus `ruff check .` clean and
`GUARD OK`. No default render changes: the triples output must stay byte-identical to T599's.

## Done when

The ner raw record has no `requested_items`, the summarize raw record still has it, the triples file
is byte-identical to what T599 writes today (sha256 quoted), and the consumer list is in the report.

## Rules

No GPU, no corpus rebuild. Any consumer that needs the stamped value on a non-summarize row is a
finding — stop and report instead of keeping the field for compatibility.
