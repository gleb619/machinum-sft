# T38 — arena: an empty reply counts as answered

## Keywords

arena.py, answered, reply, schema_validity, throughput, None, thinking, tests/test_arena.py

## Goal

The arena counts a reply as answered with `isinstance(row.get("reply"), str)`
(`src/msft/arena.py:587`, and the same predicate at `:558`). `""` is a string, so a thinking model
whose content came back empty — the documented `think: false` trap — reports `answered n/m` in full
while every reply is blank; schema validity is 0, but the answered column reads as a healthy run and
the throughput/rate arithmetic divides by the wrong denominator.

## Time

Planned: 20m
Estimated: -

## Steps

- [ ] Require a non-empty reply for `answered` (strip whitespace first) in both the summary row and
      the per-task row; leave `schema_validity` untouched.
- [ ] Report the empty-reply count as its own field (`empty n`) so the cause is visible without
      digging into predictions.
- [ ] Add `tests/test_arena.py` cases: a row with `reply: ""` → `answered` excludes it and `empty`
      counts it; a `None` row stays un-answered as today.
- [ ] Run `pytest -q tests/test_arena.py -k answered` and `bash scripts/guard.sh`.

## Done when

- A run of empty replies shows `answered 0/m` and a matching `empty` count.
- `pytest -q tests/test_arena.py -k answered` passes and `bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: row=2adb073399db -->
