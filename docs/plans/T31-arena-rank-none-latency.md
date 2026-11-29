# T31 — arena: --rank-by p50_reply_s ranks an untimed model first

## Keywords

arena.py, rank, p50_reply_s, ascending, sort key, leader, None, tests/test_arena.py

## Goal

`arena`'s ranker maps a missing metric to `0.0` (`src/msft/arena.py:820`):
`(row.get(name) or 0.0) if ascending else -(row.get(name) or 0.0)`. For `--rank-by p50_reply_s`
(ascending) a model that produced no timings — a crashed run, every reply empty — sorts to 0.0, ahead
of a working 5.0 s model, and is labelled `leader`. A missing measurement must sort last, never
first, in either direction.

## Time

Planned: 15m
Estimated: -

## Steps

- [ ] Map a missing value to `math.inf` when ascending and `-math.inf` when descending, so it always
      sorts last; keep the `(model,)` tiebreak.
- [ ] Mark the leader as none when its ranked field is missing, and say so in the rank line
      (`leader: - (no timing)`), rather than naming a model that was not measured.
- [ ] Add a `tests/test_arena.py` case: one row with `p50_reply_s = None`, one at 5.0 → the 5.0 model
      is first; reversed order for a descending axis.
- [ ] Run `pytest -q tests/test_arena.py -k rank` and `bash scripts/guard.sh`.

## Done when

- A no-timing model sorts last and is never `leader`.
- `pytest -q tests/test_arena.py -k rank` passes and `bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: row=78cf798275b6 -->
