# T24 — experiments: created_at is UTC but the day filter is local

## Keywords

experiments.py, _now, created_at, _count, _summary, day filter, sqlite, material.today, tests/test_experiments.py

## Goal

`_now()` (`src/msft/experiments.py:130`) writes a UTC timestamp, while the day used by the queue and
the report comes from `material.today()` (local). `_count` (`:449`) and the summary query (`:1098`)
compare `substr(created_at, 1, 10)` to that local day. On a UTC+3 host a tick at 01:00 local stamps
the previous UTC date, so the job is listed under today's id `exp-<localday>-N` but excluded from
`done`, `failed`, `est_minutes` and `actual_minutes` — a run that happened is reported as zero.

## Time

Planned: 35m
Estimated: 9m18s

## Steps

- [ ] Make the stored timestamp local with an offset (`datetime.now().astimezone().isoformat(...)`)
      so the date prefix is the day the operator sees, and the offset keeps it unambiguous. Migrating
      old rows is not required: they only shift by one day at the boundary.
- [ ] Alternatively, keep UTC storage and convert in the two queries — pick one, not both; the rule
      must live in one function and be named in its docstring.
- [ ] Add a test with a fixed clock at 01:00 UTC+3 that asserts the row lands in that day's `done`
      and `actual_minutes`, and a second at 23:30 that must not leak into the next day.
- [ ] Run `pytest -q tests/test_experiments.py -k "day or summary"` and `bash scripts/guard.sh`.

## Done when

- A job created at 01:00 local is counted in its own day's summary.
- The ordering test (`exp-<day>-N` ids) still passes.
- `bash scripts/guard.sh` prints `GUARD OK`.

<!-- provenance: row=dbdbf262f9be -->
