# T30 — experiments: a refused cheapest row starves the weekday run

## Keywords

experiments.py, tick, _queued, limit, _config_guard, refused, budget, weekday, tests/test_experiments.py

## Goal

The weekday tick calls `for job in _queued(conn, limit)` (`src/msft/experiments.py:985`) with
`limit = 1`. If `_config_guard` refuses that single cheapest row (uncommitted config, the `T19` class
of failure), the loop `continue`s, the iterator ends, and the valid job behind it is never considered
that day — while the tick still exits 0 (see T23). The limit must bound jobs *started*, not rows
*examined*.

## Time

Planned: 30m
Estimated: -

## Steps

- [ ] Fetch the full queued list and `break` when `len(payload["started"]) >= limit`, so a refused or
      skipped row does not consume the day's budget.
- [ ] Add a bound on the scan (e.g. stop after `limit + refused` consecutive refusals) so a queue full
      of broken configs cannot loop forever.
- [ ] Add a `tests/test_experiments.py` case with two queued rows (cheap-uncommitted, mid-valid) at
      `--budget 1`: the valid row starts and the refused one is reported under `refused`.
- [ ] Run `pytest -q tests/test_experiments.py -k "tick or budget"` and `bash scripts/guard.sh`.

## Done when

- With one refused row ahead of a valid one, the valid row starts in the same tick.
- The tick's exit code reflects the refusal (T23), and `bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: row=3b641af86b76 -->
