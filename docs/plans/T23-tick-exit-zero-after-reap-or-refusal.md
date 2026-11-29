# T23 — experiments: tick exits 0 after a reaped-failed row or a refused config

## Keywords

experiments.py, _reap, tick, payload failed, refused, cli.py, EXIT_OK, experiments-daily.sh, tests/test_experiments.py

## Goal

`msft experiments tick` reports success for a day in which it lost a job. `_reap` (`src/msft/experiments.py:894`)
marks rows left `running` by a dead process as `failed` and returns only a count;
`payload["reaped"]` grows, `payload["failed"]` does not. A row refused by `_config_guard` at `:991`
goes to `payload["refused"]` and the loop `continue`s. `scripts/experiments-daily.sh` decides its
exit code from `failed`, so a killed-mid-watch job or an unpushed config yields a green cron line and
the loop that reads it believes the day ran.

## Time

Planned: 25m
Estimated: 6m26s

## Steps

- [ ] Make `_reap` report which ids it failed (not just a count), and add the reaped-`failed` ids to
      `payload["failed"]` (a row reaped as `done` must not count).
- [ ] Count `refused` in the same failure path: a refused row is a job that did not run, so the tick
      must exit non-zero whenever `refused` is non-empty. Keep the reason in `payload` and in
      `jobs.error` for the report.
- [ ] Extend `test_tick_reaps_a_row_a_dead_process_left_running` to assert `result["failed"] >= 1`
      and a non-zero CLI exit; add a test with a config guard refusal asserting exit 1.
- [ ] Run `pytest -q tests/test_experiments.py -k "tick or reap"` and `bash scripts/guard.sh`.

## Done when

- A tick that reaps one failed row exits 1 and prints it under `failed`.
- A tick that refuses the only queued row exits 1.
- `bash scripts/guard.sh` prints `GUARD OK`.

<!-- provenance: row=bdc88fe087f6 -->
