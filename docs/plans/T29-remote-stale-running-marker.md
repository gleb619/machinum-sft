# T29 — remote: a stale running marker blocks every launch

## Keywords

remote.py, _running_jobs, .worker/running, heartbeat, _box_busy, launch_tmux, tests/test_remote.py

## Goal

`_running_jobs` (`src/msft/remote.py:701`) treats every `.worker/running/*.json` on the box as a live
job, with no pid or heartbeat check. After a power cut or `docker compose down` the marker survives,
the worker is never restarted, and every `--tmux` launch refuses with the two-GPU-jobs OOM message
(`:821`) although nothing runs; only `--force` escapes, and nothing tells the operator the marker is
stale. The marker must expire on evidence, not on existence.

## Time

Planned: 45m
Estimated: -

## Steps

- [ ] Read the worker's `heartbeat.json` age (or the recorded child pid, checked with `kill -0`)
      alongside the markers; count a marker as live only when the heartbeat is fresh
      (e.g. under 5 minutes) or the pid is alive.
- [ ] Keep the refusal message honest: name the marker, its age and the reason it counts as running.
- [ ] Report stale markers to the operator (`msft remote status`) with a one-line cleanup hint
      (`rm …` or `msft remote reap`); do not delete them automatically.
- [ ] Add `tests/test_remote.py` cases: marker + fresh heartbeat → refused; marker + stale heartbeat
      → launch proceeds; marker + dead pid → proceeds.
- [ ] Run `pytest -q tests/test_remote.py -k running` and `bash scripts/guard.sh`.

## Done when

- A stale marker no longer blocks a launch, and `remote status` says why it is stale.
- `pytest -q tests/test_remote.py -k running` passes and `bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: row=c5b5a398c0dd -->
