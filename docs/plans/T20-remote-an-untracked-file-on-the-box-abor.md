# T20 — remote: an untracked file on the box aborts the pull; the tick reports rc=None

## Keywords

Keywords: src/msft/remote.py, src/msft/deploy.py (pull), src/msft/experiments.py (_signal :739, _finish :817, tick :1011, _summary :1057), jobs.error, git pull --ff-only, tests/test_experiments.py

## Goal

w6-misc.yaml was untracked on the box then committed: pull aborts, tick rc=None 'watch lost'. Surface jobs.error.

`deploy.pull` runs `git fetch --all --prune && git pull --ff-only` on the box. An untracked file
that upstream now carries makes the pull abort ("untracked working tree files would be
overwritten"), so `pulled["ok"]` is False. In `_signal` (src/msft/experiments.py:739-748) that
failure maps to a refusal-shaped dict, but the tick path does not put the reason where the
operator looks: the job ends as failed/skipped with rc=None and the report line says
"watch lost" instead of naming the pull abort. The error text exists — it must reach
`jobs.error` in a form `msft experiments list` / the tick report actually shows.

## Time

<!-- Planned: the planning agent's commitment (>= 2m per step). Estimated: written by `at kanban estimate` — do not edit. -->
Planned: 1h
Estimated: 1h

## Steps

- [ ] Reproduce offline: in `tests/test_experiments.py`, stub the `deploy.pull` seam to return
      `{"ok": False, "returncode": 1, "stderr": "error: The following untracked working tree
      files would be overwritten by merge: configs/w6-misc.yaml"}` and run the tick; record
      what the row and payload look like today (rc=None, error dropped or generic).
- [ ] In `_signal`'s pull-failure branch, keep the refusal but make the error name the cause:
      pull rc=1 with an "untracked working tree files" / "would be overwritten by merge"
      stderr → "box has an untracked file blocking the pull; clean or track it on the box,
      then re-tick", keeping the generic "box could not fast-forward" for other codes.
- [ ] Surface `jobs.error`: the tick payload and `_summary` report line must include the error
      text for failed/skipped rows (not just counts), and `list_jobs` rows already carry
      `error` — verify the CLI/report path prints it instead of a bare rc=None/"watch lost".
- [ ] Add the stubbed-seam test asserting the end state: row status `failed` with the
      untracked-file message in `error`, payload reports it, no "watch lost" wording.
- [ ] Run `pytest -q tests/test_experiments.py` and `bash scripts/guard.sh`.

## Done when

- `pytest -q tests/test_experiments.py -k pull` passes: the stubbed rc=1 pull produces a row
  with `status == "failed"` and `error` containing "untracked" (not None).
- `python -m msft experiments list` on a queue with such a row prints the error text in the
  row output, not a bare rc=None.
- `bash scripts/guard.sh` prints `GUARD OK`.

<!-- provenance: row=379081b72493 -->
