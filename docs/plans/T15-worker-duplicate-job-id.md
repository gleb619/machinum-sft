# T15 — worker: the same job id queued twice runs twice

## Keywords

worker.py, signal, _validate_id, job id, inbox, running, done, worker reset, tests/test_worker.py

## Goal

`worker.signal()` (`src/msft/worker.py:137`) refuses a duplicate id only while the first copy is
still in `inbox/`: it writes `inbox/<id>.json` via `os.link` (`:165`) and raises `already exists`
on `FileExistsError`. Once the worker moves that file to `running/` (`:337`), or finishes it into
`done/` (`:399`), the inbox is empty and a second `signal()` with the same `--id` is accepted.

That is what happened to `w6-train2`: enqueued at 08:45:27 and again at 08:46:43, both ran
(17.9 min each, `out/weekend/W6/RESULT.md` row `w6-train2` rc=0 1057.6 s), and the second run
overwrote `logs/w6-train2.log` — the first run's output is gone. A job id is the join key between
an experiments row and its log/artifacts, so an id must name at most one run until the queue is
reset.

## Time

Planned: 25m
Estimated: 6m51s

## Steps

- [ ] Add the failing test first: in `tests/test_worker.py`, `signal(dir, "train", job_id="same")`,
      then move `inbox/same.json` to `running/` (as `_run_job` does) and call `signal()` again —
      assert `MsftError` matching `already exists`; repeat with the file in `done/`. Confirm both
      variants fail on today's code before the fix.
- [ ] Extend the existence check in `signal()` to the three queue stages — `inbox`, then
      `running`, then `done` — and raise the same `already exists` message naming the directory
      where the id was found. Keep the `os.link` claim in `inbox/` as the atomic guard for two
      concurrent writers of the same id. Check the order: `running` is written before `inbox` is
      unlinked and `done` is written before `running` is unlinked (`:337`–`:401`), so the three
      checks cannot miss a live job.
- [ ] Document the escape hatch in the error message: a deliberate retry needs `msft worker reset`
      (clears `inbox`/`running`/`done`, keeps `logs/`) or a new id. Note the semantics in the
      `signal()` docstring so the next caller does not "fix" it back by passing the same id.
- [ ] Run the focused tests with the default `-qq` overridden so the summary line is visible:
      `python -m pytest tests/test_worker.py -o addopts="" -q -k "never_overwrites or duplicate"`.
- [ ] Run `bash scripts/guard.sh` and fix any lint fallout (`ruff`, 100-column lines).

## Done when

- `python -m pytest tests/test_worker.py -o addopts="" -q -k "never_overwrites or duplicate"`
  prints `3 passed` and exits 0.
- Re-signalling an id that sits in `running/` or `done/` raises
  `job '<id>' already exists in <dir>; pass a different --id`, and no second file appears in
  `inbox/`.
- `bash scripts/guard.sh` prints `GUARD OK`.

<!-- provenance: row=efd7b4a2bfdb -->
