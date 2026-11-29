# T21 — remote preflight: unreachable host exits 0

## Keywords

remote.py, preflight, _probe_cuda, _probe_python, _probe_disk, _probe_dir, Check, cli.py, EXIT_OK, tests/test_remote.py

## Goal

`msft remote preflight --execute` against a host that cannot be reached must exit non-zero. Today
`preflight()` returns `Check("ssh", "ok", …)` as soon as `shutil.which("ssh")` is non-null, without
running anything, and every probe maps a transport failure to `warn` (`_probe_cuda` at
`src/msft/remote.py:386`, `_probe_python` at `:396`, `_probe_disk` at `:420`, `_probe_dir` at `:436`).
`→ cli.py:501` returns 1 only when some row is exactly `fail`, so a dead box, a missing container
and a missing repo all print four warns and exit 0 — a CI or scripted gate passes.

## Time

Planned: 30m
Estimated: 7m30s

## Steps

- [ ] Make the `ssh` row honest: when `execute` is set, probe reachability once (the existing
      `_run_ssh` with `true`) and emit `fail` on a non-zero code, naming the first stderr line.
- [ ] Map a transport failure (`ssh` exit 255 or the same `_run_ssh` failure) in `_probe_cuda`,
      `_probe_python` and `_probe_disk` to `fail`, not `warn`. Keep `warn` for a reachable box with
      a usable-but-degraded state (`disk` under the warn line, missing remote dir).
- [ ] Add `tests/test_remote.py` cases with a stubbed `_run_ssh`: every probe at exit 255 →
      `preflight(...)` contains a `fail` row and `cli` returns 1; missing remote dir stays `warn`.
- [ ] Run `pytest -q tests/test_remote.py -k preflight` and `bash scripts/guard.sh`.

## Done when

- `pytest -q tests/test_remote.py -k preflight` passes, including the exit-255 case.
- `msft remote preflight --execute` against a bogus `MSFT_REMOTE_HOST` exits 1 (local check, no box
  needed beyond an unreachable name).
- `bash scripts/guard.sh` prints `GUARD OK`.

<!-- provenance: row=e83c5bb5b03a -->
