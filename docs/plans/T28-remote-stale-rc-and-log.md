# T28 — remote: relaunching a session reads the previous run's .rc and .log

## Keywords

remote.py, _tmux_script, _tmux_paths, _probe_tmux, launch_tmux, .rc, tee -a, logs --wait, tests/test_remote.py

## Goal

The launcher writes `<session>.rc`, `<session>.log` and a stopped marker into `TMUX_STATE_DIR` and
never clears them (`src/msft/remote.py:741`). `_probe_tmux` (`:901`) tests `-f rc` before
`has-session`, and the script pipes through `tee -a`. Sequence: run `--session X` (rc written), the
session ends, relaunch the same `--session X`, then `msft remote logs --tmux X --wait` returns the
previous run's rc immediately, with the two logs interleaved. The verdict and the log belong to
whichever run wrote them, so a relaunch must start clean.

## Time

Planned: 25m
Estimated: -

## Steps

- [ ] Clear the stale files in the launch command: `rm -f <session>.rc <session>.stopped` and
      truncate `<session>.log` (`: > log`) before the first write. Keep the meta file, it is rewritten.
- [ ] Make `_probe_tmux` order explicit: a live tmux session means running regardless of a rc file;
      only use rc when no session exists, and require its mtime to be newer than the launch.
- [ ] Add `tests/test_remote.py` cases asserting the generated script contains the cleanup, and a
      probe case with a stale rc plus a live session returns `running`.
- [ ] Run `pytest -q tests/test_remote.py -k "tmux or logs"` and `bash scripts/guard.sh`.

## Done when

- A relaunch of the same session name starts with an empty log and no rc.
- `pytest -q tests/test_remote.py -k "tmux or logs"` passes and `bash scripts/guard.sh` prints
  `GUARD OK`.
<!-- provenance: row=e97b1d14f174 -->
