# T39 — remote: tmux launcher re-quotes --args and drops --execute

## Keywords

remote.py, _tmux_script, launch_tmux, shlex.join, sh -c, quoting, --arg, --execute, tmux, tests/test_remote.py

## Goal

`_tmux_script` (`src/msft/remote.py:720`) builds
`docker exec -i ollama sh -c '{pid_prefix}{inner}'` where `inner` is the shlex-joined command. Any
`--arg` value containing a space or a quote closes the outer single quote: with
`--arg '--prompt=a b'` the container receives `... --prompt=a` and `b --execute` as `$0`. The CLI
then runs its dry-run plan, exits 0, and `launch_tmux` reports the job started — a silent no-op
that costs a GPU slot and a false green. The launch must hand the command to `sh` as arguments, not
re-parse it from a string.

## Time

Planned: 35m
Estimated: 9m1s

## Steps

- [ ] Replace the paste-into-single-quotes shape with a single parse:
      `sh -c 'echo $$ > pid; exec "$@"' sh <inner tokens>` (or write the script to the box's state
      dir and exec that file). `$@` never re-tokenizes, so no argument can break out.
- [ ] Add a `tests/test_remote.py` case that builds the script for a command whose `--arg` contains
      `a b` and a quote, parses the result the way `sh` would (or asserts the `sh -c` body contains
      no interpolation of the argument), and asserts `--execute` survives as a separate token.
- [ ] Add a guard: if the command string contains `--execute` and the rendered script does not
      carry it, raise instead of launching.
- [ ] Run `pytest -q tests/test_remote.py -k tmux` and `bash scripts/guard.sh`.

## Done when

- The generated script carries `--execute` for an `--arg` with spaces and quotes.
- `pytest -q tests/test_remote.py -k tmux` passes and `bash scripts/guard.sh` prints `GUARD OK`.
- A real launch with a spaced `--arg` is verified once a GPU task needs it (journal line).

<!-- provenance: row=20f7f6e20cb7 -->
