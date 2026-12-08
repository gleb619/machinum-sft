# T585 — `--json remote status` cuts the worker payload to 4000 chars, so the loop's PROBE is not JSON

## Keywords

msft remote status, --json, MAX_OUTPUT, _tail, PROBE, experiments-loop.md

## Goal

`docs/experiments-loop.md` tells every tick to read the box with
`.venv/bin/msft --json remote status --execute`. That command returns a JSON envelope whose
`stdout` field is a string, and the string is truncated to its **last** 4000 chars by
`remote.py:591` (`stdout=_scrub(_tail(proc.stdout), host)`, `MAX_OUTPUT = 4000`, `_tail` keeps the
tail). The worker's own `status --json` is ~7 KB once the queue holds ~114 rows, so the envelope's
`stdout` starts mid-token (`ind": "merge"`) and cannot be parsed at all: the head — including the
first job rows — is gone.

Measured 2026-12-08 12:10 (queue `pending 1 running 1 done 95 failed 18`):

- `.venv/bin/msft --json remote status --execute` → rc 0, envelope 4809 bytes;
- `json.loads(raw)` → `JSONDecodeError: Expecting value: line 1 column 1` because the field is a
  truncated fragment;
- the fallback that works is the private `_run_ssh` helper, which the docs already describe as
  "anything the CLI does not wrap" — not as the way to read `status`.

Effect: a machine-readable flag with a deliberately broken payload. Every tick that trusts `--json`
either loses the head of the job list or re-derives the box state through a private import.

## Time

Planned: 20m
Estimated: -

## Steps

- [ ] Decide the contract: keep `MAX_OUTPUT` for the human `stdout` print, but let `--json` carry
      the full payload (or set a `truncated: true` flag and the byte count beside it).
- [ ] Keep `_scrub` on both paths so a host never leaks into the payload.
- [ ] Regression test: a synthetic worker payload over 4000 chars, asserted to round-trip through
      the envelope's `stdout` (`json.loads` succeeds and the first job id is present).
- [ ] Point `docs/experiments-loop.md` PROBE at whichever form the fix settles on.

## Done when

`msft --json remote status --execute | jq -e '.stdout | fromjson | .counts'` exits 0 against a queue
holding 100+ job rows, the new test fails on the current `_tail` call and passes on the fix, and
`bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: manual campaign 2026-12-08 -->
