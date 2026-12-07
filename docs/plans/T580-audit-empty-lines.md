# T580 — repo copy of `audit_translation.py` still reports a bogus `empty lines 21`

## Keywords

audit, audit_translation.py, empty lines, trailing newline, skill copy, parity gate

## Goal

`scripts/audit_translation.py` in this repo prints `empty lines : 21` (every chapter) on a clean
21-chapter arm while the skill copy on the same files prints `empty lines : 0` and exits 0. The
repo copy compares line lists that still carry the trailing newline element, so every chapter looks
like it has a blank line and `rc=1` fails a good run.

## Time

Planned: 30m

## Steps

- [ ] Diff the repo copy against
  `~/.hermes/skills/software-development/machinum-pipeline-dev/scripts/audit_translation.py` and
  port the strip-both-sides fix.
- [ ] Add a regression test: a clean 2-chapter fixture must report `empty lines 0`, rc 0; one body
  line blanked must report 1 parity + 1 empty and exit 1.
- [ ] Re-run both copies on `samples/sample2-practical/chapters` and compare output byte for byte.

## Stopping number

Both copies agree on a clean arm (`empty lines 0`, rc 0) and on the blanked fixture (rc 1).

## Done when

`bash scripts/guard.sh` prints `GUARD OK` with the regression test in the suite.
