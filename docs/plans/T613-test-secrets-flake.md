# T613 — `test_secrets` fails inside the full suite and passes alone

## Keywords

pytest, flake, test_secrets, cross-test pollution, env file, gate, red suite

## Goal

Measured 2026-12-13 18:39 at `b914d75`, twice in a row on the same commit:

```
$ bash scripts/guard.sh          # first run
GUARD FAILED: pytest (exit 1)
FAILED tests/test_secrets.py::test_write_env_values_merges_and_is_private
E   AssertionError: assert 'new' not in '# keep\nOTH...743Xu1UQ==\n'
$ .venv/bin/python -m pytest tests/test_secrets.py -q
9 passed
$ bash scripts/guard.sh          # second run, same commit, nothing changed
GUARD OK
```

So the assertion is not wrong and the feature is not broken: another test in the same process leaves
state that makes the secrets module's write path emit the plaintext placeholder the assertion hunts
for. A suite that goes red once every few runs on a clean tree is worse than a red suite, because
every later gate result becomes a coin flip.

## Time

Planned: 1h

## Steps

- [ ] 1. Reproduce deterministically: run the full suite with `-p no:randomly` three times and record
  how many runs fail, then run `pytest tests/test_secrets.py tests/test_<suspect>.py` pairs to find
  the polluter. Suspect the module-level env or a fixture that writes `~/.mt` / a temp env file path.
- [ ] 2. Read `write_env_values` for module-level caching (a memoised path or a global dict would
  explain one failure per process, not one per test).
- [ ] 3. Fix the class, not the ordering: the polluter resets its own state in a fixture, or the
  writer stops reading process-global state. Do not mark the test `skip` and do not serialise the
  suite.
- [ ] 4. Add the regression: the pair that reproduces must pass in one process, in either order.

## Stopping number

Three consecutive full-suite runs at the same commit all print the same pytest rc, and the
`test_secrets` + polluter pair passes in both orders. Nothing else.

## Done when

A named polluter is in the row, the pair test exists, and three full runs agree. `GUARD OK` on the
commit that carries the fix.

## Rules

No GPU, no network. Do not relax the assertion and do not delete the test: the assertion is the
contract that caught a real leak once. No commit from the agent; the loop gates and commits.

## Resolved 2026-12-22 10:05 — the ciphertext, not another test, contained "new"

The assertion was `"new" not in text.replace("enc:v1:", "")`. A Fernet token is ~98 base64
characters, so a three-letter plaintext occurs inside it by chance (~1e-3 per run per value); the
failing run's HF_TOKEN ends `VbV_OvGak8new==`. No test leaves state in the module. The test now
parses the written file, asserts each value starts with `enc:v1:` and decrypts back to its
plaintext, which is deterministic and checks the actual contract. Row Done.
