# T32 — remote: deploy and remote_host() disagree which host is used

## Keywords

deploy.py, load_spec, remote_host, MSFT_REMOTE_HOST, configs/worker.local.yaml, preflight, tests/test_deploy.py

## Goal

`deploy.load_spec` resolves the host as `data.get("host") or os.environ[...]` (`src/msft/deploy.py:56`,
config wins), while `remote.remote_host()` resolves the environment first (`src/msft/remote.py:190`).
With `host: boxA` in `configs/worker.local.yaml` and `MSFT_REMOTE_HOST=boxB` exported, preflight,
run and logs go to boxB while `--queue`, deploy and status go to boxA. Jobs land on a box the
operator never inspected, and the status page describes the other one.

## Time

Planned: 20m
Estimated: -

## Steps

- [ ] Pick one resolver (environment first is the existing `remote_host()` contract; keep it) and make
      `deploy.load_spec` call it instead of re-implementing the precedence.
- [ ] Print the resolved host once in `deploy --execute` and in `remote status`, so a mismatch is
      visible before anything is copied.
- [ ] Add a test with `host: boxA` in a temp spec and `MSFT_REMOTE_HOST=boxB`: both resolvers return
      boxB.
- [ ] Run `pytest -q tests/test_deploy.py tests/test_remote.py` and `bash scripts/guard.sh`.

## Done when

- One exported function decides the host; both call sites return the same value.
- `pytest -q tests/test_deploy.py tests/test_remote.py` passes and `bash scripts/guard.sh` prints
  `GUARD OK`.
<!-- provenance: row=2c43d240b299 -->
