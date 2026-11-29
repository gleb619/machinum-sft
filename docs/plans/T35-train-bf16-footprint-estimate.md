# T35 — train: bf16 configs are planned as 4-bit weights

## Keywords

train.py, footprint, load_in_4bit, weights, params, fits, tight, target_gb, docs/memory.md, tests/test_train.py

## Goal

The footprint estimate uses `weights = 0.56 * params` unconditionally (`src/msft/train.py:106`), which
is the NF4 figure. Ten configs on disk run bf16 (`load_in_4bit` off, e.g. `machinum-4b-v3`,
`w6-misc`): a 4B reports 6.4 GB and class `fits`, while `docs/memory.md` measured 13.4 GB and
`tight` on the same card. The estimate is the go/no-go number printed before a run, so the wrong one
either discourages a valid run or green-lights an OOM.

## Time

Planned: 30m
Estimated: -

## Steps

- [ ] Branch the weight term on `cfg.model.load_in_4bit` (`0.56 * params` vs `2.0 * params`) and
      adjust the overhead comment; bf16 keeps no dequant buffer, so do not also raise overhead.
- [ ] Update the class thresholds only if a measured point moves across a boundary; re-check the
      `memory.md` 13.4 GB figure keeps `tight` at 16 GB.
- [ ] Add `tests/test_train.py` cases: 4B bf16 → `tight` at 16 GB; 4B 4-bit → `fits`; the existing
      9B/32B 4-bit fixtures stay green.
- [ ] Run `pytest -q tests/test_train.py` and `bash scripts/guard.sh`.

## Done when

- A 4B bf16 config reports ≈13.4 GB and `tight`.
- `pytest -q tests/test_train.py` passes and `bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: row=69ff8326a95d -->
