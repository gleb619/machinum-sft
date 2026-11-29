# T27 — config: val_ratio 0.0 is rejected though data.py recommends it

## Keywords

config.py, val_ratio, validate_config, MsftError, data.py, configs/machinum-4b-v4b.local.yaml, tests/test_config.py

## Goal

`validate_config` rejects `val_ratio: 0.0` with `if not 0.0 < cfg.data.val_ratio < 0.5`
(`src/msft/config.py:365`), while `data.py:393` warns "set val_ratio: 0.0 to train on everything" and
`configs/machinum-4b-v4b.local.yaml` sets exactly that. The recommended remedy cannot be loaded, so
the control config for a whole training arm is dead on arrival and the operator's only route is to
edit code to follow its advice.

## Time

Planned: 15m
Estimated: -

## Steps

- [ ] Accept the documented range: `0.0 <= cfg.data.val_ratio < 0.5`, and keep the error text naming
      the range.
- [ ] Decide the downstream case: with `val_ratio: 0.0` the empty val split must be expected — keep
      the existing warning in `tests/test_data.py:433` as the visible signal, not an error.
- [ ] Add `tests/test_config.py` cases: `val_ratio: 0.0` loads; `1.5` and `-0.1` still raise.
- [ ] Run `pytest -q tests/test_config.py tests/test_data.py` and `bash scripts/guard.sh`.

## Done when

- `msft config` on `configs/machinum-4b-v4b.local.yaml` loads without error.
- `pytest -q tests/test_config.py tests/test_data.py` passes and `bash scripts/guard.sh` prints
  `GUARD OK`.
<!-- provenance: row=0da0e92da3bd -->
