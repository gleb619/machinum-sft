# T34 — config: "| None" fields skip every type check

## Keywords

config.py, _coerce, annotation, max_tokens, revision, YAML, tests/test_config.py

## Goal

`_coerce` (`src/msft/config.py:176`) matches bare annotations only (`int`, `float`, `str`, …). For a
field annotated `int | None` (today `data.max_tokens`, `model.revision`), a non-null value falls
through every branch and is returned unchecked. Verified consequence: `max_tokens: true` (YAML `yes`)
passes as a bool, and `build_dataset` then drops every record as `too_many_tokens`, writes empty
splits and exits 0. `max_tokens: "4000"` reaches `int > str` and crashes. An optional type must be
checked for its non-null half.

## Time

Planned: 30m
Estimated: -

## Steps

- [ ] In `_coerce`, strip a trailing `| None` from the annotation before matching, keeping the null
      branch as it is; handle the union order (`None | int`) too.
- [ ] Add `tests/test_config.py` cases: `max_tokens: true` → `MsftError` naming the field;
      `max_tokens: "4000"` → 4000; `max_tokens: null` → None; `revision: 7` → `MsftError`.
- [ ] Check the two fields' consumers still accept a coerced int/str (`data build`, merge script).
- [ ] Run `pytest -q tests/test_config.py tests/test_data.py` and `bash scripts/guard.sh`.

## Done when

- A bool for `max_tokens` fails at load, not by emptying a dataset.
- `pytest -q tests/test_config.py tests/test_data.py` passes and `bash scripts/guard.sh` prints
  `GUARD OK`.
<!-- provenance: row=d93fbde71c44 -->
