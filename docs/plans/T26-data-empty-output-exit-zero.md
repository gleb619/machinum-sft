# T26 — data: records_out 0 writes an empty dataset and exits 0

## Keywords

data.py, build_dataset, records_in, records_out, min_chars, max_chars, validate_config, tests/test_data.py

## Goal

`build_dataset` raises only when `records_in == 0` (`src/msft/data.py:361`). When the filters drop
every record — `min_chars: 5000` on short passages is the easy case — it returns `records_out = 0`,
writes zero-byte `train.jsonl` / `val.jsonl`, and exits 0. `validate_config` never checks that
`min_chars <= max_chars` either. A green `msft data build` then hands `msft train` an empty dataset,
which fails much later, on the GPU, with an unrelated error.

## Time

Planned: 20m
Estimated: -

## Steps

- [ ] Raise `MsftError` when `records_in > 0 and records_out == 0`, quoting the `dropped` counters so
      the operator sees which filter ate everything.
- [ ] Validate `min_chars <= max_chars` (and `min_answer_chars <= …` where present) in
      `validate_config`, with the two values in the message.
- [ ] Add `tests/test_data.py` cases: a corpus of short records with `min_chars: 5000` → error naming
      `too_short`; a config with `min_chars > max_chars` → `MsftError`.
- [ ] Run `pytest -q tests/test_data.py` and `bash scripts/guard.sh`.

## Done when

- The all-filtered corpus fails with a message naming the dropping filter.
- `min_chars: 5000, max_chars: 1000` fails at config validation, not at build time.
- `bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: row=62fe4334a623 -->
