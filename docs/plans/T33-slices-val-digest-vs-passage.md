# T33 — slices: a case labelled val can land in the training split

## Keywords

slices.py, CASE_VAL_RATIO, _in_val, digest, data.py, _passage_keys, split, eval on train, tests/test_slices.py

## Goal

`slices` labels a case `val` by hashing the record digest (`src/msft/slices.py:246`), while
`data build` splits records by the merged passage key (`src/msft/data.py:384`, `_key_digest(key)`).
On windowed sources (`#p` passages) the two hashes disagree, so a case the eval set calls `val` is
part of the dataset the model trains on — eval-on-train that no gate reports. The two sides must
split on the same key.

## Time

Planned: 45m
Estimated: -

## Steps

- [ ] Import the passage grouping from `data.py` (`_passage_keys` + `_key_digest`) and split cases by
      that key; keep the digest only as a fallback for single-window sources where the key equals it.
- [ ] Add a `tests/test_slices.py` fixture with a windowed source whose record digest and passage key
      hash to opposite sides of `CASE_VAL_RATIO`; assert the case's split matches `data build`'s.
- [ ] Add an assertion after the split: no selected case's key appears in the train split of the
      matched dataset; fail with both ids.
- [ ] Run `pytest -q tests/test_slices.py` and `bash scripts/guard.sh`.

## Done when

- The straddling fixture yields the same split on both sides.
- `pytest -q tests/test_slices.py` passes and `bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: row=9bd1d9cb881f -->
