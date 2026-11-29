# T22 — verify: size band ignores quantize.method

## Keywords

verify.py, RATIO_MIN, RATIO_MAX, MERGED_BAND_MIN, quantize.method, _check_gguf, config.py, tests/test_verify.py

## Goal

`_check_gguf` (`src/msft/verify.py:262`) applies one band, `RATIO_MIN = 0.25` to
`RATIO_MAX = 0.45`, against the f16 size for every artifact, while `config.py:142` accepts
`q8_0, q6_k, q2_k, f16, bf16, f32, copy, iq*` and the q4 family. A correct q8_0 file (≈55 % of f16)
and a plain f16 copy (100 %) both fail `msft verify` — the definition-of-done line — and
`msft export --config` refuses a good artifact. The band must come from the method, and the message
must name the method it expected.

## Time

Planned: 45m
Estimated: 11m15s

## Steps

- [ ] Add a `METHOD_BANDS` table in `verify.py` keyed by `quantize.method`: q4 family
      `(0.25, 0.45)`, q5 `(0.30, 0.50)`, q6 `(0.40, 0.60)`, q8 `(0.45, 0.65)`,
      f16/bf16/f32/copy `(0.90, 1.15)`; unknown or absent falls back to the current band with the
      old message.
- [ ] Thread the method into `_check_gguf` (it already has the config) and use it in the failure
      text, e.g. `q8_0 is 55 % of …; q8_0 lands between 45 % and 65 %`.
- [ ] Parametrize `tests/test_verify.py` over methods: a synthetic size in band passes, one outside
      fails with the method named. Pass `method="q4_k_s"` in the existing band test at `:177`.
- [ ] Run `pytest -q tests/test_verify.py` and `bash scripts/guard.sh`.

## Done when

- A q8_0 artifact at 55 % of f16 verifies `ok`; a q4 artifact at 55 % still fails.
- `pytest -q tests/test_verify.py` passes and `bash scripts/guard.sh` prints `GUARD OK`.

<!-- provenance: row=aa846fae591f -->
