# T14 — adapters: build_script(base_model=None) emits invalid python

## Keywords

adapters, build_script, BASE_FALLBACK, base_model, json.dumps, src/msft/adapters.py, tests/test_adapters.py

## Goal

`src/msft/adapters.py` `build_script()` substitutes `BASE_FALLBACK=json.dumps(base_model)`.
With `base_model=None` that renders the Python literal `null` into the generated merge script,
which is a `NameError` at import time. The generated script must be valid Python for both the
`None` and the named-base cases, and the template's other substitutions must stay unchanged.

## Time

Planned: 20m
Estimated: -

## Steps

- [ ] Add a failing test in `tests/test_adapters.py`: `build_script(..., base_model=None)`, then
      `compile(script, "<generated>", "exec")` raises nothing; a second case with
      `base_model="Qwen/Qwen3.5-4B"` keeps the quoted name in the output.
- [ ] Run `pytest -q tests/test_adapters.py -k build_script` and confirm the new test fails on the
      current code.
- [ ] Fix the substitution in `src/msft/adapters.py` so a missing base model renders the Python
      literal `None` and a present one keeps `json.dumps` quoting.
- [ ] Run `pytest -q tests/test_adapters.py -k build_script` again and then `bash scripts/guard.sh`.

## Done when

- `pytest -q tests/test_adapters.py -k build_script` passes, including the compile test.
- `bash scripts/guard.sh` prints `GUARD OK` with the tree clean.

<!-- provenance: row=abd1e594b162 -->
