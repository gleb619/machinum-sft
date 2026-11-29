# T37 — adapters: --cases probe is ignored by the execute path

## Keywords

adapters.py, build_script, DEFAULT_PROMPT, first_prompt, cases, probe, dry-run, plan, tests/test_adapters.py

## Goal

`--cases` is documented as "use its first prompt for the forward check": the dry run reports
`plan["probe"] = first_prompt(cases)` (`src/msft/adapters.py:416`), but `build_script` hardcodes
`PROMPT=json.dumps(DEFAULT_PROMPT)` (`:643`) and `run` never passes the case prompt (`:696`). The
executed forward check therefore always probes the built-in English sentence, so a model that
answers the sentence but mangles the real task passes its own smoke test.

## Time

Planned: 20m
Estimated: -

## Steps

- [ ] Add a `probe: str | None = None` parameter to `build_script` and substitute it for `PROMPT`,
      falling back to `DEFAULT_PROMPT`.
- [ ] Pass `result["probe"]` (from `plan`) at the `run` call site so dry-run and execute agree.
- [ ] Add `tests/test_adapters.py` cases: `build_script(probe="Kael waited.")` embeds that string;
      no probe embeds the default; `compile()` still succeeds for both.
- [ ] Run `pytest -q tests/test_adapters.py -k build_script` and `bash scripts/guard.sh`.

## Done when

- The generated script carries the first case prompt when `--cases` is given.
- `pytest -q tests/test_adapters.py -k build_script` passes and `bash scripts/guard.sh` prints
  `GUARD OK`.
<!-- provenance: row=965ac0bc643c -->
