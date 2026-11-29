# T25 — export: --config does not check the gguf path it was given

## Keywords

export.py, verify, output_gguf, config, docker cp, ollama create, tests/test_export.py

## Goal

`export` calls `verify_mod.run(config)` (`src/msft/export.py:256`) and reports its verdict for the
file named by the config, without comparing that path to the `path` argument. With `--config A` and
`out/whatever.gguf`, the size floor at `:211` is skipped, the verification covers a different file,
and any sidecar-less GGUF reaches `docker cp` and `ollama create`. The two paths must resolve equal,
or the export must refuse and name the config's file.

## Time

Planned: 20m
Estimated: -

## Steps

- [ ] Resolve `path` and `output_gguf(config)` and raise `MsftError` on mismatch: name both files and
      the run the config describes.
- [ ] Move the verification call after that check so nothing is verified for a file that will not be
      copied.
- [ ] Add a `tests/test_export.py` case: an unrelated 4 KB GGUF plus a verifying config → `MsftError`
      and zero docker invocations (stub the runner).
- [ ] Run `pytest -q tests/test_export.py` and `bash scripts/guard.sh`.

## Done when

- Exporting a path that is not the config's `quantize.output` fails before any docker call.
- `pytest -q tests/test_export.py` passes and `bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: row=86a7188985e8 -->
