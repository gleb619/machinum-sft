# T40 — export: a sidecar-less GGUF over 500 MB ships under any name

## Keywords

export.py, MIN_GGUF_BYTES, _provenance_check, sidecar, ollama create, config, tests/test_export.py

## Goal

`msft export out/model-4b.gguf machinum:4b` with no `--config` accepts anything larger than
`MIN_GGUF_BYTES = 500_000_000` (`src/msft/export.py:24`) and treats an absent provenance sidecar as a
warning (`:220`). 500 MB is exactly the size of the 0.8B Q4 that once shipped as `model-4b.gguf`; a
516 MB file of the wrong model passes the floor, reaches `ollama create`, appears in
`ollama list`, and the run is declared done. Without a config there is no name/size/architecture
evidence at all, so the export must refuse rather than warn.

## Time

Planned: 30m
Estimated: 7m58s

## Steps

- [ ] When `config is None`, require a provenance sidecar: absent → `MsftError` naming the file and
      the two ways forward (`--config configs/<run>.yaml`, or `--allow-unverified`). Keep the flag
      explicit so a deliberate raw export is still possible.
- [ ] Derive the size floor from the config when one is given (the verify band already replaces the
      constant) and from the sidecar's recorded f16 size otherwise; keep `MIN_GGUF_BYTES` only as the
      last-resort floor for `--allow-unverified`.
- [ ] Add `tests/test_export.py` cases: 520 MB GGUF + no sidecar + no config → `MsftError`, zero
      docker calls; same with `--allow-unverified` → proceeds; with a matching sidecar → proceeds.
- [ ] Run `pytest -q tests/test_export.py` and `bash scripts/guard.sh`.

## Done when

- A sidecar-less 520 MB GGUF without `--config` is refused, with the error naming both remedies.
- `pytest -q tests/test_export.py` passes and `bash scripts/guard.sh` prints `GUARD OK`.

<!-- provenance: row=e257215e5b01 -->
