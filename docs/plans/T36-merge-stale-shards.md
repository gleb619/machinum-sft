# T36 — merge: re-merging a name leaves stale shards beside the new weights

## Keywords

merge.py, merged, save_pretrained_merged, shards, index.json, convert, _require_adapter, adapter_weights, tests/test_merge.py

## Goal

The merge script creates `MERGED_DIR` with `exist_ok=True` and never clears it (`src/msft/merge.py:157`;
the plan note at `:54` even says "would be overwritten"). `merged-<name>` is keyed by run name, so a
second merge of the same config after a size or shard-count change leaves the old
`*.safetensors` and `model.safetensors.index.json` in place; `convert_hf_to_gguf` can pick up the
stale index and convert a mixture of two merges. Separately, `_require_adapter` (`:250`) ignores the
`adapter_weights` check `_adapter_files` already computed.

## Time

Planned: 30m
Estimated: -

## Steps

- [ ] In the generated script, remove `*.safetensors`, `*.bin` and the index under `MERGED_DIR`
      before `save_pretrained_merged`; keep the directory itself.
- [ ] After saving, assert at least one shard exists and that the shard sizes sum to the merged weight
      size within a small tolerance; fail with both numbers.
- [ ] Gate `_require_adapter` on `checks["adapter_weights"]` so a config-only adapter directory is
      refused before the box runs anything.
- [ ] Add `tests/test_merge.py` cases on the generated script text (contains the cleanup) and on `run`
      with a config-only adapter (`MsftError`).
- [ ] Run `pytest -q tests/test_merge.py` and `bash scripts/guard.sh`.

## Done when

- The generated script clears stale shards and asserts a non-empty shard set.
- `pytest -q tests/test_merge.py` passes and `bash scripts/guard.sh` prints `GUARD OK`.
<!-- provenance: row=b7abfeec0907 -->
