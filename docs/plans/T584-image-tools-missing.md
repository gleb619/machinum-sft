# T584 — the box's export path is broken since the 2026-11-30 image rebuild

## Keywords

ollama-export.sh, msft-worker, docker CLI, llama.cpp, image rebuild, T50, T51

## Goal

The documented container path for shipping a GGUF —
`docker exec msft-worker env OLLAMA_CONTAINER=ollama bash scripts/ollama-export.sh <gguf> <tag>`
— fails on the current image `machinum-sft:cu128` (built 2026-11-30) with
`scripts/ollama-export.sh: line 26: docker: command not found`. The script needs the docker CLI to
`docker cp` the GGUF into the ollama container, and that CLI is not in the image.

The same rebuild dropped llama.cpp: `/opt` holds only `msft`, `nvidia`, `venv` while
`LLAMA_CPP_DIR=/opt/llama.cpp` is still set, so `w7-quantize` died rc=2 in 0.1 s with
`llama.cpp was not found` (T50 records the preflight gap, T51 the rebuild that lost it).

Worked around on 2026-12-08 (no container edit, AGENTS rule 3): convert + quantize ran in
`ghcr.io/ggml-org/llama.cpp:full-cuda` with `--volumes-from msft-worker`, and the tag was created
from the box host with `docker cp msft-worker:<path> /tmp/…` then `docker cp /tmp/… ollama:/models/…`
plus `ollama create`. Both steps belong in the image or in a script that does not need them.

## Time

Planned: 45m
Estimated: -

## Steps

- [ ] Add `docker-cli` and the llama.cpp build back to `deploy/remote/Dockerfile` and make the
      image build prove them: `docker --version`, `/opt/llama.cpp/llama-quantize --help`, and the
      converter script present, each as a failing `RUN` when missing.
- [ ] Give `ollama-export.sh` a container-free path: copy the GGUF with `docker cp` from the host
      (the host already has the CLI), so the documented command works from either side.
- [ ] Add a check to `msft doctor` (or the preflight) that reports both tools before a job is
      queued, so a missing tool costs a preflight line, not a GPU slot.

## Done when

On a freshly rebuilt image, `msft remote signal quantize` completes rc=0 and the documented
`docker exec msft-worker … ollama-export.sh` command creates the tag; `msft doctor` names both
tools when they are absent.
<!-- provenance: manual campaign 2026-12-08 -->
