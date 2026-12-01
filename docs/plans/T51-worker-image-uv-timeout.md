# T51 — worker rebuild dies on a uv download timeout; the image still has no llama.cpp

Keywords: docker, image, build, uv, timeout, llama-quantize, deploy

## Time

Planned: 45m

## Goal

Make `msft remote deploy --execute` build the worker image reproducibly, so `/opt/llama.cpp/build/bin/llama-quantize`
exists in `machinum-sft:cu128` and the in-worker `msft quantize` path works again.

## What actually happens

    msft remote deploy --execute      ->  pull rc=0, up --build rc=1
    /tmp/msft-rebuild.log             ->  uv: nvidia-cufft-cu12 extract failed after 256.5 s
                                          (UV_HTTP_TIMEOUT defaults to 30 s per request)
    docker images machinum-sft        ->  cu128, still dated 2026-11-08 (3+ weeks old)

The image predates commit 8d3dd80, which added the llama.cpp layer to `deploy/remote/Dockerfile`.
Until the build succeeds, `msft quantize` inside the worker fails in 0.1 s with
`llama.cpp was not found` — and a 0.1 s failure costs a GPU budget slot exactly like a real run.

Workaround used on 2026-12-01 (unblocks the artefact, not this bug): the official
`ghcr.io/ggml-org/llama.cpp:full-cuda` image carries both `convert_hf_to_gguf.py` and
`llama-quantize`, so convert+quantize can run without touching the worker at all.

## Steps

- [ ] In `deploy/remote/Dockerfile`, give the python-deps layer a uv cache and a patient timeout:
      a BuildKit cache mount on `/root/.cache/uv` and `ENV UV_HTTP_TIMEOUT=300`, so one flaky
      wheel does not fail the whole layer.
- [ ] Rebuild with `msft remote deploy --execute` **as a tracked background process** — the build
      takes longer than a foreground call, and killing the client kills the build (learned twice
      today: a 580 s and a 900 s foreground attempt both left `buildx` dead and the image unchanged).
- [ ] Assert the artefact, not the exit code: `docker exec msft-worker ls
      /opt/llama.cpp/build/bin/llama-quantize` and `.../convert_hf_to_gguf.py`.
- [ ] Then, and only then, requeue one quantize job and check the GGUF lands in the 17-19 GB band.
- [ ] Add the assertion to preflight (T50) so the next silent regression fails loudly at submit
      time instead of 0.1 s into a job.

## Done when

`msft remote deploy --execute` exits 0 from a clean buildx cache, the two assertions above pass,
and one quantize job produces a GGUF whose size is inside the expected band for its quant.
