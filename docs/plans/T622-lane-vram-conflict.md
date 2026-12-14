# T622 — an always-on video service holds card 0, and the coder lane only fits on llama.cpp

## Keywords

Keywords: lane, vllm-coder, llama.cpp, bi-video-transcribe, vram, kv-cache, context-window, pi

## Time

Planned: 30m

## Goal

Decide how the two GPUs are shared between the always-on `bi-video-transcribe` service and the
coder lane, and make the lane's served context match what pi declares.

## State at 2026-12-14 16:05 (measured on the box)

```
docker start vllm-coder -> exited/unhealthy after ~90 s
ValueError: To serve at least one request with the model's max seq len (65536), (3.5 GiB KV cache
is needed, which is larger than the available KV cache memory (0.11 GiB). Based on the available
memory, the estimated maximum model length is 1984.
pid 4219 (container bi-video-transcribe, port 6110, up 9 h) holds 3882 MiB on card 0
```

The vLLM compose asks `--max-model-len 65536 --gpu-memory-utilization 0.92` on both cards; with
3.9 GB already taken on card 0 the KV budget is gone before KV is planned. The container went
`Exited (0)` at 15:34 while the transcribe service was loading its model, so the two events are
contiguous.

Recovered the lane on the llama.cpp engine (`~/WORKSPACE/lane.sh llamacpp`): `:5013` answers a real
completion with `qwen3-coder-30b-a3b`, cards 14 683 / 14 144 MiB, `n_ctx 32768`, one slot. That
engine's weights fit beside the 3.9 GB because it splits across both cards unevenly.

`~/.pi/agent/models.json` declares `contextWindow: 65536` for this model id, so pi believes it has
twice the context the running server serves.

## Options

1. **Pin the transcribe service to one card** (`CUDA_VISIBLE_DEVICES=1` or its own device request):
   card 0 stays clear, the 64k vLLM lane fits again, and pi's 65536 stays true. Needs that service's
   compose/config, which the owner controls.
2. **Keep the llama.cpp lane as the default and say 32k everywhere**: set pi's `contextWindow` to
   32768. Costs the 64k context and the vLLM decode win on long single-shot generation.
3. **Run the lane at 32k on vLLM** when the cards allow it, pi at 32768. Cheapest to write, but the
   lane then cannot serve a 64k context at all.

## Steps

1. Offline: read pi's `models.json` and the lane compose files; list every place the context
   number appears (`-c`, `--max-model-len`, `contextWindow`).
2. Owner decision between options 1 and 2 above.
3. Apply it: one file each for the transcribe placement or the lane context, then `lane.sh` restart
   and a real completion plus `/props` to prove the served context.
4. Record the measured decode and prefill of the surviving lane in `docs/serving-decision.md` so a
   later session sees what the choice cost.

## Decision needed

The owner picks between 1 and 2; both are one-file changes but they trade the lane's context for a
service's placement on the cards. Nothing here is reversible by a loop tick.

## Done when

- The lane's served context, pi's `contextWindow`, and the compose file agree, verified by a real
  completion and `/props`.
- A reboot leaves exactly one engine on `:5013` and the transcribe service on a card the lane does
  not need.

## Rules

Never stop a service the owner runs. One GPU job at a time. The lane is proved with a real
completion, not `docker ps`.
