# lane.md — the coder lane, warmed at boot

One engine serves the coder model on `:5013` under one model id (`qwen3-coder-30b-a3b`), so
`~/.pi/agent/models.json` never changes when you switch. Both engines need both cards
(~25 GB of 32 GB) and both bind `:5013`: exactly one runs at a time.

| | cold start to `/health` | code | bugfix | prose | prefill |
|---|---|---|---|---|---|
| llama.cpp (`qwen-coder`) | **~5 s** | 294 tok/s | 176 | 104 | 5840 tok/s |
| vLLM (`vllm-coder`) | **2m04s** (52 s weights + ~70 s compile/graphs) | 421 | 351 | 92 | 4208 |

Targets this warm-up is judged against: **≤10 s** for llama.cpp, **≤2m30s** for vLLM, and
**≤1m30s** for vLLM *with* a warm compile cache (see the experiment at the end).

## Install

```bash
cd ~/WORKSPACE/machinum-sft                # the checkout the box already has
bash scripts/lane/install.sh --dry-run     # prints every path and service action
bash scripts/lane/install.sh               # install + enable; the lane is left as it is
bash scripts/lane/install.sh --start       # also start now (a no-op if :5013 is healthy)
```

## What is installed

| Path | Role |
|---|---|
| `~/BIN/coder-lane.sh` | `warm` / `status` / `stop` / `switch`; the only entry point |
| `~/.config/coder-lane.conf` | default engine and optional overrides |
| `~/.config/systemd/user/coder-lane.service` | runs `coder-lane.sh warm` at boot |
| `~/WORKSPACE/lane.sh` | unchanged: it owns the "exactly one lane" rule and the stops |

`warm` is idempotent: on a healthy lane it prints which engine is serving and exits 0 without
touching docker. It refuses to switch implicitly — a healthy llama.cpp stays up even if the
config says `vllm`; use `switch` for that. A `flock` in `~/.cache/coder-lane/` makes a second
concurrent start (login autostart + unit, or two shells) exit with a message instead of racing.

## Choose the default engine

```bash
$EDITOR ~/.config/coder-lane.conf       # CODER_LANE_ENGINE=llamacpp | vllm
coder-lane.sh warm                      # honours the file (the CLI arg overrides it once)
```

llama.cpp is the sane default: 5 s versus two minutes at boot, and it is the faster engine on
prose. Pick `vllm` if you would rather have 40 % more code tokens and will wait for it.

**Current setting on this box: `vllm`.** The operator chose the codegen throughput over the boot
time, so `~/BIN/startup_script.sh` no longer warms ollama (`START_OLLAMA=0`) — both coder engines
want both cards, so one owner at boot is the only coherent arrangement. The cost is recorded, not
hidden: on pi's own tasks llama.cpp measured **20.0-20.3 s** for the bugfix run and **6.8-7.6 s**
for the unittest file, against **23.3 s** and **9-12 s** for vLLM, because a 30-turn agent loop
pays prefill on every turn and vLLM's prefill is the slower of the two. Switching back is one line
in `~/.config/coder-lane.conf` plus `coder-lane.sh switch llamacpp` (about 6 s).

Consequence worth knowing: with vLLM resident (~28 GB of 32 GB), the ollama fallback lane on
`:7869` cannot load a model. `START_OLLAMA=0` is consistent with that, not an accident.

Other keys the script reads (all optional): `CODER_LANE_PORT`, `CODER_LANE_LANE_SH`,
`CODER_LANE_VLLM_COMPOSE`, `CODER_LANE_LLAMA_COMPOSE`, `CODER_LANE_DOCKER_WAIT` (120 s),
`CODER_LANE_VRAM_WAIT` (45 s), `CODER_LANE_VRAM_IDLE_MB` (3000).

## Why a systemd user unit and not the XDG autostart

`~/BIN/startup_script.sh` runs from `~/.config/autostart/`, so it only fires after a graphical
login, it has no coder-lane flag, and it would be a second starter next to the unit. The unit
uses `WantedBy=default.target` plus **linger** (`loginctl enable-linger $USER`), so the user
manager and the warm-up run at boot with nobody logged in. `install.sh` enables linger and
warns with the exact `sudo` command if polkit refuses.

`~/BIN/startup_script.sh` is never modified. If you later add a coder start there, delete the
unit instead — the lock makes a double start harmless, but two starters make the log lie.

## Verify after a reboot

```bash
systemctl --user status coder-lane      # active (exited) = oneshot succeeded
coder-lane.sh status                    # engine, health, model id, per-card VRAM, uptime
journalctl --user -u coder-lane -b      # the warm-up's own output for this boot
tail -n 20 ~/.cache/coder-lane/warm.log # same, with timestamps, survives a failed boot
```

Expected on a good boot: `ready: engine=llamacpp model=qwen3-coder-30b-a3b elapsed=6s`, then
one `vram gpuN ≈12.5k/32.6k` line per card. Health 200 with an empty `/v1/models` is *not*
success — `warm` fails on that, because it means the weights are not loaded.

## Switch and stop

```bash
coder-lane.sh switch vllm      # stops llama.cpp, starts vLLM, waits for health
coder-lane.sh switch llamacpp  # back in ~6 s
coder-lane.sh stop             # both lanes down, cards released, :5013 free
```

`pi` keeps pointing at `http://<box>:5013/v1` with the same model id throughout.

## When it fails (each line is the message the script prints)

- `docker did not answer within 120s` — `systemctl status docker`; the unit has no ordering
  against the system docker service on purpose (a user unit cannot depend on it).
- `another process holds N MB of VRAM (ollama?)` — ollama loaded a model after a request:
  `systemctl --user stop ollama`, then rerun. The script waits 45 s first, so a just-stopped
  container releasing its VRAM is not an error.
- `lane.sh <engine> failed` — `docker logs --tail 80 vllm-coder` (or `qwen-coder`).
- `health is green but /v1/models lists no model` — the engine is up without weights; restart
  the lane, check disk space on the model mount (`df -h /var2`).
- `another coder-lane start holds …/warm.lock` — a start is already running; wait or
  `coder-lane.sh status`.
- The unit stops retrying after 10 failed starts in 30 minutes (`failed`); read the journal,
  fix the cause, then `systemctl --user reset-failed coder-lane && systemctl --user start
  coder-lane`.

## Experiment: cut vLLM's 2m04s cold start with a persistent compile cache

Hypothesis: of the 124 s, ~52 s is loading 30 B of AWQ weights (not cacheable) and ~70 s is
`torch.compile` plus CUDA-graph capture (cacheable in part — the graphs themselves are rebuilt
per process, the inductor/Triton kernels are not). If the cache volume works, expect
**1m30s ± 15 s**; if the total does not move by more than 20 s, the cache is not being used.

1. Baseline, three runs on the current compose file:

   ```bash
   for i in 1 2 3; do scripts/lane/vllm-coldstart.sh measure --label baseline; done
   ```

2. Add a host volume on the fast NVMe tier (`/var2`, per `docs/disk-layout.local.md`) and point
   every cache vLLM and torch read at it, in `~/WORKSPACE/vllm-test/docker-compose.yml`:

   ```yaml
       volumes:
         - /home/boris/WORKSPACE/vllm-test/awq:/models/awq:ro
         - /home/boris/WORKSPACE/vllm-test/draft:/models/draft:ro
         - /var2/vllm-cache:/cache/vllm
       environment:
         - VLLM_CACHE_ROOT=/cache/vllm          # vLLM's own dir (compile cache lives under it)
         - TORCHINDUCTOR_CACHE_DIR=/cache/vllm/inductor
         - TRITON_CACHE_DIR=/cache/vllm/triton
         - CUDA_CACHE_PATH=/cache/vllm/cuda     # fatbin/JIT cache, small but free
   ```

   `mkdir -p /var2/vllm-cache` first; the container runs as root, so let it own the directory.

3. Three runs again, then compare:

   ```bash
   for i in 1 2 3; do scripts/lane/vllm-coldstart.sh measure --label cached; done
   scripts/lane/vllm-coldstart.sh report
   ```

   The verdict line prints the median delta. `vllm-coldstart.sh` also records
   `VLLM_CACHE_ROOT` per row, so a row whose `cache_root` is `unset` was not the cached config.

4. Prove the cache is actually populated (this is the step that catches a silently ignored
   env var): after a run, `du -sh /var2/vllm-cache/*` must show non-trivial inductor/triton
   directories, and `docker exec vllm-coder python -c "import vllm.envs as e;
   print(e.VLLM_CACHE_ROOT)"` must print `/cache/vllm`. If the directory stays empty, the
   nightly image reads a different variable — inspect `vllm/envs.py` in the image before
   trusting a negative result.

5. Second axis, only if the cache wins: `--compilation-config '{"level": 0}'` against the
   default level on the same cache, and one `--enforce-eager` run to price the graphs
   (expect a large decode regression — that number is the reason we pay for capture at all).
   Change one thing per label and keep the label names honest.

Rules for the run: llama.cpp must be stopped first (`vllm-coldstart.sh measure` does it), the
compose file is the only place a flag goes, and every number that lands in a doc carries the
label and the row count that produced it.

## Files that own this

`scripts/lane/{coder-lane.sh,install.sh,vllm-coldstart.sh}` in this repo;
`tests/test_lane_scripts.py` covers argument parsing and the dry-run/refusal paths offline
(no docker, no GPU).
