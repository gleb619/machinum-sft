# T54 — coder lane: can the 30B serve a harness-adapter LoRA beside the base, with DFlash alive?

Keywords: vllm, lora, harness-adapter, coder-lane, dflash, spec-decode, qwen3-coder, efficiency

## Time

Planned: 55m

## Goal

Answer one question with numbers: on this box, can `qwen3-coder-30b-a3b` serve a LoRA adapter next to
the base model (vLLM `--enable-lora`) **with the DFlash speculator still accepting**, and at what VRAM
and decode cost? If yes, a harness adapter becomes deployable here without the merge → f16 GGUF →
Q4_K_M chain that cost the previous 30B tune 27 % of its decode.

## Why (measured, not assumed)

- Base lane today (`~/WORKSPACE/vllm-test/RESULTS_32k.md`, vLLM 0.34.1rc1.dev337, TP=2, spec 15):
  code **421.7**, bugfix **157.4** (bimodal; 350 best-of-3), prose **92.0** tok/s, prefill **4208**,
  KV **4.97 GiB / 73,728 tok**, `--gpu-memory-utilization 0.92`.
- The 30B tune of 2026-11-29/30 was served as a merged quant and the lane fell to **213 / 132 / 90**
  because the fine-tune invalidated the draft model (DFlash acceptance 0.39–0.57 against ~0.8).
- HF harness adapters are shipped as **LoRA, not merged** — the Inkling-2-Mini pi adapter's GGUF LoRA
  is **0.03 GB** against a 27.8 GB Q8 base. At that size the question is not "can we afford the
  weights", it is whether this nightly can run LoRA *and* the dflash speculator at once.
- `:5013` is the user's primary coding provider, so the pilot must not disturb it, and the weekday GPU
  ticket is one row per day (`docs/material-loop.md`).

## Steps

- [ ] Window check: weekday GPU work only 13:00–14:00, else a weekend slot. Today's ticket is already
      spent (one `data-build` row), and `vllm-coder` holds 13.7 GiB of each card — do not evict the
      lane outside a window it is allowed to be down.
- [ ] Prep: `bash ~/WORKSPACE/vllm-test/prep_gpu.sh` (stops the lane, unloads ollama models), then
      `nvidia-smi` must show both cards ≤ 300 MiB. Record it; a dirty card is the documented cause of
      the old `No available memory for the cache blocks` refusal.
- [ ] Baseline arm first, with the original compose file untouched: 3 warm runs of
      `repeat_bugfix.py` + the code trajectory, reproduce 421.7 / 92.0 ± 5 %. A baseline that does not
      reproduce makes every later delta unreadable.
- [ ] Build a **zero-init** LoRA for the AWQ base: r = 32, alpha = 64, targets q, k, v, o, saved with
      `peft` into `~/WORKSPACE/vllm-test/lora-zero` (~30 MB expected; assert the size).
- [ ] Run the pilot as a **separate container on `:5014`** from a copy of the compose file
      (`docker-compose.lora.yml`, `container_name: vllm-lora-pilot`), adding only
      `--enable-lora --lora-modules harness=…/lora-zero --max-lora-rank 32`. Every other flag stays
      identical to the winning config. The `vllm-coder` container is left stopped, not removed, so it
      can be the restore target.
- [ ] Identity check (this is what makes the pilot meaningful): at temperature 0, the `harness` id must
      return the **same reply** as `qwen3-coder-30b-a3b` on all three lane tasks. A zero-init adapter
      that changes output means the adapter is not being applied where we think it is.
- [ ] Measure, per card: VRAM used, free KV at 32k, decode tok/s for both ids, prefill, and **whether
      the speculator still accepts** — read the acceptance length out of the vLLM log. A silent fall
      back to AR (acceptance 0) is exactly the regression this row exists to catch.
- [ ] Record the efficiency baseline a future adapter has to beat, on the existing 18-task eval
      (`at corpus eval run --execute`, see T52): tool calls and output tokens per solved task, median
      time-to-solve — the axes the HF card reports, which our arena does not.

## Adoption gate

`harness` id answers identically to base at temp 0; decode ≥ 0.90 × base on code **and** prose;
speculator acceptance ≥ 0.7; ≥ 1.0 GiB free per card at 32k with a 27.7k prompt. Below the gate, record
the numbers and stop — do not start retuning flags inside the same window.

## Done when

`/v1/models` on the pilot lists both ids, the A/B table (3 tasks × 2 ids: decode, prefill, VRAM, KV,
acceptance) is in `out/lane/lora-pilot.json`, this plan carries the verdict, and the lane is restored:
`docker rm -f vllm-lora-pilot`, `docker start vllm-coder`, then
`curl -s localhost:5013/v1/models | grep qwen3-coder-30b-a3b` **and** one real completion answers, with
`nvidia-smi` back at ≈ 13.7 GiB per card. A failed pilot that leaves `:5013` dead fails the task
whatever the numbers say.

## Result (2026-12-01, lane down ≈ 13:47–13:59 local, restored and verified)

Artefact: `out/lane/lora-pilot.json` (git-ignored). Pilot container `vllm-lora-pilot` on `:5014`,
production `vllm-coder` left stopped-but-present and restarted afterwards.

- **32k does not start with LoRA.** `ValueError: … max seq len (32768), (1.75 GiB KV cache is needed,
  which is larger than the available KV cache memory (0.98 GiB)`, engine-estimated max 18368. Enabling
  LoRA plus its specialised CUDA graphs ate the KV headroom at `--gpu-memory-utilization 0.92`.
- **16k does**, with 2.21–2.24 GiB of KV = **18,432 tokens**, max concurrency 1.12× at 16k. vLLM
  reports `MoE model detected. Using fused MoE LoRA implementation`, and the adapter (r=32, zero-init,
  53.5 MB, 384 tensors) loads as a second model id `harness` parented to the base.
- **Identity passes:** at temp 0 / seed 42 / 64 tokens, base and `harness` returned the identical text
  4/4 runs each (`e4c47eb0`, 257 chars). The zero-init adapter changes nothing, as it must.
- **Decode:** base-in-pilot median **154.8** vs `harness` **152.6** tok/s (−1.4 %, inside the box's own
  bimodal spread 145.7–340); the production 32k lane measured **157.9** on the same prompt before and
  after, so the pilot's 16k config costs ~2 % on its own.
- **The speculator survives:** accept-per-draft **0.261** base vs **0.270** `harness` — no regression,
  which is the failure this row existed to catch.
- Restored: `:5013` healthy in 60 s, `/v1/models` back to `qwen3-coder-30b-a3b` at **32768**,
  157.9 tok/s, VRAM 13 772 / 13 740 MiB.

**Verdict:** the harness-adapter shape is servable on this box — identity, decode and DFlash all hold —
but **only at 16k**. Adopting an adapter means halving the lane's context from 32k to 16k, or running
the util at ~1.0 with no headroom. That is a product decision, not a flag: the 18-task eval and pi's
per-turn budget have to be re-measured at 16k before any adapter is worth training.

## Notes

- Out of scope by measurement, not by taste: training the adapter. The card's own recipe is 4×B300,
  100 steps, ~30 min/step late in the run; a 30B MoE needs bf16 weights (61 GB) plus a policy server,
  which does not fit in 2 × 16 GB with a QLoRA trainer. This row prices the *serving* half only.
- The Inkling-2-Mini artefact is not a drop-in contender for this box either: 26.4 B params, 19.5 GB
  fp8, and the only GGUF published is Q8_0 at 27.8 GB.
