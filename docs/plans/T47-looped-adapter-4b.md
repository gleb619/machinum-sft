# T47 — looped: pilot an Inkling-style loop adapter on the 4B (T=2) against the served tag

## Keywords

Keywords: docs/model-roles.md, loopedqwen, qwen3.5-4b, line-parity, terms-block, vllm, tok-s

## Goal

The operator forwarded `https://x.com/OLDPANN/status/2127028799472803923` (2026-11-29; material
item fetched 2026-11-30, candidate #420, link `github.com/jasontitus/loopedqwen`) and then asked for
this row by name: the 4B is the arm of that idea that can actually be run here, and the question is
whether it is worth a window.

The tweet describes **Looped Qwen3.8-27B**: a 240 MB / 62.85M-parameter (0.23 %) gated-workspace
adapter that re-runs the middle band `L24..39` (16 of 64 layers) `T=3` times — effective depth
64 → 96 with no extra trunk weights — trained post-hoc (Stage-1 SFT, then RLVR). Reported:
LiveCodeBench v6 72.6 → 78.9, mean thinking tokens 31 566 → 15 117, AIME 2024 93.3 → 96.7, MTP
holding 36.7 tok/s against 37.1.

**Why the 4B and not the 27B.** The published artefact does not fit this box: 27B at 4-bit is
~15.5 GB against a 16 380 MiB card with ~2 GB of KV on top (16 full-attention layers × 4 KV heads ×
256 × 2 (K,V) × 2 B = 64 KB/token), and `vllm_looped_qwen38` validates `TP=1` only. Our 4B is 32
layers, 8 full-attention layers × 4 × 256 × 2 (K,V) × 2 B = 32 KB/token (1 GB at 32k), 8 GB bf16,
~2.6 GB at Q4 — it fits, and its `model_type` is `qwen3_5_text`, **the same family the plugin
registers** (`LoopedQwen3_5ForCausalLM`), so the arch override has a real chance of accepting it.
Whether it does is the cheap gate below, not an assumption.

**What the 4B arm cannot borrow.** Our product is a non-thinking translator, so the "−52 % tokens"
half does not transfer — translation length is the target text, not CoT. LoopCD-Hidden is
therefore off (it gates on visible ` think` spans). What is left is "+25 % layer FLOPs at T=2 for
more effective depth", and it must earn its place on protocol compliance.

**Why that is still worth a window.** The 4b tag's residual defect is weight-shaped by our own
measurement: a whole-passage narration+dialogue merge (12 lines → 1) that survived every prompt
arm including the winning addendum. A loop adapter is the cheap weights-side intervention that does
not touch the corpus. On the author's own `4-bit` rows unguided looping scored 38.9 % at T=2 and
T=4 — *identical* to non-looped — so the hypothesis has to be stated as "depth may move this
failure", not "depth is free".

Separate from **agent-tier T75**, which asks the servability question for the *coder* lane and the
27B artefact. This row is the `misc`-model research arm on our own corpus; do not re-derive T75's
27B arithmetic here, and do not merge the two verdicts.

## Time

Planned: 6h
Estimated: -

## Steps

- [ ] **Pin the two numbers the plan rests on before spending GPU time (no GPU).** (a) Adapter
      size: 62.85M params at `hidden 5120`; hidden² scaling gives the 4B ≈ 15.7M (~63 MB fp32), but
      instantiate the adapter class from `looped_qwen38.py` (or read `v3.1/ckpt_200.json`) and print
      the real parameter count and per-pass gate shapes. (b) Band: mirror `L24..39/64` onto
      32 layers → **`L12..19`** (8 layers, full attention at 15 and 19). A band chosen from memory
      is how the 27B/4B mapping silently becomes 16 of 32 layers (1.5×) instead of 8 (1.25×).
- [ ] **Window check, then free the cards.** The box is occupied now: `qwen-coder`
      (`llama-server`) holds both 4060 Ti cards (12 242 + 12 644 MiB) and is pi's default provider.
      Record its restore before touching anything: `docker inspect -f '{{.Name}} {{.Config.Cmd}}'
      qwen-coder`, then `docker stop qwen-coder`; `nvidia-smi --query-compute-apps` must be empty
      and each card under ~300 MiB. Restore is `docker start qwen-coder` — see *Done when*.
- [ ] **Prove the serving path before training anything.** Install `vllm_looped_qwen38` (v0.3.1,
      `TP=1`) into a scratch venv on the box, serve `Qwen/Qwen3.5-4B` with
      `--hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}'`, `VLLM_LOOPED_CKPT=none`,
      `T=1`, 4 096 ctx. Two checks: (1) greedy replies on three fixed prompts are **byte-identical**
      to the same prompts through the current `machinum:4b` / base tag; (2) `T=2` with a zero-init
      adapter is also identical (`VLLM_LOOPED_NUM_PASSES=2`), zero-init being an identity by
      construction. If the plugin refuses the 4B — layer count, hybrid cache, `vocab 248320`,
      CUDA Graphs on sm_89 — **stop and record the exact error**: a port is a separate operator
      decision, not a step of this task.
- [ ] **Baseline arm on the incumbent, measured in this task.** Serve the current tag (ollama
      `machinum:4b`, Q4_K_S) and run the 16-case arena set plus the 6 two-paragraph dialogue cases
      under the rendered product prompt (`packages/tools/prompts/translate.system.md`, re-rendered —
      a stale `meta.json` digest is a different prompt). Record per case: `line_parity`,
      `schema_validity`, closed `<terms>`, stripped chrF (`<terms>…</terms>`, unterminated
      `<terms>…$`, ` think` removed), p50/worst decode tok/s from the server's own timings.
      Reference: **79.5 tok/s decode, 2.55 s of a 2.60 s reply, 0.04 s prefill.**
- [ ] **Stage-1 SFT of the adapter only** (trunk frozen), weekend block — this does not fit the
      13:00–14:00 window. The trainer is MLX (`train_loop.py` imports `mlx.core`; no torch path in
      that repo), so the box needs a working `mlx[cuda12]` on sm_89; the 27B run needed 45–55 GB at
      `seq 1024`, a 4B trunk is 8 GB bf16, so 16 GB is plausible but unproven. First a 20-step
      timing probe at `--seq-len 1024 --grad-accum 8`; if it OOMs or mlx-cuda refuses sm_89, close
      the row as a measured no-go. Data: `data/v3` with the **7-component split** (92/46, 0 leaks) —
      14 passage-sharing val records measure memorisation, not compliance.
- [ ] **A/B the arms on the same cases and prompt**: incumbent `T=1`, then `T=2` + adapter, and
      `T=3` (1.5×) only if T=2 shows a protocol win, as a ceiling arm. Score with
      `msft eval --predictions` for the two protocol gates *and* recompute stripped chrF; the arena
      board carries neither `line_parity` nor `terms_block`, so the board alone cannot answer this.

## Done when

- A measured section in `docs/model-roles.md` ("What has not been measured" → measured) and an
  episodic ai-memory page, per arm: passes `T`, adapter params, `line_parity` /
  `schema_validity` / closed-`<terms>` on the 16-case and 6-dialogue sets, stripped chrF, p50/worst
  decode tok/s — plus one explicit verdict line.
- Adoption gate, all four: **dialogue `line_parity` ≥ the incumbent measured in this task**;
  `schema_validity` and closed-`<terms>` no worse; stripped chrF not below the incumbent beyond the
  rerun noise floor (±0.17 per case, set-level mean must not drop); **p50 decode ≥ 0.75 × the
  incumbent's measured tok/s** (≈60 tok/s against 79.5), because the brief ranks tok/s above judged
  quality and T=2 bills +25 % layer FLOPs per token.
- If the gate fails or the plugin/MLX path will not run on sm_89: the page carries the measured
  numbers and the exact blocker, this row closes `Done` (a measured no-go is a result), and **the
  box is restored**: `docker start qwen-coder`, both cards back at ~12.2/12.6 GB, `:5013` answering
  a real completion. A dead coder lane fails the task whatever the numbers say.

## Notes

- Licences: loopedqwen is MIT; the adapter and its scorecard are a community artefact, quoted as
  self-reported. Never repeat the tweet's headline without the author's own `4-bit`, `T=2` no-CD
  row beside it — that row says looping alone does nothing.
- This task must not modify the served tag, the tag table in `docs/model-roles.md`, or the product
  prompt. A winning arm is a *proposal* (new tag + a pipeline decision); the swap is the operator's.
- Do not regenerate the corpus for this: the point is a weights-side change on the corpus we
  already measured, otherwise the comparison moves under itself.
- Cross-reference: agent-tier **T75** covers the coder lane and the 27B servability verdict. Two
  boards, two models, two questions — a no-go here says nothing about T75.
