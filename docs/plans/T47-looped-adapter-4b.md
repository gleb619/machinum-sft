# T47 — looped: pilot an Inkling-style loop adapter on the 4B (T=2) against the served tag

## Keywords

Keywords: docs/model-roles.md, loopedqwen, qwen3.5-4b, line-parity, terms-block, vllm, tok-s

## Goal

The operator forwarded `https://x.com/OLDPANN/status/2127028799472803923` (2026-11-29; material
item fetched 2026-11-30, link `github.com/jasontitus/loopedqwen`). The post describes **Looped
Qwen3.8-27B**: a 240 MB / 62.85M-parameter "gated workspace" adapter (0.23 % of the base) that
re-runs the middle band `L24..39` (16 of 64 layers) `T=3` times, i.e. effective depth 64 → 96 with
no extra trunk weights, trained post-hoc (Stage-1 SFT, then RLVR). Reported: LiveCodeBench v6
72.6 → 78.9, mean thinking tokens 31 566 → 15 117, MTP keeps 36.7 tok/s against 37.1 at T=1.
The author's own `4-bit` rows are the honest part of the table: **unguided looping at T=2/4 does
not move the score at all** (38.9 % → 38.9 %); the gain arrives with `LoopCD-Hidden` (Apple,
arXiv:2610.02185), which is applied **inside ` thinking` spans**.

This task asks one narrow question for `machinum:4b`: **does a loop adapter buy the protocol
compliance that four prompt arms could not, at a speed the product can pay for?** It is not a bid
to adopt the 27B, and it is not a retrain of the trunk.

Why this is worth one GPU window and not zero:

- The 4b tag's residual defect is weight-shaped by our own measurement: a whole-passage
  narration+dialogue merge (12 lines → 1) survives every prompt arm including the winning
  addendum, and an arm that survives is the definition of a weights problem. A loop adapter is
  the only *cheap* weights-side intervention that does not touch the 138-record corpus.
- The 4B is the same architecture family the plugin names (`LoopedQwen3_5ForCausalLM`):
  32 layers, `24 linear_attention + 8 full_attention`, `full_attention_interval: 4`,
  `hidden_size 2560`, `num_key_value_heads 4`, `head_dim 256`, `vocab 248320`.
- The transfer risk is stated up front, not discovered at the end: **our product emits no
  thinking tokens, so the "−52 % tokens" half of the tweet cannot transfer.** Translation length
  is set by the target text, not by CoT. What is left is "+25 % layer FLOPs at T=2 for more
  effective depth", which has to earn its place on `line_parity` / `schema_validity` /
  stripped-chrF, and it must not drop p50 decode below the floor in *Done when*.

## Time

Planned: 6h
Estimated: -

## Steps

- [ ] **Window check, then free the cards.** The box is occupied now: `qwen-coder` holds both
      4060 Ti cards (`llama-server`, 12 242 + 12 644 MiB; `docker ps` on the box shows
      `qwen-coder Up`). It is pi's default provider, so record its restore command before
      touching anything: `docker inspect -f '{{.Name}} {{.Config.Cmd}}' qwen-coder` and
      `docker stop qwen-coder`; `nvidia-smi --query-compute-apps` must then be empty and each
      card under ~300 MiB. Restore is `docker start qwen-coder` — see *Done when*.
- [ ] **Pin the two numbers the plan rests on before spending GPU time (no GPU needed).**
      (a) Adapter size: the 27B adapter is 62.85M params at `hidden 5120`; hidden² scaling gives
      the 4B ≈ 15.7M (~63 MB fp32), but this is an estimate, not a fact — instantiate the
      adapter class from `looped_qwen38.py` (or read `v3.1/ckpt_200.json`) and print the real
      parameter count and the real per-pass gate shapes. (b) The band: mirror `L24..39` of 64
      onto 32 layers → **L12..19** (8 layers, full-attention at 15 and 19). Record both in the
      report; a band chosen from memory is how the 27B/4B mapping silently becomes 16 layers of
      32 (= 1.5× compute) instead of 8 (= 1.25×).
- [ ] **Prove the serving path before training anything.** Install `vllm_looped_qwen38` (v0.3.1,
      `TP=1` only) into a scratch venv on the box, serve `Qwen/Qwen3.5-4B` with
      `--hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}'`,
      `VLLM_LOOPED_CKPT=none`, `T=1`, and a 4 096 ctx. Two checks: (1) greedy reply on three
      fixed prompts must be **byte-identical** to the same prompts through the current
      `machinum:4b` / base tag on ollama (same chat template, `think: false`); (2) `T=2` with a
      zero-init adapter must also be byte-identical (`VLLM_LOOPED_NUM_PASSES=2`), because
      zero-init is an identity by construction. If the plugin refuses the 4B's config — wrong
      `num_hidden_layers`, hybrid cache, `vocab 248320`, CUDA Graphs on sm_89 — **stop and record
      the exact error**: a port is a separate operator decision, not a step of this task.
- [ ] **Baseline arm, measured, on the incumbent.** With the cards free, serve the *current*
      tag (ollama `machinum:4b`, Q4_K_S) and run the 16-case arena set plus the 6 two-paragraph
      dialogue cases under the rendered product prompt
      (`packages/tools/prompts/translate.system.md` from machinum-pipeline, re-rendered, not a
      stale `meta.json` digest). Record per case: `line_parity`, `schema_validity`, closed
      `<terms>` block, stripped chrF (`<terms>…</terms>`, unterminated `<terms>…$`, ` think`
      removed), p50/worst decode tok/s from the server's own timings. Reference point to beat
      (not to re-derive): **79.5 tok/s decode, 2.55 s of a 2.60 s reply, 0.04 s prefill**.
- [ ] **Stage-1 SFT of the adapter only** (trunk frozen), weekend block, not the 13:00–14:00
      window — this does not fit an hour. Trainer is MLX (`train_loop.py` imports `mlx.core`;
      there is no torch path in the repo), so the box needs a working `mlx[cuda12]` build on
      sm_89; the 27B run needed 45–55 GB at `seq 1024`, and a 4B trunk is 8 GB bf16, so 16 GB is
      plausible but unproven. First run a 20-step timing probe at `--seq-len 1024
      --grad-accum 8`; if it OOMs or mlx-cuda refuses sm_89, close the row as a measured no-go.
      Data: `data/v3` with the **7-component split** (92 train / 46 val, 0 leaks) — 14
      passage-sharing val records measure memorisation, not compliance. No LoopCD: it gates on
      visible `thinking` spans and our product requests none.
- [ ] **A/B the arms on the same cases and the same prompt**: `T=1` (served tag, incumbent),
      `T=2` + adapter, and — only if T=2 shows a protocol win — `T=3` (1.5× compute) as a
      ceiling arm. Score with `msft eval --predictions` for the two protocol gates *and* the
      stripped-chrF recomputation; the arena board carries neither `line_parity` nor
      `terms_block`, so the board alone cannot answer this.

## Done when

- A table in `docs/model-roles.md` "What has not been measured" → measured, and an episodic
  ai-memory page, with per arm: passes `T`, adapter params, `line_parity` / `schema_validity` /
  closed-`<terms>` on the 16-case and 6-dialogue sets, stripped chrF, p50/worst decode tok/s —
  and one explicit verdict line.
- Adoption gate, all four: **line_parity on the 6 two-paragraph dialogues ≥ the incumbent
  measured in this task**; `schema_validity` and closed-`<terms>` no worse; stripped chrF not
  below the incumbent beyond the rerun noise floor (±0.17 per case, set-level mean must not
  drop); and **p50 decode ≥ 0.75 × the incumbent's measured tok/s** (≈ 60 tok/s against 79.5),
  because the brief ranks tok/s above judged quality and T=2 bills +25 % layer FLOPs per token.
- If the gate fails or the plugin/MLX path will not run on sm_89: the page carries the measured
  numbers and the exact blocker, this row closes `Done` (a measured no-go is a result), and
  **the box is restored**: `docker start qwen-coder`, `nvidia-smi` shows both cards back at
  ~12.2 / 12.6 GB, and `:5013` answers a real completion. A dead coder lane fails the task
  whatever the numbers say.

## Notes

- Licences: loopedqwen is MIT; the adapter is a community artefact and its benchmark table is
  self-reported. Quote the author's own `4-bit`, `T=2` no-CD row next to the headline whenever
  the tweet's numbers are repeated — it is the row that says "looping alone does nothing".
- This task must not modify the served tag, `docs/model-roles.md`'s tag table, or the product
  prompt. A winning arm is a *proposal* to the operator (a new tag + a pipeline decision), and
  the tag swap is theirs.
- The 4B training corpus is not to be regenerated for this: the point is a weights-side change
  on the corpus we already measured, otherwise the comparison is against a moving target.
