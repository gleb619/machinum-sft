# Report: the first real tune of Qwen3-Coder-30B-A3B

Date: 2026-12-01. Every number below came from a command run on the box today; the command is
named next to it. Verdict up front: **the LoRA learned the corpus and did not make the lane
better.** It is slower and its quality is a wash on the tasks measured.

## What ran

| step | id | duration | evidence |
|---|---|---|---|
| data | `data-20261201T035740Z-d332` | 0.4 s | 418 in / 418 out, train 400 / val 18, ~49 453 tokens |
| train | `train-20261201T041957Z-4fef` | 5 627.8 s | loss 0.2472, eval 0.4621 -> 0.2115, adapter 2.5 GB |
| merge | `merge-20261201T055730Z-aecc` | 618.0 s | 61 064 245 248 B, 16 shards, `Qwen3MoeForCausalLM` |
| convert | (outside the worker) | 296 s | 61 095 804 672 B f16 GGUF at 206 MB/s |
| quantize | (outside the worker) | 281 s | 18 556 688 128 B Q4_K_M, 4.86 BPW = 30.4 % of f16 |

Training accepted the fit at 4-bit on 2x16 GB: weights 7.552 GiB per card, planner budgets lowered
to 13.796 / 13.903 GiB, activation reserve 6.118 GiB, peak 13.6 / 13.5 GiB during a step.

## Speed — the regression is speculative decoding, not the weights

Same flags, same box, back to back, Q4_K_M both:

| arm | codegen | bug-fix | prose | prefill |
|---|---|---|---|---|
| base (`target.gguf` blob) | 291.6 | 175.0 | 103.4 | 5 742 tok/s |
| pi-coder-30b (this LoRA) | 213.0 | 132.3 | 90.0 | 5 643 tok/s |

DFlash draft acceptance on the tuned arm ranged 0.39 – 0.57 with mean accepted length 2.2 – 4.1,
where the base sits around 0.8. The draft model was fitted to the base distribution; the
fine-tune moved the target, so the speculator spends its budget on rejected drafts.

**Rule:** a fine-tune invalidates the speculative draft it ships with. Either drop `--spec-*`
for the tuned arm and accept ~110 tok/s autoregressive, or re-fit the draft. Do not compare
spec-on numbers across a weight change and call it a model regression.

## Quality — a wash on four tasks, one real win

Held-out probe through the API, temperature 0, `think:false`:

- `KeyError` fix: both arms produce the same correct `.get()` patch; the tuned arm also appends a
  redundant duplicate code block, which is noise for a patch-only workflow.
- SQL top-10: both correct; each guesses a different timestamp column.
- dedupe with unhashable items: **base failed** (returned the unchanged broken function),
  tuned produced a correct first-seen-order implementation.

An 18-task eval run through agent-tier (`at corpus eval run --execute`) scored **5/18 pass,
9/18 solve (verify exit 0), 255.6 s**, with binary-search, lru, run-length and roman producing
correct code and failing only on `trace:no_tool_error` — 2-3 erroring tool calls each.

Caveat, stated because it matters: that eval ran while the lane was being swapped between the
tuned and the base container, so **which weights answered it is not proven**. Treat 5/18 as a
number to re-measure, not as a baseline.

## Blockers found

- The worker image `machinum-sft:cu128` predates the llama.cpp layer (built 2026-11-08, layer
  added 16:56 the same day), so `msft quantize` dies in 0.1 s with `llama.cpp was not found`.
  Rebuilding currently fails at 256 s on a uv download timeout — T51, with the fix written down.
- `msft remote deploy` prints a plan unless `--execute` is passed; two foreground attempts at a
  rebuild were killed by their own timeouts and left `buildx` dead with the image unchanged.
  Rebuilds must run as tracked background processes.
- Bypass used today, and worth keeping: `ghcr.io/ggml-org/llama.cpp:full-cuda` ships both
  `convert_hf_to_gguf.py` and `llama-quantize`, so a GGUF can be produced without the worker.

## State left behind

- Lane `:5013` healthy on vLLM, serving the **base** model (`qwen3-coder-30b-a3b`).
- `out/model-pi-coder-30b.gguf` (18.56 GB) and `out/model-pi-coder-30b-f16.gguf` (61.10 GB) kept.
- Worker queue empty; no job in flight.

## What the next round should do

1. Run the same 18 tasks against the base model and store it as the baseline, so any promotion is
   a delta rather than a feeling.
2. Attack `trace:no_tool_error` first — four tasks already produce correct code and fail on
   edit-argument precision. That is a formatting/argument-schema problem, cheaper to fix than a
   bigger corpus.
3. Only then grow the corpus past 400 rows; 400 cannot move a 30B's priors.

## The monitoring loop (removed at end of day, recreate by hand)

A 30-minute agent loop drove the day: read a read-only state script (`lane health + per-GPU MiB +
worker jobs + artefacts + repo HEAD + board`), then take at most one step of the chain. Its
useful rules, worth keeping when it is recreated:

- one GPU job at a time, prove the queue is empty before queueing;
- never build or rebuild the image (operator-only; concurrent builds corrupt each other);
- never commit, push or edit `configs/` or `src/`;
- verify with the artefact and a measured number, never an exit code;
- after the same failure twice, stop and report instead of retrying.
