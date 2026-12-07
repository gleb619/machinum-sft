# T67 — translate lane: serve the heretic gemma tag on `llama-server -np 5`, not ollama

## Keywords

llama-server, -np 5, ollama, NUM_PARALLEL, chapters stage, gemma-4-12B-it-heretic-GGUF,
MT_OLLAMA_URL, MT_TRANSLATE_BLOCK_LINES, samples/sample2-practical, serving-decision

## Goal

The whole 21-chapter book was measured today on the ollama lane: `t577a2` chapters stage
**1 103 245 ms** with **85 calls** and **0 retries** (same tree `0ec144a0`, block 4, cache off,
temp 0, `igorls/gemma-4-12B-it-heretic-GGUF:latest`, concurrency 5). 85 calls x 12.98 s per call
is 1 103 s — the five client slots bought nothing, because ollama's parallel slots start
concurrently but collapse each stream (47.8 tok/s aggregate against llama.cpp's 107.4 on the same
five chapter prompts, `docs/serving-decision.md`).

Question: does the same tag served by `llama-server -np 5` cut the chapters wall by at least 20 %?

## Time

<!-- Planned: the planning agent's commitment (>= 2m per step). Estimated: written by `at kanban estimate` — do not edit. -->
Planned: 20m

## Steps

- [ ] Collision guard before anything: `pgrep -fa 'pipelines/(chapters|translate-chapters)'` empty,
  no run dir under `samples/sample2-practical/runs/` newer than 10 min, `docker ps` shows no
  `gemma-vllm`. A live peer book run shares `chapters/` and the last writer wins — stop if any
  check fails.
- [ ] Record the two config digests first:
  `sha256sum samples/sample2-practical/mt.json samples/sample2-practical/mt.local.json`.
- [ ] Take the cards for serving: `docker stop vllm-coder`; leave `ollama` up (idle) and free its
  VRAM with `docker exec ollama ollama ps` (must be empty).
- [ ] Read the model blob path from the manifest (never from `ollama ps`) and start llama-server on
  its own host port, so the ollama tag store is untouched:
  `docker run -d --name gemma-llama --gpus all -p 0.0.0.0:7870:8080 -v <blob dir>:/models:ro
  --entrypoint /app/llama-server ghcr.io/ggml-org/llama.cpp:server-cuda -m /models/<blob>.gguf
  -ngl 99 -np 5 -c 40960 -fa on --jinja --host 0.0.0.0 --port 8080`. Confirm
  `curl -s http://<box>:7870/v1/models` lists the alias before any book run.
- [ ] One warm-up completion through the OpenAI surface with `-H 'Content-Type: application/json'`
  and `"reasoning_effort": "none"`; record its timings.
- [ ] Run the book with the `t577a2` knobs and only the endpoint changed:
  `MT_LLM_TOOL=ollama MT_OLLAMA_MODEL=<alias> MT_OLLAMA_URL=http://<box>:7870/v1
  MT_LLM_REASONING_EFFORT=none MT_TRANSLATE_BLOCK_LINES=4 MT_LLM_CACHE=false
  pnpm run book -- --label t67llama --stages chapters` in `samples/sample2-practical`.
  Detach it; do not block on it.
- [ ] Read `runs/t67llama/timings.json` (`.stages.chapters.ms`), then `grep -c 'retry='` and the
  per-chapter `calls=… fallbackLines=…` lines out of `.mt/runs/<id>/logs/`.
- [ ] Audit the artefact, never the run log:
  `python3 scripts/audit_translation.py --src chapters/normalized --dst chapters/ru` (0 parity,
  0 metadata, 0 foreign, length ratios in 0.95-1.06), plus the chapter 12 fog sentence and the
  chapter 18 Emeka sentence present.
- [ ] Restore in this order: `docker rm -f gemma-llama`, `docker start vllm-coder`, then
  `/v1/models` 200, one real completion with `-H 'Content-Type: application/json'`, and
  `nvidia-smi` back at 13 770 / 13 738 MiB per card.

## Stopping number

Chapters stage **<= 882 s** (0.8 x the 1 103 245 ms ollama baseline) with parity 21/21,
`retry=` count 0, `calls` <= 85 and `fallbackLines` <= 1. Anything above 882 s is a measured
loser and the ollama lane stays the product path.

## Done when

- `out/weekend/T67/RESULT.md` carries both walls (ollama baseline and the llama-server arm), the
  per-chapter call counts, the audit lines and the verdict.
- The lane is restored and answers a real completion; `mt.json` / `mt.local.json` sha256 unchanged.
- No commit from the experiment run; the controller gates and commits.

## Result

Graded 2026-12-07 16:35 by the controller from the on-disk artefacts (arm run `t67llama`,
`.mt/runs/4d37e9a9-20261207-amber-e5ko`; control `t577a2`, `.mt/runs/4d37e9a9-20261207-blue-elhg`).

- chapters stage **385 936 ms** against the ollama control **1 103 245 ms** — **-65.0 %**, gate
  `<= 882 s` passed by 4.2x. `runs/t67llama/timings.json`, exitCode 0.
- Work identical: calls **85 = 85**, the same per-chapter pattern (20 x `calls=4`, ch12 `calls=5`);
  `fallbackLines` **1 = 1**; `retries=` **0 = 0**.
- Knobs identical (block=4 conc=3 terms=off cache=false temp 0, same heretic tag/weights);
  `git diff --stat 0ec144a0..738e6764 -- packages/tools/src packages/tools/prompts
  samples/sample2-practical` empty, so the engine is the only variable.
- Audit arm: 21/21, parity 0, metadata 0, empty 0, foreign 0, median ratio 1.012, per-chapter
  0.988-1.06; ch12 fog and ch18 Emeka present.
- Both arms carry the same four untranslated English fragments in ch12 and `Put это, Оконкво` in
  ch18 — a weights/prompt artefact, not a serving effect.
- Restored: `gemma-llama` removed, `vllm-coder` answers a real completion, 13 750 / 13 718 MiB per
  card, `ollama ps` empty, `mt.json`/`mt.local.json` back at `3ffd86c2` / `8f13ff4d`.

Verdict: **adopted as the measured winner**. The ollama lane is refuted as the translation product
path; the remaining question is lane ownership on the box (the coder lane wants the same cards).
