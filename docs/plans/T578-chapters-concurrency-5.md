# T578 — chapters stage at concurrency 5 on the `-np 5` llama-server lane

## Keywords

translate, chapters stage, concurrency, llama-server, -np 5, gemma-heretic, translation lane,
MT_TRANSLATE_CONCURRENCY, translate.body.concurrency, wall time, T68 control

## Goal

T68 adopted `llama-server -np 5` for translation: 21 chapters in **371 772 ms** at client
concurrency **3**, 85 calls, retry 0, audit clean. The server was started with five slots and the
client only opened three, so two of them sat idle for the whole stage. Question: does raising the
client concurrency to 5 (no other change) cut the chapters wall by >= 15 %?

## Time

Planned: 15m

## Steps

- [ ] Control recorded before touching anything: T68 `t68lane` chapters **371 772 ms**, 85 calls
  (20 x `calls=4` + ch12 `calls=5 fallbackLines=1`), retries 0, same 21-chapter prepared tree,
  same heretic tag, block 4, cache off, temp 0.
- [ ] Collision guard: no `pipelines/(chapters|translate-chapters)` on box or laptop, `ollama ps`
  empty, `vllm-coder` healthy on :5013 before it is stopped.
- [ ] Warm the lane: `~/BIN/translate-lane.sh warm` (stops `vllm-coder`, `gemma-heretic` on :7870).
- [ ] One variable: patch `samples/sample2-practical/mt.json` to
  `translate.body.concurrency: 5` plus the standard `llm.cache: false` arm key (settings outrank
  env, so the key must be patched, not exported). Back the file up and restore it by copy.
- [ ] Arm: `MT_LLM_TOOL=ollama MT_OLLAMA_MODEL=gemma-heretic MT_OLLAMA_URL=<box>:7870/v1
  MT_LLM_REASONING_EFFORT=none MT_TRANSLATE_BLOCK_LINES=4 MT_LLM_CACHE=false
  pnpm run book -- --label t70c5 --stages chapters` (detached, runner `out/weekend/T70/run.sh`).
- [ ] Audit the artefact: `scripts/audit_translation.py --src chapters/normalized --dst
  chapters/ru` (0 parity, 0 metadata, 0 foreign, ratios 0.95-1.06), ch12 fog and ch18 Emeka
  sentences present.
- [ ] Restore: `~/BIN/translate-lane.sh stop` -> `vllm-coder` answers a real completion at
  >= 13.5 GiB per card; `mt.json` byte-identical to the backup (sha 3ffd86c2).

## Stopping number

Chapters stage **<= 316 000 ms** (0.85 x the 371 772 ms T68 control, i.e. -15 %) with 21/21
chapters written, retry rows 0, `calls` <= 85, `fallbackLines` <= 1, and the audit at 0 parity /
0 metadata / 0 foreign. Under 5 % (i.e. above 353 s) is not measurable on this lane; a wall above
371 772 ms refutes the hypothesis and concurrency 3 stays the product setting.

## Done when

- `out/weekend/T70/RESULT.md` carries both walls, `calls`, retry and fallback counts, the audit
  lines and the gate verdict.
- The lane is restored (`vllm-coder` completion + per-card MiB) and `mt.json`'s sha is back to
  `3ffd86c2`.
- No commit or push from the arm; the loop gates and commits.

## Keywords consumed by at compose

concurrency, llama-server, translate, chapters, wall

## Result

Graded 2026-12-07 18:44 by the controller from `out/weekend/T70/RESULT.md`,
`runs/t70c5b/timings.json` and the audit.

- Arm `t70c5b` (concurrency 5, cache off, block 4, gemma-heretic on `llama-server -np 5`):
  chapters **357 910 ms**, 21/21 written, rc 0, **85 calls**, **0 retries**, `fallbackLines` 1.
- Control T68 `t68lane` (concurrency 3, same tree, same tag): **371 772 ms**, 85 calls, 0 retries,
  `fallbackLines` 1.
- Delta **-3.73 %** — inside the 5 % noise band, so **not measurable**; the -15 % gate is missed.
- Audit (skill copy; the repo copy still reports a bogus `empty lines 21`): 21/21 translated,
  parity 0, metadata 0, empty 0, foreign 0, median ratio 1.017. ch12 fog and ch18 `Эмека` present.
- Lane restored: `gemma-llama` removed, `vllm-coder` answers `"OK!"` on :5013,
  13 770 / 13 738 MiB per card; `mt.json` back to `3ffd86c2`, `mt.local.json` to `6e56fbdc`.

Verdict: **refuted** — the client was not the bottleneck. `docker logs gemma-llama` shows five
slots at 20-21 t/s per stream under concurrency 5, so the same 85 calls cost the same wall with
more streams: the stage is compute-bound at ~4.2 s per call. Concurrency 3 stays the product
setting. Reopen only if the per-call prompt shrinks (shorter slots) or `-np` rises on faster cards.
