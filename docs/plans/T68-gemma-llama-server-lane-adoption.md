# T68 — adopt `llama-server -np 5` as the gemma translation lane

## Keywords

llama-server, gemma-4-12B-it-heretic, chapters stage, lane switch, serving-decision, vllm-coder,
MT_OLLAMA_URL, card contention, restore

## Goal

T67 measured the same heretic tag, same knobs, same work on two engines: the 21-chapter stages wall
fell from **1 103 245 ms** (ollama) to **385 936 ms** (`llama-server -np 5`) — **-65.0 %** with
`calls` 85 = 85, `fallbackLines` 1 = 1, `retries` 0 = 0 and an identical audit (21/21, 0 parity,
0 metadata, 0 foreign, ratios 0.988-1.06). The ollama lane is refuted on the translation path, but
nothing serves the product from `llama-server` yet: the box's cards belong to `vllm-coder`
(`:5013`, 13 750 / 13 718 MiB), so a translation run currently has to borrow them by hand.

Question: can one command switch the cards to the gemma lane, run the book, and restore the coder
lane — reproducibly, from a committed script, without a human watching?

## Time

<!-- Planned: the planning agent's commitment (>= 2m per step). Estimated: written by `at kanban estimate` — do not edit. -->
Planned: 45m

## Steps

- [ ] Collision guard: `docker exec ollama ollama ps` empty, no `gemma-llama` container, no
  `pipelines/(chapters|translate-chapters)` process, and pi's lane healthy first
  (`curl -s http://127.0.0.1:5013/v1/models` lists `qwen3-coder-30b-a3b`).
- [ ] Record the incumbent baseline in the plan before touching anything: T577 `t577a2` chapters
  **1 103 245 ms** on ollama; T67 `t67llama` **385 936 ms** on `llama-server -np 5`, both 85 calls.
- [x] Write the switch as a host script (`scripts/lane/translate-lane.sh`, installed to
  `~/BIN/translate-lane.sh` by its `install` verb) with `flock`,
  so a boot/manual/cron start cannot race a second engine onto the cards:
  `docker stop vllm-coder` -> blob-mounted `llama-server` on `:7870`
  (`-ngl 99 -np 5 -c 61440 -fa on --jinja`, alias `gemma-heretic`) -> poll `/v1/models` for the
  alias; `stop` reverses it and waits for a real completion on `:5013`. Landed 2026-12-07 17:05,
  offline tests in `tests/test_lane_scripts.py`; the book arm below still has to run.
- [x] An `EXIT` trap is not enough for a killed shell: `stop` must also be runnable on its own and
  must be idempotent, because a dead translation run that leaves the coder lane down is the
  expensive failure. `stop` waits 30 s for a killed warm's lock, restores anyway, and exits 7 when
  :5013 does not answer a completion at `>= 13500 MiB` per card.
- [x] Point the doc at the lane: update `machinum-sft docs/serving-decision.md` with the two engines'
  measured walls, the switch command and the rule "one engine owns the cards at a time".
- [ ] Prove it end to end in the window: `translate-lane.sh warm`, run the book with the T67 knobs
  (`block 4, conc 3, cache false, temp 0`), read `runs/<label>/timings.json`, then
  `translate-lane.sh stop` and verify a real completion on `:5013` plus `13 7xx MiB` per card.

## Stopping number

A scripted run reproduces the chapters stage at **<= 450 s** (the T67 386 s plus switch overhead)
with parity 21/21, `retries=0`, `calls<=85`, and `vllm-coder` restored and answering a real
completion at `>= 13.5 GiB` per card. A run that cannot restore the lane fails the task, whatever
its wall.

## Done when

- `~/BIN/translate-lane.sh` exists, is idempotent, and its `stop` path is proven after a killed run.
- `docs/serving-decision.md` names the translation lane, the command and the measured walls.
- The restore check (real completion + per-card MiB) is in the tick's evidence.

## Result

Graded 2026-12-07 17:49 by the controller from `out/weekend/T68/RESULT.md` and
`runs/t68lane/timings.json`.

- `translate-lane.sh warm`: alias `gemma-heretic` on :7870 in **5 s**, cards 5446 / 5772 MiB.
- Book arm `t68lane` on the rebuilt 21-chapter tree: chapters **371 772 ms** (gate <= 450 s),
  21/21 written, rc 0. Work shape identical to T67/T577: 20 x `calls=4 fallbackLines=0` plus ch12
  `calls=5 fallbackLines=1`, **85 calls**, retries 0.
- Audit: 21/21, parity 0, metadata 0, empty 0, foreign 0, median ratio 1.015, per-chapter
  0.983-1.056; ch12 fog and ch18 Emeka present.
- Restore: the first `stop` **failed rc 5** — `ollama ps --format` is rejected by ollama 0.40.19,
  so a peer's resident `gemma4:latest` (6358 MB) was never unloaded and `vllm-coder` stayed down.
  Fixed in the same commit (`ollama_tags` reads the plain ps table; `stop` skips the VRAM wait when
  the coder already serves; `install` refuses to run from the installed copy), 3 regression tests,
  `pytest tests/test_lane_scripts.py` 21 passed. Re-proved: rc 0,
  `restored: qwen3-coder-30b-a3b on :5013 answers 200`, 13 770 / 13 738 MiB per card.
- Caveat: context slots exist for chapters 1-3 only (a peer `--only` run narrowed the tree), so the
  wall ran on leaner context than T67's 386 s control while calls and fallbacks match it exactly.

Verdict: **adopted** — the scripted switch reproduces the llama-server lane inside the gate, and
the restore path now works when a foreign ollama model holds the cards.
