# Serving decision for book processing (2026-12-04)

What we serve, on which server, and why. Every number here was measured on the box on 2026-12-04; the
raw records are in ai-memory `projects/machinum-sft/loop/2026-12-04-day-report.md` and
`concepts/dense-vs-moe-speed.md`.

## The decision

| job | server | config | measured |
| --- | --- | --- | --- |
| chapter translation (gemma-4-12B GGUF) | **llama.cpp `server-cuda`** | `-np 5 -c 24576 -fa on --jinja` | **107.4 tok/s aggregate** over 5 chapter-sized prompts (3.44x the serial rate) |
| misc / normalization (`machinum:4b` family) | ollama :7869 | unchanged (`NUM_PARALLEL=1`, ctx 32768) | 85 tok/s single-stream, 77 % of the single-card roofline |
| code lane (Qwen3-Coder-30B-A3B) | vLLM :5013 | unchanged | 245-421 tok/s on code, 50-130 on prose |

The pipeline already fans out five chapters (`runner:chapters`), so the server, not the pipeline, decides
whether that parallelism is real.

## Why llama.cpp and not ollama for translation

Five chapter-sized prompts (1,233-1,958 source words, 1,600 output tokens each), gemma-4-12B, temp 0:

| server | wall | aggregate | per stream |
| --- | --- | --- | --- |
| llama.cpp `-np 1` | 256.4 s | 31.2 tok/s | 32.6 |
| **llama.cpp `-np 5`** | **74.5 s** | **107.4 tok/s** | 21.5 |
| ollama `NUM_PARALLEL=5`, ctx 32768 | 167.3 s | 47.8 tok/s | 9.6 |
| ollama `NUM_PARALLEL=5`, ctx 8192 | 159.7 s | 50.1 tok/s | 10.0 |

Ollama runs the slots concurrently but each stream collapses to ~10 tok/s, capping the gain at 1.5-1.6x.
llama.cpp's continuous batching reaches 3.44x on identical prompts and the same model. Flipping
`OLLAMA_NUM_PARALLEL` is therefore **not** the fix; the translator moves to `llama-server`.

## Quality gate (not optional)

Batching is not output-identical: 5 of 8 short blocks were byte-identical at temp 0, the rest differed in
synonyms. Continuous batching changes the FP reduction order, so the gate is the pipeline's own
`lint:parity` + audit on a real book, never a hash comparison. Adopt only if line parity, `no_chatter` and
the chapter audit match the serial arm.

## A real 3-chapter window: 2.46x, and the block reply is the bottleneck

Chapters 1-3, `block=6`, client concurrency 3, cache off, temp 0 (`MT_ONLY_CHAPTERS=1,2,3`):

| server | chapters stage | per chapter | gate |
| --- | --- | --- | --- |
| llama.cpp `-np 1` | 383 s | 128 s | parity 33/31/33, 0 errors, cyr 0.94-1.00 |
| llama.cpp `-np 5` | 155 s | 52 s | parity 33/31/33, 0 errors, cyr 0.94-1.00 |

63 of 97 lines came back byte-identical; the rest differ in synonyms only, so batching costs no
structural quality at this window size. The 2.46x stays under the 3.44x ceiling of the 5-prompt bench
because only three streams were in flight.

**The block reply, not the slot count, is the remaining lever.** In both arms 12-15 of 16 lines per
chapter fall back to per-line requests (17-21 calls instead of 3). All seven `block-id-set-reject` dumps
of the `-np 1` run are the same defect: gemma closes `<translated>` but drops `</result>` on every entry
but the last, so `blockCandidates` sees 1 of 6 lines. The next experiment is a prompt addendum with a
worked `<result>` example, gated on `fallbackLines` and `calls`.

## The prompt addendum is refuted; the parser was the lever (2026-12-04)

Replaying the 9 real rejected block prompts, a rule plus a worked two-element example changed nothing
(7/9 replies, 37/47 lines, both arms, deterministic at concurrency 1 and 5). The missing closer is
weight-shaped, so `blockReplyEntries` now delimits each entry by the next `<result>` opener and accepts
a value ending at `</translated>`, `</result>` or the segment end; the id-set check still rejects a
merged entry. Committed in machinum-pipeline `4e1b8b1d` with regressions for 6 openers/1 closer,
6/4 and a two-ids-in-one-`<result>` merge.

Chapters 1-3, `-np 5`, block 6, concurrency 3, cache off, temp 0:

| arm | chapters stage | per chapter | calls/chapter | fallbackLines | parity |
| --- | --- | --- | --- | --- | --- |
| per-line fallbacks | 155.4 s | 51.8 s | 17-21 | 12-15 of 16 | 33/31/33 |
| lenient parse | **58.7 s** | **19.6 s** | **3** | **0** | 33/31/33 |

Cyrillic 0.92 / 0.98 / 0.99, 0 parity errors, 0 metadata leaks, no foreign-script characters. Against
the serial 3-chapter arm (383 s) the book path is now 6.5x.

## The whole book at -np 5 (2026-12-04, measured after the lenient parser)

`MT_TRANSLATE_BLOCK_LINES=6 MT_TRANSLATE_CONCURRENCY=5`, cache off, temp 0, `-np 5 -c 24576 -fa on`,
`pnpm run runner:chapters` over all 21 chapters:

| arm | chapters stage | per chapter | calls/chapter | fallbackLines | parity |
| --- | --- | --- | --- | --- | --- |
| `-np 5`, conc 3, fallback parser (earlier full-book run) | 606.4 s | 28.9 s | 17-21 | 12-15 of 16 | 21/21 |
| **`-np 5`, conc 5, lenient parser** | **458.7 s** | **21.8 s** | **3** (one chapter 10) | **0** (one chapter 6) | **21/21** |

`lint:parity` reports 21 chapters OK, 0 hard errors, Cyrillic 0.91-0.99; one warning class
(`untranslated-line@1`) in 6 chapters. A frontmatter-stripped audit finds 0 line-count mismatches,
0 metadata leaks and 0 foreign-script characters. 2.75 chapters/min; the serial arm at 128 s/chapter
would need ~45 min for the same book.

Point the audit at a frontmatter-free source: `chapters/prepared` carries a 12-line YAML block that
`scripts/audit_translation.py` counts as prose, so it reports 21/21 false parity failures.

## What we deliberately did not do

- **Speculation on prose.** Measured tau 1.16 on Russian prose (vs 6.49 on code); a verify pass on a MoE
  reads the union of ~82 of 128 experts (~11.7 GB), so speculation is a 2.6x tax on prose. The coder lane
  keeps it; the translator has none.
- **A MoE translator.** No Qwen3.5 30B-A3B exists; dense Qwen3.6-27B (MERA 0.435) beats 35B-A3B (0.391)
  on Russian, and Qingqiu-MT-9B vs gemma-4-12B is 33.7 W / 34.1 L / -0.4 on its own card — a wash.
- **Fine-tuning the translator.** The parallel corpus is ~1,200 sentences (27 EN chapters, 5 with RU);
  an MT tune needs 50k-500k. The misc model remains trainable here; the translator stays a pretrained
  checkpoint.

## vLLM TP2 on gemma-4-12B: bf16 leaves no KV room (2026-12-05)

`google/gemma-4-12B-it` is on the box now: 23 919 549 408 B bf16, 48 layers (40
`sliding_attention` at window 1024, 8 `full_attention` with `num_global_key_value_heads: 1` and
`global_head_dim: 512`). The local image (`127.0.0.1:4001/vllm-nightly:nightly`, 0.34.1rc1.dev337)
registers `Gemma4UnifiedForConditionalGeneration`, so the arm is runnable in principle.

Measured on the 2x16 GB box at `--tensor-parallel-size 2 --dtype bfloat16` (11.95 GB of weights
per card):

| flags | vLLM verdict |
| --- | --- |
| `--gpu-memory-utilization 0.92 --max-model-len 32768` | 3.17 GiB KV needed, 1.82 GiB available; estimated max length 10 752 |
| `--gpu-memory-utilization 0.96 --max-model-len 8192` | 1.38 GiB KV needed, 0.17 GiB available; estimated max length 896 |

The engine charges ~176 KiB of KV per token per worker: this build allocates the 40
sliding-attention layers at `max_model_len`, not at the 1024 window. It also keeps 1.5-2.0 GiB per
card for transient activations. A chapter-shaped batch (5 requests x ~4k tokens) needs ~3.4 GiB of
KV, so bf16 weights cannot serve it. This is a memory shape, not a flag: the vLLM arm needs a 4-bit
gemma-4-12B checkpoint (~7 GB, ~8 GiB more KV per card) or an fp8 KV cache.

Meanwhile `llama.cpp -np 5` on the Q4_K_M GGUF measured **107.2 tok/s aggregate** on five
1,504-1,634-word chapter prompts (1 600 output tokens each, temp 0, `-c 32768`), 21.4-21.5 tok/s
per stream. That reproduces the committed 107.4 within 0.2 % on independently built prompts. The
translator stays on llama.cpp.

Four setup facts cost four container starts on 2026-12-05. The image entrypoint is
`["vllm", "serve"]`, so pass `--entrypoint vllm` and `serve <path>` yourself. `--limit-mm-per-prompt`
takes a JSON dict, not `k=v` pairs. `/dev/shm` needs `--shm-size` (the 64 MB default fails at engine
init). While the host driver/library skew persists, a GPU container starts only from explicit
`--device` mounts plus `-v /var2/cuda178:/opt/drv:ro -e LD_LIBRARY_PATH=/opt/drv`.

## `-np 8` / concurrency 8 is the serving config (2026-12-05)

Full 21-chapter book, `block=6`, cache off, temp 0, `MT_LLM_REASONING_EFFORT=none`, gemma-4-12B Q4_K_M
GGUF, `llama-server -np 8 -c 40960 -fa on -t 8 --cache-ram 0 --alias gemma-4-12B-it`:

| arm | chapters stage | per chapter | calls/chapter | fallbackLines | parity |
| --- | --- | --- | --- | --- | --- |
| `-np 5`, conc 5 (2026-12-04) | 458.7 s | 21.8 s | 3 (one chapter 10) | 0 (one chapter 6) | 21/21 |
| **`-np 8`, conc 8** | **350.6 s** | **16.7 s** | 3 (one chapter 4) | **0** | **21/21** |
| `-np 12`, conc 12, `-c 55296` (2026-12-05) | 356 s | 17.0 s | 3 (one chapter 4) | 0 | 21/21 |

Twelve slots do not pay: wall 356 s against 349 s of the `-np 8` run, so four more slots bought a 2 %
regression. Per-stream decode falls as the slot count rises, which cancels the shorter queue. `-np 8` is
where this ladder stops on two 16 GB cards.

1.31x over the `-np 5` book arm, 3.6 chapters/min. `lint:parity` 21 chapters OK, 0 hard errors, Cyrillic
0.91-0.99, one warning class (`untranslated-line@1`). The audit against `chapters/normalized` finds 0
parity mismatches, 0 metadata leaks and 0 foreign-script characters; its 21 `empty-line` flags match the
2026-12-04 backup's own count (trailing-blank artefact), so they are not a regression.

Run `7072fa33-20261205-lime-ivle` (04:40:35 → 04:46:24 UTC, 348.9 s wall; 21 chapters, 63 block calls,
one chapter 4 calls, 0 fallback lines).

`-c` is the whole KV pool: 40960 over 8 slots is 5120 tokens per slot. A larger `-np` needs a larger
`-c`, or the block prompt is truncated at the slot.

## fp8 weights + fp8 KV unblock the vLLM arm (2026-12-05)

The bf16 TP2 arm above refused for KV reasons. Two flags change the memory shape without changing
the checkpoint: `--quantization fp8` (online W8A8 quantisation of the bf16 weights at load) and
`--kv-cache-dtype fp8`. Measured on the same box, `--tensor-parallel-size 2 --max-model-len 32768
--gpu-memory-utilization 0.92 --max-num-seqs 5 --max-num-batched-tokens 8192`:

- the engine boots: 5.0 GiB of KV per worker (5 120 blocks) where bf16 KV left 0.09 GiB; the
  weights cost ~6 GiB per card instead of 11.95.
- five-prompt bench (`/tmp/bench/bench.py` over `prompts5.json`, 1 600 max tokens, temp 0):
  **138.7 tok/s aggregate** against the llama.cpp `-np 5` 107.2 on the same script and prompts,
  +29 %.
- full 21-chapter book, `block=6`, concurrency 5, cache off, temp 0, reasoning off:
  **263.1 s = 12.5 s per chapter, 4.79 chapters/min**, 63 block calls, 0 `fallbackLines`.
  That is 1.33x the `-np 8` arm (350.6 s) and 1.74x the `-np 5` arm (458.7 s).
- gate: `lint:parity` against `books/book2` reports 21 chapters OK, 0 hard errors, Cyrillic
  0.94-1.00, one warning class (`untranslated-line@1`) in 6 chapters — the same class the
  `-np 8` run carried.

Start shape (the host driver skew still forces explicit device mounts):

```bash
docker run -d --name gemma-vllm \
  --device /dev/nvidia0 --device /dev/nvidia1 --device /dev/nvidiactl \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  -v /var2/cuda178:/opt/drv:ro -e LD_LIBRARY_PATH=/opt/drv \
  -v /var2/models/gemma-4-12B-it:/models/gemma:ro --shm-size 8g -p 0.0.0.0:5016:8000 \
  --entrypoint vllm 127.0.0.1:4001/vllm-nightly:nightly \
  serve /models/gemma --served-model-name gemma-4-12B-it --tensor-parallel-size 2 \
  --dtype bfloat16 --quantization fp8 --kv-cache-dtype fp8 --max-model-len 32768 \
  --gpu-memory-utilization 0.92 --max-num-seqs 5 --max-num-batched-tokens 8192 \
  --trust-remote-code
```

The pipeline points at it with `MT_OLLAMA_URL=http://<box>:5016/v1` and
`MT_OLLAMA_MODEL=gemma-4-12B-it`; vLLM accepts `MT_LLM_REASONING_EFFORT=none` (reasoning_effort
is not rejected) and the tool path works unchanged. A resident ollama model still has to be
unloaded first, and `vllm-coder` must be stopped for the window — both lanes want the cards.

Two limits of the measurement: fp8 W8A8 is a quantisation of the bf16 reference, so the text
differs from Q4_K_M (parity is a structural gate, never a hash), and a peer `practical-fixate`
run at 06:15:56 UTC deleted `chapters/normalized`, `chapters/prepared` and `chapters/ru` 3-10
while the book run was finishing. Chapters 1-10 were re-translated on the same server and flags
(118.7 s, 11.9 s per chapter) before the gate above, so the 21-chapter tree that passed is one
server's output, but a sample tree is not safe to measure in while a peer loop is active.

## `--max-num-seqs 8` on the fp8 lane: 189.7 s for the book (2026-12-05)

Same container and flags as above, one change: `--max-num-seqs 8`, pipeline concurrency 8.

| arm | chapters stage | per chapter | chapters/min | calls | fallbackLines |
| --- | --- | --- | --- | --- | --- |
| fp8, seqs 5, conc 5 | 263.1 s | 12.5 s | 4.79 | 63 | 0 |
| **fp8, seqs 8, conc 8** | **189.7 s** | **9.0 s** | **6.64** | **63** | **0** |

1.39x the seqs-5 arm, 1.85x the llama.cpp `-np 8` arm (350.6 s) and 2.42x the `-np 5` arm
(458.7 s). Run `7072fa33-20261205-red-54e0` (06:59:56.879 → 07:03:04.9 UTC).

The engine reported 102 852 KV tokens (5 032 blocks, 5.03 GiB per worker), "maximum concurrency
for 32 768 tokens per request: 3.14x", engine init 63.5 s (30.6 s compilation) and `/health` at
130 s. A five-prompt bench at 1 600 tokens each measured 133.5 tok/s aggregate against 138.7 at
seqs 5 — the bench does not improve. The book does, because eight chapters are in flight instead
of five: 21 chapters need 2.6 waves instead of 4.2, and the block calls are short (~600-800
tokens) where the extra batch slots pay.

Gate: `lint:parity` 21 chapters OK, 0 hard errors, Cyrillic 0.94-1.00, the same
`untranslated-line@1` warning class in 6 chapters. A frontmatter-stripped audit (source
`chapters/normalized` minus its YAML block) reports 0 parity failures, 0 metadata leaks, 0
foreign-script characters and median length ratio 1.001; its 21 `empty-line` flags are the
trailing-blank artefact, blank structure is identical line by line.

`pgrep` on the pipeline path was empty before the run and all 21 `chapters/ru` mtimes fall inside
the run window, so no peer run shares the output. The coder lane was stopped for the window and
restored: `LANE OK` and 13 734 / 13 702 MiB per card afterwards.

## `--max-num-seqs 12` on the fp8 lane: 169.4 s for the book (2026-12-05)

Same container and flags as the seqs-8 arm, one change: `--max-num-seqs 12`, pipeline
concurrency 12.

| arm | chapters stage | per chapter | chapters/min | calls | fallbackLines |
| --- | --- | --- | --- | --- | --- |
| fp8, seqs 8, conc 8 | 189.7 s | 9.0 s | 6.64 | 63 | 0 |
| **fp8, seqs 12, conc 12** | **169.4 s** | **8.1 s** | **7.44** | **63** | **0** |

Run `7072fa33-20261205-lime-rjha` (07:40:47.511 -> 07:43:36.896 UTC, 171.0 s wall). That is
1.12x the seqs-8 arm, 2.07x the llama.cpp `-np 8` book arm (350.6 s) and 2.71x the `-np 5` arm
(458.7 s). Twenty-one chapters at twelve slots is 1.75 waves against 2.6 at eight, and the extra
slots pay here where llama.cpp's `-np 12` did not (356 s against 349 s). The KV pool is unchanged
from the seqs-8 arm, so twelve chapter blocks fit without a new memory shape.

Gate: `lint:parity` reports 21 chapters OK, 0 hard errors, Cyrillic 0.98-0.99 and the same
`untranslated-line@1` warning class in 6 chapters. A frontmatter-stripped audit
(`chapters/normalized` minus its YAML block) reports 0 parity failures, 0 metadata leaks,
0 foreign-script characters and median length ratio 0.994. Its 21 `empty-line` flags are the
trailing-blank artefact every arm carries.

Engine start, including torch.compile, reached `/health` 200 within 160 s of `docker run`. The
coder lane was stopped for the window and restored: `LANE OK` and 13 734 / 13 702 MiB per card.

## `--max-num-seqs 16` on the fp8 lane: 172.4 s, no gain (2026-12-05)

Same container and flags as the seqs-12 arm, one change: `--max-num-seqs 16`, pipeline concurrency 16.

| arm | chapters stage | per chapter | chapters/min | calls | fallbackLines |
| --- | --- | --- | --- | --- | --- |
| fp8, seqs 12, conc 12 | 169.4 s | 8.1 s | 7.44 | 63 | 0 |
| fp8, seqs 16, conc 16 | **172.4 s** | 8.2 s | 7.29 | 63 | 0 |

Run `7072fa33-20261205-green-1gar` (08:21:00 -> 08:23:53 UTC, 173 s window). 21 chapters at 16 slots
is 1.31 waves, and the engine log shows the queue is already drained: 11 requests running at peak
with 16.4 % KV use and zero waiting. What is left is generation, not scheduling, so four more slots
buy nothing — 169.4 against 172.4 s sits inside the run-to-run spread of the same config (the
seqs-12 arm's own wall was 171.0 s). Every chapter answered in exactly 3 block calls with 0
fallback lines.

Engine start reached `/health` 200 at 153 s from `docker run`, matching the earlier 160 s.

Gate: `lint:parity` 21 chapters OK, 0 hard errors, Cyrillic 0.97-1.00, the same
`untranslated-line@1` warning class in 6 chapters (4, 7, 15, 17, 18, 21). Frontmatter-stripped audit
against `chapters/normalized`: 0 parity failures, 0 metadata leaks, 0 foreign-script characters,
median length ratio 1.003. Its 21 `empty-line` flags are the trailing newline element (chapter 1 is
34 source lines against 33 RU lines, blank indices 1-31 identical), not a structural difference.

`--max-num-seqs` stops paying above 12 on this lane. The temporary `mt.local.json` for such a run
must drop every `vault://openrouter-loop/...` reference, not only `llm.tool`: a leftover `llm.use`
makes each call fail in ~0.03 s with `unknown entry "openrouter-loop"` under `MT_VAULT=vault.scratch.json`,
which reads like a server fault.

## `MT_TRANSLATE_TERMS=on` costs 10.7 % and fails the parity gate (2026-12-05)

Same container and flags as the seqs-12 arm, one change: `MT_TRANSLATE_TERMS=on`, pipeline
concurrency 12, block 6, cache off, temp 0, reasoning off. The switch is off when the variable is
unset: `resolveTranslateBodyConfig` returns `terms: undefined` (`options ?? env ?? settings`), which
the stage logs as `terms=off`, so every book arm in this document ran terms off.

| arm | chapters stage | per chapter | calls | fallbackLines | gate |
| --- | --- | --- | --- | --- | --- |
| fp8, seqs 12, terms off | 168.6 s | 8.0 s | 63 | 0 | 21/21 OK |
| fp8, seqs 12, terms on | **186.7 s** | **8.9 s** | 63 | 0 | **FAIL: 7 line-count** |

Runs `7072fa33-20261205-violet-rfkm` (terms off) and `7072fa33-20261205-teal-56cd` (terms on). The
terms block costs 10.7 % of the book, not the 24-40 % output share measured on long chapters: every
chapter pinned 0 glossary terms, so the report is short, and 12 slots hide the extra tokens.

The gate fails for a structural reason, not a translation one. The outputs step writes the reported
terms as YAML frontmatter into `chapters/ru/<n>.md` (`--- / terms: - ru: … / ---`), and
`lint:parity` counts those lines against `chapters/prepared`: chapters 3, 4, 6, 8, 12, 13 and 17
report 46/34/36/46/38/40/36 RU lines against 33/27/29/33/31/33/29. Restoring the terms-off tree
returns `OK: 21 chapter(s)`. Terms therefore stay off for gate integrity, not only for tokens;
the parity fix is row T59.

## Qingqiu-MT-9B loses 23 % of one chapter and 2.1x on speed (2026-12-05)

Queue item 3: compare `WPS-Qingqiu/Qingqiu-MT-9B` against the served gemma-4-12B on the same book.
The checkpoint is a dense 9B, `Qingqiu-MT-9B.Q4_K_M.gguf` (5 629 109 536 B, sha verified by its own
fetcher), served by `llama-server -np 6 -c 24576 -fa on -t 8 --cache-ram 0 --alias qingqiu-mt-9b
--jinja`. Sample flags identical to the gemma seqs-12 arm: block 6, cache off, temp 0,
`MT_LLM_REASONING_EFFORT=none`, full 21 chapters, `MT_TRANSLATE_CONCURRENCY=6`.

| arm | chapters stage | per chapter | chapters/min | calls | fallbackLines | parity | median ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gemma-4-12B fp8, seqs 12, conc 12 | **169.4 s** | **8.1 s** | **7.44** | **63** | **0** | 21/21 | 1.003 |
| Qingqiu-MT-9B Q4_K_M, `-np 6`, conc 6 | 359.0 s | 17.1 s | 3.51 | 152 | 68 (12 chapters) | 21/21 | 1.018 |

Run `7072fa33-20261205-violet-lpco`, backup `runs/Q-qingqiu`. Single-stream decode 47.7 tok/s
(34 tokens, 691 ms) against the gemma vLLM lane's 133-139 aggregate, so part of the gap is the 9B
Q4 on llama.cpp; the block protocol is the larger half. Qingqiu fails the `<id>N</id>` block reply
on 12 of 21 chapters (chapter 6 alone: 17 calls, 12 fallback lines), which is why 152 calls replace
63 and the stage runs 2.1x longer.

The decisive defect is silent content loss, and line parity cannot see it. Chapter 8 reports 16/16
lines with `fallbackLines=0`, yet its two longest paragraphs — the detective's account of the
Anselm and of the declined inspections (433 and 350 chars) — come back as their opening question
only (`— А «Ансельм»?`, `— Кто их отклонил?`). Chapter 8 is 3 145 chars against 4 082 in the
source (ratio 0.77); every other chapter sits at 0.96-1.06 and the whole-book median hides it.
gemma on the same source keeps 4 227 chars and both paragraph bodies. The only tell is the
per-chapter length ratio, and 0.77 is what an omission looks like.

Where qingqiu does translate, quality is comparable: in chapter 2 both arms render "alarm" and
"biscuit tin" correctly, gemma slightly closer (`Сигнализация`, `банка из-под печенья`). It is
not adopted: gemma stays the translator, and a length-ratio gate per chapter is row T61.

`reasoning_effort: none` is required here too and the GGUF template honours it: without it the reply
is `content: ""` with 34 think tokens and `finish_reason: stop`, which reads as an empty answer
rather than thinking. A single-stream probe of 20-34 tokens at temp 0 answers in ~0.7 s.

The lane was stopped for the window and restored: `LANE OK` from a real completion and
13 734 / 13 702 MiB per card afterwards.

## Block mode drops whole sentences; the parity gate cannot see it (2026-12-05)

Same container and flags as the seqs-12 arm (`block=6`, conc 12, cache off, temp 0, reasoning
off). The book re-measured at **169 s / 8.0 s per chapter, 63 block calls, 0 fallback lines,
`lint:parity` 21/21 OK**; the run wrote 21 chapters between 10:40:18 and 10:43:07 UTC.

With `MT_TRANSLATE_DEBUG=1` every block prompt, raw reply and parsed candidate pair lands under
`/tmp/mt-translate-debug/<chapter>/`. Pairing the 310 candidates by source line and comparing
length finds **2 real sentence omissions in 310 block entries (0.65 %)**:

| chapter | source | what the reply kept |
| --- | --- | --- |
| 12, line 1 | 253 chars, 2 sentences | 112 chars — drops "The fog had come in thick off the water, and the sodium lamps made soft yellow coins of themselves in the air." |
| 18, line 3 | 270 chars, 3 sentences | 132 chars — drops "Emeka turned the sign to Closed and pulled the blind down over the glass. The shop smelled of solder and cold coffee and varnish." |

Three facts pin the cause to block mode, not to the model or the weights:

- The dumped prompt carries the full source line (`sodium lamps` is in `001-block-prompt.txt`), so
  nothing upstream truncates it.
- The same chapter in per-line mode (`MT_TRANSLATE_BLOCK_LINES=1`, same lane, cache off) returns
  the sentence: "С воды пришел густой туман, и натриевые лампы отбрасывали в воздухе мягкие желтые
  круги."
- Two identical retries of the dumped block prompt at temp 0 reproduce the omission (117 and 129
  chars, no fog) — a retry is not a remedy, and the wording differs between them, so it is the
  prompt shape rather than sampling.

`lint:parity` stays green because it counts lines and blank positions; a line that loses a sentence
keeps its index, and chapter ratios only move 0.95 → 0.93. This is the same blind spot that let
Qingqiu lose 23 % of chapter 8, now reproduced on the adopted model, so the content-ratio gate is
not an optional quality nicety (machinum-pipeline row T61). The cheap remedy the data supports:
compare each block entry's length with its source line and re-ask that line in per-line mode, which
is measured to answer in full.

Lane restored after the window: `docker start vllm-coder`, 13 714 / 13 682 MiB per card, real
completion returns `LANE OK`.

## The content-loss gate fires on the book and costs one call (2026-12-05)

Row T61, same container and flags as the seqs-12 arm (fp8 TP2, block 6, conc 12, cache off, temp 0,
reasoning off, terms off): the translate stage now drops a block entry whose source line is at least
120 chars and whose reply keeps under 70 % of its characters, re-asks that line in per-line mode and
throws `ContentLossError` when the re-ask is still short.

| arm | chapters stage | per chapter | calls | fallbackLines | parity |
| --- | --- | --- | --- | --- | --- |
| fp8, seqs 12, no gate | 169.4 s | 8.1 s | 63 | 0 | 21/21 |
| **fp8, seqs 12, content gate** | **168 s** | **8.0 s** | **64** | **1** | **21/21** |

The gate fired once, on chapter 12 — the same chapter whose line 1 lost the fog sentence in the
10:40 run — and the per-line re-ask returned the whole line ("С воды пришел густой туман, и натриевые
лампы…" is in `chapters/ru/chapter12.md`). The book kept 3 calls per chapter except chapter 12's 4,
so detection plus repair costs 1 request against 63 for the book, and wall time does not move.

Gate: `lint:parity` 21 chapters OK, the same `untranslated-line@1` warning class in 6 chapters; the
audit against `chapters/normalized` reports 0 parity failures, 0 metadata leaks, 0 foreign-script
characters and median length ratio 1.004 (its 21 `empty-line` flags are the trailing-blank artefact).

The threshold comes from the 310-entry scan: `len(source) >= 120 and ratio < 0.70` flags exactly the
true loss, where `ratio < 0.60` alone also flags 27-char `"I've been sleeping badly."` → «Я плохо
сплю». Regressions: `packages/tools/tests/chapter-stage-content-loss.test.ts` covers the recovered
entry, the unrecoverable `ContentLossError`, a 27-char source and a 0.77 ratio. Branch `feat/t61`,
commit `1a6e280a`.

## Block 4 beats block 6 by 1.39x; bigger blocks are slower on this lane too (2026-12-05)

Same container and flags as the seqs-12 arm (fp8 TP2, cache off, temp 0, reasoning off, terms off,
pipeline concurrency 12), one change: `MT_TRANSLATE_BLOCK_LINES`. Full 21-chapter book each run.

| arm | chapters stage | per chapter | chapters/min | calls | fallbackLines | parity |
| --- | --- | --- | --- | --- | --- | --- |
| block 8, gate off (run `blue-0007`) | 208.7 s | 9.9 s | 6.03 | 42 | 0 | - |
| block 6, seqs 12 (2026-12-05, with gate) | 169.4 s | 8.1 s | 7.44 | 63 | 0 | 21/21 |
| **block 4, gate on (run `amber-3l3s`)** | **121.9 s** | **5.8 s** | **10.3** | **86** | **2** | **21/21** |

Four calls per chapter instead of three buys 1.39x: 12 slots stay saturated with short blocks, and
per-request generation time grows faster than the call count falls. Block 8 is the same defect in the
other direction, 1.23x slower than block 6, so the llama.cpp finding (block 16 = 144 s against block
6 = 56 s) reproduces on vLLM with a smaller penalty. Block 6 was never the optimum; it was the last
one measured.

The two `fallbackLines` are the content-loss gate working, not a parser failure: chapters 12 and 18
each asked 5 calls instead of 4, and the per-line re-ask returned the full line (chapter 12's line 3
is 230 chars against 253 in the source, fog sentence present). Gate on 121.9 s against gate off
125.3 s is run-to-run noise; detection plus repair costs 2 requests for the book.

Gate: `lint:parity` 21 chapters OK, 0 hard errors, Cyrillic 0.98-0.99, the same
`untranslated-line@1` warning class in 6 chapters; frontmatter-stripped audit against
`chapters/normalized` reports 0 parity failures, 0 metadata leaks, 0 foreign-script characters and
per-chapter length ratios 0.974-1.054 (no omission-shaped outlier).

**`mt` runs `packages/tools/dist`, and a stale dist silently ran a gate-less book.** The block-4
gate-off arm above was not planned: `dist` was built at 11:31 UTC, T61 merged at 13:06 UTC, so the
13:47 UTC run executed the pre-T61 parser. It reported parity 21/21 while chapter 12's line 3 came
back at 134 chars for a 253-char source — the exact omission the gate exists to catch, invisible to
the parity linter. `pnpm --filter @mt/tools build` (rc 0, `ContentLossError` in the emitted
`normalization/translation-stage/lines.js`) then made the second arm above measure the real
pipeline. Rebuild after every tools merge before quoting a book number, and check the emitted file
for the symbol the change introduced.

## The lane switch on the box (T68)

One engine owns the cards. `vllm-coder` holds ~14 GiB per card on :5013 and the gemma server needs
both cards, so the translation lane is taken and released by one script, never by hand:

```bash
~/BIN/translate-lane.sh status      # :7870, :5013, containers, per-card VRAM
~/BIN/translate-lane.sh warm        # free ollama, stop vllm-coder, gemma on :7870, warm completion
~/BIN/translate-lane.sh stop        # remove gemma, restore vllm-coder, completion + 13.5 GiB check
```

`stop` is the load-bearing half: it is idempotent, waits 30 s for a killed warm's lock and then
restores anyway, and it fails non-zero when the coder lane does not answer a real completion at
`>= 13500 MiB` per card. It unloads resident ollama models before the restart, because vLLM budgets
a fraction of *free* memory: measured 2026-12-07, two ollama tags holding 10.2 GB made
`vllm-coder` exit (1) with `Engine core initialization failed` at `gpu_memory_utilization 0.92`,
and nothing restarted it (`restart: "no"`). `warm` records that it stopped the coder lane, so a `stop` after a crash
knows what to bring back. The script is `scripts/lane/translate-lane.sh`; `install` copies it into
`~/BIN`, and `TRANSLATE_LANE_DRY_RUN=1` prints the plan without touching docker.

Measured on the same heretic tag and the same knobs, whole 21-chapter chapters stage:

| lane | wall | calls | fallbacks | audit |
| --- | --- | --- | --- | --- |
| ollama, `NUM_PARALLEL=5` (T577 `t577a2`) | 1 103 245 ms | 85 | 1 | 21/21, 0 leaks |
| `llama-server -np 5 -c 61440 -fa on --jinja` (T67 `t67llama`) | 385 936 ms | 85 | 1 | 21/21, 0 leaks |

That is -65.0 % on the stage with identical work, so the engine is the only variable. The book runs
with `MT_OLLAMA_URL=http://127.0.0.1:7870/v1`, `MT_OLLAMA_MODEL=gemma-heretic`,
`MT_LLM_REASONING_EFFORT=none`, block 4, conc 3, cache off, temp 0.

## Reopen triggers

- A 4-bit (AWQ) gemma-4-12B checkpoint exists -> the vLLM TP2 arm becomes testable. bf16 refuses:
  the weights leave no KV room for a chapter-shaped batch (see the 2026-12-05 section). **Closed the
  same day by fp8 weights + fp8 KV**, which boots at 32k and beats the `-np 8` book arm by 1.33x;
  a real AWQ 4-bit checkpoint would still free another ~3 GiB per card, so re-measure it if one appears.
- A second card frees up, or chapters are batched past 5 -> re-tune `-np` and `-c`.
- Qingqiu-MT-9B measured and not adopted: 2.1x slower, 68 fallback lines, 23 % of chapter 8 lost
  while line parity stayed green. Reopen only with a block-protocol fix and a per-chapter
  length-ratio gate (row T61).
- `--max-num-seqs` 12 on the fp8 lane is measured: 169.4 s against 189.7 s at eight, so the extra
  slots pay 1.12x (section above). Sixteen slots is measured too and buys nothing (172.4 s), because
  21 chapters at 16 slots is 1.31 waves and the queue is already empty; 12 is the ceiling for this
  book shape.
- **Block size below 6 is the open lever.** Block 4 measured 121.9 s against block 6's 169.4 s at the
  same seqs/conc 12 (section above), so the optimum sits under 6. Next: bracket block 3 and block 2,
  then adopt the winner in the sample's tracked `translate.body.blockLines` only if the gate and the
  audit stay green at that size.
- A parallel corpus of >=50k pairs exists -> the translator becomes trainable and this decision reopens.

## The exact-count constraint (T604, 2026-12-13)

T601 measured an exact-count GBNF on the summarize stage: `item_count` 18/18 against 12/18 free on
the same llama-server, no wall-time cost. The product talks to ollama, whose chat API has no grammar
field, so the constraint needs a route. Both routes cost **three files** in `machinum-pipeline`;
they differ in what they need from the box.

| route | server | downtime | unmeasured premise |
| --- | --- | --- | --- |
| 1 per-request `grammar` | llama-server container beside the misc tags | yes: a 4B server **OOMs beside `vllm-coder`** | none |
| 2 `response_format` JSON schema | none (ollama) | none | ollama `/v1` honours schema `minItems`/`maxItems` |

Route 1 touches `LlmRequest.grammar` (`llm-client.ts`), `buildParams` (`llm-sdk-transports.ts`) and
the summary tool, which builds the GBNF from `count`. Route 2 touches the same two transport files
and the summary parser, which renders the `- ` bullets back from the JSON array.

Route 1's VRAM cost is measured, not assumed: with the lane resident at 14 326 / 14 294 MiB of
16 380, the 4B Q4_K_S server splits its weights but cannot allocate a 112 MiB compute buffer
(`cudaMalloc failed: out of memory`), so the stage would cost a stop and restore of the coder lane on
every run. Route 2 keeps the reply's outward shape — the `- ` bullet block — so `book-outputs.ts`,
the translation prompt slot and the SFT gates (`protocols.py` `item_count`, `evaluate.py`) keep
their input contract.

**What the constraint costs on content.** On the saved T601 replies, 6 of 18 cases over-produced and
the constraint dropped 22 notes; all 22 carry content words the kept notes do not, and in the two
largest tails the dropped notes are the chapter's resolution (`sum-hold-ch16-c` loses "Cormac is
dead"). Exact count is bought by truncating the ending on the longest chapters.

**Route 2's premise holds, measured (2026-12-13, 10:50-10:56).** One window: lane stopped
(`vllm-coder` exited, cards 1 138 / 246 MiB), ollama unloaded, `machinum:4b-w10-counts` warmed in one
request (200 in 2.5 s). `out/ruler/t604-schema-probe.py` sent the holdout prompt with the full OpenAI
shape `{"type": "json_schema", "json_schema": {"name": "notes", "strict": true, "schema": …}}` where
`schema` is `{"notes": array of string, minItems = maxItems = N}`:

```
sum-hold-ch16-c N=15 control: status=200 bullets=17
sum-hold-ch16-c N=15 schema:  status=200 json_items=15
sum-hold-ch16-b N=10 control: status=200 bullets=11
sum-hold-ch16-b N=10 schema:  status=200 json_items=10
sum-hold-ch04-a N=6  schema:  status=200 json_items=6
```

Count is exact on all three, the shape is accepted, and the arm answers in 4-7 s. Unlike the prefix
cut, the schema arm **rewrites to fit instead of truncating**: on `sum-hold-ch16-c` the last three
free notes stay 0.67 / 0.62 / 0.80 covered, because the model packs the resolution into the final
element — "Cormac was dead and the reel was gone", "decided to finish whatever was left together".

**The cap is met by fusing notes, so the renderer needs a shape guard.** That same final element of
`sum-hold-ch16-c` carries 14 facts behind a `.,` separator in 965 characters
(`out/ruler/t604-schema-coverage.py`). One element rendered as one bullet is a 965-char bullet: the
`item_count` gate reads 15/15 while the product sees 4 real notes and a paragraph. At N=10 on
`sum-hold-ch16-b` the arm instead dropped the free reply's closing beat (coverage 0.13), so the
constraint still does not guarantee the ending — it guarantees the count.

Decision: **route 2**, for the three files it touches and the zero downtime it costs; route 1 cannot
co-exist with the resident lane at all. Carry two guards in the `machinum-pipeline` change: reject (or
split) an element containing `.,`, and cap element length, so 15/15 cannot hide 4 notes and a
paragraph. Reversible if the summarize stage ever gets a card of its own.


