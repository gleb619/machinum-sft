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

## What we deliberately did not do

- **Speculation on prose.** Measured tau 1.16 on Russian prose (vs 6.49 on code); a verify pass on a MoE
  reads the union of ~82 of 128 experts (~11.7 GB), so speculation is a 2.6x tax on prose. The coder lane
  keeps it; the translator has none.
- **A MoE translator.** No Qwen3.5 30B-A3B exists; dense Qwen3.6-27B (MERA 0.435) beats 35B-A3B (0.391)
  on Russian, and Qingqiu-MT-9B vs gemma-4-12B is 33.7 W / 34.1 L / -0.4 on its own card — a wash.
- **Fine-tuning the translator.** The parallel corpus is ~1,200 sentences (27 EN chapters, 5 with RU);
  an MT tune needs 50k-500k. The misc model remains trainable here; the translator stays a pretrained
  checkpoint.

## Reopen triggers

- vLLM serves `Gemma4UnifiedForConditionalGeneration` (confirmed in the local image's model registry);
  the test is blocked only on the HF weights, which are a 10 GB **incomplete** blob on the box. Download
  the full checkpoint and compare TP2 against llama.cpp `-np 5` on identical prompts.
- A second card frees up, or chapters are batched past 5 -> re-tune `-np` and `-c`.
- A parallel corpus of >=50k pairs exists -> the translator becomes trainable and this decision reopens.
