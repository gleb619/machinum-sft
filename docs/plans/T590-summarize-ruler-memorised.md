# T590 — the summarize ruler is scored on text the model trained on six times

## Keywords

item_count, summarize, ruler contamination, training rows, data/slices/w7, out/weekend/W4/cases/summarize.jsonl, T587, T589

## Goal

`out/weekend/W4/cases/summarize.jsonl` holds six cases, and all six prompts are **exact rows of every
summary training slice**: `data/slices/w7/*/summaries.jsonl` carries 126 rows over 21 distinct windows
(6 repeats each), and **36 of those 126 rows reproduce the six ruler prompts verbatim**. So `item_count`
4/6–6/6 grades recall of a prompt and reference seen six times, not instruction-following. The 21-window
corpus also carries exactly one N (`exactly 10`), so no arm has ever been asked for any other count.

## Time

Planned: 1h15m

## Steps

1. Inventory the prose: the 21 windows are chapter text of book2 (source copy at
   `machinum-pipeline/samples/sample2-practical/chapters/prepared`). Compute, per chapter, the covered
   and uncovered character ranges, and list passages of 4,000–6,000 chars that lie **outside** every
   window (none of the 21 windows may be used).
2. Build >= 20 held-out cases from those uncovered passages, with N varied over {6, 10, 15}, each
   carrying `expected_lines = N` (the count gate reads that field) and a prompt that states `exactly N`.
   Only `item_count` is graded here; a reference is not required.
3. Store the set under `docs/eval/` with the build script beside `scripts/`, and assert per case that
   the passage has no 200-char overlap with any of the 21 training windows.
4. Re-grade the recorded arms on the new set — this needs one probe per arm — and state the item_count
   per arm beside the old 6-case number, so the memorisation gap is visible as a number.

## Done when

`>= 20` summarize cases exist under `docs/eval/` whose passages provably do not overlap the 21 training
windows, `exactly N` appears with at least three values of N, a `msft eval` run reports `item_count`
per arm for at least two arms, and the entry states the deltas against the 6-case numbers (v8 6/6,
w9-tf92 4/6). If a held-out arm falls to <= 2/6, the 6-case ruler is retired and no summarize arm is
queued until the wider set is the ruler.

## Rules

0 GPU for steps 1–3; step 4 is the only endpoint work and it must stop nothing — the four arms are
ollama tags, so `docker exec ollama ollama ps` must be empty of a bench load before and after.
Never invent prose. Never grade on a training row.

## Result

Audit only, 0 GPU, no case file built — **the premise is refuted: book2 holds no uncovered prose.**

- `.venv/bin/python` over `data/slices/w7/v7/summaries.jsonl`: 126 rows, **21 distinct windows**,
  6 repeats each, one N (`{10: 126}`); **36 rows are byte-identical** to the six ruler user turns,
  not merely the same context.
- The 21 windows are **chapters 1–21 verbatim**: every window appears in its
  `chapters/prepared/chapterN.md` (21/21 `in_file True`), covering 92,314 chars against 92,314
  chars of prepared prose → **uncovered prose in book2: 0 chars**, so step 1 can list no passage.
- `data/v2/book1-parallel-v2.jsonl` is the only other English prose: 45,309 user chars over 138
  rows, but **55 distinct lines / 9,161 distinct chars** — at most two 4–6k passages, and a second
  book rather than chapter-shape prose.
- So no >= 20-case held-out ruler can be built from any corpus on disk. Nothing was graded on it;
  the 6-case numbers stand as v8 6/6 and w9-tf92 4/6 (T587), which is why the spread was noise.
- Filed **T592** for the achievable fix: hold out chapters 4, 8, 12, 16, 19, 21 from every slice,
  then grade `item_count` at N in {6, 10, 15}. `data.exclude_cases` cannot do it — it keys on the
  whole user turn, so a different-N case over the same prose still trains at N=10.

T590 closes `Done` with the refutation; T589 stays `Blocked By: T592`.

<!-- provenance: manual campaign 2026-12-08 -->
