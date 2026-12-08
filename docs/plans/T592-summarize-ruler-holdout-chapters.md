# T592 — hold out six chapters so the summarize ruler has prose the model never saw

## Keywords

summarize, item_count, ruler contamination, chapter holdout, data exclude, data/slices/w7,
configs/machinum-4b-w8-misc.yaml, msft data build, T590, T589

## Goal

T590 measured that neither corpus on disk holds uncovered prose: book2's 21 summary windows are
chapters 1–21 verbatim (92,314 of 92,314 prepared chars), and book1 carries 9,161 distinct chars.
`data.exclude_cases` drops a record only when the whole user turn matches a ruler case, so a case
asking a different N over the same chapter would still be graded on prose trained at N=10.

Deliverable: six chapters leave every training slice, and the summarize ruler is built from those
six with N varied over {6, 10, 15}.

## Time

Planned: 1h30m

## Steps

1. Give the dataset builder a context-level exclusion: drop every record whose `<context>` block
   carries a held-out chapter heading (`# Chapter N:`), whatever N the prompt asks for. Keep
   `data.exclude_cases` working unchanged.
2. Hold out chapters 4, 8, 12, 16, 19, 21 — 6 of 21, 28.6 % of the summarize prose, spread over
   the book so no single act of the plot is the whole ruler.
3. Rebuild into a new slice dir and prove it: `grep` the built `train.jsonl` for each held-out
   heading, expecting 0 rows per heading and 0 rows total.
4. Build 18 cases (6 chapters x N in {6, 10, 15}) at `docs/eval/summarize-holdout.jsonl`, each with
   `expected_lines = N` and a prompt saying `exactly N`; store the builder at
   `scripts/build-summarize-holdout.py`. Assert per case that no built train row shares a 200-char
   window with the case passage, and print that count.
5. Probe the incumbent arms over the new set (ollama tags, one request per case, `reasoning_effort:
   none`) and quote `item_count` per arm and per N beside the 6-case numbers (v8 6/6, w9-tf92 4/6).

## Done when

The rebuilt train set holds 0 rows carrying a held-out chapter heading, >= 18 cases exist at
`docs/eval/summarize-holdout.jsonl` with three values of N and a 0-overlap assertion that passes,
and one `msft eval` run reports `item_count` per arm for at least two arms beside the 6-case
numbers. If a held-out arm falls to <= 0.50, the six-case ruler is retired and no summarize arm is
queued until this set is the ruler.

## Rules

0 GPU for steps 1–4. Step 5 uses the ollama tags only: `docker exec ollama ollama ps` must show no
bench load after it, and the `vllm-coder` lane is not stopped. Never invent prose, never grade on a
training row.

<!-- provenance: refutation of T590, 2026-12-08 -->
