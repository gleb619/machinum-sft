# T616 — a script gate our evals actually read, then one paired 0xE3–0xED ban arm

## Keywords

script_flags, mixed_script_tokens, evaluate.GATES, TASK_GATES, CJK, U+FFFD, logit_bias,
llama-server, machinum:4b-w4-mixed, w9-heldout50, docs/material/notes/2026-12-13/ru-articles-1119024

## Goal

A CJK ideograph inside a Russian reply is a hard format failure, and **no eval gate reads scripts at
all**. Measured 2026-12-14 over 290 `out/**/*.jsonl` files: four reply files carry real mid-word
insertions, all four our own w4 arms on the 50-case `w9-heldout50` set — `machinum_4b-w4-mixed`
27 characters (`Надий的手指 коснулся кнопки`), `-w4-arm-b` 16 (`по敲门` shape), `-w4-arm-a` 9,
`-w4-union` 6 (`Он自我介绍 с карточкой`). Every file under `out/ruler/` (w7, w8, w10 replies) is
clean. So the defect class is ours, and the tool that would notice is blind to it:
`metrics.script_flags.mixed_script_tokens` increments only for a whitespace token whose letters span
two scripts, so `Надий的手指` counts but a standalone ideograph, U+FFFD or a control character scores
0; `cyrillic_ratio` rounds the rest away; and none of the seven `evaluate.GATES` reads any of the
four numbers.

Source: the Habr article distilled at
`docs/material/notes/2026-12-13/ru-articles-1119024-1126e7e7.md` — a request-side `logit_bias` ban on
every token whose UTF-8 start byte is 0xE3–0xED (U+3000–U+DFFF, ~66 394 of 248 044 ids, ~1 MB per
request) took that author's Qwen4 from 6/200 to 0/200 leaked answers at ~1 % decode cost. None of
those numbers are ours. This row does two things: makes script leakage a gate we cannot miss, and
measures the ban once on our own leaking arm instead of quoting his.

## Time

Planned: 2h30m

Stage 1 is offline (~1h, no GPU). Stage 2 is one weekday GPU window (13:00–14:00) or a weekend slot.

## Pre-registered stopping number

**Stage 1 (offline gate).** The new `script_purity` gate marks the four w4 reply files red and the
286 other files green (4/290, zero false positives on the ruler files), and deliberately-bad
synthetic rows fail it: a standalone ideograph, U+FFFD, and a `\x07` control character each red; a
clean Russian line green. Re-scoring the four w4 files with the patched `evaluate` must show
`schema_validity` drop by exactly the cases the scan names, and re-scoring a w8/w10 prediction file
must not move any gate.

**Stage 2 (paired arm).** Same 50 cases from `out/arena/w9-heldout50/cases.jsonl`, same flags
recorded in its `meta.json` (`temperature 0`, `seed 7`, `num_predict 4096`, system "Translate English
prose into Russian. Reply with the translation only."), one request at a time, through
`llama-server`:

- **PASS**: un-banned arm reproduces **≥1** of the four recorded leaks, banned arm reads **0**
  `script_purity` hits, and every other gate's pass count on the banned arm is **≥** the un-banned
  arm's. Decode median within 5 %.
- **REFUTE (still a result)**: the un-banned arm reproduces 0 leaks at the recorded flags. Then the
  ban is unmeasurable on this build and the row closes on Stage 1 only — do not tune temperature or
  swap tags to manufacture a leak.
- **Not measurable**: any w4 tag from `meta.json` is missing from `:7869/api/tags`. Close on Stage 1
  and say so; do not rebuild a w4 tag for this.

Read the affected lines, not just the counts: the article's own "fix" turned `鞋ную коробку` into
`** shoebox (коробку из-под ботинок)**`. A ban that pushes English in is not a pass.

## Steps

1. **Detector, additive.** `src/msft/metrics.py`: one function returning per-class counts —
   CJK ideographs, kana, hangul, CJK punctuation (U+3000–U+303F), fullwidth forms (U+FF00–U+FFEF),
   U+FFFD, C0/C1 control characters — plus the first hit with ~60 characters of context. Leave
   `script_flags`'s existing four keys untouched; arena sums them and their meaning must not shift.
2. **Gate.** Add `script_purity` to `evaluate.GATES` and to all five `TASK_GATES` tuples in
   `src/msft/protocols.py`; the check applies to every case (a reply is Russian text or it is not).
   Detail string names the class, the count and the context snippet. `not applicable` never.
3. **Prove it can fail.** `tests/test_evaluate.py`: the three synthetic bad rows above plus a clean
   row; and a fixture directory `tests/fixtures/script-leak/` holding a ~200-character excerpt of
   each of the four w4 files (`out/` is gitignored, so the fixture is the only durable copy).
   A test asserts all four excerpt files are red and that a w10 ruler reply excerpt is green.
4. **Scan and report.** Run the function over all `out/**/*.jsonl`, print `count path` then the
   context for the first hit per file; write the table into the row's report. Expected today:
   290 scanned, 4 with hits, 27/16/9/6 characters, none outside `out/arena/w9-heldout50/replies/`.
5. **Ban id list, from our tokenizer.** On the box, decode `tiktoken.model` out of the w4 GGUF and
   keep ids carrying a byte 0xE3–0xED. **Do not reuse the article's `[95726, 100683, 98035, 101671,
   176188]`** — that is his tokenizer. Verify ours by `/detokenize` on a random sample of 5 banned
   ids (each reply must contain a CJK character) and 5 allowed ids (none may). Record the count and
   the JSON payload size.
6. **Two arms.** Start `llama-server` on the leaking tag and run the 50 cases twice — without the
   ban, then with `{"logit_bias": [[id, false], …]}` — storing `case`/`prompt_logged`/`reply` rows
   so `msft eval` grades both files. The ollama route on `:7869` cannot carry this: `/api/chat` has
   no `logit_bias`, so this stage is the only place a llama.cpp server is required.
7. **Grade and restore.** `msft eval --predictions` on both arm files; read the four previously
   leaking lines side by side; restore the coder lane and prove it with a real completion plus
   per-card RSS.

## Done when

- `bash scripts/guard.sh` is `GUARD OK` on the commit, and `msft eval` on a saved prediction file
  prints a `script_purity` line with a judged-row count, not `not applicable`.
- The four fixture excerpts are red, the clean excerpt is green, and the 290-file scan table is in
  the report with the paths above.
- Either the paired result exists with its two `msft eval` tables (PASS or REFUTE), or the report
  says which precondition failed and why the pair was not run.
- `docs/model-tags.md` gains one line only if a tag was graded; the ban is recorded as a **format
  lever**, never as a quality improvement.

## Rules

One GPU job at a time; stop `vllm-coder` for the window and restore it before the report. No commit
from any experiment run. Do not weaken an existing gate or change `script_flags`'s four keys to make
this one green. A ban that cannot quote CJK is a product limitation, not a bug to work around.

## Graded 2026-12-14 17:25 — stage 1 landed; stage 2 is the GPU window

Landed as `feat(eval): script_purity — a CJK leak is a format failure`. Evidence, all reproduced by
the loop on the main tree, not taken from the child's report:

| file | `script_purity` | leaked cases | chars |
| --- | --- | --- | --- |
| `machinum_4b-w4-mixed` | 42/50 | 8 | 27 |
| `machinum_4b-w4-arm-b` | 45/50 | 5 | 16 |
| `machinum_4b-w4-arm-a` | 47/50 | 3 | 9 |
| `machinum_4b-w4-union` | 48/50 | 2 | 6 |
| `machinum_4b`, `machinum_4b-v3` | 50/50 | 0 | 0 |

- The scan (`scripts/scan-scripts.py`, and an independent loop script) reads **317** `*.jsonl`
  files under `out/`: 4 with hits, 58 characters total, none outside
  `out/arena/w9-heldout50/replies/` and none under `out/ruler/`. `290` in the goal above was the
  count at 11:00; the corpus grew during the day.
- The gate leaves every number it should leave alone: `w10-heldout50` and `w11-heldout50`
  `line_parity 44/50`, `terms_block 50/50`, `schema_validity 44/50`, `script_purity 50/50`; the
  summarize ruler `24/24` counts and `21/24` schema (w10), `23/24` and `20/24` (w11), with
  `script_purity 24/24`.
- The four w4 files score `schema_validity 0/50` because they predate `<terms>` and fail
  `terms_block` on all 50; with `terms_block` held out, schema drops 40 -> 33, 48 -> 43, 12 -> 11,
  30 -> 29, and each lost case is a leak case. That is the drop the goal asked for, measured on a
  gate set where it is visible.
- `tests/fixtures/script-leak/` holds four w4 excerpts and one clean w10 excerpt: red, red, red,
  red, green. `U+FFFD` reports as `replacement` and not as `fullwidth`; `\n`, `\r`, `\t` and the
  Latin brand names in the w10 replies stay clean.
- Suite `1004 passed, 4 skipped`, `ruff check .` clean.

Stage 2 (paired 0xE3–0xED `logit_bias` ban on the leaking tag through `llama-server`) is untouched:
it needs a GPU window. The row stays `In Progress`.

- 2026-12-22 10:05: still `In Progress`; the day's GPU job went to the w12-held train, so the
  paired ban arm is the next 13:00-14:00 window ask (50 cases x2 arms, ~7 min of decode plus the
  lane stop and restore).

## Stage 2 preflight, 2026-12-22 10:30 — offline, lane untouched

Ban list from our own GGUF (`out/ruler/t616-ban-ids.py` on the box, blob
`sha256-41c5ece5…0361`): `vocab=248320 banned=66394 json_bytes=459886`, tokens decoded with the
GPT-2 byte-unicode mapping plus `<0xNN>` byte-fallback tokens. Not the article's ids.

A CPU-only `llama-server` (`-ngl 0`, no `--gpus`, port 18099, health after 6 s) proved the rest:

- `/detokenize` [98621, 189163, 118504, 139819, 112769] → `设置込ま大明已满观测` (leak class);
  allowed sample [52382, 53895, 75296, 198865, 52185] → ` conex_HDR Fighters্কMutation` (clean).
- `reasoning_effort: "none"` returns `content` with no `reasoning_content`; without it the
  template emits `Thinking Process:` (the ollama `think: false` equivalent).
- `logit_bias` `{"9419": -100}` (token id of `Hello`, `/tokenize`) changed the deterministic
  reply for "Repeat exactly: Hello"; the list-of-pairs `[[9419, -100]]` and `[[9419, false]]`
  shapes changed it the same way. The round sends the OpenAI map shape.

`out/ruler/t616-ban-round.py` is the window: stop `vllm-coder`, serve the blob with `--gpus all
-ngl 99 -c 8192 --jinja` on port 18099, verify the five-plus-five `/detokenize` sample, run the
50 cases unbanned then banned (temperature 0, seed 7, max_tokens 4096, `reasoning_effort none`,
one row per case, abort at 3 consecutive errors), `msft eval --execute` both files, remove the
container and restore the lane with a real completion in `finally`.

```bash
.venv/bin/python -I out/ruler/t616-ban-round.py --execute
```

Box left as found after the preflight (`t616-probe` removed, `vllm-coder` never stopped).

Stub proof of the round script (`out/ruler/t616-round-offline.py`, 2026-12-22 11:11):
`run_arm` against a local stub on :18099 wrote rows with 0, 1, 2, 3 and 4 lines on disk before
each call (5/5 rows), aborted at 3 of 5 on consecutive 500s, asked nothing past the deadline,
sent `temperature 0`, `seed 7`, `max_tokens 4096`, `reasoning_effort none` and the logit_bias
map in the banned arm, and omitted `logit_bias` in the unbanned arm. The w4-mixed blob is
516 778 592 B (the 0.8B w4 arm, not a 4B); `/var2` shows 223 GB free.

Window bound (`out/ruler/t616-ban-round.py --deadline-hhmm`, default `13:50`, 2026-12-22 12:32):
both arms stop starting new cases at that local cut-off, so the container removal and the lane
restore stay inside the 13:00-14:00 window. A cut-off already past exits before any ssh. Re-proved
offline: 5/5 rows with `lines_at_call [0,1,2,3,4]`, 3-of-5 consecutive-error abort, past deadline
asks nothing. Box re-checked at 12:22: ban list `66394/248320` (459 886 B), blob 516 778 592 B,
`llama.cpp:server-cuda` present, `:18099` free, `vllm-coder` `Up (healthy)`, GPU line with
`pending 0 running 0`.


<!-- provenance: measured 2026-12-14 over 290 out/**/*.jsonl files and src/msft/{metrics,evaluate,protocols}.py; source note docs/material/notes/2026-12-13/ru-articles-1119024-1126e7e7.md -->
