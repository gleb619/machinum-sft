# memory.md — caveats and their fixes, as of 2026-11-08

This is the short, load-bearing list. `docs/handoff.md` explains the workflow; this file is
what to check before you believe anything. Each entry is a fact that cost real time once.

## Container and image

**The container's writable layer is disposable.** `docker compose up -d` after any compose edit
recreates the container and silently reverts everything installed inside it. On 2026-11-08 this
cost two runs: `transformers` went back to 4.57.6 and `/opt/llama.cpp` vanished, so the 4B job
died on import and quantize died on a missing binary.
→ Anything a run needs belongs in `deploy/remote/Dockerfile`. After a recreate, assert:
```
docker exec msft-worker python -c "import transformers;print(transformers.__version__)"   # >= 5.2
docker exec msft-worker ls /opt/llama.cpp/build/bin/llama-quantize
```

**Qwen3.5 needs `transformers >= 5.2.0`.** Unsloth raises
`ImportError: Your transformers version of X does not support Qwen3.5`. The image pins it and
asserts the version at build time.

**`pip` does not exist in a uv venv.** The entrypoint installs the mounted package with
`uv pip install --python /opt/venv/bin/python --no-deps -e /workspace`. Using `pip` there fails
with `command not found` and the container looks healthy while `msft` is missing.

**The repo is bind-mounted, not copied.** Editing on the laptop + `git pull` on the box changes
the code the container runs, but the worker process imported `msft` at start — restart the
container (`docker compose restart worker`) after changing worker code.

**One job at a time is a feature.** Two 4B trainings on a 16 GB card is an OOM. The queue
serialises; do not "parallelise" by queueing two trains.

**`msft remote sync` never chooses its own destination.** The destination is always
`<repo_dir>/data/<path relative to data/>/`, sources outside `data/` are refused, and `--remote`
is gone: code reaches the box by `git pull`, never rsync.

## Models and downloads

**HF drops shards on this link and `from_pretrained` does not always resume.** The 4B fell from
5.8 GB back to 4.2 GB mid-download. Use the detached `snapshot_download(..., resume_download=True)`
loop in `docs/handoff.md` §5 and verify with `ls …/incomplete` (must be empty).

**Expected sizes:** 0.8B 1.7 GB, 4B 9.4 GB, Gemma 4 12B ~23 GB. At 2–5 MB/s the 12B is an hour
of babysitting, not a background step.

**Both target families are ungated** (`gated=False`), so no HF token is required.

**Do not run QLoRA on Qwen3.5.** Unsloth documents 10 GB for bf16 LoRA at 4B and discourages
QLoRA there. Plain LoRA only, never DoRA — DoRA adapters are not GGUF-convertible.

## Training

**A CPU run is never legitimate here.** The generated script now refuses when CUDA is missing
or when the model lands on `cpu`, prints the device and its VRAM, and the worker prints a GPU
line at start and in `status`. Real VRAM: 0.8B ≈ 2 GB, 4B ≈ 13.4 GB.

**Timings are dominated by loading and tokenising, not by the steps.** A 4B run over 49 pairs
takes 166 s, of which ~80 s is training. Tokenising ran at ~3.3 examples/s (CPU, `num_proc=8`) —
that is the CPU load to expect, not a fallback.

**49 paragraph pairs cannot teach a protocol.** The 0.8B and 4B adapters both reproduced the
base model's habits rather than the `mt` format. Mine `MT_TRANSLATE_PROMPT_LOG` and `.mt`
checkpoints for protocol-faithful triples before drawing conclusions about a model size.

## Merge and quantize

**`save_pretrained_merged` writes a tokenizer config that breaks the GGUF converter.** It emits
`tokenizer_class: Qwen3_5Tokenizer` (a class transformers cannot import) and can emit
`extra_special_tokens` as a list where newer transformers wants a mapping. `merge.py` now
normalises the class to the one that actually loaded, converts a list to an indexed mapping, and
fails the merge if `AutoTokenizer.from_pretrained(merged_dir)` does not load.
→ If it still fails, copy the base model's `tokenizer.json` / `tokenizer_config.json` /
`vocab.json` / `merges.txt` over the merged directory and re-run quantize.

**`out/merged` used to be shared by every config.** Quantizing after a 0.8B run under the 4B
config produced a 516 MB file named `model-4b.gguf` — a wrong artifact with a right name and
`rc=0`. The merged directory is now `out/merged-<config name>`.
→ Sanity check every GGUF by size: Q4_K_S is ~30 % of f16, and a 4B Q4 file is ~2.5 GB, never
~500 MB.

**`msft adapters merge` used to need an idle GPU for a tensor-only job.** The generated script
loaded the base model for a forward probe, so a merge beside the resident coder lane exited 1 with
a CUDA fragmentation note (rc 2 in 8.2 s) after the arithmetic had already succeeded. `--no-probe`
skips the probe, keeps self-check 2 (the exact-delta check on CPU tensors) and records
`"probe": false` in `merge_meta.json`; `run` then refuses a log that carries self-checks 1/3, or
meta that disagrees with the requested mode.
→ Use `--no-probe` when the lane has to stay up; grade the merged adapter on the cards before
serving it.

**llama.cpp must exist at `LLAMA_CPP_DIR`.** Compose sets `LLAMA_CPP_DIR=/opt/llama.cpp`; the
image builds `llama-quantize` and installs `requirements-convert_hf_to_gguf.txt`. Building it
inside a running container is a temporary fix that the next recreate undoes.

## Serving with ollama

**`think: false` does nothing on the OpenAI-compatible endpoint.** Ollama's `/api/chat` honours
it; `/v1/chat/completions` does not, and a thinking model (Qwen3.5/3.8, Gemma 4) then returns
`content: ""` with the whole budget spent in `reasoning`. Through `mt` that surfaces as
`LineParityError: Cyrillic ratio 0.00` after three 30-second retries, with nothing pointing at the
cause. Send `reasoning_effort: "none"` instead:
```
curl -s localhost:7869/v1/chat/completions -d '{"model":"machinum:4b","reasoning_effort":"none", …}'
MT_LLM_REASONING_EFFORT=none pnpm run runner:chapters      # mt ≥ 65b8fe5
```
Proving command: same payload with and without the field — without it `content` is empty and
`reasoning` starts with "Thinking Process:"; with it the translation comes back and costs ~28 s
per chapter on a 4B.

**`MT_OLLAMA_MODEL` outranks `MT_LLM_MODEL`, and `MT_LLM_MODEL_<STAGE>` is not wired.** On the
ollama backend the model resolves input > tool > meta > settings (`llm.model`) > provider env
(`MT_OLLAMA_MODEL`) > preset defaults > `MT_LLM_MODEL`
(`packages/tools/src/core/llm-config.ts:342-350`), so a run exported with only
`MT_LLM_MODEL=<tag>` silently answers from the preset's `gemma4:latest`. Measured against the
built package:

```
$ node --input-type=module -e "import {resolveLlmConfig} from './dist/core/llm-config.js';
    import {OLLAMA_LLM,OLLAMA_DEFAULTS} from './dist/core/ollama-tool.js';
    console.log(resolveLlmConfig({env:{MT_LLM_MODEL:'machinum:4b'},
      tool:OLLAMA_LLM,defaults:OLLAMA_DEFAULTS}).model)"
bare MT_LLM_MODEL -> gemma4:latest preset-defaults
+MT_OLLAMA_MODEL  -> igorls/gemma-4-12B-it-heretic-GGUF:latest provider-env
```

The per-stage names in `docs/roadmap.md` (`MT_LLM_MODEL_SUMMARY|NER|PREPROCESS|TRANSLATE`) are
implemented in the sample's `pickFor()`, not on the product path: the settings layer reads flat
`llm.model` only (`llm-config.ts:135-142`). Routing two roles by stage needs the pipeline to give
each stage its own tool instance — see `docs/model-roles.md`.

**`mt` imports the built `@mt/tools`, not its source.** Editing `packages/tools/src/**` changes
nothing until `pnpm --filter @mt/tools build` runs; `tsc` writes `dist` even when the build exits
non-zero (the active-record refactor leaves type errors behind), so a failed build is not proof
that the change was not applied — check `grep reasoning_effort packages/tools/dist/core/llm-client.js`.

**`glossary.json` arrives with `ru: null` on every term.** It is a human step by design; without
the Russian forms `tagWithGlossary` has nothing to pin and names drift inside a page. Fill them
with `npx tsx scripts/fill-glossary-ru.ts` (character/place/item, idempotent, atomic), then check
the names of ships and brands by hand — the model renders a ship name as an adjective
(«Пеларгический» for Pelargic) unless the prompt says otherwise.

**A quantised multilingual model can emit the wrong script mid-word.** One line in 331 came back
as «палубный甲板 магазина». Nothing ratio-based catches it; run
`scripts/audit_translation.py` over the finished book, and keep the linter's `foreign-script`
rule (added in `ce31a9d`) as the retry trigger.

**A detached tmux pane has no foreground process group.** `docker exec -it` there stops dead in
state `T` on its first read (SIGTTIN), and `-t` with a redirected stdin is refused outright, so a
`--tmux` job looked "started" while running nothing: no log, no exit code, `logs --wait` blocked for
ever. Run `docker exec -i` with stdin from the null device, and stop the job by the pid it writes
into `.worker/tmux/<session>.pid` — C-c has no tty to forward to. The session also runs a small
script file uploaded with base64: quoting a command that already contains quotes turns `exec` into
literal text.

**Pasting a joined command into `sh -c '…'` is a second quoting round, and it fails quietly.** The
tmux script kept doing that for the job command, so `--arg '--prompt=a b'` closed the outer quote:
the container ran `--prompt=a`, got `b --execute` as `$0`, printed its dry-run plan and exited 0 —
`launch_tmux` reported `started` and the GPU slot was wasted. The arguments now follow the `-c`
string (`sh -c 'echo $$ > pid; exec "$@"' sh <args>`), which never re-tokenizes, and `_tmux_script`
re-parses its own rendering and refuses to launch when an argument does not survive it (T39).

**`repo_dir` in `configs/worker.local.yaml` is relative on purpose.** `cd WORKSPACE/machinum-sft`
resolves against whatever directory the ssh shell starts in, so every remote command died with "No
such file or directory" while the repo sat in the home directory. `remote_path()` anchors a
relative remote path at `$HOME`, which is also what rsync does with a relative destination.

**`completion_only_loss` trains the prompt too (measured 2026-11-09).** The generated script passes
`completion_only_loss=True` on a single `text` column, which TRL 1.15 rejects for a language-modeling
dataset, so the flag cannot be honoured — but the loss still ran over everything:

```
msft remote signal train --config configs/smoke-qwen3.5-0.8b.yaml --arg=--inspect-mask --execute
[msft] loss-mask: real_tokens=249 labeled=248 masked_leading=1 (expected prompt len 100)
[msft] loss-mask: VERDICT UNEXPECTED
```

One masked leading token against a 100-token prompt means the system prompt and the English source
are trained alongside the translation — every adapter so far was built this way. The report prints
for every run now, so this cannot regress silently. Loss magnitudes from those runs are therefore
not comparable with completion-only runs.

After the own-collator fix (same command, commit `e6398c7`):

```
[msft] loss-mask: real_tokens=180 labeled=73 masked_leading=107 (expected prompt len 107)
[msft] loss-mask: VERDICT COMPLETION-ONLY — only the assistant reply is trained
```

`masked_leading` equals the expected prompt length and the first labeled token is the Russian reply,
so the boundary is right. The 2 000-step 4B adapter was trained the old way; any comparison against
it is a comparison against a model that also learned to reproduce its own instructions.

**A stale `packages/core/dist` fabricates typecheck errors.** `@mt/tools` resolves `@mt/core`
through `dist/index.d.ts`, and the root `npx tsc --noEmit` does not build dependencies, so it
reported 0 errors while `tsc -p packages/tools/tsconfig.json` reported 57 — every one of them a
mismatch between the new source (`class Chapter`) and the old declaration file (`interface
Chapter`). It looked exactly like a half-finished refactor and cost an hour. Run
`npx pnpm --filter @mt/core build` before believing a type error in a cross-package boundary, and
use `pnpm typecheck` (which builds first) rather than a bare `tsc`.

**`MT_OLLAMA_URL` must include `/v1`.** It is an OpenAI base URL, not a host. Without the suffix
every call returns `404 page not found` from a server that answers `/api/tags` perfectly.

**Never hand-write a chat template.** The GGUF carries the tokenizer's own `chat_template`, and
`ollama` renders it. This repo shipped a hand-copied **Gemma `<|turn>`** template to a Qwen3.5
model; prompted in a format it never saw, it answered with `Thinking Process: 1. **Analyze the
Request:** …` instead of a translation. `scripts/ollama-export.sh` now omits TEMPLATE unless
`TEMPLATE_FILE=` is given.

**Qwen3.5 thinks by default (`enable_thinking: true`).** Even with the right template it
narrates reasoning unless the request sets `"think": false`. With that flag the same 2.6 GB file
returns `Ночь была холодной, и дом стоял в тишине.` and `msft eval` goes green (6 gates).
→ Any pipeline integration must send `think: false`; it is a request field, not a Modelfile
default.

**Push needs a namespace you own.** A bare name targets `library/` and is refused with
`you are not authorized to push to this namespace`.
```bash
docker exec ollama ollama cp machinum:4b <user>/machinum:4b
docker exec ollama ollama push <user>/machinum:4b
```
The account in use is `boris86496`. The ollama container publishes `11434` on host port
**7869**, and its CLI has no `--system`/`--raw` flags — use `/api/chat` over HTTP for anything
non-trivial.

**`OLLAMA_API_KEY` lives in the container environment.** Never `printenv` it into a log; use
`docker exec ollama printenv OLLAMA_API_KEY` only inside a command substitution that does not
echo it. It was exposed once today — rotate it if any output was kept.

## Worker

**`msft data` is not a command.** Job kinds map to actions: `data → data build`, `train`,
`merge`, `quantize`, `eval`. A missing mapping fails in 0.0 s with `rc=2`.

**`worker status` reads the queue; the heartbeat is written between jobs.** A long job shows
`state idle` while it is running, so read `running/` or the job log, not just the heartbeat.

**Jobs are plain JSON in the queue.** Editing `<dir>/inbox/<id>.json` before it is picked up is
a supported way to tweak a run; `worker reset` clears the queue and keeps the logs.

**Training configs live outside git and are pushed, not committed.** The container mounts the box's
checkout at `/workspace`, so a job's `--config` path must exist there — but `configs/*.local.yaml` is
git-ignored on purpose (host, private paths). `scripts/configs.sh put <file.yaml> [--name S]` installs a
config as `configs/<S>.local.yaml` after asserting it is ignored, and `scripts/configs.sh push S` copies it
to the box over the same `WorkerSpec` host that `msft remote` uses, verifying the remote byte count. Point
the job at `configs/<S>.local.yaml`, never at a tracked name.

## Guard and CI

**`scripts/guard.sh` is the merge gate** (`ruff` → `pytest` → `wrkflw validate` → `wrkflw run
--runtime emulation`). Never merge red. Exit codes: 0 ok, 1 a step failed, 2 usage/tooling,
3 dirty tree, 4 `--require-ci` without `wrkflw`.

**The emulated CI inherits the caller's shell** unless pinned: the guard puts `.venv/bin` first
on `PATH` so the workflow's `python`/`pip` are the project venv, and sets `PIP_TARGET` to a temp
dir so `pip install -e .` cannot overwrite the editable install (without it `import msft` breaks
and points at a deleted sandbox).

**`wrkflw` 0.8.0 ignores `.gitignore` `!` re-includes.** A `*.jsonl` rule plus
`!tests/fixtures/*.jsonl` silently removes tracked fixtures from the emulated checkout. The pair
was removed; keep it that way, or expect a red `ci-run` that is not your bug.

**`.gitignore` must not hide fixtures.** `*.pt` is ignored, `tests/fixtures/*` is tracked.

## Material loop

**`material add` takes a URL only on a host with a recipe.** `URL_SITES` is the allow-list
(`habr.com`, `github.com`, `huggingface.co`, `x.com`/`twitter.com`); anything else is
`no site recipe for host '…'` and exit 2, by design. A vendor blog is a `hint` row, not a fetch.

**`t.co` answers a script with a *page*, not a redirect.** Without a browser session the short
link returns `200` and no `Location` header: the target is only inside the body
(`<noscript><META …URL=…>` and `location.replace("https:\/\/…")`). `HEAD` returns the short link
itself, unchanged. `_resolve_short_link` therefore does a capped `GET` and parses the body —
`response.geturl()` alone resolves nothing (measured 2026-11-12).

**A tweet's links are not in its text.** X wraps long URLs over several lines and truncates them
with `…`, so the rendered text yields `https://` as a "link". They are read from the
`[data-testid="tweetText"] a` hrefs instead, and only when the tab is still on the same status —
the browser is shared and stateful.

**`distill` and `memorize` used to be day-scoped, so a backlog rotted.** On 2026-11-17 the state
DB held 24 items from 2026-11-12 at `status='packed'` with `distilled_at IS NULL`, and a plain
`msft material distill` planned `0 item(s)` while `memorize` posted nothing: both selected with
`State.items_for_date(today())`, which filters `raw_path LIKE '%/raw/<day>/%'`. Items from an
earlier day were therefore never revisited, and a `distill --date` that ran late wrote notes the
next day's `memorize` could not see. Fix: `State.items_pending()` selects every
`fetched`/`packed` row and orders today first then oldest raw day first; `State.items_distilled()`
selects every `distilled` row; `memorize` derives each item's page date from `_DATE_DIR_RE` on its
`raw_path`, so an old note keeps its own date instead of being renamed to today. An explicit
`--date` still scopes to that one day. Proof: `pytest -q tests/test_material.py -k cross_day`.

**An `error` item is never retried automatically; `retry` is the supported requeue.** `run` only
drains `status='new'`, and `add` is a no-op because the item row dedupes the URL, so a transient
fetch failure (a 502, the webbridge daemon restarting — three habr rows on 2026-11-17) stayed
dead until someone wrote `UPDATE items SET status='new'` by hand. Fix:
`msft material retry [URL ...]` flips exactly `status='error'` rows to `new`, clears `error`, and
touches nothing else; `--dry-run` names them without writing. It is deliberately not automatic: a
site that is down would burn a fetch every day. Proof: `pytest -q tests/test_material.py -k retry`.

## 2026-11-28 — the weekend campaign (new traps, all measured today)

**`msft train` needs `msft data build` first.** A train job signalled against a fresh config dies
in 5.8 s with `error: train dataset missing: /workspace/out/<name>/dataset/train.jsonl; run
`msft data build` first`. Signal `data` with the same `--config`, wait for its `done/<id>.json`,
then signal `train`. The W6 chain did exactly that (`w6-data` rc=0, 0.1 s).

**`msft remote deploy` rebuilds the image (~8 min) and is not a sync step.** It runs
`docker compose up -d --build worker`; today it ate 8 minutes while the GPU sat idle, and the
bind-mounted repo already had the code. For a config, `msft remote signal --config` pushes it
(S34 behaviour); for data, `msft remote sync --local data/<dir> --execute`. Deploy is for a
`Dockerfile`/compose change, not for a Python or config edit.

**A 4B misc run on 203 records is 17.6 min, not 4.** `w6-train2` (203 records, 3 epochs,
`grad_accum 8`, seq 4096) was 75 steps at ~14 s/step = **1057.6 s**. The catalog's `est_minutes`
3.0 is derived from the 49-pair/4-step run; any recipe over a bigger corpus needs its own
measurement, not the inherited number.

**`msft arena` runs by default; `--execute` must precede the subcommand.** `msft arena … --execute`
exits 2 (`unrecognized arguments`). Use `msft --execute arena …`, or omit it — the arena is not a
dry-run tool. W7 and W9 both hit this.

**The arena judge is exactly reproducible at seed 7 / temperature 0.** Three identical runs, 14
rows each: fidelity 14/14, fluency 14/14, per-case spread 0. Do not "stabilise" it with binary
labels — that would erase the only between-model difference (`harbor-3-lines` fluency 2 vs 3).

**No real summarize/NER prompt-reply pairs exist on disk.** The one summary run recorded
`fallbackUsed: true` after 63 attempts (the "summary" is the chapter text), and
`chapters/schema/*.entities.json` holds replies without prompts. Product-prompt triples have to be
exported by `scripts/export_protocol_triples.py` against a teacher (`machinum:4b`, think:false,
temperature 0); the result is 21+21 TL254 triples with `recordsIn=recordsOut` and no drops.

**The misc arm wins the protocol ruler; the union does not.** `machinum:4b-w6-misc` (4B trained on
summaries+NER+proofread+typofix) passes **24/24** applicable W4 gates and 10/10 of the held-out
half (v3/base: 8/10), and heldout-50 schema 39/50 vs 38/50 v3 and 35/50 base. The 0.8B
rank-2r union (`machinum:4b-w4-union`) fails the summarize chrF rule (48.81 vs mixed 50.26) and on
50 unseen windows drops judge fidelity to 1.18 vs 2.20 for `machinum:4b` — do not serve it.

**A summarize reply's note count is a gate, not a chrF detail.** `w6-misc` answered 19 dash
items on `w4-summarize-val-1` where the prompt says exactly 10 and the reference has 10, and
passed every gate: `summarize` was scored on `no_chatter` alone (T16). `item_count` now compares
the reply's list items against the record's `expected_lines` (the reference's non-empty line
count, written by `data slice --cases-per-protocol`). Proof: `pytest -q
tests/test_evaluate.py -k item_count`.

**Q3_K_M is 11.9 % smaller, not 25 %, and is not free.** `machinum:4b-v3-q3km` is 2,318,806,560 B
vs 2,631,771,680 B (Q4_K_S), +6.4 % tok/s, chrF 67.4 vs 70.7, one hard schema miss. Keep Q4_K_S.

**A stuck coding agent is a real GPU cost.** qwen wrote no file in 20 min (W4 plan) and again in
8 min (W6) on multi-step shell work; `at`'s watchdog killed the first only after 20 min. For
box-driving runs prefer codex, and check for a written file after ~5 min before waiting out the
watchdog.

**`at` refuses to start above load 20, and that is the shared host's load, not yours.** On
2026-11-29 09:53 a planner dispatch exited `refusing to start: system load 21.6 > 20.0
(AT_MAX_LOAD_PER_CPU)` while other projects' node/vitest runs held the 8-CPU host; six minutes
later the load was 7.44 and the same command started. Treat it as a safety guard: retry in-tick
(30 s between tries), never `AT_SAFETY=off` and never start work under `MSFT_ALLOW_CPU=1` to get
past it.

**`at loop` has no external supervisor and self-pauses.** The daemon died at 09:19 and nothing
fired for 2.5 h; after three idle ticks the keeper paused itself (T18). `pgrep -f 'at serve
--daemon'` and `at loop list` are the first checks on a quiet day; cron is not available to this
repo, so a dead daemon means a manual restart.

## 2026-12-01 — the pi corpus meets a 30B MoE on 32 GB (all measured)

**A 30B MoE QLoRA does train on 2x16 GB — at 16k, not at 8k.** Qwen3-Coder-30B-A3B bf16 (61 GB,
16 shards) 4-bit-QLoRA with r=16 over the 418-record pi corpus: 4-bit weights land at **7.55 GiB
per card**, activations fit in the rest, and a step costs **148 s at 16384** (75.76 s at 8192).
Measured VRAM: 13.6 / 13.5 GiB per card during the step, 11.5 / 11.4 GiB during the run once
Unsloth offloads gradients. The pre-flight estimator calling 22.9 GB "exceeds" is per-card logic;
the card count is what decides.

**8192 truncates 57 % of this corpus, and completion-only loss then trains on nothing.** At
`max_seq_length: 8192` the trainer printed `229 train row(s) are longer than max_seq_length=8192;
once truncated, completion-only loss cannot reach their target` — the prompt alone eats the
window, the mask covers zero target tokens, and those micro-batches contribute no gradient while
still costing 57 % of the wall time. At **16384 the same warning is absent: 0 of 418 rows
truncate**. Measure the truncation count in the log before believing a step budget:
`grep -c "longer than max_seq_length" <log>` must be 0.

**`lora_dropout != 0` breaks LoRA on a MoE.** qwen3_moe experts are 3D parameters, so PEFT wraps
them in `ParamWrapper`, which raises `lora.ParamWrapper does not work with lora_dropout != 0.`
at adapter creation — after the 2-minute weight load, so it looks like a late failure. Keep
`lora.dropout: 0.0` for any MoE base. The same class of failure hits `modules_to_save` on expert
modules; leave it empty.

**`du -sh` on a 61 GB model directory can read 57 G.** The waiter compared `stat -c%s` per file
against the HF API's published size (`mismatches=0`, 61 079 770 683 B) — trust that, not the
human-readable total, when deciding a model is complete.

**`hf download` stalls on this link; `curl -C -` does not.** The HF client (huggingface_hub 2.4,
Xet transfer) sat at `Fetching 28 files: 0%` with no socket writes for 20 minutes, twice, and my
restarts left eight processes queueing on file locks. Plain `curl` sustained 4-7 MB/s with
resume. `~/BIN/fetch-coder-30b.sh` (generated from the API's blob list) fetches per file with
`-C -`, 20 retries, and an exact-size check; `~/BIN/wait-fetch.sh` then verifies every file and
drops `.FETCH_DONE` or `.FETCH_FAILED`.

**A 400-row LoRA on a 30B is a measurable win on one task and a 27 % speed loss overall.**
Measured 2026-12-01 on the first real tune (r=16, 1 epoch, 100 steps, eval_loss 0.4621 -> 0.2115):

| arm (Q4_K_M, same flags, same box) | codegen | bug-fix | prose |
|---|---|---|---|
| base (ollama blob) | 291.6 | 175.0 | 103.4 |
| pi-coder-30b (this LoRA) | 213.0 | 132.3 | 90.0 |

The drop is **speculative decoding**, not the weights: DFlash draft acceptance fell to 0.39-0.57 on
prompts where the base accepts ~0.8, because the draft was fitted to the base distribution and the
fine-tune moved the target. Any fine-tune invalidates the speculator it ships with — either drop
`--spec-*` for the tuned arm (and accept ~110 tok/s autoregressive) or re-fit the draft.

Quality on four held-out tasks: both arms fix the `KeyError` and both write the SQL; on the
dedupe task the **base model failed** (returned the unchanged broken function) while the tuned arm
produced a correct first-seen-order implementation. The tuned arm is also more verbose, appending
a redundant duplicate block after a correct patch — a real cost for a patch-only workflow.

Verdict: not adopted. 400 rows is too little to beat a 30B's own priors, and the speed tax makes it
strictly worse today. The GGUF stays at `out/model-pi-coder-30b.gguf` (18 556 688 128 B, 4.86 BPW)
for the next round; the next attempt needs a bigger corpus or a task the base demonstrably fails.

## 2026-12-03 — agent-session efficiency (measured, not assumed)

- **`efficiency` is session-level: aggregate per session, never per record.** A 40-turn session
  becomes many SFT records, each carrying the whole session's spend; summing the blocks over
  records multiplied the same tokens by the turn count (2 976 370 "tokens" for a corpus whose
  108 sessions produced 292 514). `data build` keys the summary by `source` before `#`,
  which reproduces `at corpus build`'s own numbers.
- **The repeat gate drops few records and many tokens.** On the 401-session store: 3 773 tool
  calls, 360 byte-identical repeats (9.5 %), 67 sessions with a repeat, 101 sessions ending in
  `stopReason: error`. Gating `--max-repeat-ratio 0.2 --require-clean-end` removed 91 of 572
  trainable records (15.9 %) but 35 % of the measured output tokens — looping sessions are the
  expensive ones, so record count is the wrong way to size the saving.
- **Both implementations must agree before either is trusted.** agent-tier's export and msft's
  `data build` gate reported the same split on the same shard (46 `repeated_calls` +
  45 `unclean_session`); a mismatch is a definition bug, not two views of one fact.


## 2026-12-07 — an env-only arm on the sample is not an arm (all measured)

- **`mt.local.json` outranks every `MT_LLM_*` knob, and `llm.use` resolves even when the tool is
  ollama.** Three T67 launches died in 9 s at `Stage 'ollama/prepare'`: the sample's
  `llm.model.translate` still named the router tag and `llm.use` still held
  `vault://openrouter-loop/<model>`, so the prepare stage resolved a vault ref the local lane never
  needed. Patching `MT_LLM_TOOL=ollama` and `MT_LLM_MODEL=<alias>` alone changes nothing. For a
  local-lane arm, rewrite `llm.tool`, `llm.use` (empty), `llm.model` and every `llm.model.<stage>`
  in `mt.local.json`, then restore the file by sha.
- **A plaintext key in `~/.mt/vault.json` blocks every run, including a local one.** Point
  `MT_VAULT` at an empty scratch vault (`{"version":1,"entries":{}}`) for the arm; the error names
  the entry but the fix is the file it searched.
- **A probe script with no `trap` leaves the arm's config behind.** The 1-chapter probe patched
  `mt.json` (`llm.cache` false) and had no restore, so the next attempt backed up the patched file
  and "restored" it — the tracked sha drifted from `3ffd86c2…` without any diff being noticed. Every
  script that patches a tracked config keeps its own backup and a `trap … EXIT` restore, and grading
  compares the sha, not the file's look.

## 2026-12-12 — a slice the box does not have cannot train (measured)

- **`data/` is git-ignored, so a new slice reaches the box only by hand.** `msft remote signal data`
  answered `rc=0` and the job died in seconds: `error: data input not found:
  /workspace/data/slices/w10`. `scripts/configs.sh push` syncs the yaml, never the data. Pipe the
  directory (`tar czf - -C data/slices w10 | ssh <host> 'tar xzf - -C …/data/slices'`), then
  `wc -l` its files on the box before signalling.
- **`msft remote signal` prints only `signal <kind> -> rc=0`, so "queued" and "never landed" look the
  same.** Read back the job file: `docker exec msft-worker ls /workspace/.worker/inbox /running
  /done`. Repeated signals during that blindness queued three duplicate jobs; the queue is FIFO and
  runs them all.
- **The box clock runs ~9 min behind the laptop's UTC**, so a heartbeat age computed from a local
  `date` reads as stale when it is seconds old. Compare `date -u` on the box before calling HEAL.
- **A new eval gate is dead until the probe carries its input.** `msft probe` copies only the case
  fields in `CARRIED_FIELDS` into `probe-predictions.jsonl`, so a gate reading a field it drops
  prints `not applicable in any case` and passes on every reply (T611: `body_words` never reached
  `summary_ratio`, 18 real replies graded nothing). Grade a ruler where the gate must fire and read
  the gate's `value`, not its `PASS`.

## 2026-12-14 — a 64k lane start dies when a model is resident (measured)

- **`docker start vllm-coder` needs 3.5 GiB of KV at 64k, and 411 MB of `gemma4:latest` on card 0
  left 1.86 GiB.** The engine died 96 s after start with
  `ValueError: … (3.5 GiB KV cache is needed, which is larger than the available KV cache memory
  (1.86 GiB) … estimated maximum model length is 34752`, surfaced to the client as
  `RuntimeError: Engine core initialization failed`. Empty `ollama ps` first, then start: the same
  container reached `running/healthy` in 90 s, answered a completion `OK`, cards
  13 875 / 13 843 MiB.
- **The failure lands after the weights load, so `docker ps` shows `Up` for 96 s before the exit.**
  A lane is up only when `docker inspect` says `running/healthy` *and* one real completion returns;
  the compose healthcheck polling `:8000/health` inside the container is what reports `unhealthy`.
- **The resident model comes back on its own, so every restore path sweeps ollama before it starts
  the lane.** 30 min after the sweep above, `gemma4:latest` held the cards again (411 MB, keep-alive
  22 min) with nothing on the box asking for it; a restore that trusts an earlier empty `ollama ps`
  reproduces the 96 s death. `restore_lane()` now runs `free_box_ollama_vram()` — one
  `docker exec ollama ollama stop <tag>` per resident row, polled to empty with a 120 s deadline,
  then `docker start`.


## 2026-12-14 — a forced line count is bought with junk, not with a split (measured)

- **An exact-line-count GBNF makes this 4B fake the split.** `grammar` (2 lines, `<` excluded) took
  the six failing heldout-50 translate cases from 0/6 to 5/6 `line_parity`, and the gained line was
  `[bracketed] system messages bracketed.` or `[terms][]`; `grammar_cyr` (each line starts with a
  Cyrillic letter) reached 6/6 with 0 weak-Cyrillic lines and still 1/6 genuine second lines — the
  rest were a verbatim duplicate of line 1 (similarity 0.98) or a sentence about the translation
  (`Всё, что было в оригинале, было переведено на русский язык.`). Grade the second line's content
  against the source paragraph (similarity, length ratio, meta phrase), never the count. T619.
- **A gate disabled on the writer side reads as a passing gate.** `second_line_content` returns
  `None` when a predictions row has no `source`, and `msft probe` carried
  `("expected_lines", "body_words", "task")` and dropped it, so a probe run reported "not applicable
  in any case" on all 50 heldout rows while the same rows through `msft eval` graded 43/50. Every
  gate that reads a case field needs that field on the writer *and* a test that the gate's verdict
  changes when the reply is bad. Replayed w10 through a stub server: parity unchanged 44/50, schema
  44/50 -> 43/50 once the gate ran. T624.
- **`weak_cyr_lines` was the only gate that saw it**, and `msft eval` did not score it: a count
  check and a script check both pass a duplicate line. When a decode lever moves a count gate, read
  the rows before quoting the count.
- **Temp 0 with a grammar is not deterministic.** The same plain-grammar probe on `book2-c12-1`
  returned 1 line + 2 `<terms>` blocks at 13:00 and 2 lines + 0 terms at 13:29, same flags, fresh
  container. Quote a paired arm, not one probe.
- **A preflight that exits on one case's miss spends a GPU window on zero rows.** The 13:00 round
  aborted before its first case; it now logs the miss and scores that case like any other.
- **`at kanban status` writes the board of the checkout you stand in.** A shell left in an `at`
  worktree by an earlier `cd` silently edits that worktree's `docs/kanban.md`: the row reads
  `In Progress` there, `main` still says `Backlog`, and the edit either rides the agent's branch or
  is lost when the worktree is removed. Run every board command from the main checkout and check
  `git status` in both trees after it.
- **A second GPU service on one card is enough to kill the vLLM 64k start, and `docker ps` shows
  neither.** `bi-video-transcribe` holds 3882 MiB on card 0 on the box; `vllm-coder` then dies 90 s
  after `docker start` with `3.5 GiB KV cache is needed … available KV cache memory (0.11 GiB) …
  estimated maximum model length is 1984`, which reads like a context limit and is a free-VRAM
  fact. Check `docker exec ollama nvidia-smi --query-compute-apps=pid,used_memory` before touching
  any `--max-model-len`, and recover the lane on the llama.cpp engine
  (`~/WORKSPACE/lane.sh llamacpp`, `-c 32768`) instead of leaving `:5013` dead: its weights split
  across both cards and fit beside the 3.9 GB. Prove the recovery with a completion plus `/props`,
  and note that pi's `contextWindow: 65536` no longer matches a 32k server. T622.

## 2026-12-14 — an eval inside a worktree needs the console script (measured)

- **`python -m msft.cli` exits 0 and prints nothing.** Grading a worktree's predictions with
  `.venv/bin/python -m msft.cli eval --execute --json --predictions <file>` gave an empty result,
  which reads as a broken predictions file or as "no gate ran"; `src/msft/cli.py` has no `__main__`
  entry point, so the module imports and exits. Use
  `PYTHONPATH=src .venv/bin/msft eval --execute --predictions <abs path>` from the worktree: the
  console script's editable install still resolves `msft` from the main checkout, and the env var is
  what points it at the worktree (`pyproject.toml` sets the same `pythonpath` for pytest only).
- **`addopts = "-q"` plus a command-line `-q` drops the pass count.** `pytest -q` then reports rc 0
  and no summary line; `pytest -o addopts='' -q` prints `1004 passed, 4 skipped in 16.92s`. Cite the
  count from the second form, never rc alone (T12).
## 2026-12-14 — a gate can be red on a correct reply when its contract drifted (measured)

- **`xml_shape` accepted four content children and none was the product's.** The product's xml
  contract asks for `<result><id>N</id><translated>…</translated></result>`
  (`packages/tools/prompts/translate.output.xml.md:6`), while `_XML_TERMS` listed
  `text|origin|translation|proofread` — and `_check_block_id_coverage` in the same module demanded
  `<translated>`. A synthetic arm of correct block replies scored `xml_shape 0/50` beside
  `block_id_coverage 50/50`, so `schema_validity` was 0/50: a ruler that cannot go green. Read a
  reply-shaped gate's accepted-field tuple against the prompt that produced the reply before
  believing its red.
- **`terms_block` scored a contract the prompt never asked for.** The product's block render carries
  no `<terms>` slot, so demanding the report measured the prompt, not the reply. A case now declares
  `expect_terms: false` and the gate reports not applicable; stored arms carry no flag and keep
  `terms 50/50`.
- **Prove a ruler can go green before spending an arm on it.** One synthetic arm of correct replies
  costs seconds; a defective twin shows the discrimination. On `docs/eval/block-50.jsonl`
  (sha256 `58a9008c…`): correct 50/50 coverage and `schema_validity 1.0`, defective 8/50 with the
  failing id named per case (T7).
