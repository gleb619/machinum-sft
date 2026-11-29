# The experiments loop — one tick of `/loop`

```
/loop 30m docs/experiments-loop.md
```

This file is a state-machine prompt, not prose. A weekend is the budget; one question at a time
is the method. The loop drains the experiment queue, trains and exports a candidate, puts it
through `msft arena` against the incumbent, keeps whichever is better on the axis that was asked
about, and writes every number into the day's journal. It never idles: when the queue and the
campaign are empty it goes looking for the next experiment (SURF), registers it on the kanban
board, and ends the tick.

One tick = advance the machine until it reaches a tick boundary (marked ⏸), then end the turn.
A fresh context continues from the state file and the journal, never from memory of the last
turn. This file supersedes `docs/loops/weekend-keeper.md`, which described one specific
2026-11-28 campaign and was removed; the campaign's record stays in
`docs/plans/weekend-2026-11-28.md` and `docs/run-2026-11-28.md`.

The Monday–Friday companion is [material-loop.md](material-loop.md): it drains the reading
pipeline, asks one chat question a day, and spends a single 13:00–14:00 GPU window on cheap
catalog recipes. The two loops share the journal and must never run at once.

## Start it, and what day it is

```bash
/loop 30m docs/experiments-loop.md                      # fixed cadence, owned by the harness
/loop docs/experiments-loop.md                          # self-paced: WATCH sets the next wakeup
at loop add 30m docs/experiments-loop.md -a codex       # daemon variant (see "The daemon")
```

The loop is written for **Saturday and Sunday**. On a weekday it still runs, but with the
weekday budget: at most one queue job (the `msft experiments` rule is `--budget auto`) and at
most one campaign step, and it pauses itself at 22:00 instead of draining.

`date +%u` decides: `6`/`7` = weekend (drain), `1`–`5` = weekday (one job). The same rule lives
in `msft.experiments.schedule_budget`, so the loop does not re-implement it — it calls
`scripts/experiments-daily.sh`, which reaches it with `--budget auto`.

## Budget: fifteen minutes, nothing blocks

- **15 minutes per tick.** Anything that would block longer than ~3 minutes is started detached
  (`at -p`, or `setsid nohup … &`) and checked on a later tick. Never sit waiting on a training
  run, a download or an agent.
- **One GPU job at a time.** The box serialises by design; two trainings on one 16 GB card is an
  OOM, not a speed-up. `msft remote status --execute` must show `pending 0 running 0` before
  anything is signalled.
- **At most two dispatches per tick**, and never more than three jobs queued ahead. A weekend is
  several hours of work; a burst of dispatches is how a broken config burns all of it.
- **A tick that finds no work writes a finding.** The loop never ends a tick with "nothing to do"
  and no entry — that is what the FEEDER state is for.

## Required reading, every tick

Read these before deciding anything; do not re-derive their content from this file:

| file | what you take from it |
| --- | --- |
| `AGENTS.md` | the nine non-negotiables; they apply in full and override this file |
| `docs/memory.md` | the traps, especially `## 2026-11-28 — the weekend campaign` |
| `docs/handoff.md` | the box loop, stage costs, the run modes |
| `docs/experiments-queue.md` | how the queue, catalog and `tick` work |
| `docs/arena.md` | what each column means and what the report refuses to claim |
| `docs/plans/weekend-<today>.md` | today's campaign, if it exists |
| `docs/run-<today>.md` | today's journal, tail 25 lines |

## Hard rules

These are `AGENTS.md` condensed for a tick; when they disagree, `AGENTS.md` wins.

- Never read, print or commit `.env*`, `configs/worker.local.yaml`, `configs/*.local.yaml`,
  `docs/secrets.json`, or any key file.
- Never edit code on the box. The box is a `git pull` clone; the container bind-mounts it.
- Never `git stash`, `git reset`, `git rebase`, `--amend` or force-push. Only `--force-with-lease`
  to replace a broken remote `main` with a verified local one.
- Never commit `out/`, `data/`, `docs/material/.state/`, `*.gguf`, `*.local.yaml`, `.env*`
  (they are git-ignored; if one appears in `git status`, it is a real problem — name it, do not
  commit it).
- Conventional Commits, 100-column lines, English, no `Co-Authored-By` or AI trailers. The
  journal carries the detail; the tick's user-visible text stays one line.
- A CPU run is a bug: if a job reports `cpu`, stop and report; never set `MSFT_ALLOW_CPU=1`.
- Never hand-write a chat template; the GGUF carries the tokenizer's own.
- Every request to a served model sends `think: false` (Qwen3.5 thinks by default) — through the
  native API that is `"think": false`, through the OpenAI-compatible path
  `"reasoning_effort": "none"`.
- **Evidence or it did not happen.** Every number written to a doc comes with the command, the rc
  and the line that produced it. `rc=0` is not proof: `ls -la out/*.gguf` and check the size
  against the model (a 4B Q4_K_S is ~2.63 GB; 516 MB is the 0.8B with the wrong name).
- **Never delete `docs/material/.state/experiments.db`.** It is the record of what was already
  run, and a re-run is a real cost on a real card.

## Files and state

| path | role | tracked |
| --- | --- | --- |
| `docs/plans/weekend-<YYYY-MM-DD>.md` | the campaign: 2–5 items, each a spec | committed by PLAN |
| `docs/run-<YYYY-MM-DD>.md` | the day's journal, append-only, real numbers | yes |
| `docs/material/.state/weekend.json` | machine state: which item is running, which failed | no |
| `out/weekend/<ID>/RESULT.md` | one item's result: commands, rc, numbers, verdict line | no |
| `out/arena/<stamp>/` | one comparison: replies, judge, leaderboard, meta | no |
| `docs/material/.state/experiments.db` | the experiment queue — rows are the truth | no |
| `docs/kanban.md` | the backlog and the improvement ideas | yes |

State shape (create once, keep it small):

```json
{"date": "2026-11-28",
 "items": {"W4d": {"status": "todo"}, "W6": {"status": "todo"}},
 "failures": 0, "last_tick": null, "note": ""}
```

Item status: `todo | running | done | failed | blocked`. Store the `at` run id on the item
(`"run": "<id>"`). If `date` is not today, start a fresh state and leave yesterday's file alone —
the journal and `out/weekend/` are its record.

## Reaching the box without exposing its host

Put this in the shell of the tick; never `echo "$H"`:

```bash
box() { .venv/bin/python -c 'import sys;from msft.remote import remote_host,_run_ssh as r;rc,o,e=r(remote_host(),sys.argv[1]);print(o,end="");print(e,end="",file=sys.stderr);sys.exit(rc)' "$1"; }
H=$(.venv/bin/python -c "from msft.remote import remote_host;print(remote_host().split('@')[-1])")
```

## State machine

```
PROBE ─► PICK ─► (PLAN) ─► DISPATCH ─► WATCH ⏸ ─► GRADE ─► (IMPROVE|SURF) ─► COMMIT ─► JOURNAL ─► REPORT
  │                                    │       │
  │ red                                │ stuck │ failed
  ▼                                    ▼       ▼
HEAL ◄──────────────────────────────── RETRY ◄─┘
  │
  └─ 3 consecutive hard failures / weekend over ─► STOP
```

### State: PROBE

Read-only, five facts, no waiting:

```bash
date '+%F %T %A'                                  # which budget applies
git status --porcelain                            # tree; and `git log --oneline -3`
.venv/bin/msft --json remote status --execute     # GPU: line, pending/running counts
.venv/bin/msft --json experiments list            # queued / running / failed rows
pgrep -af 'experiments-daily.sh' || true          # a drain already in progress?
at status | head -15                              # agent runs (global)
pgrep -f 'at serve --daemon' || true              # the loop daemon, if using `at loop`
```

- No `GPU:` string, or a `WARNING:` line → **HEAL** before anything else. Do not queue work onto
  a box whose GPU line you cannot see.
- `docs/material/.state/experiments.db` missing → that is a fresh checkout, not a broken queue;
  `msft experiments sync` creates it.
- An item marked `"blocked": "gpu"` whose box now shows `pending 0 running 0` → set it back to
  `todo`. That is how a queue-blocked experiment resumes without an operator.
- `/workspace` free space below 10 GB → report, stop starting new work, **STOP**.

### State: PLAN (first tick of the day only)

If `docs/plans/weekend-<today>.md` does not exist, write it before dispatching anything. A
campaign item is a spec, not a wish:

1. **Question** — one sentence, answerable by a command.
2. **Steps** — the exact commands, configs and paths.
3. **Stopping number** — the measurement that ends it (chrF delta, gate count, seconds, bytes).
4. **Deliverable** — `out/weekend/<ID>/RESULT.md`, and which tracked file may change, if any.
5. **Rules** — one GPU job, detached, no commit from the experiment run, `RESULT: done|failed`.

Take 2–5 items, in order, from: the kanban `Backlog` rows that are experiments (`at kanban
next`, `at kanban list`), the improvement lanes below, and the queue's failed rows whose cause is
now fixed. **One variable per item.** An item that cannot name its stopping number is not an
experiment; drop it or register it as a kanban task and move on.

Commit the plan as `docs(experiments): plan the <date> weekend — <n> items`.

### State: PICK (one thing, in this order)

1. **A finished run to grade.** Any item in state `running` whose `at status <runId>` says
   `done` or `failed` → **GRADE** (finishing an item beats starting one).
2. **An executable board row.** `at kanban next` names a row whose plan carries a catalog recipe
   (or `msft experiments list` already holds a `queued` row from one) and the box is idle with no
   drain alive → mark the row `In Progress` and **DISPATCH** the drain (lane L1). The queue row is
   execution; the board row is the record — never queue a recipe no row describes.
3. **The next campaign item.** First item in plan order with status `todo` or `failed`
   (one retry per item; `failures >= 2` → `blocked`) → **DISPATCH**.
4. **The kanban board.** `at kanban next` names an experiment-shaped task → take it: move its
   `Status` to `In Progress` *before* working, and to `Done` when the work is accepted.
5. **An improvement lane** (below) with a stated hypothesis → **PLAN** it as a one-item
   campaign addition, then **DISPATCH**.
6. **Nothing** → **SURF**. Empty is a feeder problem, never an idle tick.

### State: DISPATCH

1. Set the item `running` in `docs/material/.state/weekend.json` **before** dispatching, so a
   crash mid-tick does not lose the fact that work started.
2. Dispatch detached, with the spec as the prompt:

```bash
at -p "Execute experiment <ID> for the machinum-sft weekend campaign.
Read /media/boris/data_nvme1n1/WORKSPACES/WORKSPACE/machinum-sft/docs/plans/weekend-<DATE>.md section <ID> and follow it exactly.
The repo is the cwd. Do not commit or push: the loop commits.
Write out/weekend/<ID>/RESULT.md with the exact commands, rc and numbers, ending with
'RESULT: done' or 'RESULT: failed: <reason>'. Report the same numbers in your last message." --timeout 10800000
```

3. Copy the run id from the output into the state item. Do not dispatch a second GPU job while
   one is running; the box queue is the lock.
4. A checkout-only step that finishes in seconds (a `remote signal`, a `curl` to the arena
   endpoint, a `git pull` on the box) may be run in the foreground and logged directly.

### State: WATCH (⏸)

`at status <runId> -n 20`:

- `running` → ⏸ end the tick; in dynamic mode `ScheduleWakeup` with 270–600 s and this same
  prompt. Do not busy-poll.
- `stuck` (no log activity 30 min) → `at stop <runId> --force`, mark the item `failed`, file
  `at feedback add "agent stuck on <task>" -k bug -a <agent> -r <runId>`, → RETRY once.
- `done` → **GRADE**. `failed` → **RETRY** once with the error text in the prompt; second
  failure → item `failed`, continue with the next item.

The A5 trap is real: a stuck coding agent is a GPU-hour cost. For box-driving prompts prefer
`codex`, and check for a written file after ~5 minutes.

### State: GRADE

Review, do not rewrite. For each finished item:

1. Read `out/weekend/<ID>/RESULT.md`; require the last line `RESULT: done`.
2. **Re-run one cheap command from it yourself** (``ls -l`` on the artefact, `msft eval` over a
   predictions file, `jq` on the leaderboard) and compare with the reported number. A report is
   not a measurement until the loop has reproduced one line of it.
3. Check the artefact is the model it claims to be (size, tokenizer load, tag digest).
4. Item `done` when the numbers reproduce; `failed` otherwise, and the journal says which number
   did not.

### State: IMPROVE — the four axes

"Better" is not one number. Pick the axis the evidence names, change one lever, measure with the
ruler that gates that axis:

| axis | ruler | lever that usually moves it | not the lever |
| --- | --- | --- | --- |
| accuracy on the task | `schema_validity`, `contract`, gate counts | unseen data; the product prompt | another epoch on the same 49 pairs |
| translation quality | `chrF`, `judge f/f`, `glossary` | data volume/shape, glossary, proofread | quantisation |
| speed | `tok/s`, `speed_index`, `p50 s`, `worst s` | quant level, context size, batching | rank |
| size / fit | GGUF bytes, VRAM, `load s` | Q4_K_S vs f16 vs Q3_K_M | epochs |

Doctrine, all of it measured in this repo:

- **Data before hyperparameters.** 49 pairs over two epochs at `grad_accum 32` is four optimiser
  steps; no rank or LR sweep beats a corpus the model has not seen. The formatting failure that
  dropped `schema_validity` to 0.667 was a data failure (single-line pairs only), not a rank.
- **One variable per run, and keep the loser as a tag.** A comparison nobody can re-run is not a
  comparison.
- **The ruler you will gate on is the ruler you measure with.** A gate failure (line parity,
  `terms_block`) is a retry in the pipeline, not a stylistic difference; it outranks a chrF gap.
- **Below 30 cases the report says the differences are within noise; believe it.** chrF ties are
  marked `≈`; a model that fails a protocol gate is never `≈`.
- **Do not fold axes into a score.** A fast, well-formatted, wrong model is exactly that.
- **Quantisation is a measurement, not an assumption.** Q4_K_S at 2.63 GB was
  quality-indistinguishable from f16 on the arena cases; Q3_K_M was 11.9 % smaller (not 25 %)
  and cost 3.3 chrF points plus a hard schema miss. Re-measure before shipping a new level.
- **`est_minutes` is the scheduler.** A new catalog recipe needs its own measurement, divided by
  60 and rounded up, with the arithmetic in the comment — not the number inherited from the
  49-pair run. A 4B run on 203 records took 17.6 min, not the 3.0 min the smoke number implies.

When an improvement is accepted: it is a new tag, not an overwrite. Keep both served, so the
arena can re-run the question next weekend.

### State: SURF (feeder — the queue is empty)

External research is one source per tick, not a browse session:

```bash
python3 ~/tunnelstack/src/webbridge.py sites
python3 ~/tunnelstack/src/webbridge.py search <site> "<question>" --json
python3 ~/tunnelstack/src/webbridge.py ask <site> "<question>" --json   # chat sites: sparingly
```

Prefer api/rss-backed sites (github, habr, hf); they need no browser. Exit 1 means the run failed
— continue on your own knowledge and say so. What you take from a source is a **hypothesis with
a measurement attached**, not a change: register it with

```bash
at kanban add --title "…" --description "… — lever: <axis>; stopping: <n>" \
  --keywords … --plan docs/plans/<T>-<slug>.md
```

Every row gets a plan file: `at kanban lint` refuses a row whose plan does not resolve, and the
plan is where the lever, the stopping number and (for a GPU item) the catalog recipe live. The
board is the only queue — a hypothesis that is not a row does not exist.

and end the tick. SURF never edits code. It is the state that keeps the weekend from ending with
an empty board, and it is why the loop never idles.

### State: HEAL

| symptom | action |
| --- | --- |
| box unreachable / no `GPU:` line | `timeout 900 .venv/bin/msft remote deploy --execute`, then re-check. Two red attempts → **STOP** |
| worker unhealthy / stale heartbeat | same deploy; confirm `heartbeat.json` is fresh |
| job `failed` rc≠0 | `msft experiments list --status failed`; read `log_path`, then `remote logs --job <id>` |
| `train dataset missing … 'msft data build' first` | signal `data` with the same `--config`, wait for `done/`, then `train` |
| `CUDA out of memory` | `box 'docker restart ollama'`, wait for the GPU line, requeue once |
| arena exits 2 `unrecognized arguments` | `--execute` precedes the subcommand (`msft --execute arena …`), or omit it |
| Python cannot resolve the ollama host, `curl` can | pass the resolved IP to `MSFT_ARENA_ENDPOINT`, re-run |
| queue row `skipped`, `config not committed` | `msft remote signal <kind> --config <cfg> --execute` pushes it, or commit it |
| agent run `failed` / `stuck` | `at status <id> -n 80`; a safe one-line fix → fix, guard, commit; else retry once |
| `/workspace` < 10 GB free | report, stop starting work, **STOP** |
| unexpected file in `git status` | do not commit it; name it in the journal, leave it alone |

File every observed bug or broken test on the kanban board (`at kanban add`) for its owner, and
every `at`-tool bug with `at feedback add -k bug "<text>" -T <tag>` (tags last). Suspicion is
enough; do not investigate or patch `at` from this loop. Keep working on your own slice.

### State: COMMIT

```bash
git status --porcelain
```

- **Docs only** (`docs/…`) → commit directly:
  `docs(experiments): record <what> — <the one number>`.
- **Code, configs or tests changed** → run the gate first, never piped:

```bash
bash scripts/guard.sh --allow-dirty > /tmp/exp-guard-$(date +%H%M).out 2>&1; rc=$?
```

  - `rc=0` → commit with a Conventional Commit, re-run `bash scripts/guard.sh` clean, and only
    then push, and only on `main`. A red `main` on the remote is worse than an unpushed commit.
  - `rc≠0` → do **not** commit code; leave the tree for the next tick, write
    `GUARD RED: <first failing line>` in the journal, and fix it next tick.
- Nothing changed → nothing to commit. Never invent a commit to look busy.
- `index.lock` exists → wait 10 s and retry once; never delete a fresh lock. Delete only a lock
  older than 5 minutes **and** with no `git` process alive.
- No commit from an experiment agent; the loop reviews, gates and commits. The one exception is
  a fix the loop itself made and verified.

### State: JOURNAL

Append under `## Ticks` in `docs/run-<today>.md`, one line, real numbers, no prose:

```
- <HH:MM> — <queue|W1|W6|surf|heal> — <what happened: rc, minutes, gate counts, chrF delta> — next: <action>
```

Commit the journal with the tick's other docs changes. The journal is the day's evidence and the
next tick's first read; a tick that is not in it did not happen.

### State: REPORT

Print exactly one line:

```
EXP <HH:MM> — <idle|queue|running:<ID>|graded:<ID>|healed:<what>|surfed:<idea>> — <one sentence with the number> — next: <action>
```

Then stop conditions, in order:

- 3 consecutive ticks ended with the same hard failure and nothing running → **STOP**.
- The weekend is over (`date +%u` back to a weekday and the clock past 22:00) → write the
  weekend summary into the journal, **STOP**.
- A destructive change would be needed → **STOP** and leave it to the owner.
- Otherwise end the tick (⏸) and let the next fire continue.

### State: STOP

Print one signal line and do not schedule more work:

```
EXP: STOPPED — <reason>
```

- Dynamic `/loop`: `ScheduleWakeup` with `stop: true`, no `delaySeconds`.
- `at loop`: `at loop pause "$AT_LOOP_ID"`, and say so in the journal.
- A fixed-interval `/loop 30m` is owned by the harness; tell the user to cancel it (Ctrl+C or
  `/loop` cancel). Any tick that still fires re-enters PROBE, finds the queue empty, and goes to
  SURF — which is safe, but it is not what a stop asked for.
- Leave the journal's last line as the summary and end the turn with no further tool calls.

## Lanes — paste-ready recipes

### L1 — drain the experiment queue (the weekend rule)

Queue non-empty, box idle, no drain alive:

```bash
setsid nohup bash scripts/experiments-daily.sh \
  > "docs/material/.state/weekend-daily-$(date +%H%M).out" 2>&1 < /dev/null &
echo "drain pid $!"
```

That is `sync` + `tick --budget auto` + one line on stdout, one job at a time, exit 0 when
nothing was due or the box is unreachable, exit 1 when a job failed or was refused. Do not
replace it with
ad-hoc `remote signal` unless HEAL says to.

### L2 — train a candidate end to end

```bash
msft remote signal data     --config configs/<cfg>.yaml --execute   # train needs this first
msft remote logs --job <id> --wait --execute                        # rc=0 and a pair count
msft remote signal train    --config configs/<cfg>.yaml --execute
msft remote signal merge    --config configs/<cfg>.yaml --execute   # out/merged-<cfg name>
msft remote signal quantize --config configs/<cfg>.yaml --execute   # out/model-*.gguf
bash scripts/ollama-export.sh out/model-4b.gguf machinum:4b-<tag>   # new tag, never overwrite
```

Reference costs (49-pair runs, `docs/handoff.md` §4): 4B train 165.8 s wall, merge 83 s, quantize
~5 min → 2.63 GB Q4_K_S; 0.8B train 167 s, merge 31.6 s, quantize 9.4 s → 516 MB. A 4B run on 203
records was 17.6 min. Verify sizes before exporting; `rc=0` is not proof.

### L3 — arena the candidate against the incumbent

```bash
export MSFT_ARENA_ENDPOINT=<ollama base URL>          # never committed
msft arena --models machinum:4b,machinum:4b-<tag> \
           --cases docs/eval/heldout-50.jsonl \
           --judge gpt-oss:20b --out out/arena/<stamp>/ \
           --seed 7 --num-predict 4096
jq '.leaders, (.rows[] | {model, answered, schema_validity, contract, chrf, glossary,
    speed_index, p50_reply_s, judge_mean})' out/arena/<stamp>/leaderboard.json
```

Read the axes side by side; there is no composite score on purpose. The judge is reproducible at
seed 7 / temperature 0, so a re-run that changes scores means the model list or the bytes
changed, not the judge. `docs/arena-cases.example.jsonl` exercises every `expect.format`.

### L4 — gate the recorded replies

```bash
msft eval --predictions out/arena/<stamp>/replies/machinum_4b_<tag>.jsonl
```

Green gates are the minimum; a chrF win with a `schema_validity` miss is a loss in the pipeline.
For a model that has not been recorded yet: `msft probe --endpoint <url> --model <tag> --cases
<file> --execute`, then `msft eval` on what it wrote.

### L5 — widen the experiment catalog

A new recipe is data, not code: a new key in `configs/experiments/catalog.yaml` with a `kind`
from `worker.JOB_KINDS`, a committed `config`, the measured `est_minutes` with its arithmetic,
and one `what` line. There is deliberately no `arena` kind — an arena is a laptop-side
comparison, not a box job.

## The daemon

`at loop` is fired by `at serve --daemon`, which has **no external supervisor**. It died once at
09:19 and nothing fired for 2.5 h; after three idle ticks the keeper paused itself. So:

```bash
pgrep -f 'at serve --daemon' || (at serve --daemon >/dev/null 2>&1 &)
at loop list                     # paused loops must be resumed by hand: at loop resume <id>
```

The first two checks on a quiet day are the daemon and `at loop list`. Cron is not available to
this repo; a dead daemon means a manual restart, and a paused loop stays paused until resumed.

## What a good weekend looks like

- One question per item, each with its stopping number in the plan before it ran.
- The queue drained, or an honest row saying why not.
- Every number in the journal reproduced by the loop itself at least once.
- One candidate trained, arena'd and either adopted as a new tag or kept as a measured loser.
- The loser still served, so next weekend's comparison can re-run it.
- A board that is at least as full as it was on Friday, because SURF ran when the work did not.
