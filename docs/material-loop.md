# The weekday loop — read, ask, distil, and one GPU hour

```
/loop 30m docs/material-loop.md
```

This is the Monday–Friday companion to [experiments-loop.md](experiments-loop.md). The weekend
loop spends GPU hours on campaigns; the weekday loop spends the day reading: it drains the
material pipeline over Habr, X/Twitter and the webbridge chat sites, asks one question a day of a
chat model, turns what comes back into notes and one board task, and at **13:00–14:00 only**
spends a short, cheap GPU window on the experiment queue. One tick = advance the machine to a
tick boundary (⏸), then end the turn. State lives in the state file and the day's journal, never
in your context.

It is not a second copy of `docs/material-pipeline.md`: that page explains the pipeline, this one
is the prompt that drives it on a weekday and decides what the day's reading should change.

On Saturday and Sunday this loop **defers**: print `MAT: weekend — experiments-loop.md owns
today` and stop scheduling. The two loops write the same `docs/run-<date>.md`, so they must never
run at once.

## The day, hour by hour

| window | what the tick does | source |
| --- | --- | --- |
| before 07:00, after 20:00 | nothing but `date`; print `MAT <HH:MM> — quiet` and end | — |
| ≥ 08:00, once | start `material-daily.sh` detached (collect → distill → memorize) | Habr, X, GitHub, HF |
| afterwards, each tick | harvest: confirm each step landed, re-run only the step that did not | pipeline state |
| once a day, after collect | ask **one** question of **one** chat site, seed it as a `note` | webbridge chat |
| at most once a day | best note → **one** kanban row, with a plan file | notes |
| 13:00–14:00 | GPU window: execute one board row's recipe, hard stop at 13:55 | `msft experiments` |
| 14:00–20:00 | close the window honestly, commit docs, journal; harvest a late distill | — |

**The 13:00 window is the only time the box may be signalled**, except a health check. A weekday
job that does not fit an hour is a weekend item — say so and leave it queued.

## Budget: ten minutes per tick

- **10 minutes.** Nothing in a tick may block longer than ~2 minutes. `material-daily.sh` takes
  ~30–50 min, `distill` alone up to 25, a training job up to 18 — all of it is started detached
  (`setsid nohup … &` or `at -p`) and checked on a later tick.
- **One collection run at a time.** `material-daily.sh` takes its own `flock`; a second start
  prints `another run holds the lock` and exits 0. Do not delete the lock. The CLI subcommands
  do **not** take that lock, so never run `material run|distill|memorize` directly while
  `pgrep -af material-daily.sh` is non-empty.
- **One GPU job at a time**, and none outside 13:00–14:00.
- **At most one new board row per day, and it carries a plan file.** Reading is cheap; acting on
  every note is how a backlog becomes a habit. The board is the only queue — there is no second
  list, and a line in `experiments.md` is input to read, never a to-do.
- **A tick with nothing to do still journals one line** (`idle — <the reason>`).

## Required reading, every tick

| file | what you take from it |
| --- | --- |
| `AGENTS.md` | the non-negotiables; they override this file |
| `docs/memory.md` | the traps, especially `## Material loop` and `## 2026-11-28 …` |
| `docs/material-pipeline.md` | the state machine, pack caps, exit codes |
| `docs/experiments-queue.md` | the catalog, `est_minutes`, why a recipe is the permission and a board row the record |
| `docs/handoff.md` | the box loop and stage costs |
| `docs/run-<today>.md` | today's journal, tail 25 lines |

## Files and state

| path | role | tracked |
| --- | --- | --- |
| `docs/material/.state/weekday.json` | the day's state: steps, question, window | no |
| `docs/material/.state/material.db` | the pipeline's truth: candidates, items, runs | no |
| `docs/material/notes/<date>/*.md` | the distilled notes (one per item, five sections) | no |
| `docs/material/experiments.md` | the distiller's raw prose proposals — read by IDEA, never a queue | no |
| `docs/plans/<T>-<slug>.md` | the plan of one board row: Keywords, Goal, Time, Steps, Done when | yes |
| `docs/material/.state/experiments.db` | the GPU queue | no |
| `configs/material.yaml` | the brief, the seeds, today's question | yes — committed |
| `docs/run-<date>.md` | the journal, append-only, real numbers | yes |
| `docs/kanban.md` | the board the notes feed | yes |
| `out/weekday/<date>/` | scratch for one tick's evidence (chat answers, diffs) | no |

State shape:

```json
{"date": "2026-12-01",
 "collected": false, "distilled": false, "memorized": false,
 "question": {"site": "grok", "text": "…", "asked_at": null},
 "window": {"started": null, "finished": null, "rows": []},
 "ideas": {"kanban": null},
 "failures": 0, "last_tick": null}
```

A new date starts a fresh state and leaves yesterday's file alone. The journal and the pipeline
DB are yesterday's record.

## Hard rules

Condensed from `AGENTS.md`; when they disagree, `AGENTS.md` wins.

- Never read, print or commit `.env*`, `configs/*.local.yaml`, `docs/secrets.json`, or any key.
- Never read or print `deploy/memory/.env`; the wiki token is the CLI's business.
- Never `git stash`, `git reset`, `git rebase`, `--amend` or force-push.
- Never commit `docs/material/` (it is git-ignored), `out/`, `data/`, `*.gguf`.
- Conventional Commits, 100-column lines, English, no `Co-Authored-By` or AI trailers.
- Never edit code on the box; never set `MSFT_ALLOW_CPU=1`; never hand-write a chat template.
- `think: false` / `reasoning_effort: none` on every request to a served model.
- One GPU job at a time, 13:00–14:00 only, and only catalog recipes.
- **Evidence or it did not happen.** A number in a doc carries the command, rc and line.
- No destructive fix to a red queue: never delete `material.db` or `experiments.db`; `retry` is
  the supported requeue.
- Every idea becomes a board row with a plan file (`at kanban add --plan …`); the board is the
  only queue. Every `at`-tool problem becomes `at feedback add -k bug "<text>" -T <tag>` (tags
  last). Suspicion is enough.

## State machine

```
PROBE ─► COLLECT ─► HARVEST ─► TALK ─► IDEA ─► (WINDOW at 13:00) ─► CLOSE ─► COMMIT ─► JOURNAL ─► REPORT
  │          │          │        │        │            │
  │ red      │ running  │ missing│ failed │ no note    │ job failed
  ▼          ▼          ▼        ▼        ▼            ▼
HEAL ◄──────┴──────────┴────────┴────────┴────────────┘
```

### State: PROBE

```bash
date '+%F %T %A'                                     # day and window
git status --porcelain                               # tree; `git log --oneline -3`
.venv/bin/msft material status --json                # pipeline counters
.venv/bin/msft material report --json                # today's funnel
pgrep -af 'material-daily.sh' || true                # a collection already running?
.venv/bin/msft --json experiments list               # rows already queued (execution, not record)
.venv/bin/msft --json remote status --execute        # GPU: line, pending/running
pgrep -af 'experiments-daily.sh' || true             # a queue drain alive?
```

Load `docs/material/.state/weekday.json`; create it for today if its `date` is not today. If
`date +%u` is `6` or `7`, print the weekend line and **STOP**.

- No `GPU:` line → **HEAL** before the window; the morning ticks do not need the box.
- `failures >= 3` in the state → the day is degraded: continue collecting, but start no GPU
  work and stop at the first further failure.

### State: COLLECT (once per day, at or after 08:00)

If today's `report` already shows `distilled > 0`, or a `material-daily.sh` is alive, skip to
HARVEST. Otherwise start the whole pipeline detached — one command, one lock, one line of output:

```bash
mkdir -p out/weekday/$(date +%F)
setsid nohup bash scripts/material-daily.sh \
  > "out/weekday/$(date +%F)/material-$(date +%H%M).out" 2>&1 < /dev/null &
echo "material pid $?"
```

What it does, with its own ceilings: `collect` ≤ 1200 s → `distill` ≤ 1500 s → `memorize` ≤
300 s → `report` ≤ 60 s. Exit 0 clean, 1 finished with item-level failures, 2 config/environment;
only 2/124/137 skips the rest. `LIMIT=6` queries is the daily default; raise it only when the
queue is empty and a sweep is the day's work (`LIMIT=10`).

Its one line goes to the file, not the journal — read it in HARVEST. Do not start a second copy
to "make it faster": the lock refuses and exits 0, which looks like a failure and is not.

If the daily sweep keeps fewer than ~3 items and the frontier still has due nodes, **one** narrow
sweep is allowed — one site, a small limit:

```bash
.venv/bin/msft material run --site habr --limit 2        # or: --site twitter --limit 2
```

Run it in the foreground (seconds to a minute), only when no `material-daily.sh` is alive, and
never with the same queries the daily run just spent. It is a broker of the frontier's backlog,
not a second daily loop.

On a link-rich Habr post the loop must not stop at the headline: `run` already fetches the
comment tree and queues up to `links_per_item` outbound links, which is where the real repositories
and model cards live. A day that read only titles is a day with `comments_fetched: 0`; check it
under `last_run.counters` in `msft material status --json`, and if the fetch itself failed use
`msft material retry <URL>` + `run`, never `add` (a row already exists and `add` is a no-op).

### State: HARVEST

Read the run's own record, not the process:

```bash
.venv/bin/msft material report                    # today's one line
.venv/bin/msft material status --json             # fetched / packed / distilled / memorized
tail -20 "out/weekday/$(date +%F)/material-"*.out
```

- `distilled > 0` and `memorized == distilled` → set both flags, go **TALK** (or **IDEA**).
- `packed > 0, distilled == 0` → the agent step did not finish (killed at 1500 s, an `at` crash,
  a 242 KB pack). Run only that step detached:
  `setsid nohup .venv/bin/msft material distill > … 2>&1 &`, and ⏸ end the tick.
- `distilled > memorized` → `setsid nohup .venv/bin/msft material memorize > … 2>&1 &`.
- `error` rows for a known-flaky site (three Habr rows on 2026-11-17 were a daemon restart):
  `msft material retry --dry-run`, then `msft material retry` — never a hand-written `UPDATE`.
- `items kept == 0` and no error: the brief matched nothing today; that is a TALK trigger, not a
  second sweep with the same queries. Record the number and move on.

The backlog is cross-day on purpose: `distill` drains ≤ 10 items / ≤ 100 000 bytes per run and
the rest wait. A day whose distill was killed is tomorrow's first pack, not lost work.

### State: TALK — one chat question a day

The pipeline asks chat sites only what a `note` seed tells it to. So the day's question is a
committed line in `configs/material.yaml`, not an ad-hoc call: the answer then becomes an item,
is scored, packed, distilled and memorised like every other page. Start TALK only when
`pgrep -af material-daily.sh` is empty and the pipeline has no `packed` row waiting — a `run`
that lands mid-distill rewrites the pack under the agent.

1. Choose **one** question, from today's `experiments.md`, the kanban `Backlog`, or a gap the
   notes name. One sentence, answerable, about *this* model: format compliance, NER/terminology,
   proofreading, constrained decoding, quantization, throughput on 2 × 16 GB.
2. Rotate the site: `grok` → `deepseek` → `qwen` → `google-ai` → `claude` (all are chat sites in
   `webbridge.py sites`; chat sites drive the owner's logged-in Chrome, so one ask a day, never a
   burst).
3. Append under `seeds:` in `configs/material.yaml`:

```yaml
  # Weekday questions (2026-12-01): one per day, pruned once answered.
  - {kind: note, site: grok, value: "Which constrained-decoding approach keeps a 4B Qwen model's JSON keys exact without fine-tuning?"}
```

4. Then, detached or in the foreground (it is one query):

```bash
.venv/bin/msft material seed
.venv/bin/msft material run --limit 1 --site <site>
```

`seed` dedupes on `(kind, value, site)`, so re-running is free; `run --limit 1` executes the one
candidate. The answer lands as an item and joins the next pack; the note appears in the wiki after
`distill`/`memorize`.

Keep the block to the last ≤ 7 questions. A question answered and distilled may be pruned — its
candidate and item rows stay in `material.db`, so nothing is re-asked. A question that keeps
paying is not pruned; it becomes a permanent seed with a comment saying why.

**Do not** bypass the pipeline with a direct `webbridge.py ask` and a hand-written note: a note
file without a `distilled` row is an orphan, and the next `memorize` cannot see it. A direct ask
is acceptable only as a same-day second opinion, saved under `out/weekday/<date>/` and cited as
evidence — never as a wiki note.

### State: IDEA — one item a day, as a board row with a plan

Read the day's new notes (`docs/material/notes/<today>/`), the distiller's prose in
`experiments.md`, and `msft experiments catalog`. Then file **at most one** item:

```bash
at kanban add --title "…" --description "<128 chars: lever + stopping number>" \
  --keywords "sym1, path/to/file.py, concept" \
  --plan docs/plans/<T>-<slug>.md
```

- **The board row is the record and the only queue.** A proposal that is not a row does not exist;
  `experiments.md` is read, never filed, and `msft experiments add` is not this state's job.
- **Every row carries a plan file.** `--plan` (or `--keywords` with no plan) creates the skeleton —
  Keywords, Goal, Time, Steps, Done when — and a planner run fills it. `at kanban lint` enforces
  the shape and refuses a row whose plan does not resolve, so an unfilled plan stops the kanban
  loop at LINT rather than producing work nobody specified.
- **`--description` is capped at 128 characters** — the lever and the stopping number live in the
  plan; the row carries a summary that fits.
- **An experiment-shaped item names the catalog recipe in its plan**: the recipe, the hypothesis
  and the `est_minutes` it was costed at. WINDOW executes it (below). The catalog stays the
  allow-list, so a row naming a recipe the catalog does not have cannot run, whatever it says.
- Dedupe against `at kanban list` first; update an existing row rather than adding a near-copy. A
  task that is not worth a GPU hour is still a row — the kanban loop works those on a laptop.

If the day produced nothing worth acting on, write `IDEA: nothing — <why>` in the journal. An
empty day is a real result; a fabricated task is not.

### State: WINDOW — 13:00–14:00, the only GPU hour

Enter when `date +%H%M` is between `1300` and `1400`, and only if `window.started` is null.

Preconditions, all of them:

```bash
.venv/bin/msft remote status --execute       # a `GPU:` line, pending 0 running 0
pgrep -af 'experiments-daily.sh' || true      # no drain already alive
at kanban next                                # the row this window works
.venv/bin/msft experiments list               # rows already queued (execution, not the record)
```

The window works a **board row**, not an empty queue: take the oldest `Backlog` row whose plan
names a catalog recipe and whose `est_minutes ≤ 30`, mark it `In Progress`, and queue exactly that
recipe — the queue row exists only to carry the job through the allow-list and the worker:

```bash
at kanban status <ID> In Progress
.venv/bin/msft experiments add <recipe> --hypothesis "<ID>: <one line from its plan>"
```

Then start the drain with a hard 55-minute watch — `--budget 0` means "drain the cheap rows", and
the time budget is the window's real limit:

```bash
MSFT_EXPERIMENTS_BUDGET=0 MSFT_EXPERIMENTS_TIME_BUDGET=3300 \
  setsid nohup bash scripts/experiments-daily.sh \
  > "out/weekday/$(date +%F)/window-$(date +%H%M).out" 2>&1 < /dev/null &
```

It starts the cheapest row, watches it, records the verdict, and starts the next until the watch
or the queue ends. `sync` does not queue from notes any more: a note that still carries
`experiment_job:` is counted as `notes_ignored` and named on stderr (T41), because the board row is
what describes work. A row already in the queue from the old path is queue-only.

If no board row names a recipe that fits the hour, or the cheapest one is `> 30 min`, do **not**
substitute an ad-hoc job: write `WINDOW: skipped — <why>` and leave it for the weekend. No `GPU:`
line, or `pending`/`running` not zero → **HEAL**; if not healed in two ticks, skip the window and
journal why.

Store `window.started`. End the tick (⏸) — the script is the watcher.

### State: CLOSE (first tick after 14:00)

The window is over; account for it, do not extend it.

1. Read the last line of `out/weekday/<date>/window-*.out` — the tick's one-line summary — and
   `.venv/bin/msft experiments report`.
2. For every `failed` row: `msft experiments list --status failed`, read `log_path`, then
   `msft remote logs --job <id> --wait --execute`. A row marked `watch timed out` is honest, not
   broken: the box may still be running it, and the next tick checks again.
3. `ls -la out/*.gguf` for any row that quantized, and compare the size against the model — a
   516 MB file is the 0.8B model whatever it is called.
4. Write each verdict back to its **board row**: `at kanban status <ID> Done` for a green run,
   `Blocked` with the rc and the log tail for a red one, and the numbers appended to the row's plan
   under `## Result`. Then record the verdicts in `window.rows` and the journal, set
   `window.finished`, and go to **IDEA** and **COMMIT**. A job that produced an adapter is not a
   weekday deliverable; arming it for the weekend arena is.

The window is for **cheap, known recipes**: data-build 0.1 min, smoke-quantize 0.2, eval-4b-gates
0.4, smoke-merge 0.6, verify-4b 0.8, smoke-train 3.0, short-4b-train 3.0 (measured derivations in
`configs/experiments/catalog.yaml`). A train→merge→quantize→export→arena chain does not fit an
hour and is a weekend campaign item, not a weekday window — say that once, in the journal, rather
than discovering it at 13:59.

### State: HEAL

| symptom | action |
| --- | --- |
| `material: another run holds the lock` | a run is in flight; nothing to do, check next tick |
| `webbridge` exit 1 / `extension not connected` | `python3 ~/tunnelstack/src/webbridge.py sites`; report, no retry loop |
| site rows `error` (502, deploy) | `retry --dry-run`, then `retry`; one retry per row |
| `distill` wrote no note, `packed` stays | read the `at` tail; a 128 KiB pack or killed agent; re-run detached |
| `memorize` 200 but wiki unchanged | check `MSFT_MEMORY_URL` / token; stderr names the page |
| no `GPU:` line | `timeout 900 msft remote deploy --execute`, re-check; two red → no window |
| queue row `failed` rc≠0 | `experiments list --status failed`, `log_path`, `remote logs --job` |
| `config not committed` row `skipped` | commit the config, `experiments add <recipe>` again |
| `notes_ignored` > 0 after `sync` | a note still carries `experiment_job:`; nothing was queued — file the board row, or ignore it |
| `/workspace` < 10 GB free | report, no window, **STOP** |
| unexpected file in `git status` | do not commit it; name it in the journal |

A dead `at serve --daemon` means `at`-delegated distill never runs:

```bash
pgrep -f 'at serve --daemon' || (at serve --daemon >/dev/null 2>&1 &)
at loop list                     # a paused loop stays paused until resumed
```

### State: COMMIT

```bash
git status --porcelain
```

- **Docs and `configs/material.yaml` only** → commit directly:
  `docs(material): <what the day's reading changed> — <the one number>`.
  The question-of-the-day line and the board row belong to this commit.
- **Code, tests, or another config changed** → gate first, never piped:

```bash
bash scripts/guard.sh --allow-dirty > /tmp/mat-guard-$(date +%H%M).out 2>&1; rc=$?
```

  `rc=0` → commit, re-run `bash scripts/guard.sh` clean, then push, and only on `main`. `rc≠0` →
  do not commit code; journal `GUARD RED: <first failing line>` and fix it next tick.
- Nothing changed → nothing to commit. Never commit an `out/` artefact or `docs/material/`.

### State: JOURNAL

Append under `## Ticks` in `docs/run-<date>.md`, one line, real numbers:

```
- <HH:MM> — <material|talk|idea|window|idle> — <items kept/distilled, chrF or gate counts, rc> — next: <action>
```

Example shape, not a measurement:
`- 13:41 — window — 3 rows (data-build 0.3, smoke-train 166 s rc=0), 1 fails (no predictions) — next: arena Saturday`.

### State: REPORT

Print exactly one line:

```
MAT <HH:MM> — <quiet|collected|harvested|talked:<site>|idea:<id>|window:<n>|idle> — <one sentence with the number> — next: <action>
```

Stop conditions:

- Weekend (`date +%u` ≥ 6) → `MAT: weekend — experiments-loop.md owns today`; stop scheduling.
- Three consecutive ticks with the same hard failure and nothing running → `MAT: STOPPED — <why>`;
  in dynamic mode `ScheduleWakeup` with `stop: true`; a fixed-interval `/loop` must be cancelled
  by the user.
- After 20:00 → quiet tick, do not start collection; let the next weekday morning start it.
- Otherwise ⏸ end the tick.

## What a good weekday looks like

- One collection run, drained to `memorized`, with the `report` line in the journal.
- One chat question asked, distilled into a note, and the question line pruned or promoted.
- At most one board row a day, with a plan file, a stopping number and its verdict written back.
- The 13:00 window used on cheap recipes, or honestly skipped with the reason.
- A tree with nothing untracked that the owner did not make.
