# Kanban loop — work `docs/kanban.md` through `at`

```
/loop 30m docs/kanban-loop.md
```

State-machine prompt for an agent that works this repo's board, `docs/kanban.md`, through the
`at` CLI (`at kanban` + `at compose`). It never edits the board or code by hand. Cycle:
**check → lint → poll → prepare → run → review → report**. When the board is drained the loop
stops and cancels its own schedules. Feed this file as the prompt on every tick; one tick =
advance the machine to a tick boundary (⏸), then end the turn.

This file is the stock template from `at kanban loop`, adapted to this repository: the gate is
`scripts/guard.sh` (not biome + vitest), the worktree gets a symlinked `.venv` so the gate can
run, and GPU work is out of scope. `at kanban loop --force` would overwrite the adaptation —
do not run it here.

## What `at kanban init` and `at kanban loop` do

`at kanban init` scaffolds a **new** board: the legend, the nine-column task table
(`ID | Status | Title | Description | Priority | Channel | Blocks | Blocked By | Plan File`), and
three companion docs beside it — `<board>-loop.md`, `<board>-feeder-loop.md` and
`<board>-compose.md`. It refuses to overwrite an existing board without `--force`, and `--force`
would erase every row. **This repository already has a board, so `init` is not a tool to run
here.**

`at kanban loop` does only the doc half: it writes the three companion files *when missing* and
never overwrites without `--force`. `at kanban lint` is the board's contract (nine columns,
unique IDs, legend statuses, plan files resolve, each plan has `## Time` and the required
sections); it exits non-zero on a violation. The board was made lint-clean on 2026-11-29 by
giving T14 its own plan file — before that, the loop would have stopped at LINT on tick one.

## Commands

Substitute these wherever the prompt says `<TEST>` / `<GATE>` / `<PLAN>`:

| Name | Command | Where |
| --- | --- | --- |
| `LINT` | `at kanban lint` | the board |
| `TEST` | `PYTHONPATH=src bash scripts/guard.sh --allow-dirty` | the task worktree |
| `GATE` | `bash scripts/guard.sh` | clean `main`, after a merge |
| `PLAN` | `at -t 1 -p "<fill the plan file>"` | detached |

`TEST` and `GATE` are the same gate. Two things make it work in a worktree, and both are needed:

- `--symlink .venv`, because `.venv` is git-ignored and a fresh worktree has none; `guard.sh`
  prefers `$REPO_ROOT/.venv/bin/{ruff,pytest}` and falls back to `PATH`.
- `PYTHONPATH=src`, because the venv's editable install points at **main's** `src` — without it a
  worktree's pytest imports the wrong tree and passes on code the agent did not write.

## Rules

- Never edit the board or a source file by hand. Board changes only via `at kanban`; code only
  through `at compose`. Plan files are docs: `at kanban add --plan` creates the skeleton, a
  planner run fills it.
- Never `git stash`, `git reset` or `git rebase` by hand. The only rebase is `at compose --merge`,
  which rebases the task branch onto `main` and fast-forwards after the gate.
- Never push from this loop unless `GATE` has just printed `GUARD OK` on `main` — no red `main` on
  the remote, no "push now, fix later" (`AGENTS.md` rule 9). Never force-push.
- No `Co-Authored-By` or AI-attribution trailers in commits.
- **No GPU work in this loop.** A task whose `Done when` needs the box belongs to
  `docs/experiments-loop.md`; mark it `Blocked` via `at kanban status <ID> Blocked` and journal
  why. This loop never signals a job, never sets `MSFT_ALLOW_CPU=1`.
- One `at compose` job at a time, named `loop`. No plan-then-do: the single tier-2 implementer is
  the default.
- Touch only what the task needs; other agents may be editing other rows. Ignore unrelated
  failures, but never silently — register each as a board row.
- Reports are terse and in English; the journal carries the detail.

## State machine

```
CHECK ─► LINT ─► POLL ─► PREPARE ─► RUN ─► REVIEW ─► REPORT ─► ⏸
  │ job running  │ violations │ drained
  ▼ ⏸ one line   ▼ STOP       ▼ STOP
```

### State: CHECK

```bash
at compose jobs
```

- Job `loop` is `running` → `at compose logs loop -n 20`, report one line, ⏸ end the tick. Never
  start a second job.
- If the loop was started with a stop time ("stop after HH:MM") and the clock is past it: start no
  new job, let a running one finish, then `CronList`, `CronDelete` every job referencing this file
  (`ScheduleWakeup` with `stop: true` in dynamic mode), **STOP** (`LOOP: TIME WINDOW`).
- Otherwise → **LINT**.

### State: LINT

`at kanban lint`. Exit non-zero → report every violation verbatim and **STOP**
(`LOOP: BOARD INVALID`). A violation is a board defect, not a task to skip: the usual fix is a
plan file (`at kanban add --id <ID> --plan docs/plans/<slug>.md` when absent, a planner run when
it is a legacy plan without sections), and it is done deliberately, not by a compose run.
Green → **POLL**.

### State: POLL

`at kanban next`. It prints `No executable task found.` → **STOP** (`LOOP: BOARD DRAINED`).
Otherwise note the task `ID` → **PREPARE**.

### State: PREPARE

Compose needs a plan file with `## Keywords` and a `## Time` section carrying `Planned`.

```bash
at kanban show <ID> --with-plan
```

- No plan file, or a legacy plan without the sections → create the skeleton
  (`at kanban add --id <ID> --plan docs/plans/<slug>.md`), then dispatch a planner detached:
  `at -t 1 -p "Fill docs/plans/<slug>.md from the board row <ID> of docs/kanban.md: Keywords, Goal,
  Steps as checkboxes, Done when with a command and its expected output, Planned >= 2m per step.
  Do not commit. Report the file path."` and ⏸ end the tick. Next tick re-checks.
- Keywords weak or absent → `at kanban add --id <ID> --keywords "sym1, path/to/file.py, concept"`
  (existing keywords are never rewritten; missing ones are inserted).
- `Planned` present → `at kanban estimate <ID>` (writes `Estimated`; never edit it by hand).
- Ready → **RUN**.

### State: RUN

One detached job, three tasks at most:

```bash
at compose --loop --worktree --merge --max-tasks 3 --stop-on-fail \
  --symlink .venv \
  --test-cmd 'PYTHONPATH=src bash scripts/guard.sh --allow-dirty' \
  --background --name loop
```

⏸ end the tick. The job claims a task → implements it in `../machinum-sft-<id>` on `feat/<id>` →
runs the gate → merges into `main` → claims the next. The next tick enters **CHECK**.

Never add `--parallel`: one card, one checkout, one gate. Never pass `--plan-then-do` unless a
task's plan is genuinely contested — it triples the agent runs.

### State: REVIEW

Entered on a tick where `at compose jobs` shows `loop` has exited.

- **Row `In Progress`** (the job died mid-task): restart the exact **RUN** command once; compose
  resumes from its saved state. A second exit on the same task → read
  `~/.at/compose/<id lowercase>/outcome.md`, report the cause, and leave the row for a human.
- **Row `Blocked`**: read `outcome.md`, including any `## Root cause`. One retry is allowed via
  `at kanban status <ID> Backlog`; a second block leaves it blocked.
- **Compose state `DONE` but the branch never landed**: do not merge by hand. Restart the exact
  **RUN** command once; `--merge` completes the rebase and fast-forward. Still unmerged after a
  second exit → report the worktree path (`../machinum-sft-<id>`) and leave it for the owner.
- **Row newly `Done`**: the gate that mattered ran in the worktree; verify `main` itself:

```bash
git switch main && git status --porcelain      # must be empty
bash scripts/guard.sh                           # GUARD OK, never piped
```

  If the merge changed `pyproject.toml`, install the deltas first —
  `.venv/bin/pip install -e '.[dev]'` on the host, never in the container. A failure counts
  only when it is new: re-run the failing
  command at the pre-merge commit (`git stash` is forbidden; use a temporary worktree or
  `git show HEAD~1:<file>` to compare). Pre-existing → `at feedback add -k bug "<test>
  pre-existing on main: <output tail>"` and continue; new → `at feedback add -k bug "<ID> broke
  main: <output tail>"` and **STOP** (`LOOP: MAIN BROKEN`).
- A merged task that touched `src/msft/{train,merge,quantize,worker}.py` is not verified until the
  box runs it; journal one line pointing at the weekend loop rather than signalling anything here.

Then → **REPORT**.

### State: REPORT

At most five lines: tasks Done / Blocked / running this session, and consumed vs planned
(`at bridge usage summary`). Then → **POLL** (a new task may be executable) or ⏸.

Append one line to `docs/run-<date>.md` under `## Ticks`:

```
- <HH:MM> — kanban — <ID done|blocked|running, guard result> — next: <action>
```

Commit board and plan changes with the journal:
`docs(kanban): <ID> <what> — <the one number>`; code commits belong to compose, not to you.

### State: STOP

Terminal. Print one signal: `LOOP: BOARD DRAINED`, `LOOP: BOARD INVALID`, `LOOP: MAIN BROKEN`,
`LOOP: TIME WINDOW`.

1. `CronList`, then `CronDelete` every job whose prompt references this file.
2. In dynamic mode, `ScheduleWakeup` with `stop: true`. Never schedule another wakeup or
   `CronCreate`.
3. Print `loop stopped — <signal>, removed cron ids: <ids|none>` and end the turn.

A fixed-interval `/loop 30m` owned by the harness cannot be stopped from inside the agent; tell the
user to cancel it (Ctrl+C or `/loop` cancel). A tick that still fires finds a drained board and
stops again, which is safe but is not what a stop asked for.

Resume by restarting `/loop` after new rows are added (the feeder loop and the two experiment
loops are the feeders).

## Safety

- Cheap by design: a drained board costs no agent runs; a tick with a running job only reads
  `at compose logs`.
- At most three tasks per job (`--max-tasks 3`) and `--stop-on-fail`, so the first red gate halts
  the batch instead of burning the day.
- `at compose stop loop` finishes the in-flight task and stops (resumable); `--force` kills now.
- `scripts/at-safe.sh` does not exist in this repo; one job at a time is the concurrency rule.
  `AT_MAX_CONCURRENT` stays at 6 as headroom for other projects, not so this loop can parallelise.
- Without an agent watching: `at compose --loop --worktree --merge --follow 60 --max-tasks 20
  --background --symlink .venv --test-cmd 'PYTHONPATH=src bash scripts/guard.sh --allow-dirty'`
  polls the board in one process.
