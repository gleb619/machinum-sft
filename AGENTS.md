# AGENTS.md — rules for anyone (human or agent) changing this repo

This repo drives real GPU time on a real machine. A wrong assumption costs an hour, not a test
run. Read this, then read `docs/memory.md` (traps and their fixes) and `docs/handoff.md` (the
working loop) before touching `src/msft/{train,merge,quantize,worker,deploy}.py`,
`deploy/remote/`, `scripts/`, or any `configs/*.yaml`.

## Non-negotiables

1. **One source of truth.** Code lives here, is committed here, and reaches the box by
   `git pull` into `~/WORKSPACE/machinum-sft`. Never edit code directly on the box, never copy
   files over, never keep a second checkout. The container bind-mounts the repo; that is the
   only sync mechanism.
2. **`scripts/guard.sh` before every merge.** `ruff` → `pytest` → `wrkflw validate` → `wrkflw
   run --runtime emulation`. Never merge a branch whose CI is red, local or on GitHub. `GUARD
   OK` is the only acceptable green.
3. **Never install into a running container as the fix.** The writable layer is reverted by the
   next `docker compose up`. Anything a run needs goes into `deploy/remote/Dockerfile`, and you
   then verify with the exact command in `docs/memory.md` → "The container's writable layer is
   disposable".
4. **Never hand-write a chat template.** The GGUF carries the tokenizer's own `chat_template`.
   A hand-copied one (this repo shipped Gemma's `<|turn>` to a Qwen model) makes the model
   narrate its reasoning instead of answering.
5. **Send `think: false`.** Qwen3.5 defaults to thinking. Any client, script or test that talks
   to the exported model must set it, or every reply is a reasoning transcript.
6. **`rc=0` is not proof.** Verify the artifact: `ls -la out/*.gguf`, compare against the
   expected size (Q4_K_S ≈ 30 % of f16; a 4B Q4 file is ~2.5 GB), and load the tokenizer before
   declaring success. A 516 MB `model-4b.gguf` was once a 0.8B model with the right filename.
7. **A CPU run is a bug.** The generated train script refuses without CUDA or when the model
   lands on `cpu`. Do not "fix" that by setting `MSFT_ALLOW_CPU=1` in a job; find why the GPU
   is missing.
8. **No secrets in the repo, ever.** Hosts, keys and tokens live in `configs/worker.local.yaml`
   (git-ignored) or the environment. Docs must not contain hostnames, IPs or usernames with
   credentials; `[REDACTED]` is the convention for a key that must be mentioned. Do not
   `printenv` an API key into any output.

9. **Only a fully working `main` is pushed.** `main` may be pushed only when the gate it
   carries is green on that exact commit: `scripts/guard.sh` → `GUARD OK` here, and `typecheck` +
   tests + `ci:local` in the pipeline repo. No "push now, fix on main later", no pushing a branch
   and repairing it after the fact, no red `main` on the remote — a red `main` is worse than an
   unpushed commit, because everyone else builds on it. Force-push is allowed only to replace a
   broken remote `main` with a verified local one, and then only with `--force-with-lease`.
   Everything else stays local until it is green.

## How to change things

- **New behaviour → test first-ish, not last.** `pytest -q` must stay green; `ruff check .` is
  part of the gate. 100-column lines.
- **Configs are data, code is code.** A new model = a new `configs/<model>.yaml`; do not fork
  the training script per model.
- **Every number in docs must come from a real run** with the command that produced it. Do not
  write "should be fast" — write `166 s`, and say which stage ate the time.
- **When a run fails, fix the cause and add the check that would have caught it** (a test, an
  assertion, a guard line, a sentence in `docs/memory.md`), in the same commit.
- **Commits:** Conventional Commits (`fix(merge): …`), no merge commits, no `git stash`, no
  `git reset`. Push to `origin main` when the guard is green.
- **Before queueing work on the box:** `msft remote status --execute` must print a `GPU:` line,
  not a `WARNING:`. If it warns, stop.
- **Plan work on the `at kanban` board: `docs/kanban.md` is the one backlog (`at kanban next` /
  `status`), not a second list in docs or an issue tracker.**

## Rules

- **You are not alone.** Focus on your task and ignore other agents' errors — but never silently: register each observed error/broken test as a kanban task via the `at` kanban feature (`at kanban add --title "..." --description "..."`) for the owner, and keep working on your own slice.
- **`at` feedback is for `at` itself only.** Log every bug/friction/idea about the `at` agent tool via `at feedback add -k bug|improvement "<text>" -T <tags>` (tags AFTER the text; variadic `-T` swallows it), one entry per issue, with evidence (command, output, error string). File immediately, never ask permission. Suspicion is enough — no reproduction or root cause needed; do not investigate or patch. Check `at feedback list` first to update an existing entry instead of duplicating. Filing is not a deliverable: it never replaces your own task.
- **Project improvements go to kanban.** If you see a way to improve machinum-sft (code, docs, process, decisions), register a kanban task via the `at` kanban feature — not in `at feedback`. Self-improvement loop: notice → register → keep working; never silently work around or leave it unrecorded.
- Minimal texting, save tokens.
- **Work in English.** Code, comments, commit messages, docs, reports and conversation stay in English. Use another language only when the user explicitly instructs it.
- Web fetch / external facts: run the tunnelstack WebBridge CLI — `python3 ~/tunnelstack/src/webbridge.py sites` to list sites, then `ask|search|extract <site> "<arg>" [--json]` (path override: `AT_WEBBRIDGE`). Prefer api/rss-backed sites (github, habr, hf — no browser needed); chat sites (google-ai, deepseek, qwen) drive the owner's logged-in Chrome, use sparingly. Exit 1 = run failed, continue on your own knowledge.
- **No git mutations** (commit/push/reset/rebase) unless asked.
- **NEVER** `git stash` or `git reset` (any mode) without explicit approval - working tree is load-bearing.
- **NEVER** add `Co-Authored-By` or AI-attribution trailers to commits/PRs.

## Concurrency & load

The box is shared by several agents and `at compose --loop` runners; unthrottled test runs
saturate it (load 20-30, fork/exec storms) and timeouts under load cause retries and more load.

- Run the gate, full test suite, installs and builds through the shared wrapper:
  `bash scripts/heavy-run.sh bash scripts/guard.sh --allow-dirty` (2 slots shared across repos via
  `flock`, `nice -n 10`, `ionice -c3`; `HEAVY_SLOTS` / `HEAVY_LOCK_DIR` override). Loops: use it as
  `--test-cmd`, e.g. `--test-cmd "PYTHONPATH=src bash scripts/heavy-run.sh bash scripts/guard.sh --allow-dirty"`.
  Nested calls run directly, so wrapping an already wrapped command cannot deadlock.
- Prefer a narrow run while iterating: `nice -n 15 .venv/bin/pytest tests/test_x.py`. pytest runs
  single-process here (no xdist); do not add `-n` or watch/coverage plugins to `addopts`.
- Call `.venv/bin/python` / `.venv/bin/pytest` directly, not the pyenv shims (each shim call forks
  several shell processes). `scripts/guard.sh` already does this.
- Worktrees: symlink `.venv` (never reinstall per worktree); when a install is unavoidable use
  `pip install --prefer-binary` through the wrapper so the shared pip cache is hit.

## Disk space (GPU box storage is tiered — use every tier)

Bulk data (training output, model stores, caches) must never pile up on the home/system disk.
A full home disk once stalled the whole box while other disks sat nearly empty. The concrete
mounts, sizes and env values for *this* box are host-private: they live in the git-ignored
`docs/disk-layout.local.md` (create it from your own `df -h` / `lsblk`; never commit it, never
paste mounts, hostnames or capacities into tracked files or commit messages).

Tiers (map them to real mounts in the local file):

| Tier | Put here |
|------|----------|
| **home** | code, dotfiles, small caches. Keep under ~70 % full. No bulk data. |
| **fast** (NVMe) | Docker data-root, model-serving stores (load speed matters), hot working sets. |
| **bulk** (cheap/slow) | training output, old checkpoints, dumps, archives. |

Rules:

1. **`out/` goes on the bulk tier** via the `MSFT_OUT` compose variable (mounted at
   `/workspace/out`; default is `./out`). Never symlink `out` to a host path: the symlink dangles
   inside the container. Same pattern for `HF_CACHE`.
2. **Check free space before every run** (`df -h` on the output and cache mounts). Training needs
   roughly 2x the merged model (adapter + merged + gguf). Below ~100 GB free: stop and clean.
3. **Prune per-run artifacts, keep the winner.** After a run is evaluated, delete its
   `checkpoints/` and superseded `merged-*` dirs; keep adapter, final `.gguf`, eval files.
4. **HF cache** grows without bound: delete models of finished experiments
   (`huggingface-cli delete-cache`) or point `HF_CACHE` at the bulk tier.
5. **Docker:** `docker system prune` (never `-a` during a running job) when reclaimable space is
   large. Build cache is disposable.
6. **Editor extensions can hoard disk** (e.g. agent checkpoint stores under the editor config
   dir). Audit `du -sh` on the editor config dir periodically; disable or purge checkpoints.
7. **Relocating data used by a container** — never `mv` or `--delete` a directory a running
   container mounts. Copy live (`rsync -aH`), stop the container, run a final delta pass, switch
   the mount in compose, verify, and only then delete the source. Root-owned files (written by
   containers) are not readable by the host user: copy/delete them through a throwaway root
   container (`docker run --rm -v src:/src:ro -v dst:/dst alpine cp -au /src/. /dst/`), no sudo.
8. **Bind-mounting a single file** (e.g. a model blob) records its host path in the container.
   After a relocation the old path is gone and the container fails to recreate. Reference such
   paths through a compose variable with a default, never a hard-coded absolute path, and update
   every sibling script that repeats it. Recreate the container to confirm it survives a restart.

## Definition of done for a model run

```
msft remote status --execute          # GPU line, queue empty
job logs                              # train/merge/quantize rc=0 with timings
ls -la out/*.gguf                     # size matches the model, not the last one
bash scripts/ollama-export.sh …       # model appears in `ollama list`
msft eval --predictions …             # gates green on hand-checked cases
```

Miss any line and the run is not done — it is a job that exited 0.
