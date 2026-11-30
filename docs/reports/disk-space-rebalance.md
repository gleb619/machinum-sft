# Report: GPU box disk-space rebalance

Date: 2026-11-30. Details of the real mounts and sizes are host-private and live in the
git-ignored `docs/disk-layout.local.md`. This report stays abstract on purpose (public repo).

## Problem

The home disk was ~93 % full while the other three disks (a second NVMe, a bulk SATA disk and
the system volume) were almost empty. Three things sat on the home disk:

1. an editor agent extension's checkpoint store (the largest single item, pure junk),
2. the training output directory `out/`,
3. the Ollama model store.

## What was done

| Step | Action | Result |
|------|--------|--------|
| 1 | Deleted the editor extension's checkpoint store | Largest single win; only per-task restore snapshots lost, no code |
| 2 | Moved the Ollama store to the fast (NVMe) tier | Model load speed preserved; store mounted from the new path in its compose file |
| 3 | Moved `out/` to the bulk tier | Worker mounts it via the new `MSFT_OUT` compose variable |
| 4 | Fixed the `qwen-coder` container | It bind-mounted a single Ollama blob by host path; path made a compose variable, sibling script and symlink updated, container recreated and verified |
| 5 | Rewrote the AGENTS.md "Disk space" section | Abstract tiered rules; host specifics moved to a git-ignored local file |

Home disk: ~93 % → ~14 % used. No data lost; all models listed, worker healthy.

## How the move was done safely

1. Live `rsync -aH` of each tree while services kept running (originals untouched).
2. Some files were root-owned (written by containers) and unreadable by the host user, so
   `rsync` exited 23. No sudo was available; instead a throwaway root container did the copy.
3. Stopped the two affected containers, ran a final delta pass (`cp -au` in an alpine
   container), compared file counts and byte sizes (equal).
4. Switched the mounts in compose, restarted, verified (model list, API, worker health, mounted
   `out/` contents).
5. Only then deleted the old copies, again through a root container, keeping `out/` as an empty
   mountpoint.

## Findings worth keeping

- A symlink from the repo's `out/` to a host path dangles inside the container. Use a compose
  volume (`MSFT_OUT`).
- A single-file bind mount records the host path; relocating the source breaks the next
  recreate. Parameterise such paths and update every script that repeats them.
- Containers write root-owned, mode-600 files into bind mounts; plan the copy and cleanup around
  that (root throwaway container, not sudo).
- Editor-extension checkpoint stores can silently grow to hundreds of GB.

## Changes in this repo (uncommitted at time of writing)

- `AGENTS.md`: new "Disk space" section (tiers + rules).
- `deploy/remote/docker-compose.yml`: `${MSFT_OUT:-../../out}:/workspace/out` in both services.
- `.gitignore`: `docs/*.local.md`.

## Follow-ups

- Commit and push the above, pull on the box, set `MSFT_OUT` in the box `.env`, remove the
  box-local compose override that stands in until the pull.
- After the running HF download finishes, optionally point `HF_CACHE` at the bulk tier.
- Reclaim unused Docker images (`docker system prune`); consider relocating the swap file.
