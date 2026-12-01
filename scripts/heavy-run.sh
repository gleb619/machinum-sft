#!/usr/bin/env bash
# heavy-run.sh: run a CPU-heavy command (test suite, install, build) under a shared
# N-slot lock with low CPU/IO priority, so concurrent agents/loops queue instead of
# stacking and thrashing the machine. Lock dir is shared across repos on purpose.
#   usage: scripts/heavy-run.sh <command> [args...]
#   env:   HEAVY_SLOTS (default 2), HEAVY_LOCK_DIR (default /tmp/heavy-tests),
#          HEAVY_RUN_HELD (set automatically; nested calls run directly, no deadlock)
set -u
if [ -n "${HEAVY_RUN_HELD:-}" ]; then exec "$@"; fi
slots="${HEAVY_SLOTS:-2}"
dir="${HEAVY_LOCK_DIR:-/tmp/heavy-tests}"
mkdir -p "$dir"
export HEAVY_RUN_HELD=1
while :; do
  i=0
  while [ "$i" -lt "$slots" ]; do
    exec 9>"$dir/slot$i.lock"
    if flock -n 9; then
      exec nice -n 10 ionice -c3 "$@"
    fi
    exec 9>&-
    i=$((i + 1))
  done
  sleep 2
done
