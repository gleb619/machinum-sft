#!/usr/bin/env bash
# heavy-run.sh: run a CPU-heavy command (test suite, install, build) under a shared
# N-slot lock with low CPU/IO priority, so concurrent agents/loops queue instead of
# stacking and thrashing the machine. Lock dir is shared across repos on purpose.
#   usage: scripts/heavy-run.sh <command> [args...]
#   env:   HEAVY_SLOTS (default 2), HEAVY_LOCK_DIR (default /tmp/heavy-tests),
#          HEAVY_WAIT_SECS (default 3600; after this long without a free slot, log one
#          stderr line and run the command anyway, so a stale holder never deadlocks),
#          HEAVY_RUN_HELD (set automatically; nested calls run directly, no deadlock)
set -u
if [ -n "${HEAVY_RUN_HELD:-}" ]; then exec "$@"; fi
slots="${HEAVY_SLOTS:-2}"
dir="${HEAVY_LOCK_DIR:-/tmp/heavy-tests}"
mkdir -p "$dir"
wait_secs="${HEAVY_WAIT_SECS:-3600}"
case "$wait_secs" in '' | *[!0-9]*) wait_secs=3600 ;; esac
export HEAVY_RUN_HELD=1
start=$SECONDS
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
  if [ $((SECONDS - start)) -ge "$wait_secs" ]; then
    echo "heavy-run: no free slot after ${wait_secs}s, running without lock: $*" >&2
    exec nice -n 10 ionice -c3 "$@"
  fi
  sleep 2
done
