#!/usr/bin/env bash
# coder-lane (managed from machinum-sft/scripts/lane) — one entry point for the coder lane.
#
#   coder-lane.sh warm [llamacpp|vllm]    start the engine, wait for /health, report it
#   coder-lane.sh status                 what serves :5013, health, VRAM, uptime
#   coder-lane.sh stop                   stop both lanes and let go of the cards
#   coder-lane.sh switch <engine>        switch engines (lane.sh stops the other one)
#
# Both engines want both cards (~25 GB of 32 GB) and both bind :5013, so exactly one runs.
# The "one lane" rule stays in ~/WORKSPACE/lane.sh; this wrapper adds what a boot start
# needs: idempotency (warm on a healthy lane does nothing), a wait for the docker socket,
# a VRAM gate so it does not fight ollama, a lock against two starts, and one-line errors.
# CODER_LANE_DRY_RUN=1 prints the plan and touches neither docker nor the GPU (the offline
# test uses it).
#
# Measured cold starts on the box: llamacpp ~5 s, vllm 2m04s (52 s of weights + ~70 s of
# torch.compile and CUDA-graph capture). docs/lane.md carries the numbers and the cache
# experiment; scripts/lane/vllm-coldstart.sh measures them.
set -euo pipefail
export PATH="$HOME/BIN:/usr/local/bin:/usr/bin:/bin:${PATH:-}"

PROG=${0##*/}
USER=${USER:-$(id -un)}

say() { printf '[coder-lane] %s\n' "$*"; }
warn() { printf '[coder-lane] %s\n' "$*" >&2; }
die() { local rc=$1; shift; warn "$*"; exit "$rc"; }

CONF=${CODER_LANE_CONF:-$HOME/.config/coder-lane.conf}
if [ -r "$CONF" ]; then
  # shellcheck disable=SC1090
  . "$CONF" || die 2 "cannot read $CONF (shell syntax error there?)"
fi

PORT=${CODER_LANE_PORT:-5013}
ENGINE=${CODER_LANE_ENGINE:-llamacpp}
LANE_SH=${CODER_LANE_LANE_SH:-$HOME/WORKSPACE/lane.sh}
LLAMA_COMPOSE=${CODER_LANE_LLAMA_COMPOSE:-$HOME/WORKSPACE/qwen3-coder-dflash/docker-compose.yml}
VLLM_COMPOSE=${CODER_LANE_VLLM_COMPOSE:-$HOME/WORKSPACE/vllm-test/docker-compose.yml}
HEALTH_TIMEOUT=${CODER_LANE_HEALTH_TIMEOUT:-600}
DOCKER_WAIT=${CODER_LANE_DOCKER_WAIT:-120}
VRAM_WAIT=${CODER_LANE_VRAM_WAIT:-45}
BOOT_WAIT=${CODER_LANE_BOOT_WAIT:-180}
VRAM_IDLE_MB=${CODER_LANE_VRAM_IDLE_MB:-3000}
LOG=${CODER_LANE_LOG:-$HOME/.cache/coder-lane/warm.log}
DRY_RUN=${CODER_LANE_DRY_RUN:-0}
STATE_DIR=${CODER_LANE_STATE_DIR:-$HOME/.cache/coder-lane}
FORCE=0

log() {
  [ -n "$LOG" ] || return 0
  mkdir -p "$(dirname "$LOG")" 2>/dev/null || true
  printf '%s %s\n' "$(date -Is)" "$*" >>"$LOG" 2>/dev/null || true
}

usage() {
  cat >&2 <<'EOF'
usage: coder-lane.sh warm [llamacpp|vllm]   start the engine and wait for /health
       coder-lane.sh status                health, model id, per-card VRAM, uptime
       coder-lane.sh stop                  stop both lanes and free the cards
       coder-lane.sh switch llamacpp|vllm  switch engines
EOF
}

normalize() {
  case "${1,,}" in
    llama | llamacpp | gguf) printf 'llamacpp' ;;
    vllm) printf 'vllm' ;;
    *) return 1 ;;
  esac
}

container_for() { if [ "$1" = vllm ]; then printf 'vllm-coder'; else printf 'qwen-coder'; fi; }
have() { command -v "$1" >/dev/null 2>&1; }

run() {
  if [ "$DRY_RUN" = 1 ]; then
    printf '[dry-run] %s\n' "$*"
    return 0
  fi
  log "run: $*"
  "$@"
}

quiet() {
  if [ "$DRY_RUN" = 1 ]; then
    printf '[dry-run] %s\n' "$*"
    return 0
  fi
  log "run: $*"
  "$@" >/dev/null 2>&1 || true
}

health_code() {
  local code
  if ! have curl; then printf '000'; return 0; fi
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" \
    2>/dev/null) || true
  printf '%s' "${code:-000}"
}

health_ok() { [ "$(health_code)" = 200 ]; }

model_id() {
  local out
  out=$(curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null) || { printf 'n/a'; return 0; }
  printf '%s' "$out" | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("n/a")
    sys.exit(0)
print(",".join(m.get("id", "?") for m in d.get("data", [])) or "none")' 2>/dev/null ||
    printf 'n/a'
}

vram_used_mb() {
  local out
  have nvidia-smi || { printf '0'; return 0; }
  out=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) ||
    { printf '99999'; return 0; }
  printf '%s\n' "$out" | awk '{ s += $1 } END { printf "%d", s + 0 }'
}

vram_report() {
  if ! have nvidia-smi; then say "vram: n/a (no nvidia-smi on PATH)"; return 0; fi
  local line i used total
  while IFS=, read -r i used total; do
    say "vram gpu${i// /}: ${used// /}/${total// /} MiB"
  done < <(nvidia-smi --query-gpu=index,memory.used,memory.total \
             --format=csv,noheader,nounits 2>/dev/null) || say "vram: n/a (nvidia-smi failed)"
}

container_state() {
  if [ "$DRY_RUN" = 1 ]; then printf 'unknown'; return 0; fi
  have docker || { printf 'docker-missing'; return 0; }
  docker inspect -f '{{.State.Status}}' "$1" 2>/dev/null || printf 'absent'
}

uptime_for() {
  local started
  started=$(docker inspect -f '{{.State.StartedAt}}' "$1" 2>/dev/null) ||
    { printf 'n/a'; return 0; }
  # docker prints RFC3339Nano in UTC; strptime on the first 19 chars is version-proof
  python3 -c 'import sys, datetime as dt
t = dt.datetime.strptime(sys.argv[1].strip()[:19], "%Y-%m-%dT%H:%M:%S")
s = int((dt.datetime.now(dt.timezone.utc) - t.replace(tzinfo=dt.timezone.utc)).total_seconds())
print(f"{max(s, 0) // 60}m{max(s, 0) % 60:02d}s")' "$started" 2>/dev/null || printf 'n/a'
}

# Which engine holds the lane right now, by container (authoritative), else "none".
serving_engine() {
  local pair eng name
  for pair in "llamacpp:qwen-coder" "vllm:vllm-coder"; do
    eng=${pair%%:*}; name=${pair##*:}
    if [ "$(container_state "$name")" = running ]; then printf '%s' "$eng"; return 0; fi
  done
  printf 'none'
}

acquire_lock() {
  have flock || return 0
  mkdir -p "$STATE_DIR" 2>/dev/null || true
  exec 9>"$STATE_DIR/warm.lock" || return 0
  flock -n 9 || die 6 "another coder-lane start holds $STATE_DIR/warm.lock; see '$PROG status'"
}

wait_docker() {
  if [ "$DRY_RUN" = 1 ]; then return 0; fi
  if ! have docker; then
    die 4 "docker is not on PATH; install it or fix PATH in ~/.config/coder-lane.conf"
  fi
  local i=0
  while [ "$i" -lt "$DOCKER_WAIT" ]; do
    if docker info >/dev/null 2>&1; then
      [ "$i" -gt 0 ] && say "docker answered after ${i}s"
      return 0
    fi
    i=$((i + 1))
    if [ $((i % 15)) -eq 0 ]; then say "waiting for the docker socket (${i}/${DOCKER_WAIT}s)"; fi
    sleep 1
  done
  die 4 "docker did not answer within ${DOCKER_WAIT}s: check 'systemctl status docker' and 'id -nG'"
}

# A foreign GPU client (ollama after a request, a leftover container) blocks a 25 GB lane.
wait_vram_idle() {
  if [ "$DRY_RUN" = 1 ] || ! have nvidia-smi; then return 0; fi
  local used i=0
  while [ "$i" -le "$VRAM_WAIT" ]; do
    used=$(vram_used_mb)
    if [ "${used:-99999}" -lt "$VRAM_IDLE_MB" ]; then return 0; fi
    if [ $((i % 15)) -eq 0 ]; then
      say "waiting for ${used} MB of VRAM to be released ($i/${VRAM_WAIT}s)"
    fi
    i=$((i + 5))
    sleep 5
  done
  die 5 "another process holds ${used} MB of VRAM (ollama?): free it with" \
    "'systemctl --user stop ollama' or 'docker stop <name>', then rerun '$PROG warm ${1:-}'"
}

wait_health() {
  local budget=$1 i=0
  while [ "$i" -lt "$budget" ]; do
    if health_ok; then return 0; fi
    i=$((i + 1))
    if [ $((i % 15)) -eq 0 ]; then say "waiting for /health on :$PORT (${i}s)"; fi
    sleep 1
  done
  return 1
}

report_ready() {
  local eng=$1 t0=$2 mid used
  mid=$(model_id)
  if [ "$mid" = n/a ] || [ "$mid" = none ]; then
    die 3 "health is green on :$PORT but /v1/models lists no model:" \
      "'docker logs --tail 50 $(container_for "$eng")'"
  fi
  used=$(vram_used_mb)
  if [ "${used:-0}" -lt 1000 ]; then
    warn "GPU memory is ~${used} MB after start: the engine may be on CPU, check 'nvidia-smi'"
  fi
  say "ready: engine=$eng model=$mid elapsed=$(( $(date +%s) - t0 ))s"
  vram_report
}

cmd_warm() {
  local eng cur t0
  eng=$(normalize "${1:-$ENGINE}") || die 2 "unknown engine '${1:-$ENGINE}': use llamacpp or vllm"
  acquire_lock

  if health_ok; then
    cur=$(serving_engine)
    if [ "$FORCE" = 0 ] && [ "$cur" != none ] && [ "$cur" != "$eng" ]; then
      say "already serving ${cur} on :$PORT; not switching implicitly"
      say "switch with: $PROG switch $eng"
      return 0
    fi
    if [ "$cur" = "$eng" ] || [ "$cur" = none ]; then
      say "already healthy on :$PORT (engine=${cur}); nothing to do"
      say "model: $(model_id)"
      vram_report
      return 0
    fi
  elif [ "$(container_state "$(container_for "$eng")")" = running ]; then
    # Started by hand a moment ago: wait for its own cold start instead of restarting it.
    say "engine ${eng} is already starting; waiting up to ${BOOT_WAIT} s for /health"
    if wait_health "$BOOT_WAIT"; then
      report_ready "$eng" "$(date +%s)"
      return 0
    fi
    die 3 "${eng} is running but never became healthy:" \
      "'docker logs --tail 50 $(container_for "$eng")'"
  fi

  [ -f "$LANE_SH" ] || die 2 "lane.sh not found at $LANE_SH; set CODER_LANE_LANE_SH in $CONF"

  if [ "$DRY_RUN" = 1 ]; then
    say "plan: bash $LANE_SH $eng  (port=$PORT, expects llamacpp ~6 s / vllm ~2.5-3 min)"
    run bash "$LANE_SH" "$eng"
    say "dry run: nothing started, no GPU touched"
    return 0
  fi

  wait_docker
  wait_vram_idle "$eng"

  t0=$(date +%s)
  say "starting ${eng} (llamacpp ~6 s, vllm 2.5-3 min; see docs/lane.md)"
  local rc=0
  run bash "$LANE_SH" "$eng" || rc=$?
  if [ "$rc" -ne 0 ]; then
    die 3 "lane.sh ${eng} failed (rc=${rc}): 'docker logs --tail 80 $(container_for "$eng")'"
  fi
  health_ok || die 3 "${eng} finished but nothing answers :$PORT/health (${HEALTH_TIMEOUT}s budget)"
  report_ready "$eng" "$t0"
}

cmd_status() {
  local cur name state up
  cur=$(serving_engine)
  name=$(container_for "$cur")
  state=$(container_state "$name")
  if [ "$cur" = none ]; then
    say "engine: none (neither qwen-coder nor vllm-coder is running)"
  else
    up=$(uptime_for "$name")
    say "engine: ${cur} (container $(container_for "$cur") ${state}, up ${up})"
  fi
  say "health: $(health_code) http://127.0.0.1:$PORT/health"
  say "model: $(model_id)"
  vram_report
  if have systemctl; then
    local unit_state linger
    unit_state=$(systemctl --user is-active coder-lane.service 2>/dev/null) || true
    linger=$(loginctl show-user "$USER" -p Linger --value 2>/dev/null) || true
    say "unit: ${unit_state:-not-installed} linger: ${linger:-?}"
  fi
  health_ok
}

cmd_stop() {
  acquire_lock
  quiet docker compose -f "$LLAMA_COMPOSE" stop
  quiet docker compose -f "$VLLM_COMPOSE" stop
  quiet docker rm -f vllm-coder qwen-coder
  local i=0 used=0
  if [ "$DRY_RUN" = 0 ]; then
    while [ "$i" -lt 20 ]; do
      used=$(vram_used_mb)
      if [ "${used:-99999}" -lt "$VRAM_IDLE_MB" ]; then break; fi
      i=$((i + 1))
      sleep 1
    done
  fi
  if health_ok; then
    die 3 "something still answers :$PORT/health after stop: 'ss -ltnp | grep :$PORT'"
  fi
  if [ "${used:-0}" -ge "$VRAM_IDLE_MB" ]; then
    warn "VRAM still ${used} MB used: another process holds the cards ('nvidia-smi')"
  fi
  say "stopped: :$PORT is free (health=$(health_code))"
}

cmd_switch() {
  if [ $# -lt 1 ]; then die 2 "usage: $PROG switch llamacpp|vllm"; fi
  FORCE=1
  local want
  want=$(normalize "$1") || die 2 "unknown engine '$1': use llamacpp or vllm"
  if health_ok && [ "$(serving_engine)" = "$want" ]; then
    say "already serving ${want} on :$PORT; nothing to switch"
    return 0
  fi
  say "switching to ${want} (lane.sh stops the other engine first)"
  cmd_warm "$want"
}

main() {
  local sub=${1:-}
  if [ $# -gt 0 ]; then shift; fi
  case "$sub" in
    warm) cmd_warm "${1:-}" ;;
    status) cmd_status ;;
    stop) cmd_stop ;;
    switch) cmd_switch "$@" ;;
    -h | --help | help) usage ;;
    *) usage; exit 2 ;;
  esac
}

main "$@"
