#!/usr/bin/env bash
# translate-lane (managed from machinum-sft/scripts/lane) — the gemma translation lane.
#
#   translate-lane.sh warm      take the cards for gemma on llama-server :7870, wait for the alias
#   translate-lane.sh stop      remove the gemma server, bring the coder lane back, verify it
#   translate-lane.sh status    what serves :7870 and :5013, containers, per-card VRAM
#   translate-lane.sh install   copy this script into ~/BIN (refuses a foreign file)
#
# One engine owns the cards: vllm-coder holds ~14 GiB per card and the gemma server needs both
# cards too, so `warm` stops the coder lane and `stop` restores it. The restore is the half that
# must always work — a dead translation run that leaves pi without a lane is the expensive
# failure — so `stop` is idempotent, takes the lock when it can and restores anyway after 30 s.
# TRANSLATE_LANE_DRY_RUN=1 prints the plan and touches neither docker nor the GPU.
#
# Measured 2026-12-07 (T67): the same heretic tag and the same knobs ran the 21-chapter stage wall
# in 385 936 ms here against 1 103 245 ms on ollama, with identical calls, fallbacks and audit.
set -euo pipefail
export PATH="$HOME/BIN:/usr/local/bin:/usr/bin:/bin:${PATH:-}"

PROG=${0##*/}
MARK='translate-lane (managed from machinum-sft/scripts/lane)'

say() { printf '[translate-lane] %s\n' "$*"; }
warn() { printf '[translate-lane] %s\n' "$*" >&2; }
die() { local rc=$1; shift; warn "$*"; exit "$rc"; }

CONF=${TRANSLATE_LANE_CONF:-$HOME/.config/translate-lane.conf}
if [ -r "$CONF" ]; then
  # shellcheck disable=SC1090
  . "$CONF" || die 2 "cannot read $CONF (shell syntax error there?)"
fi

PORT=${TRANSLATE_LANE_PORT:-7870}
CODER_PORT=${TRANSLATE_LANE_CODER_PORT:-5013}
ALIAS=${TRANSLATE_LANE_ALIAS:-gemma-heretic}
CONTAINER=${TRANSLATE_LANE_CONTAINER:-gemma-llama}
CODER_CONTAINER=${TRANSLATE_LANE_CODER_CONTAINER:-vllm-coder}
CODER_MODEL=${TRANSLATE_LANE_CODER_MODEL:-qwen3-coder-30b-a3b}
IMAGE=${TRANSLATE_LANE_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}
MANIFEST_DIR=${TRANSLATE_LANE_MANIFEST_DIR:-/var2/ollama/models/manifests/registry.ollama.ai}
MANIFEST=${TRANSLATE_LANE_MANIFEST:-$MANIFEST_DIR/igorls/gemma-4-12B-it-heretic-GGUF/latest}
BLOB=${TRANSLATE_LANE_MODEL_BLOB:-}
NP=${TRANSLATE_LANE_NP:-5}
CTX=${TRANSLATE_LANE_CTX:-61440}
MIN_CODER_MIB=${TRANSLATE_LANE_MIN_CODER_MIB:-13500}
VRAM_IDLE_MB=${TRANSLATE_LANE_VRAM_IDLE_MB:-3000}
DOCKER_WAIT=${TRANSLATE_LANE_DOCKER_WAIT:-120}
BOOT_WAIT=${TRANSLATE_LANE_BOOT_WAIT:-300}
CODER_WAIT=${TRANSLATE_LANE_CODER_WAIT:-360}
DRY_RUN=${TRANSLATE_LANE_DRY_RUN:-0}
BIN=${TRANSLATE_LANE_BIN:-$HOME/BIN}
STATE_DIR=${TRANSLATE_LANE_STATE_DIR:-$HOME/.cache/translate-lane}
STATE=$STATE_DIR/warm.state
LOG=${TRANSLATE_LANE_LOG:-$STATE_DIR/lane.log}

log() {
  [ -n "$LOG" ] || return 0
  mkdir -p "$(dirname "$LOG")" 2>/dev/null || true
  printf '%s %s\n' "$(date -Is)" "$*" >>"$LOG" 2>/dev/null || true
}

usage() {
  cat >&2 <<'EOF'
usage: translate-lane.sh warm      take the cards for gemma on :7870, wait for the alias
       translate-lane.sh stop      remove the gemma server and restore the coder lane
       translate-lane.sh status    what serves :7870 and :5013, containers, per-card VRAM
       translate-lane.sh install   copy this script into ~/BIN
EOF
}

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

models_for() { # models_for <port>
  local port=$1 out
  out=$(curl -s -m 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null) ||
    { printf 'n/a'; return 0; }
  printf '%s' "$out" | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("n/a")
    sys.exit(0)
print(",".join(m.get("id", "?") for m in d.get("data", [])) or "none")' 2>/dev/null ||
    printf 'n/a'
}

serving() { # serving <port> <id>
  local ids
  ids=$(models_for "$1")
  case ",$ids," in *",$2,"*) return 0 ;; *) return 1 ;; esac
}

complete_once() { # complete_once <port> <model>
  local port=$1 model=$2 code payload
  payload=$(printf '{"model":"%s","messages":[{"role":"user","content":"Say ok"}],' "$model")
  payload=${payload}'"max_tokens":8,"temperature":0,"reasoning_effort":"none"}'
  code=$(curl -s -m 120 -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
    -d "$payload" "http://127.0.0.1:${port}/v1/chat/completions" 2>/dev/null) || true
  printf '%s' "${code:-000}"
}

wait_serving() { # wait_serving <port> <id> <budget_s> <label>
  local port=$1 id=$2 budget=$3 label=$4 i=0
  while [ "$i" -lt "$budget" ]; do
    if serving "$port" "$id"; then return 0; fi
    i=$((i + 2))
    if [ $((i % 20)) -eq 0 ]; then say "waiting for ${label} on :${port} (${i}/${budget}s)"; fi
    sleep 2
  done
  return 1
}

vram_line() {
  local index used total
  have nvidia-smi || { say "vram: n/a (no nvidia-smi on PATH)"; return 0; }
  while IFS=, read -r index used total; do
    say "vram gpu${index// /}: ${used// /}/${total// /} MiB"
  done < <(nvidia-smi --query-gpu=index,memory.used,memory.total \
    --format=csv,noheader,nounits 2>/dev/null) || say "vram: n/a (nvidia-smi failed)"
}

vram_min_mib() { # lowest per-card used memory: one full card fails the restore check
  local out
  have nvidia-smi || { printf '99999'; return 0; }
  out=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) ||
    { printf '99999'; return 0; }
  printf '%s\n' "$out" | awk 'NR == 1 { m = $1 } $1 < m { m = $1 } END { printf "%d", m + 0 }'
}

vram_max_mib() {
  local out
  have nvidia-smi || { printf '0'; return 0; }
  out=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) ||
    { printf '0'; return 0; }
  printf '%s\n' "$out" | awk 'NR == 1 { m = $1 } $1 > m { m = $1 } END { printf "%d", m + 0 }'
}

container_state() {
  if [ "$DRY_RUN" = 1 ]; then printf 'unknown'; return 0; fi
  have docker || { printf 'docker-missing'; return 0; }
  docker inspect -f '{{.State.Status}}' "$1" 2>/dev/null || printf 'absent'
}

acquire_lock() {
  have flock || return 0
  mkdir -p "$STATE_DIR" 2>/dev/null || true
  exec 9>"$STATE_DIR/warm.lock" || return 0
  flock -n 9 || die 6 "another translate-lane start holds $STATE_DIR/warm.lock; see '$PROG status'"
}

acquire_lock_patiently() { # stop runs even when a killed warm left the lock held
  have flock || return 0
  mkdir -p "$STATE_DIR" 2>/dev/null || true
  exec 9>"$STATE_DIR/warm.lock" || return 0
  if flock -n 9; then return 0; fi
  say "a warm still holds the lock; waiting up to 30 s"
  flock -w 30 9 || warn "lock still held after 30 s: restoring the coder lane anyway"
  return 0
}

wait_docker() {
  if [ "$DRY_RUN" = 1 ]; then return 0; fi
  have docker || die 4 "docker is not on PATH; run this on the box"
  local i=0
  while [ "$i" -lt "$DOCKER_WAIT" ]; do
    docker info >/dev/null 2>&1 && return 0
    i=$((i + 1))
    [ $((i % 15)) -eq 0 ] && say "waiting for the docker socket (${i}/${DOCKER_WAIT}s)"
    sleep 1
  done
  die 4 "docker did not answer within ${DOCKER_WAIT}s: check 'systemctl status docker'"
}

resolve_blob() {
  if [ -n "$BLOB" ]; then printf '%s' "$BLOB"; return 0; fi
  [ -r "$MANIFEST" ] || die 2 "no model manifest at $MANIFEST; set TRANSLATE_LANE_MODEL_BLOB"
  python3 - "$MANIFEST" <<'PY'
import json
import sys

layers = json.load(open(sys.argv[1]))["layers"]
model = max((layer for layer in layers if "model" in layer["mediaType"]), key=lambda l: l["size"])
print("/var2/ollama/models/blobs/sha256-" + model["digest"].split(":")[-1])
PY
}

ollama_tags() { # resident model tags, read from the plain ps table: ollama 0.40 rejects --format
  docker exec ollama ollama ps 2>/dev/null | awk 'NR > 1 && NF { print $1 }'
}

free_ollama() {
  local tags tag
  if [ "$DRY_RUN" = 1 ]; then printf '[dry-run] docker exec ollama ollama ps\n'; return 0; fi
  tags=$(ollama_tags) || return 0
  [ -z "$tags" ] && return 0
  for tag in $tags; do
    say "unloading ollama model ${tag} (it holds VRAM this lane needs)"
    quiet docker exec ollama ollama stop "$tag"
  done
}

wait_vram_idle() {
  if [ "$DRY_RUN" = 1 ] || ! have nvidia-smi; then return 0; fi
  local used i=0
  while [ "$i" -le 60 ]; do
    used=$(vram_max_mib)
    [ "${used:-99999}" -lt "$VRAM_IDLE_MB" ] && return 0
    [ $((i % 20)) -eq 0 ] && say "waiting for ${used} MB per card to be released (${i}/60s)"
    i=$((i + 5))
    sleep 5
  done
  die 5 "a card still holds ${used} MB after the coder lane stopped;" \
    "free it (docker exec ollama ollama stop <tag>) and run '$PROG stop' again"
}

cmd_warm() {
  local blob t0 code
  acquire_lock
  if serving "$PORT" "$ALIAS"; then
    say "already serving ${ALIAS} on :${PORT}; nothing to do"
    vram_line
    return 0
  fi
  if [ "$DRY_RUN" = 1 ]; then
    say "plan: free ollama, stop ${CODER_CONTAINER}, ${CONTAINER} on :${PORT} (np=$NP ctx=$CTX)"
    run docker run -d --name "$CONTAINER" --gpus all -p "0.0.0.0:${PORT}:8080" \
      -v "${BLOB:-<blob from $MANIFEST>}:/models/model.gguf:ro" \
      --entrypoint /app/llama-server "$IMAGE" \
      -m /models/model.gguf -ngl 99 -np "$NP" -c "$CTX" -fa on --jinja \
      --alias "$ALIAS" --host 0.0.0.0 --port 8080
    say "dry run: nothing started, no GPU touched"
    return 0
  fi

  wait_docker
  blob=$(resolve_blob)
  [ -r "$blob" ] || die 2 "model blob not readable: $blob"

  mkdir -p "$STATE_DIR"
  if [ "$(container_state "$CODER_CONTAINER")" = running ]; then
    printf 'stopped_coder=%s\n' "$CODER_CONTAINER" >"$STATE"
    say "stopping ${CODER_CONTAINER} to take the cards (pi is offline until '$PROG stop')"
    quiet docker stop "$CODER_CONTAINER"
  fi
  free_ollama
  wait_vram_idle

  quiet docker rm -f "$CONTAINER"
  t0=$(date +%s)
  say "starting ${CONTAINER} on :${PORT} (blob ${blob})"
  run docker run -d --name "$CONTAINER" --gpus all -p "0.0.0.0:${PORT}:8080" \
    -v "${blob}:/models/model.gguf:ro" --entrypoint /app/llama-server "$IMAGE" \
    -m /models/model.gguf -ngl 99 -np "$NP" -c "$CTX" -fa on --jinja \
    --alias "$ALIAS" --host 0.0.0.0 --port 8080 >/dev/null
  wait_serving "$PORT" "$ALIAS" "$BOOT_WAIT" "$ALIAS" ||
    die 3 "no ${ALIAS} on :${PORT} after ${BOOT_WAIT}s: 'docker logs --tail 60 ${CONTAINER}'"

  code=$(complete_once "$PORT" "$ALIAS")
  [ "$code" = 200 ] || die 3 "models list is up but a completion answered HTTP ${code}"
  say "ready: alias=${ALIAS} port=${PORT} elapsed=$(( $(date +%s) - t0 ))s"
  say "run the book with MT_OLLAMA_URL=http://127.0.0.1:${PORT}/v1, MT_LLM_REASONING_EFFORT=none"
  vram_line
}

cmd_stop() {
  local code i=0
  acquire_lock_patiently
  quiet docker rm -f "$CONTAINER"
  if [ "$DRY_RUN" = 1 ]; then
    printf '[dry-run] docker exec ollama ollama stop <every resident tag>\n'
    printf '[dry-run] docker start %s\n' "$CODER_CONTAINER"
    say "dry run: nothing restored"
    return 0
  fi
  if ! serving "$CODER_PORT" "$CODER_MODEL"; then
    if [ -f "$STATE" ] || [ "$(container_state "$CODER_CONTAINER")" = exited ]; then
      free_ollama
      wait_vram_idle
      say "restoring ${CODER_CONTAINER} (vLLM cold start is 2-3 min)"
      quiet docker start "$CODER_CONTAINER"
    fi
  fi
  while [ "$i" -lt "$CODER_WAIT" ]; do
    serving "$CODER_PORT" "$CODER_MODEL" && break
    i=$((i + 2))
    [ $((i % 20)) -eq 0 ] &&
      say "waiting for ${CODER_MODEL} on :${CODER_PORT} (${i}/${CODER_WAIT}s)"
    sleep 2
  done
  rm -f "$STATE"
  if serving "$CODER_PORT" "$CODER_MODEL"; then
    code=$(complete_once "$CODER_PORT" "$CODER_MODEL")
    if [ "$code" != 200 ]; then
      die 7 "${CODER_CONTAINER} lists ${CODER_MODEL} but a completion answered HTTP ${code}"
    fi
    if [ "$(vram_min_mib)" -lt "$MIN_CODER_MIB" ]; then
      die 7 "${CODER_CONTAINER} answers but a card holds only $(vram_min_mib) MiB" \
        "(expected >= ${MIN_CODER_MIB}): 'docker logs --tail 40 ${CODER_CONTAINER}'"
    fi
    say "restored: ${CODER_MODEL} on :${CODER_PORT} answers 200, cards >= ${MIN_CODER_MIB} MiB"
    vram_line
    return 0
  fi
  die 7 "no ${CODER_MODEL} on :${CODER_PORT} after ${CODER_WAIT}s: the coder lane is DOWN." \
    "Start it with 'coder-lane.sh warm vllm' and check 'docker logs ${CODER_CONTAINER}'"
}

cmd_status() {
  say "translate: container ${CONTAINER}=$(container_state "$CONTAINER")" \
    "port=${PORT} models=$(models_for "$PORT")"
  say "coder: container ${CODER_CONTAINER}=$(container_state "$CODER_CONTAINER")" \
    "port=${CODER_PORT} models=$(models_for "$CODER_PORT")"
  vram_line
  serving "$PORT" "$ALIAS"
}

cmd_install() {
  local src dst tmp
  src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/${PROG}
  [ -f "$src" ] || die 2 "cannot find my own file at $src; run install from scripts/lane/"
  dst=$BIN/${PROG}
  if [ "$src" = "$dst" ]; then
    die 2 "install compares a copy with itself when run from $dst;" \
      "run <repo>/scripts/lane/${PROG} install instead"
  fi
  if [ -e "$dst" ] && ! grep -qF "$MARK" "$dst" 2>/dev/null; then
    die 2 "refusing to overwrite $dst: not created by this installer; move it aside first"
  fi
  if [ -e "$dst" ] && cmp -s "$src" "$dst"; then
    say "unchanged: $dst"
    return 0
  fi
  if [ "$DRY_RUN" = 1 ]; then
    say "[dry-run] install $src -> $dst (mode 755)"
    return 0
  fi
  mkdir -p "$BIN"
  tmp=$(mktemp "$dst.XXXXXX")
  cp -- "$src" "$tmp"
  chmod 755 "$tmp"
  bash -n "$tmp" || { rm -f "$tmp"; die 2 "$src has a syntax error"; }
  mv -f -- "$tmp" "$dst"
  say "installed: $dst"
}

main() {
  local sub=${1:-}
  if [ $# -gt 0 ]; then shift; fi
  case "$sub" in
    warm) cmd_warm ;;
    stop) cmd_stop ;;
    status) cmd_status ;;
    install) cmd_install ;;
    -h | --help | help) usage ;;
    *) usage; exit 2 ;;
  esac
}

main "$@"
