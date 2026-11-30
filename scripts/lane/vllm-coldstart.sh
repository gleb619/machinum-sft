#!/usr/bin/env bash
# vllm-coldstart.sh (managed from machinum-sft/scripts/lane) — measure vLLM's cold start.
#
#   vllm-coldstart.sh measure --label baseline     # stop lane, start vllm, time to /health
#   vllm-coldstart.sh measure --label cached       # after enabling the cache volume
#   vllm-coldstart.sh report                       # totals, median per label, delta
#
# One row per cold start in $OUT_DIR/coldstart.jsonl, the full container log beside it, and
# the compose file's sha256 so a row is traceable to the config that produced it. The
# verdict is wall clock from 'compose up -d' to /health=200; the log lines (weights,
# torch.compile, CUDA-graph capture) are a breakdown, not the proof.
#
# This EVICTS whatever serves :5013 — it is a GPU experiment, not a status command.
set -euo pipefail
export PATH="$HOME/BIN:/usr/local/bin:/usr/bin:/bin:${PATH:-}"

COMPOSE=${COLDSTART_COMPOSE:-$HOME/WORKSPACE/vllm-test/docker-compose.yml}
LLAMA_COMPOSE=${COLDSTART_LLAMA_COMPOSE:-$HOME/WORKSPACE/qwen3-coder-dflash/docker-compose.yml}
OUT_DIR=${COLDSTART_OUT:-$HOME/WORKSPACE/vllm-test/logs/coldstart}
JSONL=$OUT_DIR/coldstart.jsonl
PORT=${COLDSTART_PORT:-5013}
BUDGET=${COLDSTART_BUDGET:-900}
PROG=${0##*/}

say() { printf '[coldstart] %s\n' "$*"; }
die() { local rc=$1; shift; printf '[coldstart] %s\n' "$*" >&2; exit "$rc"; }

health_code() {
  local code
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" \
    2>/dev/null) || true
  printf '%s' "${code:-000}"
}

wait_health() {
  local i=0
  while [ "$i" -lt "$BUDGET" ]; do
    if [ "$(health_code)" = 200 ]; then return 0; fi
    i=$((i + 1))
    if [ $((i % 15)) -eq 0 ]; then say "health=${i}s"; fi
    sleep 1
  done
  return 1
}

env_of() { # env_of <name>: one env var from the running container, or "unset"
  docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' vllm-coder 2>/dev/null |
    sed -n "s/^$1=//p" | head -1
}

cmd_measure() {
  local label=run ts t0 total logf
  while [ $# -gt 0 ]; do
    case "$1" in
      --label) label=${2:?--label needs a value}; shift 2 ;;
      *) die 2 "unknown option '$1' (usage: $PROG measure --label NAME)" ;;
    esac
  done
  label=${label//[^A-Za-z0-9_.-]/_}
  [ -f "$COMPOSE" ] || die 2 "no compose file at $COMPOSE (set COLDSTART_COMPOSE)"

  command -v docker >/dev/null 2>&1 || die 2 "docker is not on PATH"
  docker info >/dev/null 2>&1 || die 2 "docker is not answering: 'systemctl status docker'"
  mkdir -p "$OUT_DIR"

  say "evicting the lane (llama.cpp then vLLM) — this takes the GPU"
  docker compose -f "$LLAMA_COMPOSE" stop >/dev/null 2>&1 || true
  docker compose -f "$COMPOSE" stop >/dev/null 2>&1 || true
  docker rm -f vllm-coder >/dev/null 2>&1 || true
  # a stopped container can hold its VRAM for a few seconds
  local i=0 used
  while [ "$i" -lt 30 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null |
      awk '{ s += $1 } END { printf "%d", s + 0 }') || used=99999
    if [ "${used:-99999}" -lt 3000 ]; then break; fi
    i=$((i + 1)); sleep 1
  done
  [ "${used:-0}" -lt 3000 ] ||
    die 5 "VRAM still ${used} MB used; a foreign client is on the cards (ollama?)"

  ts=$(date -Is)
  t0=$(date +%s)
  docker compose -f "$COMPOSE" up -d >/dev/null ||
    die 3 "compose up failed: 'docker compose -f $COMPOSE config'"
  wait_health || die 3 "no /health after ${BUDGET}s: 'docker logs --tail 80 vllm-coder'"
  total=$(( $(date +%s) - t0 ))

  logf=$OUT_DIR/$(date +%Y%m%dT%H%M%S)-$label.log
  docker logs vllm-coder >"$logf" 2>&1 || true
  python3 - "$JSONL" "$ts" "$label" "$total" "$logf" \
    "$(env_of VLLM_CACHE_ROOT)" "$(env_of TORCHINDUCTOR_CACHE_DIR)" \
    "$(sha256sum "$COMPOSE" | cut -d' ' -f1)" <<'PY'
import json, sys
path, ts, label, total, logf, vcache, tcache, sha = sys.argv[1:9]
with open(path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({
        "ts": ts, "label": label, "total_s": int(total), "log": logf,
        "vllm_cache_root": vcache, "torchinductor_cache": tcache, "compose_sha256": sha,
    }) + "\n")
PY
  local vc
  vc=$(env_of VLLM_CACHE_ROOT)
  say "label=$label total=${total}s cache_root=${vc:-unset}"
  say "breakdown (best effort):"
  grep -Ei 'loading weights|model loading took|torch\.compile|graph captur|init engine' "$logf" |
    tail -6 | sed 's/^/[coldstart]   /' || true
  say "row appended to $JSONL"
}

cmd_report() {
  if [ ! -f "$JSONL" ]; then
    die 2 "no measurements yet at $JSONL: run '$PROG measure --label baseline'"
  fi
  python3 - "$JSONL" <<'PY'
import json, statistics, sys
rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
by = {}
for r in rows:
    by.setdefault(r["label"], []).append(r)
print(f"{'label':<20}{'n':>3}{'min':>7}{'median':>8}{'max':>7}  cache_root")
for label, rs in by.items():
    t = [r["total_s"] for r in rs]
    print(f"{label:<20}{len(t):>3}{min(t):>7}{int(statistics.median(t)):>8}{max(t):>7}"
          f"  {rs[-1]['vllm_cache_root']}")
labels = list(by)
if len(labels) >= 2:
    base = statistics.median(r["total_s"] for r in by[labels[0]])
    for label in labels[1:]:
        med = statistics.median(r["total_s"] for r in by[label])
        print(f"{labels[0]} -> {label}: {med - base:+.0f}s "
              f"({100 * (med - base) / base:+.0f} %)")
print("verdict: a real cache win is a repeatable >20 s drop; <10 s is noise on this box.")
PY
}

usage() {
  cat >&2 <<'EOF'
usage: vllm-coldstart.sh measure --label NAME   time one vLLM cold start (evicts the lane)
       vllm-coldstart.sh report                totals + median per label
EOF
}

case "${1:-}" in
  measure) shift; cmd_measure "$@" ;;
  report) cmd_report ;;
  *) usage; exit 2 ;;
esac
