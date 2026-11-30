#!/usr/bin/env bash
# install.sh (managed from machinum-sft/scripts/lane) — install the coder-lane warm-up.
#
# Puts coder-lane.sh into ~/BIN and a systemd *user* unit into
# ~/.config/systemd/user/coder-lane.service, then enables linger so the unit starts at
# boot without anyone logging in to a desktop. Idempotent: a second run rewrites nothing
# and touches no service. Never touches ~/BIN/startup_script.sh.
#
#   ./install.sh              install + enable, do not start
#   ./install.sh --start      install + enable + start now (no-op if the lane is healthy)
#   ./install.sh --dry-run    print what would change, change nothing
set -euo pipefail

MARK='coder-lane (managed from machinum-sft/scripts/lane)'
USER=${USER:-$(id -un)}
SRC_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SRC=$SRC_DIR/coder-lane.sh
BIN=${CODER_LANE_BIN:-$HOME/BIN}
CONF_DIR=${XDG_CONFIG_HOME:-$HOME/.config}
CONF=$CONF_DIR/coder-lane.conf
UNIT_DIR=$CONF_DIR/systemd/user
UNIT=$UNIT_DIR/coder-lane.service
START=0
DRY_RUN=0

say() { printf '[install] %s\n' "$*"; }
warn() { printf '[install] %s\n' "$*" >&2; }
die() { local rc=$1; shift; warn "$*"; exit "$rc"; }

for arg in "$@"; do
  case "$arg" in
    --start) START=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h | --help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) die 2 "unknown option '$arg' (try --start, --dry-run, --help)" ;;
  esac
done

[ -f "$SRC" ] || die 2 "missing $SRC: run this script from its checkout (scripts/lane/)"
bash -n "$SRC" || die 2 "$SRC has a syntax error; fix it before installing"

if [ ! -f "$HOME/WORKSPACE/lane.sh" ]; then
  warn "~/WORKSPACE/lane.sh is absent: set CODER_LANE_LANE_SH in $CONF"
fi
if ! id -nG "$USER" 2>/dev/null | tr ' ' '\n' | grep -qx docker; then
  warn "$USER is not in the docker group: 'sudo usermod -aG docker $USER' then log in again"
fi

install_file() { # install_file <src> <dest> <mode>
  local src=$1 dst=$2 mode=$3 tmp
  if [ -e "$dst" ] && ! grep -qF "$MARK" "$dst" 2>/dev/null; then
    die 2 "refusing to overwrite $dst: not created by this installer; move it aside first"
  fi
  if [ -e "$dst" ] && cmp -s "$src" "$dst"; then
    say "unchanged: $dst"
    return 0
  fi
  if [ "$DRY_RUN" = 1 ]; then
    say "[dry-run] install $src -> $dst (mode $mode)"
    return 0
  fi
  mkdir -p "$(dirname "$dst")"
  tmp=$(mktemp "$dst.XXXXXX")
  cp -- "$src" "$tmp"
  chmod "$mode" "$tmp"
  mv -f -- "$tmp" "$dst"
  say "installed: $dst"
}

install_file "$SRC" "$BIN/coder-lane.sh" 755

# Default engine, only on first install: switching later must survive a re-install.
if [ -e "$CONF" ]; then
  say "kept: $CONF (engine=$(sed -n 's/^CODER_LANE_ENGINE=//p' "$CONF" | tail -1))"
elif [ "$DRY_RUN" = 1 ]; then
  say "[dry-run] write $CONF with CODER_LANE_ENGINE=llamacpp"
else
  mkdir -p "$CONF_DIR"
  cat >"$CONF" <<EOF
# $MARK
# Default engine for 'coder-lane.sh warm' with no argument: llamacpp or vllm.
# llamacpp is up in ~5 s; vllm needs 2-3 min and buys ~40 % more decode speed.
CODER_LANE_ENGINE=llamacpp
EOF
  say "wrote: $CONF (engine=llamacpp)"
fi

UNIT_SRC=$(mktemp)
trap 'rm -f "$UNIT_SRC"' EXIT
cat >"$UNIT_SRC" <<EOF
# $MARK
# systemd --user on purpose: no desktop session, no XDG autostart. Linger (enabled by
# install.sh) makes this user manager start at boot, so 'warm' runs before anyone logs in.
[Unit]
Description=Coder serving lane on :5013 (llama.cpp or vLLM, one at a time)
# Deliberately no ordering against the system docker.service: a user unit cannot depend on
# it. coder-lane.sh waits up to 120 s for the docker socket instead.

[Service]
Type=oneshot
RemainAfterExit=yes
Environment=PATH=%h/BIN:/usr/local/bin:/usr/bin:/bin
ExecStart=%h/BIN/coder-lane.sh warm
ExecStartPost=-%h/BIN/coder-lane.sh status
TimeoutStartSec=900
# Retry while docker and the cards come up, but stop after ~10 min of failures instead of
# hammering dockerd forever; 'systemctl --user reset-failed coder-lane' re-arms it.
Restart=on-failure
RestartSec=60
StartLimitIntervalSec=1800
StartLimitBurst=10
# The containers belong to dockerd, not to this unit; never kill them on stop/restart.
KillMode=none

[Install]
WantedBy=default.target
EOF
install_file "$UNIT_SRC" "$UNIT" 644

if [ "$DRY_RUN" = 1 ]; then
  say "[dry-run] systemctl --user daemon-reload && enable coder-lane.service"
  say "[dry-run] loginctl enable-linger $USER (if not already on)"
  exit 0
fi

systemctl --user daemon-reload ||
  die 3 "daemon-reload failed: is a user manager reachable ('systemctl --user status')?"
systemctl --user enable coder-lane.service ||
  die 3 "could not enable coder-lane.service: check 'systemctl --user status coder-lane'"

if loginctl show-user "$USER" -p Linger --value 2>/dev/null | grep -qx yes; then
  say "linger: already enabled for $USER"
else
  loginctl enable-linger "$USER" ||
    warn "linger not enabled: run 'sudo loginctl enable-linger $USER'," \
      "else the lane starts at login only"
fi

if [ "$START" = 1 ]; then
  say "starting now (a healthy lane makes this a no-op)"
  systemctl --user start coder-lane.service ||
    die 3 "start failed: 'journalctl --user -u coder-lane -n 50 --no-pager'"
  "$BIN/coder-lane.sh" status || true
fi

if grep -qF 'coder-lane' "$BIN/startup_script.sh" 2>/dev/null; then
  warn "~/BIN/startup_script.sh also mentions coder-lane: pick one starter, not two"
fi

say "done. verify with: systemctl --user status coder-lane; $BIN/coder-lane.sh status"
