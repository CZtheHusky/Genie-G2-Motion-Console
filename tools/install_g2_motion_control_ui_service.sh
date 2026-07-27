#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
SERVICE_NAME="robot-motion-console.service"
REPO_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd -P)
SERVICE_USER=""
HOST="127.0.0.1"
PORT="18765"
AUTH_TOKEN="${ROBOT_MOTION_CONSOLE_AUTH_TOKEN:-}"
AUTH_TOKEN_INPUT_FILE=""
EMERGENCY_RESTART_SERVICE="${ROBOT_MOTION_CONSOLE_RESTART_SERVICE:-genie_app.service}"
SDK_ENV="/home/agi/app/env.sh"
UV_BIN=""
ENABLE_MOTION=1
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Install and start the AgiBot Genie G2 motion control UI as a systemd service.

Run this from the repository checkout on the AgiBot Genie G2:

  bash tools/install_g2_motion_control_ui_service.sh

The installer securely prompts for the browser/API auth token when neither
--auth-token-file nor ROBOT_MOTION_CONSOLE_AUTH_TOKEN is set. Administrative
operations use the normal sudo authentication flow and never store its password.
For a non-root service user, the installer also adds a sudoers rule limited to
restarting the configured emergency service.

Common options:
  --repo-dir PATH                 Repo checkout on the AgiBot Genie G2.
                                  Default: parent directory of this script.
  --user USER                     systemd service user.
                                  Default: invoking sudo user, or current user.
  --service-name NAME             systemd unit name. Default: robot-motion-console.service
  --host HOST                     UI bind host. Default: 127.0.0.1
  --port PORT                     UI port. Default: 18765
  --auth-token-file PATH          Read the browser/API auth token from PATH.
                                  If omitted, prompt securely.
  --emergency-restart-service SVC Systemd service restarted by the online emergency button.
                                  Default: genie_app.service
                                  The installer adds a restricted NOPASSWD sudoers rule.
  --uv-bin PATH                   uv executable. Default: command -v uv
  --sdk-env PATH                  AgiBot Genie G2 SDK env script sourced before starting UI.
                                  Default: /home/agi/app/env.sh
  --enable-motion                 Allow real motion after the UI is also unlocked. Default: enabled.
  --disable-motion                Keep the installed service in read-only/dry-run mode.
  --extra-arg ARG                 Append one extra argument to the UI process.
                                  Can be repeated. You can also pass trailing args after --.
  --dry-run                       Print the generated unit and sudoers rule without installing them.
  -h, --help                      Show this help.

Examples:
  bash tools/install_g2_motion_control_ui_service.sh

  bash tools/install_g2_motion_control_ui_service.sh \
    --host 0.0.0.0 \
    --extra-arg --control-backend --extra-arg eef-delta

Non-interactive automation:
  bash tools/install_g2_motion_control_ui_service.sh \
    --auth-token-file <auth-token-file>

After installation:
  sudo systemctl restart robot-motion-console.service
  systemctl status --no-pager robot-motion-console.service
EOF
}

log() {
  printf '[install-motion-console] %s\n' "$*" >&2
}

die() {
  printf '[install-motion-console] error: %s\n' "$*" >&2
  exit 1
}

missing_required() {
  printf '[install-motion-console] missing required configuration:\n' >&2
  for item in "$@"; do
    printf '  - %s\n' "$item" >&2
  done
  printf '\n' >&2
  usage >&2
  exit 2
}

prompt_auth_token() {
  if [[ ! -t 0 ]]; then
    return 1
  fi
  printf '[install-motion-console] browser/API auth token: ' >&2
  IFS= read -r -s AUTH_TOKEN
  printf '\n' >&2
  [[ -n "$AUTH_TOKEN" ]]
}

quote_sh() {
  local value=${1-}
  printf "'%s'" "${value//\'/\'\\\'\'}"
}

systemd_double_quote_body() {
  local value=${1-}
  value=${value//\\/\\\\}
  value=${value//\"/\\\"}
  value=${value//%/%%}
  printf '%s' "$value"
}

run_sudo() {
  if [[ "$(id -u)" == "0" ]]; then
    "$@"
    return
  fi
  sudo "$@"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-dir)
      REPO_DIR=${2:?missing value for --repo-dir}
      shift 2
      ;;
    --user)
      SERVICE_USER=${2:?missing value for --user}
      shift 2
      ;;
    --service-name)
      SERVICE_NAME=${2:?missing value for --service-name}
      shift 2
      ;;
    --host)
      HOST=${2:?missing value for --host}
      shift 2
      ;;
    --port)
      PORT=${2:?missing value for --port}
      shift 2
      ;;
    --auth-token-file)
      AUTH_TOKEN_INPUT_FILE=${2:?missing value for --auth-token-file}
      shift 2
      ;;
    --emergency-restart-service)
      EMERGENCY_RESTART_SERVICE=${2:?missing value for --emergency-restart-service}
      shift 2
      ;;
    --uv-bin)
      UV_BIN=${2:?missing value for --uv-bin}
      shift 2
      ;;
    --sdk-env)
      SDK_ENV=${2:?missing value for --sdk-env}
      shift 2
      ;;
    --enable-motion)
      ENABLE_MOTION=1
      shift
      ;;
    --disable-motion)
      ENABLE_MOTION=0
      shift
      ;;
    --extra-arg)
      EXTRA_ARGS+=("${2:?missing value for --extra-arg}")
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        EXTRA_ARGS+=("$1")
        shift
      done
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

if [[ "$DRY_RUN" == "0" ]]; then
  if [[ -n "$AUTH_TOKEN_INPUT_FILE" ]]; then
    [[ -f "$AUTH_TOKEN_INPUT_FILE" ]] || die "auth token file does not exist: $AUTH_TOKEN_INPUT_FILE"
    AUTH_TOKEN=$(<"$AUTH_TOKEN_INPUT_FILE")
  fi
  if [[ -z "$AUTH_TOKEN" ]] && ! prompt_auth_token; then
    missing_required "auth token (interactive prompt, --auth-token-file PATH, or ROBOT_MOTION_CONSOLE_AUTH_TOKEN)"
  fi
  [[ "$AUTH_TOKEN" != *$'\n'* ]] || die "auth token must be a single line"
  [[ -f "$SDK_ENV" ]] || die "SDK environment script does not exist: $SDK_ENV"
fi

[[ -d "$REPO_DIR" ]] || die "repo directory does not exist: $REPO_DIR"
[[ "$SERVICE_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.@-]*\.service$ ]] || die "invalid systemd service name: $SERVICE_NAME"
[[ "$EMERGENCY_RESTART_SERVICE" =~ ^[A-Za-z0-9][A-Za-z0-9_.@-]*\.service$ ]] \
  || die "invalid emergency restart service name: $EMERGENCY_RESTART_SERVICE"

if [[ -z "$UV_BIN" ]]; then
  UV_BIN=$(command -v uv || true)
fi
[[ -n "$UV_BIN" ]] || die "uv was not found in PATH; pass --uv-bin /path/to/uv"
[[ -x "$UV_BIN" ]] || die "uv is not executable: $UV_BIN"

if [[ -z "$SERVICE_USER" ]]; then
  if [[ -n "${SUDO_USER:-}" && "${SUDO_USER}" != "root" ]]; then
    SERVICE_USER=$SUDO_USER
  else
    SERVICE_USER=$(id -un)
  fi
  log "using service user '$SERVICE_USER'"
elif ! id "$SERVICE_USER" >/dev/null 2>&1; then
  die "service user not found: $SERVICE_USER"
fi

SERVICE_GROUP=$(id -gn "$SERVICE_USER")
SERVICE_HOME=$(getent passwd "$SERVICE_USER" | cut -d: -f6)
[[ -n "$SERVICE_HOME" ]] || die "could not resolve home directory for $SERVICE_USER"
SERVICE_KEY=${SERVICE_NAME%.service}
AUTH_DIR="/var/lib/robot-motion-console/$SERVICE_KEY"
AUTH_TOKEN_PATH="$AUTH_DIR/auth-token"
SUDOERS_KEY=${SERVICE_KEY//[^A-Za-z0-9_-]/_}
SUDOERS_PATH="/etc/sudoers.d/robot-motion-console-$SUDOERS_KEY"
SYSTEMCTL_BIN=$(command -v systemctl || true)
[[ -n "$SYSTEMCTL_BIN" ]] || die "systemctl was not found in PATH"
SYSTEMCTL_BIN=$(readlink -f "$SYSTEMCTL_BIN")
[[ "$SYSTEMCTL_BIN" == /* ]] || die "could not resolve the absolute systemctl path"

exec_cmd=""
if [[ -n "$SDK_ENV" ]]; then
  exec_cmd+="source $(quote_sh "$SDK_ENV"); "
fi
exec_cmd+="cd $(quote_sh "$REPO_DIR") && exec $(quote_sh "$UV_BIN") run g2-motion-control-ui"
if [[ "$ENABLE_MOTION" == "1" ]]; then
  exec_cmd+=" --enable-motion"
fi
exec_cmd+=" --host $(quote_sh "$HOST") --port $(quote_sh "$PORT")"
exec_cmd+=" --auth-token-file $(quote_sh "$AUTH_TOKEN_PATH")"
if [[ -n "$EMERGENCY_RESTART_SERVICE" ]]; then
  exec_cmd+=" --emergency-restart-service $(quote_sh "$EMERGENCY_RESTART_SERVICE")"
fi
for arg in "${EXTRA_ARGS[@]}"; do
  exec_cmd+=" $(quote_sh "$arg")"
done

systemd_exec_cmd=$(systemd_double_quote_body "$exec_cmd")
unit_path="/etc/systemd/system/$SERVICE_NAME"
tmp_unit=$(mktemp)
tmp_token=$(mktemp)
tmp_sudoers=$(mktemp)
status_file=$(mktemp)
trap 'rm -f "$tmp_unit" "$tmp_token" "$tmp_sudoers" "$status_file"' EXIT
chmod 0600 "$tmp_token"
if [[ "$DRY_RUN" == "0" ]]; then
  printf '%s\n' "$AUTH_TOKEN" >"$tmp_token"
fi

cat >"$tmp_unit" <<EOF
[Unit]
Description=AgiBot Genie G2 Motion Control UI
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$SERVICE_USER
Group=$SERVICE_GROUP
WorkingDirectory=$REPO_DIR
Environment=HOME=$SERVICE_HOME
Environment=PATH=/usr/local/bin:$SERVICE_HOME/.local/bin:/usr/bin:/bin:/snap/bin
Environment=UV_CACHE_DIR=/tmp/uv-cache
ExecStart=/bin/bash -lc "$systemd_exec_cmd"
Restart=always
RestartSec=3
KillMode=control-group
KillSignal=SIGKILL
FinalKillSignal=SIGKILL
SendSIGKILL=yes
TimeoutStopSec=5

[Install]
WantedBy=multi-user.target
EOF

if [[ "$SERVICE_USER" != "root" ]]; then
  [[ "$SERVICE_USER" =~ ^[A-Za-z_][A-Za-z0-9_-]*\$?$ ]] \
    || die "service user name cannot be represented safely in sudoers: $SERVICE_USER"
  command -v sudo >/dev/null 2>&1 || die "sudo was not found; the service user cannot execute online emergency restart"
  printf '%s ALL=(root) NOPASSWD: %s restart %s\n' \
    "$SERVICE_USER" "$SYSTEMCTL_BIN" "$EMERGENCY_RESTART_SERVICE" >"$tmp_sudoers"
  chmod 0440 "$tmp_sudoers"
fi

if [[ "$DRY_RUN" == "1" ]]; then
  cat "$tmp_unit"
  if [[ "$SERVICE_USER" != "root" ]]; then
    printf '\n# sudoers file: %s\n' "$SUDOERS_PATH"
    cat "$tmp_sudoers"
  fi
  exit 0
fi

if [[ "$(id -u)" != "0" ]]; then
  log "requesting sudo authentication for service installation"
  run_sudo true
fi

if [[ "$SERVICE_USER" != "root" ]]; then
  VISUDO_BIN=$(command -v visudo || true)
  if [[ -z "$VISUDO_BIN" && -x /usr/sbin/visudo ]]; then
    VISUDO_BIN=/usr/sbin/visudo
  fi
  [[ -n "$VISUDO_BIN" ]] || die "visudo was not found; cannot install the online emergency permission safely"
  log "validating restricted online emergency permission"
  run_sudo "$VISUDO_BIN" -cf "$tmp_sudoers" >/dev/null
  log "installing $SUDOERS_PATH"
  run_sudo install -o root -g root -m 0440 "$tmp_sudoers" "$SUDOERS_PATH"
  log "verifying online emergency permission for $SERVICE_USER"
  sudo -u "$SERVICE_USER" sudo -n -l "$SYSTEMCTL_BIN" restart "$EMERGENCY_RESTART_SERVICE" >/dev/null
else
  run_sudo rm -f "$SUDOERS_PATH"
fi

log "installing browser/API token at $AUTH_TOKEN_PATH"
run_sudo install -d -o "$SERVICE_USER" -g "$SERVICE_GROUP" -m 0700 "$AUTH_DIR"
run_sudo install -o "$SERVICE_USER" -g "$SERVICE_GROUP" -m 0600 "$tmp_token" "$AUTH_TOKEN_PATH"
log "installing $unit_path"
run_sudo install -o root -g root -m 0644 "$tmp_unit" "$unit_path"
log "reloading systemd"
run_sudo systemctl daemon-reload
log "enabling $SERVICE_NAME"
run_sudo systemctl enable "$SERVICE_NAME" >/dev/null
log "restarting $SERVICE_NAME"
run_sudo systemctl restart "$SERVICE_NAME"

log "waiting for http://127.0.0.1:$PORT/api/auth/status"
status_ok=0
for _ in $(seq 1 40); do
  if command -v curl >/dev/null 2>&1; then
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/api/auth/status" >"$status_file" 2>/dev/null; then
      status_ok=1
      break
    fi
  fi
  sleep 1
done

systemctl is-active "$SERVICE_NAME"
systemctl --no-pager --full status "$SERVICE_NAME" | sed -n '1,16p'
if [[ "$status_ok" == "1" ]]; then
  log "auth status: $(cat "$status_file")"
else
  log "service is active check completed, but auth endpoint did not respond within timeout"
fi

log "done"
