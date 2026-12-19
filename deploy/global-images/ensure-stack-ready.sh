#!/usr/bin/env bash
# tdai-stack-ready: ensure the host-network tdai containers are really reachable after Docker Desktop starts.
#
# Docker Desktop 29.x on WSL can auto-start containers with RestartPolicy=unless-stopped and still fail
# to register the WSL/Windows host port relays for all of them (only the first container is exposed).
# The processes are healthy inside the Docker VM, but ports 8096/8125/8424 time out or refuse connections.
# A docker restart of the affected container re-registers the relay without touching its named volumes.
#
# This script is safe to run repeatedly: it only restarts containers whose host ports fail the HTTP health probe.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DOCKER="${DOCKER:-docker}"
LOG_DIR="${TDAI_AUTOSTART_LOG_DIR:-$REPO_ROOT/.tmp-run}"
LOG_FILE="$LOG_DIR/tdai-stack-autostart.log"
ENGINE_WAIT_SECS="${TDAI_ENGINE_WAIT_SECS:-600}"
STARTUP_WAIT_SECS="${TDAI_STARTUP_WAIT_SECS:-120}"
RECOVERY_WAIT_SECS="${TDAI_RECOVERY_WAIT_SECS:-120}"
CONTAINERS=(tdai-memory-core tdai-proxy tdai-memory-hub)

mkdir -p "$LOG_DIR" 2>/dev/null || true
log() { printf '%s %s\n' "$(date '+%F %T %z')" "$*" | tee -a "$LOG_FILE"; }

ports_for() {
  case "$1" in
    tdai-memory-core) echo "8420" ;;
    tdai-proxy)       echo "8096" ;;
    tdai-memory-hub)  echo "8125 8424" ;;
    *) return 1 ;;
  esac
}

port_ok() {
  curl -fsS --max-time 3 -o /dev/null "http://127.0.0.1:$1/health" >/dev/null 2>&1
}

ports_ok() {
  local p
  for p in $(ports_for "$1"); do
    port_ok "$p" || return 1
  done
  return 0
}

container_state() {
  "$DOCKER" inspect -f '{{.State.Status}}|{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$1" 2>/dev/null || echo "missing|none"
}

container_ready() {
  [ "$(container_state "$1")" = "running|healthy" ]
}

wait_container_ready() {
  local c="$1" wait_s="$2" deadline
  deadline=$(( $(date +%s) + wait_s ))
  while ! container_ready "$c"; do
    if (( $(date +%s) >= deadline )); then
      return 1
    fi
    sleep 2
  done
  return 0
}

log "autostart check started (repo=$REPO_ROOT)"

# 1. Docker Desktop starts asynchronously at logon. Wait for its engine to answer.
engine_deadline=$(( $(date +%s) + ENGINE_WAIT_SECS ))
until "$DOCKER" info --format '{{.ServerVersion}}' >/dev/null 2>&1; do
  if (( $(date +%s) >= engine_deadline )); then
    log "ERROR Docker engine not ready after ${ENGINE_WAIT_SECS}s"
    exit 1
  fi
  sleep 3
done
log "Docker engine ready version=$("$DOCKER" info --format '{{.ServerVersion}}' 2>/dev/null)"

# 2. Wait for restart policies to bring existing containers up; start any that are not running.
for c in "${CONTAINERS[@]}"; do
  state="$("$DOCKER" inspect -f '{{.State.Status}}' "$c" 2>/dev/null || true)"
  if [ -z "$state" ]; then
    log "ERROR container $c is missing; run deploy/global-images/start-all.sh once"
    exit 1
  fi
  if [ "$state" != "running" ]; then
    log "$c state=$state; starting it"
    "$DOCKER" start "$c" >>"$LOG_FILE" 2>&1 || log "WARN docker start $c returned non-zero"
  fi
done

for c in "${CONTAINERS[@]}"; do
  if wait_container_ready "$c" "$STARTUP_WAIT_SECS"; then
    log "$c is running and healthy inside Docker"
  else
    log "WARN $c not healthy after ${STARTUP_WAIT_SECS}s (state=$(container_state "$c"))"
  fi
done

# 3. Verify the host relays in the WSL network namespace. Restart only containers whose ports are missing.
for c in "${CONTAINERS[@]}"; do
  bad_ports=""
  for p in $(ports_for "$c"); do
    port_ok "$p" || bad_ports="$bad_ports $p"
  done
  if ! container_ready "$c" || [ -n "$bad_ports" ]; then
    log "$c needs relay repair (state=$(container_state "$c"), unreachable host ports:${bad_ports:- none}; restarting container)"
    if ! "$DOCKER" restart "$c" >>"$LOG_FILE" 2>&1; then
      log "ERROR docker restart $c failed"
    fi
  else
    log "$c host ports already reachable"
  fi
done

# 4. Wait for all containers healthy and all host ports answering /health, then report.
rc=0
for c in "${CONTAINERS[@]}"; do
  deadline=$(( $(date +%s) + RECOVERY_WAIT_SECS ))
  while ! (container_ready "$c" && ports_ok "$c"); do
    if (( $(date +%s) >= deadline )); then
      log "ERROR $c failed readiness after ${RECOVERY_WAIT_SECS}s (state=$(container_state "$c"))"
      rc=1
      break
    fi
    sleep 2
  done
  if container_ready "$c" && ports_ok "$c"; then
    status_line=""
    for p in $(ports_for "$c"); do status_line="$status_line $p=ok"; done
    log "OK $c state=$(container_state "$c") ports:$status_line"
  fi
done

if [ "$rc" -eq 0 ]; then
  log "RESULT OK tdai stack is healthy and reachable from the host"
else
  log "RESULT FAIL some tdai services are still unavailable; inspect docker logs and $LOG_FILE"
fi
exit "$rc"
