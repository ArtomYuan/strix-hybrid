#!/usr/bin/env bash
# Manage the local sx-server.py process WITHOUT systemctl (nohup + pid file).
#
#   tools/sx-serverctl.sh start|stop|status|logs
#
# Environment overrides: SX_SERVER_HOST (127.0.0.1), SX_SERVER_PORT (8088),
# SX_SERVER_PIDFILE (/tmp/sx-server.pid), SX_SERVER_LOG (/tmp/sx-server.log),
# SX_SERVER_ENGINE_LOG (/tmp/sx-server-engine.log), SX_MAX_QUEUE,
# SX_SERVER_TIMEOUT, PYTHON (python3). Extra arguments after the verb are
# passed to sx-server.py, e.g.:
#   tools/sx-serverctl.sh start --max-queue 3
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
PY="${PYTHON:-python3}"
HOST="${SX_SERVER_HOST:-127.0.0.1}"
PORT="${SX_SERVER_PORT:-8088}"
PIDFILE="${SX_SERVER_PIDFILE:-/tmp/sx-server.pid}"
LOG="${SX_SERVER_LOG:-/tmp/sx-server.log}"
ENGINE_LOG="${SX_SERVER_ENGINE_LOG:-/tmp/sx-server-engine.log}"
SERVER="$REPO/tools/sx-server.py"

pid() { [ -f "$PIDFILE" ] && cat "$PIDFILE" 2>/dev/null; }
alive() { local p; p="$(pid)"; [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
healthy() { curl -fsS --max-time 2 "http://$HOST:$PORT/healthz" >/dev/null 2>&1; }

case "${1:-}" in
  start)
    shift || true
    if alive; then
      echo "sx-server already running (pid $(pid))" >&2
      exit 1
    fi
    rm -f "$PIDFILE"
    if healthy; then
      echo "port $HOST:$PORT already answers /healthz; refusing to start" >&2
      exit 1
    fi
    mkdir -p "$(dirname "$LOG")"
    nohup "$PY" "$SERVER" --host "$HOST" --port "$PORT" \
      --log "$LOG" --engine-log "$ENGINE_LOG" "$@" >>"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    for _ in $(seq 1 120); do
      if healthy; then
        echo "sx-server started (pid $(pid), http://$HOST:$PORT)"
        exit 0
      fi
      if ! alive; then
        echo "sx-server died during startup; tail of $LOG:" >&2
        tail -20 "$LOG" >&2 2>/dev/null
        rm -f "$PIDFILE"
        exit 1
      fi
      sleep 0.5
    done
    echo "sx-server did not become healthy in 60 s; tail of $LOG:" >&2
    tail -20 "$LOG" >&2 2>/dev/null
    exit 1
    ;;
  stop)
    if ! alive; then
      echo "sx-server not running (no live pid in $PIDFILE)"
      rm -f "$PIDFILE"
      exit 0
    fi
    p="$(pid)"
    kill -TERM "$p" 2>/dev/null || true
    for _ in $(seq 1 60); do
      if ! kill -0 "$p" 2>/dev/null; then
        rm -f "$PIDFILE"
        echo "sx-server stopped (pid $p)"
        exit 0
      fi
      sleep 0.5
    done
    echo "sx-server pid $p did not exit in 30 s; sending SIGKILL" >&2
    kill -KILL "$p" 2>/dev/null || true
    rm -f "$PIDFILE"
    exit 1
    ;;
  status)
    if alive; then
      echo "sx-server running (pid $(pid))"
      if healthy; then
        echo "healthz: ok"
        curl -fsS --max-time 2 "http://$HOST:$PORT/healthz"; echo
        exit 0
      fi
      echo "healthz: NOT ok" >&2
      exit 1
    fi
    echo "sx-server not running"
    exit 1
    ;;
  logs)
    tail -n "${2:-40}" "$LOG"
    ;;
  *)
    echo "usage: $0 start|stop|status|logs [extra args for sx-server.py]" >&2
    exit 2
    ;;
esac
