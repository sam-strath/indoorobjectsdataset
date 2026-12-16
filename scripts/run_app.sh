#!/usr/bin/env bash
# Launch the Indoor Spatial Vision real-time detector & collaborative labelling web app locally,
# with optional 1-command sharing over a Cloudflare Tunnel (quick URL or custom Cloudflare domain).
#
# Usage examples:
#   ./scripts/run_app.sh                                     # Local only -> http://localhost:8000
#   ./scripts/run_app.sh --quick-tunnel                      # Local + temporary https://*.trycloudflare.com
#   APP_ACCESS_TOKEN="my-secret" ./scripts/run_app.sh --domain-tunnel indoor-labeller
#   CLOUDFLARE_TUNNEL_TOKEN="..." ./scripts/run_app.sh --token-tunnel

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
PY_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "$PY_BIN" ]]; then
  PY_BIN="python3"
fi

MODE="local"
TUNNEL_ARG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick-tunnel)
      MODE="quick"
      shift
      ;;
    --domain-tunnel)
      MODE="domain"
      TUNNEL_ARG="${2:-indoor-labeller}"
      shift 2
      ;;
    --token-tunnel)
      MODE="token"
      shift
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

cleanup() {
  if [[ -n "${APP_PID:-}" ]] && kill -0 "$APP_PID" 2>/dev/null; then
    kill "$APP_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "=================================================================="
echo " Indoor Spatial Vision — Real-Time Detector & Labelling Studio"
echo " Local URL   : http://localhost:${PORT}"
if [[ -n "${APP_ACCESS_TOKEN:-}" ]]; then
  echo " Auth Gate   : ENABLED (APP_ACCESS_TOKEN set)"
else
  echo " Auth Gate   : DISABLED (set APP_ACCESS_TOKEN=... when sharing publicly)"
fi
echo "=================================================================="

if [[ "$MODE" == "local" ]]; then
  exec "$PY_BIN" -m uvicorn app.server:app \
    --host "$HOST" \
    --port "$PORT" \
    --proxy-headers \
    --forwarded-allow-ips="*"
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "[ERROR] 'cloudflared' CLI is not installed. See deploy/CLOUDFLARE_SETUP.md for 30-second install steps."
  exit 1
fi

"$PY_BIN" -m uvicorn app.server:app \
  --host "127.0.0.1" \
  --port "$PORT" \
  --proxy-headers \
  --forwarded-allow-ips="*" &
APP_PID=$!

# Wait briefly for local FastAPI server to bind
sleep 2

if [[ "$MODE" == "quick" ]]; then
  echo "[Cloudflare] Starting temporary Quick Tunnel -> http://127.0.0.1:${PORT} ..."
  cloudflared tunnel --url "http://127.0.0.1:${PORT}"
elif [[ "$MODE" == "domain" ]]; then
  CFG_FLAG=()
  if [[ -f "${REPO_ROOT}/deploy/cloudflare_tunnel_config.yml" ]]; then
    CFG_FLAG=(--config "${REPO_ROOT}/deploy/cloudflare_tunnel_config.yml")
  fi
  echo "[Cloudflare] Starting named domain tunnel '${TUNNEL_ARG}' -> http://127.0.0.1:${PORT} ..."
  cloudflared tunnel "${CFG_FLAG[@]}" run "$TUNNEL_ARG"
elif [[ "$MODE" == "token" ]]; then
  if [[ -z "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]]; then
    echo "[ERROR] Set CLOUDFLARE_TUNNEL_TOKEN environment variable for --token-tunnel mode."
    exit 1
  fi
  echo "[Cloudflare] Starting dashboard token tunnel -> http://127.0.0.1:${PORT} ..."
  cloudflared tunnel run --token "$CLOUDFLARE_TUNNEL_TOKEN"
fi
