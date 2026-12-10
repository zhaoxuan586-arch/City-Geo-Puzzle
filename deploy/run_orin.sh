#!/usr/bin/env bash
# Jetson Orin Nano 一键启动脚本：自动加载 deploy/orin.env 并以 --low-memory 模式启动 Web/API 服务。
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

if [[ -f "$SCRIPT_DIR/orin.env" ]]; then
    # shellcheck disable=SC1091
    set -a
    source "$SCRIPT_DIR/orin.env"
    set +a
fi

PORT="${CITY_GEO_PORT:-8000}"
PYTHON="${CITY_GEO_PYTHON:-$HOME/.venvs/city_geo_puzzle/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON="$(command -v python3)"
fi

export DEVICE_TRIGGER_MODE="${DEVICE_TRIGGER_MODE:-log,tts}"
export CAMPAIGN_COMPLETE_CMD="${CAMPAIGN_COMPLETE_CMD:-$PYTHON -m src.hardware_bridge}"
if [[ -z "${CAMPAIGN_COMPLETE_WEBHOOK_URL:-}" && -n "${OPENCLAW_WEBHOOK_URL:-}" ]]; then
    export CAMPAIGN_COMPLETE_WEBHOOK_URL="$OPENCLAW_WEBHOOK_URL"
fi

echo ">>> Orin Nano 边缘模式：自动启用 --low-memory，外设触发=${DEVICE_TRIGGER_MODE}"
exec bash "$ROOT_DIR/run_web.sh" --port "$PORT" --low-memory "$@"
