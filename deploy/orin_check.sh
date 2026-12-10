#!/usr/bin/env bash
# Orin Nano 现场答辩 1 分钟体检脚本：查内存/CUDA/功耗模式/USB摄像头/串口/热敏打印机/API健康
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
if [[ -f "$SCRIPT_DIR/orin.env" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/orin.env"
fi
PORT="${CITY_GEO_PORT:-8000}"

echo "=== 1. 硬件与内存 ==="
[[ -r /proc/device-tree/model ]] && echo "Model: $(tr -d '\0' </proc/device-tree/model)"
command -v free >/dev/null 2>&1 && free -h
command -v nvpmodel >/dev/null 2>&1 && nvpmodel -q 2>/dev/null | head -n 2 || true

echo ""
echo "=== 2. Python 与 CUDA ==="
PY="${CITY_GEO_PYTHON:-$HOME/.venvs/city_geo_puzzle/bin/python}"
[[ ! -x "$PY" ]] && PY="$(command -v python3 || true)"
"$PY" - <<'PY' 2>/dev/null || echo "PyTorch 检查失败"
import torch
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(), "| mps:", getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available())
PY

echo ""
echo "=== 3. 物理外设探测（摄像头 / 串口机械臂 / USB 小票机）==="
ls -l /dev/video* 2>/dev/null || echo "  未检测到 /dev/video* USB 摄像头"
ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || echo "  未检测到 /dev/ttyUSB* 或 /dev/ttyACM* 串口设备"
ls -l /dev/usb/lp* 2>/dev/null || echo "  未检测到 /dev/usb/lp* 热敏打印机"

echo ""
echo "=== 4. 磁盘余量与产物目录检查 ==="
df -h "$ROOT_DIR" | tail -n 2
if [[ -d "$ROOT_DIR/outputs" ]]; then
    du -sh "$ROOT_DIR/outputs" 2>/dev/null || true
fi

echo ""
echo "=== 5. 城隅几何眼 HTTP API、静态资源与安全自检 (127.0.0.1:${PORT}) ==="
if command -v curl >/dev/null 2>&1; then
    HEALTH_JSON="$(curl -sS --max-time 3 "http://127.0.0.1:${PORT}/api/health" || true)"
    if [[ -n "$HEALTH_JSON" ]]; then
        "$PY" - "$HEALTH_JSON" <<'PY'
import json, sys
try:
    h = json.loads(sys.argv[1])
    print("  status:", h.get("status"), "| device:", h.get("device"), "| lora:", h.get("clip_lora_enabled"), "| admin_token:", h.get("admin_token_configured"))
    print("  limiter:", h.get("inference_limiter"))
    print("  storage_limits:", h.get("storage_limits"))
except Exception as exc:
    print("  ⚠️  /api/health 返回解析失败:", exc)
PY
        for asset in "/static/styles.css" "/static/app.js" "/manifest.webmanifest" "/sw.js"; do
            code="$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "http://127.0.0.1:${PORT}${asset}" || echo "000")"
            echo "  GET ${asset} -> HTTP ${code}"
        done
        if [[ -f "$ROOT_DIR/outputs/campaigns/sessions.json" ]]; then
            sec_code="$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "http://127.0.0.1:${PORT}/outputs/campaigns/sessions.json" || echo "000")"
            echo "  安全校验 GET /outputs/campaigns/sessions.json -> HTTP ${sec_code} (期望 403)"
        fi
    else
        echo "  ⚠️  服务尚未启动（请先运行 bash deploy/run_orin.sh）"
    fi
fi
