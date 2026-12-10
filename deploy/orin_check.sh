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
echo "=== 4. 城隅几何眼 HTTP API 健康检查 (127.0.0.1:${PORT}) ==="
if command -v curl >/dev/null 2>&1; then
    curl -sS --max-time 3 "http://127.0.0.1:${PORT}/api/health" && echo "" || echo "  ⚠️  服务尚未启动（请先运行 bash deploy/run_orin.sh）"
fi
