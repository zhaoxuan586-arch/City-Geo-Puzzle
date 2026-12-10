#!/usr/bin/env bash
# One-command launcher for City Geo Puzzle local Web workbench (Mac MPS / Jetson Orin CUDA / CPU).
set -euo pipefail
cd -- "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root="$PWD"

python="${CITY_GEO_PYTHON:-}"
if [[ -z "$python" ]]; then
    for p in "$HOME/.venvs/city_geo_puzzle/bin/python" "$root/.venv/bin/python" "${VIRTUAL_ENV:-/nonexistent}/bin/python"; do
        if [[ -x "$p" ]]; then python="$p"; break; fi
    done
fi
if [[ -z "$python" || ! -x "$python" ]]; then
    echo '找不到项目的 Python 环境（默认检查 ~/.venvs/city_geo_puzzle/bin/python），请先按 README 创建虚拟环境，或设置 CITY_GEO_PYTHON=/绝对路径/bin/python。' >&2
    exit 2
fi

if ! "$python" -c "import fastapi, uvicorn, multipart" >/dev/null 2>&1; then
    echo "缺少轻量 Web 依赖（fastapi / uvicorn / python-multipart）。请先运行：" >&2
    echo "  \"$python\" -m pip install fastapi uvicorn python-multipart" >&2
    exit 2
fi

port="8000"
scheme="http"
prev=""
for arg in "$@"; do
    if [[ "$prev" == "--port" ]]; then
        port="$arg"
        prev=""
        continue
    fi
    case "$arg" in
        --port) prev="--port" ;;
        --port=*) port="${arg#--port=}" ;;
        --https|--ssl-certfile|--ssl-certfile=*) scheme="https" ;;
    esac
done

lan_ip=""
if command -v ipconfig >/dev/null 2>&1; then
    lan_ip="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
fi
if [[ -z "$lan_ip" ]]; then
    lan_ip="$("$python" -c '
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    s.connect(("8.8.8.8", 80))
    print(s.getsockname()[0])
except Exception:
    print("127.0.0.1")
finally:
    s.close()
' 2>/dev/null || echo "127.0.0.1")"
fi

echo "================================================================"
echo "  城隅几何眼 · 实景出题工坊（本地 Web 工作台）"
echo "----------------------------------------------------------------"
echo "  Python 环境 : $python"
echo "  本机访问地址: ${scheme}://127.0.0.1:${port}"
echo "  局域网地址  : ${scheme}://${lan_ip}:${port}  (手机同 Wi-Fi 可直接访问)"
if [[ "$scheme" == "http" ]]; then
    echo "  提示        : 户外手机使用 GPS/PWA 请加 --https 参数启动"
fi
echo "================================================================"

exec "$python" -u "$root/web_app.py" "$@"
