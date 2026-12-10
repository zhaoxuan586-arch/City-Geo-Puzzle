#!/usr/bin/env bash
# 在 Jetson Orin Nano 上首次运行的一键环境初始化脚本。
# 特点：
#   1. 优先复用系统已安装的 NVIDIA CUDA PyTorch (--system-site-packages)，绝不用普通 PyPI CPU wheel 覆盖它！
#   2. 自动安装项目轻量依赖（transformers/peft/fastapi/uvicorn/opencv）。
#   3. 可选预下载 HuggingFace 模型到本地缓存（--warmup），答辩现场可完全断网秒开。
# 用法：
#   bash deploy/orin_setup.sh
#   bash deploy/orin_setup.sh --warmup    # 同时预缓存视觉模型权重
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
VENV_DIR="${CITY_GEO_VENV:-$HOME/.venvs/city_geo_puzzle}"
WARMUP=0
SKIP_PIP=0

if [[ -f "$SCRIPT_DIR/orin.env" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/orin.env"
fi

for arg in "$@"; do
    case "$arg" in
        --warmup) WARMUP=1 ;;
        --skip-pip) SKIP_PIP=1 ;;
        -h|--help)
            echo "用法: $0 [--warmup] [--skip-pip]"
            exit 0
            ;;
    esac
done

echo "================================================================"
echo "  城隅几何眼 · Jetson Orin Nano 首次环境体检与初始化"
echo "================================================================"

if [[ -r /proc/device-tree/model ]]; then
    echo "硬件型号: $(tr -d '\0' </proc/device-tree/model)"
fi
if command -v free >/dev/null 2>&1; then
    echo "内存情况:"
    free -h | sed 's/^/  /'
fi

# 1. 选择 Python 3.10+
PY_BIN=""
for cand in python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
        PY_BIN="$(command -v "$cand")"
        break
    fi
done
if [[ -z "$PY_BIN" ]]; then
    echo "❌ 未找到 python3，请先安装 Python 3.10 或 3.11。" >&2
    exit 1
fi
echo "基础 Python: $PY_BIN ($("$PY_BIN" --version 2>&1))"

# 2. 创建保留系统 NVIDIA PyTorch 的虚拟环境
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo ">>> 创建虚拟环境（继承系统 NVIDIA CUDA PyTorch）: $VENV_DIR"
    "$PY_BIN" -m venv --system-site-packages "$VENV_DIR"
else
    echo ">>> 复用已有虚拟环境: $VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"

# 3. 检查 PyTorch 与 CUDA 状态
TORCH_INFO="$("$VENV_PY" - <<'PY' 2>/dev/null || echo "MISSING"
import torch
print(f"{torch.__version__}|cuda={torch.cuda.is_available()}|count={torch.cuda.device_count()}")
PY
)"
echo "PyTorch 状态: $TORCH_INFO"
if [[ "$TORCH_INFO" == "MISSING" ]]; then
    echo "⚠️  当前环境未检测到 PyTorch！"
    echo "   请按 NVIDIA Jetson 官方指南安装匹配你 JetPack 版本的 PyTorch wheel（不要直接 pip install torch 覆盖成 CPU 版）："
    echo "   https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html"
    echo "   （若只想先跑通离线纯 OpenCV 几何模式，可继续安装轻量依赖并以 --geometry-only 启动）"
elif [[ "$TORCH_INFO" == *"cuda=False"* ]]; then
    echo "⚠️  检测到 PyTorch 但 torch.cuda.is_available() 为 False，可能装成了 CPU 版 wheel；建议核查 Jetson CUDA PyTorch。"
fi

# 4. 安装项目依赖（不触碰 torch/torchvision）
if [[ $SKIP_PIP -eq 0 ]]; then
    echo ">>> 安装/校验项目依赖（requirements.txt）..."
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install -r "$ROOT_DIR/requirements.txt"
    # 可选串口支持（供串口机械臂触发）
    "$VENV_PY" -m pip install pyserial >/dev/null 2>&1 || true
fi

# 5. 检查本地 TTS 语音工具与摄像头工具（仅提示，不强行 sudo）
echo ">>> 检查 Orin 外设工具..."
for tool in espeak-ng espeak fswebcam ffmpeg; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo "  [OK] $tool"
    else
        echo "  [--] 未安装 $tool（如需语音播报或命令行拍照，可执行: sudo apt-get install -y espeak-ng fswebcam）"
    fi
done

# 6. 可选预热下载视觉模型到本地缓存
if [[ $WARMUP -eq 1 ]]; then
    if [[ -n "${HF_ENDPOINT:-}" ]]; then
        export HF_ENDPOINT
        echo ">>> 使用镜像预缓存 HuggingFace 模型: $HF_ENDPOINT"
    else
        echo ">>> 预缓存 HuggingFace 模型（官方源）..."
    fi
    "$VENV_PY" - "$ROOT_DIR" <<'PY'
import sys
from pathlib import Path
from transformers import AutoImageProcessor, AutoModel, ChineseCLIPModel, ChineseCLIPProcessor, pipeline

print("1/3 缓存 Depth Anything V2 Small ...")
pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device="cpu")
print("2/3 缓存 DINOv2 Small ...")
AutoImageProcessor.from_pretrained("facebook/dinov2-small")
AutoModel.from_pretrained("facebook/dinov2-small")
print("3/3 缓存 Chinese-CLIP ViT-B/16 ...")
ChineseCLIPProcessor.from_pretrained("OFA-Sys/chinese-clip-vit-base-patch16")
ChineseCLIPModel.from_pretrained("OFA-Sys/chinese-clip-vit-base-patch16")
print("✅ 全部视觉权重已缓存到本地，后续可离线 --local-files-only 秒开！")
PY
fi

# 7. 运行离线冒烟测试确认基础通路
echo ">>> 运行离线几何与外设桥接自检..."
(cd "$ROOT_DIR" && "$VENV_PY" -m src.hardware_bridge --test --mode log >/dev/null)
echo "  [OK] 硬件/小龙虾事件桥接器自检通过"

echo ""
echo "================================================================"
echo "  ✅ Orin Nano 初始化完成！"
echo "  省内存与性能小贴士（8GB Orin Nano 强烈建议）："
echo "    1) 开启 25W/MAXN 满血模式: sudo nvpmodel -m 2 && sudo jetson_clocks"
echo "    2) 若通过 SSH 连板子，可关桌面省 1GB+ 内存: sudo systemctl isolate multi-user.target"
echo "    3) 一键启动服务: bash deploy/run_orin.sh"
echo "================================================================"
