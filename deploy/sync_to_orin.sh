#!/usr/bin/env bash
# 在 Mac 上一键将项目代码、典籍库、定向路线、小龙虾 Skill 及最新 LoRA 权重同步到 Jetson Orin Nano。
# 用法：
#   ./deploy/sync_to_orin.sh                     # 使用 deploy/orin.env 里的 ORIN_HOST
#   ./deploy/sync_to_orin.sh orin@192.168.55.1   # 临时指定 Orin SSH 地址
#   ./deploy/sync_to_orin.sh --with-all-images   # 连带全部训练集图片一起同步（默认仅同步样例图）
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

if [[ -f "$SCRIPT_DIR/orin.env" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/orin.env"
fi

ORIN_HOST="${ORIN_HOST:-orin@192.168.55.1}"
ORIN_DIR="${ORIN_DIR:-~/city_geo_puzzle}"
WITH_ALL_IMAGES=0
DRY_RUN=0

for arg in "$@"; do
    case "$arg" in
        --with-all-images) WITH_ALL_IMAGES=1 ;;
        --dry-run) DRY_RUN=1 ;;
        -h|--help)
            echo "用法: $0 [user@orin-ip] [--with-all-images] [--dry-run]"
            exit 0
            ;;
        *@*) ORIN_HOST="$arg" ;;
        *)
            echo "未知参数: $arg (运行 $0 --help 查看帮助)" >&2
            exit 2
            ;;
    esac
done

# 1. 自动寻找最新训好的 LoRA 权重目录
LATEST_LORA_RUN=""
if [[ -d "$ROOT_DIR/checkpoints/cn_clip_geo_lora" ]]; then
    LATEST_LORA_ADAPTER="$(python3 - "$ROOT_DIR/checkpoints/cn_clip_geo_lora" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
cands = []
for run_dir in root.glob("run-*"):
    ad = run_dir / "adapter"
    cfg = ad / "adapter_config.json"
    wt = ad / "adapter_model.safetensors"
    if cfg.is_file() and wt.is_file() and wt.stat().st_size > 0:
        cands.append((wt.stat().st_mtime, run_dir.name))
if cands:
    cands.sort(reverse=True)
    print(cands[0][1])
PY
)"
    LATEST_LORA_RUN="${LATEST_LORA_ADAPTER:-}"
fi

echo "================================================================"
echo "  城隅几何眼 · Mac -> Jetson Orin Nano 一键同步"
echo "----------------------------------------------------------------"
echo "  本机项目 : $ROOT_DIR"
echo "  目标板子 : ${ORIN_HOST}:${ORIN_DIR}"
echo "  最新 LoRA: ${LATEST_LORA_RUN:-（未找到，将使用零样本 Base）}"
echo "  图片模式 : $([[ $WITH_ALL_IMAGES -eq 1 ]] && echo '同步全部 data/images' || echo '轻量同步（仅带 8 张演示样例图）')"
echo "================================================================"

RSYNC_OPTS=(-avz --progress --human-readable)
if [[ $DRY_RUN -eq 1 ]]; then
    RSYNC_OPTS+=(--dry-run)
fi

if [[ $DRY_RUN -eq 0 ]]; then
    ssh "$ORIN_HOST" "mkdir -p $ORIN_DIR $ORIN_DIR/checkpoints/cn_clip_geo_lora $ORIN_DIR/data/images $ORIN_DIR/outputs"
fi

# 2. 同步核心源码、文档、部署脚本、OpenClaw Skill、文学库与定向路线
rsync "${RSYNC_OPTS[@]}" \
    --exclude '.git/' \
    --exclude '.DS_Store' \
    --exclude '.autosync/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.venv/' \
    --exclude 'outputs/' \
    --exclude 'checkpoints/' \
    --exclude 'data/images/' \
    --exclude 'data/*.bak' \
    --exclude 'deploy/orin.env' \
    "$ROOT_DIR/" "${ORIN_HOST}:${ORIN_DIR}/"

# 若本机已配置 deploy/orin.env，也一并同步过去方便板子直接读外设与 Webhook 配置
if [[ -f "$SCRIPT_DIR/orin.env" ]]; then
    rsync "${RSYNC_OPTS[@]}" "$SCRIPT_DIR/orin.env" "${ORIN_HOST}:${ORIN_DIR}/deploy/orin.env"
fi

# 3. 同步最新 LoRA 权重
if [[ -n "$LATEST_LORA_RUN" ]]; then
    echo ">>> 同步最新 LoRA 权重: checkpoints/cn_clip_geo_lora/$LATEST_LORA_RUN"
    rsync "${RSYNC_OPTS[@]}" \
        "$ROOT_DIR/checkpoints/cn_clip_geo_lora/$LATEST_LORA_RUN/" \
        "${ORIN_HOST}:${ORIN_DIR}/checkpoints/cn_clip_geo_lora/$LATEST_LORA_RUN/"
fi

# 4. 同步演示样例图（或全部图）
if [[ $WITH_ALL_IMAGES -eq 1 ]]; then
    echo ">>> 同步全部 data/images/ ..."
    rsync "${RSYNC_OPTS[@]}" "$ROOT_DIR/data/images/" "${ORIN_HOST}:${ORIN_DIR}/data/images/"
else
    echo ">>> 轻量同步各分类前 2 张样例图供板子离线演示 ..."
    SAMPLE_LIST="$(mktemp)"
    trap 'rm -f "$SAMPLE_LIST"' EXIT
    python3 - "$ROOT_DIR" >"$SAMPLE_LIST" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
imgs_root = root / "data" / "images"
picked = set()

# 先纳入定向路线里指定的 sample_image
for fp in (root / "data" / "campaigns").glob("*.json"):
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
        for cp in data.get("checkpoints") or []:
            rel = str(cp.get("sample_image") or "").strip().lstrip("/")
            if rel.startswith("data/images/") and (root / rel).is_file():
                picked.add(rel[len("data/images/"):])
    except Exception:
        pass

# 再补齐每个类别前 2 张图
for cat in ("grid", "symmetry", "circle", "perspective"):
    cdir = imgs_root / cat
    if not cdir.is_dir():
        continue
    cnt = 0
    for f in sorted(cdir.iterdir()):
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            picked.add(f"{cat}/{f.name}")
            cnt += 1
            if cnt >= 2:
                break

for rel in sorted(picked):
    print(rel)
PY
    if [[ -s "$SAMPLE_LIST" ]]; then
        rsync "${RSYNC_OPTS[@]}" --files-from="$SAMPLE_LIST" \
            "$ROOT_DIR/data/images/" "${ORIN_HOST}:${ORIN_DIR}/data/images/"
    fi
fi

echo ""
echo "✅ 同步完成！接下来在 Orin Nano 上执行："
echo "   ssh $ORIN_HOST"
echo "   cd $ORIN_DIR"
echo "   bash deploy/orin_setup.sh      # 首次运行，配好环境与模型缓存"
echo "   bash deploy/run_orin.sh        # 一键启动边缘视觉服务（自动低显存模式）"
echo "   bash openclaw_skill/install_skill.sh   # 一键安装小龙虾 Skill"
