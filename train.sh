#!/usr/bin/env bash
# Local one-command Chinese-CLIP LoRA training. Never rewrites source data.
set -euo pipefail
cd -- "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root="$PWD"
mode=train
local_only=1
epochs=12
batch=16
grad_accum=1
lr=1e-4
lora_scope=qkvo
use_dora=0
device=auto
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check) mode=check; shift ;;
        --smoke) mode=smoke; shift ;;
        --download-model) local_only=0; shift ;;
        --dora) use_dora=1; shift ;;
        --epochs|--batch-size|--grad-accum|--lr|--learning-rate|--device|--lora-scope)
            [[ $# -gt 1 ]] || { echo "$1 需要一个值" >&2; exit 2; }
            case "$1" in --epochs) epochs="$2";; --batch-size) batch="$2";; --grad-accum) grad_accum="$2";; --lr|--learning-rate) lr="$2";; --device) device="$2";; --lora-scope) lora_scope="$2";; esac
            shift 2 ;;
        -h|--help)
            echo '用法: ./train.sh [--check|--smoke] [--epochs N] [--batch-size N] [--grad-accum N] [--lr RATE] [--lora-scope qkv|qkvo|qkvo_mlp] [--dora] [--device auto|mps|cuda|cpu] [--download-model]'
            echo '默认训练 12 轮、batch 16、梯度累积 1、lr 1e-4、QKVO rsLoRA + 几何增强 + EMA + WiSE-FT + Tip-Adapter 缓存；仅读取本地模型缓存。'
            exit 0 ;;
        *) echo "未知选项：$1（运行 ./train.sh --help）" >&2; exit 2 ;;
    esac
done
[[ "$epochs" =~ ^[1-9][0-9]*$ && "$batch" =~ ^[1-9][0-9]*$ && "$batch" -ge 2 && "$grad_accum" =~ ^[1-9][0-9]*$ ]] || { echo '轮数与梯度累积须为正整数，batch 至少 2。' >&2; exit 2; }
case "$device" in auto|mps|cuda|cpu) ;; *) echo '设备只接受 auto、mps、cuda 或 cpu。' >&2; exit 2;; esac
case "$lora_scope" in qkv|qkvo|qkvo_mlp) ;; *) echo 'lora-scope 只接受 qkv、qkvo 或 qkvo_mlp。' >&2; exit 2;; esac

python="${CITY_GEO_PYTHON:-}"
if [[ -z "$python" ]]; then
    for p in "$HOME/.venvs/city_geo_puzzle/bin/python" "$root/.venv/bin/python" "${VIRTUAL_ENV:-/nonexistent}/bin/python"; do
        if [[ -x "$p" ]]; then python="$p"; break; fi
    done
fi
if [[ -z "$python" || ! -x "$python" ]]; then
    echo '找不到项目的 Python 环境，请按 README 安装，或设置 CITY_GEO_PYTHON=/绝对路径/bin/python。' >&2
    exit 2
fi

train="$root/data/train_pairs.jsonl"
val="$root/data/val_pairs.jsonl"
# This dataset records paths as data/images/..., relative to the project root.
# Validate exact image contents across the split; keep the validation set out of fitting.
"$python" -u - "$root" "$train" "$val" <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from src.train_chinese_clip_lora import open_rgb, read_pairs

root, train_path, val_path = map(Path, sys.argv[1:])

def read_split(path):
    pairs = read_pairs(path, root)
    counts = Counter()
    hashes = set()
    for pair in pairs:
        if not pair.image.is_relative_to(root / 'data' / 'images'):
            raise ValueError(f'图像必须在 data/images/ 内：{pair.image}')
        key = sha256(pair.image.read_bytes()).hexdigest()
        if key not in hashes:
            open_rgb(pair.image).close()
            hashes.add(key)
        counts[pair.image.parent.name] += 1
    return pairs, hashes, counts

try:
    tr, tr_hashes, tr_counts = read_split(train_path)
    va, va_hashes, va_counts = read_split(val_path)
    overlap = tr_hashes & va_hashes
    if overlap:
        raise ValueError(f'训练与验证集合有 {len(overlap)} 张字节相同的图片；先去重再训练。')
except (OSError, ValueError) as exc:
    sys.exit(f'数据检查未通过：{exc}')
print(f'数据检查通过：训练 {len(tr)} 条、验证 {len(va)} 条，跨集合完全重复图 0 张。')
print(f'类别：{dict(sorted(tr_counts.items()))}；验证集仅做数据检查，不参与训练。')
PY
if [[ "$mode" == check ]]; then exit 0; fi

store="$root/checkpoints/cn_clip_geo_lora"
mkdir -p "$store"
if [[ "$mode" == smoke ]]; then
    run=$(mktemp -d "$store/smoke-$(date +%Y%m%d-%H%M%S)-XXXXXX")
    shortlist="$run/smoke_pairs.jsonl"
    "$python" - "$train" "$shortlist" <<'PY'
import json
from pathlib import Path
import sys
source, output = map(Path, sys.argv[1:])
rows, seen = [], set()
for line in source.read_text(encoding='utf-8-sig').splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    text = row['text'].strip()
    if text not in seen:
        rows.append(row)
        seen.add(text)
    if len(rows) == 4:
        break
if len(rows) < 2:
    sys.exit('至少需要两条不同描述。')
output.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
PY
    train="$shortlist"; epochs=1; batch=4
else
    run=$(mktemp -d "$store/run-$(date +%Y%m%d-%H%M%S)-XXXXXX")
fi
args=(
    --pairs "$train" --image-root "$root" --output-dir "$run/adapter"
    --device "$device" --epochs "$epochs" --batch-size "$batch" --gradient-accumulation-steps "$grad_accum"
    --learning-rate "$lr" --rank 16 --alpha 32 --lora-scope "$lora_scope" --use-rslora
)
if [[ "$use_dora" == 1 ]]; then args+=(--use-dora); fi
if [[ "$mode" != smoke ]]; then
    args+=(--val-pairs "$val" --augment --ema-decay 0.99 --wise-ft --build-tip-cache)
fi
if [[ "$local_only" == 1 ]]; then args+=(--local-files-only); fi
echo "本次输出：$run"
"$python" -u -m src.train_chinese_clip_lora "${args[@]}" 2>&1 | tee "$run/training.log"
test -s "$run/adapter/adapter_model.safetensors"
test -s "$run/adapter/adapter_config.json"
if [[ "$mode" == smoke ]]; then echo "冒烟训练通过（不作为正式权重）：$run/adapter"
else echo "训练完成，LoRA 权重：$run/adapter"; fi
