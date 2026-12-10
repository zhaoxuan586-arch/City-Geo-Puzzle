#!/usr/bin/env bash
# 一键将 city-geo-puzzle Skill 安装到 OpenClaw（小龙虾）的 skills 目录。
# 用法：
#   bash openclaw_skill/install_skill.sh
#   bash openclaw_skill/install_skill.sh --target ~/.openclaw/skills
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SKILL_SRC="$SCRIPT_DIR/city-geo-puzzle"
TARGET_BASE="${OPENCLAW_SKILLS_DIR:-$HOME/.openclaw/skills}"

for arg in "$@"; do
    case "$arg" in
        --target=*) TARGET_BASE="${arg#--target=}" ;;
        -h|--help)
            echo "用法: $0 [--target=/path/to/openclaw/skills]"
            exit 0
            ;;
    esac
done

mkdir -p "$TARGET_BASE"
DEST="$TARGET_BASE/city-geo-puzzle"
rm -rf "$DEST"
cp -R "$SKILL_SRC" "$DEST"
chmod +x "$DEST/scripts/claw_bridge.py"

echo "✅ 已安装 OpenClaw Skill 到: $DEST"
echo "   快速自检:"
echo "   python3 \"$DEST/scripts/claw_bridge.py\" health"
