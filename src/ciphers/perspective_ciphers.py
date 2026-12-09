"""Perspective-mode cipher plugins: vp_crosshair, converging_ray."""
from __future__ import annotations

import random
from typing import Any

import numpy as np

from .base import (
    CipherPlugin,
    extract_hanzi,
    normalize_answer,
    pick_decoys,
    pick_default_secret,
    split_secret_into_chunks,
    stable_seed,
)


def _legacy_seed_key(analysis: dict[str, Any], literature: dict[str, Any]) -> str:
    image_info = analysis.get("image") or {}
    return f"{image_info.get('filename', 'scene')}:{analysis.get('mode', 'perspective')}:{literature.get('id', '')}"


class VPCrosshairCipher(CipherPlugin):
    name = "vp_crosshair"
    mode = "perspective"
    display_name = "消失点九宫格瞄准"
    badge_en = "VP CROSSHAIR"
    description = "沿建筑透视斜线向远方延长定位消失点，读取 3×3 九宫格象限表中对应格子的通关口令。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return str(analysis.get("mode", "")) == "perspective"

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        image_info = dict(analysis.get("image") or {})
        seed_key = _legacy_seed_key(analysis, literature)
        local_rng = random.Random(stable_seed(seed_key))

        answer = normalize_answer(secret) if secret else pick_default_secret("perspective", local_rng)
        vp = metrics.get("vanishing_point")
        w = max(1, int(image_info.get("width", 1)))
        h = max(1, int(image_info.get("height", 1)))

        if vp is not None and len(vp) == 2:
            nx = float(np.clip(float(vp[0]) / w, 0.0, 0.9999))
            ny = float(np.clip(float(vp[1]) / h, 0.0, 0.9999))
            col_idx = min(2, int(nx * 3))
            row_idx = min(2, int(ny * 3))
            vp_desc = f"({float(vp[0]):.1f}, {float(vp[1]):.1f})，归一化坐标 ({nx:.2f}, {ny:.2f})"
        else:
            row_idx, col_idx = 1, 1
            vp_desc = "画面中央地平线（未检出显著收敛点，默认锚定 B2）"

        row_labels = ["A", "B", "C"]
        col_labels = ["1", "2", "3"]
        target_quad = f"{row_labels[row_idx]}{col_labels[col_idx]}"

        decoys = pick_decoys("perspective", 8, answer, local_rng)
        d_idx = 0
        grid_3x3 = []
        for r in range(3):
            row_cells = []
            for c in range(3):
                quad = f"{row_labels[r]}{col_labels[c]}"
                code = answer if quad == target_quad else decoys[d_idx]
                if quad != target_quad:
                    d_idx += 1
                row_cells.append({"quadrant": quad, "code": code})
            grid_3x3.append(row_cells)

        row_zh = ["上排 (A)", "中排 (B)", "下排 (C)"][row_idx]
        col_zh = ["左侧 (1)", "中央 (2)", "右侧 (3)"][col_idx]
        riddle_title = f"《{literature['work'].strip('《》')}》· 消失点九宫格瞄准"
        riddle_body = (
            "将实景画面均匀划分为 3×3 九宫格（行由上到下为 A、B、C，列由左到右为 1、2、3）。"
            "请沿长廊、柱列或道路两侧的透视斜线向远方延长，找出所有平行线在无穷远处汇聚的「消失点」所落入的九宫格象限，"
            "读取下方九宫格坐标表中该象限的口令即为通关密码。"
        )
        hint = f"沿透视线向远方收束，消失点大致落在画面的「{row_zh} · {col_zh}」象限。"
        solution_steps = [
            f"1. 几何引擎过滤近水平/近垂直线，通过加权交点投票锁定透视消失点：{vp_desc}。",
            f"2. 将消失点映射到 3×3 九宫格，落入象限：{target_quad}。",
            f"3. 在九宫格空间线索表中读取 {target_quad} 格，得到最终密码：{answer}。",
        ]
        return {
            "submode": "perspective_vp_9grid",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "perspective_9grid",
                "rows": row_labels,
                "cols": col_labels,
                "table": grid_3x3,
            },
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }


class ConvergingRayCipher(CipherPlugin):
    name = "converging_ray"
    mode = "perspective"
    display_name = "纵深梯形斜线藏字"
    badge_en = "CONVERGING RAY"
    description = "将密文排版为逐行收窄的透视梯形阵，依实景消失点水平落点（偏左/居中/偏右）沿对应射线自外向内读出密码。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return str(analysis.get("mode", "")) == "perspective"

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        image_info = dict(analysis.get("image") or {})
        vp = metrics.get("vanishing_point")
        w = max(1, int(image_info.get("width", 1)))

        if vp is not None and len(vp) == 2:
            nx = float(np.clip(float(vp[0]) / w, 0.0, 0.9999))
            vp_desc = f"x={float(vp[0]):.1f}（归一化水平位置 {nx:.2f}）"
        else:
            nx = 0.5
            vp_desc = "未检出显著偏移，默认居中（0.50）"

        if nx < 1.0 / 3.0:
            zone, zone_zh, ray_zh = "left", "偏左", "左斜边（每行首格）"
        elif nx > 2.0 / 3.0:
            zone, zone_zh, ray_zh = "right", "偏右", "右斜边（每行末格）"
        else:
            zone, zone_zh, ray_zh = "center", "居中", "中轴竖线（每行正中格）"

        raw_secret = normalize_answer(secret) if secret else pick_default_secret("perspective", rng, length=5)
        num_rows = 4 if len(raw_secret) <= 4 else 5
        if len(raw_secret) == num_rows:
            true_tokens = list(raw_secret)
        else:
            true_tokens = split_secret_into_chunks(raw_secret, num_rows)

        # Build two decoy words of the exact same chunk structure for the other two rays.
        decoy_candidates = [
            w for w in ("DEPTH", "VISTA", "TRAIL", "FOCUS", "POINT", "LIGHT", "ARCHS", "PATHS")
            if w != raw_secret
        ]
        rng.shuffle(decoy_candidates)
        d1_tokens = split_secret_into_chunks(decoy_candidates[0], num_rows)
        d2_tokens = split_secret_into_chunks(decoy_candidates[1], num_rows)

        if zone == "left":
            left_toks, center_toks, right_toks = true_tokens, d1_tokens, d2_tokens
        elif zone == "center":
            left_toks, center_toks, right_toks = d1_tokens, true_tokens, d2_tokens
        else:
            left_toks, center_toks, right_toks = d1_tokens, d2_tokens, true_tokens

        is_ascii = all(ord(c) < 128 for c in raw_secret)
        hanzi_pool = extract_hanzi(literature.get("excerpt", "")) or list("长廊平行线透视尽头消失点交汇深邃纵深")
        alpha_pool = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
        tok_len = max(1, len(true_tokens[0]))

        trapezoid_rows: list[list[str]] = []
        for i in range(num_rows):
            # Widths: e.g. for 5 rows -> 11, 9, 7, 5, 3; for 4 rows -> 9, 7, 5, 3
            row_width = 2 * (num_rows - i) + 1
            mid = row_width // 2
            row_tokens: list[str] = []
            for j in range(row_width):
                if j == 0:
                    row_tokens.append(left_toks[i])
                elif j == mid:
                    row_tokens.append(center_toks[i])
                elif j == row_width - 1:
                    row_tokens.append(right_toks[i])
                else:
                    if is_ascii:
                        filler = "".join(alpha_pool[rng.randrange(len(alpha_pool))] for _ in range(tok_len))
                    else:
                        filler = "".join(hanzi_pool[rng.randrange(len(hanzi_pool))] for _ in range(tok_len))
                    row_tokens.append(filler)
            trapezoid_rows.append(row_tokens)

        riddle_title = f"《{literature['work'].strip('《》')}》· 纵深梯形斜线藏字"
        riddle_body = (
            "下方字符阵列排布成逐行向远方收窄的「透视梯形」，模拟实景长廊的纵深收敛。"
            "请观察实景中平行线交汇的消失点位于画面水平方向的哪一侧："
            "若消失点「偏左（左 1/3）」则沿梯形「左斜边」自外向内读；"
            "若「居中（中 1/3）」则沿「中轴竖线」自外向内读；"
            "若「偏右（右 1/3）」则沿「右斜边」自外向内读，拼接即为通关密码。"
        )
        hint = f"实景消失点在水平方向上整体「{zone_zh}」，请沿梯形的「{ray_zh}」从最宽的一行读到最窄的一行。"
        solution_steps = [
            f"1. 几何引擎追踪透视斜线收敛，测得消失点水平落点 {vp_desc}，判定为「{zone_zh}」。",
            f"2. 根据透视梯形读字规则，「{zone_zh}」对应读取梯形的「{ray_zh}」。",
            f"3. 自外向内（由宽到窄）依次读出：{' → '.join(true_tokens)}，拼接得最终密码：{raw_secret}。",
        ]
        return {
            "submode": "converging_ray",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "converging_ray",
                "num_rows": num_rows,
                "rows": trapezoid_rows,
                "rules": [
                    {"zone": "偏左 (0~33%)", "ray": "左斜边（每行首字）"},
                    {"zone": "居中 (33%~67%)", "ray": "中轴竖线（每行正中字）"},
                    {"zone": "偏右 (67%~100%)", "ray": "右斜边（每行末字）"},
                ],
            },
            "hint": hint,
            "answer": raw_secret,
            "solution_steps": solution_steps,
        }
