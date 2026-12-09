"""Dual-Geometry Chained Cipher ("一图双关"): combine two geometric structures in one photo."""
from __future__ import annotations

import random
from typing import Any

from .base import (
    CipherPlugin,
    MIRROR_COLS,
    MIRROR_ROWS,
    caesar_shift_text,
    normalize_answer,
    pick_default_secret,
)

MODE_ZH = {
    "grid": "网格立面",
    "symmetry": "中轴对称",
    "circle": "圆环穹顶",
    "perspective": "纵深透视",
}

DEFAULT_SECONDARY = {
    "grid": "symmetry",
    "symmetry": "grid",
    "circle": "symmetry",
    "perspective": "symmetry",
}

PERSP_ROWS = ("A", "B", "C")
PERSP_COLS = ("1", "2", "3")


def _pick_dual_modes(analysis: dict[str, Any]) -> tuple[str, str]:
    primary = str(analysis.get("mode", "grid"))
    if primary not in MODE_ZH:
        primary = "grid"
    cls = analysis.get("classification") or {}
    active = [m for m in (cls.get("active_modes") or []) if m in MODE_ZH]
    if len(active) >= 2:
        return active[0], active[1]
    cands = [
        str(c.get("mode"))
        for c in (cls.get("candidates") or [])
        if str(c.get("mode")) in MODE_ZH
    ]
    for c in cands:
        if c != primary:
            return primary, c
    return primary, DEFAULT_SECONDARY.get(primary, "grid")


def _build_stage1_key(
    mode_a: str,
    metrics_a: dict[str, Any],
    rng: random.Random,
) -> tuple[int, dict[str, Any], str, str]:
    """Build Stage-1 geometry payload that deterministically yields an integer key K1 in [2, 7]."""
    k1 = rng.randint(2, 7)

    if mode_a == "symmetry":
        side = str(metrics_a.get("anomaly_side") or "right")
        band = str(metrics_a.get("anomaly_band") or "middle")
        side_cn = "左翼" if side == "left" else "右翼"
        band_cn = {"top": "上部", "middle": "中部", "bottom": "下部"}.get(band, "中部")
        used = {k1}
        table = []
        for r_key, r_cn in MIRROR_ROWS:
            row_cells = []
            for c_key, c_cn in MIRROR_COLS:
                if r_key == band and c_key == side:
                    val = k1
                else:
                    val = rng.randint(2, 9)
                    while val in used and len(used) < 8:
                        val = rng.randint(2, 9)
                    used.add(val)
                row_cells.append({"region": f"{r_cn}{c_cn}", "code": f"K₁ = {val}"})
            table.append(row_cells)
        payload = {
            "type": "mirror_6grid",
            "rows": [r[1] for r in MIRROR_ROWS],
            "cols": [c[1] for c in MIRROR_COLS],
            "table": table,
        }
        prompt = "先以「中轴对称」视角审视照片，找出左右镜像破缺最显著的区域，在下方 2×3 镜像表中读出第一重数字密钥 K₁。"
        step = f"第一重（中轴对称）：实景对称破缺位于「{band_cn}{side_cn}」，查 2×3 镜像表得中间密钥 K₁ = {k1}。"
        return k1, payload, prompt, step

    if mode_a == "perspective":
        qx = int(metrics_a.get("quadrant_col", 1) or 1)
        qy = int(metrics_a.get("quadrant_row", 1) or 1)
        qx = max(0, min(2, qx))
        qy = max(0, min(2, qy))
        target_q = f"{PERSP_ROWS[qy]}{PERSP_COLS[qx]}"
        table = []
        for r_idx, r_lbl in enumerate(PERSP_ROWS):
            row_cells = []
            for c_idx, c_lbl in enumerate(PERSP_COLS):
                q = f"{r_lbl}{c_lbl}"
                val = k1 if q == target_q else rng.randint(2, 9)
                if q != target_q and val == k1:
                    val = (k1 % 8) + 2
                row_cells.append({"quadrant": q, "code": f"K₁ = {val}"})
            table.append(row_cells)
        payload = {
            "type": "perspective_9grid",
            "rows": list(PERSP_ROWS),
            "cols": list(PERSP_COLS),
            "table": table,
        }
        prompt = "先以「纵深透视」视角追踪照片中平行线条汇聚的消失点，定位其所在的九宫格象限，读出第一重数字密钥 K₁。"
        step = f"第一重（纵深透视）：透视消失点落于九宫格「{target_q}」象限，查表得中间密钥 K₁ = {k1}。"
        return k1, payload, prompt, step

    if mode_a == "grid":
        rows = max(2, int(metrics_a.get("rows", 4) or 4))
        cols = max(2, int(metrics_a.get("cols", 5) or 5))
        target_dim = f"{rows}×{cols}"
        dims = [target_dim]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1)):
            rr, cc = max(2, rows + dr), max(2, cols + dc)
            cand = f"{rr}×{cc}"
            if cand not in dims:
                dims.append(cand)
        rng.shuffle(dims)
        entries = []
        for d in dims[:5]:
            val = k1 if d == target_dim else ((k1 + len(entries) + 1) % 8) + 2
            entries.append({"dimension": d, "code": f"K₁ = {val}"})
        payload = {"type": "dimension_table", "entries": entries}
        prompt = "先以「网格立面」视角数清照片主立面的规整窗格行数与列数（行×列），在维度索引表中提取第一重数字密钥 K₁。"
        step = f"第一重（网格立面）：建筑主窗格维度为「{target_dim}」，查索引表得中间密钥 K₁ = {k1}。"
        return k1, payload, prompt, step

    # circle
    angle_deg = float(metrics_a.get("angle_deg", metrics_a.get("clock_angle_deg", 90.0)) or 90.0) % 360.0
    sector = int(round(angle_deg / 30.0)) % 12
    hour_lbl = 12 if sector == 0 else sector
    entries = []
    hours = [hour_lbl]
    for off in (2, 4, 7, 9):
        h = ((hour_lbl - 1 + off) % 12) + 1
        if h not in hours:
            hours.append(h)
    rng.shuffle(hours)
    for h in hours[:5]:
        val = k1 if h == hour_lbl else ((k1 + h) % 8) + 2
        entries.append({"dimension": f"{h} 点钟方位", "code": f"K₁ = {val}"})
    payload = {"type": "dimension_table", "entries": entries}
    prompt = "先以「圆环穹顶」视角观察照片中圆形结构的指向/主轴方位（对应钟面 1~12 点），在方位表中查出第一重数字密钥 K₁。"
    step = f"第一重（圆环穹顶）：圆形特征主轴指向约「{hour_lbl} 点钟方位」（{angle_deg:.0f}°），查表得中间密钥 K₁ = {k1}。"
    return k1, payload, prompt, step


def _build_stage2_cipher(
    mode_b: str,
    k1: int,
    answer: str,
    rng: random.Random,
) -> tuple[dict[str, Any], str, str]:
    """Build Stage-2 interactive cipher parameterized directly by Stage-1 key K1."""
    if mode_b == "grid":
        rows, cols = 4, 4
        target_row = ((k1 - 1) % rows) + 1  # 1-indexed
        target_col = ((k1 * 2 - 1) % cols) + 1  # 1-indexed
        # Build a 4x4 matrix of short code tokens; the cell (target_row, target_col) holds `answer`.
        decoys = [
            "ARCH", "DOME", "GATE", "AXIS", "LINE", "CODE", "VOID", "ECHO",
            "PATH", "RING", "NOON", "TWIN", "DEEP", "STAR", "HALL", "DOOR",
            "BEAM", "GRID", "PRISM", "VAULT", "PLAZA", "TOWER", "CODEX", "ORBIT",
        ]
        pool = [w for w in decoys if normalize_answer(w) != normalize_answer(answer)]
        rng.shuffle(pool)
        matrix = []
        p_idx = 0
        for r in range(1, rows + 1):
            row_vals = []
            for c in range(1, cols + 1):
                if r == target_row and c == target_col:
                    row_vals.append(answer)
                else:
                    row_vals.append(pool[p_idx % len(pool)])
                    p_idx += 1
            matrix.append(row_vals)
        payload = {
            "type": "grid_matrix",
            "row_start": 1,
            "col_start": 1,
            "rows": rows,
            "cols": cols,
            "matrix": matrix,
        }
        bridge_rule = (
            f"将第一重密钥 K₁ 代入网格坐标公式：行号 R = ((K₁ - 1) mod {rows}) + 1，"
            f"列号 C = ((2×K₁ - 1) mod {cols}) + 1，点击下方矩阵中对应的坐标格即得最终通关口令。"
        )
        step = f"第二重（网格立面）：代入 K₁ = {k1}，算得 R = {target_row}、C = {target_col}，定位网格坐标 R{target_row}C{target_col} 读出最终答案「{answer}」。"
        return payload, bridge_rule, step

    if mode_b == "perspective":
        # Converging ray trapezoid: K1 mod 3 selects left / center / right ray!
        ray_idx = k1 % 3  # 0=左沿, 1=中轴, 2=右沿
        ray_names = {0: "左沿收敛线", 1: "中央透视中轴", 2: "右沿收敛线"}
        n_rows = len(answer)
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        rows_data = []
        for i, ch in enumerate(answer):
            row_len = 5
            row_chars = [alphabet[rng.randrange(26)] for _ in range(row_len)]
            if ray_idx == 0:
                row_chars[0] = ch
            elif ray_idx == 1:
                row_chars[row_len // 2] = ch
            else:
                row_chars[-1] = ch
            rows_data.append(row_chars)
        payload = {
            "type": "converging_ray",
            "rows": rows_data,
            "rules": [
                {"zone": "K₁ mod 3 = 0", "ray": "沿左沿收敛线由近及远连读"},
                {"zone": "K₁ mod 3 = 1", "ray": "沿中央透视中轴由近及远连读"},
                {"zone": "K₁ mod 3 = 2", "ray": "沿右沿收敛线由近及远连读"},
            ],
        }
        bridge_rule = (
            "计算第一重密钥 K₁ 除以 3 的余数（K₁ mod 3），对照下方规则锁定唯一一条纵深透视射线，"
            "由近及远逐层点亮并连读字符即得最终密码。"
        )
        step = f"第二重（纵深透视）：K₁ mod 3 = {ray_idx}，锁定「{ray_names[ray_idx]}」，由近及远连读得最终答案「{answer}」。"
        return payload, bridge_rule, step

    # circle or symmetry -> interactive Caesar Wheel with shift = K1 (+2 for symmetry distinction)
    shift = (k1 % 11) + 1
    ciphertext = caesar_shift_text(answer, shift)
    payload = {
        "type": "caesar_cipher",
        "ciphertext": ciphertext,
        "shift_hint": "由第一重密钥 K₁ 决定",
    }
    if mode_b == "circle":
        bridge_rule = "将第一重密钥 K₁ 代入偏移公式 N = (K₁ mod 11) + 1，旋转下方圆环凯撒转盘 N 格即可逆推出最终密码。"
        step = f"第二重（圆环穹顶）：代入 K₁ = {k1} 得转盘偏移量 N = {shift}，将密文「{ciphertext}」向左回转 {shift} 格得最终答案「{answer}」。"
    else:
        bridge_rule = "将第一重密钥 K₁ 代入镜像偏移公式 N = (K₁ mod 11) + 1，在下方转盘中逆推对称密文即得最终密码。"
        step = f"第二重（中轴对称）：代入 K₁ = {k1} 得偏移量 N = {shift}，逆推密文「{ciphertext}」得最终答案「{answer}」。"
    return payload, bridge_rule, step


class DualGeoChainCipher(CipherPlugin):
    """Two-stage linked cipher that exploits two co-occurring geometric structures in one photo."""

    name = "dual_geo_chain"
    mode = "dual_geo"
    display_name = "一图双关 · 复合几何连环"
    badge_en = "DUAL-GEO CHAIN"
    description = "当同一张建筑照片同时命中两种几何结构时触发：先从第一重几何提取密钥 K₁，再代入同一张图的第二重几何坐标/转盘解密。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        cls = analysis.get("classification") or {}
        active = cls.get("active_modes") or []
        return len(active) >= 2 or bool(analysis.get("dual_geo_metrics"))

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        mode_a, mode_b = _pick_dual_modes(analysis)
        dual_metrics = analysis.get("dual_geo_metrics") or {}
        metrics_a = dual_metrics.get(mode_a) or (
            analysis.get("metrics") if analysis.get("mode") == mode_a else {}
        )

        raw_secret = secret or pick_default_secret(mode_b, rng, length=5)
        answer = normalize_answer(raw_secret)
        # Keep pure ASCII uppercase letters for clean Stage-2 Caesar / ray compatibility.
        alpha_only = "".join(ch for ch in answer if "A" <= ch <= "Z")
        if len(alpha_only) < 4:
            answer = pick_default_secret(mode_b, rng, length=5)
        else:
            answer = alpha_only[:8]

        k1, layer1_payload, stage1_prompt, step1 = _build_stage1_key(mode_a, metrics_a, rng)
        layer2_payload, bridge_rule, step2 = _build_stage2_cipher(mode_b, k1, answer, rng)

        label_a = MODE_ZH[mode_a]
        label_b = MODE_ZH[mode_b]
        riddle_title = f"一图双关 · {label_a} × {label_b}"
        riddle_body = (
            f"这座建筑在同一幅画面中暗藏双重几何秩序——「{label_a}」与「{label_b}」彼此咬合。\n"
            f"【第一重·{label_a}】{stage1_prompt}\n"
            f"【第二重·{label_b}】得到 K₁ 后，按下方桥接公式进入第二重机关破译最终口令。"
        )
        hints = [
            f"这是一道「一图双关」复合谜题：先专注画面里的「{label_a}」特征提取数字 K₁，再把 K₁ 代入第二重「{label_b}」机关。",
            f"第一重密钥为 K₁ = {k1}；现在请将其代入第二重公式继续推演。",
            f"{step1} {step2}",
        ]
        return {
            "submode": f"dual_geo_{mode_a}_{mode_b}",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "dual_geo_chain",
                "mode_a": mode_a,
                "mode_b": mode_b,
                "mode_a_label": label_a,
                "mode_b_label": label_b,
                "layer1": layer1_payload,
                "layer2": layer2_payload,
                "bridge_rule": bridge_rule,
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [step1, step2],
        }
