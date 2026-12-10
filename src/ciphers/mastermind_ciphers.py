"""Mastermind-tier high-difficulty detective & visual-reveal cipher plugins (7 plugins).

Core 6 zero-option Mastermind ciphers (no multiple-choice guessing possible):
- mirror_xor_reveal (symmetry primary)
- anamorphic_vp (perspective primary)
- polar_semaphore (circle primary)
- cardan_grille (grid primary)
- depth_strata (universal optical fallback)
- vigenere_deduction (glyph / universal fallback)
Plus mirror_logic_chain retained for backward compatibility.
"""
from __future__ import annotations

import math
import random
from typing import Any, Sequence

import cv2
import numpy as np

from .base import (
    CipherPlugin,
    extract_hanzi,
    normalize_answer,
    split_secret_into_chunks,
)
from .vector_glyphs import SUPPORTED_CHARS, Segment, text_to_segments

# ---------------------------------------------------------------------------
# Shared Pinyin & Vigenere utilities
# ---------------------------------------------------------------------------

GLYPH_PINYIN_MAP: dict[str, str] = {
    "田": "TIAN",
    "门": "MEN",
    "山": "SHAN",
    "回": "HUI",
    "井": "JING",
    "合": "HE",
    "米": "MI",
    "人": "REN",
    "八": "BA",
    "日": "RI",
    "目": "MU",
    "中": "ZHONG",
    "王": "WANG",
    "工": "GONG",
    "口": "KOU",
    "川": "CHUAN",
    "品": "PIN",
    "亚": "YA",
    "非": "FEI",
    "交": "JIAO",
    "凸": "TU",
    "凹": "AO",
    "干": "GAN",
    "旦": "DAN",
    # Extra chars in VISUAL_MATCH_CHARS for 100% coverage
    "入": "RU",
    "大": "DA",
    "个": "GE",
}

GLYPH_SILHOUETTE_CLUES: dict[str, str] = {
    "田": "外框方正、内部横竖十字均分",
    "门": "双柱对峙如立框、中空成廊",
    "山": "三峰并峙、中轴拔起",
    "回": "重框嵌套、内外相环",
    "井": "两横两竖平行成格",
    "合": "顶檐人字收敛、下方框洞闭合",
    "米": "横竖与斜线向中心放射汇聚",
    "人": "两道强斜线向高处汇聚支撑",
    "八": "左右斜线对称撇开、留出中道",
    "日": "竖框端方、一横居中分割",
    "目": "长框之内多层横格叠列",
    "中": "一柱贯通方框正中",
    "王": "三层横梁配中轴立柱",
    "工": "上下横梁承托居中主柱",
    "口": "四面闭合围合出空廓",
    "川": "三道竖向立柱并行排布",
    "品": "三方体块错落叠合",
    "亚": "中轴收束、左右阶梯对称",
    "非": "双排肋梁沿中轴对称伸展",
    "交": "斜向桁架上下交叉汇聚",
    "凸": "中央高耸、两翼低平",
    "凹": "两翼高起、中央内陷成庭",
    "干": "双横挑檐与居中独柱相接",
    "旦": "上方方圆窗体承托于平直基线之上",
    "入": "双斜线由外向内汇聚成入口",
    "大": "一横架起下方张开的双斜线",
    "个": "人字顶檐下垂一道中轴立柱",
}

MODE_DEFAULT_GLYPH: dict[str, str] = {
    "grid": "田",
    "symmetry": "门",
    "circle": "回",
    "perspective": "人",
    "glyph": "门",
}

CARDAN_ZH_ANSWERS = [
    "光阴之门",
    "镜中回廊",
    "苍穹秘境",
    "浮光掠影",
    "经纬奇境",
    "空谷回音",
    "星轨长廊",
    "岁月铭文",
]

CARDAN_ZH_FILLERS = list(
    "风月山水楼台亭阁光影石桥星辰云雾城郭窗棂画卷诗行钟声青砖白墙古道烟雨"
    "长河落日孤烟晚照碧波清流回廊曲径苍穹银汉墨迹书页灯火阑珊静夜流年"
)

DEPTH_SECRETS = [
    "OBSERVATORY",
    "LABYRINTH",
    "HORIZON",
    "CORRIDOR",
    "MERIDIAN",
    "ARCHITECT",
    "VALDRADA",
    "SOLSTICE",
    "CATHEDRAL",
]

DEPTH_DECOY_FRAGMENTS = [
    "XEN", "QOR", "VEX", "ZUL", "KAI", "NYX", "DRA", "LUX", "PHX", "VOR",
]

VIGENERE_SECRETS = [
    "OBSERVATORY",
    "LABYRINTH",
    "SIYUANGATE",
    "PALIMPSEST",
    "MERIDIAN",
    "ARCHITECT",
    "CATHEDRAL",
    "ASTROLOBE",
    "CHRONICLE",
]

LOGIC_CODENAME_POOL: list[str] = [
    "VALDRADA",
    "MONOLITH",
    "MERIDIAN",
    "ROTUNDA",
    "OBELISK",
    "ASTROLOBE",
    "SOLSTICE",
    "CITADEL",
    "BABEL",
    "VERANDA",
]

WING_CN: dict[str, str] = {
    "left": "左翼",
    "center": "中轴",
    "right": "右翼",
}

WING_INDICES: dict[str, tuple[int, ...]] = {
    "left": (0, 1),
    "center": (2,),
    "right": (3, 4),
}


def vigenere_encrypt(plaintext: str, keyword: str) -> str:
    """Encrypt ASCII uppercase letters using standard Vigenere cipher."""
    key = [ord(c) - ord("A") for c in keyword.upper() if "A" <= c <= "Z"]
    if not key:
        raise ValueError("Vigenere keyword must contain at least one ASCII letter")
    out: list[str] = []
    ki = 0
    for ch in plaintext.upper():
        if "A" <= ch <= "Z":
            shift = key[ki % len(key)]
            out.append(chr((ord(ch) - ord("A") + shift) % 26 + ord("A")))
            ki += 1
        else:
            out.append(ch)
    return "".join(out)


def vigenere_decrypt(ciphertext: str, keyword: str) -> str:
    """Decrypt ASCII uppercase letters using standard Vigenere cipher."""
    key = [ord(c) - ord("A") for c in keyword.upper() if "A" <= c <= "Z"]
    if not key:
        raise ValueError("Vigenere keyword must contain at least one ASCII letter")
    out: list[str] = []
    ki = 0
    for ch in ciphertext.upper():
        if "A" <= ch <= "Z":
            shift = key[ki % len(key)]
            out.append(chr((ord(ch) - ord("A") - shift + 26) % 26 + ord("A")))
            ki += 1
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# Cardan Grille geometry helpers
# ---------------------------------------------------------------------------

def rotate_grille_coord(r: int, c: int, size: int, rotation_deg: int) -> tuple[int, int]:
    """Rotate (r, c) clockwise by `rotation_deg` in {0, 90, 180, 270} on a `size x size` grid.

    Matches CSS `transform: rotate(deg)` exactly:
    - 0°:   (r, c)
    - 90°:  (c, size - 1 - r)
    - 180°: (size - 1 - r, size - 1 - c)
    - 270°: (size - 1 - c, r)
    """
    deg = int(rotation_deg) % 360
    if deg == 0:
        return (r, c)
    if deg == 90:
        return (c, size - 1 - r)
    if deg == 180:
        return (size - 1 - r, size - 1 - c)
    if deg == 270:
        return (size - 1 - c, r)
    raise ValueError(f"Unsupported rotation_deg: {rotation_deg}")


def read_cardan_grille(
    grid: list[list[str]],
    base_holes: list[list[int]] | list[tuple[int, int]],
    rotation_deg: int,
) -> str:
    """Read visible characters in row-major order after rotating `base_holes` clockwise."""
    size = len(grid)
    rotated = sorted(
        rotate_grille_coord(int(r), int(c), size, rotation_deg)
        for r, c in base_holes
    )
    return "".join(grid[r][c] for r, c in rotated)


def _orbit_key(r: int, c: int, size: int) -> tuple[int, int]:
    """Canonical representative of a cell's 4-way rotation orbit."""
    return min(rotate_grille_coord(r, c, size, deg) for deg in (0, 90, 180, 270))


def _select_cardan_holes(
    analysis: dict[str, Any],
    size: int,
    hole_count: int,
    rng: random.Random,
) -> tuple[list[tuple[int, int]], str]:
    """Pick `hole_count` rotation-disjoint non-center holes anchored to visual features."""
    metrics = analysis.get("metrics") or {}
    img = analysis.get("image") or {}
    w = max(1.0, float(img.get("width") or 1000.0))
    h = max(1.0, float(img.get("height") or 1000.0))
    center = (size // 2, size // 2) if (size % 2 == 1) else None

    seeds: list[tuple[int, int]] = []
    source_desc = "建筑主线框骨架特征"

    anom = list(metrics.get("anomalous_cells") or [])
    if anom:
        rows = max(1, int(metrics.get("rows") or size))
        cols = max(1, int(metrics.get("cols") or size))
        for cell in anom:
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                rr = min(size - 1, max(0, int((int(cell[0]) - 1) * size / rows)))
                cc = min(size - 1, max(0, int((int(cell[1]) - 1) * size / cols)))
                seeds.append((rr, cc))
        source_desc = "建筑立面留白窗格"

    glyphs = list(analysis.get("glyph_match") or metrics.get("glyph_match") or [])
    if glyphs and isinstance(glyphs[0], dict):
        for seg in (glyphs[0].get("matched_lines") or [])[:12]:
            if isinstance(seg, (list, tuple)) and len(seg) == 4:
                mx = 0.5 * (float(seg[0]) + float(seg[2])) / w
                my = 0.5 * (float(seg[1]) + float(seg[3])) / h
                rr = min(size - 1, max(0, int(my * size)))
                cc = min(size - 1, max(0, int(mx * size)))
                seeds.append((rr, cc))

    vp = metrics.get("vanishing_point")
    if isinstance(vp, (list, tuple)) and len(vp) == 2:
        rr = min(size - 1, max(0, int((float(vp[1]) / h) * size)))
        cc = min(size - 1, max(0, int((float(vp[0]) / w) * size)))
        seeds.append((rr, cc))

    chosen: list[tuple[int, int]] = []
    used_orbits: set[tuple[int, int]] = set()

    def _try_add(r: int, c: int) -> None:
        if center is not None and (r, c) == center:
            return
        okey = _orbit_key(r, c, size)
        if okey in used_orbits:
            return
        used_orbits.add(okey)
        chosen.append((r, c))

    for r, c in seeds:
        if len(chosen) >= hole_count:
            break
        _try_add(r, c)

    all_cells = [
        (r, c)
        for r in range(size)
        for c in range(size)
        if center is None or (r, c) != center
    ]
    rng.shuffle(all_cells)
    for r, c in all_cells:
        if len(chosen) >= hole_count:
            break
        _try_add(r, c)

    chosen.sort()
    return chosen, source_desc


# ---------------------------------------------------------------------------
# Depth Strata extraction helper (Depth Anything V2 or vertical/luminance fallback)
# ---------------------------------------------------------------------------

def _zone_label_from_centroid(cx: float, cy: float, stratum: str) -> str:
    """Convert normalized centroid (cx, cy) into a concise Chinese spatial zone description."""
    v_part = "画面上方" if cy < 0.38 else ("画面中段" if cy < 0.65 else "画面下方")
    h_part = "偏左" if cx < 0.40 else ("居中" if cx <= 0.60 else "偏右")
    role = {"NEAR": "前景", "MID": "主体立面", "FAR": "深处远景"}[stratum]
    return f"{v_part}{h_part} · {role}"


def compute_depth_strata_features(
    image_bgr: np.ndarray | None,
    depth_map: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quantize a Depth Anything V2 map (or perspective/gradient fallback) into NEAR / MID / FAR."""
    if depth_map is not None:
        d = np.asarray(depth_map, dtype=np.float32)
        if d.ndim == 3:
            d = d.mean(axis=2)
        source = "depth_anything_v2"
    elif image_bgr is not None:
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        vert_prior = np.repeat(yy, w, axis=1)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        lap_blur = cv2.GaussianBlur(lap, (0, 0), max(3.0, min(h, w) * 0.03))
        lap_norm = lap_blur / max(float(lap_blur.max()), 1e-5)
        lum_inv = 1.0 - cv2.GaussianBlur(gray, (0, 0), max(3.0, min(h, w) * 0.04))
        d = 0.62 * vert_prior + 0.23 * lap_norm + 0.15 * lum_inv
        source = "perspective_gradient_fallback"
    else:
        return {
            "source": "synthetic_perspective_prior",
            "strata": {
                "NEAR": {"focal_target": 18, "cx": 0.50, "cy": 0.80, "zone": "画面下方居中 · 前景"},
                "MID": {"focal_target": 52, "cx": 0.50, "cy": 0.52, "zone": "画面中段居中 · 主体立面"},
                "FAR": {"focal_target": 86, "cx": 0.50, "cy": 0.22, "zone": "画面上方居中 · 深处远景"},
            },
        }

    d_min, d_max = float(np.nanmin(d)), float(np.nanmax(d))
    if d_max - d_min < 1e-6:
        h, w = d.shape[:2]
        d_norm = np.repeat(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], w, axis=1)
    else:
        d_norm = (d - d_min) / (d_max - d_min)

    q33, q66 = float(np.quantile(d_norm, 0.33)), float(np.quantile(d_norm, 0.66))
    masks = {
        "FAR": d_norm <= q33,
        "MID": (d_norm > q33) & (d_norm <= q66),
        "NEAR": d_norm > q66,
    }
    h, w = d_norm.shape[:2]
    bands = {"NEAR": (12, 28), "MID": (44, 62), "FAR": (76, 92)}
    strata: dict[str, dict[str, Any]] = {}

    for name in ("NEAR", "MID", "FAR"):
        m = masks[name]
        ys, xs = np.where(m)
        if xs.size == 0:
            cx, cy = 0.5, {"NEAR": 0.80, "MID": 0.50, "FAR": 0.20}[name]
            mean_val = {"NEAR": 0.82, "MID": 0.50, "FAR": 0.18}[name]
        else:
            cx = float(np.mean(xs)) / max(1.0, float(w - 1))
            cy = float(np.mean(ys)) / max(1.0, float(h - 1))
            mean_val = float(np.mean(d_norm[m]))
        lo, hi = bands[name]
        frac = (mean_val * 0.6 + cx * 0.25 + cy * 0.15) % 1.0
        focal = int(round(lo + frac * (hi - lo)))
        strata[name] = {
            "focal_target": focal,
            "cx": round(cx, 3),
            "cy": round(cy, 3),
            "zone": _zone_label_from_centroid(cx, cy, name),
        }

    return {"source": source, "strata": strata}


# ---------------------------------------------------------------------------
# 1. Cardan Grille Cipher (卡尔达诺建筑光栅镂空密码)
# ---------------------------------------------------------------------------

class CardanGrilleCipher(CipherPlugin):
    name = "cardan_grille"
    mode = "mastermind"
    display_name = "建筑光栅镂空"
    badge_en = "ARCHITECTURAL STENCIL"
    description = "将建筑异常窗格/骨架映射为旋转镂空光栅，仅在唯一隐藏旋转角拼出真实通关词"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = analysis.get("metrics") or {}
        rows = int(metrics.get("rows") or 5)
        cols = int(metrics.get("cols") or 5)
        size = 6 if (rows >= 6 and cols >= 6) else 5

        if secret:
            cleaned = normalize_answer(secret).replace(" ", "")
            if len(cleaned) < 4:
                cleaned = (cleaned + "GATE")[:4]
            elif len(cleaned) > 6:
                cleaned = cleaned[:6]
            answer = cleaned
        else:
            answer = CARDAN_ZH_ANSWERS[rng.randrange(len(CARDAN_ZH_ANSWERS))]

        is_ascii = all("A" <= ch <= "Z" or ch.isdigit() for ch in answer)
        hole_count = len(answer)
        base_holes, hole_source = _select_cardan_holes(analysis, size, hole_count, rng)

        # Strictly non-zero target rotation so the player MUST rotate to discover the answer.
        target_rotation = rng.choice([90, 180, 270])

        if is_ascii:
            filler_pool = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        else:
            lit_hanzi = extract_hanzi(literature.get("excerpt", ""))
            seen: set[str] = set()
            filler_pool = []
            for ch in lit_hanzi + CARDAN_ZH_FILLERS:
                if ch not in seen:
                    seen.add(ch)
                    filler_pool.append(ch)

        grid: list[list[str]] = [
            [filler_pool[rng.randrange(len(filler_pool))] for _ in range(size)]
            for _ in range(size)
        ]

        # Embed answer at target_rotation in row-major order
        target_cells = sorted(
            rotate_grille_coord(r, c, size, target_rotation) for r, c in base_holes
        )
        for idx, (r, c) in enumerate(target_cells):
            grid[r][c] = answer[idx]

        # Guarantee NO other rotation {0, 90, 180, 270} \ {target_rotation} produces `answer`
        target_set = set(target_cells)
        for deg in (0, 90, 180, 270):
            if deg == target_rotation:
                continue
            if read_cardan_grille(grid, base_holes, deg) == answer:
                rot_cells = sorted(rotate_grille_coord(r, c, size, deg) for r, c in base_holes)
                for r, c in rot_cells:
                    if (r, c) not in target_set:
                        alts = [ch for ch in filler_pool if ch != grid[r][c]]
                        if alts:
                            grid[r][c] = alts[0]
                            break

        readings = {
            str(deg): read_cardan_grille(grid, base_holes, deg)
            for deg in (0, 90, 180, 270)
        }

        hints = [
            "静止的窗格只映出支离破碎的字句；试着转动那枚建筑镂空框，当凝望的角度契合隐秘轴线，真言自会浮现。",
            f"光栅上的 {hole_count} 处留白取自上方实景建筑的几何特征。逐一尝试其余朝向，按从上到下、从左到右拼读透出的字符，找出唯一通顺成词的一组。",
            f"这是一道卡尔达诺光栅（Cardan Grille）旋转镂空密码：将光栅顺时针旋转至 {target_rotation}°（顺时针点击 {target_rotation // 90} 次），按从上到下、从左到右读出亮起的 {hole_count} 个字符，首字为「{answer[0]}」。",
        ]

        return {
            "submode": "mastermind_cardan_grille",
            "riddle_title": "暗窗回转 · 建筑留白之诗",
            "riddle_body": (
                "楼宇的留白是窥探书页的暗窗。此刻透出的字句支离破碎，并非书页无意，而是你凝望它的朝向尚未归位——"
                "试着旋转手中的建筑镂空框，让散落于格栅间的诗眼重逢。"
            ),
            "cipher_payload": {
                "type": "cardan_grille",
                "size": size,
                "grid": grid,
                "base_holes": [[r, c] for r, c in base_holes],
                "hole_count": hole_count,
                "hole_source": hole_source,
                "target_rotation": target_rotation,
                "readings_preview": readings,
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                f"从实景照片提取 {hole_count} 个关键{hole_source}，在 {size}×{size} 矩阵上构建非对称建筑光栅开孔。",
                f"0° 初始朝向读出「{readings['0']}」，为支离破碎的干扰字列，提示必须旋转光栅。",
                f"将建筑光栅顺时针旋转至 {target_rotation}°，此时开孔落于 {', '.join(f'R{r+1}C{c+1}' for r, c in target_cells)}。",
                f"按从上到下、从左到右依次拼读透出的字符，得到唯一通顺的通关密语：{answer}。",
            ],
        }


# ---------------------------------------------------------------------------
# 2. Depth Strata Cipher (3D 景深对焦分层谜)
# ---------------------------------------------------------------------------

class DepthStrataCipher(CipherPlugin):
    name = "depth_strata"
    mode = "mastermind"
    display_name = "光学景深分层"
    badge_en = "OPTICAL DEPTH STRATA"
    description = "基于 3D 景深图将密语藏于近/中/远三层焦平面，拖动光学对焦环逐层合焦拼解"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = analysis.get("metrics") or {}
        depth_info = metrics.get("depth_strata")
        if not isinstance(depth_info, dict) or "strata" not in depth_info:
            depth_info = compute_depth_strata_features(None, None)

        strata = depth_info["strata"]
        depth_source = str(depth_info.get("source", "perspective_gradient_fallback"))

        if secret:
            cleaned = normalize_answer(secret).replace(" ", "")
            if len(cleaned) < 3:
                cleaned = (cleaned + "OPTIC")[:6]
            answer = cleaned
        else:
            answer = DEPTH_SECRETS[rng.randrange(len(DEPTH_SECRETS))]

        fragments = split_secret_into_chunks(answer, 3)
        direction = rng.choice(["near_to_far", "far_to_near"])
        if direction == "near_to_far":
            ordered_keys = ["NEAR", "MID", "FAR"]
            dir_poetic = "先凝视距镜头最近的前景，再穿透中段主体，最后聚焦最远处的深邃背景"
            dir_label = "由近及远（近景 → 中景 → 远景）"
        else:
            ordered_keys = ["FAR", "MID", "NEAR"]
            dir_poetic = "先聚焦最远处的深邃背景，再缓缓收回至中段主体，最后落回距镜头最近的前景"
            dir_label = "由远及近（远景 → 中景 → 近景）"

        stratum_cn = {"NEAR": "近景", "MID": "中景", "FAR": "远景"}
        true_targets: dict[str, int] = {}
        layers: list[dict[str, Any]] = []

        for idx, skey in enumerate(ordered_keys):
            smeta = strata[skey]
            ft = int(smeta["focal_target"])
            true_targets[skey] = ft
            layers.append(
                {
                    "id": f"layer_{skey.lower()}",
                    "stratum": skey,
                    "stratum_cn": stratum_cn[skey],
                    "zone": str(smeta["zone"]),
                    "focal_target": ft,
                    "fragment": fragments[idx],
                    "is_decoy": False,
                    "order_index": idx + 1,
                }
            )

        # Place 2 phantom decoy layers strictly in the gaps between true focal targets
        f_near = true_targets["NEAR"]
        f_mid = true_targets["MID"]
        f_far = true_targets["FAR"]
        decoy_focals = [
            int(round((f_near + f_mid) / 2.0)),
            int(round((f_mid + f_far) / 2.0)),
        ]
        decoy_pool = [d for d in DEPTH_DECOY_FRAGMENTS if d not in fragments]
        rng.shuffle(decoy_pool)
        # Neutral optical labels (no upfront "虚影干扰" spoiler!)
        decoy_zones = ["镜面微光折射", "大气散射叠影"]
        for d_idx, df in enumerate(decoy_focals):
            layers.append(
                {
                    "id": f"decoy_{d_idx + 1}",
                    "stratum": "PHANTOM",
                    "stratum_cn": "折射层",
                    "zone": decoy_zones[d_idx],
                    "focal_target": df,
                    "fragment": decoy_pool[d_idx],
                    "is_decoy": True,
                    "order_index": None,
                }
            )

        # Shuffle display order and assign neutral optical layer codes A~E
        rng.shuffle(layers)
        for disp_idx, ly in enumerate(layers):
            ly["display_tag"] = f"光学层 {chr(ord('A') + disp_idx)}"

        ordered_focals = [true_targets[k] for k in ordered_keys]
        hints = [
            "照片藏着三重真实的光学纵深。缓缓旋动对焦环，留意五枚光学层中只有三枚能在特定刻度彻底锐利合焦并亮起青金锁标，其余两枚始终残留重影色散。",
            f"只采集那三枚能够彻底「合焦 LOCKED」的实景碎片，根据它们各自对应的近/中/远景焦段，严格按【{dir_label}】顺序衔接。",
            f"将对焦环依次旋至刻度 {' → '.join(str(x) for x in ordered_focals)}，按「{dir_label}」抄录三段合焦密文（首段为 `{fragments[0]}`），直接拼合即为通关密码。",
        ]

        source_note = "Depth Anything V2 3D 深度图" if depth_source == "depth_anything_v2" else "图像垂直透视与锐度梯度（离线景深兜底）"

        return {
            "submode": "mastermind_depth_strata",
            "riddle_title": "焦点流转 · 三重纵深密语",
            "riddle_body": (
                f"眼前的风景并非扁平画布，而是由光影切割出的三重纵深。"
                f"缓缓转动镜头对焦环，分辨出三层真正清晰合焦的实景碎片——莫被始终残留重影的杂散光迷惑——"
                f"{dir_poetic}，将所见片段依次衔合，便可唤醒沉睡的密语。"
            ),
            "cipher_payload": {
                "type": "depth_strata",
                "depth_source": depth_source,
                "depth_source_label": source_note,
                "direction": direction,
                "direction_label": dir_label,
                "focal_targets": ordered_focals,
                "layers": layers,
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                f"依据{source_note}将画面量化为近景（焦点 {f_near}）、中景（焦点 {f_mid}）、远景（焦点 {f_far}）三个真实焦平面。",
                f"排除位于焦点 {decoy_focals[0]} 与 {decoy_focals[1]}、始终无法彻底合焦的两层折射重影碎片。",
                f"按谜面指引「{dir_label}」依次调焦读取片段：{' + '.join(fragments)}。",
                f"拼合三段实景合焦密文，还原完整通关密码：{answer}。",
            ],
        }


# ---------------------------------------------------------------------------
# 3. Vigenere Deduction Cipher (建筑象形 × 维吉尼亚双模态推理谜)
# ---------------------------------------------------------------------------

class VigenereDeductionCipher(CipherPlugin):
    name = "vigenere_deduction"
    mode = "mastermind"
    display_name = "象形多表推理"
    badge_en = "GLYPH POLYALPHABETIC"
    description = "从建筑宏观轮廓自行悟出象形汉字及其拼音密钥，破译隐藏的多表循环移位密文"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = analysis.get("metrics") or {}
        mode = str(analysis.get("mode", "symmetry"))
        glyphs = list(analysis.get("glyph_match") or metrics.get("glyph_match") or [])

        chosen_char = None
        chosen_reason = ""
        for g in glyphs:
            ch = str(g.get("char", ""))
            if ch in GLYPH_PINYIN_MAP:
                chosen_char = ch
                chosen_reason = str(g.get("reason", ""))
                break

        if chosen_char is None:
            chosen_char = MODE_DEFAULT_GLYPH.get(mode, "门")
            chosen_reason = GLYPH_SILHOUETTE_CLUES.get(chosen_char, "建筑主干几何骨架")

        keyword = GLYPH_PINYIN_MAP[chosen_char]
        silhouette_clue = GLYPH_SILHOUETTE_CLUES.get(chosen_char, chosen_reason or "建筑主干线条")

        if secret:
            cleaned = "".join(c for c in normalize_answer(secret) if "A" <= c <= "Z")
            answer = cleaned if len(cleaned) >= 4 else "OBSERVATORY"
        else:
            answer = VIGENERE_SECRETS[rng.randrange(len(VIGENERE_SECRETS))]

        ciphertext = vigenere_encrypt(answer, keyword)
        if vigenere_decrypt(ciphertext, keyword) != answer:
            raise RuntimeError("Vigenere round-trip verification failed")

        # Zero-spoiler riddle & Tier 1-2 hints: NEVER leak the glyph, pinyin, or "维吉尼亚" before Tier 3!
        hints = [
            "先忘掉密文字母，退后一步眯眼审视建筑的主干轮廓：横梁、立柱或斜线共同勾勒出了哪一个结构简洁的象形汉字？",
            f"把你从建筑轮廓悟出的象形汉字转为大写汉语拼音（轮廓特征：{silhouette_clue}），作为循环密钥填入下方折叠推演辅助器，对密文逐位逆向移位。",
            f"这是一道维吉尼亚多表移位密码：建筑最契合的象形汉字为「{chosen_char}」，其大写拼音密钥为 `{keyword}`。在下方辅助器中输入 `{keyword}` 逆推密文 `{ciphertext}`，即可还原明文（首字母 `{answer[0]}`）。",
        ]

        return {
            "submode": "mastermind_vigenere_deduction",
            "riddle_title": "观骨识字 · 彼音移位密卷",
            "riddle_body": (
                "退后三步凝望这座建筑的宏观骨架，梁柱与轮廓勾勒出的剪影，宛如一枚镌刻在天际线上的古老汉字。"
                "以彼字之音循环移位，逐字逆推下方多表密文，沉睡在石壁深处的真名便会显露。"
            ),
            "cipher_payload": {
                "type": "vigenere_deduction",
                "ciphertext": ciphertext,
                "keyword_length": len(keyword),
                "cipher_length": len(ciphertext),
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                f"提取建筑主线框骨架并与核心象形字库比对，最契合的建筑象形字为「{chosen_char}」（{silhouette_clue}）。",
                f"将「{chosen_char}」转为标准大写拼音，得到隐匿的维吉尼亚循环密钥：{keyword}。",
                f"使用密钥 `{keyword}` 对多表密文 `{ciphertext}` 执行标准维吉尼亚逆推（密文字母减去对应密钥字母序号，A=0）。",
                f"逐位还原得到最终通关密语：{answer}。",
            ],
        }


# ---------------------------------------------------------------------------
# 4. Mirror Logic Chain Cipher (实景锚定 · 真假话逻辑悖论推理 Knights & Knaves)
# ---------------------------------------------------------------------------

def evaluate_knights_statement(
    predicate: dict[str, Any],
    truth_vec: list[bool] | tuple[bool, ...],
    target_idx: int,
) -> bool:
    """Evaluate a structured Knights & Knaves boolean predicate in world state `(truth_vec, target_idx)`."""
    op = str(predicate["op"])
    if op == "accuse_liar":
        return not truth_vec[int(predicate["a"])]
    if op == "vouch_truth":
        return bool(truth_vec[int(predicate["a"])])
    if op == "xor_truth":
        return bool(truth_vec[int(predicate["a"])]) != bool(truth_vec[int(predicate["b"])])
    if op == "same_truth":
        return bool(truth_vec[int(predicate["a"])]) == bool(truth_vec[int(predicate["b"])])
    if op == "imply_target":
        return (not truth_vec[int(predicate["a"])]) or (target_idx == int(predicate["k"]))
    if op == "imply_not_target":
        return (not truth_vec[int(predicate["a"])]) or (target_idx != int(predicate["k"]))
    if op == "target_is_liar":
        return not truth_vec[target_idx]
    if op == "target_is_truth":
        return bool(truth_vec[target_idx])
    if op == "exact_truth_count":
        return sum(1 for v in truth_vec if v) == int(predicate["n"])
    if op == "and":
        return (
            evaluate_knights_statement(predicate["left"], truth_vec, target_idx)
            and evaluate_knights_statement(predicate["right"], truth_vec, target_idx)
        )
    if op == "or":
        return (
            evaluate_knights_statement(predicate["left"], truth_vec, target_idx)
            or evaluate_knights_statement(predicate["right"], truth_vec, target_idx)
        )
    raise ValueError(f"Unsupported Knights & Knaves predicate op: {op}")


def solve_mirror_logic_chain(
    dossiers: list[dict[str, Any]],
    allowed_targets: set[int] | list[int] | tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Exhaustively solve all 2^5 * 5 = 160 world states `(truth_vec, target_idx)`.

    A world state `(T, x)` is valid iff for every dossier `i` in `0..4`:
    `evaluate_knights_statement(dossiers[i]["predicate"], T, x) == T[i]`,
    and (when `allowed_targets` is provided) `x in allowed_targets`.
    """
    n = len(dossiers)
    if n != 5:
        raise ValueError(f"Knights & Knaves solver expects exactly 5 dossiers, got {n}")
    allowed_set = set(int(i) for i in allowed_targets) if allowed_targets is not None else None
    solutions: list[dict[str, Any]] = []
    for mask in range(1 << n):
        truth_vec = tuple(bool((mask >> i) & 1) for i in range(n))
        for target_idx in range(n):
            if allowed_set is not None and target_idx not in allowed_set:
                continue
            if all(
                evaluate_knights_statement(dossiers[i]["predicate"], truth_vec, target_idx) == truth_vec[i]
                for i in range(n)
            ):
                solutions.append(
                    {
                        "truth_map": list(truth_vec),
                        "target_index": target_idx,
                        "target_id": dossiers[target_idx]["id"],
                        "target_code": dossiers[target_idx]["code"],
                    }
                )
    return solutions


def _extract_visual_wing_anchor(analysis: dict[str, Any]) -> dict[str, Any]:
    """Extract a strictly human-verifiable left/right visual wing anchor (zero float metrics!)."""
    mode = str(analysis.get("mode", "symmetry"))
    metrics = analysis.get("metrics") or {}
    img = analysis.get("image") or {}
    w = max(1.0, float(img.get("width") or 1000.0))

    if mode == "symmetry":
        side = metrics.get("anomaly_side")
        true_wing = "left" if side == "left" else "right"
        return {
            "true_wing": true_wing,
            "axiom_title": "现场勘查法典 · 镜面破缺锚定",
            "axiom_text": (
                "请先仔细观察上方实景原图的左右对称结构："
                "打破建筑左右镜面平衡的那一翼（左翼或右翼）中，必定藏着真正的密室卷宗。"
            ),
            "reveal_observation": f"观察实景照片可知，建筑左右对称的细微破缺位于画面【{WING_CN[true_wing]}】",
        }

    if mode == "perspective":
        vp = metrics.get("vanishing_point")
        vx_norm = (float(vp[0]) / w) if (isinstance(vp, (list, tuple)) and len(vp) == 2) else 0.5
        true_wing = "left" if vx_norm < 0.5 else "right"
        return {
            "true_wing": true_wing,
            "axiom_title": "现场勘查法典 · 透视汇聚锚定",
            "axiom_text": (
                "请先观察上方实景原图中的建筑透视收敛线："
                "消失点（视线汇聚深处）更偏向画面哪一侧（左翼或右翼），那一翼中就必定藏着真迹。"
            ),
            "reveal_observation": f"沿透视斜线向远方延长，消失点落于画面【{WING_CN[true_wing]}】一侧",
        }

    if mode == "grid":
        anom = list(metrics.get("anomalous_cells") or [])
        cols = max(1, int(metrics.get("cols") or 5))
        if anom and isinstance(anom[0], (list, tuple)) and len(anom[0]) >= 2:
            c0 = int(anom[0][1])
            true_wing = "left" if c0 <= (cols / 2.0) else "right"
        else:
            true_wing = "left"
        return {
            "true_wing": true_wing,
            "axiom_title": "现场勘查法典 · 异常亮窗锚定",
            "axiom_text": (
                "请先观察上方实景原图的建筑立面窗格："
                "最显眼的异常亮窗（或异色窗格）所在的半侧（左翼或右翼）中，必定藏着真迹。"
            ),
            "reveal_observation": f"观察立面窗格可知，主异常亮窗位于画面【{WING_CN[true_wing]}】半侧",
        }

    # Circle or glyph fallback: horizontal balance of pointer angle or primary line centroid
    ang = metrics.get("angle_deg")
    if ang is not None:
        a = float(ang) % 360.0
        true_wing = "left" if 180.0 <= a < 360.0 else "right"
    else:
        true_wing = "right"
    return {
        "true_wing": true_wing,
        "axiom_title": "现场勘查法典 · 主轴偏转锚定",
        "axiom_text": (
            "请先观察上方实景原图的圆形/几何主轴："
            "核心特征指针偏向画面哪一侧（左翼或右翼），那一翼中就必定藏着真迹。"
        ),
        "reveal_observation": f"观察实景构图可知，核心主轴偏向画面【{WING_CN[true_wing]}】",
    }


def _lbl(idx: int) -> str:
    return f"#{idx + 1}"


def _build_knights_archetype(
    archetype: str,
    *,
    a: int,
    b: int,
    c: int,
    d: int,
    e: int,
    true_wing_cn: str,
    reveal_obs: str,
) -> tuple[dict[int, tuple[str, dict[str, Any]]], int, list[str]]:
    """Construct 5 dossier testimonies, target index, and detective-novel proof steps."""
    if archetype == "xor_contradiction":
        # Unique solution under {a, b}: T[a]=T, T[b]=F, T[c]=T, T[d]=T, T[e]=F, target=a
        # Unrestricted (without photo): 6 solutions across 3 distinct targets {a, c, d}
        specs = {
            a: (
                f"{_lbl(b)} 与 {_lbl(c)} 之中恰有一份说了真话；而且如果 {_lbl(c)} 说了真话，那么真迹绝不可能是 {_lbl(b)}。",
                {
                    "op": "and",
                    "left": {"op": "xor_truth", "a": b, "b": c},
                    "right": {"op": "imply_not_target", "a": c, "k": b},
                },
            ),
            b: (
                f"{_lbl(c)} 正在说谎，并且隐藏的真迹本人正在说谎。",
                {
                    "op": "and",
                    "left": {"op": "accuse_liar", "a": c},
                    "right": {"op": "target_is_liar"},
                },
            ),
            c: (
                f"五份卷宗里恰好有 3 份说了真话，并且 {_lbl(a)} 与 {_lbl(d)} 要么同真、要么同假。",
                {
                    "op": "and",
                    "left": {"op": "exact_truth_count", "n": 3},
                    "right": {"op": "same_truth", "a": a, "b": d},
                },
            ),
            d: (
                f"{_lbl(e)} 正在说谎；而且如果 {_lbl(c)} 说了真话，那么真迹绝不可能是 {_lbl(e)}。",
                {
                    "op": "and",
                    "left": {"op": "accuse_liar", "a": e},
                    "right": {"op": "imply_not_target", "a": c, "k": e},
                },
            ),
            e: (
                f"{_lbl(b)} 说的全是真话，并且隐藏的真迹本人正在说谎。",
                {
                    "op": "and",
                    "left": {"op": "vouch_truth", "a": b},
                    "right": {"op": "target_is_liar"},
                },
            ),
        }
        proof_steps = [
            f"【实景锚定】{reveal_obs}。代入现场勘查法典，真迹必在{true_wing_cn}的 {_lbl(a)} 与 {_lbl(b)} 之中。",
            f"【反证 {_lbl(c)}】假设中轴卷宗 {_lbl(c)} 在说谎：若真迹说真话，则声称「真迹说谎」的 {_lbl(b)} 为假，进而 {_lbl(a)} 称「{_lbl(b)} 与 {_lbl(c)} 恰有一真」也为假，导致 {true_wing_cn} 的 {_lbl(a)}、{_lbl(b)} 全为假，与真迹说真话矛盾！若真迹说谎，则 {_lbl(b)}（称 {_lbl(c)} 假且真迹假）为真，进而 {_lbl(a)}（{_lbl(b)} 真 {_lbl(c)} 假，且前件 {_lbl(c)} 为假故蕴含恒真）也为真——此时 {true_wing_cn} 的 {_lbl(a)}、{_lbl(b)} 全说真话，又与「真迹在说谎」直接矛盾！两种情况均导矛盾，故 {_lbl(c)} 必定说了真话。",
            f"【连锁定真伪】既然 {_lbl(c)} 为真，则指认 {_lbl(c)} 说谎的 {_lbl(b)} 必为假；进而替 {_lbl(b)} 作保的 {_lbl(e)} 也必为假。又因 {_lbl(c)} 为真，全场必须「恰好有 3 份说真话」，除去已判为假的 {_lbl(b)}、{_lbl(e)}，其余三份 {_lbl(a)}、{_lbl(c)}、{_lbl(d)} 必全为真（且满足 {_lbl(a)} 与 {_lbl(d)} 同真）。",
            f"【锁定真迹】既然 {_lbl(a)} 说真话且 {_lbl(c)} 也说真话，由 {_lbl(a)} 的证词「若 {_lbl(c)} 说真话，则真迹绝不是 {_lbl(b)}」可彻底排除 {_lbl(b)}。结合第一步的{true_wing_cn}范围，唯一幸存的真迹必为 {_lbl(a)}。",
        ]
        return specs, a, proof_steps

    # Archetype 2: "silent_liar"
    # Unique solution under {a, b}: T[a]=T, T[b]=F, T[c]=F, T[d]=T, T[e]=F, target=b (target is a LIAR!)
    # Unrestricted (without photo): 3 solutions across 3 distinct targets {b, c, e}
    specs = {
        a: (
            f"{_lbl(b)} 正在说谎。",
            {"op": "accuse_liar", "a": b},
        ),
        b: (
            f"{_lbl(c)} 说的全是真话；而且如果 {_lbl(c)} 说了真话，那么真迹必定是 {_lbl(b)}。",
            {
                "op": "and",
                "left": {"op": "vouch_truth", "a": c},
                "right": {"op": "imply_target", "a": c, "k": b},
            },
        ),
        c: (
            "五份卷宗里恰好有 2 份说了真话，并且隐藏的真迹本人正在说真话。",
            {
                "op": "and",
                "left": {"op": "exact_truth_count", "n": 2},
                "right": {"op": "target_is_truth"},
            },
        ),
        d: (
            f"{_lbl(e)} 正在说谎。",
            {"op": "accuse_liar", "a": e},
        ),
        e: (
            f"{_lbl(c)} 说的全是真话；而且如果 {_lbl(c)} 说了真话，那么真迹必定是 {_lbl(e)}。",
            {
                "op": "and",
                "left": {"op": "vouch_truth", "a": c},
                "right": {"op": "imply_target", "a": c, "k": e},
            },
        ),
    }
    proof_steps = [
        f"【实景锚定】{reveal_obs}。代入现场勘查法典，真迹必在{true_wing_cn}的 {_lbl(a)} 与 {_lbl(b)} 之中。",
        f"【反证 {_lbl(c)}】假设中轴卷宗 {_lbl(c)} 说了真话：因为真迹在{true_wing_cn}（绝不是 {_lbl(e)}），所以声称「真迹是 {_lbl(e)}」的 {_lbl(e)} 必为假，进而指认 {_lbl(e)} 说谎的 {_lbl(d)} 必为真。同时，{_lbl(a)} 与 {_lbl(b)} 互为对立（{_lbl(a)} 指认 {_lbl(b)} 说谎），二者必恰有一真！这样全场至少已有 {_lbl(c)}、{_lbl(d)} 以及 {_lbl(a)}/{_lbl(b)} 之一共 3 份真话，与 {_lbl(c)} 声称的「恰好 2 份真话」直接矛盾！故 {_lbl(c)} 必定在说谎。",
        f"【连锁定真伪】既然 {_lbl(c)} 在说谎，那么替 {_lbl(c)} 作保的 {_lbl(b)} 与 {_lbl(e)} 均必为假；由此指认它们说谎的 {_lbl(a)} 与 {_lbl(d)} 均必为真。全场唯一真假分布锁定为：{_lbl(a)}、{_lbl(d)} 说真话（恰好 2 份），{_lbl(b)}、{_lbl(c)}、{_lbl(e)} 说谎。",
        f"【破译谎言锁真迹】回头审视 {_lbl(c)} 的假证词：「恰好有 2 份说真话，并且真迹正在说真话」。既然前半句「恰好 2 份说真话」已被证实为真，为使整句合取证词为假，后半句必定为假——即隐藏的真迹本人正在说谎！在{true_wing_cn}的 {_lbl(a)}（真）与 {_lbl(b)}（假）之中，唯一锁定真迹必为 {_lbl(b)}。",
    ]
    return specs, b, proof_steps


class MirrorLogicChainCipher(CipherPlugin):
    name = "mirror_logic_chain"
    mode = "mastermind"
    display_name = "实景真假话悖论"
    badge_en = "KNIGHTS & KNAVES"
    description = "结合实景照片锚定公理与 5 份卷宗的真假证词，通过反证法推演唯一真迹口令"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        anchor = _extract_visual_wing_anchor(analysis)
        true_wing = anchor["true_wing"]  # "left" or "right"
        opp_wing = "right" if true_wing == "left" else "left"

        true_pair = list(WING_INDICES[true_wing])
        opp_pair = list(WING_INDICES[opp_wing])
        rng.shuffle(true_pair)
        rng.shuffle(opp_pair)
        a, b = true_pair[0], true_pair[1]
        c = WING_INDICES["center"][0]  # #3
        d, e = opp_pair[0], opp_pair[1]

        archetype = rng.choice(["xor_contradiction", "silent_liar"])
        specs, target_idx, proof_steps = _build_knights_archetype(
            archetype,
            a=a,
            b=b,
            c=c,
            d=d,
            e=e,
            true_wing_cn=WING_CN[true_wing],
            reveal_obs=anchor["reveal_observation"],
        )

        # Assign 5 distinct codenames; bind custom `secret` directly to target_idx if supplied
        pool = list(LOGIC_CODENAME_POOL)
        rng.shuffle(pool)
        if secret:
            target_code = normalize_answer(secret)
            pool = [code for code in pool if code != target_code]
            codes = pool[:4]
            codes.insert(target_idx, target_code)
        else:
            codes = pool[:5]
            target_code = codes[target_idx]

        slot_wings = ["left", "left", "center", "right", "right"]
        dossiers: list[dict[str, Any]] = []
        for i in range(5):
            stmt_text, pred = specs[i]
            dossiers.append(
                {
                    "id": f"#{i + 1}",
                    "index": i,
                    "code": codes[i],
                    "wing": slot_wings[i],
                    "wing_cn": WING_CN[slot_wings[i]],
                    "statement": stmt_text,
                    "predicate": pred,
                }
            )

        # Strict 160-state truth-table double verification:
        # 1) With photo-anchored wing axiom -> STRICTLY 1 unique world state (unique truth_map + unique target)
        allowed_true = set(WING_INDICES[true_wing])
        sols_with_photo = solve_mirror_logic_chain(dossiers, allowed_targets=allowed_true)
        if len(sols_with_photo) != 1 or sols_with_photo[0]["target_index"] != target_idx:
            raise RuntimeError(
                f"Knights & Knaves photo-anchored solver failed: got {len(sols_with_photo)} solutions"
            )
        # 2) Without photo-anchored axiom -> MUST be ambiguous (>= 2 solutions across >= 2 distinct targets!)
        sols_without_photo = solve_mirror_logic_chain(dossiers, allowed_targets=None)
        distinct_targets_no_photo = {s["target_index"] for s in sols_without_photo}
        if len(sols_without_photo) < 2 or len(distinct_targets_no_photo) < 2:
            raise RuntimeError(
                "Knights & Knaves puzzle is solvable without looking at the photo; rejected!"
            )

        truth_map = sols_with_photo[0]["truth_map"]
        truth_summary = "、".join(
            f"#{i + 1}({'真' if truth_map[i] else '假'})" for i in range(5)
        )
        proof_steps.append(
            f"【通关口令】全场唯一真假分布为 {truth_summary}，真迹卷宗为 #{target_idx + 1}，对应通关口令：{target_code}。"
        )

        # 3-Tier progressive hints: Tier 1 & Tier 2 NEVER spoil the photo's left/right conclusion!
        hints = [
            "单凭五份证词在逻辑上存在多组自洽解，绝对无法跳过看图。请先放大观察上方实景原图，依据勘查法典锁定真迹所在的半侧，再对中轴卷宗 #3 试用反证法。",
            "先在卡片上把不属于实景锚定那一翼的卷宗标记排除，然后假设中轴卷宗 #3「说真话」或「说谎」，顺着互相指认与「全场真话总数」检查哪一种假设会导出自相矛盾。",
            f"【终极揭晓】{anchor['reveal_observation']}，故真迹必在{WING_CN[true_wing]}（{' 或 '.join(_lbl(i) for i in WING_INDICES[true_wing])}）。反证可得中轴 #3 的真实状态为「{'真话' if truth_map[c] else '说谎'}」，全场真假分布为 {truth_summary}，唯一真迹为 #{target_idx + 1}（口令首字母 `{target_code[0]}`）。",
        ]

        return {
            "submode": "mastermind_mirror_logic_chain",
            "riddle_title": "五卷悖论 · 实景真假证词推理",
            "riddle_body": (
                "档案室封存着分属左翼、中轴与右翼的五份嫌疑卷宗，其中唯有 1 份是真正的密室真迹。"
                "每份卷宗都留下了一段证词——它们要么【全说真话】，要么【全说假话】。"
                "单靠证词本身存在多重逻辑可能，你必须先从上方实景照片中读出空间线索代入法典，再以反证法推演真伪，提交唯一真迹的代号！"
            ),
            "cipher_payload": {
                "type": "mirror_logic_chain",
                "archetype": archetype,
                "axiom_title": anchor["axiom_title"],
                "photo_axiom": anchor["axiom_text"],
                "dossiers": dossiers,
                # Verification metadata (never displayed on card)
                "solver_stats": {
                    "world_states_checked": 160,
                    "solutions_without_photo": len(sols_without_photo),
                    "distinct_targets_without_photo": len(distinct_targets_no_photo),
                    "solutions_with_photo": len(sols_with_photo),
                },
            },
            "hint": hints[0],
            "hints": hints,
            "answer": target_code,
            "solution_steps": proof_steps,
        }


# ---------------------------------------------------------------------------
# 5. Mirror XOR Reveal Cipher (镜像消对称显影术 — symmetry Mastermind 首选)
# ---------------------------------------------------------------------------

MIRROR_XOR_SECRETS: tuple[str, ...] = (
    "VALDRADA",
    "PALACE",
    "MIRAGE",
    "REFLECT",
    "PORTICO",
    "ARCHWAY",
    "GALLERY",
    "CITADEL",
    "PRISM",
)

ANAMORPHIC_SECRETS: tuple[str, ...] = (
    "HORIZON",
    "CORRIDOR",
    "TUNNEL",
    "VANTAGE",
    "PASSAGE",
    "ARCADE",
    "ALCOVE",
    "VISTA",
    "MERIDIAN",
)

POLAR_SEMAPHORE_SECRETS: tuple[str, ...] = (
    "ROTUNDA",
    "COMPASS",
    "AZIMUTH",
    "ECLIPSE",
    "ZENITH",
    "CORONA",
    "ORBITAL",
    "SUNDIAL",
    "CUPOLA",
)

POLAR_SECTORS = 13
POLAR_OUTER_RING = "ABCDEFGHIJKLM"
POLAR_INNER_RING = "NOPQRSTUVWXYZ"


def _snap_half_percent(val: float, lo: float = 0.42, hi: float = 0.58) -> float:
    clamped = max(lo, min(hi, float(val)))
    return round(round(clamped * 200.0) / 200.0, 3)


def estimate_symmetry_axis_x(image_bgr: np.ndarray | None) -> float | None:
    """Estimate the true vertical architectural symmetry axis x_norm in [0.42, 0.58].

    Uses downscaled grayscale + Sobel gradient mirror correlation so the player
    must inspect the photo rather than blindly dragging to 50.0%.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    h, w = image_bgr.shape[:2]
    if h < 16 or w < 32:
        return None

    target_w = 240
    scale = target_w / float(w)
    target_h = max(32, int(round(h * scale)))
    small = cv2.resize(image_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad = cv2.GaussianBlur(grad, (5, 5), 0)
    gray_b = cv2.GaussianBlur(gray, (5, 5), 0)

    # Focus on the central 75% vertical band (buildings, not sky/ground clutter)
    y0, y1 = int(target_h * 0.12), int(target_h * 0.88)
    gray_roi = gray_b[y0:y1, :]
    grad_roi = grad[y0:y1, :]

    best_ax = 0.50
    best_score = -1e9
    for step in range(84, 117):  # 0.420 .. 0.580 in 0.005 increments
        ax = step / 200.0
        cx = int(round(ax * target_w))
        hw = min(cx, target_w - cx) - 4
        if hw < 24:
            continue
        l_g = gray_roi[:, cx - hw : cx]
        r_g = gray_roi[:, cx : cx + hw][:, ::-1]
        l_e = grad_roi[:, cx - hw : cx]
        r_e = grad_roi[:, cx : cx + hw][:, ::-1]
        sim_g = 1.0 - float(np.mean(np.abs(l_g - r_g)))
        sim_e = 1.0 - float(np.mean(np.abs(l_e - r_e))) / max(float(np.mean(grad_roi)) + 1e-4, 0.1)
        score = 0.65 * sim_g + 0.35 * sim_e
        if score > best_score:
            best_score = score
            best_ax = ax
    return round(best_ax, 3)


def _segments_match_mirror(
    seg_a: Sequence[float],
    seg_b: Sequence[float],
    axis_x_px: float,
    tol: float,
) -> bool:
    """Return True iff `seg_b` is the reflection of `seg_a` across `x = axis_x_px` within `tol`."""
    mx1 = 2.0 * axis_x_px - float(seg_a[0])
    my1 = float(seg_a[1])
    mx2 = 2.0 * axis_x_px - float(seg_a[2])
    my2 = float(seg_a[3])
    bx1, by1, bx2, by2 = float(seg_b[0]), float(seg_b[1]), float(seg_b[2]), float(seg_b[3])
    if math.hypot(bx1 - mx1, by1 - my1) <= tol and math.hypot(bx2 - mx2, by2 - my2) <= tol:
        return True
    if math.hypot(bx1 - mx2, by1 - my2) <= tol and math.hypot(bx2 - mx1, by2 - my1) <= tol:
        return True
    return False


def find_symmetric_segment_indices(
    segments: Sequence[Sequence[float]],
    axis_x_px: float,
    tol: float = 4.2,
) -> set[int]:
    """Find indices of all segments that have a distinct mirror twin across `x = axis_x_px`."""
    n = len(segments)
    matched: set[int] = set()
    for i in range(n):
        if i in matched:
            continue
        for j in range(i + 1, n):
            if j in matched:
                continue
            if _segments_match_mirror(segments[i], segments[j], axis_x_px, tol):
                matched.add(i)
                matched.add(j)
                break
    return matched


def _resolve_mirror_axis_x(analysis: dict[str, Any], rng: random.Random) -> float:
    """Resolve a normalized symmetry axis in [0.42, 0.58] snapped to 0.5% slider increments."""
    metrics = analysis.get("metrics") or {}
    img = analysis.get("image") or {}
    w = max(1.0, float(img.get("width") or 1000.0))

    raw_axis = metrics.get("symmetry_axis_x")
    if isinstance(raw_axis, (int, float)) and 0.1 < float(raw_axis) < 0.9:
        return _snap_half_percent(float(raw_axis))

    vp = metrics.get("vanishing_point")
    if isinstance(vp, (list, tuple)) and len(vp) == 2:
        return _snap_half_percent(float(vp[0]) / w)

    center = metrics.get("center")
    if isinstance(center, (list, tuple)) and len(center) == 2:
        return _snap_half_percent(float(center[0]) / w)

    side = metrics.get("anomaly_side")
    if side == "left":
        return _snap_half_percent(rng.uniform(0.435, 0.485))
    if side == "right":
        return _snap_half_percent(rng.uniform(0.515, 0.565))
    return _snap_half_percent(rng.choice([0.445, 0.46, 0.475, 0.525, 0.54, 0.555]))


class MirrorXorRevealCipher(CipherPlugin):
    name = "mirror_xor_reveal"
    mode = "mastermind"
    display_name = "镜像消对称显影"
    badge_en = "MIRROR XOR REVEAL"
    description = "将纯矢量密码笔画藏于 60 条严格对称的建筑干扰线中，对准实景对称中轴并激活消影即可显影"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        if secret:
            cleaned = "".join(c for c in normalize_answer(secret) if c in SUPPORTED_CHARS)
            if len(cleaned) < 4:
                cleaned = (cleaned + "PRISM")[:5]
            elif len(cleaned) > 9:
                cleaned = cleaned[:9]
            answer = cleaned
        else:
            answer = MIRROR_XOR_SECRETS[rng.randrange(len(MIRROR_XOR_SECRETS))]

        canvas_w = 640.0
        canvas_h = 240.0
        tol = 4.2
        target_axis_x = _resolve_mirror_axis_x(analysis, rng)
        axis_px = round(target_axis_x * canvas_w, 2)

        # Place the secret word's vector strokes with deliberate asymmetry about `axis_px`
        # so ZERO secret strokes accidentally cancel each other at the target axis.
        glyph_segments: list[Segment] = []
        candidate_offsets = [0.0, -24.0, 24.0, -38.0, 38.0, -14.0, 14.0, -48.0, 48.0]
        for dx in candidate_offsets:
            for dy in (0.0, -8.0, 8.0):
                segs = text_to_segments(
                    answer,
                    canvas_w,
                    canvas_h,
                    pad_x=0.11,
                    pad_y=0.26,
                    letter_spacing=0.30,
                    offset_x=dx,
                    offset_y=dy,
                    aspect_ratio=0.60,
                )
                if not segs:
                    continue
                if not find_symmetric_segment_indices(segs, axis_px, tol=tol * 2.4):
                    self_sym = any(
                        _segments_match_mirror(s, s, axis_px, tol=tol * 1.8) for s in segs
                    )
                    if not self_sym:
                        glyph_segments = segs
                        break
            if glyph_segments:
                break

        if not glyph_segments:
            raw_segs = text_to_segments(
                answer, canvas_w, canvas_h, pad_x=0.11, pad_y=0.26, letter_spacing=0.30, offset_x=22.0
            )
            glyph_segments = [
                (
                    round(x1, 2),
                    round(y1 + (idx % 3 - 1) * 1.5, 2),
                    round(x2, 2),
                    round(y2 + ((idx + 1) % 3 - 1) * 1.5, 2),
                )
                for idx, (x1, y1, x2, y2) in enumerate(raw_segs)
            ]

        # Generate 28..33 strictly symmetric architectural distractor pairs (56..66 lines)
        target_pairs = rng.randint(28, 33)
        distractor_segments: list[Segment] = []
        margin_x = 16.0
        margin_y = 14.0
        max_half_span = min(axis_px - margin_x, canvas_w - margin_x - axis_px)

        attempts = 0
        while len(distractor_segments) < target_pairs * 2 and attempts < 1200:
            attempts += 1
            motif = attempts % 4
            if motif == 0:
                x1 = axis_px - rng.uniform(8.0, max_half_span)
                x2 = axis_px - rng.uniform(6.0, max_half_span)
                y1 = rng.uniform(margin_y, canvas_h - margin_y)
                y2 = rng.uniform(margin_y, canvas_h - margin_y)
            elif motif == 1:
                x1 = axis_px - rng.uniform(12.0, max_half_span)
                x2 = x1 + rng.uniform(-6.0, 6.0)
                y1 = rng.uniform(margin_y, canvas_h * 0.45)
                y2 = rng.uniform(canvas_h * 0.52, canvas_h - margin_y)
            elif motif == 2:
                x1 = axis_px - rng.uniform(max_half_span * 0.35, max_half_span)
                x2 = axis_px - rng.uniform(10.0, max_half_span * 0.65)
                y1 = rng.uniform(margin_y, canvas_h - margin_y)
                y2 = y1 + rng.uniform(-4.0, 4.0)
            else:
                x1 = axis_px - rng.uniform(18.0, max_half_span)
                x2 = axis_px + rng.uniform(10.0, max_half_span * 0.75)
                y1 = rng.uniform(margin_y, canvas_h - margin_y)
                y2 = rng.uniform(margin_y, canvas_h - margin_y)

            seg = (round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2))
            twin = (
                round(2.0 * axis_px - seg[0], 2),
                seg[1],
                round(2.0 * axis_px - seg[2], 2),
                seg[3],
            )
            if math.hypot(seg[2] - seg[0], seg[3] - seg[1]) < 24.0:
                continue
            if not (margin_x <= twin[0] <= canvas_w - margin_x and margin_x <= twin[2] <= canvas_w - margin_x):
                continue
            if _segments_match_mirror(seg, seg, axis_px, tol=tol * 2.5):
                continue
            if any(
                _segments_match_mirror(seg, g, axis_px, tol=tol * 2.2)
                or _segments_match_mirror(twin, g, axis_px, tol=tol * 2.2)
                for g in glyph_segments
            ):
                continue
            distractor_segments.append(seg)
            distractor_segments.append(twin)

        all_segments: list[list[float]] = [list(s) for s in (glyph_segments + distractor_segments)]
        rng.shuffle(all_segments)

        # Strict mathematical self-verification at target_axis_x
        matched_at_target = find_symmetric_segment_indices(all_segments, axis_px, tol=tol)
        remaining_count = len(all_segments) - len(matched_at_target)
        if remaining_count != len(glyph_segments):
            raise RuntimeError(
                f"MirrorXorReveal verification failed: expected {len(glyph_segments)} remaining strokes, got {remaining_count}"
            )

        initial_axis_x = 0.26 if target_axis_x >= 0.50 else 0.74
        target_pct_str = f"{target_axis_x * 100:.1f}%"

        hints = [
            "蓝图里纵横交错的大多数线条都是关于某条竖直中轴左右严格对称的装饰骨架。先仔细观察上方建筑照片的真实对称中轴位于画面的偏左还是偏右，再把下方滑尺对准该比例并开启「镜像消影」。",
            "开启「激活镜像消影」后，缓慢微调滑尺（0.5% 步长）。只有当滑尺与照片的真实对称轴吻合时，数十条成对的对称干扰线才会同时退隐，只留下孤立的金色矢量笔画拼出英文单词。",
            f"这道机关是镜像异或消对称显影术：开启「激活镜像消影」开关，将中轴滑尺精确拖至 {target_pct_str} 附近，全部 {len(distractor_segments)} 条对称干扰线会瞬间隐去，显影出 {len(answer)} 位金色英文密码（首字母为 `{answer[0]}`）。",
        ]

        return {
            "submode": "mastermind_mirror_xor_reveal",
            "riddle_title": "镜影归零 · 建筑蓝图消对称显影",
            "riddle_body": (
                "建筑师把密语藏进了繁复的立面施工蓝图之中：画布上交织着数十条严格左右对称的装饰骨架，"
                "唯有密码本身的笔画刻意打破了对称。观察上方实景照片的真实建筑对称中轴，"
                "拖动下方中轴滑尺对齐并激活「镜像消影」——当对称之物两两抵消，唯一的真言自会绽放金光。"
            ),
            "cipher_payload": {
                "type": "mirror_xor_reveal",
                "canvas_width": int(canvas_w),
                "canvas_height": int(canvas_h),
                "segments": all_segments,
                "tolerance": tol,
                "initial_axis_x": initial_axis_x,
                "target_axis_x": target_axis_x,
                "distractor_count": len(distractor_segments),
                "glyph_segment_count": len(glyph_segments),
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                f"观察实景建筑立面，估算其真实竖直对称中轴位于画面横向 {target_pct_str} 处。",
                f"在矢量蓝图工作台开启「激活镜像消影（对折消除对称线）」，并将中轴滑尺精调至 {target_pct_str}。",
                f"关于 x = {target_pct_str} 成对镜像的 {len(distractor_segments)} 条建筑干扰线全部两两抵消隐去，保留 {len(glyph_segments)} 条非对称金色笔画。",
                f"直接读出金色矢量笔画构成的完整通关密码：{answer}。",
            ],
        }


# ---------------------------------------------------------------------------
# 6. Anamorphic Vanishing Point Cipher (透视拉伸隐形字还原 — perspective 首选)
# ---------------------------------------------------------------------------

class AnamorphicVPCipher(CipherPlugin):
    name = "anamorphic_vp"
    mode = "mastermind"
    display_name = "透视变形显影"
    badge_en = "ANAMORPHIC PERSPECTIVE"
    description = "将密码矢量笔画按实景消失点做 5.5 倍剧烈透视拉伸，仅在 2D 瞄准板对准真实消失点时立体还原"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        if secret:
            cleaned = "".join(c for c in normalize_answer(secret) if c in SUPPORTED_CHARS)
            if len(cleaned) < 4:
                cleaned = (cleaned + "VISTA")[:5]
            elif len(cleaned) > 9:
                cleaned = cleaned[:9]
            answer = cleaned
        else:
            answer = ANAMORPHIC_SECRETS[rng.randrange(len(ANAMORPHIC_SECRETS))]

        metrics = analysis.get("metrics") or {}
        img = analysis.get("image") or {}
        w = max(1.0, float(img.get("width") or 1000.0))
        h = max(1.0, float(img.get("height") or 1000.0))

        vp = metrics.get("vanishing_point")
        if isinstance(vp, (list, tuple)) and len(vp) == 2:
            vx_norm = max(0.15, min(0.85, float(vp[0]) / w))
            vy_norm = max(0.15, min(0.85, float(vp[1]) / h))
            vp_source = "detected_vanishing_point"
        else:
            vx_norm = round(rng.uniform(0.28, 0.72), 3)
            vy_norm = round(rng.uniform(0.28, 0.68), 3)
            vp_source = "deterministic_fallback"

        vx_norm = round(vx_norm, 3)
        vy_norm = round(vy_norm, 3)

        base_w = 560.0
        base_h = 120.0
        stretch_y = 5.5
        stretched_h = round(base_h * stretch_y, 2)  # 660.0

        base_segs = text_to_segments(
            answer,
            base_w,
            base_h,
            pad_x=0.06,
            pad_y=0.14,
            letter_spacing=0.28,
            aspect_ratio=0.62,
        )
        stretched_segments = [
            [round(x1, 2), round(y1 * stretch_y, 2), round(x2, 2), round(y2 * stretch_y, 2)]
            for x1, y1, x2, y2 in base_segs
        ]

        init_x = 0.14 if vx_norm >= 0.50 else 0.86
        init_y = 0.84 if vy_norm <= 0.50 else 0.16
        target_rot_x = round(math.degrees(math.acos(1.0 / stretch_y)), 2)

        hints = [
            "眼前这排细长的竖向条码并非乱码，而是一段被剧烈纵向拉伸的透视变形画（Anamorphosis）。观察上方实景照片中所有延伸线条汇聚的消失点位置。",
            "在下方「2D 透视视点瞄准板」上，把十字准星拖到与照片消失点相同的画面比例位置（左右 X% 与上下 Y%）。当视角接近真实消失点时，拉扁的条纹会在 3D 空间里逐渐压缩并立起成字。",
            f"将 2D 透视视点瞄准板的十字星移动至 (X ≈ {vx_norm * 100:.0f}%, Y ≈ {vy_norm * 100:.0f}%) 附近，3D 逆透视倾角达到 {target_rot_x:.1f}° 时，5.5 倍拉伸条纹将压缩还原为 {len(answer)} 位金色英文密码（首字母为 `{answer[0]}`）。",
        ]

        return {
            "submode": "mastermind_anamorphic_vp",
            "riddle_title": "斜睨归真 · 消失点变形显影",
            "riddle_body": (
                "在平面视角下，这段建筑铭文被拉扯成一排难以辨认的抽象条纹——正如文艺复兴时期的透视变形画，"
                "唯有站在唯一正确的观察视点斜睨，失真的线条才会重新立起。"
                "顺着上方实景走廊/建筑的透视线找到消失点在画面中的坐标比例，拖动下方 2D 瞄准板还原真言。"
            ),
            "cipher_payload": {
                "type": "anamorphic_vp",
                "canvas_width": int(base_w),
                "canvas_height": int(stretched_h),
                "stretch_y": stretch_y,
                "target_rot_x": target_rot_x,
                "vx_norm": vx_norm,
                "vy_norm": vy_norm,
                "init_x": init_x,
                "init_y": init_y,
                "vp_source": vp_source,
                "segments": stretched_segments,
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                f"顺着实景照片中的透视收敛线向深处延长，定位消失点位于画面归一化坐标 ({vx_norm * 100:.1f}%, {vy_norm * 100:.1f}%)。",
                f"在 2D 透视视点瞄准板上将观察十字星拖至 (X≈{vx_norm * 100:.0f}%, Y≈{vy_norm * 100:.0f}%)。",
                f"CSS 3D 逆透视变换将画布倾角归位至 {target_rot_x:.1f}°，抵消 {stretch_y}× 纵向拉伸失真，抽象条纹瞬间立起显影。",
                f"读出清晰还原的金色矢量字母，得到最终通关密码：{answer}。",
            ],
        }


# ---------------------------------------------------------------------------
# 7. Polar Semaphore Cipher (极坐标星盘符文密码 — circle Mastermind 首选)
# ---------------------------------------------------------------------------

def encode_polar_semaphore(word: str, shift: int) -> list[dict[str, Any]]:
    """Encode uppercase A-Z string into clockwise-rotated 2-ring x 13-sector polar runes."""
    s = int(shift) % POLAR_SECTORS
    runes: list[dict[str, Any]] = []
    for idx, ch in enumerate(word.upper()):
        if "A" <= ch <= "M":
            ring = 0
            plain_sector = ord(ch) - ord("A")
        elif "N" <= ch <= "Z":
            ring = 1
            plain_sector = ord(ch) - ord("N")
        else:
            continue
        enc_sector = (plain_sector + s) % POLAR_SECTORS
        angle_deg = round(enc_sector * (360.0 / POLAR_SECTORS), 2)
        runes.append(
            {
                "index": idx + 1,
                "ring": ring,
                "ring_name": "outer" if ring == 0 else "inner",
                "sector": enc_sector,
                "angle_deg": angle_deg,
            }
        )
    return runes


def decode_polar_semaphore(runes: Sequence[dict[str, Any]], shift: int) -> str:
    """Decode 2-ring x 13-sector polar runes back into uppercase A-Z plaintext."""
    s = int(shift) % POLAR_SECTORS
    chars: list[str] = []
    for r in runes:
        plain_sector = (int(r["sector"]) - s) % POLAR_SECTORS
        ring = int(r["ring"])
        chars.append(POLAR_OUTER_RING[plain_sector] if ring == 0 else POLAR_INNER_RING[plain_sector])
    return "".join(chars)


def _resolve_polar_shift(analysis: dict[str, Any], rng: random.Random) -> tuple[int, str]:
    """Derive a guaranteed non-zero sector shift in 1..12 from circular geometry metrics."""
    metrics = analysis.get("metrics") or {}
    angle_deg = metrics.get("angle_deg")
    if isinstance(angle_deg, (int, float)):
        sec = int(round((float(angle_deg) % 360.0) / (360.0 / POLAR_SECTORS))) % POLAR_SECTORS
        shift = sec if sec != 0 else 6
        return shift, f"表盘指针偏转角 {float(angle_deg):.1f}°（对应 {shift} 格扇区偏转）"

    spoke_count = metrics.get("spoke_count")
    if isinstance(spoke_count, int) and spoke_count > 0:
        rem = spoke_count % POLAR_SECTORS
        if rem != 0:
            return rem, f"穹顶放射骨架数 {spoke_count}（顺时针偏转 {rem} 格）"
        return 12, f"穹顶放射骨架数 {spoke_count}（满 13 进位回退 1 格，即顺时针偏转 12 格）"

    caesar_shift = metrics.get("caesar_shift")
    if isinstance(caesar_shift, int) and caesar_shift > 0:
        rem = caesar_shift % POLAR_SECTORS
        shift = rem if rem != 0 else 12
        return shift, f"圆环几何偏移量 {caesar_shift}（对应顺时针偏转 {shift} 格）"

    fallback = rng.randint(2, 11)
    return fallback, f"圆环星盘方位偏转 {fallback} 格"


class PolarSemaphoreCipher(CipherPlugin):
    name = "polar_semaphore"
    mode = "mastermind"
    display_name = "极坐标星盘符文"
    badge_en = "POLAR SEMAPHORE"
    description = "将密码编码为内外双环 13 等分极坐标星盘符文并按实景圆环偏转加密，需旋转双环罗盘逐字破译"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        if secret:
            cleaned = "".join(c for c in normalize_answer(secret) if "A" <= c <= "Z")
            if len(cleaned) < 4:
                cleaned = (cleaned + "DOME")[:5]
            elif len(cleaned) > 9:
                cleaned = cleaned[:9]
            answer = cleaned
        else:
            answer = POLAR_SEMAPHORE_SECRETS[rng.randrange(len(POLAR_SEMAPHORE_SECRETS))]

        shift, shift_desc = _resolve_polar_shift(analysis, rng)
        runes = encode_polar_semaphore(answer, shift)
        if decode_polar_semaphore(runes, shift) != answer:
            raise RuntimeError("PolarSemaphore round-trip verification failed")

        hints = [
            "每一枚圆形星盘符文代表一个英文字母：外环（青色节点）对应 A–M，内环（金色节点）对应 N–Z，圆周共 13 等分。但所有符文的零度正北已随眼前穹顶或表盘的几何偏移顺时针旋转了！",
            "先数清上方照片中圆形穹顶的主放射骨架数（或观察表盘指针偏转方向），再点击下方「极坐标双环译码罗盘」的旋转按钮将正北 A/N 顺时针转过对应格数，点击任意符文即可在罗盘上投射参考射线对照读字。",
            f"依据实景特征（{shift_desc}），将双环译码罗盘顺时针旋转至偏移量 +{shift} 格（{shift * 360.0 / POLAR_SECTORS:.1f}°），依次对照每枚符文指针所指的外环/内环字母，首字母为 `{answer[0]}`。",
        ]

        return {
            "submode": "mastermind_polar_semaphore",
            "riddle_title": "星盘偏北 · 极坐标双环符文",
            "riddle_body": (
                "这串刻在圆环上的星盘符文隐藏着唯一通关密语：每枚符文的指针指向圆周 13 个等分扇区之一，"
                "青色外环掌管 A–M，金色内环掌管 N–Z。然而圆环的零度正北已随眼前穹顶骨架或表盘指针悄然偏转——"
                "先从上方实景照片中读出圆环的偏转格数，旋转下方双环译码罗盘归位，再将符文逐一译成真言。"
            ),
            "cipher_payload": {
                "type": "polar_semaphore",
                "sectors": POLAR_SECTORS,
                "outer_ring": POLAR_OUTER_RING,
                "inner_ring": POLAR_INNER_RING,
                "shift": shift,
                "rune_count": len(runes),
                "runes": runes,
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                f"观察实景圆形建筑特征，确定星盘零度正北的顺时针偏移：{shift_desc}。",
                f"在下方「极坐标双环译码罗盘」中顺时针旋转 +{shift} 格，使外环 A 与内环 N 对齐加密后的零度基准。",
                f"按顺序比对 {len(runes)} 枚星盘符文的指针扇区与内外环节点（外环青色=A-M，内环金色=N-Z）。",
                f"逐个译出对应字母并拼合，还原最终通关密码：{answer}。",
            ],
        }


MASTERMIND_CIPHERS: tuple[CipherPlugin, ...] = (
    MirrorXorRevealCipher(),
    AnamorphicVPCipher(),
    PolarSemaphoreCipher(),
    CardanGrilleCipher(),
    DepthStrataCipher(),
    VigenereDeductionCipher(),
    MirrorLogicChainCipher(),
)

__all__ = [
    "ANAMORPHIC_SECRETS",
    "CARDAN_ZH_ANSWERS",
    "GLYPH_PINYIN_MAP",
    "MASTERMIND_CIPHERS",
    "MIRROR_XOR_SECRETS",
    "POLAR_INNER_RING",
    "POLAR_OUTER_RING",
    "POLAR_SECTORS",
    "POLAR_SEMAPHORE_SECRETS",
    "WING_INDICES",
    "AnamorphicVPCipher",
    "CardanGrilleCipher",
    "DepthStrataCipher",
    "MirrorLogicChainCipher",
    "MirrorXorRevealCipher",
    "PolarSemaphoreCipher",
    "VigenereDeductionCipher",
    "compute_depth_strata_features",
    "decode_polar_semaphore",
    "encode_polar_semaphore",
    "estimate_symmetry_axis_x",
    "evaluate_knights_statement",
    "find_symmetric_segment_indices",
    "read_cardan_grille",
    "rotate_grille_coord",
    "solve_mirror_logic_chain",
    "vigenere_decrypt",
    "vigenere_encrypt",
]
