"""Photo-Native interactive architectural canvas ciphers.

Three zero-codebook, 100% photo-bound puzzle mechanics where the architectural
photograph itself serves as the interactive puzzle canvas:
  1. ``tracing_overlay`` — Architectural wireframe tracing sheet alignment
  2. ``witness_trace``   — *The Witness*-style path drawing directly on building lines
  3. ``gorogoa_slices``  — *Gorogoa*-style real photo close-up slice overlapping to form a Chinese glyph
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np

from src.vision_models import detect_opencv_lines

from .base import CipherPlugin, normalize_answer


# =====================================================================
# Shared Geometry / Image Helpers
# =====================================================================

def _load_image_from_analysis(analysis: dict[str, Any]) -> np.ndarray | None:
    img = analysis.get("_image_bgr")
    if isinstance(img, np.ndarray) and img.ndim == 3 and img.size > 0:
        return img
    src = analysis.get("_source_image") or (analysis.get("image") or {}).get("path")
    if src:
        p = Path(str(src))
        if p.is_file():
            loaded = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if loaded is not None and loaded.size > 0:
                return loaded
    return None


def _image_dims(analysis: dict[str, Any], image_bgr: np.ndarray | None) -> tuple[int, int]:
    if image_bgr is not None:
        h, w = image_bgr.shape[:2]
        return int(w), int(h)
    img_meta = analysis.get("image") or {}
    w = int(img_meta.get("width") or 1024)
    h = int(img_meta.get("height") or 768)
    return max(64, w), max(64, h)


def _extract_valid_lines(
    analysis: dict[str, Any],
    image_bgr: np.ndarray | None,
    w: int,
    h: int,
) -> list[tuple[float, float, float, float]]:
    raw = analysis.get("_wireframe_lines")
    if raw is None and image_bgr is not None:
        raw = detect_opencv_lines(image_bgr)
    parsed: list[tuple[float, float, float, float]] = []
    if raw is not None:
        for rec in raw:
            try:
                arr = np.asarray(rec, dtype=float).reshape(-1)
            except (TypeError, ValueError):
                continue
            if arr.size != 4 or not np.all(np.isfinite(arr)):
                continue
            x1, y1, x2, y2 = map(float, arr)
            if hypot(x2 - x1, y2 - y1) >= 4.0:
                parsed.append((x1, y1, x2, y2))
    if len(parsed) >= 6:
        return parsed

    # Deterministic architectural fallback when given a synthetic blank test image.
    fallback = [
        (0.18 * w, 0.24 * h, 0.82 * w, 0.24 * h),
        (0.18 * w, 0.48 * h, 0.82 * w, 0.48 * h),
        (0.18 * w, 0.76 * h, 0.82 * w, 0.76 * h),
        (0.24 * w, 0.20 * h, 0.24 * w, 0.84 * h),
        (0.42 * w, 0.20 * h, 0.42 * w, 0.84 * h),
        (0.58 * w, 0.20 * h, 0.58 * w, 0.84 * h),
        (0.76 * w, 0.20 * h, 0.76 * w, 0.84 * h),
        (0.24 * w, 0.24 * h, 0.50 * w, 0.14 * h),
        (0.76 * w, 0.24 * h, 0.50 * w, 0.14 * h),
        (0.32 * w, 0.48 * h, 0.50 * w, 0.76 * h),
        (0.68 * w, 0.48 * h, 0.50 * w, 0.76 * h),
    ]
    return parsed + fallback


def _clip_segment_to_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
) -> tuple[float, float, float, float] | None:
    """Liang-Barsky clipping of a 2D line segment to [bx0, bx1] x [by0, by1]."""
    dx = x2 - x1
    dy = y2 - y1
    p = (-dx, dx, -dy, dy)
    q = (x1 - bx0, bx1 - x1, y1 - by0, by1 - y1)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-9:
            if qi < 0:
                return None
        else:
            t = qi / pi
            if pi < 0:
                if t > u2:
                    return None
                u1 = max(u1, t)
            else:
                if t < u1:
                    return None
                u2 = min(u2, t)
    if u2 <= u1:
        return None
    return (x1 + u1 * dx, y1 + u1 * dy, x1 + u2 * dx, y1 + u2 * dy)


def _segment_intersection(
    s1: tuple[float, float, float, float],
    s2: tuple[float, float, float, float],
    min_angle_deg: float = 25.0,
) -> tuple[float, float] | None:
    x1, y1, x2, y2 = s1
    x3, y3, x4, y4 = s2
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x4 - x3, y4 - y3
    l1, l2 = hypot(dx1, dy1), hypot(dx2, dy2)
    if l1 < 1e-6 or l2 < 1e-6:
        return None
    cross = dx1 * dy2 - dy1 * dx2
    sin_ang = abs(cross) / (l1 * l2)
    if sin_ang < sin(radians(min_angle_deg)):
        return None
    t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / cross
    u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / cross
    if -0.04 <= t <= 1.04 and -0.04 <= u <= 1.04:
        return (x1 + t * dx1, y1 + t * dy1)
    return None


def _angular_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


# =====================================================================
# 1. Tracing Overlay (建筑描图纸叠印)
# =====================================================================

TRACING_POS_TOL = 0.030    # < 3.0% of image dimensions
TRACING_ANGLE_TOL = 6.0    # < 6 degrees
TRACING_SCALE_TOL = 0.08   # < 8% scale error


def verify_tracing_overlay(
    payload: dict[str, Any],
    submission: str | dict[str, Any],
) -> dict[str, Any]:
    """Verify player alignment (x, y, angle, scale, flipped) against the tracing sheet target."""
    if isinstance(submission, str):
        raw = submission.strip()
        try:
            data = json.loads(raw)
        except Exception:
            return {
                "passed": False,
                "message": "请拖动、旋转、缩放并检查描图纸左右镜像后点击「确认贴合」。",
            }
    elif isinstance(submission, dict):
        data = submission
    else:
        return {"passed": False, "message": "无效的贴合坐标格式。"}

    try:
        sub_x = float(data["x"])
        sub_y = float(data["y"])
        sub_angle = float(data.get("angle", 0.0))
        sub_scale = float(data.get("scale", 1.0))
        raw_flip = data.get("flipped", False)
        sub_flipped = raw_flip if isinstance(raw_flip, bool) else str(raw_flip).strip().lower() in ("true", "1", "yes")
    except (KeyError, TypeError, ValueError):
        return {"passed": False, "message": "贴合数据缺少 x / y / angle / scale 字段。"}

    tx = float(payload["target_x"])
    ty = float(payload["target_y"])
    t_angle = float(payload.get("target_angle", 0.0))
    t_scale = float(payload.get("target_scale", 1.0))
    t_flipped = bool(payload.get("target_flipped", False))

    pos_err = hypot(sub_x - tx, sub_y - ty)
    angle_err = _angular_diff_deg(sub_angle, t_angle)
    scale_err = abs(sub_scale - t_scale)

    pos_ok = pos_err < TRACING_POS_TOL
    angle_ok = angle_err < TRACING_ANGLE_TOL
    scale_ok = scale_err < TRACING_SCALE_TOL
    flip_ok = (sub_flipped == t_flipped)
    passed = pos_ok and angle_ok and scale_ok and flip_ok

    if passed:
        msg = "描图纸三枚准星严丝合缝咬合建筑骨架，封印已解除！"
    else:
        msg = "贴合未通过：请紧盯建筑实景的窗棂、飞檐与柱廊比例，继续核对位置、旋转角、缩放与镜像朝向。"

    return {
        "passed": passed,
        "pos_err": round(pos_err, 5),
        "angle_err": round(angle_err, 3),
        "scale_err": round(scale_err, 5),
        "pos_ok": pos_ok,
        "angle_ok": angle_ok,
        "scale_ok": scale_ok,
        "flip_ok": flip_ok,
        "message": msg,
    }


def _select_dense_wireframe_region(
    lines: list[tuple[float, float, float, float]],
    w: int,
    h: int,
    rng: random.Random,
) -> tuple[tuple[float, float, float, float], list[tuple[float, float, float, float]]]:
    """Sliding-window search for the richest 36%-44% architectural wireframe region."""
    norm_lines = [(x1 / w, y1 / h, x2 / w, y2 / h) for x1, y1, x2, y2 in lines]
    win_w = round(rng.uniform(0.28, 0.38), 3)
    win_h = round(rng.uniform(0.28, 0.38), 3)

    x_min, x_max = 0.06, max(0.08, 0.94 - win_w)
    y_min, y_max = 0.14, max(0.16, 0.92 - win_h)  # Avoid top sky band and bottom margin

    xs = np.linspace(x_min, x_max, 7)
    ys = np.linspace(y_min, y_max, 6)

    best_score = -1.0
    best_box = (0.30, 0.28, win_w, win_h)
    best_clipped: list[tuple[float, float, float, float]] = []

    for rx in xs:
        for ry in ys:
            bx0, by0, bx1, by1 = float(rx), float(ry), float(rx + win_w), float(ry + win_h)
            clipped: list[tuple[float, float, float, float, float]] = []
            orient_bins = set()
            total_len = 0.0
            for lx1, ly1, lx2, ly2 in norm_lines:
                seg = _clip_segment_to_box(lx1, ly1, lx2, ly2, bx0, by0, bx1, by1)
                if seg is None:
                    continue
                slen = hypot(seg[2] - seg[0], seg[3] - seg[1])
                if slen < 0.025:
                    continue
                total_len += slen
                ang = degrees(atan2(seg[3] - seg[1], seg[2] - seg[0])) % 180.0
                orient_bins.add(int(ang // 30))
                clipped.append((slen, seg[0], seg[1], seg[2], seg[3]))

            if not clipped:
                continue
            # Prefer dense structure + diverse orientations + balanced architectural framing
            cx, cy = bx0 + win_w * 0.5, by0 + win_h * 0.5
            center_bonus = 1.0 - 0.28 * hypot(cx - 0.5, cy - 0.54)
            score = (
                min(total_len, 4.5) * 1.4
                + min(len(clipped), 36) * 0.12
                + len(orient_bins) * 0.65
            ) * center_bonus
            if score > best_score:
                best_score = score
                best_box = (bx0, by0, win_w, win_h)
                clipped.sort(key=lambda item: -item[0])
                best_clipped = [(s[1], s[2], s[3], s[4]) for s in clipped[:42]]

    bx0, by0, bw, bh = best_box
    local_segs: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in best_clipped:
        local_segs.append((
            round((x1 - bx0) / bw, 4),
            round((y1 - by0) / bh, 4),
            round((x2 - bx0) / bw, 4),
            round((y2 - by0) / bh, 4),
        ))

    if len(local_segs) < 5:
        local_segs = [
            (0.12, 0.20, 0.88, 0.20),
            (0.12, 0.52, 0.88, 0.52),
            (0.12, 0.84, 0.88, 0.84),
            (0.22, 0.14, 0.22, 0.88),
            (0.50, 0.14, 0.50, 0.88),
            (0.78, 0.14, 0.78, 0.88),
            (0.22, 0.20, 0.50, 0.52),
        ]
    return best_box, local_segs


def _pick_three_crosshairs(
    local_segs: list[tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    """Select 3 well-separated real structural feature points (intersections/corners) in [0,1]^2."""
    candidates: list[tuple[float, float, float]] = []  # (priority, x, y)
    top_segs = local_segs[:24]
    for i in range(len(top_segs)):
        for j in range(i + 1, len(top_segs)):
            pt = _segment_intersection(top_segs[i], top_segs[j], min_angle_deg=28.0)
            if pt is not None and 0.10 <= pt[0] <= 0.90 and 0.10 <= pt[1] <= 0.90:
                candidates.append((2.0, pt[0], pt[1]))

    for x1, y1, x2, y2 in top_segs[:12]:
        for px, py in ((x1, y1), (x2, y2)):
            if 0.10 <= px <= 0.90 and 0.10 <= py <= 0.90:
                candidates.append((1.0, px, py))

    # Fallback anchor corners if needed
    candidates.extend([(0.5, 0.25, 0.28), (0.5, 0.72, 0.34), (0.5, 0.48, 0.74)])

    picked: list[tuple[float, float]] = []
    # Pick highest-priority point closest to upper-left/center first, then farthest-point sampling
    candidates.sort(key=lambda c: (-c[0], hypot(c[1] - 0.5, c[2] - 0.5)))
    picked.append((candidates[0][1], candidates[0][2]))

    for _ in range(2):
        best_pt = None
        best_dist = -1.0
        for prio, cx, cy in candidates:
            min_d = min(hypot(cx - px, cy - py) for px, py in picked)
            weighted = min_d * (1.25 if prio >= 2.0 else 1.0)
            if weighted > best_dist:
                best_dist = weighted
                best_pt = (cx, cy)
        if best_pt is not None:
            picked.append(best_pt)

    labels = ["①", "②", "③"]
    return [
        {"label": labels[idx], "x": round(pt[0], 4), "y": round(pt[1], 4)}
        for idx, pt in enumerate(picked[:3])
    ]


class TracingOverlayCipher(CipherPlugin):
    name = "tracing_overlay"
    mode = "photo_native"
    display_name = "建筑描图纸叠印"
    badge_en = "TRACING OVERLAY"
    description = "从照片提取真实建筑局部线框制成半透明描图纸，直接在原图上拖拽、旋转并缩放至三枚准星严丝合缝咬合。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        image_bgr = _load_image_from_analysis(analysis)
        w, h = _image_dims(analysis, image_bgr)
        lines = _extract_valid_lines(analysis, image_bgr, w, h)

        (bx0, by0, bw, bh), local_segs = _select_dense_wireframe_region(lines, w, h, rng)
        crosshairs = _pick_three_crosshairs(local_segs)

        target_x = round(bx0 + bw * 0.5, 4)
        target_y = round(by0 + bh * 0.5, 4)

        # Randomized initial displacement (guaranteed non-trivial offset, rotation, scale)
        angle_sign = rng.choice((-1.0, 1.0))
        init_angle = round(angle_sign * rng.uniform(28.0, 145.0), 1)
        if rng.random() < 0.5:
            init_scale = round(rng.uniform(0.75, 0.87), 2)
        else:
            init_scale = round(rng.uniform(1.13, 1.25), 2)

        init_x, init_y = target_x, target_y
        for _ in range(30):
            cand_x = round(rng.uniform(0.22, 0.78), 4)
            cand_y = round(rng.uniform(0.24, 0.78), 4)
            if hypot(cand_x - target_x, cand_y - target_y) >= 0.16:
                init_x, init_y = cand_x, cand_y
                break
        else:
            init_x = round(0.74 if target_x < 0.5 else 0.26, 4)
            init_y = round(0.70 if target_y < 0.5 else 0.30, 4)

        target_flipped = False
        init_flipped = bool(rng.choice((True, False)))

        canonical_answer = json.dumps(
            {"x": target_x, "y": target_y, "angle": 0.0, "scale": 1.0, "flipped": target_flipped},
            separators=(",", ":"),
        )

        h_zone = "左侧" if target_x < 0.42 else ("右侧" if target_x > 0.58 else "中段")
        v_zone = "上层" if target_y < 0.42 else ("下层" if target_y > 0.58 else "中腰")
        rot_hint = "逆时针" if init_angle > 0 else "顺时针"
        scale_hint = "放大" if init_scale < 1.0 else "缩小"
        flip_hint = "当前描图纸已被左右镜像翻转，请先点击「水平翻转描图纸」复原正反面！" if init_flipped else "当前描图纸正反面正确，无需水平翻转。"

        riddle_title = f"《{literature['work'].strip('《》')}》· 蓝图描影"
        riddle_body = (
            "一页泛黄的建筑测绘描图纸从档案中滑落，纸上仅拓印了眼前建筑的一隅筋骨，且可能已被倒置或镜像反印。"
            "请直接在实景照片上拖动、旋转、缩放并判别正反面，让 ①②③ 三枚取景准星与真实建筑严丝合缝咬合。"
        )
        hints = [
            "先观察描图纸上最长的主梁、斜檐或非对称窗框的左右朝向，判断这张蓝图是否被水平镜像反印。",
            f"方向锁定后，将视线移向建筑画面的{v_zone}{h_zone}结构密集处，对比真实窗格比例适当{scale_hint}。",
            f"终极测绘校核：{flip_hint}随后往{rot_hint}方向回正至水平（当前偏转约 {abs(init_angle):.0f}°），比例调回 1.00× 并贴合三枚准星。",
        ]
        solution_explanation = (
            f"描图纸采自原图真实建筑局部区域（中心约 ({target_x*100:.1f}%, {target_y*100:.1f}%)，"
            f"占画面 {bw*100:.0f}%×{bh*100:.0f}%），包含 {len(local_segs)} 条真实结构线段、3 枚准星"
            f"（初始镜像翻转={'是' if init_flipped else '否'}）。"
        )

        return {
            "submode": "tracing_overlay",
            "answer": canonical_answer,
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "hint": hints[0],
            "hints": hints,
            "solution_steps": [solution_explanation],
            "cipher_payload": {
                "type": "tracing_overlay",
                "image_width": w,
                "image_height": h,
                "sheet_w": round(bw, 4),
                "sheet_h": round(bh, 4),
                "target_x": target_x,
                "target_y": target_y,
                "target_angle": 0.0,
                "target_scale": 1.0,
                "target_flipped": target_flipped,
                "init_x": init_x,
                "init_y": init_y,
                "init_angle": init_angle,
                "init_scale": init_scale,
                "init_flipped": init_flipped,
                "segments": local_segs,
                "crosshairs": crosshairs,
                "tolerances": {
                    "pos": TRACING_POS_TOL,
                    "angle": TRACING_ANGLE_TOL,
                    "scale": TRACING_SCALE_TOL,
                },
            },
        }


# =====================================================================
# 2. Witness Trace (《见证者》式建筑轮廓寻路)
# =====================================================================

def _edge_key(u: str, v: str) -> tuple[str, str]:
    return (u, v) if u < v else (v, u)


def solve_witness_trace(
    nodes: list[dict[str, Any]],
    edges: list[list[str]],
    start_node: str,
    end_node: str,
    mandatory_nodes: list[str],
    forbidden_edges: list[list[str]],
    *,
    max_steps: int = 8000,
) -> list[str] | None:
    """DFS/backtracking solver guaranteeing a valid non-self-intersecting path."""
    forbidden = {_edge_key(a, b) for a, b in forbidden_edges}
    adj: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    coord = {n["id"]: (float(n["x"]), float(n["y"])) for n in nodes}
    for a, b in edges:
        if _edge_key(a, b) in forbidden:
            continue
        if a in adj and b in adj:
            adj[a].append(b)
            adj[b].append(a)

    mandatory_set = set(mandatory_nodes)
    end_xy = coord[end_node]

    # Sort neighbors to bias toward unvisited mandatory nodes first, then toward exit.
    def _neighbor_order(curr: str, visited: set[str]) -> list[str]:
        rem = [m for m in mandatory_set if m not in visited]
        targets = [coord[m] for m in rem] if rem else [end_xy]

        def _score(nb: str) -> float:
            nx, ny = coord[nb]
            best_d = min(hypot(nx - tx, ny - ty) for tx, ty in targets)
            bonus = -0.35 if nb in rem else 0.0
            return best_d + bonus

        return sorted(adj[curr], key=_score)

    steps = 0
    path = [start_node]
    visited = {start_node}

    def _dfs(curr: str) -> list[str] | None:
        nonlocal steps
        steps += 1
        if steps > max_steps:
            return None
        if curr == end_node:
            if mandatory_set.issubset(visited):
                return list(path)
            return None
        for nb in _neighbor_order(curr, visited):
            if nb in visited:
                continue
            if nb == end_node and not mandatory_set.issubset(visited | {nb}):
                continue
            visited.add(nb)
            path.append(nb)
            res = _dfs(nb)
            if res is not None:
                return res
            path.pop()
            visited.remove(nb)
        return None

    return _dfs(start_node)


def verify_witness_trace(
    payload: dict[str, Any],
    submission: str | list[str] | dict[str, Any],
) -> dict[str, Any]:
    """Validate a player-drawn node sequence against start/end, edges, forbidden edges & stars."""
    if isinstance(submission, str):
        raw = submission.strip()
        try:
            parsed = json.loads(raw)
        except Exception:
            # Support comma/arrow separated node ids as CLI convenience
            parsed = [tok.strip() for tok in raw.replace("->", ",").split(",") if tok.strip()]
    else:
        parsed = submission

    if isinstance(parsed, dict):
        path = parsed.get("path")
    elif isinstance(parsed, list):
        path = parsed
    else:
        path = None

    if not isinstance(path, list) or len(path) < 2:
        return {
            "passed": False,
            "missed_nodes": list(payload.get("mandatory_nodes") or []),
            "message": "请从发光起点拖出一条连续路径直达终点缺口。",
        }

    path = [str(n) for n in path]
    start_node = str(payload["start_node"])
    end_node = str(payload["end_node"])
    mandatory = list(payload.get("mandatory_nodes") or [])
    valid_edges = {_edge_key(a, b) for a, b in (payload.get("edges") or [])}
    forbidden = {_edge_key(a, b) for a, b in (payload.get("forbidden_edges") or [])}

    if path[0] != start_node:
        return {"passed": False, "missed_nodes": mandatory, "message": "路径必须从发光起点圆点出发。"}
    if path[-1] != end_node:
        return {"passed": False, "missed_nodes": mandatory, "message": "路径尚未抵达终点半圆缺口。"}

    seen: set[str] = set()
    for node in path:
        if node in seen:
            return {
                "passed": False,
                "missed_nodes": [m for m in mandatory if m not in path],
                "message": "路径不可自交或重复经过同一建筑节点。",
            }
        seen.add(node)

    for a, b in zip(path, path[1:]):
        ek = _edge_key(a, b)
        if ek in forbidden:
            return {
                "passed": False,
                "forbidden_hit": [a, b],
                "missed_nodes": [m for m in mandatory if m not in seen],
                "message": "路径越过了被封锁的建筑禁行通道。",
            }
        if ek not in valid_edges:
            return {
                "passed": False,
                "missed_nodes": [m for m in mandatory if m not in seen],
                "message": f"节点 {a} 与 {b} 之间没有直接连通的建筑骨架通道。",
            }

    missed = [m for m in mandatory if m not in seen]
    rows = int(payload.get("rows", 0) or 0)
    cols = int(payload.get("cols", 0) or 0)
    cell_markers = list(payload.get("cell_markers") or [])

    color_ok = True
    violating_cells: list[list[int]] = []
    if rows >= 2 and cols >= 2 and cell_markers:
        color_ok, violating_cells = check_color_separation(rows, cols, path, cell_markers)

    if missed or not color_ok:
        reasons = []
        if missed:
            reasons.append(f"遗漏 {len(missed)} 枚必经星标")
        if not color_ok:
            reasons.append(f"{len(violating_cells)} 处金/青窗格仍处在同一连通区域内（未彻底分隔）")
        return {
            "passed": False,
            "missed_nodes": missed,
            "violating_cells": violating_cells,
            "color_separated": color_ok,
            "message": "光轨未满足全部空间规则：" + "，".join(reasons) + "。违规标记已闪烁提示。",
        }

    return {
        "passed": True,
        "missed_nodes": [],
        "violating_cells": [],
        "color_separated": True,
        "path_length": len(path),
        "message": "鎏金光轨贯通建筑骨架！全部星标已点亮且金/青阴阳窗格已彻底分隔！",
    }


def compute_cell_regions(
    rows: int,
    cols: int,
    path: list[str],
) -> list[list[tuple[int, int]]]:
    """Partition the (rows-1)x(cols-1) grid cells into connected components cut by path edges."""
    if rows < 2 or cols < 2:
        return []
    path_edges = {_edge_key(str(a), str(b)) for a, b in zip(path, path[1:])}
    cell_rows, cell_cols = rows - 1, cols - 1
    visited: set[tuple[int, int]] = set()
    components: list[list[tuple[int, int]]] = []

    for sr in range(cell_rows):
        for sc in range(cell_cols):
            if (sr, sc) in visited:
                continue
            comp: list[tuple[int, int]] = []
            queue: list[tuple[int, int]] = [(sr, sc)]
            visited.add((sr, sc))
            while queue:
                r, c = queue.pop(0)
                comp.append((r, c))
                # Right neighbor (r, c+1) shares vertical edge r{r}_c{c+1} -- r{r+1}_c{c+1}
                if c + 1 < cell_cols and (r, c + 1) not in visited:
                    wall = _edge_key(f"r{r}_c{c + 1}", f"r{r + 1}_c{c + 1}")
                    if wall not in path_edges:
                        visited.add((r, c + 1))
                        queue.append((r, c + 1))
                # Left neighbor (r, c-1) shares vertical edge r{r}_c{c} -- r{r+1}_c{c}
                if c - 1 >= 0 and (r, c - 1) not in visited:
                    wall = _edge_key(f"r{r}_c{c}", f"r{r + 1}_c{c}")
                    if wall not in path_edges:
                        visited.add((r, c - 1))
                        queue.append((r, c - 1))
                # Down neighbor (r+1, c) shares horizontal edge r{r+1}_c{c} -- r{r+1}_c{c+1}
                if r + 1 < cell_rows and (r + 1, c) not in visited:
                    wall = _edge_key(f"r{r + 1}_c{c}", f"r{r + 1}_c{c + 1}")
                    if wall not in path_edges:
                        visited.add((r + 1, c))
                        queue.append((r + 1, c))
                # Up neighbor (r-1, c) shares horizontal edge r{r}_c{c} -- r{r}_c{c+1}
                if r - 1 >= 0 and (r - 1, c) not in visited:
                    wall = _edge_key(f"r{r}_c{c}", f"r{r}_c{c + 1}")
                    if wall not in path_edges:
                        visited.add((r - 1, c))
                        queue.append((r - 1, c))
            components.append(comp)
    return components


def check_color_separation(
    rows: int,
    cols: int,
    path: list[str],
    cell_markers: list[dict[str, Any]],
) -> tuple[bool, list[list[int]]]:
    """Return (all_separated, violating_cells) for Witness-style dual-color cell separation."""
    marker_map: dict[tuple[int, int], str] = {}
    for m in cell_markers:
        try:
            marker_map[(int(m["row"]), int(m["col"]))] = str(m["color"])
        except (KeyError, TypeError, ValueError):
            continue
    if not marker_map:
        return True, []

    components = compute_cell_regions(rows, cols, path)
    violating: list[list[int]] = []
    for comp in components:
        colors_here = {marker_map[cell] for cell in comp if cell in marker_map}
        if len(colors_here) > 1:
            for cell in comp:
                if cell in marker_map:
                    violating.append([cell[0], cell[1]])
    return len(violating) == 0, violating


def _cluster_1d(vals: list[float], n_target: int, lo: float, hi: float) -> list[float]:
    """Select n_target well-spaced structural coordinates in [lo, hi] from real line intercepts."""
    filtered = sorted(v for v in vals if lo <= v <= hi)
    if len(filtered) < n_target:
        return [round(float(x), 4) for x in np.linspace(lo, hi, n_target)]

    # Quantile anchors blended with nearest real structural line coordinate
    anchors = np.linspace(lo, hi, n_target)
    chosen: list[float] = []
    min_gap = (hi - lo) / (n_target * 1.9)
    for a in anchors:
        nearest = min(filtered, key=lambda v: abs(v - a))
        val = nearest if abs(nearest - a) <= (hi - lo) / (n_target * 1.1) else float(a)
        if chosen and val - chosen[-1] < min_gap:
            val = min(hi, chosen[-1] + min_gap)
        chosen.append(round(float(np.clip(val, lo, hi)), 4))
    return chosen


def _build_architectural_grid_nodes(
    analysis: dict[str, Any],
    image_bgr: np.ndarray | None,
    lines: list[tuple[float, float, float, float]],
    w: int,
    h: int,
    *,
    high_difficulty: bool = False,
) -> tuple[int, int, list[dict[str, Any]], list[list[str]]]:
    """Construct a 4x5 or 5x5 sparse node network aligned to real building lines."""
    if high_difficulty:
        rows, cols = 5, 5
    else:
        rows, cols = (4, 5) if w >= h else (5, 4)
    metrics = analysis.get("metrics") or {}

    xs_src: list[float] = []
    ys_src: list[float] = []

    if metrics.get("col_boundaries") and metrics.get("row_boundaries"):
        xs_src = [float(x) / w for x in metrics["col_boundaries"]]
        ys_src = [float(y) / h for y in metrics["row_boundaries"]]
    else:
        for x1, y1, x2, y2 in lines:
            ang = degrees(atan2(y2 - y1, x2 - x1)) % 180.0
            length = hypot(x2 - x1, y2 - y1)
            if length < 0.06 * min(w, h):
                continue
            if min(ang, 180.0 - ang) <= 14.0:
                ys_src.append(((y1 + y2) * 0.5) / h)
            elif abs(ang - 90.0) <= 14.0:
                xs_src.append(((x1 + x2) * 0.5) / w)

    xs = _cluster_1d(xs_src, cols, 0.14, 0.86)
    ys = _cluster_1d(ys_src, rows, 0.18, 0.86)

    nodes: list[dict[str, Any]] = []
    for r in range(rows):
        for c in range(cols):
            nodes.append({
                "id": f"r{r}_c{c}",
                "row": r,
                "col": c,
                "x": xs[c],
                "y": ys[r],
            })

    edges: list[list[str]] = []
    for r in range(rows):
        for c in range(cols):
            uid = f"r{r}_c{c}"
            if c + 1 < cols:
                edges.append([uid, f"r{r}_c{c + 1}"])
            if r + 1 < rows:
                edges.append([uid, f"r{r + 1}_c{c}"])

    return rows, cols, nodes, edges


def _pick_photo_salient_stars(
    analysis: dict[str, Any],
    image_bgr: np.ndarray | None,
    nodes: list[dict[str, Any]],
    start_node: str,
    end_node: str,
    w: int,
    h: int,
    rng: random.Random,
) -> tuple[list[str], str]:
    """Select 2-3 mandatory star nodes anchored to real bright windows / anomalies in the photo."""
    excluded = {start_node, end_node}
    candidates = [n for n in nodes if n["id"] not in excluded]
    metrics = analysis.get("metrics") or {}
    picked: list[str] = []
    cue_desc = "建筑立面高光窗格与结构特征点"

    # 1) Use real grid anomalous cells if available
    cell_ev = metrics.get("cell_evidence") or []
    if cell_ev:
        cue_desc = "建筑立面上的异色/亮窗异常格"
        for item in cell_ev[:4]:
            bbox = item.get("bbox_pixels")
            if bbox and len(bbox) == 4:
                cx = ((bbox[0] + bbox[2]) * 0.5) / w
                cy = ((bbox[1] + bbox[3]) * 0.5) / h
                nearest = min(candidates, key=lambda n: hypot(n["x"] - cx, n["y"] - cy))
                if nearest["id"] not in picked:
                    picked.append(nearest["id"])
            if len(picked) >= 3:
                break

    # 2) Use symmetry anomaly bbox if available
    anom_box = metrics.get("anomaly_bbox")
    if len(picked) < 3 and isinstance(anom_box, dict) and anom_box.get("normalized"):
        x0, y0, x1, y1 = anom_box["normalized"]
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        nearest = min(candidates, key=lambda n: hypot(n["x"] - cx, n["y"] - cy))
        if nearest["id"] not in picked:
            picked.append(nearest["id"])
            cue_desc = "建筑对称破缺处与高对比窗格"

    # 3) Score remaining nodes by real local brightness / edge contrast in photo
    if len(picked) < 3 and image_bgr is not None:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        global_med = float(np.median(gray))
        scored = []
        for n in candidates:
            if n["id"] in picked:
                continue
            px = int(np.clip(n["x"] * w, 4, w - 5))
            py = int(np.clip(n["y"] * h, 4, h - 5))
            patch = gray[max(0, py - 10):min(h, py + 11), max(0, px - 10):min(w, px + 11)]
            contrast = abs(float(np.mean(patch)) - global_med) + float(np.std(patch)) * 0.8
            scored.append((contrast, n["id"]))
        scored.sort(key=lambda item: -item[0])
        for _, nid in scored:
            if len(picked) >= 3:
                break
            # Spread stars across different rows/cols for an engaging route
            cur_n = next(x for x in nodes if x["id"] == nid)
            if all(
                abs(cur_n["row"] - next(x for x in nodes if x["id"] == p)["row"])
                + abs(cur_n["col"] - next(x for x in nodes if x["id"] == p)["col"]) >= 2
                for p in picked
            ):
                picked.append(nid)

    # Ensure exactly 3 mandatory stars
    remaining = [n["id"] for n in candidates if n["id"] not in picked]
    rng.shuffle(remaining)
    while len(picked) < 3 and remaining:
        picked.append(remaining.pop())

    return picked[:3], cue_desc


def _find_winding_witness_path(
    nodes: list[dict[str, Any]],
    edges: list[list[str]],
    start_node: str,
    end_node: str,
    mandatory_nodes: list[str],
    forbidden_edges: list[list[str]],
    rows: int,
    cols: int,
    rng: random.Random,
    *,
    min_len: int = 10,
) -> list[str] | None:
    """Find a non-trivial winding valid path that splits cells into >=2 regions."""
    forbidden = {_edge_key(a, b) for a, b in forbidden_edges}
    adj: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    for a, b in edges:
        if _edge_key(a, b) in forbidden:
            continue
        if a in adj and b in adj:
            adj[a].append(b)
            adj[b].append(a)

    mandatory_set = set(mandatory_nodes)
    best_path: list[str] | None = None
    best_score = -1

    for _ in range(18):
        # Randomized DFS looking for a rich winding path
        path = [start_node]
        visited = {start_node}
        steps = 0

        def _dfs(curr: str) -> list[str] | None:
            nonlocal steps
            steps += 1
            if steps > 2400:
                return None
            if curr == end_node:
                if mandatory_set.issubset(visited) and len(path) >= min_len:
                    return list(path)
                return None
            nbs = list(adj[curr])
            rng.shuffle(nbs)
            # Prioritize unvisited mandatory nodes
            nbs.sort(key=lambda nb: 0 if (nb in mandatory_set and nb not in visited) else 1)
            for nb in nbs:
                if nb in visited:
                    continue
                if nb == end_node and not mandatory_set.issubset(visited | {nb}):
                    continue
                visited.add(nb)
                path.append(nb)
                res = _dfs(nb)
                if res is not None:
                    return res
                path.pop()
                visited.remove(nb)
            return None

        cand = _dfs(start_node)
        if cand is not None:
            comps = compute_cell_regions(rows, cols, cand)
            if len(comps) >= 2:
                # Score by number of cross-path cell boundary pairs + length
                sizes = sorted((len(c) for c in comps), reverse=True)
                score = sizes[1] * 10 + len(cand)
                if score > best_score:
                    best_score = score
                    best_path = cand
                    if sizes[1] >= 3 and len(cand) >= min_len + 2:
                        break

    if best_path is not None:
        return best_path
    return solve_witness_trace(nodes, edges, start_node, end_node, mandatory_nodes, forbidden_edges)


def _place_dual_color_cell_markers(
    rows: int,
    cols: int,
    nodes: list[dict[str, Any]],
    solution_path: list[str],
    rng: random.Random,
    *,
    per_color_target: int = 3,
) -> list[dict[str, Any]]:
    """Place gold (阳) and cyan (阴) window markers in distinct connected regions cut by solution_path."""
    node_xy = {(int(n["row"]), int(n["col"])): (float(n["x"]), float(n["y"])) for n in nodes}
    comps = compute_cell_regions(rows, cols, solution_path)
    if len(comps) < 2:
        return []

    cell_to_comp: dict[tuple[int, int], int] = {}
    for cid, comp in enumerate(comps):
        for cell in comp:
            cell_to_comp[cell] = cid

    # Sort components largest first; assign alternating colors across components
    ordered_cids = sorted(range(len(comps)), key=lambda cid: -len(comps[cid]))
    comp_color: dict[int, str] = {}
    for idx, cid in enumerate(ordered_cids):
        comp_color[cid] = "gold" if idx % 2 == 0 else "cyan"

    # Prefer cells that sit right across the solution path from an opposite-color cell!
    gold_cands: list[tuple[int, tuple[int, int]]] = []
    cyan_cands: list[tuple[int, tuple[int, int]]] = []
    for (r, c), cid in cell_to_comp.items():
        col_name = comp_color[cid]
        adj_opp = 0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (r + dr, c + dc)
            if nb in cell_to_comp and comp_color[cell_to_comp[nb]] != col_name:
                adj_opp += 1
        entry = (adj_opp, (r, c))
        if col_name == "gold":
            gold_cands.append(entry)
        else:
            cyan_cands.append(entry)

    rng.shuffle(gold_cands)
    rng.shuffle(cyan_cands)
    gold_cands.sort(key=lambda e: -e[0])
    cyan_cands.sort(key=lambda e: -e[0])

    chosen: list[tuple[tuple[int, int], str]] = []
    for _, cell in gold_cands[:per_color_target]:
        chosen.append((cell, "gold"))
    for _, cell in cyan_cands[:per_color_target]:
        chosen.append((cell, "cyan"))

    markers: list[dict[str, Any]] = []
    for (r, c), color in chosen:
        corners = [
            node_xy.get((r, c)),
            node_xy.get((r, c + 1)),
            node_xy.get((r + 1, c)),
            node_xy.get((r + 1, c + 1)),
        ]
        valid_corners = [pt for pt in corners if pt is not None]
        cx = sum(pt[0] for pt in valid_corners) / max(1, len(valid_corners))
        cy = sum(pt[1] for pt in valid_corners) / max(1, len(valid_corners))
        markers.append({
            "row": r,
            "col": c,
            "color": color,
            "x": round(cx, 4),
            "y": round(cy, 4),
        })
    return markers


class WitnessTraceCipher(CipherPlugin):
    name = "witness_trace"
    mode = "photo_native"
    display_name = "建筑轮廓寻路（见证者）"
    badge_en = "WITNESS TRACE"
    description = "在真实建筑窗棂立柱网格上绘出不自交的鎏金光轨：必须收齐全部必经星标、彻底分隔金色(阳)与深青(阴)窗格并避开红色断口。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        image_bgr = _load_image_from_analysis(analysis)
        w, h = _image_dims(analysis, image_bgr)
        lines = _extract_valid_lines(analysis, image_bgr, w, h)
        diff = str(analysis.get("_difficulty", "normal")).lower()
        mode = str(analysis.get("mode", "grid")).lower()
        high_diff = diff in ("hard", "mastermind") or mode == "perspective"

        rows, cols, nodes, edges = _build_architectural_grid_nodes(
            analysis, image_bgr, lines, w, h, high_difficulty=high_diff
        )
        # Offset start/end on bottom/top boundary so trivial vertical straight lines can't easily cut the board
        start_c = rng.choice((1, cols // 2, max(1, cols - 2)))
        end_c = (cols - 1 - start_c) if start_c != cols // 2 else (1 if rng.random() < 0.5 else cols - 2)
        start_node = f"r{rows - 1}_c{start_c}"
        end_node = f"r0_c{end_c}"

        star_target = 4 if high_diff else 3
        barrier_target = 3 if high_diff else 2
        per_color_target = 3 if high_diff else 2

        mandatory_nodes, cue_desc = _pick_photo_salient_stars(
            analysis, image_bgr, nodes, start_node, end_node, w, h, rng
        )
        # Ensure star_target stars (3 or 4)
        if len(mandatory_nodes) < star_target:
            extras = [
                n["id"] for n in nodes
                if n["id"] not in mandatory_nodes and n["id"] not in (start_node, end_node)
                and 0 < int(n["row"]) < rows - 1
            ]
            rng.shuffle(extras)
            for eid in extras:
                if len(mandatory_nodes) >= star_target:
                    break
                mandatory_nodes.append(eid)
        mandatory_nodes = mandatory_nodes[:star_target]

        # Pick 2-3 interior forbidden barrier edges that keep the puzzle provably solvable
        candidate_barriers: list[list[str]] = []
        for a, b in edges:
            if start_node in (a, b) or end_node in (a, b):
                continue
            if a in mandatory_nodes and b in mandatory_nodes:
                continue
            ra, ca = map(int, a[1:].split("_c"))
            rb, cb = map(int, b[1:].split("_c"))
            # Avoid outer perimeter edges so we don't accidentally trap corners
            if (ra in (0, rows - 1) and rb in (0, rows - 1)) or (ca in (0, cols - 1) and cb in (0, cols - 1)):
                continue
            candidate_barriers.append([a, b])
        rng.shuffle(candidate_barriers)

        forbidden_edges: list[list[str]] = []
        min_path_len = rows + cols + (3 if high_diff else 1)
        solution_path = _find_winding_witness_path(
            nodes, edges, start_node, end_node, mandatory_nodes, [], rows, cols, rng, min_len=min_path_len
        )
        for barrier in candidate_barriers:
            if len(forbidden_edges) >= barrier_target:
                break
            trial = forbidden_edges + [barrier]
            sol = _find_winding_witness_path(
                nodes, edges, start_node, end_node, mandatory_nodes, trial, rows, cols, rng, min_len=min_path_len
            )
            if sol is not None:
                forbidden_edges = trial
                solution_path = sol

        if solution_path is None:
            forbidden_edges = []
            solution_path = solve_witness_trace(nodes, edges, start_node, end_node, mandatory_nodes, [])
        if solution_path is None:
            mandatory_nodes = mandatory_nodes[:2]
            solution_path = solve_witness_trace(nodes, edges, start_node, end_node, mandatory_nodes, [])
        if solution_path is None:
            raise RuntimeError("Unable to generate a valid witness_trace solution path")

        cell_markers = _place_dual_color_cell_markers(
            rows, cols, nodes, solution_path, rng, per_color_target=per_color_target
        )
        gold_cnt = sum(1 for m in cell_markers if m["color"] == "gold")
        cyan_cnt = sum(1 for m in cell_markers if m["color"] == "cyan")

        canonical_answer = json.dumps({"path": solution_path}, separators=(",", ":"))

        riddle_title = f"《{literature['work'].strip('《》')}》· 光轨寻踪"
        riddle_body = (
            f"整座建筑的窗棂与立柱交织成一张立体拓扑回路。请按住底部发光起点一笔画至顶部缺口（不可自交、不可越过红色断口）："
            f"须点亮全部 {len(mandatory_nodes)} 枚鎏金星标，并将 {gold_cnt} 枚金色(阳)与 {cyan_cnt} 枚深青(阴)窗格彻底分隔在不同区域内。"
        )
        hints = [
            f"星标锚定在照片中{cue_desc}上；若同一连通区域内同时包含金、青两色窗格，终点校验将亮红提示违规窗格。",
            "破局技巧：先看相邻的金/青窗格对——你的光轨必须从它们正中间的建筑骨架边穿过，才能把两色切开。",
            f"起始方向参考：从起点 {start_node} 出发后先走向 {solution_path[1]}，再依次串联星标并切分阴阳窗格（参考路径共 {len(solution_path)} 个节点）。",
        ]
        solution_explanation = (
            f"建筑骨架网格共 {rows}×{cols} 个真实对齐节点，起点 {start_node} → 终点 {end_node}，"
            f"叠加 {len(mandatory_nodes)} 枚必经星标、{gold_cnt} 金/{cyan_cnt} 青双色窗格分隔与 {len(forbidden_edges)} 处断边障碍。"
        )

        payload = {
            "type": "witness_trace",
            "image_width": w,
            "image_height": h,
            "rows": rows,
            "cols": cols,
            "nodes": nodes,
            "edges": edges,
            "start_node": start_node,
            "end_node": end_node,
            "mandatory_nodes": mandatory_nodes,
            "forbidden_edges": forbidden_edges,
            "cell_markers": cell_markers,
            "constraint_summary": f"点亮 {len(mandatory_nodes)} 枚星标 · 彻底分隔 {gold_cnt} 金/{cyan_cnt} 青窗格 · 避开 {len(forbidden_edges)} 处断口",
            "solution_length": len(solution_path),
        }
        if not verify_witness_trace(payload, solution_path)["passed"]:
            raise RuntimeError("Generated witness_trace solution failed self-check!")

        return {
            "submode": "witness_trace",
            "answer": canonical_answer,
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "hint": hints[0],
            "hints": hints,
            "solution_steps": [solution_explanation],
            "cipher_payload": payload,
        }


# =====================================================================
# 3. Gorogoa Slices (《画中世界》式实景切片拼字)
# =====================================================================

@dataclass(frozen=True)
class StrokeSlot:
    orientation: str      # "horizontal" | "vertical" | "diag_left" | "diag_right"
    target_x: float       # normalized center x in 1:1 overlap frame [0, 1]
    target_y: float       # normalized center y in 1:1 overlap frame [0, 1]
    stroke_label: str     # post-unlock architectural annotation


# 15 classic architectural Chinese characters, each composed of 3-4 distinct real building stroke slices.
GOROGOA_GLYPH_TEMPLATES: dict[str, tuple[StrokeSlot, ...]] = {
    "门": (
        StrokeSlot("vertical", 0.24, 0.54, "左门柱（竖笔）"),
        StrokeSlot("vertical", 0.76, 0.54, "右门柱（竖笔）"),
        StrokeSlot("horizontal", 0.50, 0.22, "门楣横梁（横笔）"),
    ),
    "山": (
        StrokeSlot("vertical", 0.50, 0.44, "中峰立柱（中竖）"),
        StrokeSlot("vertical", 0.22, 0.62, "左翼矮柱（左竖）"),
        StrokeSlot("vertical", 0.78, 0.62, "右翼矮柱（右竖）"),
        StrokeSlot("horizontal", 0.50, 0.80, "台基横梁（底横）"),
    ),
    "王": (
        StrokeSlot("horizontal", 0.50, 0.22, "顶层檐梁（上横）"),
        StrokeSlot("horizontal", 0.50, 0.50, "腰线窗棂（中横）"),
        StrokeSlot("horizontal", 0.50, 0.78, "基座石阶（下横）"),
        StrokeSlot("vertical", 0.50, 0.50, "中轴立柱（贯竖）"),
    ),
    "工": (
        StrokeSlot("horizontal", 0.50, 0.24, "上檐横梁（上横）"),
        StrokeSlot("vertical", 0.50, 0.50, "中轴支柱（中竖）"),
        StrokeSlot("horizontal", 0.50, 0.76, "底座横石（下横）"),
    ),
    "十": (
        StrokeSlot("horizontal", 0.36, 0.50, "左翼横梁（横笔左段）"),
        StrokeSlot("horizontal", 0.64, 0.50, "右翼横梁（横笔右段）"),
        StrokeSlot("vertical", 0.50, 0.50, "中轴立柱（中竖）"),
    ),
    "中": (
        StrokeSlot("vertical", 0.50, 0.50, "贯顶中柱（中竖）"),
        StrokeSlot("horizontal", 0.50, 0.34, "窗框上梁（口上横）"),
        StrokeSlot("horizontal", 0.50, 0.64, "窗框下槛（口下横）"),
        StrokeSlot("vertical", 0.24, 0.49, "侧框竖棂（口侧竖）"),
    ),
    "日": (
        StrokeSlot("vertical", 0.26, 0.50, "左窗框（左竖）"),
        StrokeSlot("vertical", 0.74, 0.50, "右窗框（右竖）"),
        StrokeSlot("horizontal", 0.50, 0.24, "顶框横梁（上横）"),
        StrokeSlot("horizontal", 0.50, 0.52, "中格横棂（中横）"),
    ),
    "口": (
        StrokeSlot("vertical", 0.24, 0.50, "左立柱（左竖）"),
        StrokeSlot("vertical", 0.76, 0.50, "右立柱（右竖）"),
        StrokeSlot("horizontal", 0.50, 0.24, "顶横梁（上横）"),
        StrokeSlot("horizontal", 0.50, 0.76, "底石槛（下横）"),
    ),
    "人": (
        StrokeSlot("diag_left", 0.38, 0.50, "左斜坡屋脊（长撇）"),
        StrokeSlot("diag_right", 0.62, 0.56, "右斜扶梯（右捺）"),
        StrokeSlot("diag_left", 0.48, 0.32, "屋顶交汇脊（顶撇）"),
    ),
    "八": (
        StrokeSlot("diag_left", 0.30, 0.52, "左斜翼檐（左撇）"),
        StrokeSlot("diag_right", 0.70, 0.52, "右斜翼檐（右捺）"),
        StrokeSlot("diag_left", 0.34, 0.44, "斜撑肋线（辅撇）"),
    ),
    "合": (
        StrokeSlot("diag_left", 0.34, 0.32, "左坡屋顶（人字撇）"),
        StrokeSlot("diag_right", 0.66, 0.32, "右坡屋顶（人字捺）"),
        StrokeSlot("horizontal", 0.50, 0.52, "檐下横梁（中横）"),
        StrokeSlot("horizontal", 0.50, 0.76, "基座门槛（底横）"),
    ),
    "干": (
        StrokeSlot("horizontal", 0.50, 0.24, "上檐短横（上横）"),
        StrokeSlot("horizontal", 0.50, 0.48, "长梁横贯（中横）"),
        StrokeSlot("vertical", 0.50, 0.54, "中轴立柱（中竖）"),
    ),
    "川": (
        StrokeSlot("vertical", 0.24, 0.52, "左列廊柱（左竖）"),
        StrokeSlot("vertical", 0.50, 0.50, "中列廊柱（中竖）"),
        StrokeSlot("vertical", 0.76, 0.48, "右列廊柱（右竖）"),
    ),
    "田": (
        StrokeSlot("vertical", 0.24, 0.50, "外框左柱（外竖）"),
        StrokeSlot("vertical", 0.50, 0.50, "田字中柱（中竖）"),
        StrokeSlot("horizontal", 0.50, 0.50, "田字中梁（中横）"),
        StrokeSlot("horizontal", 0.50, 0.24, "外框顶梁（上横）"),
    ),
    "土": (
        StrokeSlot("vertical", 0.50, 0.44, "中轴立柱（中竖）"),
        StrokeSlot("horizontal", 0.50, 0.46, "中腰短梁（短横）"),
        StrokeSlot("horizontal", 0.50, 0.76, "阔基横台（长横）"),
    ),
}


def _line_orientation(x1: float, y1: float, x2: float, y2: float) -> tuple[str, float]:
    """Return (orientation_bucket, angle_deg in [0, 180))."""
    ang = degrees(atan2(y2 - y1, x2 - x1)) % 180.0
    if min(ang, 180.0 - ang) <= 18.0:
        return "horizontal", ang
    if abs(ang - 90.0) <= 18.0:
        return "vertical", ang
    if 18.0 < ang < 72.0:
        return "diag_right", ang
    return "diag_left", ang


def _target_angle_for_orientation(orient: str) -> float:
    return {
        "horizontal": 0.0,
        "vertical": 90.0,
        "diag_right": 45.0,
        "diag_left": 135.0,
    }[orient]


def _pick_gorogoa_char(
    analysis: dict[str, Any],
    secret: str | None,
    rng: random.Random,
) -> str:
    if secret and len(secret.strip()) == 1 and secret.strip() in GOROGOA_GLYPH_TEMPLATES:
        return secret.strip()
    glyphs = analysis.get("glyph_match") or (analysis.get("metrics") or {}).get("glyph_match") or []
    for g in glyphs:
        ch = str(g.get("char", ""))
        if ch in GOROGOA_GLYPH_TEMPLATES:
            return ch
    mode = str(analysis.get("mode", "grid"))
    mode_defaults = {
        "grid": ["田", "日", "王", "口", "中"],
        "symmetry": ["门", "山", "中", "合", "王"],
        "perspective": ["合", "人", "八", "门", "川"],
        "circle": ["口", "中", "日", "土", "工"],
    }
    pool = mode_defaults.get(mode, list(GOROGOA_GLYPH_TEMPLATES.keys()))
    return rng.choice(pool)


def _crop_architectural_slice(
    image_bgr: np.ndarray,
    cx: float,
    cy: float,
    crop_size: int,
    rotate_deg: float,
    target_orient: str,
    out_size: int = 220,
) -> np.ndarray:
    """Crop a square real architectural patch centered at (cx, cy), optionally rotated to align stroke."""
    h, w = image_bgr.shape[:2]
    # Rotate around (cx, cy) so real masonry/brick texture stays sharp without black corners
    pad = int(crop_size * 0.8)
    padded = cv2.copyMakeBorder(image_bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    pcx, pcy = cx + pad, cy + pad
    if abs(rotate_deg) > 1.0:
        mat = cv2.getRotationMatrix2D((pcx, pcy), rotate_deg, 1.0)
        rotated = cv2.warpAffine(
            padded,
            mat,
            (padded.shape[1], padded.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    else:
        rotated = padded

    half = crop_size // 2
    x0 = int(np.clip(round(pcx - half), 0, rotated.shape[1] - crop_size))
    y0 = int(np.clip(round(pcy - half), 0, rotated.shape[0] - crop_size))
    patch = rotated[y0:y0 + crop_size, x0:x0 + crop_size]
    if patch.shape[0] != out_size or patch.shape[1] != out_size:
        patch = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_AREA)

    # Subtle architectural edge boost + delicate warm gold highlight along the real structure
    # so stacking 3-4 slices with screen/lighten blend makes the hidden Hanzi pop unmistakably.
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.8), 45, 130)
    edge_glow = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (5, 5), 1.2)

    out = patch.astype(np.float32) * 0.86
    # Tint real architectural edges with subtle warm gold (BGR: 110, 198, 240)
    out[:, :, 0] = np.clip(out[:, :, 0] + edge_glow * 48.0, 0, 255)
    out[:, :, 1] = np.clip(out[:, :, 1] + edge_glow * 92.0, 0, 255)
    out[:, :, 2] = np.clip(out[:, :, 2] + edge_glow * 118.0, 0, 255)

    # Also draw a very delicate architectural structural cue line matching the extracted stroke direction
    mid = out_size // 2
    span = int(out_size * 0.36)
    if target_orient == "horizontal":
        p1, p2 = (mid - span, mid), (mid + span, mid)
    elif target_orient == "vertical":
        p1, p2 = (mid, mid - span), (mid, mid + span)
    elif target_orient == "diag_right":
        d = int(span * 0.72)
        p1, p2 = (mid - d, mid - d), (mid + d, mid + d)
    else:
        d = int(span * 0.72)
        p1, p2 = (mid + d, mid - d), (mid - d, mid + d)

    guide = np.zeros_like(out)
    cv2.line(guide, p1, p2, (115, 208, 248), 4, cv2.LINE_AA)
    guide = cv2.GaussianBlur(guide, (9, 9), 2.2)
    out = np.clip(out + guide * 0.35, 0, 255)
    return out.astype(np.uint8)


def _resolve_slices_dir(analysis: dict[str, Any]) -> Path:
    custom = analysis.get("_slices_dir")
    if custom:
        d = Path(str(custom))
        d.mkdir(parents=True, exist_ok=True)
        return d
    stem = Path(str((analysis.get("image") or {}).get("filename") or "scene")).stem
    d = Path("outputs/puzzles/slices") / stem
    d.mkdir(parents=True, exist_ok=True)
    return d


GOROGOA_POETIC_DEDUCTION: dict[str, tuple[str, str]] = {
    "门": ("待一道人影侧身跨入其间", "闪"),
    "山": ("待一块巨石倚于峰麓之下", "岩"),
    "王": ("待一点晨露坠于阶前右隅", "玉"),
    "工": ("待一泓清水流经其左畔", "江"),
    "十": ("待一轮白日升于其上端", "早"),
    "中": ("待一颗赤心沉于其正下", "忠"),
    "日": ("待一轮明月与之并肩而立", "明"),
    "口": ("待十载光阴屹立于其上", "古"),
    "人": ("待另一道身影并肩随行", "从"),
    "八": ("待一柄刻刀悬于其下端", "分"),
    "合": ("待一双巧手承托于其下", "拿"),
    "干": ("待一泓清波荡漾于左侧", "汗"),
    "川": ("待一页书卷伴于其右畔", "顺"),
    "田": ("待一分气力耕作于其下", "男"),
    "土": ("待一寸光阴守护于其下", "寺"),
}


class GorogoaSlicesCipher(CipherPlugin):
    name = "gorogoa_slices"
    mode = "photo_native"
    display_name = "实景切片拼字（画中世界）"
    badge_en = "GOROGOA SLICES"
    description = "从照片不同部位裁切 3~4 张真实建筑笔画特写切片，旋转并拖入叠影画框重塑一座隐藏汉字。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        image_bgr = _load_image_from_analysis(analysis)
        w, h = _image_dims(analysis, image_bgr)
        if image_bgr is None:
            # Synthesize subtle masonry gradient image if no source image was passed
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            base = np.zeros((h, w, 3), dtype=np.uint8)
            base[:, :, 0] = np.clip(45 + 35 * np.sin(xx / 28.0), 0, 255).astype(np.uint8)
            base[:, :, 1] = np.clip(55 + 35 * np.cos(yy / 28.0), 0, 255).astype(np.uint8)
            base[:, :, 2] = np.clip(68 + 30 * np.sin((xx + yy) / 40.0), 0, 255).astype(np.uint8)
            image_bgr = base

        lines = _extract_valid_lines(analysis, image_bgr, w, h)
        target_char = _pick_gorogoa_char(analysis, secret, rng)
        slots = GOROGOA_GLYPH_TEMPLATES[target_char]

        # Bucket real architectural lines by orientation, sorted by length descending.
        buckets: dict[str, list[tuple[float, float, float, float, float, float]]] = {
            "horizontal": [],
            "vertical": [],
            "diag_left": [],
            "diag_right": [],
        }
        all_scored: list[tuple[float, float, float, float, float, float]] = []
        for x1, y1, x2, y2 in lines:
            length = hypot(x2 - x1, y2 - y1)
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            # Keep away from extreme 6% borders so square crops are rich
            if not (0.06 * w <= cx <= 0.94 * w and 0.08 * h <= cy <= 0.94 * h):
                continue
            orient, ang = _line_orientation(x1, y1, x2, y2)
            rec = (length, cx, cy, ang, x1, y1)
            buckets[orient].append(rec)
            all_scored.append(rec)

        for key in buckets:
            buckets[key].sort(key=lambda r: -r[0])
        all_scored.sort(key=lambda r: -r[0])

        slices_dir = _resolve_slices_dir(analysis)
        stem = Path(str((analysis.get("image") or {}).get("filename") or "scene")).stem
        crop_px = max(96, min(260, int(min(w, h) * 0.24)))
        used_centers: list[tuple[float, float]] = []
        min_sep = min(w, h) * 0.14

        slice_records: list[dict[str, Any]] = []
        init_rotations = [rng.choice((0, 90, 180, 270)) for _ in slots]
        # Guarantee at least 2 slices require rotation
        if sum(1 for r in init_rotations if r != 0) < 2:
            init_rotations[0] = 90
            if len(init_rotations) > 1:
                init_rotations[1] = 270

        for idx, slot in enumerate(slots):
            chosen = None
            rotated_fallback = False
            for rec in buckets[slot.orientation]:
                _, cx, cy, ang, _, _ = rec
                if all(hypot(cx - ux, cy - uy) >= min_sep for ux, uy in used_centers):
                    chosen = rec
                    break
            if chosen is None and buckets[slot.orientation]:
                chosen = buckets[slot.orientation][min(idx, len(buckets[slot.orientation]) - 1)]
            if chosen is None and all_scored:
                for rec in all_scored:
                    _, cx, cy, ang, _, _ = rec
                    if all(hypot(cx - ux, cy - uy) >= min_sep for ux, uy in used_centers):
                        chosen = rec
                        rotated_fallback = True
                        break
                if chosen is None:
                    chosen = all_scored[min(idx, len(all_scored) - 1)]
                    rotated_fallback = True

            if chosen is not None:
                _, cx, cy, ang, _, _ = chosen
            else:
                cx = w * (0.28 + 0.18 * idx)
                cy = h * (0.35 + 0.12 * (idx % 2))
                ang = _target_angle_for_orientation(slot.orientation)

            used_centers.append((cx, cy))
            target_ang = _target_angle_for_orientation(slot.orientation)
            # OpenCV getRotationMatrix2D uses positive CCW; image y points down so angle_delta aligns stroke
            align_rot = ang - target_ang
            if not rotated_fallback and abs(align_rot) <= 18.0:
                align_rot = 0.0

            patch = _crop_architectural_slice(
                image_bgr,
                cx,
                cy,
                crop_px,
                align_rot,
                slot.orientation,
                out_size=220,
            )
            slice_file = slices_dir / f"{stem}_gorogoa_slice_{idx + 1}.png"
            ok, buf = cv2.imencode(".png", patch)
            if ok:
                slice_file.write_bytes(buf.tobytes())

            slice_records.append({
                "id": f"slice_{idx + 1}",
                "index": idx + 1,
                "orientation": slot.orientation,
                "stroke_label": slot.stroke_label,
                "target_x": round(slot.target_x, 3),
                "target_y": round(slot.target_y, 3),
                "target_rot": 0,
                "init_rot": init_rotations[idx],
                "source_norm": [round(cx / w, 4), round(cy / h, 4)],
                "rotated_from_photo": rotated_fallback,
                "file_path": str(slice_file),
            })

        # Crop 1 real architectural distractor slice from a non-overlapping texture patch of the same building
        dist_cx, dist_cy = w * 0.5, h * 0.5
        best_dist_sep = -1.0
        for gx in (0.18, 0.35, 0.52, 0.68, 0.82):
            for gy in (0.20, 0.40, 0.62, 0.80):
                px, py = w * gx, h * gy
                sep = min((hypot(px - ux, py - uy) for ux, uy in used_centers), default=999.0)
                if sep > best_dist_sep:
                    best_dist_sep = sep
                    dist_cx, dist_cy = px, py

        dist_rot = rng.choice((15.0, -18.0, 32.0, -28.0))
        dist_patch = _crop_architectural_slice(
            image_bgr,
            dist_cx,
            dist_cy,
            crop_px,
            dist_rot,
            "horizontal",
            out_size=220,
        )
        dist_file = slices_dir / f"{stem}_gorogoa_slice_{len(slice_records) + 1}.png"
        ok, buf = cv2.imencode(".png", dist_patch)
        if ok:
            dist_file.write_bytes(buf.tobytes())

        slice_records.append({
            "id": f"slice_{len(slice_records) + 1}",
            "index": len(slice_records) + 1,
            "orientation": "distractor",
            "stroke_label": "同楼干扰纹理切片",
            "is_distractor": True,
            "target_x": 0.5,
            "target_y": 0.5,
            "target_rot": 0,
            "init_rot": rng.choice((0, 90, 180, 270)),
            "source_norm": [round(dist_cx / w, 4), round(dist_cy / h, 4)],
            "rotated_from_photo": False,
            "file_path": str(dist_file),
        })

        # Shuffle display order in tray so distractor and stroke order are completely hidden
        tray_order = list(range(len(slice_records)))
        rng.shuffle(tray_order)
        for tray_pos, rec_idx in enumerate(tray_order):
            slice_records[rec_idx]["tray_order"] = tray_pos

        # Poetic secondary deduction (防蒙二次推演): unless explicit single base char was forced via --secret
        use_poetic_deduction = not (secret and len(secret.strip()) == 1 and secret.strip() in GOROGOA_GLYPH_TEMPLATES)
        poetic_clue, final_answer = (
            GOROGOA_POETIC_DEDUCTION.get(target_char, ("", target_char))
            if use_poetic_deduction
            else ("", target_char)
        )
        real_count = len(slots)
        total_count = len(slice_records)

        riddle_title = f"《{literature['work'].strip('《》')}》· 实景叠字"
        if poetic_clue:
            riddle_body = (
                f"下方 {total_count} 枚建筑特写切片中藏着 1 枚多余干扰片：请选出真正构成字形的 {real_count} 枚，"
                f"在叠影画框中手动旋转拼出建筑本字，随后依诗意二次推演——「{poetic_clue}」，填入最终合成的单字密印。"
            )
        else:
            riddle_body = (
                f"下方 {total_count} 枚建筑特写切片中藏着 1 枚多余干扰片：请选出真正构成字形的 {real_count} 枚，"
                f"在叠影画框中手动旋转并重叠拼接，辨认出那枚单字并填入破译框。"
            )

        orient_cn = {
            "horizontal": "横",
            "vertical": "竖",
            "diag_left": "撇",
            "diag_right": "捺",
        }
        orient_counts: dict[str, int] = {}
        for s in slots:
            lbl = orient_cn[s.orientation]
            orient_counts[lbl] = orient_counts.get(lbl, 0) + 1
        stroke_summary = "、".join(f"{cnt} 笔{k}" for k, cnt in orient_counts.items())

        hints = [
            f"共有 {total_count} 枚切片，但其中 1 枚是同栋建筑的纯纹理干扰片；开启「滤色 / 变亮」叠影后，把线条杂乱、难以与其他主梁拼成笔画的那枚移出画框。",
            f"真正构成的建筑本字由 {real_count} 组主笔画组成：{stroke_summary}。",
            (
                f"二次推演提示：先用 {real_count} 枚主切片拼出建筑本字（{stroke_summary}），再结合偏旁诗句「{poetic_clue}」合成一个常用简体单字即可破译。"
                if poetic_clue
                else f"将 {real_count} 枚主笔画切片（{stroke_summary}）旋转对齐叠合，即可看清最终单字。"
            ),
        ]
        solution_explanation = (
            f"剔除 1 枚同楼干扰切片后，其余 {real_count} 张真实建筑结构切片（"
            + "、".join(s["stroke_label"] for s in slice_records if not s.get("is_distractor"))
            + f"）叠合构成建筑本字「{target_char}」"
            + (f"，再结合诗句「{poetic_clue}」推演出最终单字「{final_answer}」。" if poetic_clue else "。")
        )

        return {
            "submode": "gorogoa_slices",
            "answer": final_answer,
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "hint": hints[0],
            "hints": hints,
            "solution_steps": [solution_explanation],
            "cipher_payload": {
                "type": "gorogoa_slices",
                "slice_count": total_count,
                "real_slice_count": real_count,
                "distractor_count": 1,
                "has_distractor": True,
                "poetic_clue": poetic_clue,
                "slices": slice_records,
                "answer_format": "single_hanzi",
            },
        }


def verify_gorogoa_slices(
    expected_answer: str,
    submission: str | dict[str, Any],
) -> dict[str, Any]:
    if isinstance(submission, dict):
        raw = str(submission.get("answer") or "")
    else:
        raw = str(submission or "")
    passed = normalize_answer(raw) == normalize_answer(expected_answer)
    return {
        "passed": passed,
        "message": (
            f"建筑切片叠影解锁成功！隐藏汉字正是「{expected_answer}」。"
            if passed
            else "字形尚未吻合，请再调整叠影画框中的切片角度与位置。"
        ),
    }


PHOTO_NATIVE_CIPHERS: tuple[CipherPlugin, ...] = (
    TracingOverlayCipher(),
    WitnessTraceCipher(),
    GorogoaSlicesCipher(),
)
