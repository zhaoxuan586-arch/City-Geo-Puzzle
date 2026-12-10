"""Multi-feature architectural geometry fusion extractor.

Extracts 5 independent real-photo geometric dimensions from a single architectural
photograph AND computes exact normalized visual anchor coordinates so the puzzle card
can render an unambiguous architectural survey overlay directly onto the photo:
  1. Grid rhythm (rows/cols clamped to human-countable 2..5 + facade survey bbox)
  2. Symmetry profile (score, normalized axis_x, left/right break side + exact break point)
  3. Perspective & depth (vanishing-point 9-grid zone away from borders, 8-compass, 2..4 depth markers)
  4. Circle / inclination (dominant facade line angle -> 4 elements / 1..12 clock hour)
  5. Architectural glyph silhouette (unambiguous Hanzi char, stroke count + highlighted real wireframe segments)
"""
from __future__ import annotations

from math import atan2, degrees, hypot
from typing import Any

import cv2
import numpy as np

from src.geometry_analyzers import (
    analyze_circle_angle,
    analyze_grid,
    analyze_perspective,
    analyze_symmetry,
)
from src.glyph_matcher import match_chinese_glyph
from src.vision_models import detect_opencv_lines

VP_ZONE_LABELS = {
    1: "左上", 2: "中上", 3: "右上",
    4: "左中", 5: "正中", 6: "右中",
    7: "左下", 8: "中下", 9: "右下",
}

COMPASS_8 = ("正北 N", "东北 NE", "正东 E", "东南 SE", "正南 S", "西南 SW", "正西 W", "西北 NW")
ELEMENTS_4 = (
    {"id": "fire", "symbol": "🜂", "zh": "火", "rot": 0},
    {"id": "air", "symbol": "🜁", "zh": "风", "rot": 90},
    {"id": "water", "symbol": "🜄", "zh": "水", "rot": 180},
    {"id": "earth", "symbol": "🜃", "zh": "土", "rot": 270},
)

# Complete standard Chinese stroke counts for all 67 architectural glyph catalog characters
GLYPH_STROKE_COUNTS: dict[str, int] = {
    "十": 2, "丁": 2, "人": 2, "入": 2, "八": 2, "又": 2, "厂": 2,
    "门": 3, "山": 3, "工": 3, "干": 3, "川": 3, "土": 3, "口": 3, "大": 3, "个": 3, "广": 3, "上": 3, "下": 3,
    "井": 4, "日": 4, "中": 4, "王": 4, "丰": 4, "止": 4, "木": 4, "水": 4, "从": 4, "双": 4, "天": 4, "夫": 4,
    "田": 5, "目": 5, "用": 5, "申": 5, "电": 5, "白": 5, "凸": 5, "凹": 5, "立": 5, "正": 5, "旦": 5, "由": 5, "甲": 5, "古": 5, "矢": 5, "禾": 5,
    "亚": 6, "回": 6, "网": 6, "曲": 6, "百": 6, "吕": 6, "圭": 6, "团": 6, "早": 6, "米": 6, "交": 6, "合": 6, "众": 6,
    "串": 7, "围": 7, "非": 8, "林": 8, "品": 9, "圆": 10, "森": 12,
}


def _compress_countable_grid(val: int, lo: int = 2, hi: int = 5) -> int:
    """Map raw CV grid count into a clean, unmistakably human-countable 2..5 range."""
    v = int(val)
    if v <= 0:
        return 3
    while v > hi:
        v = max(lo, (v + 1) // 2)
    return max(lo, min(hi, v))


def _estimate_break_side_and_point(
    image_bgr: np.ndarray,
    axis_x_norm: float,
) -> tuple[str, float, list[float]]:
    """Compare left vs right local structural asymmetry energy around axis_x and locate peak break point."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    y0, y1 = int(h * 0.16), int(h * 0.88)
    roi = gray[y0:y1, :]
    rh, rw = roi.shape[:2]
    ax = max(int(rw * 0.25), min(int(rw * 0.75), int(round(axis_x_norm * rw))))
    half = min(ax, rw - ax)
    if half < 16:
        return "right", 0.50, [min(0.84, axis_x_norm + 0.22), 0.48]

    left_patch = roi[:, ax - half : ax].astype(np.float32)
    right_patch = roi[:, ax : ax + half][:, ::-1].astype(np.float32)
    diff = np.abs(left_patch - right_patch)

    sobel_l = np.abs(cv2.Sobel(left_patch, cv2.CV_32F, 1, 1, ksize=3))
    sobel_r = np.abs(cv2.Sobel(right_patch, cv2.CV_32F, 1, 1, ksize=3))
    mask = diff > np.percentile(diff, 70)
    l_map = sobel_l * mask
    r_map = sobel_r * mask
    l_energy = float(np.mean(l_map))
    r_energy = float(np.mean(r_map))

    if l_energy >= r_energy:
        ratio = round(l_energy / max(1e-5, l_energy + r_energy), 3)
        smooth = cv2.GaussianBlur(l_map, (15, 15), 0)
        py, px = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
        bx = max(0.08, min(axis_x_norm - 0.08, (ax - half + int(px)) / max(1, w)))
        by = max(0.18, min(0.84, (y0 + int(py)) / max(1, h)))
        return "left", ratio, [round(bx, 4), round(by, 4)]

    ratio = round(r_energy / max(1e-5, l_energy + r_energy), 3)
    smooth = cv2.GaussianBlur(r_map, (15, 15), 0)
    py, px = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    # right_patch was horizontally flipped, so unflip px
    orig_px = ax + (half - 1 - int(px))
    bx = max(axis_x_norm + 0.08, min(0.92, orig_px / max(1, w)))
    by = max(0.18, min(0.84, (y0 + int(py)) / max(1, h)))
    return "right", ratio, [round(bx, 4), round(by, 4)]


def _snap_away_from_thirds(v: float) -> float:
    """Keep vanishing point visibly inside its 3x3 cell so it never sits ambiguously on 1/3 or 2/3 border."""
    v = max(0.10, min(0.90, float(v)))
    for border in (1.0 / 3.0, 2.0 / 3.0):
        if abs(v - border) < 0.045:
            v = border - 0.055 if v < border else border + 0.055
    return round(v, 4)


def _vp_to_zone_and_compass(vx_norm: float, vy_norm: float) -> tuple[int, str, int, list[float]]:
    """Map normalized vanishing point (0..1, 0..1) to unambiguous 9-grid zone (1..9) and 8-compass (0..7)."""
    vx = _snap_away_from_thirds(vx_norm)
    vy = _snap_away_from_thirds(vy_norm)
    col_idx = 0 if vx < (1.0 / 3.0) else (2 if vx > (2.0 / 3.0) else 1)
    row_idx = 0 if vy < (1.0 / 3.0) else (2 if vy > (2.0 / 3.0) else 1)
    zone = row_idx * 3 + col_idx + 1
    dx = vx - 0.5
    dy = vy - 0.5
    if hypot(dx, dy) < 0.06:
        compass_idx = 0
    else:
        ang = (degrees(atan2(dy, dx)) + 90.0) % 360.0
        compass_idx = int((ang + 22.5) // 45.0) % 8
    return zone, VP_ZONE_LABELS[zone], compass_idx, [vx, vy]


def _dominant_architectural_angle(
    lines: list[list[float]] | list[tuple[float, float, float, float]],
    w: int,
    h: int,
) -> float:
    """Compute weighted dominant architectural inclination angle in [0, 180) degrees, snapped away from 45° boundaries."""
    if not lines:
        return 22.5
    bins = np.zeros(36, dtype=np.float64)
    for seg in lines:
        if len(seg) < 4:
            continue
        x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
        length = hypot(x2 - x1, y2 - y1)
        if length < 0.04 * min(w, h):
            continue
        ang = degrees(atan2(y2 - y1, x2 - x1)) % 180.0
        b = int(ang // 5.0) % 36
        bins[b] += length
    best_bin = int(np.argmax(bins))
    ang = best_bin * 5.0 + 2.5
    # Snap slightly away from 45° quadrant borders so element sector is visually unmistakable
    for border in (45.0, 90.0, 135.0):
        if abs(ang - border) < 6.0:
            ang = border - 8.0 if ang < border else border + 8.0
    return round(ang % 180.0, 1)


def _extract_top_skeleton_segments(
    lines: list[Any],
    w: int,
    h: int,
    *,
    max_segments: int = 10,
) -> list[list[float]]:
    """Return top longest normalized architectural wireframe segments for visual highlighting."""
    scored: list[tuple[float, list[float]]] = []
    for seg in lines or []:
        if len(seg) < 4:
            continue
        x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
        length = hypot(x2 - x1, y2 - y1)
        if length < 0.07 * min(w, h):
            continue
        scored.append((
            length,
            [
                round(max(0.0, min(1.0, x1 / max(1, w))), 4),
                round(max(0.0, min(1.0, y1 / max(1, h))), 4),
                round(max(0.0, min(1.0, x2 / max(1, w))), 4),
                round(max(0.0, min(1.0, y2 / max(1, h))), 4),
            ],
        ))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [s[1] for s in scored[:max_segments]]


def _estimate_facade_bbox_norm(lines: list[Any], w: int, h: int) -> list[float]:
    """Compute a clean normalized bounding box [x0, y0, x1, y1] covering the primary architectural facade."""
    xs: list[float] = []
    ys: list[float] = []
    for seg in lines or []:
        if len(seg) < 4:
            continue
        x1, y1, x2, y2 = float(seg[0]) / max(1, w), float(seg[1]) / max(1, h), float(seg[2]) / max(1, w), float(seg[3]) / max(1, h)
        if hypot(x2 - x1, y2 - y1) >= 0.05:
            xs.extend([x1, x2])
            ys.extend([y1, y2])
    if len(xs) >= 8:
        x0 = max(0.10, min(0.32, float(np.percentile(xs, 15))))
        x1 = max(x0 + 0.36, min(0.90, float(np.percentile(xs, 85))))
        y0 = max(0.14, min(0.34, float(np.percentile(ys, 15))))
        y1 = max(y0 + 0.34, min(0.86, float(np.percentile(ys, 85))))
        return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
    return [0.18, 0.20, 0.82, 0.80]


def _build_depth_markers(depth_layers: int, vp_norm: list[float]) -> list[list[float]]:
    """Generate `depth_layers` visually distinct near-to-far depth survey markers leading toward vp_norm."""
    vx, vy = float(vp_norm[0]), float(vp_norm[1])
    sx = 0.22 if vx >= 0.5 else 0.78
    sy = 0.84
    markers: list[list[float]] = []
    for i in range(depth_layers):
        t = (i + 0.5) / max(1, depth_layers)
        mx = round(sx + (vx - sx) * t * 0.78, 4)
        my = round(sy + (vy - sy) * t * 0.78, 4)
        markers.append([mx, my])
    return markers


def extract_multifeature_profile(
    image_bgr: np.ndarray | None,
    *,
    analysis: dict[str, Any] | None = None,
    wireframe_lines: list[Any] | None = None,
    glyph_match: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract all 5 geometric dimensions + unambiguous visual survey anchors from a single photo."""
    base_metrics = dict((analysis or {}).get("metrics") or {})
    if image_bgr is None:
        rows = _compress_countable_grid(int(base_metrics.get("rows", 3) or 3))
        cols = _compress_countable_grid(int(base_metrics.get("cols", 4) or 4))
        axis_x = float(base_metrics.get("symmetry_axis_x", 0.50) or 0.50)
        break_side = "left" if axis_x < 0.50 else "right"
        break_pt = [round(axis_x - 0.22, 4), 0.48] if break_side == "left" else [round(axis_x + 0.22, 4), 0.48]
        vp_zone = max(1, min(9, int(base_metrics.get("vp_zone", 5) or 5)))
        vr, vc = divmod(vp_zone - 1, 3)
        vp_norm = [round((vc + 0.5) / 3.0, 4), round((vr + 0.5) / 3.0, 4)]
        spoke_count = max(4, min(12, int(base_metrics.get("spoke_count", 8) or 8)))
        dom_angle = float(base_metrics.get("pointer_angle_deg", 22.5) or 22.5) % 180.0
        top_char = str((glyph_match[0]["char"] if glyph_match else "门"))
        elem = ELEMENTS_4[int(dom_angle // 45.0) % 4]
        depth_layers = 3
        return {
            "grid": {
                "rows": rows,
                "cols": cols,
                "reliable": False,
                "bbox_norm": [0.18, 0.20, 0.82, 0.80],
            },
            "symmetry": {
                "score": float(base_metrics.get("symmetry_score", 0.72) or 0.72),
                "axis_x": round(axis_x, 4),
                "break_side": break_side,
                "break_pt_norm": break_pt,
                "yin_yang": "阴（左翼破缺 ☽）" if break_side == "left" else "阳（右翼破缺 ☉）",
            },
            "perspective": {
                "vp_norm": vp_norm,
                "vp_zone": vp_zone,
                "vp_zone_label": VP_ZONE_LABELS.get(vp_zone, "正中"),
                "compass_idx": (vp_zone - 1) % 8,
                "compass_label": COMPASS_8[(vp_zone - 1) % 8],
                "depth_layers": depth_layers,
                "depth_markers_norm": _build_depth_markers(depth_layers, vp_norm),
            },
            "circle_angle": {
                "spoke_count": spoke_count,
                "dominant_angle_deg": round(dom_angle, 1),
                "clock_hour": max(1, min(12, ((spoke_count - 1) % 12) + 1)),
                "element": elem,
            },
            "glyph": {
                "char": top_char,
                "stroke_count": GLYPH_STROKE_COUNTS.get(top_char, 4),
                "score": float(glyph_match[0].get("score", 0.55)) if glyph_match else 0.50,
                "skeleton_segments_norm": [],
            },
        }

    h, w = image_bgr.shape[:2]
    lines = list(wireframe_lines) if wireframe_lines else detect_opencv_lines(image_bgr)

    # 1) Grid dimension — reuse primary analysis metrics first, then call real analyzer with valid signature
    raw_rows, raw_cols, grid_rel = 3, 4, False
    grid_source = "preset_fallback"
    if base_metrics.get("rows") and base_metrics.get("cols"):
        raw_rows = int(base_metrics["rows"])
        raw_cols = int(base_metrics["cols"])
        grid_rel = bool(base_metrics.get("reliable", True))
        grid_source = "photo_detected" if grid_rel else "preset_fallback"
    else:
        try:
            g_res = analyze_grid(image_bgr, None, lines)
            gm = g_res.get("metrics") or {}
            if gm.get("rows") and gm.get("cols"):
                raw_rows = int(gm["rows"])
                raw_cols = int(gm["cols"])
                grid_rel = bool(gm.get("reliable", False))
                grid_source = "photo_detected" if grid_rel else "preset_fallback"
        except Exception:
            pass
    grid_rows = _compress_countable_grid(raw_rows, 2, 5)
    grid_cols = _compress_countable_grid(raw_cols, 2, 5)
    bbox_norm = _estimate_facade_bbox_norm(lines, w, h)

    from src.ciphers.mastermind_ciphers import (
        compute_depth_strata_features,
        estimate_symmetry_axis_x,
    )

    # 2) Symmetry dimension + exact break location (reuse primary metrics or compute OpenCV mirror score)
    sym_score = 0.72
    sym_rel = False
    sym_source = "preset_fallback"
    axis_x = base_metrics.get("symmetry_axis_x")
    if axis_x is None:
        axis_x = estimate_symmetry_axis_x(image_bgr)
    if axis_x is None:
        axis_x = 0.50
    else:
        sym_source = "photo_detected"
    if base_metrics.get("symmetry_score") is not None:
        sym_score = float(base_metrics["symmetry_score"])
        sym_rel = bool(base_metrics.get("reliable", sym_score >= 0.6))
        sym_source = "photo_detected"
    else:
        try:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
            ax_px = max(16, min(112, int(round(float(axis_x) * 128))))
            half = min(ax_px, 128 - ax_px)
            if half >= 16:
                left = small[:, ax_px - half : ax_px]
                right = np.fliplr(small[:, ax_px : ax_px + half])
                diff = float(np.mean(np.abs(left - right)) / 255.0)
                sym_score = max(0.0, min(1.0, 1.0 - diff * 1.6))
                sym_rel = sym_score >= 0.58
                sym_source = "photo_detected"
        except Exception:
            pass
    break_side, break_ratio, break_pt_norm = _estimate_break_side_and_point(image_bgr, float(axis_x))

    # 3) Perspective & depth strata dimension — reuse primary VP or call analyze_perspective(image_bgr, lines)
    vx_raw, vy_raw = 0.50, 0.44
    vp_rel = False
    vp_source = "preset_fallback"
    vp_candidate = base_metrics.get("vanishing_point")
    if isinstance(vp_candidate, (list, tuple)) and len(vp_candidate) >= 2 and bool(base_metrics.get("reliable", True)):
        vx_val, vy_val = float(vp_candidate[0]), float(vp_candidate[1])
        # Support both pixel coordinates and already-normalized [0..1] coordinates
        vx_raw = vx_val if 0.0 <= vx_val <= 1.0 and 0.0 <= vy_val <= 1.0 else vx_val / max(1, w)
        vy_raw = vy_val if 0.0 <= vx_val <= 1.0 and 0.0 <= vy_val <= 1.0 else vy_val / max(1, h)
        vx_raw = max(0.01, min(0.99, vx_raw))
        vy_raw = max(0.01, min(0.99, vy_raw))
        vp_rel = True
        vp_source = "photo_detected"
    else:
        try:
            p_res = analyze_perspective(image_bgr, lines)
            pm = p_res.get("metrics") or {}
            vp = pm.get("vanishing_point")
            if isinstance(vp, (list, tuple)) and len(vp) >= 2:
                vx_raw = max(0.01, min(0.99, float(vp[0]) / max(1, w)))
                vy_raw = max(0.01, min(0.99, float(vp[1]) / max(1, h)))
                vp_rel = bool(pm.get("reliable", False))
                vp_source = "photo_detected" if vp_rel else "preset_fallback"
        except Exception:
            pass
    vp_zone, vp_zone_label, compass_idx, vp_norm = _vp_to_zone_and_compass(vx_raw, vy_raw)

    depth_layers = 3
    try:
        ds = compute_depth_strata_features(image_bgr, depth_map=None)
        if isinstance(ds, dict):
            depth_layers = max(2, min(4, int(ds.get("strata_count", 3) or 3)))
    except Exception:
        pass
    depth_markers_norm = _build_depth_markers(depth_layers, vp_norm)

    # 4) Circle / dominant angle dimension — call analyze_circle_angle(image_bgr, lines) and read angle_deg
    spoke_count = 0
    dom_angle = _dominant_architectural_angle(lines, w, h)
    circle_rel = False
    circle_source = "preset_fallback"
    circle_mode = "line_fallback"
    if base_metrics.get("spoke_count") or base_metrics.get("angle_deg") is not None:
        if base_metrics.get("spoke_count"):
            spoke_count = int(base_metrics["spoke_count"])
            circle_mode = "spokes"
        if base_metrics.get("angle_deg") is not None:
            dom_angle = float(base_metrics["angle_deg"]) % 180.0
            circle_mode = "pointer"
        elif base_metrics.get("pointer_angle_deg") is not None:
            dom_angle = float(base_metrics["pointer_angle_deg"]) % 180.0
            circle_mode = "pointer"
        circle_rel = bool(base_metrics.get("reliable", True))
        circle_source = "photo_detected" if circle_rel else "preset_fallback"
    else:
        try:
            c_res = analyze_circle_angle(image_bgr, lines)
            cm = c_res.get("metrics") or {}
            if cm.get("spoke_count"):
                spoke_count = int(cm["spoke_count"])
                circle_mode = "spokes"
            angle_val = cm.get("angle_deg")
            if angle_val is None:
                angle_val = cm.get("pointer_angle_deg")
            if angle_val is not None:
                dom_angle = float(angle_val) % 180.0
                circle_mode = "pointer"
            circle_rel = bool(cm.get("reliable", False))
            if circle_rel:
                circle_source = "photo_detected"
        except Exception:
            pass
    if spoke_count <= 0:
        spoke_count = max(4, min(12, int(round(dom_angle / 15.0)) % 9 + 4))
    clock_hour = max(1, min(12, int(round((dom_angle * 2.0) / 30.0)) % 12 or 12))
    elem_idx = int((dom_angle % 180.0) // 45.0) % 4
    elem = ELEMENTS_4[elem_idx]

    # 5) Architectural glyph silhouette dimension + real highlighted wireframe segments
    g_list = list(glyph_match) if glyph_match else []
    if not g_list:
        try:
            g_list = match_chinese_glyph(lines, (h, w), mode=str((analysis or {}).get("mode", "grid")), top_k=3)
        except Exception:
            g_list = []
    top_char = str(g_list[0]["char"]) if g_list else "门"
    top_score = float(g_list[0].get("score", 0.50)) if g_list else 0.50
    glyph_source = "photo_detected" if g_list and top_score >= 0.45 else "preset_fallback"
    skeleton_segs = _extract_top_skeleton_segments(lines, w, h, max_segments=10)

    return {
        "grid": {
            "rows": grid_rows,
            "cols": grid_cols,
            "reliable": grid_rel,
            "source": grid_source,
            "bbox_norm": bbox_norm,
        },
        "symmetry": {
            "score": round(sym_score, 4),
            "axis_x": round(float(axis_x), 4),
            "reliable": sym_rel,
            "source": sym_source,
            "break_side": break_side,
            "break_ratio": break_ratio,
            "break_pt_norm": break_pt_norm,
            "yin_yang": "阴（左翼破缺 ☽）" if break_side == "left" else "阳（右翼破缺 ☉）",
        },
        "perspective": {
            "vp_norm": vp_norm,
            "vp_zone": vp_zone,
            "vp_zone_label": vp_zone_label,
            "reliable": vp_rel,
            "source": vp_source,
            "compass_idx": compass_idx,
            "compass_label": COMPASS_8[compass_idx],
            "depth_layers": depth_layers,
            "depth_markers_norm": depth_markers_norm,
        },
        "circle_angle": {
            "spoke_count": spoke_count,
            "dominant_angle_deg": round(dom_angle, 1),
            "clock_hour": clock_hour,
            "element": elem,
            "reliable": circle_rel,
            "detection_mode": circle_mode,
            "source": circle_source,
        },
        "glyph": {
            "char": top_char,
            "stroke_count": GLYPH_STROKE_COUNTS.get(top_char, 4),
            "score": round(top_score, 3),
            "source": glyph_source,
            "skeleton_segments_norm": skeleton_segs,
        },
        "feature_sources": {
            "grid": grid_source,
            "symmetry": sym_source,
            "perspective": vp_source,
            "circle_angle": circle_source,
            "glyph": glyph_source,
        },
    }
