"""Composite geometry arbitration: fuse Chinese-CLIP scores with fast OpenCV geometry probes."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.geometry_analyzers import (
    analyze_circle_angle,
    analyze_grid,
    analyze_perspective,
)
from src.vision_models import detect_opencv_lines

CATEGORIES = ("grid", "symmetry", "circle", "perspective")
CONCRETE_MODES = ("grid", "circle", "perspective")

MODE_LABELS_ZH = {
    "grid": "网格立面",
    "symmetry": "中轴对称",
    "circle": "圆环穹顶",
    "perspective": "纵深透视",
}


def _probe_symmetry_fast(image_bgr: np.ndarray) -> dict[str, Any]:
    """Fast (<2ms) bilateral grayscale symmetry probe for tie-breaking."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray)) < 6.0:
        return {"score": 0.0, "reliable": False, "status": "flat_image"}
    small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    flipped = np.fliplr(small)
    mad = float(np.mean(np.abs(small - flipped)))
    a = small - float(np.mean(small))
    b = flipped - float(np.mean(flipped))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    corr = float(np.sum(a * b) / denom) if denom > 1e-6 else 0.0
    sym_score = float(np.clip(0.55 * max(0.0, corr) + 0.45 * max(0.0, 1.0 - mad * 2.5), 0.0, 1.0))
    reliable = bool(sym_score >= 0.58)
    return {
        "score": round(sym_score, 4),
        "reliable": reliable,
        "status": "ok" if reliable else "low_symmetry",
    }


def probe_opencv_geometry(
    image_bgr: np.ndarray,
    modes: tuple[str, ...] | list[str] = CATEGORIES,
    lines: list | None = None,
) -> dict[str, dict[str, Any]]:
    """Run lightweight OpenCV geometry probes for the requested modes and return [0, 1] confidences."""
    need_lines = any(m in CONCRETE_MODES for m in modes)
    shared_lines = lines
    if need_lines and shared_lines is None:
        shared_lines = detect_opencv_lines(image_bgr)

    probes: dict[str, dict[str, Any]] = {}
    for m in modes:
        if m == "symmetry":
            probes[m] = _probe_symmetry_fast(image_bgr)
            continue
        try:
            if m == "grid":
                res = analyze_grid(image_bgr, None, shared_lines or [])
                metrics = res.get("metrics", {})
                status = str(metrics.get("status", "unknown"))
                reliable = bool(metrics.get("reliable", status == "ok"))
                rows = int(metrics.get("rows", 0) or 0)
                cols = int(metrics.get("cols", 0) or 0)
                if reliable and rows * cols >= 6:
                    score = 0.88
                elif reliable:
                    score = 0.68
                elif rows >= 2 and cols >= 2:
                    score = 0.35
                else:
                    score = 0.10
                probes[m] = {"score": round(score, 4), "reliable": reliable, "status": status}
            elif m == "circle":
                res = analyze_circle_angle(image_bgr, shared_lines or [])
                metrics = res.get("metrics", {})
                status = str(metrics.get("status", "unknown"))
                reliable = bool(metrics.get("reliable", status == "ok"))
                score = 0.90 if reliable else 0.10
                probes[m] = {"score": round(score, 4), "reliable": reliable, "status": status}
            elif m == "perspective":
                res = analyze_perspective(image_bgr, shared_lines or [])
                metrics = res.get("metrics", {})
                status = str(metrics.get("status", "unknown"))
                reliable = bool(metrics.get("reliable", status == "ok"))
                score = 0.86 if reliable else 0.12
                probes[m] = {"score": round(score, 4), "reliable": reliable, "status": status}
        except Exception:
            probes[m] = {"score": 0.0, "reliable": False, "status": "probe_error"}
    return probes


def arbitrate_geometry_mode(
    image_bgr: np.ndarray,
    clip_scores: dict[str, float],
    *,
    lines: list | None = None,
    sigmoid_scores: dict[str, float] | None = None,
    multilabel_threshold: float = 0.50,
    composite_gap: float = 0.18,
    min_secondary_clip: float = 0.16,
    geo_weight: float = 0.28,
    concrete_priority_bonus: float = 0.06,
) -> dict[str, Any]:
    """Fuse Chinese-CLIP class probabilities with OpenCV geometry probes for multi-feature scenes.

    - Preserves high-confidence single-feature CLIP predictions without unnecessary overrides.
    - When Top-1 and Top-2 are close (composite scene) or when generic `symmetry` wins narrowly
      over a concrete feature (`grid`/`circle`/`perspective`), probes OpenCV geometry to arbitrate.
    - Returns full ranked candidate metadata so the UI can offer one-click Top-2 mode switching.
    """
    clean_clip = {cat: float(clip_scores.get(cat, 0.0)) for cat in CATEGORIES}
    total = sum(max(0.0, v) for v in clean_clip.values())
    if total > 1e-8:
        norm_clip = {cat: max(0.0, v) / total for cat, v in clean_clip.items()}
    else:
        norm_clip = {cat: 0.25 for cat in CATEGORIES}

    clip_ranked = sorted(CATEGORIES, key=lambda c: norm_clip[c], reverse=True)
    clip_top1, clip_top2 = clip_ranked[0], clip_ranked[1]
    clip_gap = norm_clip[clip_top1] - norm_clip[clip_top2]

    # Decide which modes deserve OpenCV probing:
    # 1. Close Top-1 / Top-2 (genuine composite geometry)
    # 2. Generic `symmetry` is Top-1 while a concrete mode has non-trivial CLIP support
    probe_targets: list[str] = []
    if clip_gap < composite_gap or norm_clip[clip_top2] >= 0.22:
        probe_targets = [c for c in clip_ranked if norm_clip[c] >= min_secondary_clip]
        if len(probe_targets) < 2:
            probe_targets = [clip_top1, clip_top2]
    elif clip_top1 == "symmetry":
        concrete_contenders = [c for c in CONCRETE_MODES if norm_clip[c] >= min_secondary_clip]
        if concrete_contenders:
            probe_targets = ["symmetry", *concrete_contenders]

    geo_probes: dict[str, dict[str, Any]] = {}
    if probe_targets:
        geo_probes = probe_opencv_geometry(image_bgr, probe_targets, lines=lines)

    fused_scores: dict[str, float] = {}
    for cat in CATEGORIES:
        c_score = norm_clip[cat]
        probe = geo_probes.get(cat)
        if probe is not None:
            g_score = float(probe["score"])
            fused = (1.0 - geo_weight) * c_score + geo_weight * g_score
            # Concrete geometric entities take slight priority over generic symmetry when verified by OpenCV.
            if (
                clip_top1 == "symmetry"
                and cat in CONCRETE_MODES
                and probe.get("reliable")
                and c_score >= 0.20
            ):
                fused += concrete_priority_bonus
        else:
            fused = (1.0 - geo_weight) * c_score if geo_probes else c_score
        fused_scores[cat] = round(float(fused), 4)

    final_ranked = sorted(CATEGORIES, key=lambda c: (fused_scores[c], norm_clip[c]), reverse=True)
    selected_mode = final_ranked[0]
    secondary_mode = final_ranked[1]
    arbitrated = selected_mode != clip_top1

    clean_sig = (
        {cat: round(float(sigmoid_scores.get(cat, 0.0)), 4) for cat in CATEGORIES}
        if sigmoid_scores is not None
        else None
    )
    if clean_sig is not None:
        active_modes = [
            cat
            for cat in sorted(CATEGORIES, key=lambda c: clean_sig[c], reverse=True)
            if clean_sig[cat] >= float(multilabel_threshold)
        ]
        if not active_modes:
            active_modes = [selected_mode]
    else:
        sec_probe = geo_probes.get(secondary_mode)
        sec_reliable = bool(sec_probe and sec_probe.get("reliable", False))
        if (
            clip_gap < composite_gap
            or norm_clip[clip_top2] >= 0.22
            or sec_reliable
        ) and (norm_clip[secondary_mode] >= 0.16 or sec_reliable):
            active_modes = [selected_mode, secondary_mode]
        else:
            active_modes = [selected_mode]

    dual_geo_ready = len(active_modes) >= 2
    is_composite = bool(
        dual_geo_ready
        or clip_gap < composite_gap
        or norm_clip[clip_top2] >= 0.22
        or (fused_scores[selected_mode] - fused_scores[secondary_mode]) < composite_gap
    )

    arbitration_reason: str | None = None
    if arbitrated:
        arbitration_reason = (
            f"检测到复合几何特征（{MODE_LABELS_ZH[clip_top1]} + {MODE_LABELS_ZH[selected_mode]}），"
            f"OpenCV 几何实测确认「{MODE_LABELS_ZH[selected_mode]}」结构显著，已自动仲裁优先采用。"
        )
    elif dual_geo_ready:
        a_lbl = MODE_LABELS_ZH[active_modes[0]]
        b_lbl = MODE_LABELS_ZH[active_modes[1]]
        arbitration_reason = (
            f"同时命中双重几何结构（{a_lbl} + {b_lbl}），"
            "可切换单视角或直接发起「⚡ 一图双关」连环组合谜题。"
        )
    elif is_composite:
        arbitration_reason = (
            f"检测到复合几何特征（主：{MODE_LABELS_ZH[selected_mode]} · 次：{MODE_LABELS_ZH[secondary_mode]}），"
            "可随时点击标签切换不同几何视角重出谜题。"
        )

    candidates: list[dict[str, Any]] = []
    for idx, cat in enumerate(final_ranked):
        probe = geo_probes.get(cat)
        candidates.append(
            {
                "mode": cat,
                "label": MODE_LABELS_ZH[cat],
                "clip_score": round(norm_clip[cat], 4),
                "sigmoid_score": None if clean_sig is None else clean_sig[cat],
                "geo_score": None if probe is None else round(float(probe["score"]), 4),
                "geo_reliable": None if probe is None else bool(probe.get("reliable", False)),
                "fused_score": fused_scores[cat],
                "selected": cat == selected_mode,
                "active": cat in active_modes,
                "rank": idx + 1,
            }
        )

    return {
        "selected_mode": selected_mode,
        "clip_top1": clip_top1,
        "arbitrated": arbitrated,
        "arbitration_reason": arbitration_reason,
        "is_composite": is_composite,
        "multilabel": clean_sig is not None,
        "active_modes": active_modes,
        "dual_geo_ready": dual_geo_ready,
        "fused_scores": fused_scores,
        "geo_probes": geo_probes,
        "candidates": candidates,
    }
