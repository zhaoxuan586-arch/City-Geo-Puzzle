"""Geometry estimators. All coordinates refer to the input image, not model crops."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import atan2, cos, degrees, floor, hypot, pi, radians, sin

import cv2
import numpy as np

# High-contrast BGR accents tuned for projector legibility.
INK = (60, 235, 255)
RED = (60, 72, 255)
TEAL = (230, 240, 80)


@dataclass(frozen=True)
class GridConfig:
    axis_tolerance_deg: float = 12.0
    min_deskew_deg: float = 0.8
    min_line_fraction: float = 0.12
    min_fragment_fraction: float = 0.018
    cluster_fraction: float = 0.015
    min_cell_fraction: float = 0.025
    ghost_pitch_ratio: float = 0.35
    interior_inset: float = 0.17
    luma_deviation: float = 0.20
    depth_deviation: float = 0.14
    mad_multiplier: float = 3.5
    glare_cluster_min_cells: int = 3
    max_boundaries: int = 40


@dataclass(frozen=True)
class SymmetryConfig:
    shift_tolerance_patches: int = 1
    shift_penalty: float = 0.045
    smooth_sigma: float = 0.75
    border_ignore_fraction: float = 0.06
    top_sky_ignore_fraction: float = 0.15
    sky_depth_threshold: float = 0.12
    anomaly_threshold: float = 0.10
    anomaly_mad_multiplier: float = 2.5
    min_region_patches: int = 2
    side_margin: float = 0.045


@dataclass(frozen=True)
class CircleConfig:
    min_radius_fraction: float = 0.11
    max_radius_fraction: float = 0.50
    max_center_offset: float = 0.42
    min_rim_support: float = 0.50
    min_quadrant_support: float = 0.25
    min_supported_quadrants: int = 3
    min_ellipse_ratio: float = 0.60
    min_pointer_fraction: float = 0.33
    max_pointer_center_gap: float = 0.25
    max_pointer_axis_gap: float = 0.095
    pointer_merge_degrees: float = 12.0
    ambiguity_ratio: float = 0.90
    max_detection_side: int = 480
    max_interior_edge_density: float = 0.12
    min_spoke_disk_support: float = 0.78
    min_spokes: int = 4
    max_spokes: int = 24
    spoke_inner_fraction: float = 0.45
    spoke_outer_fraction: float = 0.85
    min_spoke_confidence: float = 0.62
    angle_boundary_deadzone_deg: float = 4.0


def quantize_circle_angle(angle_deg: float, *, deadzone_deg: float = 4.0) -> tuple[int | None, float]:
    """Quantize clockwise angle [0, 360) into 12-hour sector 0..11 with boundary dead-zone.

    Boundaries sit at 15, 45, ..., 345 deg (midway between 30 deg sectors).
    Angles near 12 o'clock (e.g. 359 deg and 1 deg) both wrap cleanly to sector 0.
    Returns (None, margin_deg) when within deadzone_deg of a sector boundary.
    """
    a = float(angle_deg) % 360.0
    margin = abs((a % 30.0) - 15.0)
    if deadzone_deg > 0.0 and margin <= float(deadzone_deg):
        return None, float(margin)
    sector = int(floor((a + 15.0) / 30.0)) % 12
    return sector, float(margin)


@dataclass(frozen=True)
class PerspectiveConfig:
    axis_exclusion_deg: float = 10.0
    min_line_fraction: float = 0.09
    min_pair_angle_deg: float = 12.0
    min_angular_span_deg: float = 15.0
    inlier_fraction: float = 0.009
    min_inliers: int = 3
    max_lines: int = 64
    max_vp_distance: float = 2.0


def _canvas(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image_bgr must be an HxWx3 uint8 BGR image")
    if min(image.shape[:2]) < 2:
        raise ValueError("image must be at least 2x2")
    return image.copy(order="C")


def _valid_lines(lines):
    if lines is None:
        return
    for record in lines:
        try:
            points = np.asarray(record, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if points.size != 4 or not np.all(np.isfinite(points)):
            continue
        x1, y1, x2, y2 = map(float, points)
        length = hypot(x2 - x1, y2 - y1)
        if length > 0:
            yield x1, y1, x2, y2, length


def _result(mode, overlay, **metrics):
    return {"mode": mode, "metrics": metrics, "overlay": overlay}


def _label(image, label, origin, color=INK):
    pt = (int(origin[0]), int(origin[1]))
    scale = float(np.clip(min(image.shape[:2]) / 560, 0.48, 1.35))
    cv2.putText(image, label, pt, cv2.FONT_HERSHEY_SIMPLEX, scale, (12, 14, 18), 5, cv2.LINE_AA)
    cv2.putText(image, label, pt, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def _weighted_median(values: list[float], weights: list[float]) -> float:
    if not values:
        return 0.0
    order = np.argsort(values)
    v = np.asarray(values, dtype=float)[order]
    w = np.asarray(weights, dtype=float)[order]
    cum = np.cumsum(w)
    idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
    return float(v[min(idx, len(v) - 1)])


def _transform_point(matrix: np.ndarray, x: float, y: float) -> tuple[float, float]:
    nx = float(matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2])
    ny = float(matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2])
    return nx, ny


def _estimate_grid_tilt(lines, h: int, w: int, cfg: GridConfig) -> float:
    """Estimate dominant handheld roll angle within +/- axis_tolerance_deg."""
    angles: list[float] = []
    weights: list[float] = []
    min_h = max(4.0, w * cfg.min_fragment_fraction)
    min_v = max(4.0, h * cfg.min_fragment_fraction)
    for x1, y1, x2, y2, length in lines:
        theta = degrees(atan2(y2 - y1, x2 - x1)) % 180.0
        if min(theta, 180.0 - theta) <= cfg.axis_tolerance_deg and length >= min_h:
            signed = theta if theta <= 90.0 else theta - 180.0
            angles.append(signed)
            weights.append(length)
        elif abs(theta - 90.0) <= cfg.axis_tolerance_deg and length >= min_v:
            angles.append(theta - 90.0)
            weights.append(length)
    if len(angles) < 4:
        return 0.0
    tilt = _weighted_median(angles, weights)
    if abs(tilt) < cfg.min_deskew_deg or abs(tilt) > cfg.axis_tolerance_deg:
        return 0.0
    return float(tilt)


def _clusters(observations, extent, line_extent, cfg: GridConfig):
    """Cluster intercepts at the image midline and suppress adjacent ghost double-lines."""
    tol = max(2.5, extent * cfg.cluster_fraction)
    groups = []
    for v, weight, start, end in sorted(observations):
        if groups and abs(v - groups[-1][0]) <= tol:
            average, total, spans = groups[-1]
            spans.append((start, end))
            groups[-1] = ((average * total + v * weight) / (total + weight), total + weight, spans)
        else:
            groups.append((v, weight, [(start, end)]))

    # Second merge pass on cluster centroids prevents chain-drifted ghost lines.
    merged = []
    for pos, total, spans in groups:
        if merged and abs(pos - merged[-1][0]) <= tol:
            m_pos, m_total, m_spans = merged[-1]
            merged[-1] = (
                (m_pos * m_total + pos * total) / (m_total + total),
                m_total + total,
                m_spans + spans,
            )
        else:
            merged.append((pos, total, spans))

    supported = []
    for position, _, spans in merged:
        union_length, last = 0.0, 0.0
        for a, b in sorted(spans):
            a, b = max(0.0, a), min(float(line_extent), b)
            union_length += max(0.0, b - max(a, last))
            last = max(last, b)
        if union_length >= cfg.min_line_fraction * line_extent:
            supported.append((position, union_length))

    min_gap = max(3.0, extent * cfg.min_cell_fraction)
    selected: list[tuple[float, float]] = []
    for position, weight in sorted(supported, key=lambda x: (-x[1], x[0])):
        if all(abs(position - p) >= min_gap for p, _ in selected):
            selected.append((position, weight))
        if len(selected) >= cfg.max_boundaries:
            break

    # Suppress narrow ghost double-frame lines relative to median cell pitch.
    selected.sort(key=lambda x: x[0])
    while len(selected) >= 4:
        diffs = [selected[i + 1][0] - selected[i][0] for i in range(len(selected) - 1)]
        median_pitch = float(np.median(diffs))
        ghost_limit = max(min_gap, median_pitch * cfg.ghost_pitch_ratio)
        narrow_idx = min(range(len(diffs)), key=lambda i: diffs[i])
        if diffs[narrow_idx] >= ghost_limit:
            break
        # Drop the weaker boundary of the ghost pair.
        if selected[narrow_idx][1] < selected[narrow_idx + 1][1]:
            selected.pop(narrow_idx)
        else:
            selected.pop(narrow_idx + 1)

    return [int(round(p)) for p, _ in selected]


def _contrast_score(current, peers, floor, multiplier):
    if len(peers) < 3 or not np.isfinite(current):
        return 0.0, 0.0
    med = float(np.median(peers))
    spread = float(np.median(np.abs(np.asarray(peers) - med)))
    diff = float(current - med)
    return abs(diff) / max(floor, multiplier * 1.4826 * spread), diff


def analyze_grid(image_bgr, depth_map, lines, *, config=GridConfig()):
    """Estimate a facade grid (tolerant to +/-10 deg tilt) and fuse luma + 3D depth anomalies."""
    overlay = _canvas(image_bgr)
    h, w = overlay.shape[:2]
    parsed_lines = list(_valid_lines(lines))

    depth = None
    if depth_map is not None:
        depth = np.asarray(depth_map, dtype=np.float32)
        if depth.shape != (h, w):
            raise ValueError("depth_map must have the same HxW shape as image_bgr")
    depth_available = bool(depth is not None and np.any(np.isfinite(depth)))

    tilt_deg = _estimate_grid_tilt(parsed_lines, h, w, config)
    rot_m = None
    inv_m = None
    work_lines = parsed_lines
    if abs(tilt_deg) >= config.min_deskew_deg:
        center = (w / 2.0, h / 2.0)
        rot_m = cv2.getRotationMatrix2D(center, tilt_deg, 1.0)
        inv_m = cv2.getRotationMatrix2D(center, -tilt_deg, 1.0)
        work_lines = []
        for x1, y1, x2, y2, _ in parsed_lines:
            rx1, ry1 = _transform_point(rot_m, x1, y1)
            rx2, ry2 = _transform_point(rot_m, x2, y2)
            rlen = hypot(rx2 - rx1, ry2 - ry1)
            if rlen > 0:
                work_lines.append((rx1, ry1, rx2, ry2, rlen))

    axis_tol = config.axis_tolerance_deg if rot_m is None else min(6.5, config.axis_tolerance_deg)
    horizontal, vertical = [], []
    for x1, y1, x2, y2, length in work_lines:
        theta = degrees(atan2(y2 - y1, x2 - x1)) % 180.0
        if min(theta, 180.0 - theta) <= axis_tol and length >= max(4.0, w * config.min_fragment_fraction):
            if abs(x2 - x1) > 1e-6:
                y = y1 + (y2 - y1) * ((w - 1) / 2.0 - x1) / (x2 - x1)
                if 0 <= y < h:
                    horizontal.append((y, length, min(x1, x2), max(x1, x2)))
        elif abs(theta - 90.0) <= axis_tol and length >= max(4.0, h * config.min_fragment_fraction):
            if abs(y2 - y1) > 1e-6:
                x = x1 + (x2 - x1) * ((h - 1) / 2.0 - y1) / (y2 - y1)
                if 0 <= x < w:
                    vertical.append((x, length, min(y1, y2), max(y1, y2)))

    ys, xs = _clusters(horizontal, h, w, config), _clusters(vertical, w, h, config)
    rows, cols = max(0, len(ys) - 1), max(0, len(xs) - 1)
    if not rows or not cols:
        return _result(
            "grid",
            overlay,
            status="insufficient_lines",
            reliable=False,
            estimated_tilt_deg=round(tilt_deg, 3),
            rows=rows,
            cols=cols,
            row_boundaries=ys,
            col_boundaries=xs,
            anomalous_cells=[],
            cell_evidence=[],
            depth_available=depth_available,
            glare_suppressed_count=0,
        )

    luma = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    work_depth = depth
    if rot_m is not None:
        valid_mask = cv2.warpAffine(
            np.ones((h, w), dtype=np.uint8),
            rot_m,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        luma = cv2.warpAffine(
            luma, rot_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        luma[valid_mask == 0] = np.nan
        if work_depth is not None:
            finite_mask = np.isfinite(work_depth).astype(np.uint8)
            filled = np.where(finite_mask > 0, work_depth, 0.0).astype(np.float32)
            warped_depth = cv2.warpAffine(
                filled, rot_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            warped_valid = cv2.warpAffine(
                finite_mask,
                rot_m,
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            warped_depth[(valid_mask == 0) | (warped_valid == 0)] = np.nan
            work_depth = warped_depth

    light_cells = np.full((rows, cols), np.nan, dtype=np.float32)
    depth_cells = light_cells.copy()
    for r, (y0, y1) in enumerate(zip(ys, ys[1:])):
        for c, (x0, x1) in enumerate(zip(xs, xs[1:])):
            dy = max(1, int((y1 - y0) * config.interior_inset))
            dx = max(1, int((x1 - x0) * config.interior_inset))
            region = np.s_[max(0, y0 + dy):min(h, y1 - dy), max(0, x0 + dx):min(w, x1 - dx)]
            valid_luma = luma[region]
            valid_luma = valid_luma[np.isfinite(valid_luma)]
            if valid_luma.size:
                light_cells[r, c] = float(np.median(valid_luma))
            if work_depth is not None:
                valid_d = work_depth[region]
                valid_d = valid_d[np.isfinite(valid_d)]
                if valid_d.size:
                    depth_cells[r, c] = float(np.median(valid_d))

    def evidence(values, row, col, floor):
        row_peers = np.delete(values[row, :], col)
        rs, cs = slice(max(0, row - 1), row + 2), slice(max(0, col - 1), col + 2)
        neighbors = values[rs, cs].copy()
        neighbors[min(1, row), min(1, col)] = np.nan
        refs = [row_peers[np.isfinite(row_peers)], neighbors[np.isfinite(neighbors)]]
        scores = [_contrast_score(values[row, col], peers, floor, config.mad_multiplier) for peers in refs]
        if all(len(p) >= 3 for p in refs):
            if scores[0][1] * scores[1][1] <= 0:
                return 0.0, 0.0
            return min(scores, key=lambda x: x[0])
        return max(scores, key=lambda x: x[0])

    # Pre-compute per-cell luma/depth scores so we can detect multi-cell flat glass glare patches.
    luma_scores = np.zeros((rows, cols), dtype=np.float32)
    luma_diffs = np.zeros((rows, cols), dtype=np.float32)
    depth_scores = np.zeros((rows, cols), dtype=np.float32)
    depth_diffs = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            ls, ld = evidence(light_cells, r, c, config.luma_deviation)
            ds, dd = evidence(depth_cells, r, c, config.depth_deviation)
            luma_scores[r, c], luma_diffs[r, c] = ls, ld
            depth_scores[r, c], depth_diffs[r, c] = ds, dd

    has_depth_cells = bool(np.any(np.isfinite(depth_cells)))
    global_luma_med = float(np.nanmedian(light_cells)) if np.any(np.isfinite(light_cells)) else 0.5
    bright_flat_mask = (
        np.isfinite(light_cells)
        & (light_cells > global_luma_med + config.luma_deviation)
        & (depth_scores < 0.85)
    ).astype(np.uint8)
    glare_mask = np.zeros((rows, cols), dtype=bool)
    cc_count, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(bright_flat_mask, connectivity=4)
    for idx in range(1, cc_count):
        area = int(cc_stats[idx, cv2.CC_STAT_AREA])
        if area >= config.glare_cluster_min_cells:
            glare_mask |= cc_labels == idx

    # Draw grid lines mapped back to original image frame.
    def _map_pt(x_val: float, y_val: float) -> tuple[int, int]:
        if inv_m is not None:
            x_val, y_val = _transform_point(inv_m, x_val, y_val)
        return int(round(x_val)), int(round(y_val))

    for y in ys:
        cv2.line(overlay, _map_pt(xs[0], y), _map_pt(xs[-1], y), TEAL, 2, cv2.LINE_AA)
    for x in xs:
        cv2.line(overlay, _map_pt(x, ys[0]), _map_pt(x, ys[-1]), TEAL, 2, cv2.LINE_AA)

    details = []
    glare_suppressed_count = 0
    for r in range(rows):
        for c in range(cols):
            raw_lscore = float(luma_scores[r, c])
            ldiff = float(luma_diffs[r, c])
            dscore = float(depth_scores[r, c])
            ddiff = float(depth_diffs[r, c])

            eff_lscore = raw_lscore
            suppressed = False
            if glare_mask[r, c] and ldiff > 0 and dscore < 1.0:
                eff_lscore = raw_lscore * (0.45 if has_depth_cells else 0.60)
                if raw_lscore >= 1.0 and eff_lscore < 1.0:
                    suppressed = True
                    glare_suppressed_count += 1

            if max(eff_lscore, dscore) < 1.0:
                continue

            if eff_lscore >= 1.0 and dscore >= 1.0:
                fused_score = 0.55 * eff_lscore + 0.55 * dscore + 0.25 * min(eff_lscore, dscore)
                cue = "luma+depth"
            elif dscore >= 1.0:
                fused_score = dscore
                cue = "depth"
            else:
                fused_score = eff_lscore
                cue = "luma"
            confidence = round(float(1.0 - np.exp(-0.70 * fused_score)), 4)

            corners = [
                _map_pt(xs[c], ys[r]),
                _map_pt(xs[c + 1], ys[r]),
                _map_pt(xs[c + 1], ys[r + 1]),
                _map_pt(xs[c], ys[r + 1]),
            ]
            c_xs = [pt[0] for pt in corners]
            c_ys = [pt[1] for pt in corners]
            bbox = [
                max(0, min(c_xs)),
                max(0, min(c_ys)),
                min(w - 1, max(c_xs)),
                min(h - 1, max(c_ys)),
            ]
            details.append(
                {
                    "cell": [r + 1, c + 1],
                    "anomaly_score": round(fused_score, 4),
                    "confidence": confidence,
                    "evidence_cue": cue,
                    "bbox_pixels": bbox,
                    "luma_delta": round(ldiff, 5),
                    "depth_delta": round(ddiff, 5) if np.isfinite(depth_cells[r, c]) else None,
                    "luma_score": round(eff_lscore, 4),
                    "depth_score": round(dscore, 4),
                    "glare_attenuated": bool(glare_mask[r, c] and not suppressed),
                    "_corners": corners,
                }
            )

    details.sort(key=lambda item: (-item["anomaly_score"], item["cell"][0], item["cell"][1]))
    anomalies = [item["cell"] for item in details]
    for item in details:
        corners = item.pop("_corners")
        r_idx, c_idx = item["cell"]
        pts = np.array(corners, dtype=np.int32)
        mask_poly = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask_poly, pts, 255)
        tinted = overlay.copy()
        tinted[mask_poly > 0] = (
            overlay[mask_poly > 0].astype(np.float32) * 0.65
            + np.array(RED, dtype=np.float32) * 0.35
        ).astype(np.uint8)
        overlay[:] = tinted
        cv2.polylines(overlay, [pts], True, RED, 3, cv2.LINE_AA)
        x0, y0, _, y1 = item["bbox_pixels"]
        _label(overlay, f"R{r_idx} C{c_idx}", (x0 + 5, min(y1 - 4, y0 + 24)), RED)

    status = "ok" if rows * cols >= 4 else "insufficient_cell_peers"
    reliable = bool(status == "ok" and rows >= 2 and cols >= 2)
    return _result(
        "grid",
        overlay,
        status=status,
        reliable=reliable,
        estimated_tilt_deg=round(tilt_deg, 3),
        rows=rows,
        cols=cols,
        row_boundaries=ys,
        col_boundaries=xs,
        anomalous_cells=anomalies,
        cell_evidence=details,
        depth_available=has_depth_cells,
        glare_suppressed_count=glare_suppressed_count,
    )


def _patch_bbox(box, grid_shape, image_shape):
    x, y, width, height = map(int, box)
    gh, gw = grid_shape
    h, w = image_shape
    normalized = [x / gw, y / gh, (x + width) / gw, (y + height) / gh]
    pixels = [
        int(np.floor(normalized[0] * w)),
        int(np.floor(normalized[1] * h)),
        int(np.ceil(normalized[2] * w)),
        int(np.ceil(normalized[3] * h)),
    ]
    return {"pixels": pixels, "normalized": [round(v, 6) for v in normalized]}


def _local_distances(left, right, radius, penalty):
    direct = 1 - np.einsum("ijk,ijk->ij", left, right)
    a = direct.copy()
    b = direct.copy()
    h, w = direct.shape
    for dy in range(-min(radius, h - 1), min(radius, h - 1) + 1):
        for dx in range(-min(radius, w - 1), min(radius, w - 1) + 1):
            if dx == dy == 0:
                continue
            ya, yb = slice(max(0, -dy), min(h, h - dy)), slice(max(0, dy), min(h, h + dy))
            xa, xb = slice(max(0, -dx), min(w, w - dx)), slice(max(0, dx), min(w, w + dx))
            cost = 1 - np.einsum("ijk,ijk->ij", left[ya, xa], right[yb, xb]) + penalty * hypot(dx, dy)
            a[ya, xa] = np.minimum(a[ya, xa], cost)
            b[yb, xb] = np.minimum(b[yb, xb], cost)
    return np.clip((a + b) * 0.5, 0, 1).astype(np.float32)


def _local_novelty(features, component):
    scores = []
    for y, x in zip(*np.where(component)):
        ys, xs = slice(max(0, y - 1), y + 2), slice(max(0, x - 1), x + 2)
        neighbors = features[ys, xs][~component[ys, xs]]
        if len(neighbors) < 2:
            continue
        scores.append(float(np.median(1 - (neighbors @ features[y, x]))))
    return float(np.median(scores)) if scores else None


def analyze_symmetry(image_bgr, dinov2_patch_grid, *, depth_map=None, config=SymmetryConfig()):
    """Mirror DINOv2 patch grid with smoothing, sky/border masking, and salient CC extraction."""
    overlay = _canvas(image_bgr)
    h, w = overlay.shape[:2]
    features = np.asarray(dinov2_patch_grid, dtype=np.float32)
    if features.ndim != 3 or min(features.shape) < 1 or features.shape[1] < 2:
        raise ValueError("dinov2_patch_grid must be H_p x W_p x C with W_p >= 2")
    if not np.all(np.isfinite(features)):
        raise ValueError("DINOv2 patches must be finite")
    gh, gw, _ = features.shape
    norms = np.linalg.norm(features, axis=2, keepdims=True)
    if not np.all(norms > 1e-10):
        result = _result(
            "symmetry",
            overlay,
            status="invalid_patch_vectors",
            reliable=False,
            symmetry_score=None,
            anomaly_bbox=None,
            anomaly_side=None,
            anomaly_confidence=0.0,
        )
        result["heatmap"] = np.zeros((h, w), dtype=np.float32)
        return result

    features = features / norms
    half = gw // 2
    left, right = features[:, :half], features[:, -half:][:, ::-1]
    raw_distances = _local_distances(left, right, config.shift_tolerance_patches, config.shift_penalty)
    if min(raw_distances.shape) >= 3 and config.smooth_sigma > 0:
        distances = cv2.GaussianBlur(raw_distances, (3, 3), config.smooth_sigma)
    else:
        distances = raw_distances

    # Ignore outer left/right borders and top skyline band (~15%) to suppress crop edges and drifting clouds.
    margin_x = max(1, int(round(gw * config.border_ignore_fraction))) if half > 3 else 0
    margin_x = min(margin_x, max(0, half - 2))
    margin_top = max(1, int(round(gh * config.top_sky_ignore_fraction))) if gh >= 8 else 0
    margin_top = min(margin_top, max(0, gh // 3))
    margin_bottom = max(1, int(round(gh * config.border_ignore_fraction * 0.85))) if gh >= 8 else 0
    margin_bottom = min(margin_bottom, max(0, (gh - margin_top - 2) // 2))
    margin_y = margin_top
    interior = np.ones((gh, half), dtype=bool)
    if margin_x > 0:
        interior[:, :margin_x] = False
    if margin_top > 0:
        interior[:margin_top, :] = False
    if margin_bottom > 0:
        interior[gh - margin_bottom:, :] = False

    # If 3D depth map is provided, also mask out farthest pure-sky patches in the upper half.
    if depth_map is not None:
        depth_arr = np.asarray(depth_map, dtype=np.float32)
        if depth_arr.ndim == 2 and depth_arr.size and np.any(np.isfinite(depth_arr)):
            depth_grid = cv2.resize(np.nan_to_num(depth_arr, nan=0.5), (gw, gh), interpolation=cv2.INTER_AREA)
            d_left = depth_grid[:, :half]
            d_right = depth_grid[:, -half:][:, ::-1]
            far_sky = np.minimum(d_left, d_right) <= config.sky_depth_threshold
            upper_half = np.zeros((gh, half), dtype=bool)
            upper_half[: max(1, int(round(gh * 0.50))), :] = True
            sky_mask = far_sky & upper_half
            if int(np.sum(interior & ~sky_mask)) >= max(8, int(interior.size * 0.25)):
                interior &= ~sky_mask

    if not np.any(interior):
        interior[:] = True

    interior_vals = distances[interior]
    symmetry_score = round(float(1.0 - np.mean(raw_distances[interior])), 6)
    typical = float(np.median(interior_vals))
    mad = float(np.median(np.abs(interior_vals - typical)))
    threshold = float(max(config.anomaly_threshold, typical + config.anomaly_mad_multiplier * 1.4826 * mad))

    binary = ((distances >= threshold) & interior).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_patches = config.min_region_patches if int(np.sum(interior)) >= 36 else 1
    choices = []
    for i in range(1, count):
        size = int(stats[i, cv2.CC_STAT_AREA])
        if size >= min_patches:
            comp_vals = distances[labels == i]
            excess = float(np.sum(np.maximum(0.0, comp_vals - threshold) + 0.25 * comp_vals))
            salience = excess / np.sqrt(size)
            choices.append((salience, size, i))

    masked_distances = np.where(interior, distances, 0.0).astype(np.float32)
    patch_heatmap = np.zeros((gh, gw), dtype=np.float32)
    patch_heatmap[:, :half] = masked_distances
    patch_heatmap[:, -half:] = masked_distances[:, ::-1]
    heatmap = np.clip(
        cv2.resize(patch_heatmap, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0
    ).astype(np.float32)

    metrics = dict(
        status="ok",
        reliable=True,
        symmetry_score=symmetry_score,
        anomaly_side=None,
        anomaly_bbox=None,
        anomaly_confidence=0.0,
        candidate_bboxes={},
        patch_grid_shape=[gh, gw],
        border_ignored_patches=[margin_y, margin_x],
        heatmap_threshold=round(threshold, 6),
    )
    if choices:
        _, _, index = max(choices)
        component = labels == index
        # Trim Gaussian halo so bbox and left/right novelty focus on true anomaly core patches.
        core = component & (raw_distances >= threshold * 0.75)
        if int(np.sum(core)) >= min_patches:
            component = core
        peak = float(np.max(distances[component]))
        conf = float(np.clip(0.45 + 0.55 * (peak - threshold) / max(0.08, threshold), 0.0, 1.0))
        metrics["anomaly_confidence"] = round(conf, 4)

        ys_c, xs_c = np.where(component)
        x, y = int(xs_c.min()), int(ys_c.min())
        bx, by = int(xs_c.max() - x + 1), int(ys_c.max() - y + 1)
        boxes = {
            "left": _patch_bbox((x, y, bx, by), (gh, gw), (h, w)),
            "right": _patch_bbox((gw - x - bx, y, bx, by), (gh, gw), (h, w)),
        }
        novelty_l, novelty_r = _local_novelty(left, component), _local_novelty(right, component)
        if novelty_l is not None and novelty_r is not None and abs(novelty_l - novelty_r) >= config.side_margin:
            side = "left" if novelty_l > novelty_r else "right"
            metrics.update(anomaly_side=side, anomaly_bbox=boxes[side])
            to_draw = {side: boxes[side]}
        else:
            metrics.update(status="ambiguous_anomaly_side", reliable=False)
            to_draw = boxes
        metrics["candidate_bboxes"] = boxes
        for side, box in to_draw.items():
            x0, y0, x1, y1 = box["pixels"]
            cv2.rectangle(overlay, (x0, y0), (min(w - 1, x1), min(h - 1, y1)), RED, 3, cv2.LINE_AA)
            _label(
                overlay,
                side.upper() if metrics["anomaly_side"] else "CANDIDATE",
                (x0 + 4, min(h - 4, max(20, y0 - 6))),
                RED,
            )

    result = _result("symmetry", overlay, **metrics)
    result["heatmap"] = heatmap
    return result


def _disk_candidates(gray, config: CircleConfig):
    h, w = gray.shape
    min_side = min(h, w)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.1)
    edges = cv2.Canny(smooth, 55, 120)
    dt = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    lower = max(5, round(config.min_radius_fraction * min_side))
    upper = max(lower + 1, round(config.max_radius_fraction * min_side))
    circles = cv2.HoughCircles(
        smooth,
        cv2.HOUGH_GRADIENT,
        1.4,
        min_side * 0.13,
        param1=110,
        param2=29,
        minRadius=lower,
        maxRadius=upper,
    )
    candidates = []
    if circles is not None:
        candidates.extend(((float(x), float(y)), (float(r), float(r)), 0.0) for x, y, r in circles[0])
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:48]:
        if len(contour) < 5 or cv2.contourArea(contour) < pi * lower ** 2 * 0.5:
            continue
        (x, y), (a, b), angle = cv2.fitEllipse(contour)
        a, b = a / 2.0, b / 2.0
        if (
            lower <= min(a, b) <= max(a, b) <= upper * 1.18
            and min(a, b) / max(a, b) >= config.min_ellipse_ratio
        ):
            candidates.append(((x, y), (a, b), angle))

    theta = np.linspace(0, 2 * pi, 120, endpoint=False)
    scored = []
    for (cx, cy), (a, b), angle in candidates:
        center_distance = hypot(cx - w / 2.0, cy - h / 2.0) / min_side
        if center_distance > config.max_center_offset:
            continue
        rad = radians(angle)
        xa, ya = a * np.cos(theta), b * np.sin(theta)
        sx = np.rint(cx + xa * cos(rad) - ya * sin(rad)).astype(np.int32)
        sy = np.rint(cy + xa * sin(rad) + ya * cos(rad)).astype(np.int32)
        valid = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        if np.mean(valid) < 0.70:
            continue
        rim_tol = max(2.5, min(a, b) * 0.016)
        hit = np.zeros(len(theta), dtype=bool)
        hit[valid] = dt[sy[valid], sx[valid]] <= rim_tol
        support = float(np.mean(hit))
        quad_hits = sum(
            float(np.mean(hit[q * 30:(q + 1) * 30])) >= config.min_quadrant_support
            for q in range(4)
        )
        if support >= config.min_rim_support and quad_hits >= config.min_supported_quadrants:
            radius_ratio = float(np.sqrt(a * b)) / min_side
            circularity = float(min(a, b) / max(a, b))
            score = support + 0.30 * radius_ratio + 0.12 * circularity - 0.25 * center_distance
            scored.append((score, (cx, cy), (a, b), angle, support, center_distance))
    disk = max(scored, key=lambda v: v[0])[1:] if scored else None
    return disk, edges


def _angular_difference(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _circular_mean_deg(angles: list[float], weights: list[float]) -> float:
    s = sum(w * sin(radians(a)) for a, w in zip(angles, weights))
    c = sum(w * cos(radians(a)) for a, w in zip(angles, weights))
    return degrees(atan2(s, c)) % 360.0


def _detect_radial_spokes(gray, cx, cy, a, b, orient, config: CircleConfig):
    """Estimate periodic radial dome ribs/spokes in [min_spokes, max_spokes] via angular FFT."""
    h, w = gray.shape
    n_angles = 360
    angles_rad = np.linspace(0.0, 2.0 * pi, n_angles, endpoint=False)
    radii = np.linspace(config.spoke_inner_fraction, config.spoke_outer_fraction, 18)
    rot = radians(orient)
    cos_r, sin_r = cos(rot), sin(rot)

    ca = np.cos(angles_rad)[None, :]
    sa = np.sin(angles_rad)[None, :]
    rf = radii[:, None]
    xa = rf * a * ca
    ya = rf * b * sa
    sx = np.rint(cx + xa * cos_r - ya * sin_r).astype(np.int32)
    sy = np.rint(cy + xa * sin_r + ya * cos_r).astype(np.int32)
    valid = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    if float(np.mean(valid)) < 0.75:
        return None

    samples = np.where(valid, gray[np.clip(sy, 0, h - 1), np.clip(sx, 0, w - 1)], np.nan).astype(np.float32)
    ring_meds = np.nanmedian(samples, axis=1, keepdims=True)
    norm_samples = samples - ring_meds
    profile = np.nanmean(norm_samples, axis=0)
    if not np.all(np.isfinite(profile)) or float(np.std(profile)) < 3.5:
        return None

    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    padded = np.concatenate([profile[-1:], profile, profile[:1]])
    smooth_prof = np.convolve(padded, kernel, mode="valid")
    centered = smooth_prof - float(np.mean(smooth_prof))

    fft_vals = np.fft.rfft(centered)
    power = np.abs(fft_vals) ** 2
    k_lo, k_hi = config.min_spokes, min(config.max_spokes, len(power) - 1)
    if k_hi < k_lo:
        return None

    band_total = float(np.sum(power[2:min(len(power), k_hi * 2 + 1)])) + 1e-8
    best_k = int(k_lo + np.argmax(power[k_lo:k_hi + 1]))
    best_power = float(power[best_k])
    spectral_ratio = best_power / band_total
    harmonic_power = best_power + (float(power[2 * best_k]) if 2 * best_k < len(power) else 0.0)
    harmonic_ratio = harmonic_power / band_total

    phase_rad = float(np.angle(fft_vals[best_k]))
    step_deg = 360.0 / best_k
    cand_bright = [((-degrees(phase_rad) / best_k) + j * step_deg) % 360.0 for j in range(best_k)]
    cand_dark = [(ang + step_deg * 0.5) % 360.0 for ang in cand_bright]

    def _polarity_contrast(cand_angles, dark: bool) -> float:
        idxs = [int(round(ang)) % n_angles for ang in cand_angles]
        mids = [int(round(ang + step_deg * 0.5)) % n_angles for ang in cand_angles]
        spoke_vals = smooth_prof[idxs]
        mid_vals = smooth_prof[mids]
        return float(np.median(mid_vals) - np.median(spoke_vals)) if dark else float(np.median(spoke_vals) - np.median(mid_vals))

    dark_c = _polarity_contrast(cand_dark, dark=True)
    bright_c = _polarity_contrast(cand_bright, dark=False)
    if dark_c >= bright_c:
        spoke_angles = sorted(cand_dark)
        contrast = dark_c
    else:
        spoke_angles = sorted(cand_bright)
        contrast = bright_c

    contrast_norm = float(np.clip(contrast / max(12.0, float(np.std(centered)) * 1.5), 0.0, 1.0))
    confidence = float(np.clip(0.55 * min(1.0, harmonic_ratio * 2.2) + 0.45 * contrast_norm, 0.0, 1.0))
    if spectral_ratio < 0.08 or contrast < 4.5 or confidence < config.min_spoke_confidence:
        return None
    return best_k, spoke_angles, round(confidence, 4)


def analyze_circle_angle(image_bgr, lines, *, config=CircleConfig()):
    """Fit a dominant centered disk and robustly estimate radial pointer angle & Caesar shift."""
    overlay = _canvas(image_bgr)
    h, w = overlay.shape[:2]
    scale = min(1.0, config.max_detection_side / max(h, w))
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    gray = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
    if size != (w, h):
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    disk, edges = _disk_candidates(gray, config)
    metrics = dict(
        status="disk_not_found",
        reliable=False,
        center=None,
        radius_px=None,
        angle_deg=None,
        caesar_shift=None,
        pointer_confidence=0.0,
    )
    if disk is None:
        return _result("circle", overlay, **metrics)

    (cx, cy), (a, b), orient, support, center_offset = disk
    radius = float(np.sqrt(a * b))
    metrics.update(
        status="pointer_not_found",
        center=[round(cx / scale, 3), round(cy / scale, 3)],
        radius_px=round(radius / scale, 3),
        disk_rim_support=round(support, 4),
        disk_center_offset=round(center_offset, 4),
    )
    disk_center = (round(cx / scale), round(cy / scale))
    cv2.ellipse(
        overlay,
        disk_center,
        (round(a / scale), round(b / scale)),
        orient,
        0,
        360,
        TEAL,
        3,
        cv2.LINE_AA,
    )
    cv2.circle(overlay, disk_center, 4, INK, -1, cv2.LINE_AA)

    detected = cv2.HoughLinesP(
        edges,
        1.0,
        pi / 180,
        threshold=max(12, round(radius * 0.15)),
        minLineLength=max(6, round(radius * config.min_pointer_fraction)),
        maxLineGap=max(2, round(radius * 0.08)),
    )
    pool = [[x1 * scale, y1 * scale, x2 * scale, y2 * scale] for x1, y1, x2, y2, _ in _valid_lines(lines)]
    if detected is not None:
        pool.extend(detected.reshape(-1, 4)[:250])

    center = np.array([cx, cy])
    rad = radians(orient)
    rotation = np.array([[cos(rad), -sin(rad)], [sin(rad), cos(rad)]])
    scored = []
    for x1, y1, x2, y2, length in _valid_lines(pool):
        if length < config.min_pointer_fraction * radius:
            continue
        p, q = np.array([x1, y1]) - center, np.array([x2, y2]) - center
        near, far = sorted((p, q), key=np.linalg.norm)
        if np.linalg.norm(near) > config.max_pointer_center_gap * radius:
            continue
        elliptical = (rotation.T @ far) / [a, b]
        radial_extent = float(np.linalg.norm(elliptical))
        if not 0.28 <= radial_extent <= 1.035:
            continue
        direction = (far - near) / length
        lateral = abs(float(far[0] * direction[1] - far[1] * direction[0]))
        if lateral > config.max_pointer_axis_gap * radius:
            continue
        if min(float(p @ direction), float(q @ direction)) < -0.16 * radius:
            continue
        angle = degrees(atan2(float(far[0]), -float(far[1]))) % 360.0
        score = radial_extent + 0.37 * length / radius - 0.50 * lateral / radius
        scored.append((score, angle, far))

    def _try_spoke_fallback():
        if support < config.min_spoke_disk_support:
            return None
        spokes = _detect_radial_spokes(gray, cx, cy, a, b, orient, config)
        if spokes is None:
            return None
        spoke_count, spoke_angles, spoke_conf = spokes
        shift_val = int(spoke_count % 26)
        rot_rad = radians(orient)
        cos_o, sin_o = cos(rot_rad), sin(rot_rad)
        for ang in spoke_angles:
            ar = radians(ang)
            ex_in = config.spoke_inner_fraction * a * cos(ar)
            ey_in = config.spoke_inner_fraction * b * sin(ar)
            ex_out = config.spoke_outer_fraction * a * cos(ar)
            ey_out = config.spoke_outer_fraction * b * sin(ar)
            p1 = (
                round((cx + ex_in * cos_o - ey_in * sin_o) / scale),
                round((cy + ex_in * sin_o + ey_in * cos_o) / scale),
            )
            p2 = (
                round((cx + ex_out * cos_o - ey_out * sin_o) / scale),
                round((cy + ex_out * sin_o + ey_out * cos_o) / scale),
            )
            cv2.line(overlay, p1, p2, RED, 2, cv2.LINE_AA)
        _label(
            overlay,
            f"{spoke_count} SPOKES | shift {shift_val}",
            (max(6, disk_center[0] - 78), max(22, disk_center[1] - 12)),
            RED,
        )
        metrics.update(
            status="ok_spokes",
            reliable=True,
            spoke_count=int(spoke_count),
            spoke_angles_deg=[round(v, 2) for v in spoke_angles],
            spoke_confidence=spoke_conf,
            caesar_shift=shift_val,
            pointer_confidence=spoke_conf,
        )
        return _result("circle", overlay, **metrics)

    if not scored:
        fallback = _try_spoke_fallback()
        return fallback if fallback is not None else _result("circle", overlay, **metrics)

    # Cluster nearby segments (e.g., two edges of a thick clock hand) via circular mean.
    scored.sort(key=lambda v: -v[0])
    clusters = []
    for s, ang, far in scored:
        placed = False
        for cluster in clusters:
            if _angular_difference(ang, cluster["anchor"]) <= config.pointer_merge_degrees:
                cluster["scores"].append(s)
                cluster["angles"].append(ang)
                cluster["fars"].append(far)
                placed = True
                break
        if not placed:
            clusters.append({"anchor": ang, "scores": [s], "angles": [ang], "fars": [far]})

    for cluster in clusters:
        best_s = max(cluster["scores"])
        cluster["strength"] = best_s + 0.08 * min(3, len(cluster["scores"]) - 1)
        cluster["mean_angle"] = _circular_mean_deg(cluster["angles"], cluster["scores"])
        best_idx = int(np.argmax(cluster["scores"]))
        cluster["far"] = cluster["fars"][best_idx]

    clusters.sort(key=lambda c: -c["strength"])
    winner = clusters[0]
    competitor = clusters[1]["strength"] if len(clusters) > 1 else 0.0
    if competitor >= winner["strength"] * config.ambiguity_ratio:
        fallback = _try_spoke_fallback()
        if fallback is not None:
            return fallback
        metrics["status"] = "ambiguous_pointer"
        return _result("circle", overlay, **metrics)

    angle = round(winner["mean_angle"], 4) % 360.0
    sector, boundary_margin = quantize_circle_angle(
        angle, deadzone_deg=config.angle_boundary_deadzone_deg
    )
    margin_ratio = 1.0 - (competitor / max(winner["strength"], 1e-6))
    pointer_conf = round(float(np.clip(0.55 * support + 0.45 * margin_ratio, 0.0, 1.0)), 4)
    yy, xx = np.ogrid[:edges.shape[0], :edges.shape[1]]
    in_mask = ((xx - cx) ** 2 / max(a * a, 1.0) + (yy - cy) ** 2 / max(b * b, 1.0)) <= 0.75 ** 2
    interior_edge_density = float(np.mean(edges[in_mask] > 0)) if np.any(in_mask) else 0.0
    if len(clusters) >= 6 or pointer_conf < 0.50 or interior_edge_density > config.max_interior_edge_density:
        fallback = _try_spoke_fallback()
        if fallback is not None:
            return fallback
        metrics.update(
            status="cluttered_interior",
            reliable=False,
            pointer_confidence=pointer_conf,
            interior_edge_density=round(interior_edge_density, 4),
        )
        return _result("circle", overlay, **metrics)

    far = winner["far"]
    tip = (round((cx + far[0]) / scale), round((cy + far[1]) / scale))
    cv2.arrowedLine(overlay, disk_center, tip, RED, 3, cv2.LINE_AA, tipLength=0.15)
    cv2.line(overlay, disk_center, (disk_center[0], max(0, round((cy - radius) / scale))), INK, 2, cv2.LINE_AA)
    if sector is None:
        _label(
            overlay,
            f"{angle:.1f} deg | boundary",
            (max(6, disk_center[0] - 64), max(22, disk_center[1] - 14)),
            RED,
        )
        metrics.update(
            status="boundary_ambiguous",
            reliable=False,
            angle_deg=angle,
            caesar_shift=None,
            boundary_margin_deg=round(boundary_margin, 3),
            pointer_tip=list(tip),
            pointer_confidence=pointer_conf,
        )
        return _result("circle", overlay, **metrics)

    shift = int(sector)
    _label(
        overlay,
        f"{angle:.1f} deg | shift {shift}",
        (max(6, disk_center[0] - 58), max(22, disk_center[1] - 14)),
        RED,
    )
    metrics.update(
        status="ok",
        reliable=True,
        angle_deg=angle,
        caesar_shift=shift,
        boundary_margin_deg=round(boundary_margin, 3),
        pointer_tip=list(tip),
        pointer_confidence=pointer_conf,
    )
    return _result("circle", overlay, **metrics)


def analyze_perspective(image_bgr, lines, *, config=PerspectiveConfig()):
    """Filter near-axis lines, vote weighted intersections with outlier rejection, and score quality."""
    overlay = _canvas(image_bgr)
    h, w = overlay.shape[:2]
    unit = max(h, w)
    origin = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
    source = []
    for x1, y1, x2, y2, length in _valid_lines(lines):
        angle = degrees(atan2(y2 - y1, x2 - x1)) % 180.0
        if (
            length < config.min_line_fraction * unit
            or min(angle, 180.0 - angle, abs(angle - 90.0)) <= config.axis_exclusion_deg
        ):
            continue
        pa = (np.array([x1, y1]) - origin) / unit
        pb = (np.array([x2, y2]) - origin) / unit
        dx, dy = (pb - pa) / (length / unit)
        normal = np.array([-dy, dx])
        if normal[0] < 0:
            normal *= -1
        source.append((length / unit, angle, normal, float(normal @ pa)))

    picked = []
    for record in sorted(source, key=lambda v: -v[0]):
        _, angle, _, offset = record
        if any(
            min(abs(angle - other), 180.0 - abs(angle - other)) < 1.25
            and abs(offset - d) < 0.004
            for _, other, _, d in picked
        ):
            continue
        picked.append(record)
        if len(picked) >= config.max_lines:
            break

    metrics = dict(
        status="insufficient_convergence",
        reliable=False,
        vanishing_point=None,
        inside_image=None,
        candidate_lines=len(picked),
        inlier_count=0,
        convergence_quality=0.0,
        angular_span_deg=0.0,
    )
    if len(picked) < config.min_inliers:
        return _result("perspective", overlay, **metrics)

    weights = np.array([min(p[0], 0.65) for p in picked])
    angles_arr = np.array([p[1] for p in picked])
    normals = np.asarray([p[2] for p in picked])
    offsets = np.asarray([p[3] for p in picked])
    threshold = max(2.5 / unit, config.inlier_fraction)
    min_det = sin(radians(config.min_pair_angle_deg))

    def _angular_span(inlier_angles: np.ndarray) -> float:
        if len(inlier_angles) < 2:
            return 0.0
        a = np.sort(inlier_angles % 180.0)
        gaps = np.diff(np.concatenate([a, [a[0] + 180.0]]))
        return float(180.0 - np.max(gaps))

    def agreement(vp):
        errors = np.abs(normals @ vp - offsets)
        mask = errors < threshold
        vote = float(np.sum(weights[mask] * (1.0 - (errors[mask] / threshold) ** 2)))
        median = float(np.median(errors[mask])) if np.any(mask) else 1.0
        return (vote, int(np.sum(mask)), -median), mask

    best = None
    for i, j in combinations(range(len(picked)), 2):
        matrix = normals[[i, j]]
        if abs(float(np.linalg.det(matrix))) < min_det:
            continue
        point = np.linalg.solve(matrix, offsets[[i, j]])
        if np.linalg.norm(point) > config.max_vp_distance:
            continue
        rank, mask = agreement(point)
        if rank[1] >= config.min_inliers and (best is None or rank > best[0]):
            best = rank, point, mask

    if best is None:
        return _result("perspective", overlay, **metrics)

    rank, point, mask = best
    for _ in range(2):
        sqrt_w = np.sqrt(weights[mask])
        lhs = normals[mask] * sqrt_w[:, None]
        refined, _, matrix_rank, singular = np.linalg.lstsq(lhs, offsets[mask] * sqrt_w, rcond=None)
        if matrix_rank < 2 or singular[-1] / singular[0] < 0.05:
            return _result("perspective", overlay, **metrics)
        new_rank, new_mask = agreement(refined)
        if new_rank[1] < config.min_inliers or np.linalg.norm(refined) > config.max_vp_distance:
            break
        rank, point, mask = new_rank, refined, new_mask

    angular_span = _angular_span(angles_arr[mask])
    if angular_span < config.min_angular_span_deg:
        metrics["angular_span_deg"] = round(angular_span, 2)
        return _result("perspective", overlay, **metrics)

    inlier_count = int(np.sum(mask))
    median_err = -rank[2]
    inlier_ratio = min(1.0, inlier_count / max(len(picked), config.min_inliers))
    residual_tightness = float(np.clip(1.0 - median_err / threshold, 0.0, 1.0))
    span_factor = min(1.0, angular_span / 60.0)
    quality = round(float(0.45 * inlier_ratio + 0.35 * residual_tightness + 0.20 * span_factor), 4)

    pixel = point * unit + origin
    vx, vy = map(float, pixel)
    inside = 0 <= vx < w and 0 <= vy < h
    for n, d in zip(normals[mask], offsets[mask]):
        center_pt = n * d * unit + origin
        along = np.array([-n[1], n[0]]) * (unit * 8)
        p1, p2 = (tuple(map(int, center_pt - along)), tuple(map(int, center_pt + along)))
        hit, first, last = cv2.clipLine((0, 0, w, h), p1, p2)
        if hit:
            cv2.line(overlay, first, last, TEAL, 2, cv2.LINE_AA)
    ip = (int(round(vx)), int(round(vy)))
    marker = max(14, min(54, min(h, w) // 9))
    if inside:
        cv2.drawMarker(
            overlay, ip, RED, markerType=cv2.MARKER_CROSS, markerSize=marker, thickness=3, line_type=cv2.LINE_AA
        )
        cv2.circle(overlay, ip, marker // 3, RED, 2, cv2.LINE_AA)
        _label(overlay, f"VP ({ip[0]}, {ip[1]})", (min(w - 140, max(8, ip[0] + 10)), max(22, ip[1] - 10)), RED)
    else:
        hit, first, last = cv2.clipLine((0, 0, w, h), tuple(map(int, origin)), ip)
        if hit:
            cv2.arrowedLine(overlay, first, last, RED, 3, cv2.LINE_AA, tipLength=0.15)
        _label(overlay, "VP OFF-FRAME", (10, min(28, h - 4)), RED)

    metrics.update(
        status="ok",
        reliable=bool(quality >= 0.35),
        vanishing_point=[round(vx, 3), round(vy, 3)],
        inside_image=bool(inside),
        inlier_count=inlier_count,
        median_residual_px=round(median_err * unit, 3),
        convergence_quality=quality,
        angular_span_deg=round(angular_span, 2),
    )
    return _result("perspective", overlay, **metrics)
