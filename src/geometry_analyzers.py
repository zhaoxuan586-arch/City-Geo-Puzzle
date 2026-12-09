"""Geometry estimators. All coordinates refer to the input image, not model crops."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import atan2, cos, degrees, hypot, pi, radians, sin

import cv2
import numpy as np

# BGR accents shared by the overlays.
INK = (60, 220, 245)
RED = (72, 67, 249)
TEAL = (199, 225, 73)


@dataclass(frozen=True)
class GridConfig:
    axis_tolerance_deg: float = 12.0
    min_line_fraction: float = 0.12
    min_fragment_fraction: float = 0.018
    cluster_fraction: float = 0.012
    min_cell_fraction: float = 0.025
    interior_inset: float = 0.17
    luma_deviation: float = 0.16
    depth_deviation: float = 0.14
    mad_multiplier: float = 3.0
    max_boundaries: int = 40


@dataclass(frozen=True)
class SymmetryConfig:
    shift_tolerance_patches: int = 1
    shift_penalty: float = 0.045
    anomaly_threshold: float = 0.10
    anomaly_mad_multiplier: float = 2.5
    min_region_patches: int = 1
    side_margin: float = 0.045


@dataclass(frozen=True)
class CircleConfig:
    min_radius_fraction: float = 0.11
    max_radius_fraction: float = 0.50
    min_rim_support: float = 0.50
    min_ellipse_ratio: float = 0.60
    min_pointer_fraction: float = 0.33
    max_pointer_center_gap: float = 0.25
    max_pointer_axis_gap: float = 0.095
    pointer_merge_degrees: float = 12.0
    ambiguity_ratio: float = 0.90
    max_detection_side: int = 850


@dataclass(frozen=True)
class PerspectiveConfig:
    axis_exclusion_deg: float = 8.0
    min_line_fraction: float = 0.09
    min_pair_angle_deg: float = 12.0
    inlier_fraction: float = 0.009
    min_inliers: int = 3
    max_lines: int = 64
    max_vp_distance: float = 4.0


def _canvas(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image_bgr must be an H×W×3 uint8 BGR image")
    if min(image.shape[:2]) < 2:
        raise ValueError("image must be at least 2×2")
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
    scale = float(np.clip(min(image.shape[:2]) / 700, 0.38, 1.2))
    cv2.putText(image, label, pt, cv2.FONT_HERSHEY_SIMPLEX, scale, (16, 18, 23), 4, cv2.LINE_AA)
    cv2.putText(image, label, pt, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _clusters(observations, extent, line_extent, cfg):
    """Cluster intercepts at the image midline using segment length as a weight."""
    tol = max(2.0, extent * cfg.cluster_fraction)
    groups = []
    for v, weight, start, end in sorted(observations):
        if groups and abs(v - groups[-1][0]) <= tol:
            average, total, spans = groups[-1]
            spans.append((start, end))
            groups[-1] = ((average * total + v * weight) / (total + weight), total + weight, spans)
        else:
            groups.append((v, weight, [(start, end)]))
    # Multiple short in-axis fragments can jointly support a boundary. Do not
    # let duplicate or overlapping detections inflate its evidence.
    supported = []
    for position, _, spans in groups:
        union_length, last = 0.0, 0.0
        for a, b in sorted(spans):
            a, b = max(0.0, a), min(line_extent, b)
            union_length += max(0.0, b - max(a, last))
            last = max(last, b)
        if union_length >= cfg.min_line_fraction * line_extent:
            supported.append((position, union_length))
    selected: list[tuple[float, float]] = []
    for position, weight in sorted(supported, key=lambda x: (-x[1], x[0])):
        if all(abs(position - p) >= max(3, extent * cfg.min_cell_fraction) for p, _ in selected):
            selected.append((position, weight))
        if len(selected) >= cfg.max_boundaries:
            break
    return sorted(int(round(p)) for p, _ in selected)


def _contrast_score(current, peers, floor, multiplier):
    if len(peers) < 3 or not np.isfinite(current):
        return 0.0, 0.0
    med = float(np.median(peers))
    spread = float(np.median(np.abs(np.asarray(peers) - med)))
    diff = float(current - med)
    return abs(diff) / max(floor, multiplier * 1.4826 * spread), diff


def analyze_grid(image_bgr, depth_map, lines, *, config=GridConfig()):
    """Estimate an axis-aligned facade grid; compare inset cell medians with local peers."""
    overlay = _canvas(image_bgr)
    h, w = overlay.shape[:2]
    horizontal, vertical = [], []
    for x1, y1, x2, y2, length in _valid_lines(lines):
        theta = degrees(atan2(y2 - y1, x2 - x1)) % 180
        if min(theta, 180 - theta) <= config.axis_tolerance_deg and length >= max(4, w * config.min_fragment_fraction):
            y = y1 + (y2 - y1) * ((w - 1) / 2 - x1) / (x2 - x1)
            if 0 <= y < h:
                horizontal.append((y, length, min(x1, x2), max(x1, x2)))
        elif abs(theta - 90) <= config.axis_tolerance_deg and length >= max(4, h * config.min_fragment_fraction):
            x = x1 + (x2 - x1) * ((h - 1) / 2 - y1) / (y2 - y1)
            if 0 <= x < w:
                vertical.append((x, length, min(y1, y2), max(y1, y2)))
    ys, xs = _clusters(horizontal, h, w, config), _clusters(vertical, w, h, config)
    rows, cols = max(0, len(ys) - 1), max(0, len(xs) - 1)
    depth = None
    if depth_map is not None:
        depth = np.asarray(depth_map, dtype=np.float32)
        if depth.shape != (h, w):
            raise ValueError("depth_map must have the same H×W shape as image_bgr")
    depth_available = bool(depth is not None and np.any(np.isfinite(depth)))
    if not rows or not cols:
        return _result("grid", overlay, status="insufficient_lines", rows=rows, cols=cols,
                       row_boundaries=ys, col_boundaries=xs, anomalous_cells=[], cell_evidence=[],
                       depth_available=depth_available)

    luma = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    light_cells = np.full((rows, cols), np.nan, dtype=np.float32)
    depth_cells = light_cells.copy()
    for r, (y0, y1) in enumerate(zip(ys, ys[1:])):
        for c, (x0, x1) in enumerate(zip(xs, xs[1:])):
            dy, dx = max(1, int((y1 - y0) * config.interior_inset)), max(1, int((x1 - x0) * config.interior_inset))
            region = np.s_[y0 + dy:y1 - dy, x0 + dx:x1 - dx]
            if luma[region].size:
                light_cells[r, c] = np.median(luma[region])
            if depth is not None:
                valid = depth[region]
                valid = valid[np.isfinite(valid)]
                if valid.size:
                    depth_cells[r, c] = np.median(valid)

    def evidence(values, row, col, floor):
        row_peers = np.delete(values[row, :], col)
        rs, cs = slice(max(0, row - 1), row + 2), slice(max(0, col - 1), col + 2)
        neighbors = values[rs, cs].copy()
        neighbors[min(1, row), min(1, col)] = np.nan
        refs = [row_peers[np.isfinite(row_peers)], neighbors[np.isfinite(neighbors)]]
        scores = [_contrast_score(values[row, col], peers, floor, config.mad_multiplier) for peers in refs]
        # Both baselines must agree in sign and exceed the floor when both have enough evidence.
        if all(len(p) >= 3 for p in refs):
            if scores[0][1] * scores[1][1] <= 0:
                return 0.0, 0.0
            return min(scores, key=lambda x: x[0])
        return max(scores, key=lambda x: x[0])

    for y in ys:
        cv2.line(overlay, (xs[0], y), (xs[-1], y), TEAL, 1, cv2.LINE_AA)
    for x in xs:
        cv2.line(overlay, (x, ys[0]), (x, ys[-1]), TEAL, 1, cv2.LINE_AA)
    anomalies, details = [], []
    for r in range(rows):
        for c in range(cols):
            lscore, ldiff = evidence(light_cells, r, c, config.luma_deviation)
            dscore, ddiff = evidence(depth_cells, r, c, config.depth_deviation)
            cell = [r + 1, c + 1]
            if max(lscore, dscore) < 1.0:
                continue
            anomalies.append(cell)
            bbox = [xs[c], ys[r], xs[c + 1], ys[r + 1]]
            details.append({"cell": cell, "bbox_pixels": bbox,
                            "luma_delta": round(ldiff, 5),
                            "depth_delta": round(ddiff, 5) if np.isfinite(depth_cells[r, c]) else None,
                            "luma_score": round(lscore, 4), "depth_score": round(dscore, 4)})
            x0, y0, x1, y1 = bbox
            fill = overlay[y0:y1, x0:x1]
            fill[:] = cv2.addWeighted(fill, 0.70, np.full_like(fill, RED), 0.30, 0)
            cv2.rectangle(overlay, (x0, y0), (x1, y1), RED, 2, cv2.LINE_AA)
            _label(overlay, f"R{r+1} C{c+1}", (x0 + 4, min(y1 - 3, y0 + 22)), RED)

    status = "ok" if rows * cols >= 4 else "insufficient_cell_peers"
    return _result("grid", overlay, status=status, rows=rows, cols=cols,
                   row_boundaries=ys, col_boundaries=xs, anomalous_cells=anomalies, cell_evidence=details,
                   depth_available=bool(np.any(np.isfinite(depth_cells))))


def _patch_bbox(box, grid_shape, image_shape):
    x, y, width, height = map(int, box)
    gh, gw = grid_shape
    h, w = image_shape
    normalized = [x / gw, y / gh, (x + width) / gw, (y + height) / gh]
    pixels = [int(np.floor(normalized[0] * w)), int(np.floor(normalized[1] * h)),
              int(np.ceil(normalized[2] * w)), int(np.ceil(normalized[3] * h))]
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
    return np.clip((a + b) * 0.5, 0, 1)


def _local_novelty(features, component):
    h, w = component.shape
    scores = []
    for y, x in zip(*np.where(component)):
        ys, xs = slice(max(0, y - 1), y + 2), slice(max(0, x - 1), x + 2)
        neighbors = features[ys, xs][~component[ys, xs]]
        if len(neighbors) < 2:
            continue
        scores.append(float(np.median(1 - (neighbors @ features[y, x]))))
    return float(np.median(scores)) if scores else None


def analyze_symmetry(image_bgr, dinov2_patch_grid, *, config=SymmetryConfig()):
    """Mirror the semantic patch grid; use spatial tolerance and component evidence."""
    overlay = _canvas(image_bgr)
    h, w = overlay.shape[:2]
    features = np.asarray(dinov2_patch_grid, dtype=np.float32)
    if features.ndim != 3 or min(features.shape) < 1 or features.shape[1] < 2:
        raise ValueError("dinov2_patch_grid must be H_p×W_p×C with W_p >= 2")
    if not np.all(np.isfinite(features)):
        raise ValueError("DINOv2 patches must be finite")
    gh, gw, _ = features.shape
    norms = np.linalg.norm(features, axis=2, keepdims=True)
    if not np.all(norms > 1e-10):
        result = _result("symmetry", overlay, status="invalid_patch_vectors",
                         symmetry_score=None, anomaly_bbox=None, anomaly_side=None)
        result["heatmap"] = np.zeros((h, w), dtype=np.float32)
        return result
    features = features / norms
    half = gw // 2
    left, right = features[:, :half], features[:, -half:][:, ::-1]
    distances = _local_distances(left, right, config.shift_tolerance_patches, config.shift_penalty)
    symmetry_score = round(float(1 - np.mean(distances)), 6)
    typical = np.median(distances)
    mad = np.median(np.abs(distances - typical))
    threshold = float(max(config.anomaly_threshold, typical + config.anomaly_mad_multiplier * 1.4826 * mad))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((distances >= threshold).astype(np.uint8), connectivity=8)
    choices = []
    for i in range(1, count):
        size = int(stats[i, cv2.CC_STAT_AREA])
        if size >= config.min_region_patches:
            choices.append((float(np.sum(distances[labels == i])) / np.sqrt(size), size, i))

    patch_heatmap = np.zeros((gh, gw), dtype=np.float32)
    patch_heatmap[:, :half] = distances
    patch_heatmap[:, -half:] = distances[:, ::-1]
    # Fixed scaling keeps heat intensities comparable across different inputs.
    heatmap = cv2.resize(patch_heatmap, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    metrics = dict(status="ok", symmetry_score=symmetry_score, anomaly_side=None, anomaly_bbox=None,
                   candidate_bboxes={}, patch_grid_shape=[gh, gw], heatmap_threshold=round(threshold, 6))
    if choices:
        _, _, index = max(choices)
        component = labels == index
        x, y, bx, by, _ = map(int, stats[index])
        boxes = {"left": _patch_bbox((x, y, bx, by), (gh, gw), (h, w)),
                 "right": _patch_bbox((gw - x - bx, y, bx, by), (gh, gw), (h, w))}
        novelty_l, novelty_r = _local_novelty(left, component), _local_novelty(right, component)
        if novelty_l is not None and novelty_r is not None and abs(novelty_l - novelty_r) >= config.side_margin:
            side = "left" if novelty_l > novelty_r else "right"
            metrics.update(anomaly_side=side, anomaly_bbox=boxes[side])
            to_draw = {side: boxes[side]}
        else:
            # Pairwise symmetry alone cannot establish which side deviates.
            metrics.update(status="ambiguous_anomaly_side")
            to_draw = boxes
        metrics["candidate_bboxes"] = boxes
        for side, box in to_draw.items():
            x0, y0, x1, y1 = box["pixels"]
            cv2.rectangle(overlay, (x0, y0), (min(w - 1, x1), min(h - 1, y1)), RED, 2, cv2.LINE_AA)
            _label(overlay, side.upper() if metrics["anomaly_side"] else "CANDIDATE",
                   (x0 + 3, min(h - 3, max(17, y0 - 4))), RED)
    result = _result("symmetry", overlay, **metrics)
    result["heatmap"] = heatmap
    return result


def _disk_candidates(gray, config):
    h, w = gray.shape
    min_side = min(h, w)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.1)
    edges = cv2.Canny(smooth, 55, 120)
    dt = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    lower = max(5, round(config.min_radius_fraction * min_side))
    upper = max(lower + 1, round(config.max_radius_fraction * min_side))
    circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, 1.4, min_side * 0.13,
                               param1=110, param2=29, minRadius=lower, maxRadius=upper)
    candidates = []
    if circles is not None:
        candidates.extend(((float(x), float(y)), (float(r), float(r)), 0.0) for x, y, r in circles[0])
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:48]:
        if len(contour) < 5 or cv2.contourArea(contour) < pi * lower ** 2 * 0.5:
            continue
        (x, y), (a, b), angle = cv2.fitEllipse(contour)
        a, b = a / 2, b / 2
        if (lower <= min(a, b) <= max(a, b) <= upper * 1.18
                and min(a, b) / max(a, b) >= config.min_ellipse_ratio):
            candidates.append(((x, y), (a, b), angle))

    theta = np.linspace(0, 2 * pi, 120, endpoint=False)
    scored = []
    for (cx, cy), (a, b), angle in candidates:
        rad = radians(angle)
        xa, ya = a * np.cos(theta), b * np.sin(theta)
        sx = np.rint(cx + xa * cos(rad) - ya * sin(rad)).astype(np.int32)
        sy = np.rint(cy + xa * sin(rad) + ya * cos(rad)).astype(np.int32)
        valid = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        near = int(np.sum(dt[sy[valid], sx[valid]] <= max(2.5, min(a, b) * 0.016)))
        support = near / len(theta)
        if support >= config.min_rim_support:
            center_distance = hypot(cx - w / 2, cy - h / 2) / min_side
            score = support + 0.27 * np.sqrt(a * b) / min_side - 0.09 * center_distance
            scored.append((score, (cx, cy), (a, b), angle, support))
    disk = max(scored, key=lambda v: v[0])[1:] if scored else None
    return disk, edges


def _angular_difference(a, b):
    return abs((a - b + 180) % 360 - 180)


def analyze_circle_angle(image_bgr, lines, *, config=CircleConfig()):
    """Fit a dominant disk and score non-diametric lines radiating from its center."""
    overlay = _canvas(image_bgr)
    h, w = overlay.shape[:2]
    scale = min(1.0, config.max_detection_side / max(h, w))
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    gray = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
    if size != (w, h):
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    disk, edges = _disk_candidates(gray, config)
    metrics = dict(status="disk_not_found", center=None, radius_px=None, angle_deg=None, caesar_shift=None)
    if disk is None:
        return _result("circle", overlay, **metrics)

    (cx, cy), (a, b), orient, support = disk
    radius = float(np.sqrt(a * b))
    metrics.update(status="pointer_not_found", center=[round(cx / scale, 3), round(cy / scale, 3)],
                   radius_px=round(radius / scale, 3), disk_rim_support=round(support, 4))
    disk_center = (round(cx / scale), round(cy / scale))
    cv2.ellipse(overlay, disk_center, (round(a / scale), round(b / scale)), orient, 0, 360,
                TEAL, 2, cv2.LINE_AA)
    cv2.circle(overlay, disk_center, 3, INK, -1, cv2.LINE_AA)
    # Include a conventional pointer detector in case wireframe inference misses thin hands.
    detected = cv2.HoughLinesP(edges, 1.0, pi / 180, threshold=max(12, round(radius * 0.15)),
                               minLineLength=max(6, round(radius * config.min_pointer_fraction)),
                               maxLineGap=max(2, round(radius * 0.08)))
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
        # Reject lines extending substantially both ways through the disk center.
        if min(float(p @ direction), float(q @ direction)) < -0.16 * radius:
            continue
        # Endpoint angle is slightly more stable than line angle near thick pointer edges.
        angle = degrees(atan2(float(far[0]), -float(far[1]))) % 360
        score = radial_extent + 0.37 * length / radius - 0.50 * lateral / radius
        scored.append((score, angle, far))
    if not scored:
        return _result("circle", overlay, **metrics)
    score, angle, far = max(scored, key=lambda v: v[0])
    competitor = max((s for s, other, _ in scored
                      if _angular_difference(other, angle) > config.pointer_merge_degrees), default=0)
    if competitor >= score * config.ambiguity_ratio:
        metrics["status"] = "ambiguous_pointer"
        return _result("circle", overlay, **metrics)
    angle = round(angle, 4) % 360
    shift = int(round(angle / 30)) % 26
    tip = (round((cx + far[0]) / scale), round((cy + far[1]) / scale))
    cv2.arrowedLine(overlay, disk_center, tip, RED, 2, cv2.LINE_AA, tipLength=0.14)
    cv2.line(overlay, disk_center, (disk_center[0], max(0, round((cy - radius) / scale))), INK, 1, cv2.LINE_AA)
    _label(overlay, f"{angle:.1f} deg | shift {shift}", (max(4, disk_center[0] - 42), max(17, disk_center[1] - 12)), RED)
    metrics.update(status="ok", angle_deg=angle, caesar_shift=shift, pointer_tip=list(tip))
    return _result("circle", overlay, **metrics)


def analyze_perspective(image_bgr, lines, *, config=PerspectiveConfig()):
    """Vote with moderate-angle line intersections, then refit inliers by weighted least squares."""
    overlay = _canvas(image_bgr)
    h, w = overlay.shape[:2]
    unit = max(h, w)
    origin = np.array([(w - 1) / 2, (h - 1) / 2])
    source = []
    for x1, y1, x2, y2, length in _valid_lines(lines):
        angle = degrees(atan2(y2 - y1, x2 - x1)) % 180
        if (length < config.min_line_fraction * unit
                or min(angle, 180 - angle, abs(angle - 90)) <= config.axis_exclusion_deg):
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
        if any(min(abs(angle - other), 180 - abs(angle - other)) < 1.25
               and abs(offset - d) < 0.004 for _, other, _, d in picked):
            continue
        picked.append(record)
        if len(picked) >= config.max_lines:
            break

    metrics = dict(status="insufficient_convergence", vanishing_point=None,
                   inside_image=None, candidate_lines=len(picked), inlier_count=0)
    if len(picked) < config.min_inliers:
        return _result("perspective", overlay, **metrics)
    weights = np.array([min(p[0], 0.65) for p in picked])
    normals = np.asarray([p[2] for p in picked])
    offsets = np.asarray([p[3] for p in picked])
    threshold = max(2.5 / unit, config.inlier_fraction)
    min_det = sin(radians(config.min_pair_angle_deg))

    def agreement(vp):
        errors = np.abs(normals @ vp - offsets)
        mask = errors < threshold
        vote = float(np.sum(weights[mask] * (1 - (errors[mask] / threshold) ** 2)))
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

    pixel = point * unit + origin
    vx, vy = map(float, pixel)
    inside = 0 <= vx < w and 0 <= vy < h
    for n, d in zip(normals[mask], offsets[mask]):
        center = n * d * unit + origin
        along = np.array([-n[1], n[0]]) * (unit * 8)
        p1, p2 = (tuple(map(int, center - along)), tuple(map(int, center + along)))
        hit, first, last = cv2.clipLine((0, 0, w, h), p1, p2)
        if hit:
            cv2.line(overlay, first, last, TEAL, 1, cv2.LINE_AA)
    ip = (int(round(vx)), int(round(vy)))
    marker = max(12, min(50, min(h, w) // 10))
    if inside:
        cv2.drawMarker(overlay, ip, RED, markerType=cv2.MARKER_CROSS, markerSize=marker, thickness=2, line_type=cv2.LINE_AA)
        cv2.circle(overlay, ip, marker // 3, RED, 1, cv2.LINE_AA)
    else:
        hit, first, last = cv2.clipLine((0, 0, w, h), tuple(map(int, origin)), ip)
        if hit:
            cv2.arrowedLine(overlay, first, last, RED, 2, cv2.LINE_AA, tipLength=0.14)
        _label(overlay, "VP OFF-FRAME", (8, min(24, h - 2)), RED)
    metrics.update(status="ok", vanishing_point=[round(vx, 3), round(vy, 3)],
                   inside_image=bool(inside), inlier_count=int(np.sum(mask)),
                   median_residual_px=round(-rank[2] * unit, 3))
    return _result("perspective", overlay, **metrics)
