"""Render a consistent engineering contact sheet without font downloads."""
from __future__ import annotations

import cv2
import numpy as np

BACKGROUND = (26, 22, 18)
PANEL = (40, 34, 28)
HEADER = (53, 43, 34)
INK = (240, 237, 230)
MUTED = (185, 174, 158)
ACCENT = (195, 212, 88)
WIRE_COLOR = (224, 212, 96)
GUTTER = 16
HEADER_HEIGHT = 51
CELL_WIDTH = 640
CELL_HEIGHT = 410

TITLES = (
    "Original Input",
    "Wireframe & Cipher Overlay",
    "3D Depth (Depth Anything V2)",
    "DINOv2 Symmetry Anomaly Heatmap",
)

def _text(canvas, value, origin, *, scale=0.56, color=INK, thickness=1):
    cv2.putText(canvas, value, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)

def _layer(gray, size):
    values = np.asarray(gray, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Diagnostic maps must be nonempty finite 2-D arrays")
    values = np.clip(values, 0, 1)
    return cv2.resize(values, size, interpolation=cv2.INTER_LINEAR)

def _wireframe(image_bgr, overlay_bgr, lines):
    if overlay_bgr.shape != image_bgr.shape:
        raise ValueError("Overlay must match the source image shape")
    height, width = image_bgr.shape[:2]
    ink = image_bgr.copy()
    for line in lines:
        if len(line) != 4 or not np.isfinite(line).all():
            continue
        x1, y1, x2, y2 = (int(round(float(v))) for v in line)
        visible, start, end = cv2.clipLine((0, 0, width, height), (x1, y1), (x2, y2))
        if visible:
            cv2.line(ink, start, end, WIRE_COLOR, 1, cv2.LINE_AA)
    result = cv2.addWeighted(image_bgr, 0.52, ink, 0.48, 0)
    annotation = np.any(overlay_bgr != image_bgr, axis=2)
    result[annotation] = overlay_bgr[annotation]
    return result

def _make_panel(image, title, number, note):
    cell = np.full((CELL_HEIGHT, CELL_WIDTH, 3), PANEL, np.uint8)
    cell[:HEADER_HEIGHT] = HEADER
    cell[HEADER_HEIGHT - 1] = (81, 66, 51)
    _text(cell, f"{number:02d}", (16, 31), color=ACCENT, thickness=2)
    _text(cell, title, (53, 31), scale=0.63, thickness=1)
    if image is None:
        _text(cell, "NOT AVAILABLE", (28, 153), scale=1.05, color=INK, thickness=2)
        _text(cell, note, (30, 188), color=MUTED)
        return cell
    height, width = image.shape[:2]
    available_height = CELL_HEIGHT - HEADER_HEIGHT - 44
    factor = min((CELL_WIDTH - 28) / width, available_height / height)
    box = (max(1, int(width * factor)), max(1, int(height * factor)))
    thumb = cv2.resize(image, box, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    x = (CELL_WIDTH - box[0]) // 2
    y = HEADER_HEIGHT + 9 + (available_height - box[1]) // 2
    cell[y:y + box[1], x:x + box[0]] = thumb
    _text(cell, note, (15, CELL_HEIGHT - 13), scale=0.47, color=MUTED)
    return cell

def make_diagnostic(image_bgr, overlay_bgr, lines, depth_map, symmetry_heatmap, *,
                    mode, line_backend):
    """Return BGR raster; missing model outputs are visibly distinguished."""
    height, width = image_bgr.shape[:2]
    size = (width, height)
    wire = _wireframe(image_bgr, overlay_bgr, lines)
    depth = None if depth_map is None else cv2.applyColorMap(
        np.rint(_layer(depth_map, size) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    anomaly = None
    if symmetry_heatmap is not None:
        delta = _layer(symmetry_heatmap, size)
        # Fixed, auditable gain makes small cosine distances visible without
        # pretending that the per-image maximum is always a serious anomaly.
        display = np.clip(delta / np.float32(0.25), 0, 1)
        colors = cv2.applyColorMap(np.rint(display * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        alpha = display[..., None] * np.float32(0.67)
        anomaly = np.rint(image_bgr * (1 - alpha) + colors * alpha).astype(np.uint8)
    panels = (image_bgr, wire, depth, anomaly)
    notes = (
        f"{width} x {height} px   /   EXIF-corrected source",
        f"{mode.upper()}   /   {len(lines)} lines   /   {line_backend}",
        "Relative depth only; not metric distance" if depth is not None else "Depth weights disabled or unavailable",
        "Local cosine distance  /  display range 0.00 - 0.25" if anomaly is not None else "DINOv2 weights disabled or unavailable",
    )
    canvas = np.full((2 * CELL_HEIGHT + 3 * GUTTER + 51, 2 * CELL_WIDTH + 3 * GUTTER, 3),
                     BACKGROUND, np.uint8)
    _text(canvas, "CITY GEO PUZZLE  /  VISUAL GEOMETRY", (GUTTER, 35), scale=0.79, thickness=2)
    _text(canvas, "DIAGNOSTIC  /  01", (2 * CELL_WIDTH - 133, 34), color=ACCENT)
    for i, (panel, title, note) in enumerate(zip(panels, TITLES, notes)):
        y = 51 + GUTTER + i // 2 * (CELL_HEIGHT + GUTTER)
        x = GUTTER + i % 2 * (CELL_WIDTH + GUTTER)
        canvas[y:y + CELL_HEIGHT, x:x + CELL_WIDTH] = _make_panel(panel, title, i + 1, note)
    return canvas
