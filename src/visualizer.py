"""Render a high-contrast 2x2 engineering diagnostic contact sheet without font downloads."""
from __future__ import annotations

import cv2
import numpy as np

# High-contrast dark-slate palette tuned for projector visibility.
BACKGROUND = (18, 20, 24)
PANEL = (30, 33, 40)
HEADER = (42, 47, 57)
BORDER = (86, 96, 112)
INK = (248, 250, 252)
MUTED = (206, 214, 224)
ACCENT = (88, 232, 255)      # Bright cyan-gold accent (BGR)
WIRE_COLOR = (90, 238, 255)  # Vivid yellow-cyan wireframe (BGR)
OK_COLOR = (108, 238, 128)   # Bright emerald green (BGR)
WARN_COLOR = (72, 168, 255)  # Bright amber-orange (BGR)

GUTTER = 16
TOP_BAR = 51
HEADER_HEIGHT = 50
CELL_WIDTH = 640
CELL_HEIGHT = 410

TITLES = (
    "Original Input",
    "Wireframe & Cipher Overlay",
    "3D Depth (Depth Anything V2)",
    "DINOv2 Symmetry Anomaly Heatmap",
)


def _text(canvas, value, origin, *, scale=0.60, color=INK, thickness=1):
    cv2.putText(
        canvas,
        value,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _layer(gray, size):
    values = np.asarray(gray, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Diagnostic maps must be nonempty finite 2-D arrays")
    values = np.clip(values, 0.0, 1.0)
    return cv2.resize(values, size, interpolation=cv2.INTER_LINEAR)


def _wireframe(image_bgr, overlay_bgr, lines):
    if overlay_bgr.shape != image_bgr.shape:
        raise ValueError("Overlay must match the source image shape")
    height, width = image_bgr.shape[:2]
    ink = image_bgr.copy()
    line_thickness = 2 if max(height, width) >= 480 else 1
    for line in lines:
        if len(line) != 4 or not np.isfinite(line).all():
            continue
        x1, y1, x2, y2 = (int(round(float(v))) for v in line)
        visible, start, end = cv2.clipLine((0, 0, width, height), (x1, y1), (x2, y2))
        if visible:
            cv2.line(ink, start, end, WIRE_COLOR, line_thickness, cv2.LINE_AA)
    result = cv2.addWeighted(image_bgr, 0.45, ink, 0.55, 0)
    annotation = np.any(overlay_bgr != image_bgr, axis=2)
    result[annotation] = overlay_bgr[annotation]
    return result


def _draw_colorbar(cell, colormap: int, low_label: str, high_label: str) -> None:
    bar_w, bar_h = 128, 10
    x1 = CELL_WIDTH - 16
    x0 = x1 - bar_w
    y0 = CELL_HEIGHT - 24
    grad = np.linspace(0, 255, bar_w, dtype=np.uint8)[None, :]
    bar = cv2.applyColorMap(np.repeat(grad, bar_h, axis=0), colormap)
    cell[y0:y0 + bar_h, x0:x1] = bar
    cv2.rectangle(cell, (x0 - 1, y0 - 1), (x1, y0 + bar_h), BORDER, 1, cv2.LINE_AA)
    _text(cell, low_label, (x0 - 44, y0 + bar_h), scale=0.44, color=MUTED, thickness=1)
    _text(cell, high_label, (x1 - 28, y0 - 4), scale=0.42, color=MUTED, thickness=1)


def _make_panel(image, title, number, note, *, colorbar: tuple[int, str, str] | None = None):
    cell = np.full((CELL_HEIGHT, CELL_WIDTH, 3), PANEL, np.uint8)
    cell[:HEADER_HEIGHT] = HEADER
    cv2.rectangle(cell, (0, 0), (CELL_WIDTH - 1, CELL_HEIGHT - 1), BORDER, 1, cv2.LINE_AA)
    cv2.line(cell, (0, HEADER_HEIGHT - 1), (CELL_WIDTH - 1, HEADER_HEIGHT - 1), BORDER, 1, cv2.LINE_AA)

    # Number badge
    cv2.rectangle(cell, (12, 11), (48, 39), ACCENT, -1, cv2.LINE_AA)
    _text(cell, f"{number:02d}", (16, 32), scale=0.64, color=(16, 18, 22), thickness=2)
    _text(cell, title, (60, 32), scale=0.70, color=INK, thickness=2)

    if image is None:
        _text(cell, "NOT RUN / UNAVAILABLE", (32, 186), scale=0.95, color=INK, thickness=2)
        _text(cell, note, (32, 224), scale=0.56, color=MUTED, thickness=1)
        return cell

    height, width = image.shape[:2]
    available_height = CELL_HEIGHT - HEADER_HEIGHT - 46
    factor = min((CELL_WIDTH - 24) / width, available_height / height)
    box = (max(1, int(width * factor)), max(1, int(height * factor)))
    thumb = cv2.resize(
        image, box, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    )
    x = (CELL_WIDTH - box[0]) // 2
    y = HEADER_HEIGHT + 8 + (available_height - box[1]) // 2
    cell[y:y + box[1], x:x + box[0]] = thumb
    cv2.rectangle(cell, (x, y), (x + box[0] - 1, y + box[1] - 1), (64, 72, 84), 1, cv2.LINE_AA)
    _text(cell, note, (14, CELL_HEIGHT - 13), scale=0.50, color=MUTED, thickness=1)
    if colorbar is not None:
        _draw_colorbar(cell, *colorbar)
    return cell


def make_diagnostic(
    image_bgr,
    overlay_bgr,
    lines,
    depth_map,
    symmetry_heatmap,
    *,
    mode,
    line_backend,
    reliable: bool | None = None,
):
    """Return 1328x919 BGR raster; missing/skipped model outputs are clearly labeled."""
    height, width = image_bgr.shape[:2]
    size = (width, height)
    wire = _wireframe(image_bgr, overlay_bgr, lines)
    depth = (
        None
        if depth_map is None
        else cv2.applyColorMap(
            np.rint(_layer(depth_map, size) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
        )
    )
    anomaly = None
    if symmetry_heatmap is not None:
        delta = _layer(symmetry_heatmap, size)
        display = np.clip(delta / np.float32(0.25), 0.0, 1.0)
        colors = cv2.applyColorMap(np.rint(display * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        alpha = np.clip(display[..., None] * np.float32(0.74), 0.0, 0.78)
        anomaly = np.rint(image_bgr * (1.0 - alpha) + colors * alpha).astype(np.uint8)

    panels = (image_bgr, wire, depth, anomaly)
    notes = (
        f"{width} x {height} px  |  EXIF-oriented RGB",
        f"MODE: {mode.upper()}  |  {len(lines)} lines  |  {line_backend}",
        "Relative depth (non-metric)" if depth is not None else "Skipped in this mode or unavailable",
        "Cosine delta (0.00 - 0.25)" if anomaly is not None else "Skipped in this mode or unavailable",
    )
    colorbars = (
        None,
        None,
        (cv2.COLORMAP_INFERNO, "FAR", "NEAR") if depth is not None else None,
        (cv2.COLORMAP_MAGMA, "0.00", "0.25") if anomaly is not None else None,
    )

    canvas_h = 2 * CELL_HEIGHT + 3 * GUTTER + TOP_BAR
    canvas_w = 2 * CELL_WIDTH + 3 * GUTTER
    canvas = np.full((canvas_h, canvas_w, 3), BACKGROUND, np.uint8)
    _text(canvas, "CITY GEO PUZZLE  //  VISUAL GEOMETRY DIAGNOSTIC", (GUTTER, 35), scale=0.82, color=INK, thickness=2)

    badge_text = f"MODE: {mode.upper()}"
    badge_color = ACCENT
    if reliable is True:
        badge_text = f"{badge_text}  |  RELIABLE"
        badge_color = OK_COLOR
    elif reliable is False:
        badge_text = f"{badge_text}  |  CHECK WARNINGS"
        badge_color = WARN_COLOR
    (tw, _), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.66, 2)
    _text(canvas, badge_text, (canvas_w - GUTTER - tw, 35), scale=0.66, color=badge_color, thickness=2)

    for i, (panel, title, note, cbar) in enumerate(zip(panels, TITLES, notes, colorbars)):
        y = TOP_BAR + GUTTER + (i // 2) * (CELL_HEIGHT + GUTTER)
        x = GUTTER + (i % 2) * (CELL_WIDTH + GUTTER)
        canvas[y:y + CELL_HEIGHT, x:x + CELL_WIDTH] = _make_panel(
            panel, title, i + 1, note, colorbar=cbar
        )
    return canvas
