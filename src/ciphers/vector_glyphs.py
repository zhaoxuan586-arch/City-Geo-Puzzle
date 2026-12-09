"""Pure mathematical architectural-blueprint vector stroke font (A-Z, 0-9).

Every glyph is defined purely as normalized line segments `(x1, y1, x2, y2)` inside
the unit box `[0.0, 1.0] x [0.0, 1.0]` (origin top-left, x right, y down).
Used to render secret passwords as pure SVG geometric `<line>` primitives so no
plaintext `<text>` or `<p>` ever appears in the puzzle HTML DOM.
"""
from __future__ import annotations

from typing import Sequence

Segment = tuple[float, float, float, float]

# Architectural chamfered-geometric stroke definitions for A-Z and 0-9.
# Each tuple is (x1, y1, x2, y2) in normalized [0, 1] x [0, 1] glyph coordinates.
GLYPH_STROKES: dict[str, tuple[Segment, ...]] = {
    "A": (
        (0.05, 1.00, 0.50, 0.00),
        (0.50, 0.00, 0.95, 1.00),
        (0.22, 0.64, 0.78, 0.64),
    ),
    "B": (
        (0.10, 0.00, 0.10, 1.00),
        (0.10, 0.00, 0.72, 0.00),
        (0.72, 0.00, 0.88, 0.14),
        (0.88, 0.14, 0.88, 0.34),
        (0.88, 0.34, 0.72, 0.48),
        (0.10, 0.48, 0.72, 0.48),
        (0.72, 0.48, 0.92, 0.62),
        (0.92, 0.62, 0.92, 0.86),
        (0.92, 0.86, 0.74, 1.00),
        (0.10, 1.00, 0.74, 1.00),
    ),
    "C": (
        (0.90, 0.18, 0.72, 0.00),
        (0.72, 0.00, 0.28, 0.00),
        (0.28, 0.00, 0.10, 0.18),
        (0.10, 0.18, 0.10, 0.82),
        (0.10, 0.82, 0.28, 1.00),
        (0.28, 1.00, 0.72, 1.00),
        (0.72, 1.00, 0.90, 0.82),
    ),
    "D": (
        (0.10, 0.00, 0.10, 1.00),
        (0.10, 0.00, 0.66, 0.00),
        (0.66, 0.00, 0.90, 0.22),
        (0.90, 0.22, 0.90, 0.78),
        (0.90, 0.78, 0.66, 1.00),
        (0.10, 1.00, 0.66, 1.00),
    ),
    "E": (
        (0.12, 0.00, 0.12, 1.00),
        (0.12, 0.00, 0.90, 0.00),
        (0.12, 0.50, 0.76, 0.50),
        (0.12, 1.00, 0.90, 1.00),
    ),
    "F": (
        (0.12, 0.00, 0.12, 1.00),
        (0.12, 0.00, 0.90, 0.00),
        (0.12, 0.50, 0.74, 0.50),
    ),
    "G": (
        (0.90, 0.18, 0.72, 0.00),
        (0.72, 0.00, 0.28, 0.00),
        (0.28, 0.00, 0.10, 0.18),
        (0.10, 0.18, 0.10, 0.82),
        (0.10, 0.82, 0.28, 1.00),
        (0.28, 1.00, 0.74, 1.00),
        (0.74, 1.00, 0.90, 0.84),
        (0.90, 0.84, 0.90, 0.52),
        (0.52, 0.52, 0.90, 0.52),
    ),
    "H": (
        (0.12, 0.00, 0.12, 1.00),
        (0.88, 0.00, 0.88, 1.00),
        (0.12, 0.50, 0.88, 0.50),
    ),
    "I": (
        (0.22, 0.00, 0.78, 0.00),
        (0.50, 0.00, 0.50, 1.00),
        (0.22, 1.00, 0.78, 1.00),
    ),
    "J": (
        (0.22, 0.00, 0.86, 0.00),
        (0.74, 0.00, 0.74, 0.80),
        (0.74, 0.80, 0.56, 1.00),
        (0.56, 1.00, 0.26, 1.00),
        (0.26, 1.00, 0.10, 0.82),
    ),
    "K": (
        (0.12, 0.00, 0.12, 1.00),
        (0.88, 0.00, 0.12, 0.54),
        (0.36, 0.39, 0.90, 1.00),
    ),
    "L": (
        (0.14, 0.00, 0.14, 1.00),
        (0.14, 1.00, 0.90, 1.00),
    ),
    "M": (
        (0.08, 1.00, 0.08, 0.00),
        (0.08, 0.00, 0.50, 0.56),
        (0.50, 0.56, 0.92, 0.00),
        (0.92, 0.00, 0.92, 1.00),
    ),
    "N": (
        (0.12, 1.00, 0.12, 0.00),
        (0.12, 0.00, 0.88, 1.00),
        (0.88, 1.00, 0.88, 0.00),
    ),
    "O": (
        (0.28, 0.00, 0.72, 0.00),
        (0.72, 0.00, 0.90, 0.18),
        (0.90, 0.18, 0.90, 0.82),
        (0.90, 0.82, 0.72, 1.00),
        (0.72, 1.00, 0.28, 1.00),
        (0.28, 1.00, 0.10, 0.82),
        (0.10, 0.82, 0.10, 0.18),
        (0.10, 0.18, 0.28, 0.00),
    ),
    "P": (
        (0.12, 0.00, 0.12, 1.00),
        (0.12, 0.00, 0.74, 0.00),
        (0.74, 0.00, 0.90, 0.14),
        (0.90, 0.14, 0.90, 0.40),
        (0.90, 0.40, 0.74, 0.54),
        (0.12, 0.54, 0.74, 0.54),
    ),
    "Q": (
        (0.28, 0.00, 0.72, 0.00),
        (0.72, 0.00, 0.90, 0.18),
        (0.90, 0.18, 0.90, 0.78),
        (0.90, 0.78, 0.70, 0.96),
        (0.70, 0.96, 0.28, 0.96),
        (0.28, 0.96, 0.10, 0.78),
        (0.10, 0.78, 0.10, 0.18),
        (0.10, 0.18, 0.28, 0.00),
        (0.58, 0.70, 0.94, 1.00),
    ),
    "R": (
        (0.12, 0.00, 0.12, 1.00),
        (0.12, 0.00, 0.74, 0.00),
        (0.74, 0.00, 0.90, 0.14),
        (0.90, 0.14, 0.90, 0.38),
        (0.90, 0.38, 0.74, 0.52),
        (0.12, 0.52, 0.74, 0.52),
        (0.54, 0.52, 0.90, 1.00),
    ),
    "S": (
        (0.88, 0.16, 0.72, 0.00),
        (0.72, 0.00, 0.26, 0.00),
        (0.26, 0.00, 0.10, 0.16),
        (0.10, 0.16, 0.10, 0.34),
        (0.10, 0.34, 0.26, 0.48),
        (0.26, 0.48, 0.74, 0.52),
        (0.74, 0.52, 0.90, 0.66),
        (0.90, 0.66, 0.90, 0.84),
        (0.90, 0.84, 0.74, 1.00),
        (0.74, 1.00, 0.26, 1.00),
        (0.26, 1.00, 0.10, 0.84),
    ),
    "T": (
        (0.06, 0.00, 0.94, 0.00),
        (0.50, 0.00, 0.50, 1.00),
    ),
    "U": (
        (0.12, 0.00, 0.12, 0.80),
        (0.12, 0.80, 0.30, 1.00),
        (0.30, 1.00, 0.70, 1.00),
        (0.70, 1.00, 0.88, 0.80),
        (0.88, 0.80, 0.88, 0.00),
    ),
    "V": (
        (0.08, 0.00, 0.50, 1.00),
        (0.50, 1.00, 0.92, 0.00),
    ),
    "W": (
        (0.05, 0.00, 0.24, 1.00),
        (0.24, 1.00, 0.50, 0.44),
        (0.50, 0.44, 0.76, 1.00),
        (0.76, 1.00, 0.95, 0.00),
    ),
    "X": (
        (0.10, 0.00, 0.90, 1.00),
        (0.90, 0.00, 0.10, 1.00),
    ),
    "Y": (
        (0.08, 0.00, 0.50, 0.50),
        (0.92, 0.00, 0.50, 0.50),
        (0.50, 0.50, 0.50, 1.00),
    ),
    "Z": (
        (0.10, 0.00, 0.90, 0.00),
        (0.90, 0.00, 0.10, 1.00),
        (0.10, 1.00, 0.90, 1.00),
    ),
    "0": (
        (0.26, 0.00, 0.74, 0.00),
        (0.74, 0.00, 0.90, 0.18),
        (0.90, 0.18, 0.90, 0.82),
        (0.90, 0.82, 0.74, 1.00),
        (0.74, 1.00, 0.26, 1.00),
        (0.26, 1.00, 0.10, 0.82),
        (0.10, 0.82, 0.10, 0.18),
        (0.10, 0.18, 0.26, 0.00),
        (0.20, 0.84, 0.80, 0.16),
    ),
    "1": (
        (0.26, 0.20, 0.52, 0.00),
        (0.52, 0.00, 0.52, 1.00),
        (0.22, 1.00, 0.82, 1.00),
    ),
    "2": (
        (0.12, 0.20, 0.28, 0.00),
        (0.28, 0.00, 0.74, 0.00),
        (0.74, 0.00, 0.90, 0.16),
        (0.90, 0.16, 0.90, 0.36),
        (0.90, 0.36, 0.10, 1.00),
        (0.10, 1.00, 0.90, 1.00),
    ),
    "3": (
        (0.14, 0.14, 0.28, 0.00),
        (0.28, 0.00, 0.74, 0.00),
        (0.74, 0.00, 0.90, 0.16),
        (0.90, 0.16, 0.90, 0.34),
        (0.90, 0.34, 0.72, 0.48),
        (0.38, 0.48, 0.72, 0.48),
        (0.72, 0.48, 0.90, 0.64),
        (0.90, 0.64, 0.90, 0.84),
        (0.90, 0.84, 0.74, 1.00),
        (0.74, 1.00, 0.28, 1.00),
        (0.28, 1.00, 0.12, 0.84),
    ),
    "4": (
        (0.72, 1.00, 0.72, 0.00),
        (0.72, 0.00, 0.10, 0.66),
        (0.10, 0.66, 0.92, 0.66),
    ),
    "5": (
        (0.88, 0.00, 0.14, 0.00),
        (0.14, 0.00, 0.14, 0.46),
        (0.14, 0.46, 0.72, 0.46),
        (0.72, 0.46, 0.90, 0.62),
        (0.90, 0.62, 0.90, 0.84),
        (0.90, 0.84, 0.72, 1.00),
        (0.72, 1.00, 0.26, 1.00),
        (0.26, 1.00, 0.10, 0.84),
    ),
    "6": (
        (0.84, 0.12, 0.68, 0.00),
        (0.68, 0.00, 0.30, 0.00),
        (0.30, 0.00, 0.12, 0.20),
        (0.12, 0.20, 0.12, 0.82),
        (0.12, 0.82, 0.28, 1.00),
        (0.28, 1.00, 0.74, 1.00),
        (0.74, 1.00, 0.90, 0.82),
        (0.90, 0.82, 0.90, 0.62),
        (0.90, 0.62, 0.74, 0.48),
        (0.74, 0.48, 0.12, 0.48),
    ),
    "7": (
        (0.10, 0.00, 0.90, 0.00),
        (0.90, 0.00, 0.38, 1.00),
    ),
    "8": (
        (0.26, 0.00, 0.74, 0.00),
        (0.74, 0.00, 0.88, 0.14),
        (0.88, 0.14, 0.88, 0.34),
        (0.88, 0.34, 0.74, 0.48),
        (0.26, 0.48, 0.74, 0.48),
        (0.26, 0.48, 0.12, 0.34),
        (0.12, 0.34, 0.12, 0.14),
        (0.12, 0.14, 0.26, 0.00),
        (0.74, 0.48, 0.90, 0.64),
        (0.90, 0.64, 0.90, 0.84),
        (0.90, 0.84, 0.74, 1.00),
        (0.74, 1.00, 0.26, 1.00),
        (0.26, 1.00, 0.10, 0.84),
        (0.10, 0.84, 0.10, 0.64),
        (0.10, 0.64, 0.26, 0.48),
    ),
    "9": (
        (0.16, 0.88, 0.32, 1.00),
        (0.32, 1.00, 0.70, 1.00),
        (0.70, 1.00, 0.88, 0.80),
        (0.88, 0.80, 0.88, 0.18),
        (0.88, 0.18, 0.72, 0.00),
        (0.72, 0.00, 0.26, 0.00),
        (0.26, 0.00, 0.10, 0.18),
        (0.10, 0.18, 0.10, 0.38),
        (0.10, 0.38, 0.26, 0.52),
        (0.26, 0.52, 0.88, 0.52),
    ),
}

SUPPORTED_CHARS: frozenset[str] = frozenset(GLYPH_STROKES.keys())


def get_glyph_strokes(ch: str) -> tuple[Segment, ...]:
    """Return normalized `[0,1]x[0,1]` line segments for an uppercase ASCII letter or digit."""
    key = str(ch).upper()
    if key not in GLYPH_STROKES:
        raise ValueError(f"Unsupported vector glyph character: {ch!r}")
    return GLYPH_STROKES[key]


def text_to_segments(
    text: str,
    width: float,
    height: float,
    *,
    pad_x: float = 0.08,
    pad_y: float = 0.18,
    letter_spacing: float = 0.28,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    aspect_ratio: float = 0.64,
    precision: int = 2,
) -> list[Segment]:
    """Convert an uppercase alphanumeric string into scaled `(x1, y1, x2, y2)` SVG line segments.

    Args:
        text: Input string (characters outside A-Z/0-9 are treated as spaces or skipped).
        width: Target SVG canvas width.
        height: Target SVG canvas height.
        pad_x: Fractional horizontal margin on each side (`0..0.4`).
        pad_y: Fractional vertical margin on top/bottom (`0..0.4`).
        letter_spacing: Inter-character gap as a fraction of single-glyph width.
        offset_x: Additional horizontal shift in canvas units.
        offset_y: Additional vertical shift in canvas units.
        aspect_ratio: Preferred `char_width / char_height` ratio when height-limited.
        precision: Decimal rounding precision for coordinates.

    Returns:
        List of `(x1, y1, x2, y2)` line segments in canvas pixel coordinates.
    """
    cleaned = [ch for ch in str(text).upper() if ch in GLYPH_STROKES or ch == " "]
    # Trim leading/trailing spaces
    while cleaned and cleaned[0] == " ":
        cleaned.pop(0)
    while cleaned and cleaned[-1] == " ":
        cleaned.pop()
    if not cleaned:
        return []

    n = len(cleaned)
    avail_w = max(1.0, float(width) * (1.0 - 2.0 * pad_x))
    avail_h = max(1.0, float(height) * (1.0 - 2.0 * pad_y))

    # Compute character dimensions preserving crisp architectural proportions
    total_units = n + max(0, n - 1) * letter_spacing
    char_w_by_w = avail_w / total_units
    char_h_by_h = avail_h
    char_w = min(char_w_by_w, char_h_by_h * aspect_ratio)
    char_h = min(char_h_by_h, char_w / max(0.25, aspect_ratio))

    gap = char_w * letter_spacing
    total_w = n * char_w + max(0, n - 1) * gap
    start_x = (float(width) - total_w) * 0.5 + float(offset_x)
    start_y = (float(height) - char_h) * 0.5 + float(offset_y)

    segments: list[Segment] = []
    for idx, ch in enumerate(cleaned):
        if ch == " ":
            continue
        gx = start_x + idx * (char_w + gap)
        gy = start_y
        for x1, y1, x2, y2 in GLYPH_STROKES[ch]:
            segments.append(
                (
                    round(gx + x1 * char_w, precision),
                    round(gy + y1 * char_h, precision),
                    round(gx + x2 * char_w, precision),
                    round(gy + y2 * char_h, precision),
                )
            )
    return segments


def segments_bounds(segments: Sequence[Segment]) -> tuple[float, float, float, float]:
    """Return `(min_x, min_y, max_x, max_y)` bounding box for a non-empty segment list."""
    if not segments:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [x for seg in segments for x in (seg[0], seg[2])]
    ys = [y for seg in segments for y in (seg[1], seg[3])]
    return (min(xs), min(ys), max(xs), max(ys))


__all__ = [
    "GLYPH_STROKES",
    "SUPPORTED_CHARS",
    "Segment",
    "get_glyph_strokes",
    "segments_bounds",
    "text_to_segments",
]
