"""Standalone zero-CDN dark-museum interactive HTML puzzle card generator."""
from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
import re
from typing import Any

import cv2

from src.ciphers.cryptic_visual_ciphers import BRAILLE_TABLE, PIGPEN_TABLE, SEMAPHORE_TABLE

MODE_BADGES = {
    "grid": ("网格密码", "GRID CIPHER"),
    "circle": ("圆环密码", "CIRCLE CIPHER"),
    "symmetry": ("镜像对称", "SYMMETRY CIPHER"),
    "perspective": ("透视纵深", "PERSPECTIVE CIPHER"),
    "glyph": ("象形汉字", "GLYPH RIDDLE"),
    "dual_geo": ("一图双关", "DUAL-GEO CHAIN"),
    "grand_synthesis": ("全维综合", "GRAND SYNTHESIS"),
    "puzzle_hunt": ("解谜工坊", "PUZZLE HUNT"),
}

# Compact, dependency-free pure-JS SHA-256 (works reliably over file:// URLs).
_PURE_JS_SHA256 = r"""
function sha256Hex(ascii) {
  function rightRotate(value, amount) {
    return (value >>> amount) | (value << (32 - amount));
  }
  const utf8 = unescape(encodeURIComponent(ascii));
  const maxWord = Math.pow(2, 32);
  let result = "";
  const words = [];
  const bitLength = utf8.length * 8;
  const hash = [];
  const k = [];
  let primeCounter = 0;
  const isComposite = {};
  for (let candidate = 2; primeCounter < 64; candidate++) {
    if (!isComposite[candidate]) {
      for (let i = 0; i < 313; i += candidate) isComposite[i] = candidate;
      hash[primeCounter] = (Math.pow(candidate, 0.5) * maxWord) | 0;
      k[primeCounter++] = (Math.pow(candidate, 1 / 3) * maxWord) | 0;
    }
  }
  let msg = utf8 + "\x80";
  while ((msg.length % 64) - 56) msg += "\x00";
  for (let i = 0; i < msg.length; i++) {
    const j = msg.charCodeAt(i);
    words[i >> 2] |= j << (((3 - i) % 4) * 8);
  }
  words[words.length] = (bitLength / maxWord) | 0;
  words[words.length] = bitLength;
  for (let j = 0; j < words.length; ) {
    const w = words.slice(j, (j += 16));
    const oldHash = hash.slice(0);
    for (let i = 0; i < 64; i++) {
      const w15 = w[i - 15], w2 = w[i - 2];
      const a = hash[0], e = hash[4];
      const temp1 =
        hash[7] +
        (rightRotate(e, 6) ^ rightRotate(e, 11) ^ rightRotate(e, 25)) +
        ((e & hash[5]) ^ (~e & hash[6])) +
        k[i] +
        (w[i] =
          i < 16
            ? w[i]
            : (w[i - 16] +
                (rightRotate(w15, 7) ^ rightRotate(w15, 18) ^ (w15 >>> 3)) +
                w[i - 7] +
                (rightRotate(w2, 17) ^ rightRotate(w2, 19) ^ (w2 >>> 10))) |
              0);
      const temp2 =
        (rightRotate(a, 2) ^ rightRotate(a, 13) ^ rightRotate(a, 22)) +
        ((a & hash[1]) ^ (a & hash[2]) ^ (hash[1] & hash[2]));
      hash.unshift((temp1 + temp2) | 0);
      hash[4] = (hash[4] + temp1) | 0;
      hash.pop();
    }
    for (let i = 0; i < 8; i++) hash[i] = (hash[i] + oldHash[i]) | 0;
  }
  for (let i = 0; i < 8; i++) {
    for (let j = 3; j + 1; j--) {
      const b = (hash[i] >> (j * 8)) & 255;
      result += (b < 16 ? "0" : "") + b.toString(16);
    }
  }
  return result;
}
""".strip()


def _encode_image_data_uri(
    image_path: str | Path | None,
    *,
    max_side: int = 1400,
    prefer_jpeg: bool = True,
) -> str | None:
    if not image_path:
        return None
    path = Path(image_path)
    if not path.is_file():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raw = path.read_bytes()
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    if prefer_jpeg:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        mime = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", img)
        mime = "image/png"
    if not ok:
        return None
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def _build_caesar_svg(widget_id: str) -> str:
    """Build a crisp inline SVG double-ring Caesar cipher wheel."""
    cx, cy = 150, 150
    r_outer_text = 122
    r_inner_text = 86
    outer_labels = []
    inner_labels = []
    ticks = []
    for i in range(26):
        ch = chr(ord("A") + i)
        deg = i * (360.0 / 26.0)
        rad = math.radians(deg - 90.0)
        ox = cx + r_outer_text * math.cos(rad)
        oy = cy + r_outer_text * math.sin(rad)
        ix = cx + r_inner_text * math.cos(rad)
        iy = cy + r_inner_text * math.sin(rad)
        tx1 = cx + 105 * math.cos(rad)
        ty1 = cy + 105 * math.sin(rad)
        tx2 = cx + 111 * math.cos(rad)
        ty2 = cy + 111 * math.sin(rad)
        ticks.append(f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="rgba(255,255,255,0.18)" stroke-width="1"/>')
        outer_labels.append(
            f'<text x="{ox:.1f}" y="{oy:.1f}" fill="#58e8ff" font-size="11" font-family="monospace" '
            f'font-weight="700" text-anchor="middle" dominant-baseline="central">{ch}</text>'
        )
        inner_labels.append(
            f'<text x="{ix:.1f}" y="{iy:.1f}" fill="#f3d78c" font-size="11" font-family="monospace" '
            f'font-weight="700" text-anchor="middle" dominant-baseline="central">{ch}</text>'
        )

    return (
        f'<svg class="wheel-svg" viewBox="0 0 300 300" width="276" height="276" role="img" aria-label="交互式凯撒密码转盘">'
        f'<circle cx="{cx}" cy="{cy}" r="140" fill="#10141c" stroke="rgba(88,232,255,0.35)" stroke-width="2"/>'
        f'<circle cx="{cx}" cy="{cy}" r="106" fill="#171d29" stroke="rgba(216,181,102,0.45)" stroke-width="1.5"/>'
        f'<circle cx="{cx}" cy="{cy}" r="66" fill="#0d1118" stroke="rgba(255,255,255,0.12)" stroke-width="1"/>'
        f'<polygon points="150,4 144,14 156,14" fill="#d8b566"/>'
        f'{"".join(ticks)}'
        f'<g class="outer-ring">{"".join(outer_labels)}</g>'
        f'<g class="inner-ring" data-wheel-ring="{widget_id}" style="transform-origin:150px 150px;transition:transform 0.25s cubic-bezier(.22,1,.36,1);">'
        f'{"".join(inner_labels)}'
        f'</g>'
        f'<text x="{cx}" y="{cy - 8}" fill="#98a2b3" font-size="10" text-anchor="middle">偏移量 N</text>'
        f'<text x="{cx}" y="{cy + 14}" fill="#ffffff" font-size="22" font-family="monospace" font-weight="700" '
        f'text-anchor="middle" data-wheel-shift="{widget_id}">0</text>'
        f'</svg>'
    )


def _build_clock_dial_svg(widget_id: str, dial_chars: list[str]) -> str:
    """Build an interactive 12-tick SVG circular clock dial with rotatable pointer."""
    esc = html.escape
    cx, cy = 155, 155
    r_char = 114
    r_hour = 76
    items = []
    for idx in range(12):
        hour_label = 12 if idx == 0 else idx
        ch = esc(str(dial_chars[idx])) if idx < len(dial_chars) else "?"
        deg = idx * 30.0
        rad = math.radians(deg - 90.0)
        x_ch = cx + r_char * math.cos(rad)
        y_ch = cy + r_char * math.sin(rad)
        x_hr = cx + r_hour * math.cos(rad)
        y_hr = cy + r_hour * math.sin(rad)
        items.append(
            f'<g class="dial-node" data-dial-widget="{widget_id}" data-dial-char="{ch}" data-dial-hour="{hour_label}" '
            f'style="cursor:pointer;">'
            f'<circle cx="{x_ch:.1f}" cy="{y_ch:.1f}" r="20" fill="#182030" stroke="rgba(88,232,255,0.45)" stroke-width="1.5" class="dial-node-bg"/>'
            f'<text x="{x_ch:.1f}" y="{y_ch:.1f}" fill="#ffffff" font-size="15" font-family="monospace" font-weight="700" '
            f'text-anchor="middle" dominant-baseline="central">{ch}</text>'
            f'<text x="{x_hr:.1f}" y="{y_hr:.1f}" fill="#98a2b3" font-size="10" font-family="monospace" '
            f'text-anchor="middle" dominant-baseline="central">{hour_label}</text>'
            f'</g>'
        )

    return (
        f'<svg class="wheel-svg" viewBox="0 0 310 310" width="290" height="290" role="img" aria-label="交互式12刻度星盘表盘">'
        f'<circle cx="{cx}" cy="{cy}" r="146" fill="#0f131b" stroke="rgba(216,181,102,0.42)" stroke-width="2"/>'
        f'<circle cx="{cx}" cy="{cy}" r="92" fill="#151b26" stroke="rgba(255,255,255,0.10)" stroke-width="1" stroke-dasharray="3 3"/>'
        f'{"".join(items)}'
        f'<g data-clock-hand="{widget_id}" style="transform-origin:155px 155px;transition:transform 0.25s cubic-bezier(.22,1,.36,1);">'
        f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy - 84}" stroke="#d8b566" stroke-width="3.5" stroke-linecap="round"/>'
        f'<polygon points="{cx},{cy - 92} {cx - 6},{cy - 78} {cx + 6},{cy - 78}" fill="#d8b566"/>'
        f'</g>'
        f'<circle cx="{cx}" cy="{cy}" r="7" fill="#d8b566" stroke="#0f131b" stroke-width="2"/>'
        f'</svg>'
    )


def _render_arch_symbol_svg(sym: dict[str, Any], *, size_px: int = 58) -> str:
    """Render a crisp inline SVG for Braille, Pigpen, or Semaphore symbols."""
    var = str(sym.get("variant", "pigpen"))
    if var == "braille":
        dots = list(sym.get("dots") or [0, 0, 0, 0, 0, 0])
        cells = []
        coords = [
            (17, 13), (17, 29), (17, 45),
            (37, 13), (37, 29), (37, 45),
        ]
        for i, (cx, cy) in enumerate(coords):
            on = i < len(dots) and int(dots[i]) == 1
            fill = "#ffd97d" if on else "rgba(255,255,255,0.06)"
            stroke = "#f0c050" if on else "rgba(88,232,255,0.28)"
            cells.append(
                f'<rect x="{cx - 7}" y="{cy - 6}" width="14" height="12" rx="3" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
            )
        return (
            f'<svg class="arch-sym-svg" viewBox="0 0 54 58" width="{size_px}" height="{int(size_px * 58 / 54)}" '
            f'role="img" aria-label="盲文窗格符">'
            f'<rect x="3" y="2" width="48" height="54" rx="6" fill="#0d121c" stroke="rgba(88,232,255,0.34)" stroke-width="1.4"/>'
            f'{"" .join(cells)}'
            f'</svg>'
        )
    if var == "semaphore":
        angles = list(sym.get("angles") or [0, 180])
        arms = []
        for ang in angles[:2]:
            rad = math.radians(float(ang) - 90.0)
            x2 = 28.0 + 19.0 * math.cos(rad)
            y2 = 28.0 + 19.0 * math.sin(rad)
            fx = 28.0 + 21.0 * math.cos(rad)
            fy = 28.0 + 21.0 * math.sin(rad)
            arms.append(
                f'<line x1="28" y1="28" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#58e8ff" stroke-width="2.8" stroke-linecap="round"/>'
                f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="3.2" fill="#ffd97d"/>'
            )
        ticks = []
        for deg in range(0, 360, 45):
            tr = math.radians(deg - 90.0)
            tx1 = 28.0 + 21.5 * math.cos(tr)
            ty1 = 28.0 + 21.5 * math.sin(tr)
            tx2 = 28.0 + 24.5 * math.cos(tr)
            ty2 = 28.0 + 24.5 * math.sin(tr)
            ticks.append(f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="rgba(255,255,255,0.22)" stroke-width="1"/>')
        return (
            f'<svg class="arch-sym-svg" viewBox="0 0 56 56" width="{size_px}" height="{size_px}" '
            f'role="img" aria-label="旗语双针表盘">'
            f'<circle cx="28" cy="28" r="25" fill="#0d121c" stroke="rgba(216,181,102,0.42)" stroke-width="1.5"/>'
            f'{"" .join(ticks)}'
            f'{"" .join(arms)}'
            f'<circle cx="28" cy="28" r="3" fill="#ffffff"/>'
            f'</svg>'
        )
    # Pigpen
    kind = str(sym.get("kind", "grid"))
    has_dot = bool(sym.get("dot", False))
    paths = []
    if kind == "grid":
        walls = str(sym.get("walls", ""))
        if "T" in walls:
            paths.append('<line x1="12" y1="12" x2="44" y2="12" stroke="#58e8ff" stroke-width="3" stroke-linecap="round"/>')
        if "R" in walls:
            paths.append('<line x1="44" y1="12" x2="44" y2="44" stroke="#58e8ff" stroke-width="3" stroke-linecap="round"/>')
        if "B" in walls:
            paths.append('<line x1="12" y1="44" x2="44" y2="44" stroke="#58e8ff" stroke-width="3" stroke-linecap="round"/>')
        if "L" in walls:
            paths.append('<line x1="12" y1="12" x2="12" y2="44" stroke="#58e8ff" stroke-width="3" stroke-linecap="round"/>')
    else:
        d = str(sym.get("dir", "N"))
        if d == "N":
            paths.append('<polyline points="12,14 28,38 44,14" fill="none" stroke="#58e8ff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
        elif d == "S":
            paths.append('<polyline points="12,42 28,18 44,42" fill="none" stroke="#58e8ff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
        elif d == "W":
            paths.append('<polyline points="14,12 38,28 14,44" fill="none" stroke="#58e8ff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
        else:
            paths.append('<polyline points="42,12 18,28 42,44" fill="none" stroke="#58e8ff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
    dot_svg = '<circle cx="28" cy="28" r="4" fill="#ffd97d"/>' if has_dot else ""
    return (
        f'<svg class="arch-sym-svg" viewBox="0 0 56 56" width="{size_px}" height="{size_px}" '
        f'role="img" aria-label="猪圈几何符印">'
        f'<rect x="3" y="3" width="50" height="50" rx="7" fill="#0d121c" stroke="rgba(255,255,255,0.12)" stroke-width="1.2"/>'
        f'{"" .join(paths)}{dot_svg}'
        f'</svg>'
    )


def _build_arch_code_reference_chart_html(variant: str) -> str:
    """Build the full 26-letter SVG lookup chart — ONLY revealed inside Tier-3 Hint."""
    items = []
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if variant == "braille":
            sym = {"variant": "braille", "dots": list(BRAILLE_TABLE[ch])}
        elif variant == "semaphore":
            sym = {"variant": "semaphore", "angles": list(SEMAPHORE_TABLE[ch])}
        else:
            sym = {"variant": "pigpen", **PIGPEN_TABLE[ch]}
        svg = _render_arch_symbol_svg(sym, size_px=38)
        items.append(
            f'<div class="arch-ref-item"><span class="arch-ref-ch">{ch}</span>{svg}</div>'
        )
    title_map = {
        "braille": "国际标准 6 点盲文（Braille）26 字母对照表",
        "semaphore": "国际标准旗语（Flag Semaphore）26 字母对照表",
        "pigpen": "猪圈密码（Pigpen Cipher）26 字母对照表",
    }
    return (
        '<div class="arch-ref-chart" data-arch-ref-chart="true">'
        f'<div class="arch-ref-title">📜 {title_map.get(variant, "26 字母对照表")}</div>'
        f'<div class="arch-ref-grid">{"" .join(items)}</div>'
        '</div>'
    )


def _render_cipher_payload_html(
    payload: dict[str, Any],
    *,
    widget_prefix: str = "w1",
    coop_role: str | None = None,
) -> str:
    ptype = payload.get("type", "")
    esc = html.escape

    if ptype == "hard_chained":
        layer1_html = _render_cipher_payload_html(payload.get("layer1") or {}, widget_prefix=f"{widget_prefix}_l1")
        layer2 = payload.get("layer2") or {}
        layer2_html = _render_cipher_payload_html(layer2, widget_prefix=f"{widget_prefix}_l2")
        key_rule = esc(str(layer2.get("key_rule", "")))
        key_meta = layer2.get("key_meta") or {}
        strip_html = ""
        if key_meta.get("key_mode") == "hanzi_keystrip":
            pills = "".join(
                f'<span class="keystrip-pill"><span class="ks-num">{esc(str(item["pos"]))}</span>'
                f'<span class="ks-char">{esc(str(item["char"]))}</span></span>'
                for item in (key_meta.get("keystrip") or [])
            )
            strip_html = f'<div class="keystrip-row">{pills}</div>'
        return (
            '<div class="hard-wrapper">'
            '<div class="hard-stage">'
            '<div class="hard-stage-header"><span class="stage-pill">STAGE 1</span> 第一层 · 实景几何提取中间密钥</div>'
            f'{layer1_html}'
            '</div>'
            '<div class="hard-arrow">⬇ 将第一层结果代入下方公式，派生第二层凯撒偏移量 K₂ ⬇</div>'
            '<div class="hard-stage hard-stage-2">'
            '<div class="hard-stage-header"><span class="stage-pill stage-pill-2">STAGE 2</span> 第二层 · 关联文学密文破译</div>'
            f'<div class="hard-rule-box">{key_rule}</div>'
            f'{strip_html}'
            f'{layer2_html}'
            '</div>'
            '</div>'
        )

    if ptype == "dual_geo_chain":
        mode_a_label = esc(str(payload.get("mode_a_label", "第一重几何")))
        mode_b_label = esc(str(payload.get("mode_b_label", "第二重几何")))
        bridge_rule = esc(str(payload.get("bridge_rule", "")))
        layer1_html = _render_cipher_payload_html(payload.get("layer1") or {}, widget_prefix=f"{widget_prefix}_dg1")
        layer2_html = _render_cipher_payload_html(payload.get("layer2") or {}, widget_prefix=f"{widget_prefix}_dg2")
        return (
            '<div class="hard-wrapper">'
            '<div class="hard-stage">'
            f'<div class="hard-stage-header"><span class="stage-pill">DUAL 1</span> 第一重 · {mode_a_label}（提取密钥 K₁）</div>'
            f'{layer1_html}'
            '</div>'
            '<div class="hard-arrow">⬇ 将第一重密钥 K₁ 代入同一建筑的第二重几何结构 ⬇</div>'
            '<div class="hard-stage hard-stage-2">'
            f'<div class="hard-stage-header"><span class="stage-pill stage-pill-2">DUAL 2</span> 第二重 · {mode_b_label}（破译最终口令）</div>'
            f'<div class="hard-rule-box">{bridge_rule}</div>'
            f'{layer2_html}'
            '</div>'
            '</div>'
        )

    if ptype in ("grid_matrix", "grid_walk"):
        row_start = int(payload.get("row_start", 1))
        col_start = int(payload.get("col_start", 1))
        matrix = payload.get("matrix") or []
        cols = int(payload.get("cols", len(matrix[0]) if matrix else 0))
        header_cells = "".join(f"<th>C{col_start + c}</th>" for c in range(cols))
        body_rows = []
        for r_idx, row in enumerate(matrix):
            tds = []
            for c_idx, cell in enumerate(row):
                coord = f"R{row_start + r_idx}C{col_start + c_idx}"
                val = esc(str(cell))
                tds.append(
                    f'<td class="interactive-cell" data-grid-id="{widget_prefix}" '
                    f'data-cell-val="{val}" data-cell-coord="{coord}" title="点击高亮标记 {coord}">{val}</td>'
                )
            body_rows.append(f"<tr><th>R{row_start + r_idx}</th>{''.join(tds)}</tr>")

        extra_top = ""
        if ptype == "grid_walk":
            steps_pills = "".join(
                f'<span class="step-pill">{esc(str(s["label"]))}</span>'
                for s in (payload.get("steps") or [])
            )
            start_rule = esc(str(payload.get("start_rule", "")))
            extra_top = (
                f'<div class="walk-banner">'
                f'<span class="walk-start-tag">{start_rule}</span>'
                f'<div class="walk-steps">{steps_pills}</div>'
                f'</div>'
            )

        label = "棋盘走步寻字矩阵（点击格子可高亮追踪路径）" if ptype == "grid_walk" else "文学密码矩阵（行 R × 列 C · 点击格子可高亮标记）"
        return (
            f'<div class="cipher-block" data-grid-container="{widget_prefix}">'
            f'<div class="cipher-label">{label}</div>'
            f'{extra_top}'
            '<div class="table-scroll"><table class="cipher-table matrix-table">'
            f"<thead><tr><th></th>{header_cells}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            "</table></div>"
            f'<div class="grid-toolbar">'
            f'<span class="trail-display">已点亮字符：<strong data-grid-trail="{widget_prefix}">（点击矩阵格子开始追踪）</strong></span>'
            f'<button type="button" class="mini-btn" data-grid-clear="{widget_prefix}">清除标记</button>'
            f'</div>'
            "</div>"
        )

    if ptype == "binary_grid":
        row_start = int(payload.get("row_start", 1))
        col_start = int(payload.get("col_start", 1))
        weights = list(payload.get("weights") or [16, 8, 4, 2, 1])
        bit_matrix = payload.get("bit_matrix") or []
        head = "".join(
            f"<th>C{col_start + idx}<span class='bit-weight'>({w})</span></th>"
            for idx, w in enumerate(weights)
        )
        body_rows = []
        for r_idx, bits in enumerate(bit_matrix):
            tds = []
            for c_idx, b in enumerate(bits):
                is_on = int(b) == 1
                sym = "●" if is_on else "○"
                cls = "interactive-cell bit-cell bit-on" if is_on else "interactive-cell bit-cell bit-off"
                tds.append(
                    f'<td class="{cls}" data-grid-id="{widget_prefix}" data-cell-val="{int(b)}" '
                    f'data-cell-coord="R{row_start + r_idx}C{col_start + c_idx}">{sym}'
                    f'<span class="bit-sub">{int(b)}</span></td>'
                )
            body_rows.append(f"<tr><th>R{row_start + r_idx}</th>{''.join(tds)}</tr>")

        tip_html = ""
        if payload.get("encoding_mode") == "a1z26":
            tip_html = (
                '<details class="mini-details"><summary>展开 A1Z26 字母序号对照条</summary>'
                f'<div class="alphabet-strip">{esc(str(payload.get("a1z26_tip", "")))}</div>'
                '</details>'
            )

        return (
            f'<div class="cipher-block" data-grid-container="{widget_prefix}">'
            '<div class="cipher-label">窗格二进制点阵（● = 1 亮窗 / ○ = 0 暗窗 · 点击格子可标记核对）</div>'
            '<div class="table-scroll"><table class="cipher-table matrix-table">'
            f"<thead><tr><th>行</th>{head}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            "</table></div>"
            f'{tip_html}'
            "</div>"
        )

    if ptype == "dimension_table":
        rows_html = "".join(
            f"<tr><td class='mono-accent'>{esc(str(e['dimension']))}</td>"
            f"<td class='mono-code'>{esc(str(e['code']))}</td></tr>"
            for e in (payload.get("entries") or [])
        )
        return (
            '<div class="cipher-block">'
            '<div class="cipher-label">建筑立面维度索引表</div>'
            '<table class="cipher-table kv-table">'
            "<thead><tr><th>网格维度 (行×列)</th><th>对应口令</th></tr></thead>"
            f"<tbody>{rows_html}</tbody>"
            "</table></div>"
        )

    if ptype == "dimension_code":
        example = esc(str(payload.get("example", "4X5")))
        return (
            '<div class="cipher-block">'
            '<div class="cipher-label">维度口令格式</div>'
            f'<div class="format-badge">行数 X 列数<span class="format-ex">示例：{example}</span></div>'
            "</div>"
        )

    if ptype == "caesar_cipher":
        ciphertext = esc(str(payload.get("ciphertext", "")))
        svg = _build_caesar_svg(widget_prefix)
        return (
            f'<div class="cipher-block" data-caesar-widget="{widget_prefix}" data-ciphertext="{ciphertext}">'
            '<div class="cipher-label">凯撒密文 & 交互式圆形密码转盘</div>'
            f'<div class="ciphertext-box">{ciphertext}</div>'
            '<div class="wheel-layout">'
            f'<div class="wheel-stage">{svg}</div>'
            '<div class="wheel-controls">'
            '<div class="wheel-btn-row">'
            f'<button type="button" class="tool-btn" data-wheel-dec="{widget_prefix}">⟲ 向左转 (-1)</button>'
            f'<button type="button" class="tool-btn" data-wheel-inc="{widget_prefix}">向右转 (+1) ⟳</button>'
            f'<button type="button" class="mini-btn" data-wheel-reset="{widget_prefix}">归零</button>'
            '</div>'
            '<div class="wheel-preview-label">当前偏移逆推预览：</div>'
            f'<div class="wheel-preview-box" data-wheel-preview="{widget_prefix}">{ciphertext}</div>'
            '<div class="wheel-tip">提示：外圈青色为密文字母，内圈金色为明文字母；旋转至正确偏移量 N 即可读出有意义的明文！</div>'
            '</div>'
            '</div>'
            "</div>"
        )

    if ptype == "clock_dial":
        dial_chars = list(payload.get("dial_chars") or [])
        step = int(payload.get("step", 3))
        svg = _build_clock_dial_svg(widget_prefix, dial_chars)
        return (
            f'<div class="cipher-block" data-clock-widget="{widget_prefix}" data-step="{step}">'
            '<div class="cipher-label">12 刻度交互式圆形表盘（旋转指针或直接点击刻度字符）</div>'
            '<div class="wheel-layout">'
            f'<div class="wheel-stage">{svg}</div>'
            '<div class="wheel-controls">'
            f'<div class="walk-start-tag">顺时针跨步：每次 +{step} 格 · 连读 4 格</div>'
            '<div class="wheel-btn-row">'
            f'<button type="button" class="tool-btn" data-clock-dec="{widget_prefix}">⟲ 向左转 (-1)</button>'
            f'<button type="button" class="tool-btn" data-clock-inc="{widget_prefix}">向右转 (+1) ⟳</button>'
            '</div>'
            f'<div class="wheel-preview-label">指针当前指向：<strong data-clock-pos="{widget_prefix}">12 点</strong></div>'
            '<div class="wheel-preview-label">已点击收集的字符：</div>'
            f'<div class="wheel-preview-box" data-clock-trail="{widget_prefix}">（点击表盘上的字符依次收集）</div>'
            f'<button type="button" class="mini-btn" data-clock-clear="{widget_prefix}">清除收集</button>'
            '</div>'
            '</div>'
            "</div>"
        )

    if ptype == "rail_fence":
        ciphertext = esc(str(payload.get("ciphertext", "")))
        formula = esc(str(payload.get("formula", "R = (S mod 5) + 2")))
        return (
            f'<div class="cipher-block" data-rail-widget="{widget_prefix}" data-rail-ct="{ciphertext}">'
            '<div class="cipher-label">圆环栅栏密码（Rail Fence）</div>'
            f'<div class="ciphertext-box">{ciphertext}</div>'
            f'<div class="rail-meta">栏数换算公式：<code>{formula}</code>（范围 2~6 栏）</div>'
            '<div class="rail-controls">'
            '<span>波形辅助草稿栏数 R：</span>'
            f'<button type="button" class="mini-btn" data-rail-dec="{widget_prefix}">-1</button>'
            f'<strong class="rail-val" data-rail-val="{widget_prefix}">3</strong>'
            f'<button type="button" class="mini-btn" data-rail-inc="{widget_prefix}">+1</button>'
            '</div>'
            f'<div class="rail-board" data-rail-board="{widget_prefix}"></div>'
            "</div>"
        )

    if ptype == "mirror_6grid":
        rows_labels = payload.get("rows") or ["上部", "中部", "下部"]
        cols_labels = payload.get("cols") or ["左翼", "右翼"]
        table = payload.get("table") or []
        head = "".join(f"<th>{esc(str(c))}</th>" for c in cols_labels)
        body = []
        for r_label, row in zip(rows_labels, table):
            tds = "".join(
                f"<td><span class='cell-tag'>{esc(str(cell['region']))}</span>"
                f"<span class='cell-code'>{esc(str(cell['code']))}</span></td>"
                for cell in row
            )
            body.append(f"<tr><th>{esc(str(r_label))}</th>{tds}</tr>")
        return (
            '<div class="cipher-block">'
            '<div class="cipher-label">2 × 3 镜像破缺口令表</div>'
            '<table class="cipher-table grid-cards-table">'
            f"<thead><tr><th></th>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody>"
            "</table></div>"
        )

    if ptype == "mirror_text":
        left_rev = esc(str(payload.get("left_reversed", "")))
        right_rev = esc(str(payload.get("right_reversed", "")))
        return (
            f'<div class="cipher-block" data-mirror-widget="{widget_prefix}">'
            '<div class="cipher-label">中轴双翼镜面铭文</div>'
            '<div class="mirror-toolbar">'
            f'<button type="button" class="tool-btn mirror-toggle-btn" data-mirror-toggle="{widget_prefix}">🪞 镜面翻转辅助镜（点击照镜）</button>'
            '</div>'
            f'<div class="mirror-split" data-mirror-target="{widget_prefix}">'
            '<div class="mirror-pane">'
            '<div class="mirror-pane-title">左翼铭文（LEFT）</div>'
            f'<div class="mirror-code">{left_rev}</div>'
            '</div>'
            '<div class="mirror-axis" aria-hidden="true"></div>'
            '<div class="mirror-pane">'
            '<div class="mirror-pane-title">右翼铭文（RIGHT）</div>'
            f'<div class="mirror-code">{right_rev}</div>'
            '</div>'
            '</div>'
            "</div>"
        )

    if ptype == "atbash":
        ciphertext = esc(str(payload.get("ciphertext", "")))
        top_a = esc(str(payload.get("alphabet_top", "ABCDEFGHIJKLM")))
        bot_a = esc(str(payload.get("alphabet_bottom", "ZYXWVUTSRQPON")))
        top_cells = "".join(f"<span>{ch}</span>" for ch in top_a)
        bot_cells = "".join(f"<span>{ch}</span>" for ch in bot_a)
        return (
            f'<div class="cipher-block" data-mirror-widget="{widget_prefix}">'
            '<div class="cipher-label">Atbash 字母镜像密文</div>'
            '<div class="mirror-toolbar">'
            f'<button type="button" class="tool-btn mirror-toggle-btn" data-mirror-toggle="{widget_prefix}">🪞 镜面翻转辅助镜（scaleX 翻转）</button>'
            '</div>'
            f'<div class="ciphertext-box mirror-flippable" data-mirror-target="{widget_prefix}">{ciphertext}</div>'
            '<details class="mini-details"><summary>展开 Atbash 首尾镜像对照条（A↔Z ... M↔N）</summary>'
            '<div class="atbash-table">'
            f'<div class="atbash-row atbash-top">{top_cells}</div>'
            '<div class="atbash-row atbash-mid">' + "<span>↕</span>" * len(top_a) + '</div>'
            f'<div class="atbash-row atbash-bot">{bot_cells}</div>'
            '</div>'
            '</details>'
            "</div>"
        )

    if ptype == "symmetry_score_table":
        rows_html = "".join(
            f"<tr><td class='mono-accent'>{esc(str(e['range']))}</td>"
            f"<td class='mono-code'>{esc(str(e['code']))}</td></tr>"
            for e in (payload.get("entries") or [])
        )
        return (
            '<div class="cipher-block">'
            '<div class="cipher-label">镜面对称度区间口令表</div>'
            '<table class="cipher-table kv-table">'
            "<thead><tr><th>对称度区间</th><th>对应口令</th></tr></thead>"
            f"<tbody>{rows_html}</tbody>"
            "</table></div>"
        )

    if ptype == "symmetry_percent_code":
        example = esc(str(payload.get("example", "92")))
        return (
            '<div class="cipher-block">'
            '<div class="cipher-label">对称度数字密码格式</div>'
            f'<div class="format-badge">两位整数百分比（不含 %）<span class="format-ex">示例：{example}</span></div>'
            "</div>"
        )

    if ptype == "perspective_9grid":
        rows_labels = payload.get("rows") or ["A", "B", "C"]
        cols_labels = payload.get("cols") or ["1", "2", "3"]
        table = payload.get("table") or []
        head = "".join(f"<th>列 {esc(str(c))}</th>" for c in cols_labels)
        body = []
        for r_label, row in zip(rows_labels, table):
            tds = "".join(
                f"<td><span class='cell-tag'>{esc(str(cell['quadrant']))}</span>"
                f"<span class='cell-code'>{esc(str(cell['code']))}</span></td>"
                for cell in row
            )
            body.append(f"<tr><th>行 {esc(str(r_label))}</th>{tds}</tr>")
        return (
            '<div class="cipher-block">'
            '<div class="cipher-label">3 × 3 消失点象限口令表</div>'
            '<table class="cipher-table grid-cards-table">'
            f"<thead><tr><th></th>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody>"
            "</table></div>"
        )

    if ptype == "converging_ray":
        rows = payload.get("rows") or []
        num_rows = max(1, len(rows))
        row_blocks = []
        for r_idx, row in enumerate(rows):
            # Progressive perspective narrowing: outer row is largest & widest, inner row is smallest & deepest.
            depth_ratio = r_idx / float(max(1, num_rows - 1))
            font_px = round(18 - depth_ratio * 4, 1)
            gap_px = round(12 - depth_ratio * 5, 1)
            mid_idx = len(row) // 2
            cells = []
            for c_idx, tok in enumerate(row):
                t_esc = esc(str(tok))
                edge_cls = "trap-cell"
                if c_idx == 0:
                    edge_cls += " trap-left"
                elif c_idx == len(row) - 1:
                    edge_cls += " trap-right"
                elif c_idx == mid_idx:
                    edge_cls += " trap-center"
                cells.append(
                    f'<span class="{edge_cls} interactive-cell" data-grid-id="{widget_prefix}" '
                    f'data-cell-val="{t_esc}" data-cell-coord="L{r_idx+1}-{c_idx+1}">{t_esc}</span>'
                )
            row_blocks.append(
                f'<div class="trapezoid-row" style="font-size:{font_px}px;gap:{gap_px}px;">'
                f'{"".join(cells)}</div>'
            )
        rules = payload.get("rules") or []
        rule_pills = "".join(
            f'<span class="ray-rule-pill"><strong>{esc(str(r["zone"]))}</strong> → {esc(str(r["ray"]))}</span>'
            for r in rules
        )
        return (
            f'<div class="cipher-block" data-grid-container="{widget_prefix}">'
            '<div class="cipher-label">纵深透视梯形阵（由近及远 · 点击字符可点亮射线路径）</div>'
            f'<div class="ray-rules">{rule_pills}</div>'
            f'<div class="trapezoid-stage">{"".join(row_blocks)}</div>'
            '<div class="trapezoid-vp-marker">▼ 远方消失点方向 ▼</div>'
            f'<div class="grid-toolbar">'
            f'<span class="trail-display">已点亮字符：<strong data-grid-trail="{widget_prefix}">（点击梯形射线上的字符）</strong></span>'
            f'<button type="button" class="mini-btn" data-grid-clear="{widget_prefix}">清除标记</button>'
            f'</div>'
            "</div>"
        )

    if ptype == "idiom_crossword":
        across_chars = list(payload.get("across_chars") or ["？"] * 4)
        down_chars = list(payload.get("down_chars") or ["？"] * 4)
        a_idx = int(payload.get("across_idx", 1))
        d_idx = int(payload.get("down_idx", 1))
        # Build exact 4x4 crossword grid where across sits at row=d_idx, down sits at col=a_idx.
        cells_html = []
        for r in range(4):
            for c in range(4):
                if r == d_idx and c == a_idx:
                    cells_html.append('<div class="cw-cell cw-center" title="建筑象形共享格">？</div>')
                elif r == d_idx and c < len(across_chars):
                    cells_html.append(f'<div class="cw-cell cw-filled">{esc(str(across_chars[c]))}</div>')
                elif c == a_idx and r < len(down_chars):
                    cells_html.append(f'<div class="cw-cell cw-filled">{esc(str(down_chars[r]))}</div>')
                else:
                    cells_html.append('<div class="cw-cell cw-empty" aria-hidden="true"></div>')
        across_clue = esc(str(payload.get("across_clue", "")))
        down_clue = esc(str(payload.get("down_clue", "")))
        return (
            '<div class="cipher-block glyph-formula-block">'
            '<div class="cipher-label">象形十字成语填字棋盘</div>'
            f'<div class="crossword-grid">{"".join(cells_html)}</div>'
            '<div class="crossword-clues">'
            f'<div><span class="clue-tag">横向释义</span> {across_clue}</div>'
            f'<div><span class="clue-tag">纵向释义</span> {down_clue}</div>'
            '</div>'
            "</div>"
        )

    if ptype == "stroke_transform":
        formula = esc(str(payload.get("formula_hint", "【建筑象形字】 ↻ 【笔画变换】 = ？")))
        op = esc(str(payload.get("operation", "")))
        return (
            '<div class="cipher-block glyph-formula-block">'
            '<div class="cipher-label">加减笔画变字推演式</div>'
            f'<div class="glyph-formula">{formula}</div>'
            f'<div class="glyph-radical-note">笔画变换指令：<strong>{op}</strong></div>'
            "</div>"
        )

    if ptype == "glyph_riddle":
        formula = esc(str(payload.get("formula_hint", "【建筑象形字】 + 【谜面意象】 = ？")))
        radical = esc(str(payload.get("radical_clue", "")))
        return (
            '<div class="cipher-block glyph-formula-block">'
            '<div class="cipher-label">象形组字推演式</div>'
            f'<div class="glyph-formula">{formula}</div>'
            f'<div class="glyph-radical-note">谜面偏旁/变换线索：<strong>{radical}</strong></div>'
            "</div>"
        )

    if ptype == "cardan_grille":
        size = int(payload.get("size", 5))
        grid = payload.get("grid") or []
        base_holes = payload.get("base_holes") or []
        hole_set = {(int(r), int(c)) for r, c in base_holes}
        grid_cells = []
        mask_cells = []
        for r in range(size):
            for c in range(size):
                ch = esc(str(grid[r][c])) if r < len(grid) and c < len(grid[r]) else "?"
                grid_cells.append(
                    f'<div class="cg-cell" data-cg-r="{r}" data-cg-c="{c}" data-cg-ch="{ch}">{ch}</div>'
                )
                is_hole = (r, c) in hole_set
                mask_cls = "cg-mask-cell cg-hole" if is_hole else "cg-mask-cell cg-opaque"
                mask_cells.append(f'<div class="{mask_cls}"></div>')

        holes_json = esc(json.dumps(base_holes))
        grid_json = esc(json.dumps(grid, ensure_ascii=False))
        return (
            f'<div class="cipher-block cg-block" data-cardan-widget="{widget_prefix}" '
            f'data-cg-size="{size}" data-cg-holes="{holes_json}" data-cg-grid="{grid_json}">'
            '<div class="cipher-label">建筑光栅镂空工作台（旋转青金色遮罩，观察透出的诗眼）</div>'
            '<div class="cg-controls">'
            f'<button type="button" class="tool-btn" data-cg-ccw="{widget_prefix}">⟲ 逆时针旋转 90°</button>'
            f'<span class="cg-angle-badge">当前旋转角：<strong data-cg-angle="{widget_prefix}">0°</strong></span>'
            f'<button type="button" class="tool-btn" data-cg-cw="{widget_prefix}">顺时针旋转 90° ⟳</button>'
            f'<button type="button" class="mini-btn" data-cg-reset="{widget_prefix}">归零</button>'
            '</div>'
            '<div class="cg-stage-wrap">'
            f'<div class="cg-stage" style="--cg-size:{size};">'
            f'<div class="cg-grid">{"".join(grid_cells)}</div>'
            f'<div class="cg-mask" data-cg-mask="{widget_prefix}">{"".join(mask_cells)}</div>'
            '</div>'
            '</div>'
            '<div class="cg-readout">'
            '<span class="cg-readout-label">当前镂空透出序列（自上而下、自左而右）：</span>'
            f'<strong class="cg-readout-val" data-cg-readout="{widget_prefix}"></strong>'
            '</div>'
            '</div>'
        )

    if ptype == "depth_strata":
        layers = list(payload.get("layers") or [])
        source_label = esc(str(payload.get("depth_source_label", "3D 景深图")))
        layer_cards = []
        for idx, ly in enumerate(layers):
            frag = esc(str(ly.get("fragment", "")))
            ft = int(ly.get("focal_target", 50))
            is_decoy = "true" if ly.get("is_decoy") else "false"
            display_tag = esc(str(ly.get("display_tag") or f"光学层 {chr(ord('A') + idx)}"))
            zone = esc(str(ly.get("zone", "")))
            decoy_cls = " ds-decoy" if ly.get("is_decoy") else ""
            layer_cards.append(
                f'<div class="ds-layer{decoy_cls}" data-ds-target="{ft}" data-ds-decoy="{is_decoy}" '
                f'data-ds-frag="{frag}" data-ds-idx="{idx}">'
                '<div class="ds-layer-head">'
                f'<span class="ds-zone-tag">{display_tag} · {zone}</span>'
                '<span class="ds-lock-pill" data-ds-lock>失焦</span>'
                '</div>'
                f'<div class="ds-frag-text">{frag}</div>'
                '</div>'
            )
        return (
            f'<div class="cipher-block ds-block" data-depth-widget="{widget_prefix}">'
            f'<div class="cipher-label">光学景深对焦工作台 · {source_label}</div>'
            '<div class="ds-slider-panel">'
            '<div class="ds-slider-header">'
            '<span>🔭 景深对焦环（0 = 极近前景 · 100 = 极远远景）</span>'
            f'<span class="ds-meter">对焦刻度：<strong data-ds-val="{widget_prefix}">50</strong> / 100</span>'
            '</div>'
            '<div class="ds-slider-row">'
            f'<button type="button" class="mini-btn" data-ds-dec="{widget_prefix}">-1</button>'
            f'<input type="range" min="0" max="100" value="50" class="ds-range" data-ds-range="{widget_prefix}" aria-label="景深对焦滑块" />'
            f'<button type="button" class="mini-btn" data-ds-inc="{widget_prefix}">+1</button>'
            '</div>'
            '</div>'
            f'<div class="ds-viewport">{"".join(layer_cards)}</div>'
            '<div class="grid-toolbar">'
            f'<span class="trail-display">已点击收集的合焦片段：<strong data-ds-tray="{widget_prefix}">（合焦后点击亮起卡片可依次暂存）</strong></span>'
            f'<button type="button" class="mini-btn" data-ds-clear="{widget_prefix}">清除暂存</button>'
            '</div>'
            '</div>'
        )

    if ptype == "vigenere_deduction":
        ciphertext = esc(str(payload.get("ciphertext", "")))
        tiles = "".join(f'<span class="vig-tile">{ch}</span>' for ch in ciphertext)
        return (
            f'<div class="cipher-block vig-block" data-vigenere-widget="{widget_prefix}" data-vig-ct="{ciphertext}">'
            '<div class="cipher-label">多表移位密文卷</div>'
            f'<div class="vig-cipher-tiles">{tiles}</div>'
            '<details class="mini-details vig-helper">'
            '<summary>🔧 展开多表循环移位推演辅助器（输入你猜出的建筑象形字拼音密钥）</summary>'
            '<div class="vig-input-row">'
            f'<input type="text" class="vig-key-input" data-vig-key="{widget_prefix}" '
            'placeholder="输入你悟出的大写拼音密钥..." autocomplete="off" />'
            f'<button type="button" class="mini-btn" data-vig-clear="{widget_prefix}">清空</button>'
            '</div>'
            f'<div class="vig-table-wrap" data-vig-table="{widget_prefix}">'
            '<div class="vig-placeholder">在上方输入你的推理拼音密钥，即可实时对照逐位逆推结果。</div>'
            '</div>'
            '<div class="vig-preview-bar">'
            '<span>当前密钥逆推结果：</span>'
            f'<strong class="vig-preview-val" data-vig-preview="{widget_prefix}">—</strong>'
            '</div>'
            '</details>'
            '</div>'
        )

    if ptype == "mirror_logic_chain":
        axiom_title = esc(str(payload.get("axiom_title", "现场勘查法典 · 实景锚定公理")))
        photo_axiom = esc(str(payload.get("photo_axiom", "")))
        dossiers = list(payload.get("dossiers") or [])
        cards_html = []
        for d in dossiers:
            did = esc(str(d.get("id", "")))
            code = esc(str(d.get("code", "")))
            wing = esc(str(d.get("wing", "center")))
            wing_cn = esc(str(d.get("wing_cn", "中轴")))
            stmt = esc(str(d.get("statement", "")))
            cards_html.append(
                f'<div class="mlc-card" data-mlc-card="{did}" role="button" tabindex="0" title="点击卡片打上红线排除 / 再次点击恢复">'
                '<div class="mlc-stamp">已排除</div>'
                '<div class="mlc-card-top">'
                f'<span class="mlc-serial">{did}</span>'
                f'<span class="mlc-wing mlc-wing-{wing}">{wing_cn}</span>'
                f'<span class="mlc-code-inline">{code}</span>'
                '</div>'
                f'<div class="mlc-statement">“{stmt}”</div>'
                '<div class="mlc-card-foot">'
                f'<button type="button" class="mlc-hyp-btn" data-mlc-hyp="{did}" data-state="0">假设：未定</button>'
                '<span class="mlc-click-tip">点击卡片划红线淘汰</span>'
                '</div>'
                '</div>'
            )
        return (
            f'<div class="cipher-block mlc-block" data-logic-widget="{widget_prefix}" data-mlc-total="{len(dossiers)}">'
            '<div class="cipher-label">侦探真假话推演白板（每份卷宗要么全说真话，要么全说假话）</div>'
            '<div class="mlc-axiom-box">'
            f'<div class="mlc-axiom-title">⚖️ {axiom_title}</div>'
            f'<div class="mlc-axiom-text">{photo_axiom}</div>'
            '</div>'
            '<div class="mlc-status-bar">'
            f'<span>剩余嫌疑卷宗：<strong class="mlc-remain" data-mlc-remain="{widget_prefix}">{len(dossiers)} / {len(dossiers)}</strong></span>'
            f'<button type="button" class="mini-btn" data-mlc-reset="{widget_prefix}">重置标记与假设</button>'
            '</div>'
            f'<div class="mlc-grid">{"".join(cards_html)}</div>'
            '</div>'
        )

    if ptype == "mirror_xor_reveal":
        cw = int(payload.get("canvas_width", 640))
        ch = int(payload.get("canvas_height", 240))
        tol = float(payload.get("tolerance", 4.2))
        init_ax = float(payload.get("initial_axis_x", 0.26))
        init_pct = round(init_ax * 100.0, 1)
        segments = list(payload.get("segments") or [])
        # Pure SVG vector lines ONLY — never put plaintext in <text>/<p> and never leak target_axis_x to DOM.
        line_els = []
        for idx, seg in enumerate(segments):
            x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            line_els.append(
                f'<line class="mxor-seg" data-idx="{idx}" x1="{x1:.2f}" y1="{y1:.2f}" '
                f'x2="{x2:.2f}" y2="{y2:.2f}" stroke="#8fd7ef" stroke-width="2.2" '
                f'stroke-linecap="round" opacity="0.88"/>'
            )
        segs_json = esc(json.dumps(segments))
        axis_px0 = round(init_ax * cw, 2)
        return (
            f'<div class="cipher-block mxor-block" data-mxor-widget="{widget_prefix}" '
            f'data-mxor-w="{cw}" data-mxor-h="{ch}" data-mxor-tol="{tol}" data-mxor-segs="{segs_json}">'
            '<div class="cipher-label">全矢量建筑蓝图 · 镜像消对称显影工作台</div>'
            '<div class="mxor-stage-wrap">'
            f'<svg class="mxor-svg" viewBox="0 0 {cw} {ch}" role="img" aria-label="建筑矢量蓝图密文画布">'
            '<defs>'
            f'<pattern id="mxorGrid_{widget_prefix}" width="32" height="32" patternUnits="userSpaceOnUse">'
            '<path d="M 32 0 L 0 0 0 32" fill="none" stroke="rgba(88,232,255,0.08)" stroke-width="1"/>'
            '</pattern>'
            f'<filter id="mxorGlow_{widget_prefix}" x="-20%" y="-20%" width="140%" height="140%">'
            '<feGaussianBlur stdDeviation="2.2" result="blur"/>'
            '<feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>'
            '</filter>'
            '</defs>'
            f'<rect width="{cw}" height="{ch}" fill="#0b111b"/>'
            f'<rect width="{cw}" height="{ch}" fill="url(#mxorGrid_{widget_prefix})"/>'
            f'<g data-mxor-lines="{widget_prefix}">{"".join(line_els)}</g>'
            f'<line data-mxor-axis-line="{widget_prefix}" x1="{axis_px0}" y1="0" x2="{axis_px0}" y2="{ch}" '
            'stroke="#d8b566" stroke-width="1.8" stroke-dasharray="6 5" opacity="0.85"/>'
            '</svg>'
            '</div>'
            '<div class="mxor-controls">'
            '<div class="mxor-top-row">'
            f'<label class="mxor-switch-label">'
            f'<input type="checkbox" class="mxor-checkbox" data-mxor-toggle="{widget_prefix}" />'
            '<span class="mxor-switch-pill"></span>'
            '<span>激活镜像消影（对折消除对称线）</span>'
            '</label>'
            f'<span class="mxor-stats" data-mxor-stats="{widget_prefix}">未激活消影 · 共 {len(segments)} 条矢量线</span>'
            '</div>'
            '<div class="mxor-slider-header">'
            '<span>📐 镜像中轴滑尺（20.0% ~ 80.0%，步长 0.5%）</span>'
            f'<span class="mxor-meter">当前中轴 X：<strong data-mxor-pct="{widget_prefix}">{init_pct:.1f}%</strong></span>'
            '</div>'
            '<div class="mxor-slider-row">'
            f'<button type="button" class="mini-btn" data-mxor-dec="{widget_prefix}">-0.5%</button>'
            f'<input type="range" min="20" max="80" step="0.5" value="{init_pct:.1f}" class="ds-range" '
            f'data-mxor-range="{widget_prefix}" aria-label="镜像中轴位置滑块" />'
            f'<button type="button" class="mini-btn" data-mxor-inc="{widget_prefix}">+0.5%</button>'
            '</div>'
            '</div>'
            '</div>'
        )

    if ptype == "anamorphic_vp":
        cw = int(payload.get("canvas_width", 560))
        ch = int(payload.get("canvas_height", 660))
        stretch_y = float(payload.get("stretch_y", 5.5))
        vx_norm = float(payload.get("vx_norm", 0.5))
        vy_norm = float(payload.get("vy_norm", 0.5))
        init_x = float(payload.get("init_x", 0.14))
        init_y = float(payload.get("init_y", 0.84))
        segments = list(payload.get("segments") or [])
        # Pure SVG vector paths + perspective reference grid — zero plaintext in <text>/<p>.
        grid_lines = []
        for gx in range(0, cw + 1, 56):
            grid_lines.append(
                f'<line x1="{gx}" y1="0" x2="{gx}" y2="{ch}" stroke="rgba(88,232,255,0.13)" stroke-width="1"/>'
            )
        for gy in range(0, ch + 1, 66):
            grid_lines.append(
                f'<line x1="0" y1="{gy}" x2="{cw}" y2="{gy}" stroke="rgba(88,232,255,0.13)" stroke-width="1"/>'
            )
        stroke_els = [
            f'<line class="ana-seg" x1="{float(s[0]):.2f}" y1="{float(s[1]):.2f}" '
            f'x2="{float(s[2]):.2f}" y2="{float(s[3]):.2f}" stroke="#6cd8f0" '
            f'stroke-width="7.5" stroke-linecap="round" opacity="0.82"/>'
            for s in segments
        ]
        init_xp = round(init_x * 100.0, 1)
        init_yp = round(init_y * 100.0, 1)
        return (
            f'<div class="cipher-block ana-block" data-ana-widget="{widget_prefix}" '
            f'data-ana-vx="{vx_norm:.4f}" data-ana-vy="{vy_norm:.4f}" data-ana-stretch="{stretch_y:.2f}" '
            f'data-ana-initx="{init_x:.4f}" data-ana-inity="{init_y:.4f}">'
            '<div class="cipher-label">3D 透视变形画（Anamorphosis）· 消失点视点还原工作台</div>'
            '<div class="ana-stage-3d">'
            f'<div class="ana-plane" data-ana-plane="{widget_prefix}">'
            f'<svg class="ana-svg" viewBox="0 0 {cw} {ch}" role="img" aria-label="透视拉伸变形矢量密文">'
            f'<rect width="{cw}" height="{ch}" fill="rgba(9,14,24,0.88)" stroke="rgba(88,232,255,0.32)" stroke-width="2"/>'
            f'<g class="ana-grid">{"".join(grid_lines)}</g>'
            f'<g class="ana-strokes" data-ana-strokes="{widget_prefix}">{"".join(stroke_els)}</g>'
            '</svg>'
            '</div>'
            '</div>'
            '<div class="ana-pad-layout">'
            '<div class="ana-pad-col">'
            '<div class="ana-pad-title">🎯 2D 透视视点瞄准板（拖动准星对齐照片消失点）</div>'
            f'<div class="ana-pad" data-ana-pad="{widget_prefix}" role="application" aria-label="2D透视视点瞄准板">'
            '<div class="ana-pad-grid-v"></div><div class="ana-pad-grid-h"></div>'
            f'<div class="ana-crosshair" data-ana-crosshair="{widget_prefix}" style="left:{init_xp}%;top:{init_yp}%;"></div>'
            '</div>'
            '</div>'
            '<div class="ana-sliders-col">'
            '<div class="ana-readout-row">'
            f'<span>当前视点坐标：<strong data-ana-coord="{widget_prefix}">X {init_xp:.0f}% · Y {init_yp:.0f}%</strong></span>'
            f'<button type="button" class="mini-btn" data-ana-reset="{widget_prefix}">重置视角</button>'
            '</div>'
            '<div class="ana-slider-group">'
            f'<label>水平观察点 X% <input type="range" min="0" max="100" step="1" value="{int(round(init_xp))}" class="ds-range" data-ana-rx="{widget_prefix}" /></label>'
            f'<label>垂直观察点 Y% <input type="range" min="0" max="100" step="1" value="{int(round(init_yp))}" class="ds-range" data-ana-ry="{widget_prefix}" /></label>'
            '</div>'
            '<div class="wheel-tip">提示：对照上方实景照片，将十字准星拖至建筑透视线汇聚的消失点比例处，拉伸条纹会在 3D 空间立起还原成金色字母。</div>'
            '</div>'
            '</div>'
            '</div>'
        )

    if ptype == "polar_semaphore":
        sectors = int(payload.get("sectors", 13))
        outer_ring = str(payload.get("outer_ring", "ABCDEFGHIJKLM"))
        inner_ring = str(payload.get("inner_ring", "NOPQRSTUVWXYZ"))
        runes = list(payload.get("runes") or [])

        rune_cards = []
        for r in runes:
            ridx = int(r.get("index", 1))
            ring = int(r.get("ring", 0))
            sec = int(r.get("sector", 0))
            ang = float(r.get("angle_deg", 0.0))
            rad = math.radians(ang - 90.0)
            dot_r = 28.0 if ring == 0 else 16.5
            dx = 42.0 + dot_r * math.cos(rad)
            dy = 42.0 + dot_r * math.sin(rad)
            px = 42.0 + 33.0 * math.cos(rad)
            py = 42.0 + 33.0 * math.sin(rad)
            color = "#58e8ff" if ring == 0 else "#ffd97d"
            ticks_mini = []
            for t in range(sectors):
                tr = math.radians(t * (360.0 / sectors) - 90.0)
                tx1 = 42.0 + 31.0 * math.cos(tr)
                ty1 = 42.0 + 31.0 * math.sin(tr)
                tx2 = 42.0 + 35.0 * math.cos(tr)
                ty2 = 42.0 + 35.0 * math.sin(tr)
                ticks_mini.append(
                    f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="rgba(255,255,255,0.22)" stroke-width="1"/>'
                )
            rune_svg = (
                '<svg class="polar-rune-svg" viewBox="0 0 84 84" width="78" height="78" role="img" '
                f'aria-label="星盘符文 {ridx}">'
                '<circle cx="42" cy="42" r="35" fill="#0d121c" stroke="rgba(88,232,255,0.34)" stroke-width="1.4"/>'
                '<circle cx="42" cy="42" r="28" fill="none" stroke="rgba(88,232,255,0.22)" stroke-width="1" stroke-dasharray="2 2"/>'
                '<circle cx="42" cy="42" r="16.5" fill="none" stroke="rgba(216,181,102,0.35)" stroke-width="1"/>'
                '<polygon points="42,3 39,8 45,8" fill="#d8b566" opacity="0.85"/>'
                f'{"".join(ticks_mini)}'
                f'<line x1="42" y1="42" x2="{px:.1f}" y2="{py:.1f}" stroke="{color}" stroke-width="2.2" stroke-linecap="round"/>'
                f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="4.3" fill="{color}" stroke="#0d121c" stroke-width="1.2"/>'
                '<circle cx="42" cy="42" r="2.6" fill="#ffffff"/>'
                '</svg>'
            )
            rune_cards.append(
                f'<button type="button" class="polar-rune-btn" data-polar-rune="{widget_prefix}" '
                f'data-rune-idx="{ridx}" data-rune-ring="{ring}" data-rune-sector="{sec}" '
                f'data-rune-angle="{ang:.2f}" title="点击将第 {ridx} 枚符文投射至下方罗盘">'
                f'{rune_svg}'
                f'<span class="polar-rune-idx">#{ridx}</span>'
                '</button>'
            )

        # Build rotatable 2-ring x 13-sector Polar Decoder Compass SVG
        cx, cy = 155, 155
        spokes_svg = []
        outer_svg = []
        inner_svg = []
        for i in range(sectors):
            deg = i * (360.0 / sectors)
            rad = math.radians(deg - 90.0)
            x_sp = cx + 136 * math.cos(rad)
            y_sp = cy + 136 * math.sin(rad)
            spokes_svg.append(
                f'<line x1="{cx}" y1="{cy}" x2="{x_sp:.1f}" y2="{y_sp:.1f}" stroke="rgba(255,255,255,0.12)" stroke-width="1"/>'
            )
            ox = cx + 118 * math.cos(rad)
            oy = cy + 118 * math.sin(rad)
            ix = cx + 78 * math.cos(rad)
            iy = cy + 78 * math.sin(rad)
            och = esc(outer_ring[i]) if i < len(outer_ring) else "?"
            ich = esc(inner_ring[i]) if i < len(inner_ring) else "?"
            outer_svg.append(
                f'<text x="{ox:.1f}" y="{oy:.1f}" fill="#58e8ff" font-size="13.5" font-family="monospace" '
                f'font-weight="700" text-anchor="middle" dominant-baseline="central">{och}</text>'
            )
            inner_svg.append(
                f'<text x="{ix:.1f}" y="{iy:.1f}" fill="#ffd97d" font-size="13.5" font-family="monospace" '
                f'font-weight="700" text-anchor="middle" dominant-baseline="central">{ich}</text>'
            )
        compass_svg = (
            '<svg class="wheel-svg" viewBox="0 0 310 310" width="292" height="292" role="img" aria-label="极坐标双环译码罗盘">'
            f'<circle cx="{cx}" cy="{cy}" r="142" fill="#0f141e" stroke="rgba(88,232,255,0.42)" stroke-width="2"/>'
            f'<circle cx="{cx}" cy="{cy}" r="98" fill="#151c29" stroke="rgba(216,181,102,0.48)" stroke-width="1.5"/>'
            f'<circle cx="{cx}" cy="{cy}" r="54" fill="#0c1018" stroke="rgba(255,255,255,0.14)" stroke-width="1"/>'
            '<polygon points="155,4 148,16 162,16" fill="#d8b566"/>'
            f'<g data-polar-dial="{widget_prefix}" style="transform-origin:155px 155px;transition:transform 0.28s cubic-bezier(.22,1,.36,1);">'
            f'{"".join(spokes_svg)}'
            f'{"".join(outer_svg)}'
            f'{"".join(inner_svg)}'
            '</g>'
            f'<g data-polar-ref="{widget_prefix}" opacity="0">'
            f'<line data-polar-ref-ray="{widget_prefix}" x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy - 120}" '
            'stroke="#6cee80" stroke-width="2.4" stroke-dasharray="5 4" stroke-linecap="round"/>'
            f'<circle data-polar-ref-dot="{widget_prefix}" cx="{cx}" cy="{cy - 118}" r="12" '
            'fill="none" stroke="#6cee80" stroke-width="2.2"/>'
            '</g>'
            f'<text x="{cx}" y="{cy - 9}" fill="#98a2b3" font-size="10" text-anchor="middle">顺时针偏转</text>'
            f'<text x="{cx}" y="{cy + 14}" fill="#ffffff" font-size="20" font-family="monospace" font-weight="700" '
            f'text-anchor="middle" data-polar-shift="{widget_prefix}">+0</text>'
            '</svg>'
        )
        return (
            f'<div class="cipher-block polar-block" data-polar-widget="{widget_prefix}" data-polar-sectors="{sectors}">'
            '<div class="cipher-label">极坐标星盘符文密文（点击任意符文可向下方罗盘投射参考射线）</div>'
            f'<div class="polar-runes-row">{"".join(rune_cards)}</div>'
            '<div class="wheel-layout">'
            f'<div class="wheel-stage">{compass_svg}</div>'
            '<div class="wheel-controls">'
            '<div class="walk-start-tag">外环青色 = A–M · 内环金色 = N–Z · 共 13 等分扇区</div>'
            '<div class="wheel-btn-row">'
            f'<button type="button" class="tool-btn" data-polar-dec="{widget_prefix}">⟲ 逆时针 (-1 格)</button>'
            f'<button type="button" class="tool-btn" data-polar-inc="{widget_prefix}">顺时针 (+1 格) ⟳</button>'
            f'<button type="button" class="mini-btn" data-polar-reset="{widget_prefix}">归零</button>'
            '</div>'
            f'<div class="wheel-preview-label">当前罗盘偏转：<strong data-polar-angle="{widget_prefix}">+0 格（0.0°）</strong></div>'
            f'<div class="wheel-preview-label" data-polar-selected="{widget_prefix}">点击上方任意星盘符文，即可在罗盘上高亮其指向位置。</div>'
            '<div class="wheel-tip">提示：根据上方照片的圆形穹顶骨架数或表盘指针角度旋转罗盘对齐正北偏移，再对照逐个译出单词！</div>'
            '</div>'
            '</div>'
            '</div>'
        )

    if ptype == "visual_crypto":
        w = int(payload.get("width", 40))
        h = int(payload.get("height", 22))
        sa = esc(str(payload.get("share_a_b64", "")))
        sb = esc(str(payload.get("share_b_b64", "")))
        init_dx = int(payload.get("init_dx", 12))
        init_dy = int(payload.get("init_dy", -8))
        init_rot = "true" if payload.get("init_rotated_180") else "false"
        return (
            f'<div class="cipher-block vc-block" data-vc-widget="{widget_prefix}" '
            f'data-vc-w="{w}" data-vc-h="{h}" data-vc-a="{sa}" data-vc-b="{sb}" '
            f'data-vc-dx="{init_dx}" data-vc-dy="{init_dy}" data-vc-rot="{init_rot}">'
            '<div class="cipher-label">2-out-of-2 雪花视觉密码显影台（拖拽上层底片对齐像素 · 支持方向键 1px 微调）</div>'
            '<div class="vc-canvas-wrap">'
            f'<canvas class="vc-canvas" data-vc-canvas="{widget_prefix}" tabindex="0" aria-label="雪花视觉密码叠合画布"></canvas>'
            '</div>'
            '<div class="vc-controls">'
            '<div class="vc-btn-row">'
            f'<button type="button" class="tool-btn" data-vc-flip="{widget_prefix}">🔄 翻转 180°</button>'
            f'<button type="button" class="mini-btn" data-vc-reset="{widget_prefix}">重置初始错位</button>'
            '</div>'
            f'<span class="vc-status" data-vc-status="{widget_prefix}">偏移: ({init_dx:+d}px, {init_dy:+d}px)</span>'
            '</div>'
            '<div class="wheel-tip">手感提示：单看任一张雪花均无规律；点击画布后可用键盘 ↑ ↓ ← → 进行 1 像素微调，对齐瞬时纯黑字符会从灰雪花中凝出。</div>'
            '</div>'
        )

    if ptype == "rgb_filter":
        cw = int(payload.get("canvas_width", 560))
        ch = int(payload.get("canvas_height", 220))
        channels_json = esc(json.dumps(payload.get("channels") or {}, ensure_ascii=False))
        return (
            f'<div class="cipher-block rgb-block" data-rgb-widget="{widget_prefix}" '
            f'data-rgb-w="{cw}" data-rgb-h="{ch}" data-rgb-data="{channels_json}">'
            '<div class="cipher-label">三原色光学滤镜暗室台（拖动画布上 R / G / B 圆形滤镜剥离单一通道）</div>'
            '<div class="rgb-canvas-wrap">'
            f'<canvas class="rgb-canvas" data-rgb-canvas="{widget_prefix}" width="{cw}" height="{ch}" aria-label="三原色光学滤镜画布"></canvas>'
            '</div>'
            '<div class="rgb-toolbar">'
            '<span class="rgb-tip">拖拽画布上的 红(R) / 绿(G) / 蓝(B) 三枚圆形滤镜圆环掠过中央密文区，也可点击快捷归位：</span>'
            '<div class="rgb-btn-row">'
            f'<button type="button" class="mini-btn" data-rgb-focus="{widget_prefix}:r">聚焦红镜 R</button>'
            f'<button type="button" class="mini-btn" data-rgb-focus="{widget_prefix}:g">聚焦绿镜 G</button>'
            f'<button type="button" class="mini-btn" data-rgb-focus="{widget_prefix}:b">聚焦蓝镜 B</button>'
            f'<button type="button" class="mini-btn" data-rgb-reset="{widget_prefix}">复位三镜</button>'
            '</div>'
            '</div>'
            '</div>'
        )

    if ptype == "scytale_wrap":
        ribbon = esc(str(payload.get("ribbon", "")))
        min_c = int(payload.get("min_circumference", 3))
        max_c = int(payload.get("max_circumference", 11))
        target_c = int(payload.get("circumference", 5))
        init_c = min_c if target_c != min_c else min_c + 1
        ribbon_tiles = "".join(f'<span class="scy-ribbon-ch">{ch}</span>' for ch in str(payload.get("ribbon", "")))
        return (
            f'<div class="cipher-block scy-block" data-scytale-widget="{widget_prefix}" data-scy-ribbon="{ribbon}">'
            '<div class="cipher-label">斯巴达密码棒（Scytale）3D 圆柱缠绕工作台</div>'
            '<div class="scy-ribbon-label">展开的羊皮纸字母带：</div>'
            f'<div class="scy-ribbon-strip">{ribbon_tiles}</div>'
            '<div class="scy-slider-panel">'
            '<div class="ds-slider-header">'
            f'<span>🪵 调整石柱周长面数（{min_c} ~ {max_c} 面，对照实景照片周期特征）</span>'
            f'<span class="ds-meter">当前周长：<strong data-scy-val="{widget_prefix}">{init_c}</strong> 面</span>'
            '</div>'
            '<div class="ds-slider-row">'
            f'<button type="button" class="mini-btn" data-scy-dec="{widget_prefix}">-1</button>'
            f'<input type="range" min="{min_c}" max="{max_c}" step="1" value="{init_c}" class="ds-range" '
            f'data-scy-range="{widget_prefix}" aria-label="密码棒周长面数滑块" />'
            f'<button type="button" class="mini-btn" data-scy-inc="{widget_prefix}">+1</button>'
            '</div>'
            '</div>'
            f'<div class="scy-cylinder" data-scy-cylinder="{widget_prefix}"></div>'
            '</div>'
        )

    if ptype == "hidden_arch_code":
        symbols = list(payload.get("symbols") or [])
        sym_cards = []
        for idx, sym in enumerate(symbols):
            svg = _render_arch_symbol_svg(sym, size_px=60)
            sym_cards.append(
                '<div class="arch-sym-card">'
                f'<span class="arch-sym-idx">#{idx + 1}</span>'
                f'{svg}'
                f'<input type="text" maxlength="1" class="arch-char-input" data-arch-input="{widget_prefix}" '
                f'data-arch-idx="{idx}" placeholder="?" autocomplete="off" aria-label="第 {idx + 1} 位字符草稿" />'
                '</div>'
            )
        return (
            f'<div class="cipher-block arch-block" data-arch-widget="{widget_prefix}">'
            '<div class="cipher-label">建筑隐匿符印序列（观察几何编码规律，在下方草稿格逐位试译）</div>'
            f'<div class="arch-sym-row">{"" .join(sym_cards)}</div>'
            '<div class="grid-toolbar">'
            f'<span class="trail-display">草稿拼合预览：<strong data-arch-preview="{widget_prefix}">（逐格填入字母）</strong></span>'
            f'<button type="button" class="mini-btn" data-arch-clear="{widget_prefix}">清空草稿格</button>'
            '</div>'
            '</div>'
        )

    if ptype == "gorogoa_slices":
        slices = list(payload.get("slices") or [])
        slices_sorted = sorted(slices, key=lambda s: int(s.get("tray_order", s.get("index", 0))))
        slice_items = []
        tray_cards = []
        for pos, s in enumerate(slices_sorted):
            sid = str(s.get("id", f"slice_{pos + 1}"))
            fp = s.get("file_path")
            uri = _encode_image_data_uri(fp, max_side=640, prefer_jpeg=False) if fp else None
            init_rot = int(s.get("init_rot", 0)) % 360
            idx_num = pos + 1
            slice_items.append(
                {
                    "id": sid,
                    "label": f"切片 #{idx_num}",
                    "uri": uri or "",
                    "init_rot": init_rot,
                    "init_x": round(0.22 + 0.19 * (pos % 3), 3),
                    "init_y": round(0.25 + 0.25 * (pos // 3), 3),
                }
            )
            img_tag = (
                f'<img src="{uri}" alt="建筑实景切片 {idx_num}" class="pn-goro-thumb-img" style="transform:rotate({init_rot}deg);" draggable="false" />'
                if uri
                else '<div class="pn-goro-thumb-missing">切片缺失</div>'
            )
            tray_cards.append(
                f'<div class="pn-goro-tray-card" data-goro-card="{esc(sid)}">'
                f'<div class="pn-goro-thumb-wrap">{img_tag}<span class="pn-goro-badge">#{idx_num}</span></div>'
                f'<div class="pn-goro-card-actions">'
                f'<button type="button" class="mini-btn pn-goro-toggle-btn" data-goro-toggle="{esc(sid)}">放入画框</button>'
                f'<button type="button" class="mini-btn" data-goro-rot="{esc(sid)}">旋转 90°</button>'
                f'</div>'
                f'</div>'
            )
        cfg_json = json.dumps({"slices": slice_items}, ensure_ascii=False).replace("</", "<\\/")
        return (
            f'<div class="cipher-block pn-gorogoa-bench" data-pn-goro-widget="{widget_prefix}">'
            '<div class="cipher-label">《画中世界》实景切片叠影台 · 剔除 1 枚同楼干扰片，手动拖拽旋转拼出建筑本字</div>'
            + (
                f'<div class="pn-goro-poetic-bar">诗意二次推演：拼出建筑本字后，<strong>「{esc(str(payload.get("poetic_clue")))}」</strong>，填入最终合成的单字。</div>'
                if payload.get("poetic_clue")
                else ""
            )
            + '<div class="pn-goro-layout">'
            '<div class="pn-goro-stage-col">'
            f'<div class="pn-goro-frame" data-goro-frame="{widget_prefix}">'
            '<div class="pn-goro-guide" data-goro-guide></div>'
            f'<div class="pn-goro-layer-host" data-goro-host="{widget_prefix}"></div>'
            '<div class="pn-goro-empty-hint" data-goro-empty>点击下方任意建筑切片放入画框，拖拽叠合观察笔画</div>'
            '</div>'
            '<div class="pn-goro-controls">'
            '<div class="pn-goro-blend-group">'
            '<span class="pn-ctrl-label">叠影模式</span>'
            '<button type="button" class="mini-btn active" data-goro-blend="screen">滤色</button>'
            '<button type="button" class="mini-btn" data-goro-blend="lighten">变亮</button>'
            '<button type="button" class="mini-btn" data-goro-blend="normal">正常</button>'
            '</div>'
            '<label class="pn-slider-inline">透明度 <input type="range" min="35" max="100" value="84" data-goro-opacity /> <span data-goro-opacity-val>84%</span></label>'
            '<button type="button" class="mini-btn active" data-goro-guide-btn>结构网格</button>'
            '<button type="button" class="mini-btn" data-goro-reset>重置画框</button>'
            '</div>'
            '</div>'
            '<div class="pn-goro-tray-col">'
            '<div class="pn-goro-tray-title">实景建筑局部切片（画框内可拖拽、双击旋转 90°）</div>'
            f'<div class="pn-goro-tray">{"".join(tray_cards)}</div>'
            '</div>'
            '</div>'
            f'<script type="application/json" data-pn-goro-config="{widget_prefix}">{cfg_json}</script>'
            '</div>'
        )

    if ptype == "grand_synthesis":
        from src.ciphers.grand_synthesis_render import render_grand_synthesis_html

        return render_grand_synthesis_html(payload, widget_prefix=widget_prefix)

    if ptype == "puzzle_hunt":
        from src.ciphers.puzzlehunt_render import render_puzzlehunt_html

        return render_puzzlehunt_html(payload, widget_prefix=widget_prefix, coop_role=coop_role)

    return f"<pre class='cipher-fallback'>{esc(json.dumps(payload, ensure_ascii=False, indent=2))}</pre>"


def _render_photo_native_hero_html(
    payload: dict[str, Any],
    src_uri: str | None,
    widget_prefix: str = "pn1",
) -> str:
    """Render full-photo interactive canvas for tracing_overlay and witness_trace."""
    esc = html.escape
    ptype = str(payload.get("type", ""))
    img_w = max(1, int(payload.get("image_width", 1000) or 1000))
    img_h = max(1, int(payload.get("image_height", 750) or 750))
    base_img = (
        f'<img src="{src_uri}" alt="实景建筑交互画布" class="pn-base-photo" draggable="false" />'
        if src_uri
        else '<div class="photo-missing">未找到实景原图</div>'
    )

    if ptype == "tracing_overlay":
        sheet_w = float(payload.get("sheet_w", 0.38))
        sheet_h = float(payload.get("sheet_h", 0.38))
        init_x = float(payload.get("init_x", 0.5))
        init_y = float(payload.get("init_y", 0.5))
        init_angle = float(payload.get("init_angle", 45.0))
        init_scale = float(payload.get("init_scale", 0.85))
        init_flipped = bool(payload.get("init_flipped", False))
        target_flipped = bool(payload.get("target_flipped", False))
        segments = payload.get("segments") or []
        crosshairs = payload.get("crosshairs") or []

        seg_svg = "".join(
            f'<line x1="{float(s[0]) * 100:.2f}" y1="{float(s[1]) * 100:.2f}" '
            f'x2="{float(s[2]) * 100:.2f}" y2="{float(s[3]) * 100:.2f}" class="pn-trace-line" />'
            for s in segments
            if isinstance(s, (list, tuple)) and len(s) >= 4
        )
        ch_svg_parts = []
        for idx, ch in enumerate(crosshairs):
            cx = float(ch.get("x", 0.5)) * 100.0
            cy = float(ch.get("y", 0.5)) * 100.0
            lbl = esc(str(ch.get("label", f"{idx + 1}")))
            ch_svg_parts.append(
                f'<g class="pn-crosshair" data-ch-idx="{idx}">'
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4.2" class="pn-ch-ring" />'
                f'<line x1="{cx - 6.5:.2f}" y1="{cy:.2f}" x2="{cx + 6.5:.2f}" y2="{cy:.2f}" class="pn-ch-tick" />'
                f'<line x1="{cx:.2f}" y1="{cy - 6.5:.2f}" x2="{cx:.2f}" y2="{cy + 6.5:.2f}" class="pn-ch-tick" />'
                f'<text x="{cx + 5.2:.2f}" y="{cy - 4.2:.2f}" class="pn-ch-label">{lbl}</text>'
                '</g>'
            )
        cfg = {
            "sheet_w": sheet_w,
            "sheet_h": sheet_h,
            "target_x": float(payload.get("target_x", 0.5)),
            "target_y": float(payload.get("target_y", 0.5)),
            "target_angle": float(payload.get("target_angle", 0.0)),
            "target_scale": float(payload.get("target_scale", 1.0)),
            "target_flipped": target_flipped,
            "init_x": init_x,
            "init_y": init_y,
            "init_angle": init_angle,
            "init_scale": init_scale,
            "init_flipped": init_flipped,
            "tolerances": payload.get("tolerances") or {"pos": 0.030, "angle": 6.0, "scale": 0.08},
        }
        cfg_json = json.dumps(cfg, ensure_ascii=False).replace("</", "<\\/")
        return (
            f'<div class="pn-hero-wrap" data-pn-trace-widget="{widget_prefix}">'
            f'<div class="pn-stage pn-trace-stage" data-trace-stage style="aspect-ratio: {img_w} / {img_h};">'
            f'{base_img}'
            f'<div class="pn-trace-sheet" data-trace-sheet '
            f'style="left:{init_x * 100:.3f}%;top:{init_y * 100:.3f}%;'
            f'width:{sheet_w * 100:.3f}%;height:{sheet_h * 100:.3f}%;'
            f'transform:translate(-50%,-50%) rotate({init_angle:.2f}deg) scale({init_scale:.3f});">'
            '<svg class="pn-trace-svg" viewBox="0 0 100 100" preserveAspectRatio="none">'
            '<rect x="0.8" y="0.8" width="98.4" height="98.4" rx="1.6" class="pn-trace-border" />'
            f'{seg_svg}'
            f'{"".join(ch_svg_parts)}'
            '</svg>'
            '</div>'
            '</div>'
            '<div class="pn-float-bar">'
            '<div class="pn-bar-sliders">'
            f'<label class="pn-slider-inline">旋转 <input type="range" min="-180" max="180" step="0.5" value="{init_angle:.1f}" data-trace-angle /> <span class="pn-readout" data-trace-angle-val>{init_angle:.1f}°</span></label>'
            f'<label class="pn-slider-inline">缩放 <input type="range" min="0.50" max="1.60" step="0.01" value="{init_scale:.2f}" data-trace-scale /> <span class="pn-readout" data-trace-scale-val>{init_scale:.2f}x</span></label>'
            '</div>'
            '<div class="pn-bar-actions">'
            '<button type="button" class="mini-btn" data-trace-flip>水平翻转描图纸</button>'
            '<button type="button" class="mini-btn" data-trace-reset>复位</button>'
            '<button type="button" class="submit-btn pn-confirm-btn" data-trace-confirm>确认贴合</button>'
            '</div>'
            '</div>'
            '<div class="photo-caption">直接拖动蓝图描图纸定位 · 支持旋转、缩放与水平翻转（快捷键：方向键微调、Q/E 旋转、+/- 缩放、F 水平翻转）</div>'
            f'<script type="application/json" data-pn-trace-config="{widget_prefix}">{cfg_json}</script>'
            '</div>'
        )

    if ptype == "witness_trace":
        nodes = list(payload.get("nodes") or [])
        edges = list(payload.get("edges") or [])
        start_id = str(payload.get("start_node", ""))
        end_id = str(payload.get("end_node", ""))
        mandatory = set(str(x) for x in (payload.get("mandatory_nodes") or []))
        forbidden = list(payload.get("forbidden_edges") or [])
        forb_set = {tuple(sorted((str(a), str(b)))) for a, b in forbidden if isinstance(a, str) and isinstance(b, str)}

        node_map = {str(n["id"]): n for n in nodes if isinstance(n, dict) and "id" in n}
        scale_unit = max(12.0, min(img_w, img_h) * 0.022)

        edge_svg = []
        for edge in edges:
            if not isinstance(edge, (list, tuple)) or len(edge) < 2:
                continue
            u, v = str(edge[0]), str(edge[1])
            nu, nv = node_map.get(u), node_map.get(v)
            if not nu or not nv:
                continue
            x1, y1 = float(nu["x"]) * img_w, float(nu["y"]) * img_h
            x2, y2 = float(nv["x"]) * img_w, float(nv["y"]) * img_h
            ekey = tuple(sorted((u, v)))
            if ekey in forb_set:
                mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                r = scale_unit * 0.55
                edge_svg.append(
                    f'<g class="pn-w-forb" data-forb-edge="{esc(ekey[0])}|{esc(ekey[1])}">'
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="pn-w-edge-forbidden" />'
                    f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="{r * 1.15:.1f}" class="pn-w-forb-bg" />'
                    f'<line x1="{mx - r * 0.65:.1f}" y1="{my - r * 0.65:.1f}" x2="{mx + r * 0.65:.1f}" y2="{my + r * 0.65:.1f}" class="pn-w-forb-x" />'
                    f'<line x1="{mx + r * 0.65:.1f}" y1="{my - r * 0.65:.1f}" x2="{mx - r * 0.65:.1f}" y2="{my + r * 0.65:.1f}" class="pn-w-forb-x" />'
                    '</g>'
                )
            else:
                edge_svg.append(
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="pn-w-edge" />'
                )

        node_svg = []
        for n in nodes:
            nid = str(n["id"])
            nx, ny = float(n["x"]) * img_w, float(n["y"]) * img_h
            if nid == start_id:
                node_svg.append(
                    f'<g class="pn-w-node pn-w-start" data-w-node="{esc(nid)}">'
                    f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{scale_unit * 1.55:.1f}" class="pn-w-start-halo" />'
                    f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{scale_unit * 0.95:.1f}" class="pn-w-start-core" />'
                    '</g>'
                )
            elif nid == end_id:
                r = scale_unit * 1.05
                node_svg.append(
                    f'<g class="pn-w-node pn-w-end" data-w-node="{esc(nid)}">'
                    f'<path d="M {nx - r:.1f} {ny:.1f} A {r:.1f} {r:.1f} 0 1 1 {nx + r:.1f} {ny:.1f} L {nx + r * 0.55:.1f} {ny + r * 0.65:.1f} L {nx - r * 0.55:.1f} {ny + r * 0.65:.1f} Z" class="pn-w-end-cap" />'
                    f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{scale_unit * 0.42:.1f}" class="pn-w-end-dot" />'
                    '</g>'
                )
            elif nid in mandatory:
                sr = scale_unit * 0.95
                ir = sr * 0.42
                pts = []
                for k in range(8):
                    ang = k * (math.pi / 4.0) - math.pi / 2.0
                    rad = sr if k % 2 == 0 else ir
                    pts.append(f"{nx + rad * math.cos(ang):.1f},{ny + rad * math.sin(ang):.1f}")
                node_svg.append(
                    f'<g class="pn-w-node pn-w-star" data-w-node="{esc(nid)}" data-w-star="{esc(nid)}">'
                    f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{scale_unit * 1.25:.1f}" class="pn-w-star-halo" />'
                    f'<polygon points="{" ".join(pts)}" class="pn-w-star-poly" />'
                    '</g>'
                )
            else:
                node_svg.append(
                    f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{scale_unit * 0.48:.1f}" class="pn-w-node pn-w-dot" data-w-node="{esc(nid)}" />'
                )

        cell_markers = list(payload.get("cell_markers") or [])
        cell_svg = []
        for cm in cell_markers:
            cr = int(cm.get("row", 0))
            cc = int(cm.get("col", 0))
            col_name = str(cm.get("color", "gold"))
            mx = float(cm.get("x", 0.5)) * img_w
            my = float(cm.get("y", 0.5)) * img_h
            mr = scale_unit * 0.92
            if col_name == "gold":
                cell_svg.append(
                    f'<g class="pn-w-cell pn-w-cell-gold" data-w-cell="{cr}_{cc}">'
                    f'<rect x="{mx - mr:.1f}" y="{my - mr:.1f}" width="{mr * 2:.1f}" height="{mr * 2:.1f}" rx="{mr * 0.35:.1f}" class="pn-w-cell-shape" />'
                    '</g>'
                )
            else:
                cell_svg.append(
                    f'<g class="pn-w-cell pn-w-cell-cyan" data-w-cell="{cr}_{cc}">'
                    f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="{mr:.1f}" class="pn-w-cell-shape" />'
                    '</g>'
                )

        cfg = {
            "width": img_w,
            "height": img_h,
            "rows": int(payload.get("rows", 4) or 4),
            "cols": int(payload.get("cols", 5) or 5),
            "scale_unit": round(scale_unit, 2),
            "nodes": nodes,
            "edges": edges,
            "start_node": start_id,
            "end_node": end_id,
            "mandatory_nodes": sorted(mandatory),
            "forbidden_edges": forbidden,
            "cell_markers": cell_markers,
        }
        cfg_json = json.dumps(cfg, ensure_ascii=False).replace("</", "<\\/")
        return (
            f'<div class="pn-hero-wrap" data-pn-witness-widget="{widget_prefix}">'
            f'<div class="pn-stage pn-witness-stage" data-witness-stage style="aspect-ratio: {img_w} / {img_h};">'
            f'{base_img}'
            f'<svg class="pn-witness-svg" data-witness-svg viewBox="0 0 {img_w} {img_h}" preserveAspectRatio="xMidYMid meet">'
            f'<g class="pn-w-cells-layer">{"".join(cell_svg)}</g>'
            f'<g class="pn-w-edges-layer">{"".join(edge_svg)}</g>'
            '<g class="pn-w-path-layer" data-witness-path-layer></g>'
            f'<g class="pn-w-nodes-layer">{"".join(node_svg)}</g>'
            '</svg>'
            '</div>'
            '<div class="pn-float-bar">'
            '<div class="pn-bar-status">'
            f'<span class="pn-status-pill">星标进度：<strong data-w-star-count>0 / {len(mandatory)}</strong></span>'
            '<span class="pn-status-pill">已连节点：<strong data-w-node-count>0</strong></span>'
            '</div>'
            '<div class="pn-bar-actions">'
            '<button type="button" class="mini-btn" data-w-undo>回退一步</button>'
            '<button type="button" class="mini-btn" data-w-reset>重置路径</button>'
            '</div>'
            '</div>'
            '<div class="photo-caption">按住底部发光起点一笔画至顶部缺口：收齐全部鎏金星标、将金色(阳)方印与深青(阴)圆印彻底分隔在不同区域，并避开红色断口</div>'
            f'<script type="application/json" data-pn-witness-config="{widget_prefix}">{cfg_json}</script>'
            '</div>'
        )

    return base_img


def _render_progressive_hints_html(puzzle: dict[str, Any]) -> str:
    """Render the 3-tier progressive hint unlock bar (微光 -> 破局 -> 明示规则)."""
    esc = html.escape
    raw_hints = puzzle.get("hints")
    if isinstance(raw_hints, list) and len(raw_hints) >= 3:
        tiers = [str(raw_hints[0]), str(raw_hints[1]), str(raw_hints[2])]
    else:
        fallback = str(puzzle.get("hint", "请结合实景照片的几何特征与下方交互工具逐步推演。"))
        tiers = [
            "静心观察实景原图中的几何秩序与异常细节，不要急着套用直觉。",
            "将画面中的核心几何特征与下方工作台的元素一一对应尝试。",
            fallback,
        ]
    labels = [
        ('<span class="hint-tier-num">01</span> 第 1 阶 · 微光指引', "第 1 阶 · 微光指引"),
        ('<span class="hint-tier-num">02</span> 第 2 阶 · 破局点拨', "第 2 阶 · 破局点拨"),
        ('<span class="hint-tier-num">03</span> 第 3 阶 · 明示规则', "第 3 阶 · 明示规则"),
    ]
    payload = puzzle.get("cipher_payload") or {}
    arch_chart_html = ""
    if payload.get("type") == "hidden_arch_code":
        arch_chart_html = _build_arch_code_reference_chart_html(str(payload.get("variant", "pigpen")))

    btns = []
    panels = []
    for idx, (btn_label, panel_title) in enumerate(labels):
        disabled_attr = "" if idx == 0 else " disabled"
        locked_cls = "" if idx == 0 else " is-locked"
        btns.append(
            f'<button type="button" class="hint-tier-btn{locked_cls}" data-hint-btn="{idx}"{disabled_attr}>'
            f'{btn_label}</button>'
        )
        extra_panel = arch_chart_html if idx == 2 else ""
        panels.append(
            f'<div class="hint-tier-card" data-hint-panel="{idx}">'
            f'<div class="hint-tier-head">{panel_title}</div>'
            f'<p>{esc(tiers[idx])}</p>'
            f'{extra_panel}'
            '</div>'
        )
    return (
        '<div class="progressive-hints" id="progressiveHints">'
        '<div class="hint-bar-label">渐进式侦探锦囊（按需逐级解锁，默认零剧透）</div>'
        f'<div class="hint-btn-row">{"".join(btns)}</div>'
        f'<div class="hint-panels">{"".join(panels)}</div>'
        '</div>'
    )


def _render_glyph_reveal_html(glyph_match: list[dict[str, Any]], glyph_uri: str | None, *, is_primary: bool) -> str:
    esc = html.escape
    if not glyph_match and not glyph_uri:
        return ""
    pills = "".join(
        f'<span class="glyph-pill"><strong>{esc(str(g["char"]))}</strong> '
        f'<span class="glyph-score">{float(g.get("score", 0.0)) * 100:.0f}%</span>'
        f'<span class="glyph-reason"> · {esc(str(g.get("reason", "")))}</span></span>'
        for g in glyph_match[:3]
    )
    img_html = (
        f'<img src="{glyph_uri}" alt="建筑线框 × 朱砂红象形汉字叠加图" class="diag-photo" />'
        if glyph_uri
        else ""
    )
    heading = "建筑线框 × 象形汉字对照揭晓" if is_primary else "建筑隐藏象形字 · 视觉彩蛋"
    cls = "glyph-reveal primary" if is_primary else "glyph-reveal easter-egg"
    return (
        f'<div class="{cls}">'
        f'<h3 class="glyph-reveal-title">{heading}</h3>'
        f'<div class="glyph-pills">{pills}</div>'
        f'{img_html}'
        "</div>"
    )


def render_puzzle_card_html(
    puzzle: dict[str, Any],
    *,
    source_image_path: str | Path | None = None,
    diagnostic_image_path: str | Path | None = None,
    glyph_overlay_path: str | Path | None = None,
    coop_role: str | None = None,
    strip_solution: bool = False,
) -> str:
    """Render a self-contained single-file interactive HTML puzzle card."""
    esc = html.escape
    mode = str(puzzle.get("mode", "grid"))
    default_zh, default_en = MODE_BADGES.get(mode, (mode, mode.upper()))
    payload_obj = puzzle.get("cipher_payload") or {}
    ptype = str(payload_obj.get("type", ""))
    is_photo_native = ptype in ("tracing_overlay", "witness_trace", "gorogoa_slices")
    is_grand_synthesis = ptype == "grand_synthesis"
    is_puzzle_hunt = ptype == "puzzle_hunt"
    is_canvas_direct_solve = ptype in ("tracing_overlay", "witness_trace")
    is_coop_role_b = is_puzzle_hunt and payload_obj.get("subtype") == "asymmetric_coop" and coop_role == "b"

    difficulty = str(puzzle.get("difficulty", "normal"))
    if is_puzzle_hunt:
        badge_zh = str(puzzle.get("cipher_display_name") or default_zh)
        badge_en = str(puzzle.get("cipher_badge_en") or "PUZZLE HUNT")
        if payload_obj.get("subtype") == "asymmetric_coop":
            if coop_role == "a":
                badge_zh += " · 观测员 A"
                badge_en += " · ROLE A"
            elif coop_role == "b":
                badge_zh += " · 档案员 B"
                badge_en += " · ROLE B"
        diff_badge = '<span class="badge badge-grand-synthesis">解谜工坊 · PUZZLE HUNT</span>'
    elif is_grand_synthesis:
        badge_zh = str(puzzle.get("cipher_display_name") or default_zh)
        badge_en = str(puzzle.get("cipher_badge_en") or "GRAND SYNTHESIS")
        diff_badge = '<span class="badge badge-grand-synthesis">全维实景综合档案 · GRAND SYNTHESIS</span>'
    elif is_photo_native:
        badge_zh = str(puzzle.get("cipher_display_name") or default_zh)
        badge_en = str(puzzle.get("cipher_badge_en") or "PHOTO-NATIVE")
        diff_badge = '<span class="badge badge-photo-native">实景画布 · PHOTO-NATIVE</span>'
    elif difficulty == "mastermind":
        # Zero-spoiler badge: never leak the underlying cipher algorithm name upfront.
        badge_zh = "高阶侦探谜案"
        badge_en = "MASTERMIND CASE"
        diff_badge = '<span class="badge badge-mastermind">侦探烧脑 · MASTERMIND</span>'
    else:
        badge_zh = str(puzzle.get("cipher_display_name") or default_zh)
        badge_en = str(puzzle.get("cipher_badge_en") or default_en)
        diff_badge = (
            '<span class="badge badge-hard">双层套娃 · HARD</span>'
            if difficulty == "hard"
            else ""
        )
    hints_html = _render_progressive_hints_html(puzzle)

    lit = puzzle.get("literature") or {}
    author = esc(str(lit.get("author", "")))
    work = esc(str(lit.get("work", "")))
    raw_excerpt = str(lit.get("excerpt", ""))
    excerpt = esc(raw_excerpt)
    sim_score = lit.get("similarity_score")
    sim_badge = (
        f'<span class="lit-sim">CLIP 相似度 {float(sim_score):.2f}</span>'
        if sim_score is not None
        else '<span class="lit-sim">离线文学匹配</span>'
    )

    def _norm_for_spoiler(val: str) -> str:
        return re.sub(r"[\s，。！？、；：‘’“”\"'《》（）()\[\]·\-—…,.!?;:]+", "", str(val or "")).upper()

    candidate_answers: list[str] = []
    for raw_a in (
        puzzle.get("answer"),
        *(puzzle.get("accepted_answers") or []),
        payload_obj.get("answer") if isinstance(payload_obj, dict) else None,
        payload_obj.get("target_phrase") if isinstance(payload_obj, dict) else None,
        payload_obj.get("target_word") if isinstance(payload_obj, dict) else None,
    ):
        if raw_a:
            candidate_answers.append(str(raw_a))
    norm_excerpt = _norm_for_spoiler(raw_excerpt)
    excerpt_leaks_answer = False
    for cand in candidate_answers:
        norm_cand = _norm_for_spoiler(cand)
        if len(norm_cand) >= 2 and norm_cand in norm_excerpt:
            excerpt_leaks_answer = True
            break
    if excerpt_leaks_answer:
        epigraph_quote_html = '<p class="lit-quote lit-quote-sealed">「原诗节选与本题密语重合，已自动封缄；解开谜题后在下方解锁完整赏析」</p>'
        unlocked_lit_html = (
            '<blockquote class="lit-card" style="margin-top:14px;">'
            f'<p class="lit-quote">“{excerpt}”</p>'
            f'<div class="lit-meta"><span>—— {author} {work} · 原诗已解锁</span></div>'
            '</blockquote>'
        )
    else:
        epigraph_quote_html = f'<p class="lit-quote">“{excerpt}”</p>'
        unlocked_lit_html = ""

    if is_coop_role_b:
        src_uri = None
        diag_uri = None
        glyph_uri = None
    else:
        src_uri = _encode_image_data_uri(source_image_path or puzzle.get("source_image"), max_side=1400, prefer_jpeg=True)
        diag_uri = _encode_image_data_uri(
            diagnostic_image_path or puzzle.get("diagnostic_image"), max_side=1600, prefer_jpeg=False
        )
        glyph_uri = _encode_image_data_uri(
            glyph_overlay_path or puzzle.get("glyph_overlay_image"), max_side=1400, prefer_jpeg=True
        )
    glyph_reveal_html = _render_glyph_reveal_html(
        list(puzzle.get("glyph_match") or []),
        glyph_uri,
        is_primary=(mode == "glyph"),
    )

    src_img_html = (
        f'<img src="{src_uri}" alt="实景现场原图" class="scene-photo" />'
        if src_uri
        else '<div class="photo-missing">未找到实景原图</div>'
    )
    diag_img_html = (
        f'<img src="{diag_uri}" alt="2×2 几何视觉解析图" class="diag-photo" />'
        if (diag_uri and not strip_solution)
        else ""
    )
    if strip_solution:
        unlocked_lit_html = ""
        glyph_reveal_html = ""

    step_prefix_re = re.compile(r"^\s*\d+[\.、]\s*")
    steps_html = (
        ""
        if strip_solution
        else "".join(
            f"<li>{esc(step_prefix_re.sub('', str(step)))}</li>"
            for step in (puzzle.get("solution_steps") or [])
        )
    )
    riddle_body_html = esc(str(puzzle.get("riddle_body", ""))).replace("\n", "<br/>")
    if is_canvas_direct_solve:
        photo_section_html = _render_photo_native_hero_html(payload_obj, src_uri)
        cipher_html = ""
        scratchpad_html = ""
        answer_form_html = ""
    else:
        if is_puzzle_hunt:
            from src.ciphers.puzzlehunt_render import render_puzzlehunt_hero_html

            photo_section_html = render_puzzlehunt_hero_html(payload_obj, src_uri, coop_role=coop_role)
        elif is_grand_synthesis:
            from src.ciphers.grand_synthesis_render import render_grand_synthesis_hero_html

            photo_section_html = render_grand_synthesis_hero_html(payload_obj, src_uri)
        else:
            photo_section_html = f'{src_img_html}<div class="photo-caption">实景原图（无剧透标注）</div>'
        cipher_html = _render_cipher_payload_html(payload_obj, coop_role=coop_role)
        scratchpad_html = (
            '<details class="scratchpad-box">'
            '<summary><span class="scratchpad-kicker">SCRATCHPAD</span><span>侦探草稿纸 · 随时记录字母、偏移量或排除思路</span></summary>'
            '<textarea id="detectiveScratchpad" class="scratchpad-area" placeholder="在此自由记录你的推理笔记、密钥候选或排除过程..."></textarea>'
            '<div class="scratchpad-actions"><button type="button" class="mini-btn" id="clearScratchpadBtn">清空草稿</button></div>'
            '</details>'
        )
        if ptype == "gorogoa_slices" or (is_puzzle_hunt and payload_obj.get("subtype") == "facade_nonogram"):
            ans_placeholder = "输入你推演出的单个汉字..."
        elif is_puzzle_hunt and payload_obj.get("subtype") == "facade_star_battle":
            ans_placeholder = "输入顶层到底层连读出的五言诗句..."
        elif is_puzzle_hunt and payload_obj.get("subtype") in ("arch_isis", "arch_logic_zebra", "facade_slitherlink", "hanzi_dropquote", "photo_aha_rebus", "asymmetric_coop"):
            ans_placeholder = "输入你推演提取出的四字密语..."
        elif is_grand_synthesis and payload_obj.get("subtype") == "oriental_bagua":
            ans_placeholder = "输入你破译出的四字成语..."
        elif is_grand_synthesis:
            ans_placeholder = "输入你破译出的英文密语..."
        else:
            ans_placeholder = "输入你推算出的密码..."
        answer_form_html = (
            '<form class="answer-form" id="puzzleForm" autocomplete="off">'
            f'<input type="text" id="answerInput" class="answer-input" placeholder="{ans_placeholder}" aria-label="输入密码" required />'
            '<button type="submit" class="submit-btn">提交解密</button>'
            '</form>'
        )

    has_workbench = bool(cipher_html.strip())
    workbench_section_html = (
        '<section class="arch-section arch-section-workbench">'
        '<div class="section-kicker"><span class="kicker-num">03</span><span class="kicker-zh">实景工作台</span><span class="kicker-en">WORKBENCH</span></div>'
        f'{cipher_html}'
        '</section>'
        if has_workbench
        else ""
    )
    field_notes_num = "04" if has_workbench else "03"
    verify_num = "05" if has_workbench else "04"
    verify_label_zh = "画布交互核验" if is_canvas_direct_solve else "密语核验"
    verify_note_html = (
        '<p class="verify-canvas-note">本题直接在上方实景画布完成交互核验，达成目标后下方将自动解锁完整几何解析。</p>'
        if is_canvas_direct_solve
        else ""
    )

    puzzle_id_js = json.dumps(str(puzzle.get("puzzle_id", "")))
    verify_hash_js = json.dumps("" if strip_solution else str(puzzle.get("verify_hash", "")))
    strip_solution_js = "true" if strip_solution else "false"
    widget_js = _build_widget_js(cipher_html)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{esc(str(puzzle.get("riddle_title", "城市实景几何谜题")))}</title>
<style>
  :root {{
    --bg: #0a0b0e;
    --surface: #12151d;
    --surface-2: #171b24;
    --surface-3: #1d222e;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.14);
    --border-brass: rgba(214, 178, 110, 0.30);
    --text: #edf0f5;
    --text-soft: #c9d1df;
    --muted: #828c9e;
    --cyan: #5eead4;
    --gold: #d6b26e;
    --gold-bright: #efd59f;
    --emerald: #4ade80;
    --danger: #f87171;
    --serif: "Songti SC", "STSong", "Noto Serif CJK SC", "Source Han Serif SC", Georgia, serif;
    --sans: "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", -apple-system, BlinkMacSystemFont, sans-serif;
    --mono: "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
  }}
  html[data-theme="daylight"] {{
    --bg: #f4efe4;
    --surface: #fbf9f4;
    --surface-2: #f1ece1;
    --surface-3: #e7e0d0;
    --border: rgba(20, 25, 35, 0.14);
    --border-strong: rgba(20, 25, 35, 0.24);
    --border-brass: rgba(140, 94, 26, 0.38);
    --text: #141923;
    --text-soft: #2e3748;
    --muted: #5a657a;
    --cyan: #0f766e;
    --gold: #8c5e1a;
    --gold-bright: #6f480f;
    --emerald: #15803d;
    --danger: #b91c1c;
  }}
  html[data-theme="daylight"] body {{
    background-image:
      radial-gradient(ellipse 80% 42% at 50% -8%, rgba(140, 94, 26, 0.08), transparent 64%),
      linear-gradient(to right, rgba(20, 25, 35, 0.04) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(20, 25, 35, 0.04) 1px, transparent 1px);
  }}
  html[data-theme="daylight"] .card {{
    box-shadow: 0 12px 32px rgba(20, 25, 35, 0.10);
  }}
  html[data-theme="daylight"] .topbar {{
    background: #f1ece1;
    border-bottom-color: rgba(20, 25, 35, 0.12);
  }}
  html[data-theme="daylight"] .answer-input,
  html[data-theme="daylight"] .scratch-area {{
    background: #ffffff;
    color: #141923;
    border-color: rgba(20, 25, 35, 0.22);
  }}
  html[data-theme="daylight"] .submit-btn {{
    background: #8c5e1a;
    color: #ffffff;
  }}
  html[data-theme="daylight"] .hint-btn {{
    background: #f1ece1;
    color: #141923;
    border-color: rgba(140, 94, 26, 0.35);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 32px 18px 64px;
    background-color: var(--bg);
    background-image:
      radial-gradient(ellipse 80% 42% at 50% -8%, rgba(214, 178, 110, 0.08), transparent 64%),
      linear-gradient(to right, rgba(255, 255, 255, 0.024) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(255, 255, 255, 0.024) 1px, transparent 1px);
    background-size: 100% 100%, 44px 44px, 44px 44px;
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.7;
    -webkit-font-smoothing: antialiased;
  }}
  body.in-iframe {{
    padding: 0;
    background: var(--surface);
    background-image: none;
  }}
  .card {{
    max-width: 880px;
    margin: 0 auto;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.55);
  }}
  .topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 16px 24px;
    background: rgba(10, 12, 16, 0.6);
    border-bottom: 1px solid var(--border);
  }}
  .badge-group {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .badge {{
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.05em;
    background: rgba(88, 232, 255, 0.12);
    color: var(--cyan);
    border: 1px solid rgba(88, 232, 255, 0.35);
  }}
  .badge-hard {{
    background: rgba(216, 181, 102, 0.18);
    color: var(--gold);
    border-color: rgba(216, 181, 102, 0.5);
  }}
  .badge-sub {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }}
  .photo-wrap {{
    position: relative;
    background: #0b0d11;
    display: flex;
    justify-content: center;
    border-bottom: 1px solid var(--border);
  }}
  .scene-photo {{
    display: block;
    width: 100%;
    max-height: 520px;
    object-fit: contain;
  }}
  .photo-missing {{
    padding: 40px;
    color: var(--muted);
    font-size: 14px;
  }}
  .photo-caption {{
    position: absolute;
    left: 14px;
    bottom: 12px;
    padding: 4px 10px;
    border-radius: 6px;
    background: rgba(10, 12, 16, 0.78);
    color: #d0d7e2;
    font-size: 12px;
    letter-spacing: 0.03em;
    backdrop-filter: blur(6px);
  }}
  .content {{ padding: 26px 28px 32px; }}
  .lit-card {{
    position: relative;
    margin: 0 0 24px;
    padding: 18px 22px;
    background: linear-gradient(135deg, rgba(216, 181, 102, 0.09), rgba(216, 181, 102, 0.02));
    border-left: 3px solid var(--gold);
    border-radius: 0 10px 10px 0;
  }}
  .lit-quote {{
    margin: 0 0 10px;
    font-family: var(--serif);
    font-size: 17px;
    line-height: 1.85;
    color: #f3e7c9;
  }}
  .lit-meta {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 13px;
    color: var(--gold);
  }}
  .lit-sim {{
    font-family: var(--mono);
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(216, 181, 102, 0.14);
    color: #e9cf91;
  }}
  h1 {{
    margin: 0 0 10px;
    font-size: 22px;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: 0.02em;
  }}
  .riddle-body {{
    margin: 0 0 22px;
    color: #d6dde8;
    font-size: 15px;
  }}
  .cipher-block {{
    margin: 0 0 22px;
    padding: 18px 20px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
  }}
  .cipher-label {{
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: var(--cyan);
    margin-bottom: 12px;
    text-transform: uppercase;
  }}
  .ciphertext-box {{
    font-family: var(--mono);
    font-size: 28px;
    font-weight: 700;
    letter-spacing: 0.24em;
    text-align: center;
    padding: 16px 12px;
    border-radius: 8px;
    background: #10141c;
    color: #ffffff;
    border: 1px dashed rgba(88, 232, 255, 0.45);
    word-break: break-all;
    transition: transform 0.35s cubic-bezier(.22,1,.36,1), border-color 0.2s ease;
  }}
  .alphabet-strip {{
    margin-top: 10px;
    font-family: var(--mono);
    font-size: 11px;
    text-align: center;
    color: var(--muted);
    letter-spacing: 0.08em;
    overflow-x: auto;
  }}
  .format-badge {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    padding: 14px 16px;
    background: #10141c;
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 16px;
    color: #ffffff;
  }}
  .format-ex {{ font-size: 13px; color: var(--muted); }}
  .table-scroll {{ overflow-x: auto; }}
  .cipher-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
  }}
  .cipher-table th, .cipher-table td {{
    border: 1px solid rgba(255, 255, 255, 0.1);
    padding: 9px 10px;
    text-align: center;
  }}
  .cipher-table th {{
    background: rgba(88, 232, 255, 0.08);
    color: var(--cyan);
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
  }}
  .matrix-table td {{
    font-family: var(--mono);
    font-weight: 600;
    color: #f0f4f8;
    background: rgba(16, 20, 28, 0.55);
  }}
  .interactive-cell {{
    cursor: pointer;
    user-select: none;
    transition: background 0.14s ease, color 0.14s ease, box-shadow 0.14s ease, transform 0.1s ease;
  }}
  .interactive-cell:hover {{
    background: rgba(88, 232, 255, 0.18) !important;
  }}
  .interactive-cell.marked {{
    background: rgba(216, 181, 102, 0.28) !important;
    color: #fff6d6 !important;
    box-shadow: inset 0 0 0 2px var(--gold);
  }}
  .grid-toolbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 13px;
    color: var(--muted);
  }}
  .trail-display strong {{
    color: var(--gold);
    font-family: var(--mono);
    letter-spacing: 0.08em;
  }}
  .walk-banner {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
    padding: 10px 12px;
    border-radius: 8px;
    background: #10141c;
    border: 1px solid rgba(88, 232, 255, 0.25);
  }}
  .walk-start-tag {{
    font-size: 13px;
    color: var(--gold);
    font-weight: 600;
  }}
  .walk-steps {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .step-pill {{
    padding: 3px 10px;
    border-radius: 6px;
    background: rgba(88, 232, 255, 0.15);
    border: 1px solid rgba(88, 232, 255, 0.4);
    color: #ffffff;
    font-family: var(--mono);
    font-size: 14px;
    font-weight: 700;
  }}
  .bit-weight {{
    display: block;
    font-size: 10px;
    color: var(--gold);
  }}
  .bit-cell {{
    font-size: 18px;
  }}
  .bit-on {{ color: #ffd97d !important; text-shadow: 0 0 10px rgba(216, 181, 102, 0.55); }}
  .bit-off {{ color: #5c6678 !important; }}
  .bit-sub {{
    display: block;
    font-size: 10px;
    color: var(--muted);
  }}
  .wheel-layout {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 20px;
    margin-top: 14px;
  }}
  .wheel-stage {{
    flex: 0 0 auto;
    display: flex;
    justify-content: center;
  }}
  .wheel-controls {{
    flex: 1 1 240px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .wheel-btn-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .tool-btn {{
    padding: 8px 14px;
    border-radius: 8px;
    border: 1px solid rgba(88, 232, 255, 0.4);
    background: rgba(88, 232, 255, 0.12);
    color: #e6fbff;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, transform 0.1s ease;
  }}
  .tool-btn:hover {{ background: rgba(88, 232, 255, 0.24); transform: translateY(-1px); }}
  .mini-btn {{
    padding: 5px 11px;
    border-radius: 7px;
    border: 1px solid rgba(255, 255, 255, 0.16);
    background: rgba(255, 255, 255, 0.05);
    color: #d6dde8;
    font-size: 12px;
    cursor: pointer;
  }}
  .mini-btn:hover {{ background: rgba(255, 255, 255, 0.12); }}
  .wheel-preview-label {{
    font-size: 12px;
    color: var(--muted);
  }}
  .wheel-preview-box {{
    padding: 10px 12px;
    border-radius: 8px;
    background: #10141c;
    border: 1px solid rgba(216, 181, 102, 0.35);
    font-family: var(--mono);
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: var(--gold);
    text-align: center;
    word-break: break-all;
  }}
  .wheel-tip {{
    font-size: 12px;
    color: var(--muted);
  }}
  .dial-node.marked .dial-node-bg {{
    fill: rgba(216, 181, 102, 0.32);
    stroke: var(--gold);
    stroke-width: 2.5;
  }}
  .rail-meta {{
    margin-top: 10px;
    font-size: 13px;
    color: var(--muted);
    text-align: center;
  }}
  .rail-meta code {{
    color: var(--gold);
    font-family: var(--mono);
  }}
  .rail-controls {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin-top: 12px;
    font-size: 13px;
    color: #d6dde8;
  }}
  .rail-val {{
    font-family: var(--mono);
    font-size: 16px;
    color: var(--cyan);
    min-width: 22px;
    text-align: center;
  }}
  .rail-board {{
    margin-top: 12px;
    overflow-x: auto;
    padding: 10px;
    border-radius: 8px;
    background: #10141c;
    font-family: var(--mono);
    font-size: 13px;
    line-height: 1.8;
    color: var(--cyan);
    white-space: pre;
    text-align: center;
  }}
  .mirror-toolbar {{
    display: flex;
    justify-content: center;
    margin-bottom: 12px;
  }}
  .mirror-split {{
    display: flex;
    align-items: stretch;
    gap: 14px;
    transition: transform 0.35s cubic-bezier(.22,1,.36,1);
  }}
  .mirror-pane {{
    flex: 1 1 0;
    padding: 16px 12px;
    border-radius: 10px;
    background: #10141c;
    border: 1px dashed rgba(88, 232, 255, 0.35);
    text-align: center;
  }}
  .mirror-pane-title {{
    font-size: 11px;
    color: var(--muted);
    letter-spacing: 0.08em;
    margin-bottom: 8px;
  }}
  .mirror-code {{
    font-family: var(--mono);
    font-size: 24px;
    font-weight: 700;
    letter-spacing: 0.18em;
    color: #ffffff;
    word-break: break-all;
  }}
  .mirror-axis {{
    width: 2px;
    background: linear-gradient(180deg, transparent, var(--gold), transparent);
  }}
  .mirrored {{
    transform: scaleX(-1);
  }}
  .mirrored .mirror-pane, .ciphertext-box.mirrored {{
    border-color: var(--gold);
  }}
  .mini-details {{
    margin-top: 12px;
    padding: 8px 12px;
    border-radius: 8px;
    background: rgba(16, 20, 28, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.08);
  }}
  .mini-details summary {{
    cursor: pointer;
    font-size: 13px;
    color: var(--gold);
    font-weight: 600;
  }}
  .atbash-table {{
    margin-top: 10px;
    overflow-x: auto;
  }}
  .atbash-row {{
    display: grid;
    grid-template-columns: repeat(13, minmax(22px, 1fr));
    text-align: center;
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 700;
  }}
  .atbash-top {{ color: var(--cyan); }}
  .atbash-mid {{ color: var(--muted); font-size: 11px; }}
  .atbash-bot {{ color: var(--gold); }}
  .ray-rules {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    margin-bottom: 14px;
  }}
  .ray-rule-pill {{
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(16, 20, 28, 0.8);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #d6dde8;
  }}
  .ray-rule-pill strong {{ color: var(--cyan); }}
  .trapezoid-stage {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    padding: 18px 10px;
    border-radius: 10px;
    background: linear-gradient(180deg, #10141c 0%, #0b0e15 100%);
    border: 1px solid rgba(88, 232, 255, 0.22);
    overflow-x: auto;
  }}
  .trapezoid-row {{
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .trap-cell {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 2.1em;
    height: 2.1em;
    padding: 0 6px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    font-family: var(--mono);
    font-weight: 700;
    color: #e6ecf5;
  }}
  .trap-left, .trap-right {{ border-color: rgba(88, 232, 255, 0.32); }}
  .trap-center {{ border-color: rgba(216, 181, 102, 0.35); }}
  .trapezoid-vp-marker {{
    margin-top: 8px;
    text-align: center;
    font-size: 11px;
    letter-spacing: 0.16em;
    color: var(--muted);
  }}
  .crossword-grid {{
    display: grid;
    grid-template-columns: repeat(4, 62px);
    grid-template-rows: repeat(4, 62px);
    gap: 8px;
    justify-content: center;
    margin: 10px auto 16px;
  }}
  .cw-cell {{
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    font-family: var(--serif);
    font-size: 26px;
    font-weight: 700;
  }}
  .cw-empty {{ background: transparent; }}
  .cw-filled {{
    background: #10141c;
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #f3e7c9;
  }}
  .cw-center {{
    background: linear-gradient(135deg, rgba(216, 181, 102, 0.25), rgba(224, 62, 45, 0.18));
    border: 2px solid var(--gold);
    color: var(--gold);
    box-shadow: 0 0 18px rgba(216, 181, 102, 0.32);
  }}
  .crossword-clues {{
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: 13px;
    color: #d6dde8;
    background: rgba(16, 20, 28, 0.65);
    padding: 12px 14px;
    border-radius: 8px;
  }}
  .clue-tag {{
    display: inline-block;
    padding: 1px 7px;
    margin-right: 6px;
    border-radius: 4px;
    background: rgba(216, 181, 102, 0.16);
    color: var(--gold);
    font-size: 12px;
    font-weight: 600;
  }}
  .hard-wrapper {{
    display: flex;
    flex-direction: column;
    gap: 12px;
    margin-bottom: 22px;
  }}
  .hard-stage {{
    padding: 16px;
    border-radius: 14px;
    background: rgba(16, 20, 28, 0.45);
    border: 1px solid rgba(88, 232, 255, 0.22);
  }}
  .hard-stage-2 {{
    border-color: rgba(216, 181, 102, 0.35);
  }}
  .hard-stage .cipher-block {{ margin-bottom: 0; }}
  .hard-stage-header {{
    font-size: 14px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .stage-pill {{
    padding: 2px 8px;
    border-radius: 999px;
    font-family: var(--mono);
    font-size: 11px;
    background: rgba(88, 232, 255, 0.16);
    color: var(--cyan);
  }}
  .stage-pill-2 {{
    background: rgba(216, 181, 102, 0.2);
    color: var(--gold);
  }}
  .hard-arrow {{
    text-align: center;
    font-size: 13px;
    color: var(--gold);
    font-weight: 600;
  }}
  .hard-rule-box {{
    margin-bottom: 12px;
    padding: 10px 14px;
    border-radius: 8px;
    background: rgba(216, 181, 102, 0.08);
    border-left: 3px solid var(--gold);
    font-size: 13px;
    color: #f3e7c9;
  }}
  .keystrip-row {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .keystrip-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 8px;
    background: #10141c;
    border: 1px solid rgba(216, 181, 102, 0.35);
  }}
  .ks-num {{ font-family: var(--mono); font-size: 12px; color: var(--cyan); }}
  .ks-char {{ font-family: var(--serif); font-size: 18px; font-weight: 700; color: var(--gold); }}
  .grid-cards-table td {{
    background: rgba(16, 20, 28, 0.55);
    padding: 12px 10px;
  }}
  .cell-tag {{
    display: block;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .cell-code {{
    display: block;
    font-family: var(--mono);
    font-size: 15px;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: 0.06em;
  }}
  .mono-accent {{ font-family: var(--mono); color: var(--cyan); font-weight: 600; }}
  .mono-code {{ font-family: var(--mono); color: #ffffff; font-weight: 700; letter-spacing: 0.06em; }}
  details.hint-box {{
    margin: 0 0 22px;
    padding: 12px 16px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  details.hint-box summary {{
    cursor: pointer;
    color: var(--gold);
    font-size: 14px;
    font-weight: 600;
    user-select: none;
  }}
  details.hint-box p {{
    margin: 10px 0 0;
    color: #d6dde8;
    font-size: 14px;
  }}
  .answer-form {{
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .answer-input {{
    flex: 1 1 240px;
    padding: 12px 16px;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.16);
    background: #10141c;
    color: #ffffff;
    font-family: var(--mono);
    font-size: 16px;
    letter-spacing: 0.08em;
    outline: none;
  }}
  .answer-input:focus {{
    border-color: var(--cyan);
    box-shadow: 0 0 0 3px rgba(88, 232, 255, 0.15);
  }}
  .submit-btn {{
    padding: 12px 24px;
    border: none;
    border-radius: 10px;
    background: linear-gradient(135deg, #3bd3f0, #2398d8);
    color: #081018;
    font-size: 15px;
    font-weight: 700;
    cursor: pointer;
    transition: transform 0.12s ease, filter 0.15s ease;
  }}
  .submit-btn:hover {{ filter: brightness(1.08); transform: translateY(-1px); }}
  .feedback {{
    margin-top: 14px;
    min-height: 24px;
    font-size: 14px;
    font-weight: 600;
  }}
  .feedback.err {{ color: var(--danger); }}
  .feedback.ok {{ color: var(--emerald); }}
  @keyframes unlockPop {{
    0% {{ opacity: 0; transform: translateY(14px) scale(0.98); }}
    100% {{ opacity: 1; transform: translateY(0) scale(1); }}
  }}
  .unlock-panel {{
    display: none;
    margin-top: 24px;
    padding: 22px;
    border-radius: 12px;
    background: linear-gradient(160deg, rgba(108, 238, 128, 0.11), rgba(88, 232, 255, 0.05));
    border: 1px solid rgba(108, 238, 128, 0.4);
  }}
  .unlock-panel.visible {{
    display: block;
    animation: unlockPop 0.45s cubic-bezier(.22,1,.36,1) both;
  }}
  .unlock-title {{
    margin: 0 0 12px;
    font-size: 18px;
    color: var(--emerald);
  }}
  .diag-photo {{
    width: 100%;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    margin: 12px 0 16px;
  }}
  .steps-list {{
    margin: 0;
    padding-left: 20px;
    color: #e2e8f0;
    font-size: 14px;
  }}
  .steps-list li {{ margin-bottom: 6px; }}
  .glyph-formula-block {{
    border-color: rgba(216, 181, 102, 0.35);
    background: linear-gradient(135deg, rgba(224, 62, 45, 0.08), rgba(216, 181, 102, 0.06));
  }}
  .glyph-formula {{
    font-family: var(--serif);
    font-size: 22px;
    font-weight: 700;
    text-align: center;
    color: #f7e9c6;
    padding: 14px 12px;
    border-radius: 8px;
    background: #10141c;
    border: 1px dashed rgba(216, 181, 102, 0.45);
    letter-spacing: 0.06em;
  }}
  .glyph-radical-note {{
    margin-top: 10px;
    text-align: center;
    font-size: 13px;
    color: var(--muted);
  }}
  .glyph-radical-note strong {{ color: var(--gold); }}
  .glyph-reveal {{
    margin-top: 18px;
    padding-top: 16px;
    border-top: 1px solid rgba(255, 255, 255, 0.1);
  }}
  .glyph-reveal.primary {{
    margin-top: 4px;
    padding-top: 0;
    border-top: none;
  }}
  .glyph-reveal-title {{
    margin: 0 0 10px;
    font-size: 15px;
    color: var(--gold);
    letter-spacing: 0.04em;
  }}
  .glyph-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .glyph-pill {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(224, 62, 45, 0.14);
    border: 1px solid rgba(224, 62, 45, 0.38);
    font-size: 13px;
    color: #f8d8d3;
  }}
  .glyph-pill strong {{
    font-family: var(--serif);
    font-size: 16px;
    color: #ff8070;
  }}
  .glyph-score {{
    font-family: var(--mono);
    font-size: 12px;
    color: var(--gold);
  }}
  .glyph-reason {{
    font-size: 12px;
    color: var(--muted);
  }}
  .badge-mastermind {{
    background: linear-gradient(135deg, rgba(224, 62, 45, 0.24), rgba(216, 181, 102, 0.24));
    color: #ffd98a;
    border-color: rgba(240, 120, 90, 0.55);
  }}
  /* --- Progressive 3-Tier Hints --- */
  .progressive-hints {{
    margin: 0 0 18px;
    padding: 14px 16px;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid var(--border);
  }}
  .hint-bar-label {{
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 10px;
    letter-spacing: 0.04em;
  }}
  .hint-btn-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .hint-tier-btn {{
    padding: 7px 13px;
    border-radius: 8px;
    border: 1px solid rgba(216, 181, 102, 0.45);
    background: rgba(216, 181, 102, 0.12);
    color: #f5df9d;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.18s ease;
  }}
  .hint-tier-btn:hover:not(:disabled) {{
    background: rgba(216, 181, 102, 0.24);
    transform: translateY(-1px);
  }}
  .hint-tier-btn.is-locked,
  .hint-tier-btn:disabled {{
    opacity: 0.38;
    cursor: not-allowed;
    border-color: rgba(255, 255, 255, 0.12);
    background: rgba(255, 255, 255, 0.03);
    color: var(--muted);
  }}
  .hint-tier-btn.revealed {{
    border-color: rgba(88, 232, 255, 0.45);
    background: rgba(88, 232, 255, 0.12);
    color: var(--cyan);
  }}
  .hint-panels {{
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-top: 10px;
  }}
  .hint-tier-card {{
    display: none;
    padding: 11px 14px;
    border-radius: 9px;
    background: #10141c;
    border-left: 3px solid var(--gold);
    animation: unlockPop 0.28s ease both;
  }}
  .hint-tier-card.visible {{ display: block; }}
  .hint-tier-head {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: var(--gold);
    margin-bottom: 4px;
  }}
  .hint-tier-card p {{
    margin: 0;
    font-size: 13.5px;
    color: #dfe6f0;
  }}
  /* --- Collapsible Detective Scratchpad --- */
  .scratchpad-box {{
    margin: 0 0 18px;
    padding: 10px 14px;
    border-radius: 10px;
    background: rgba(16, 20, 28, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.09);
  }}
  .scratchpad-box summary {{
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    color: var(--cyan);
    user-select: none;
  }}
  .scratchpad-area {{
    width: 100%;
    min-height: 82px;
    margin-top: 10px;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: #0c1017;
    color: #f3e7c9;
    font-family: var(--mono);
    font-size: 13px;
    line-height: 1.6;
    resize: vertical;
    outline: none;
  }}
  .scratchpad-area:focus {{ border-color: var(--gold); }}
  .scratchpad-actions {{
    display: flex;
    justify-content: flex-end;
    margin-top: 6px;
  }}
  /* --- Mastermind 1: Cardan Grille --- */
  .cg-controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin-bottom: 16px;
  }}
  .cg-angle-badge {{
    padding: 6px 12px;
    border-radius: 999px;
    background: #10141c;
    border: 1px solid rgba(216, 181, 102, 0.38);
    font-size: 13px;
    color: #d6dde8;
  }}
  .cg-angle-badge strong {{ color: var(--gold); font-family: var(--mono); }}
  .cg-stage-wrap {{
    display: flex;
    justify-content: center;
    padding: 10px 0;
  }}
  .cg-stage {{
    position: relative;
    width: min(340px, 84vw);
    height: min(340px, 84vw);
    border-radius: 12px;
    overflow: hidden;
    border: 2px solid rgba(216, 181, 102, 0.45);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5);
    background: #0d1118;
  }}
  .cg-grid, .cg-mask {{
    position: absolute;
    inset: 0;
    display: grid;
    grid-template-columns: repeat(var(--cg-size, 5), 1fr);
    grid-template-rows: repeat(var(--cg-size, 5), 1fr);
  }}
  .cg-cell {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--serif);
    font-size: clamp(18px, 4.4vw, 26px);
    font-weight: 700;
    color: #9ba7b8;
    border: 1px solid rgba(255, 255, 255, 0.07);
    transition: color 0.25s ease, text-shadow 0.25s ease, background 0.25s ease;
  }}
  .cg-cell.cg-lit {{
    color: #fff5cf;
    background: rgba(216, 181, 102, 0.16);
    text-shadow: 0 0 12px rgba(216, 181, 102, 0.7);
  }}
  .cg-mask {{
    pointer-events: none;
    transform-origin: center center;
    transition: transform 0.42s cubic-bezier(.22, 1, .36, 1);
  }}
  .cg-opaque {{
    background: rgba(11, 16, 26, 0.87);
    border: 1px solid rgba(88, 232, 255, 0.14);
  }}
  .cg-hole {{
    background: rgba(88, 232, 255, 0.06);
    border: 2px solid var(--gold);
    box-shadow: inset 0 0 14px rgba(88, 232, 255, 0.35), 0 0 10px rgba(216, 181, 102, 0.3);
  }}
  .cg-readout {{
    margin-top: 14px;
    padding: 12px 16px;
    border-radius: 10px;
    background: #10141c;
    border: 1px solid rgba(88, 232, 255, 0.25);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .cg-readout-label {{ font-size: 13px; color: var(--muted); }}
  .cg-readout-val {{
    font-family: var(--serif);
    font-size: 22px;
    letter-spacing: 0.22em;
    color: var(--gold);
  }}
  /* --- Mastermind 2: Depth Strata Optical Focus --- */
  .ds-slider-panel {{
    padding: 14px 16px;
    border-radius: 10px;
    background: #10141c;
    border: 1px solid rgba(88, 232, 255, 0.28);
    margin-bottom: 14px;
  }}
  .ds-slider-header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    font-size: 13px;
    color: #d6dde8;
    margin-bottom: 10px;
  }}
  .ds-meter strong {{ color: var(--cyan); font-family: var(--mono); font-size: 15px; }}
  .ds-slider-row {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .ds-range {{
    flex: 1 1 auto;
    accent-color: #58e8ff;
    cursor: pointer;
    height: 6px;
  }}
  .ds-viewport {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    padding: 16px;
    border-radius: 12px;
    background: radial-gradient(circle at center, #141b28 0%, #0b0e15 100%);
    border: 1px solid rgba(255, 255, 255, 0.1);
  }}
  .ds-layer {{
    padding: 14px 14px 16px;
    border-radius: 10px;
    background: rgba(20, 26, 38, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.12);
    text-align: center;
    cursor: pointer;
    user-select: none;
    transition: border-color 0.18s ease, box-shadow 0.18s ease, transform 0.12s ease;
  }}
  .ds-layer.ds-in-focus {{
    border-color: var(--gold);
    box-shadow: 0 0 18px rgba(88, 232, 255, 0.28), inset 0 0 0 1px rgba(216, 181, 102, 0.45);
    transform: translateY(-1px);
  }}
  .ds-layer.ds-decoy.ds-near-peak {{
    border-color: rgba(255, 107, 122, 0.42);
  }}
  .ds-layer-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 8px;
    font-size: 11px;
  }}
  .ds-zone-tag {{ color: var(--muted); }}
  .ds-lock-pill {{
    padding: 1px 7px;
    border-radius: 999px;
    font-family: var(--mono);
    font-size: 10px;
    background: rgba(255, 255, 255, 0.06);
    color: var(--muted);
  }}
  .ds-layer.ds-in-focus .ds-lock-pill {{
    background: rgba(108, 238, 128, 0.18);
    color: var(--emerald);
  }}
  .ds-layer.ds-decoy .ds-lock-pill {{
    color: #ff8e99;
  }}
  .ds-frag-text {{
    font-family: var(--mono);
    font-size: 26px;
    font-weight: 700;
    letter-spacing: 0.2em;
    color: #ffffff;
  }}
  .ds-layer.ds-decoy .ds-frag-text {{
    color: #ff9ba6;
    text-shadow: 2px 0 3px rgba(255, 80, 100, 0.45), -2px 0 3px rgba(88, 232, 255, 0.35);
  }}
  /* --- Mastermind 3: Vigenere Deduction --- */
  .vig-cipher-tiles {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    padding: 16px 12px;
    border-radius: 10px;
    background: #10141c;
    border: 1px dashed rgba(88, 232, 255, 0.4);
  }}
  .vig-tile {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 38px;
    height: 44px;
    border-radius: 7px;
    background: rgba(88, 232, 255, 0.08);
    border: 1px solid rgba(88, 232, 255, 0.3);
    font-family: var(--mono);
    font-size: 20px;
    font-weight: 700;
    color: #ffffff;
  }}
  .vig-input-row {{
    display: flex;
    gap: 8px;
    margin-top: 12px;
  }}
  .vig-key-input {{
    flex: 1 1 200px;
    padding: 9px 12px;
    border-radius: 8px;
    border: 1px solid rgba(216, 181, 102, 0.4);
    background: #0c1017;
    color: var(--gold);
    font-family: var(--mono);
    font-size: 15px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    outline: none;
  }}
  .vig-table-wrap {{
    margin-top: 12px;
    overflow-x: auto;
  }}
  .vig-placeholder {{
    font-size: 12.5px;
    color: var(--muted);
    padding: 8px 2px;
  }}
  .vig-map-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 13px;
  }}
  .vig-map-table th, .vig-map-table td {{
    border: 1px solid rgba(255, 255, 255, 0.09);
    padding: 5px 6px;
    text-align: center;
  }}
  .vig-map-table th {{ color: var(--muted); font-size: 11px; background: rgba(255, 255, 255, 0.03); }}
  .vig-row-ct td {{ color: var(--cyan); font-weight: 700; }}
  .vig-row-key td {{ color: var(--muted); font-size: 11px; }}
  .vig-row-pt td {{ color: var(--gold); font-weight: 700; font-size: 15px; background: rgba(216, 181, 102, 0.08); }}
  .vig-preview-bar {{
    margin-top: 10px;
    padding: 9px 12px;
    border-radius: 8px;
    background: #0c1017;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 13px;
    color: var(--muted);
  }}
  .vig-preview-val {{
    font-family: var(--mono);
    font-size: 18px;
    letter-spacing: 0.16em;
    color: var(--gold);
  }}
  /* --- Mastermind 4: Knights & Knaves Deduction Case Board --- */
  .mlc-axiom-box {{
    padding: 13px 15px;
    margin-bottom: 14px;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(216, 181, 102, 0.12), rgba(88, 232, 255, 0.05));
    border: 1px solid rgba(216, 181, 102, 0.42);
    border-left: 4px solid var(--gold);
  }}
  .mlc-axiom-title {{
    font-size: 12.5px;
    font-weight: 700;
    color: var(--gold);
    letter-spacing: 0.05em;
    margin-bottom: 5px;
  }}
  .mlc-axiom-text {{
    font-size: 14px;
    color: #f3e7c9;
    line-height: 1.65;
  }}
  .mlc-status-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 12px;
    font-size: 13px;
    color: var(--muted);
  }}
  .mlc-remain {{ font-family: var(--mono); color: var(--gold); font-size: 15px; }}
  .mlc-remain.mlc-locked {{ color: var(--emerald); }}
  .mlc-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
  }}
  .mlc-card {{
    position: relative;
    padding: 14px 15px 12px;
    border-radius: 10px;
    background: #10141c;
    border: 1px solid rgba(255, 255, 255, 0.14);
    cursor: pointer;
    user-select: none;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
    transition: transform 0.14s ease, border-color 0.18s ease, opacity 0.2s ease;
  }}
  .mlc-card:hover {{ border-color: rgba(88, 232, 255, 0.48); transform: translateY(-1px); }}
  .mlc-card-top {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .mlc-serial {{
    padding: 2px 8px;
    border-radius: 5px;
    background: rgba(216, 181, 102, 0.18);
    color: var(--gold);
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 700;
  }}
  .mlc-wing {{
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    background: rgba(88, 232, 255, 0.12);
    color: var(--cyan);
    border: 1px solid rgba(88, 232, 255, 0.3);
  }}
  .mlc-wing-center {{
    background: rgba(216, 181, 102, 0.14);
    color: var(--gold);
    border-color: rgba(216, 181, 102, 0.35);
  }}
  .mlc-code-inline {{
    margin-left: auto;
    font-family: var(--mono);
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: #ffffff;
  }}
  .mlc-statement {{
    font-family: var(--serif);
    font-size: 14.5px;
    line-height: 1.7;
    color: #e6ecf5;
    padding: 9px 11px;
    border-radius: 7px;
    background: rgba(255, 255, 255, 0.03);
    border-left: 2px solid rgba(88, 232, 255, 0.35);
  }}
  .mlc-card-foot {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .mlc-hyp-btn {{
    padding: 3px 10px;
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, 0.18);
    background: rgba(255, 255, 255, 0.05);
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
  }}
  .mlc-hyp-btn.hyp-true {{
    border-color: rgba(108, 238, 128, 0.55);
    background: rgba(108, 238, 128, 0.16);
    color: var(--emerald);
  }}
  .mlc-hyp-btn.hyp-false {{
    border-color: rgba(255, 107, 122, 0.55);
    background: rgba(255, 107, 122, 0.16);
    color: var(--danger);
  }}
  .mlc-click-tip {{ font-size: 11px; color: var(--muted); }}
  .mlc-stamp {{
    display: none;
    position: absolute;
    top: 10px;
    right: 10px;
    padding: 2px 8px;
    border: 2px solid var(--danger);
    border-radius: 4px;
    color: var(--danger);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.08em;
    transform: rotate(10deg);
  }}
  .mlc-card.eliminated {{
    opacity: 0.42;
    border-color: rgba(255, 107, 122, 0.45);
  }}
  .mlc-card.eliminated .mlc-stamp {{ display: block; }}
  .mlc-card.eliminated .mlc-code-inline,
  .mlc-card.eliminated .mlc-statement {{
    text-decoration: line-through;
    text-decoration-color: var(--danger);
    text-decoration-thickness: 2px;
  }}
  .mlc-card.eliminated::after {{
    content: "";
    position: absolute;
    left: -10%;
    top: 50%;
    width: 120%;
    height: 2px;
    background: rgba(255, 107, 122, 0.65);
    transform: rotate(-14deg);
    pointer-events: none;
  }}
  /* --- Mastermind 5: Mirror XOR Reveal --- */
  .mxor-stage-wrap {{
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid rgba(88, 232, 255, 0.3);
    background: #0b111b;
    box-shadow: inset 0 0 28px rgba(0, 0, 0, 0.6);
  }}
  .mxor-svg {{
    display: block;
    width: 100%;
    height: auto;
  }}
  .mxor-controls {{
    margin-top: 14px;
    padding: 14px 16px;
    border-radius: 10px;
    background: #10141c;
    border: 1px solid rgba(216, 181, 102, 0.28);
  }}
  .mxor-top-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .mxor-switch-label {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    cursor: pointer;
    font-size: 13.5px;
    font-weight: 700;
    color: #f5df9d;
    user-select: none;
  }}
  .mxor-checkbox {{ display: none; }}
  .mxor-switch-pill {{
    position: relative;
    width: 44px;
    height: 24px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(216, 181, 102, 0.45);
    transition: background 0.2s ease;
    flex-shrink: 0;
  }}
  .mxor-switch-pill::after {{
    content: "";
    position: absolute;
    left: 3px;
    top: 2px;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: #d6dde8;
    transition: transform 0.2s ease, background 0.2s ease;
  }}
  .mxor-checkbox:checked + .mxor-switch-pill {{
    background: rgba(216, 181, 102, 0.35);
    border-color: var(--gold);
  }}
  .mxor-checkbox:checked + .mxor-switch-pill::after {{
    transform: translateX(20px);
    background: #ffd97d;
    box-shadow: 0 0 10px rgba(255, 217, 125, 0.85);
  }}
  .mxor-stats {{
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
  }}
  .mxor-slider-header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    font-size: 13px;
    color: #d6dde8;
    margin-bottom: 8px;
  }}
  .mxor-meter strong {{ color: var(--gold); font-family: var(--mono); font-size: 15px; }}
  .mxor-slider-row {{ display: flex; align-items: center; gap: 10px; }}
  /* --- Mastermind 6: Anamorphic Vanishing Point --- */
  .ana-stage-3d {{
    height: 290px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    border-radius: 12px;
    background: radial-gradient(circle at center, #131c2c 0%, #090d14 100%);
    border: 1px solid rgba(88, 232, 255, 0.28);
    perspective: 820px;
    margin-bottom: 14px;
  }}
  .ana-plane {{
    width: min(440px, 86vw);
    height: 460px;
    transform-style: preserve-3d;
    transform-origin: center center;
    will-change: transform;
  }}
  .ana-svg {{ width: 100%; height: 100%; display: block; }}
  .ana-pad-layout {{
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    gap: 16px;
  }}
  .ana-pad-col {{ flex: 0 0 210px; }}
  .ana-pad-title {{
    font-size: 12px;
    color: var(--gold);
    font-weight: 600;
    margin-bottom: 8px;
  }}
  .ana-pad {{
    position: relative;
    width: 210px;
    height: 160px;
    border-radius: 10px;
    background: linear-gradient(135deg, #0d1320, #121b2c);
    border: 1px solid rgba(88, 232, 255, 0.42);
    cursor: crosshair;
    touch-action: none;
    overflow: hidden;
  }}
  .ana-pad-grid-v {{
    position: absolute; left: 50%; top: 0; bottom: 0; width: 1px;
    background: rgba(88, 232, 255, 0.2);
    pointer-events: none;
  }}
  .ana-pad-grid-h {{
    position: absolute; top: 50%; left: 0; right: 0; height: 1px;
    background: rgba(88, 232, 255, 0.2);
    pointer-events: none;
  }}
  .ana-crosshair {{
    position: absolute;
    width: 18px;
    height: 18px;
    margin-left: -9px;
    margin-top: -9px;
    border-radius: 50%;
    border: 2px solid #ffd97d;
    background: rgba(255, 217, 125, 0.22);
    box-shadow: 0 0 12px rgba(255, 217, 125, 0.75);
    pointer-events: none;
  }}
  .ana-sliders-col {{
    flex: 1 1 240px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 14px;
    border-radius: 10px;
    background: #10141c;
    border: 1px solid rgba(255, 255, 255, 0.08);
  }}
  .ana-readout-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 13px;
    color: var(--muted);
  }}
  .ana-readout-row strong {{ color: var(--cyan); font-family: var(--mono); }}
  .ana-slider-group {{
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-size: 12.5px;
    color: #d6dde8;
  }}
  .ana-slider-group label {{
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  /* --- Mastermind 7: Polar Semaphore Astrolabe --- */
  .polar-runes-row {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 10px;
    padding: 14px 10px;
    border-radius: 10px;
    background: #10141c;
    border: 1px dashed rgba(88, 232, 255, 0.38);
    margin-bottom: 14px;
  }}
  .polar-rune-btn {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
    padding: 6px;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.1);
    cursor: pointer;
    transition: border-color 0.15s ease, transform 0.12s ease, background 0.15s ease;
  }}
  .polar-rune-btn:hover {{
    border-color: rgba(88, 232, 255, 0.55);
    transform: translateY(-2px);
  }}
  .polar-rune-btn.is-active {{
    border-color: var(--emerald);
    background: rgba(108, 238, 128, 0.12);
    box-shadow: 0 0 14px rgba(108, 238, 128, 0.25);
  }}
  .polar-rune-idx {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }}
  /* --- Cryptic Visual 1: Naor-Shamir Visual Cryptography --- */
  .vc-canvas-wrap {{
    display: flex;
    justify-content: center;
    padding: 12px;
    border-radius: 10px;
    background: #0b0e14;
    border: 1px solid rgba(88, 232, 255, 0.3);
    overflow: hidden;
  }}
  .vc-canvas {{
    display: block;
    max-width: 100%;
    height: auto;
    cursor: grab;
    touch-action: none;
    image-rendering: pixelated;
    border-radius: 6px;
    outline: none;
  }}
  .vc-canvas:active {{ cursor: grabbing; }}
  .vc-canvas:focus {{ box-shadow: 0 0 0 2px var(--gold); }}
  .vc-controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin: 12px 0 6px;
  }}
  .vc-btn-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .vc-status {{ font-family: var(--mono); font-size: 12.5px; color: var(--cyan); }}
  /* --- Cryptic Visual 2: RGB Optical Filter --- */
  .rgb-canvas-wrap {{
    display: flex;
    justify-content: center;
    border-radius: 10px;
    overflow: hidden;
    background: #06090f;
    border: 1px solid rgba(88, 232, 255, 0.3);
  }}
  .rgb-canvas {{
    display: block;
    max-width: 100%;
    height: auto;
    cursor: grab;
    touch-action: none;
  }}
  .rgb-canvas:active {{ cursor: grabbing; }}
  .rgb-toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 12px;
  }}
  .rgb-tip {{ font-size: 12px; color: var(--muted); }}
  .rgb-btn-row {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  /* --- Cryptic Visual 3: Spartan Scytale Cylinder --- */
  .scy-ribbon-label {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
  .scy-ribbon-strip {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 4px;
    padding: 10px;
    border-radius: 8px;
    background: #10141c;
    border: 1px dashed rgba(216, 181, 102, 0.38);
    margin-bottom: 14px;
  }}
  .scy-ribbon-ch {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 28px;
    border-radius: 4px;
    background: rgba(216, 181, 102, 0.12);
    color: #f3e7c9;
    font-family: var(--mono);
    font-size: 14px;
    font-weight: 700;
  }}
  .scy-slider-panel {{
    padding: 12px 14px;
    border-radius: 10px;
    background: #10141c;
    border: 1px solid rgba(88, 232, 255, 0.25);
    margin-bottom: 14px;
  }}
  .scy-cylinder {{
    padding: 14px 12px;
    border-radius: 14px;
    background: linear-gradient(180deg, #0b0e15 0%, #1c2434 24%, #252f42 50%, #1c2434 76%, #0b0e15 100%);
    border: 1px solid rgba(216, 181, 102, 0.42);
    box-shadow: inset 0 12px 24px rgba(0,0,0,0.6), inset 0 -12px 24px rgba(0,0,0,0.6);
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .scy-face-row {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    padding: 5px 10px;
    border-radius: 6px;
    background: rgba(10, 14, 22, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.06);
    font-family: var(--mono);
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 0.24em;
    color: var(--gold);
  }}
  .scy-face-idx {{
    font-size: 10px;
    letter-spacing: 0;
    color: var(--muted);
    min-width: 34px;
  }}
  /* --- Cryptic Visual 4: Architecture as Code & Tier-3 Reference Chart --- */
  .arch-sym-row {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 12px;
    padding: 14px 10px;
    border-radius: 10px;
    background: #10141c;
    border: 1px dashed rgba(88, 232, 255, 0.35);
  }}
  .arch-sym-card {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    padding: 8px;
    border-radius: 9px;
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.09);
  }}
  .arch-sym-idx {{ font-family: var(--mono); font-size: 11px; color: var(--muted); }}
  .arch-char-input {{
    width: 40px;
    height: 34px;
    text-align: center;
    border-radius: 6px;
    border: 1px solid rgba(216, 181, 102, 0.4);
    background: #0c1017;
    color: var(--gold);
    font-family: var(--mono);
    font-size: 16px;
    font-weight: 700;
    text-transform: uppercase;
    outline: none;
  }}
  .arch-char-input:focus {{ border-color: var(--cyan); }}
  .arch-ref-chart {{
    margin-top: 12px;
    padding: 12px;
    border-radius: 9px;
    background: #0c1017;
    border: 1px solid rgba(216, 181, 102, 0.35);
  }}
  .arch-ref-title {{
    font-size: 12px;
    font-weight: 700;
    color: var(--gold);
    margin-bottom: 10px;
  }}
  .arch-ref-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(62px, 1fr));
    gap: 8px;
  }}
  .arch-ref-item {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 3px;
    padding: 5px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.03);
  }}
  .arch-ref-ch {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    color: var(--cyan);
  }}
  /* --- Photo-Native Interactive Canvas & Gorogoa Workbench --- */
  .badge-photo-native {{
    background: linear-gradient(135deg, rgba(216, 181, 102, 0.22), rgba(88, 232, 255, 0.16));
    border-color: rgba(216, 181, 102, 0.52);
    color: #f4d88c;
  }}
  .pn-hero-wrap {{
    width: 100%;
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }}
  .pn-stage {{
    position: relative;
    width: 100%;
    max-height: 76vh;
    margin: 0 auto;
    overflow: hidden;
    background: #0a0d12;
    user-select: none;
    touch-action: none;
  }}
  .pn-base-photo {{
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
    pointer-events: none;
    user-select: none;
  }}
  .pn-trace-sheet {{
    position: absolute;
    cursor: grab;
    background: rgba(246, 237, 214, 0.14);
    backdrop-filter: blur(0.6px);
    box-shadow: 0 0 0 1px rgba(216, 181, 102, 0.55), 0 12px 32px rgba(0, 0, 0, 0.45);
    border-radius: 4px;
    transition: box-shadow 0.2s ease;
    touch-action: none;
  }}
  .pn-trace-sheet:active {{
    cursor: grabbing;
    box-shadow: 0 0 0 1.5px rgba(88, 232, 255, 0.85), 0 16px 38px rgba(0, 0, 0, 0.55);
  }}
  .pn-trace-sheet.locked {{
    background: rgba(108, 238, 128, 0.12);
    box-shadow: 0 0 0 2px #6cee80, 0 0 28px rgba(108, 238, 128, 0.48);
  }}
  .pn-trace-svg {{
    width: 100%;
    height: 100%;
    display: block;
    overflow: visible;
  }}
  .pn-trace-border {{
    fill: none;
    stroke: rgba(216, 181, 102, 0.65);
    stroke-width: 0.9;
    stroke-dasharray: 3.2 2.0;
  }}
  .pn-trace-line {{
    stroke: rgba(88, 232, 255, 0.92);
    stroke-width: 1.35;
    stroke-linecap: round;
    filter: drop-shadow(0 0 1.5px rgba(0, 0, 0, 0.85));
  }}
  .pn-trace-sheet.locked .pn-trace-line {{
    stroke: #f5d87e;
  }}
  .pn-ch-ring {{
    fill: rgba(16, 19, 24, 0.45);
    stroke: #f4d378;
    stroke-width: 1.25;
  }}
  .pn-ch-tick {{
    stroke: #f4d378;
    stroke-width: 1.0;
  }}
  .pn-ch-label {{
    fill: #fff3c4;
    font-size: 6.8px;
    font-weight: 700;
    font-family: var(--sans);
  }}
  .pn-trace-sheet.locked .pn-ch-ring {{
    fill: rgba(108, 238, 128, 0.25);
    stroke: #6cee80;
    stroke-width: 1.6;
  }}
  .pn-trace-sheet.locked .pn-ch-tick {{
    stroke: #6cee80;
  }}
  .pn-float-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px 14px;
    padding: 12px 16px;
    background: rgba(16, 20, 27, 0.94);
    border-top: 1px solid rgba(255, 255, 255, 0.08);
  }}
  .pn-bar-sliders, .pn-bar-status, .pn-bar-actions {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px 14px;
  }}
  .pn-slider-inline {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.84rem;
    color: var(--muted);
  }}
  .pn-slider-inline input[type="range"] {{
    width: 118px;
    accent-color: var(--gold);
  }}
  .pn-readout {{
    min-width: 48px;
    font-family: var(--mono);
    font-size: 0.82rem;
    color: var(--gold);
  }}
  .pn-confirm-btn {{
    padding: 8px 18px !important;
    font-size: 0.9rem !important;
  }}
  .pn-status-pill {{
    font-size: 0.84rem;
    color: var(--muted);
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    padding: 5px 11px;
    border-radius: 999px;
  }}
  .pn-status-pill strong {{
    color: var(--gold);
    font-family: var(--mono);
  }}
  /* Witness Trace SVG */
  .pn-witness-svg {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    touch-action: none;
    cursor: crosshair;
  }}
  .pn-w-edge {{
    stroke: rgba(236, 239, 244, 0.34);
    stroke-width: 6;
    stroke-linecap: round;
    filter: drop-shadow(0 0 3px rgba(0, 0, 0, 0.75));
  }}
  .pn-w-edge-forbidden {{
    stroke: rgba(255, 107, 122, 0.55);
    stroke-width: 5;
    stroke-dasharray: 10 8;
  }}
  .pn-w-forb-bg {{
    fill: rgba(24, 12, 16, 0.88);
    stroke: rgba(255, 107, 122, 0.85);
    stroke-width: 2.5;
  }}
  .pn-w-forb-x {{
    stroke: #ff6b7a;
    stroke-width: 3.5;
    stroke-linecap: round;
  }}
  .pn-w-forb.flash .pn-w-forb-bg {{
    fill: #ff3b52;
    stroke: #ffffff;
  }}
  .pn-w-dot {{
    fill: rgba(236, 239, 244, 0.62);
    stroke: rgba(16, 19, 24, 0.85);
    stroke-width: 2.5;
  }}
  .pn-w-start-halo {{
    fill: rgba(216, 181, 102, 0.28);
    stroke: rgba(244, 211, 120, 0.75);
    stroke-width: 2.5;
  }}
  .pn-w-start-core {{
    fill: #f4d378;
    stroke: #141820;
    stroke-width: 3;
    cursor: pointer;
  }}
  .pn-w-end-cap {{
    fill: rgba(88, 232, 255, 0.25);
    stroke: #58e8ff;
    stroke-width: 3.5;
  }}
  .pn-w-end-dot {{
    fill: #58e8ff;
  }}
  .pn-w-star-halo {{
    fill: rgba(216, 181, 102, 0.18);
    stroke: rgba(216, 181, 102, 0.5);
    stroke-width: 2;
  }}
  .pn-w-star-poly {{
    fill: #f6cf67;
    stroke: #191d24;
    stroke-width: 2;
    filter: drop-shadow(0 0 6px rgba(246, 207, 103, 0.8));
  }}
  .pn-w-star.collected .pn-w-star-poly {{
    fill: #6cee80;
  }}
  .pn-w-star.missed .pn-w-star-poly {{
    fill: #ff5268;
    stroke: #ffffff;
  }}
  .pn-w-path-line {{
    fill: none;
    stroke: #f6d575;
    stroke-width: 11;
    stroke-linecap: round;
    stroke-linejoin: round;
    filter: drop-shadow(0 0 9px rgba(246, 213, 117, 0.85));
  }}
  .pn-w-path-line.solved {{
    stroke: #6cee80;
    filter: drop-shadow(0 0 12px rgba(108, 238, 128, 0.9));
  }}
  .pn-w-cell-gold .pn-w-cell-shape {{
    fill: rgba(246, 207, 103, 0.88);
    stroke: #181c24;
    stroke-width: 3;
    filter: drop-shadow(0 0 8px rgba(246, 207, 103, 0.85));
  }}
  .pn-w-cell-cyan .pn-w-cell-shape {{
    fill: rgba(34, 211, 238, 0.88);
    stroke: #0c1824;
    stroke-width: 3;
    filter: drop-shadow(0 0 8px rgba(34, 211, 238, 0.85));
  }}
  .pn-w-cell.violating .pn-w-cell-shape {{
    fill: #ff475e !important;
    stroke: #ffffff !important;
    stroke-width: 4 !important;
    filter: drop-shadow(0 0 12px rgba(255, 71, 94, 0.95));
  }}
  .pn-goro-poetic-bar {{
    margin: 8px 0 12px;
    padding: 9px 13px;
    border-radius: 8px;
    background: rgba(216, 181, 102, 0.11);
    border: 1px solid rgba(216, 181, 102, 0.35);
    color: #f3e4be;
    font-size: 0.86rem;
    line-height: 1.5;
  }}
  .pn-goro-poetic-bar strong {{
    color: #ffe399;
  }}
  .mini-btn.flip-active {{
    border-color: rgba(88, 232, 255, 0.72);
    color: #8bf0ff;
    background: rgba(88, 232, 255, 0.14);
  }}
  /* Gorogoa Slices Workbench */
  .pn-gorogoa-bench {{
    padding: 16px;
  }}
  .pn-goro-layout {{
    display: grid;
    grid-template-columns: minmax(260px, 1.08fr) minmax(220px, 0.92fr);
    gap: 16px;
    align-items: start;
    margin-top: 10px;
  }}
  .pn-goro-frame {{
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    background: radial-gradient(circle at 50% 45%, #191e27 0%, #0d1016 100%);
    border: 1.5px solid rgba(216, 181, 102, 0.58);
    border-radius: 10px;
    overflow: hidden;
    box-shadow: inset 0 0 36px rgba(0, 0, 0, 0.65);
    user-select: none;
    touch-action: none;
  }}
  .pn-goro-guide {{
    position: absolute;
    inset: 0;
    pointer-events: none;
    background-image:
      linear-gradient(to right, rgba(88, 232, 255, 0.14) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(88, 232, 255, 0.14) 1px, transparent 1px);
    background-size: 33.333% 33.333%;
    transition: opacity 0.2s ease;
  }}
  .pn-goro-guide.hidden {{
    opacity: 0;
  }}
  .pn-goro-layer-host {{
    position: absolute;
    inset: 0;
  }}
  .pn-goro-empty-hint {{
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    text-align: center;
    font-size: 0.86rem;
    color: rgba(152, 162, 179, 0.78);
    pointer-events: none;
  }}
  .pn-goro-placed {{
    position: absolute;
    width: 44%;
    height: 44%;
    cursor: grab;
    transform-origin: center center;
    border-radius: 6px;
    outline: 1px dashed rgba(216, 181, 102, 0.42);
    touch-action: none;
  }}
  .pn-goro-placed.selected {{
    outline: 1.5px solid rgba(88, 232, 255, 0.85);
    z-index: 5;
  }}
  .pn-goro-placed img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    border-radius: 5px;
    pointer-events: none;
    display: block;
  }}
  .pn-goro-controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-top: 10px;
  }}
  .pn-goro-blend-group {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .pn-ctrl-label {{
    font-size: 0.8rem;
    color: var(--muted);
  }}
  .pn-goro-tray-title {{
    font-size: 0.82rem;
    color: var(--muted);
    margin-bottom: 10px;
  }}
  .pn-goro-tray {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }}
  .pn-goro-tray-card {{
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 8px;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }}
  .pn-goro-tray-card.in-frame {{
    border-color: rgba(216, 181, 102, 0.55);
    background: rgba(216, 181, 102, 0.07);
  }}
  .pn-goro-thumb-wrap {{
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    border-radius: 6px;
    overflow: hidden;
    background: #0d1016;
  }}
  .pn-goro-thumb-img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.2s ease;
  }}
  .pn-goro-badge {{
    position: absolute;
    top: 5px;
    left: 5px;
    padding: 2px 6px;
    border-radius: 4px;
    background: rgba(16, 19, 24, 0.82);
    color: var(--gold);
    font-size: 0.72rem;
    font-family: var(--mono);
  }}
  .pn-goro-card-actions {{
    display: flex;
    gap: 6px;
    justify-content: space-between;
  }}
  .pn-goro-card-actions .mini-btn {{
    flex: 1;
    padding: 4px 6px;
    font-size: 0.76rem;
  }}
  @media (max-width: 720px) {{
    .pn-goro-layout {{
      grid-template-columns: 1fr;
    }}
  }}

  @media (max-width: 600px) {{
    .content {{ padding: 20px 16px 24px; }}
    .ciphertext-box {{ font-size: 22px; letter-spacing: 0.16em; }}
    .glyph-formula {{ font-size: 18px; }}
    .mirror-split {{ flex-direction: column; }}
    .mirror-axis {{ width: 100%; height: 2px; }}
    .crossword-grid {{ grid-template-columns: repeat(4, 52px); grid-template-rows: repeat(4, 52px); }}
  }}

  /* Grand Synthesis Multi-Feature Dossiers */
  .badge-grand-synthesis {{
    background: linear-gradient(135deg, rgba(212, 166, 74, 0.25), rgba(145, 78, 196, 0.28));
    border: 1px solid rgba(235, 193, 107, 0.55);
    color: #f8de9d;
  }}
  .gs-dossier {{ display: flex; flex-direction: column; gap: 16px; margin-top: 8px; }}
  .gs-clue-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; }}
  .gs-clue-card {{
    display: flex; align-items: flex-start; gap: 10px;
    background: rgba(255, 255, 255, 0.035); border: 1px solid rgba(226, 189, 118, 0.24);
    border-radius: 10px; padding: 10px 12px;
  }}
  .gs-clue-icon {{
    width: 30px; height: 30px; border-radius: 8px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    background: rgba(218, 173, 88, 0.18); color: #f6d58e; font-size: 15px; font-weight: 700;
  }}
  .gs-clue-title {{ font-size: 13px; font-weight: 700; color: #f3dba4; margin-bottom: 3px; }}
  .gs-clue-desc {{ font-size: 12px; color: #c7ccd8; line-height: 1.45; }}
  .gs-artifact-box {{
    background: linear-gradient(160deg, rgba(22, 26, 38, 0.92), rgba(15, 18, 28, 0.96));
    border: 1px solid rgba(224, 182, 102, 0.38); border-radius: 12px; padding: 16px;
  }}
  .gs-artifact-label {{
    font-size: 12px; letter-spacing: 0.06em; color: #d8b56c; margin-bottom: 12px; font-weight: 600;
  }}
  .gs-greek-strip, .gs-pigpen-strip, .gs-morse-strip, .gs-seal-strip {{
    display: flex; flex-wrap: wrap; gap: 10px; justify-content: center;
  }}
  .gs-greek-chip, .gs-rune-card, .gs-morse-card {{
    background: rgba(255, 245, 224, 0.05); border: 1px solid rgba(229, 191, 116, 0.34);
    border-radius: 10px; padding: 10px 14px; text-align: center; min-width: 78px;
  }}
  .gs-chip-idx {{ font-size: 11px; color: #9ea7ba; margin-bottom: 4px; }}
  .gs-greek-val {{ font-size: 24px; font-weight: 800; color: #f8de9d; letter-spacing: 0.08em; font-family: Georgia, serif; }}
  .gs-chip-sub {{ font-size: 11px; color: #c8b68c; margin-top: 2px; }}
  .gs-morse-card {{ min-width: 110px; padding: 10px 12px; }}
  .gs-morse-digits {{ display: flex; flex-direction: column; gap: 6px; align-items: center; margin-top: 4px; }}
  .gs-seal-card {{ display: flex; flex-direction: column; align-items: center; gap: 5px; }}
  .gs-seal-idx {{ font-size: 12px; color: #e2b483; font-weight: 600; }}
  .gs-ref-details {{
    background: rgba(16, 20, 30, 0.78); border: 1px solid rgba(186, 158, 102, 0.28);
    border-radius: 10px; padding: 10px 14px;
  }}
  .gs-ref-details summary {{ cursor: pointer; font-size: 13px; font-weight: 600; color: #ebd096; }}
  .gs-ref-body {{ margin-top: 12px; display: flex; flex-direction: column; gap: 12px; }}
  .gs-ref-subtitle {{ font-size: 12px; font-weight: 600; color: #cbb78a; }}
  .gs-poly-ctrl {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; font-size: 13px; color: #dce1ec; }}
  .gs-num-input {{
    width: 64px; padding: 4px 8px; border-radius: 6px;
    background: #101521; border: 1px solid rgba(226, 189, 118, 0.4); color: #f6e3b4;
  }}
  .gs-table {{ width: 100%; border-collapse: collapse; font-size: 13px; text-align: center; }}
  .gs-table th, .gs-table td {{ border: 1px solid rgba(226, 189, 118, 0.22); padding: 7px 6px; }}
  .gs-table th {{ background: rgba(218, 173, 88, 0.14); color: #f3d796; }}
  .gs-table td {{ color: #edf1f8; font-weight: 600; }}
  .gs-hanzi-cell {{ font-size: 18px; font-family: serif; }}
  .gs-alpha-strip {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .gs-alpha-item {{
    font-size: 12px; padding: 3px 7px; border-radius: 6px;
    background: rgba(255, 255, 255, 0.05); border: 1px solid rgba(255, 255, 255, 0.1); color: #e2e7f1;
  }}
  .gs-alpha-item b {{ color: #f1c971; margin-right: 3px; }}
  .gs-9g-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; max-width: 300px; }}
  .gs-9g-cell {{
    background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(226, 189, 118, 0.22);
    border-radius: 6px; padding: 6px; text-align: center; font-size: 12px; color: #dbe1ee;
  }}
  .gs-pigpen-ref-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 10px; }}
  .gs-ref-panel {{
    background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(226, 189, 118, 0.22);
    border-radius: 8px; padding: 8px; text-align: center;
  }}
  .gs-ref-panel-title {{ font-size: 11px; color: #d8b56c; margin-bottom: 6px; }}
  .gs-elem-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .gs-elem-chip {{
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: rgba(218, 173, 88, 0.13); border: 1px solid rgba(226, 189, 118, 0.3); color: #f6e0aa;
  }}
  .gs-morse-ref-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(110px, 1fr)); gap: 6px; }}
  .gs-morse-ref-item {{
    display: flex; justify-content: space-between; align-items: center;
    background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 6px; padding: 5px 8px; font-size: 12px; color: #e8ecf4;
  }}
  .gs-morse-ref-item b {{ color: #ffd275; font-size: 14px; }}
  .gs-pt-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(66px, 1fr)); gap: 6px; }}
  .gs-pt-cell {{
    display: flex; flex-direction: column; align-items: center;
    background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(226, 189, 118, 0.22);
    border-radius: 7px; padding: 5px 4px;
  }}
  .gs-pt-z {{ font-size: 10px; color: #a3aec2; }}
  .gs-pt-sym {{ font-size: 15px; color: #f8de9d; }}
  .gs-pt-zh {{ font-size: 10px; color: #c7d0e0; }}
  .gs-survey-wrap {{ display: flex; flex-direction: column; gap: 8px; }}
  .gs-survey-stage {{
    position: relative; width: 100%; overflow: hidden; border-radius: 12px;
    border: 1px solid rgba(232, 193, 108, 0.38); background: #0c101a;
  }}
  .gs-survey-photo {{ display: block; width: 100%; height: auto; border-radius: 0; }}
  .gs-survey-layer {{
    position: absolute; inset: 0; pointer-events: none; transition: opacity 0.2s ease;
  }}
  .gs-survey-layer.gs-survey-hidden {{ opacity: 0; }}
  .gs-survey-svg {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
  .gs-pin {{
    position: absolute; transform: translate(-50%, -50%);
    display: flex; align-items: center; justify-content: center;
  }}
  .gs-break-ring {{
    width: 34px; height: 34px; border-radius: 50%;
    border: 3px solid #ff4d4f; background: rgba(255, 77, 79, 0.16);
    box-shadow: 0 0 0 4px rgba(255, 77, 79, 0.25), 0 0 14px rgba(255, 77, 79, 0.75);
  }}
  .gs-pin-vp {{
    width: 34px; height: 34px; border-radius: 50%;
    background: rgba(16, 20, 32, 0.72); border: 2px solid #ffd773;
    color: #ffe28a; font-size: 20px; line-height: 1;
    box-shadow: 0 0 14px rgba(255, 215, 115, 0.7);
  }}
  .gs-pin-depth {{
    width: 26px; height: 26px; border-radius: 6px;
    background: rgba(12, 24, 34, 0.78); border: 2px solid #5eead4;
    color: #5eead4; font-size: 16px; line-height: 1;
    box-shadow: 0 0 10px rgba(94, 234, 212, 0.6);
  }}
  .gs-corner-emblem {{
    position: absolute; top: 12px; right: 12px;
    display: flex; flex-direction: column; align-items: center; gap: 2px;
    padding: 6px 10px; border-radius: 10px;
    background: rgba(15, 18, 28, 0.84); border: 1.5px solid rgba(94, 234, 212, 0.72);
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
  }}
  .gs-emblem-label {{ font-size: 10px; color: #8be8dc; letter-spacing: 0.08em; }}
  .gs-emblem-char {{ font-size: 26px; font-weight: 800; color: #f8e5b4; font-family: serif; line-height: 1.1; }}
  .gs-center-dial {{
    position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
    filter: drop-shadow(0 4px 12px rgba(0, 0, 0, 0.55));
  }}
  .gs-survey-bar {{
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
    padding: 8px 14px; background: rgba(10, 11, 14, 0.85); border-top: 1px solid var(--border);
  }}
  .gs-survey-note {{ font-size: 12px; color: var(--gold); }}

  /* --- Puzzle Hunt (ISIS / Star Battle / Nonogram) --- */
  .ph-isis-pin {{
    position: absolute; transform: translate(-50%, -50%); pointer-events: none;
    display: flex; flex-direction: column; align-items: center; gap: 3px;
  }}
  .ph-isis-badge {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 10px; border-radius: 999px;
    background: rgba(12, 13, 18, 0.88); border: 1.5px solid #ffd773;
    color: #fff6dc; font-size: 12px; font-weight: 700;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.55);
    white-space: nowrap;
  }}
  .ph-isis-emblem {{ color: #ffd773; font-size: 14px; }}
  .ph-isis-dots {{
    padding: 2px 8px; border-radius: 999px;
    background: rgba(214, 178, 110, 0.92); color: #121318;
    font-size: 11px; letter-spacing: 2px; font-weight: 800;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.45);
  }}
  .ph-isis-slot-strip {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-bottom: 12px;
  }}
  .ph-isis-slot-card {{
    padding: 8px 10px; border-radius: 10px;
    background: rgba(214, 178, 110, 0.08); border: 1px solid rgba(214, 178, 110, 0.3);
    text-align: center;
  }}
  .ph-isis-slot-idx {{ font-size: 11px; color: var(--muted); }}
  .ph-isis-slot-emb {{ font-size: 13px; font-weight: 700; color: var(--gold); margin: 2px 0; }}
  .ph-isis-slot-dots {{ font-size: 12px; color: #fdf6e3; }}
  .ph-isis-slot-dots span {{ font-size: 11px; color: var(--muted); }}
  .ph-isis-list {{ display: flex; flex-direction: column; gap: 8px; }}
  .ph-isis-row {{
    padding: 10px 12px; border-radius: 10px;
    background: rgba(14, 16, 22, 0.72); border: 1px solid var(--border);
  }}
  .ph-isis-row-head {{
    display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px;
  }}
  .ph-isis-tag {{ font-size: 12px; font-weight: 700; color: var(--gold); }}
  .ph-isis-sort-btns {{ display: inline-flex; gap: 6px; }}
  .ph-isis-clue-text {{ font-size: 13.5px; color: var(--ink); line-height: 1.55; margin-bottom: 8px; }}
  .ph-isis-input-bar {{ display: flex; align-items: center; gap: 10px; }}
  .ph-isis-word-input {{
    flex: 1; padding: 7px 11px; border-radius: 8px;
    background: rgba(8, 10, 14, 0.85); border: 1px solid var(--border-strong);
    color: #fff6dc; font-size: 14px; letter-spacing: 2px;
  }}
  .ph-isis-pick-badge {{
    min-width: 44px; height: 34px; border-radius: 8px;
    display: inline-grid; place-items: center;
    background: rgba(214, 178, 110, 0.16); border: 1px solid var(--gold);
    color: #ffd773; font-size: 16px; font-weight: 800;
  }}
  .ph-sb-stage, .ph-nono-stage {{ display: flex; justify-content: center; margin: 12px 0; }}
  .ph-sb-grid {{
    display: grid; grid-template-columns: repeat(5, 58px); grid-template-rows: repeat(5, 58px);
    border: 2.5px solid #ffd773; border-radius: 10px; overflow: hidden;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
  }}
  .ph-sb-cell {{
    position: relative; display: flex; align-items: center; justify-content: center;
    cursor: pointer; padding: 0; color: #f6efe0; transition: transform 0.12s, box-shadow 0.12s;
  }}
  .ph-sb-cell:hover {{ filter: brightness(1.15); }}
  .ph-sb-ch {{ font-size: 20px; font-weight: 700; z-index: 1; text-shadow: 0 1px 4px rgba(0,0,0,0.65); }}
  .ph-sb-mark {{
    position: absolute; top: 3px; right: 5px; font-size: 13px; font-weight: 800; pointer-events: none;
  }}
  .ph-sb-cell[data-sb-state="1"] {{
    box-shadow: inset 0 0 0 2.5px #ffd773, 0 0 14px rgba(255, 215, 115, 0.35);
  }}
  .ph-sb-cell[data-sb-state="1"] .ph-sb-mark::after {{ content: "★"; color: #ffd773; }}
  .ph-sb-cell[data-sb-state="2"] {{ opacity: 0.48; }}
  .ph-sb-cell[data-sb-state="2"] .ph-sb-mark::after {{ content: "✕"; color: #e2e8f0; }}
  .ph-sb-cell.sb-conflict {{
    box-shadow: inset 0 0 0 3px #f87171 !important;
  }}
  .ph-sb-status {{
    text-align: center; font-size: 12.5px; color: var(--muted); margin-bottom: 8px;
  }}
  .ph-sb-status.sb-ok {{ color: #6ee7b7; font-weight: 700; }}
  .ph-sb-status.sb-err {{ color: #fca5a5; font-weight: 700; }}
  .ph-nono-grid {{
    display: grid; grid-template-columns: 74px repeat(5, 50px); grid-template-rows: 62px repeat(5, 50px);
    gap: 3px; background: rgba(12, 14, 20, 0.9); padding: 10px; border-radius: 12px;
    border: 1px solid rgba(214, 178, 110, 0.35);
  }}
  .ph-nono-corner {{
    display: grid; place-items: center; font-size: 12px; font-weight: 700; color: var(--gold);
  }}
  .ph-nono-col-clue {{
    display: flex; flex-direction: column; justify-content: flex-end; align-items: center; gap: 2px;
    padding-bottom: 5px; font-size: 13px; font-weight: 700; color: var(--ink);
    border-radius: 6px; background: rgba(255, 255, 255, 0.03);
  }}
  .ph-nono-row-clue {{
    display: flex; justify-content: flex-end; align-items: center; padding-right: 10px;
    font-size: 13px; font-weight: 700; color: var(--ink); letter-spacing: 2px;
    border-radius: 6px; background: rgba(255, 255, 255, 0.03);
  }}
  .ph-nono-col-clue.nono-ok, .ph-nono-row-clue.nono-ok {{
    color: #6ee7b7; background: rgba(52, 211, 153, 0.14);
  }}
  .ph-nono-cell {{
    border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.16);
    background: rgba(24, 28, 38, 0.9); cursor: pointer; position: relative;
    transition: background 0.12s, transform 0.1s;
  }}
  .ph-nono-cell[data-nono-state="1"] {{
    background: linear-gradient(135deg, #ffd773, #d69e2e);
    border-color: #fff6dc;
    box-shadow: 0 0 12px rgba(255, 215, 115, 0.38);
  }}
  .ph-nono-cell[data-nono-state="2"]::after {{
    content: "✕"; position: absolute; inset: 0; display: grid; place-items: center;
    color: rgba(148, 163, 184, 0.72); font-size: 15px; font-weight: 700;
  }}
  .ph-nono-synth-bar {{
    margin: 10px 0 6px; padding: 10px 14px; border-radius: 10px;
    background: rgba(214, 178, 110, 0.1); border: 1px solid rgba(214, 178, 110, 0.34);
    font-size: 13.5px; color: #f8efd8;
  }}
  /* --- Zebra Logic Grid --- */
  .ph-zebra-clues {{
    margin: 0 0 14px; padding-left: 20px; font-size: 13.5px; color: #ece6d8; line-height: 1.75;
  }}
  .ph-zebra-grids {{ display: grid; grid-template-columns: 1fr; gap: 12px; }}
  .ph-zebra-subcap {{ font-size: 12px; color: var(--gold); font-weight: 700; margin-bottom: 6px; }}
  .ph-zebra-ch {{ color: var(--gold); font-weight: 700; }}
  .ph-zebra-cell {{
    width: 100%; min-width: 44px; height: 36px; border-radius: 6px;
    border: 1px solid rgba(255,255,255,0.14); background: rgba(16,20,28,0.85);
    color: #fff6dc; font-size: 16px; font-weight: 800; cursor: pointer;
  }}
  .ph-zebra-cell[data-z-state="1"] {{
    background: rgba(52, 211, 153, 0.22); border-color: #34d399; color: #6ee7b7;
  }}
  .ph-zebra-cell[data-z-state="1"]::after {{ content: "✓"; }}
  .ph-zebra-cell[data-z-state="2"] {{
    background: rgba(148, 163, 184, 0.08); color: rgba(148, 163, 184, 0.72);
  }}
  .ph-zebra-cell[data-z-state="2"]::after {{ content: "✕"; }}
  /* --- Slitherlink 4x4 --- */
  .ph-sl-stage {{ display: flex; justify-content: center; margin: 12px 0; }}
  .ph-sl-grid {{
    display: grid;
    grid-template-columns: 14px 58px 14px 58px 14px 58px 14px 58px 14px;
    grid-template-rows: 14px 58px 14px 58px 14px 58px 14px 58px 14px;
    padding: 14px; border-radius: 12px;
    background: rgba(12, 14, 20, 0.92); border: 1px solid rgba(214, 178, 110, 0.36);
  }}
  .ph-sl-dot {{
    width: 10px; height: 10px; border-radius: 50%; margin: auto;
    background: #ffd773; box-shadow: 0 0 6px rgba(255, 215, 115, 0.5);
  }}
  .ph-sl-edge {{
    position: relative; border: 0; padding: 0; background: transparent; cursor: pointer;
  }}
  .ph-sl-h::before {{
    content: ""; position: absolute; left: 2px; right: 2px; top: 50%; height: 4px; transform: translateY(-50%);
    border-radius: 3px; background: rgba(255, 255, 255, 0.14); transition: background 0.12s;
  }}
  .ph-sl-v::before {{
    content: ""; position: absolute; top: 2px; bottom: 2px; left: 50%; width: 4px; transform: translateX(-50%);
    border-radius: 3px; background: rgba(255, 255, 255, 0.14); transition: background 0.12s;
  }}
  .ph-sl-edge[data-sl-state="1"]::before {{
    background: #ffd773; box-shadow: 0 0 10px rgba(255, 215, 115, 0.72);
  }}
  .ph-sl-edge[data-sl-state="2"]::after {{
    content: "✕"; position: absolute; inset: 0; display: grid; place-items: center;
    font-size: 11px; color: rgba(248, 113, 113, 0.85); font-weight: 800;
  }}
  .ph-sl-cell {{
    position: relative; display: flex; flex-direction: column; align-items: center; justify-content: center;
    border-radius: 8px; background: rgba(255, 255, 255, 0.03); transition: background 0.15s;
  }}
  .ph-sl-cell.sl-inside {{
    background: rgba(214, 178, 110, 0.24); box-shadow: inset 0 0 0 1.5px rgba(255, 215, 115, 0.65);
  }}
  .ph-sl-num {{ font-size: 15px; font-weight: 800; color: var(--cyan); line-height: 1; }}
  .ph-sl-cell.sl-clue-ok .ph-sl-num {{ color: #6ee7b7; }}
  .ph-sl-cell.sl-clue-err .ph-sl-num {{ color: #fca5a5; }}
  .ph-sl-ch {{ font-size: 16px; font-weight: 700; color: #f6efe0; margin-top: 2px; }}
  /* --- Hanzi Dropquote --- */
  .ph-dq-board {{
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin: 10px 0;
  }}
  .ph-dq-col {{
    display: flex; flex-direction: column; align-items: center; gap: 6px;
    padding: 10px 6px; border-radius: 10px;
    background: rgba(14, 16, 22, 0.76); border: 1px solid var(--border);
  }}
  .ph-dq-lanterns {{ display: flex; gap: 4px; }}
  .ph-dq-tile {{
    width: 28px; height: 28px; border-radius: 6px; display: grid; place-items: center;
    background: rgba(214, 178, 110, 0.14); border: 1px solid rgba(214, 178, 110, 0.35);
    color: #ffd773; font-size: 13px; font-weight: 700;
  }}
  .ph-dq-pillar-line {{ width: 2px; height: 14px; background: rgba(214, 178, 110, 0.4); }}
  .ph-dq-slot {{
    position: relative; width: 52px; height: 52px; border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.18); background: rgba(22, 26, 36, 0.9);
    color: #fff6dc; font-size: 22px; font-weight: 700; cursor: pointer;
  }}
  .ph-dq-slot.is-extract {{
    border: 2px solid #ffd773; background: linear-gradient(145deg, rgba(214,178,110,0.28), rgba(120,84,26,0.16));
    box-shadow: 0 0 12px rgba(255, 215, 115, 0.28);
  }}
  .ph-dq-rank {{
    position: absolute; top: 2px; left: 4px; font-size: 11px; color: #ffd773; font-weight: 800;
  }}
  .ph-dq-swap-btn {{ margin-top: 2px; font-size: 11px; padding: 4px 8px; }}
  /* --- Visual Rebus --- */
  .ph-rebus-grid {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 10px 0;
  }}
  .ph-rebus-card {{
    display: flex; flex-direction: column; align-items: center; gap: 6px;
    padding: 10px; border-radius: 10px;
    background: rgba(14, 16, 22, 0.8); border: 1px solid rgba(214, 178, 110, 0.28);
  }}
  .ph-rebus-head {{ font-size: 12px; font-weight: 700; color: var(--gold); }}
  .ph-rebus-svg {{
    width: 100%; height: 92px; border-radius: 8px; background: rgba(8, 10, 15, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.08);
  }}
  .ph-rebus-cap {{ font-size: 12px; color: var(--muted); text-align: center; min-height: 34px; }}
  .ph-rebus-input {{
    width: 68px; text-align: center; padding: 6px; border-radius: 8px;
    background: rgba(8, 10, 14, 0.9); border: 1px solid var(--border-strong);
    color: #ffd773; font-size: 18px; font-weight: 800;
  }}
  /* --- Asymmetric 2-Player Co-op --- */
  .ph-coop-role-b-banner {{
    padding: 18px 20px; border-radius: 12px;
    background: linear-gradient(135deg, rgba(20, 32, 48, 0.92), rgba(14, 22, 34, 0.95));
    border: 1.5px solid rgba(88, 224, 255, 0.45);
  }}
  .ph-coop-banner-kicker {{ font-size: 13px; font-weight: 800; color: #58e8ff; letter-spacing: 0.04em; margin-bottom: 6px; }}
  .ph-coop-banner-desc {{ font-size: 13px; color: var(--text); line-height: 1.65; }}
  .ph-coop-switcher {{
    margin-bottom: 14px; padding: 12px; border-radius: 10px;
    background: rgba(10, 14, 22, 0.72); border: 1px solid var(--border);
  }}
  .ph-coop-switch-btns {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }}
  .ph-coop-switch-btn {{
    padding: 10px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 700;
    background: rgba(255, 255, 255, 0.04); border: 1px solid var(--border); color: var(--muted);
    transition: all 0.16s ease;
  }}
  .ph-coop-switch-btn.active {{
    background: rgba(214, 178, 110, 0.18); border-color: #ffd773; color: #ffd773;
  }}
  .ph-coop-switch-note {{ margin-top: 8px; font-size: 12px; color: var(--muted); }}
  .ph-coop-role-head {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    padding: 10px 12px; border-radius: 9px; margin-bottom: 10px;
    background: rgba(255, 215, 115, 0.08); border: 1px solid rgba(255, 215, 115, 0.28);
  }}
  .ph-coop-role-head.is-b {{
    background: rgba(88, 224, 255, 0.08); border-color: rgba(88, 224, 255, 0.3);
  }}
  .ph-coop-role-pill {{ font-size: 13px; font-weight: 800; color: #ffd773; }}
  .ph-coop-role-head.is-b .ph-coop-role-pill {{ color: #58e8ff; }}
  .ph-coop-role-meta {{ font-size: 12px; color: var(--text); }}
  .ph-coop-tip {{ font-size: 12px; color: var(--muted); margin-bottom: 12px; line-height: 1.6; }}
  .ph-coop-a-grid, .ph-coop-b-grid {{
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
    max-width: 420px; margin: 0 auto 12px;
  }}
  .ph-coop-a-grid {{ gap: 6px; }}
  .ph-coop-b-grid {{ gap: 0; background: rgba(8, 12, 20, 0.9); }}
  .ph-coop-a-cell {{
    position: relative; aspect-ratio: 1 / 1; border-radius: 9px; cursor: pointer;
    background: rgba(18, 22, 32, 0.9); border: 1px solid var(--border);
    color: var(--text); display: flex; align-items: center; justify-content: center;
    transition: transform 0.12s ease, border-color 0.15s ease, background 0.15s ease;
  }}
  .ph-coop-a-cell.is-landmark {{ border-color: rgba(255, 215, 115, 0.72); background: rgba(255, 215, 115, 0.11); }}
  .ph-coop-a-cell.is-picked {{ border-color: #58e8ff; background: rgba(88, 224, 255, 0.2); transform: translateY(-1px); }}
  .ph-coop-coord, .ph-coop-b-coord {{
    position: absolute; top: 3px; left: 4px; font-size: 9px; font-family: var(--mono); color: var(--muted);
  }}
  .ph-coop-tags, .ph-coop-b-marks {{
    position: absolute; top: 3px; right: 4px; display: flex; gap: 2px;
  }}
  .ph-coop-tag {{ font-size: 10px; font-weight: 800; padding: 0 3px; border-radius: 4px; }}
  .ph-coop-tag.is-lm {{ color: #ffd773; }}
  .ph-coop-tag.is-start {{ background: rgba(74, 222, 128, 0.24); color: #86efac; }}
  .ph-coop-tag.is-goal {{ background: rgba(248, 113, 113, 0.24); color: #fca5a5; }}
  .ph-coop-tag.is-relay {{ color: #58e8ff; font-size: 13px; }}
  .ph-coop-ch {{ font-size: 22px; font-weight: 800; color: #f8efd8; }}
  .ph-coop-order {{
    position: absolute; bottom: 3px; right: 5px; font-size: 12px; font-weight: 800; color: #58e8ff;
  }}
  .ph-coop-bp-tabs {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-bottom: 12px; }}
  .ph-coop-bp-tab {{
    display: flex; flex-direction: column; align-items: center; gap: 2px;
    padding: 8px 6px; border-radius: 8px; cursor: pointer;
    background: rgba(18, 22, 32, 0.85); border: 1px solid var(--border); color: var(--muted);
  }}
  .ph-coop-bp-tab strong {{ font-size: 13px; color: var(--text); }}
  .ph-coop-bp-tab span {{ font-size: 11px; font-family: var(--mono); }}
  .ph-coop-bp-tab.active {{ border-color: #58e8ff; background: rgba(88, 224, 255, 0.14); }}
  .ph-coop-bp-tab.active strong {{ color: #58e8ff; }}
  .ph-coop-bp-meta {{ text-align: center; font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .ph-coop-b-cell {{
    position: relative; aspect-ratio: 1 / 1; cursor: pointer;
    background: rgba(14, 20, 32, 0.88); color: var(--text);
    display: flex; align-items: center; justify-content: center;
  }}
  .ph-coop-b-cell.is-relay {{ background: rgba(88, 224, 255, 0.12); }}
  .ph-coop-b-cell.is-traced {{ background: rgba(74, 222, 128, 0.24); }}
  @media (max-width: 600px) {{
    .ph-sl-grid {{
      grid-template-columns: 12px 46px 12px 46px 12px 46px 12px 46px 12px;
      grid-template-rows: 12px 46px 12px 46px 12px 46px 12px 46px 12px;
    }}
    .ph-dq-board {{ grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 4px; }}
    .ph-dq-slot {{ width: 42px; height: 42px; font-size: 18px; }}
    .ph-rebus-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .ph-isis-slot-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .ph-sb-grid {{ grid-template-columns: repeat(5, 48px); grid-template-rows: repeat(5, 48px); }}
    .ph-nono-grid {{ grid-template-columns: 58px repeat(5, 42px); grid-template-rows: 52px repeat(5, 42px); }}
  }}

  /* --- Obsidian & Brushed Brass Archival Refinement Layer --- */
  .card {{
    max-width: 900px;
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    box-shadow: 0 28px 72px rgba(0, 0, 0, 0.62), 0 0 0 1px rgba(214, 178, 110, 0.06);
  }}
  body.in-iframe .card {{
    max-width: 100%;
    border: none;
    border-radius: 0;
    box-shadow: none;
  }}
  .topbar {{
    padding: 14px 28px;
    background: rgba(10, 11, 14, 0.72);
    border-bottom: 1px solid var(--border);
  }}
  .badge {{
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.06em;
    background: rgba(214, 178, 110, 0.12);
    color: var(--gold-bright);
    border: 1px solid var(--border-brass);
  }}
  .badge-hard {{
    background: rgba(214, 178, 110, 0.18);
    color: var(--gold-bright);
    border-color: rgba(214, 178, 110, 0.48);
  }}
  .badge-photo-native {{
    background: rgba(94, 234, 212, 0.10);
    color: var(--cyan);
    border-color: rgba(94, 234, 212, 0.34);
  }}
  .badge-mastermind {{
    background: rgba(248, 113, 113, 0.12);
    color: #fca5a5;
    border-color: rgba(248, 113, 113, 0.36);
  }}
  .badge-grand-synthesis {{
    background: linear-gradient(135deg, rgba(214, 178, 110, 0.20), rgba(94, 234, 212, 0.10));
    border: 1px solid rgba(214, 178, 110, 0.48);
    color: var(--gold-bright);
  }}
  .badge-sub {{
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 0.06em;
    color: var(--muted);
  }}
  .topbar-id {{
    padding: 3px 9px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border);
    font-variant-numeric: tabular-nums;
  }}
  .photo-wrap {{
    background: #08090c;
    border-bottom: 1px solid var(--border);
  }}
  .photo-caption {{
    left: 16px;
    bottom: 14px;
    padding: 5px 11px;
    border-radius: 6px;
    background: rgba(10, 11, 14, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.10);
    color: var(--text-soft);
    font-size: 11.5px;
    letter-spacing: 0.04em;
  }}
  .content {{
    padding: 28px 32px 36px;
    display: flex;
    flex-direction: column;
    gap: 28px;
  }}
  /* Orderly Archival Chapters */
  .arch-section {{
    position: relative;
    padding-top: 22px;
    border-top: 1px solid var(--border);
  }}
  .arch-section:first-child {{
    padding-top: 0;
    border-top: none;
  }}
  .section-kicker {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 14px;
  }}
  .kicker-num {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 24px;
    height: 20px;
    padding: 0 6px;
    border-radius: 4px;
    background: rgba(214, 178, 110, 0.12);
    border: 1px solid var(--border-brass);
    color: var(--gold);
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .kicker-zh {{
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
    letter-spacing: 0.05em;
  }}
  .kicker-en {{
    font-family: var(--mono);
    font-size: 10.5px;
    letter-spacing: 0.14em;
    color: var(--muted);
    text-transform: uppercase;
  }}
  .section-kicker::after {{
    content: "";
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(255, 255, 255, 0.08), transparent);
  }}
  .lit-card {{
    margin: 0;
    padding: 20px 24px;
    background: linear-gradient(135deg, rgba(214, 178, 110, 0.08), rgba(214, 178, 110, 0.015));
    border: 1px solid rgba(214, 178, 110, 0.18);
    border-left: 3px solid var(--gold);
    border-radius: 4px 10px 10px 4px;
  }}
  .lit-quote {{
    margin: 0 0 12px;
    font-family: var(--serif);
    font-size: 17.5px;
    line-height: 1.9;
    color: #f3e8cf;
    letter-spacing: 0.02em;
  }}
  .lit-meta {{
    font-size: 13px;
    color: var(--gold);
  }}
  .lit-sim {{
    font-family: var(--mono);
    font-size: 11px;
    padding: 2px 9px;
    border-radius: 999px;
    background: rgba(214, 178, 110, 0.10);
    border: 1px solid rgba(214, 178, 110, 0.24);
    color: var(--gold-bright);
  }}
  h1 {{
    margin: 0 0 12px;
    font-family: var(--serif);
    font-size: 25px;
    font-weight: 700;
    line-height: 1.38;
    color: var(--text);
    letter-spacing: 0.03em;
  }}
  .riddle-body {{
    margin: 0;
    color: var(--text-soft);
    font-size: 15px;
    line-height: 1.82;
  }}
  .cipher-block {{
    margin: 0;
    padding: 20px 22px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
  }}
  .cipher-label {{
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: var(--gold);
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }}
  .ciphertext-box {{
    background: #0d1017;
    border: 1px dashed rgba(214, 178, 110, 0.42);
    color: var(--gold-bright);
    border-radius: 10px;
  }}
  .cipher-table th {{
    background: rgba(214, 178, 110, 0.08);
    color: var(--gold-bright);
    border-color: var(--border);
  }}
  .cipher-table td {{
    border-color: var(--border);
  }}
  .matrix-table td {{
    background: rgba(10, 11, 14, 0.55);
  }}
  .tool-btn {{
    padding: 8px 14px;
    border-radius: 8px;
    border: 1px solid var(--border-brass);
    background: rgba(214, 178, 110, 0.10);
    color: var(--gold-bright);
    font-size: 13px;
    font-weight: 600;
  }}
  .tool-btn:hover {{
    background: rgba(214, 178, 110, 0.20);
    border-color: rgba(214, 178, 110, 0.52);
  }}
  .mini-btn {{
    padding: 5px 11px;
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: rgba(255, 255, 255, 0.035);
    color: var(--text-soft);
    font-size: 12px;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
  }}
  .mini-btn:hover {{
    background: rgba(255, 255, 255, 0.09);
    border-color: rgba(214, 178, 110, 0.36);
    color: var(--text);
  }}
  .mini-btn.active {{
    background: rgba(214, 178, 110, 0.16);
    border-color: var(--border-brass);
    color: var(--gold-bright);
  }}
  .hard-wrapper {{ margin-bottom: 0; gap: 14px; }}
  .hard-stage {{
    padding: 18px;
    border-radius: 12px;
    background: rgba(10, 11, 14, 0.42);
    border: 1px solid var(--border-strong);
  }}
  .hard-stage-2 {{ border-color: var(--border-brass); }}
  /* Field Notes: Progressive Hints + Scratchpad */
  .field-notes-stack {{
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .progressive-hints {{
    margin: 0;
    padding: 16px 18px;
    border-radius: 12px;
    background: var(--surface-2);
    border: 1px solid var(--border);
  }}
  .hint-bar-label {{
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 12px;
    letter-spacing: 0.03em;
  }}
  .hint-tier-btn {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 7px 13px;
    border-radius: 8px;
    border: 1px solid var(--border-brass);
    background: rgba(214, 178, 110, 0.09);
    color: var(--gold-bright);
    font-size: 12.5px;
    font-weight: 600;
  }}
  .hint-tier-num {{
    font-family: var(--mono);
    font-size: 10.5px;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(214, 178, 110, 0.18);
    color: var(--gold);
  }}
  .hint-tier-btn:hover:not(:disabled) {{
    background: rgba(214, 178, 110, 0.18);
  }}
  .hint-tier-btn.revealed {{
    border-color: rgba(94, 234, 212, 0.36);
    background: rgba(94, 234, 212, 0.10);
    color: var(--cyan);
  }}
  .hint-tier-btn.revealed .hint-tier-num {{
    background: rgba(94, 234, 212, 0.16);
    color: var(--cyan);
  }}
  .hint-tier-card {{
    padding: 12px 15px;
    border-radius: 9px;
    background: #0d1017;
    border: 1px solid var(--border);
    border-left: 3px solid var(--gold);
  }}
  .scratchpad-box {{
    margin: 0;
    padding: 12px 16px;
    border-radius: 10px;
    background: var(--surface-2);
    border: 1px solid var(--border);
  }}
  .scratchpad-box summary {{
    display: flex;
    align-items: center;
    gap: 10px;
    list-style: none;
    font-size: 13px;
    font-weight: 600;
    color: var(--text-soft);
  }}
  .scratchpad-box summary::-webkit-details-marker {{ display: none; }}
  .scratchpad-kicker {{
    font-family: var(--mono);
    font-size: 10.5px;
    letter-spacing: 0.1em;
    padding: 2px 7px;
    border-radius: 4px;
    background: rgba(94, 234, 212, 0.10);
    border: 1px solid rgba(94, 234, 212, 0.25);
    color: var(--cyan);
  }}
  .scratchpad-area {{
    background: #0b0d12;
    border: 1px solid var(--border-strong);
    color: var(--gold-bright);
  }}
  /* Verification Dock */
  .verification-dock {{
    padding: 18px 20px;
    border-radius: 12px;
    background: linear-gradient(180deg, rgba(214, 178, 110, 0.06), rgba(18, 21, 29, 0.85));
    border: 1px solid var(--border-brass);
  }}
  .verify-canvas-note {{
    margin: 0;
    font-size: 13.5px;
    color: var(--text-soft);
  }}
  .answer-input {{
    padding: 13px 16px;
    border-radius: 10px;
    border: 1px solid var(--border-strong);
    background: #0b0d12;
    color: var(--text);
    font-size: 16px;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
  }}
  .answer-input:focus {{
    border-color: var(--gold);
    box-shadow: 0 0 0 3px rgba(214, 178, 110, 0.16);
  }}
  .submit-btn {{
    padding: 13px 26px;
    border-radius: 10px;
    background: linear-gradient(135deg, #e5c686, #c69a4b);
    color: #0c0e13;
    font-size: 14.5px;
    font-weight: 700;
    letter-spacing: 0.04em;
    box-shadow: 0 6px 20px rgba(214, 178, 110, 0.22);
  }}
  .submit-btn:hover {{
    filter: brightness(1.07);
    transform: translateY(-1px);
    box-shadow: 0 10px 26px rgba(214, 178, 110, 0.30);
  }}
  .feedback {{ margin-top: 12px; min-height: 22px; font-size: 13.5px; }}
  .feedback:empty {{ margin-top: 0; min-height: 0; }}
  /* Archival Unlock Panel */
  .unlock-panel {{
    margin-top: 20px;
    padding: 24px 26px;
    border-radius: 12px;
    background: linear-gradient(160deg, rgba(74, 222, 128, 0.09), rgba(18, 21, 29, 0.94));
    border: 1px solid rgba(74, 222, 128, 0.35);
  }}
  .unlock-title {{
    margin: 0 0 14px;
    font-family: var(--serif);
    font-size: 19px;
    font-weight: 700;
    color: var(--emerald);
    letter-spacing: 0.03em;
  }}
  .steps-list {{
    margin: 0;
    padding: 0;
    list-style: none;
    counter-reset: step-counter;
    display: flex;
    flex-direction: column;
    gap: 10px;
    color: var(--text-soft);
    font-size: 14px;
  }}
  .steps-list li {{
    position: relative;
    counter-increment: step-counter;
    padding: 10px 14px 10px 44px;
    margin: 0;
    border-radius: 8px;
    background: rgba(10, 11, 14, 0.45);
    border: 1px solid var(--border);
    line-height: 1.65;
  }}
  .steps-list li::before {{
    content: counter(step-counter, decimal-leading-zero);
    position: absolute;
    left: 12px;
    top: 11px;
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 700;
    color: var(--emerald);
    background: rgba(74, 222, 128, 0.12);
    border: 1px solid rgba(74, 222, 128, 0.28);
    border-radius: 4px;
    padding: 1px 5px;
  }}
  /* Grand Synthesis Dossier Harmonization */
  .gs-clue-card {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .gs-clue-icon {{
    background: rgba(214, 178, 110, 0.14);
    border: 1px solid var(--border-brass);
    color: var(--gold-bright);
  }}
  .gs-artifact-box {{
    background: linear-gradient(160deg, #151923, #0e1118);
    border: 1px solid var(--border-brass);
  }}
  .gs-ref-details {{
    background: var(--surface-2);
    border: 1px solid var(--border);
  }}
  .gs-survey-stage {{
    border: 1px solid var(--border);
    border-radius: 0;
    background: #08090c;
  }}
  @media (max-width: 640px) {{
    .topbar {{ padding: 12px 16px; }}
    .content {{ padding: 20px 18px 26px; gap: 22px; }}
    h1 {{ font-size: 21px; }}
    .lit-card {{ padding: 16px 18px; }}
    .verification-dock {{ padding: 14px 16px; }}
  }}
</style>
</head>
<body>
  <main class="card">
    <header class="topbar">
      <div class="badge-group">
        <span class="badge">{esc(badge_zh)}</span>
        <span class="badge-sub">{esc(badge_en)}</span>
        {diff_badge}
      </div>
      <span class="badge-sub topbar-id">ID: {esc(str(puzzle.get("puzzle_id", "")))}</span>
    </header>

    <section class="photo-wrap">
      {photo_section_html}
    </section>

    <section class="content">
      <section class="arch-section arch-section-epigraph">
        <div class="section-kicker"><span class="kicker-num">01</span><span class="kicker-zh">诗境引子</span><span class="kicker-en">EPIGRAPH</span></div>
        <blockquote class="lit-card">
          {epigraph_quote_html}
          <div class="lit-meta">
            <span>—— {author} {work}</span>
            {sim_badge}
          </div>
        </blockquote>
      </section>

      <section class="arch-section arch-section-briefing">
        <div class="section-kicker"><span class="kicker-num">02</span><span class="kicker-zh">谜案卷宗</span><span class="kicker-en">BRIEFING</span></div>
        <h1>{esc(str(puzzle.get("riddle_title", "")))}</h1>
        <p class="riddle-body">{riddle_body_html}</p>
      </section>

      {workbench_section_html}

      <section class="arch-section arch-section-notes">
        <div class="section-kicker"><span class="kicker-num">{field_notes_num}</span><span class="kicker-zh">侦探锦囊与草稿</span><span class="kicker-en">FIELD NOTES</span></div>
        <div class="field-notes-stack">
          {hints_html}
          {scratchpad_html}
        </div>
      </section>

      <section class="arch-section arch-section-verify">
        <div class="section-kicker"><span class="kicker-num">{verify_num}</span><span class="kicker-zh">{verify_label_zh}</span><span class="kicker-en">VERIFICATION</span></div>
        <div class="verification-dock">
          {verify_note_html}
          {answer_form_html}
          <div id="feedback" class="feedback" role="status" aria-live="polite"></div>
        </div>

        <section id="unlockPanel" class="unlock-panel" aria-live="polite">
          <h2 class="unlock-title">解密成功 · 视觉几何全息解析已解锁</h2>
          <div id="unlockedLitBox">{unlocked_lit_html}</div>
          <div id="unlockedDiagBox">{glyph_reveal_html if mode == 'glyph' else diag_img_html}</div>
          <ol class="steps-list" id="unlockStepsList">
            {steps_html}
          </ol>
          {'' if mode == 'glyph' else glyph_reveal_html}
        </section>
      </section>
    </section>
  </main>

<script>
{_PURE_JS_SHA256}
(function () {{
  try {{ if (window.self !== window.top) document.body.classList.add("in-iframe"); }} catch (_) {{}}
  try {{
    const urlTheme = new URLSearchParams(window.location.search).get("theme");
    const savedTheme = urlTheme || window.localStorage.getItem("city_geo_theme");
    if (savedTheme === "daylight" || savedTheme === "dark") {{
      document.documentElement.setAttribute("data-theme", savedTheme);
    }}
  }} catch (_) {{}}
  window.addEventListener("message", function (ev) {{
    if (window.location.origin && window.location.origin !== "null" && ev.origin !== window.location.origin) return;
    const msg = ev.data;
    if (msg && msg.type === "city_geo_puzzle:theme" && (msg.theme === "daylight" || msg.theme === "dark")) {{
      document.documentElement.setAttribute("data-theme", msg.theme);
    }}
  }});
  const PUZZLE_ID = {puzzle_id_js};
  const EXPECTED_HASH = {verify_hash_js};
  const STRIP_SOLUTION = {strip_solution_js};
  const form = document.getElementById("puzzleForm");
  const input = document.getElementById("answerInput");
  const feedback = document.getElementById("feedback");
  const unlockPanel = document.getElementById("unlockPanel");

  function normalizeAnswer(val) {{
    return String(val || "").trim().replace(/\\s+/g, " ").toUpperCase();
  }}

  let revealedHintCount = 0;
  function notifyParent(payload) {{
    try {{
      if (window.parent && window.parent !== window) {{
        const targetOrigin = (window.location.origin && window.location.origin !== "null") ? window.location.origin : "*";
        window.parent.postMessage(payload, targetOrigin);
      }}
    }} catch (_) {{}}
  }}

  function applyServerUnlockData(data) {{
    if (!data || !data.passed) return;
    const stepsList = document.getElementById("unlockStepsList");
    if (stepsList && Array.isArray(data.solution_steps) && data.solution_steps.length) {{
      stepsList.innerHTML = "";
      data.solution_steps.forEach(function (st) {{
        const li = document.createElement("li");
        li.textContent = String(st || "").replace(/^\\s*\\d+[\\.、]\\s*/, "");
        stepsList.appendChild(li);
      }});
    }}
    const litBox = document.getElementById("unlockedLitBox");
    if (litBox && data.literature && data.literature.quote) {{
      litBox.innerHTML = "";
      const card = document.createElement("div");
      card.className = "unlocked-lit";
      const q = document.createElement("p");
      q.textContent = "「" + String(data.literature.quote) + "」";
      card.appendChild(q);
      if (data.literature.author || data.literature.title) {{
        const src = document.createElement("p");
        src.textContent = "—— " + String(data.literature.author || "") + (data.literature.title ? "《" + String(data.literature.title) + "》" : "");
        card.appendChild(src);
      }}
      litBox.appendChild(card);
    }}
  }}

  function fetchServerUnlock(answerText) {{
    if (!STRIP_SOLUTION || !/^https?:/.test(window.location.protocol)) return;
    fetch("/api/verify", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ puzzle_id: PUZZLE_ID, answer: answerText }})
    }})
      .then(function (r) {{ return r.ok ? r.json() : null; }})
      .then(applyServerUnlockData)
      .catch(function () {{}});
  }}

  function triggerUnlock(answerText, okMsg, serverData) {{
    if (feedback) {{
      feedback.className = "feedback ok";
      feedback.textContent = okMsg || "解密成功！几何特征与文学密文完全匹配。";
    }}
    if (unlockPanel) {{
      unlockPanel.classList.add("visible");
      unlockPanel.scrollIntoView({{ behavior: "smooth", block: "start" }});
    }}
    if (serverData) {{
      applyServerUnlockData(serverData);
    }} else {{
      fetchServerUnlock(answerText);
    }}
    notifyParent({{
      type: "city_geo_puzzle:solved",
      puzzle_id: PUZZLE_ID,
      answer: answerText,
      hints_used: revealedHintCount
    }});
  }}

  if (form) {{
    form.addEventListener("submit", function (ev) {{
      ev.preventDefault();
      const cleaned = normalizeAnswer(input ? input.value : "");
      if (!cleaned) {{
        feedback.className = "feedback err";
        feedback.textContent = "请先输入密码再提交。";
        return;
      }}
      if (STRIP_SOLUTION && !EXPECTED_HASH) {{
        if (!/^https?:/.test(window.location.protocol)) {{
          feedback.className = "feedback err";
          feedback.textContent = "正式题卡仅支持在线服务端核验，请在工作台服务中打开。";
          return;
        }}
        fetch("/api/verify", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ puzzle_id: PUZZLE_ID, answer: cleaned }})
        }})
          .then(function (r) {{
            if (r.status === 429) {{
              return r.json().catch(function () {{ return {{}}; }}).then(function (d) {{
                return {{ __rate_limited: true, detail: d.detail || "提交过于频繁，请稍后再试。" }};
              }});
            }}
            return r.ok ? r.json() : null;
          }})
          .then(function (data) {{
            if (data && data.__rate_limited) {{
              feedback.className = "feedback err";
              feedback.textContent = data.detail;
              return;
            }}
            if (data && data.passed) {{
              triggerUnlock(cleaned, "解密成功！几何特征与文学密文完全匹配。", data);
            }} else {{
              feedback.className = "feedback err";
              feedback.textContent = (data && data.message) ? data.message : "密码不正确，请再核对实景几何特征或展开提示。";
              notifyParent({{
                type: "city_geo_puzzle:wrong_answer",
                puzzle_id: PUZZLE_ID,
                answer: cleaned,
                hints_used: revealedHintCount
              }});
            }}
          }})
          .catch(function () {{
            feedback.className = "feedback err";
            feedback.textContent = "服务端核验请求失败，请检查网络连接后重试。";
          }});
        return;
      }}
      const digest = sha256Hex(PUZZLE_ID + ":" + cleaned);
      if (digest === EXPECTED_HASH) {{
        triggerUnlock(cleaned, "解密成功！几何特征与文学密文完全匹配。");
      }} else {{
        feedback.className = "feedback err";
        feedback.textContent = "密码不正确，请再核对实景几何特征或展开提示。";
        notifyParent({{
          type: "city_geo_puzzle:wrong_answer",
          puzzle_id: PUZZLE_ID,
          answer: cleaned,
          hints_used: revealedHintCount
        }});
      }}
    }});
  }}

  // 6) 3-Tier Progressive Hint Unlock System
  const hintRoot = document.getElementById("progressiveHints");
  if (hintRoot) {{
    const btns = hintRoot.querySelectorAll("[data-hint-btn]");
    btns.forEach(function (btn) {{
      btn.addEventListener("click", function () {{
        const idx = parseInt(btn.getAttribute("data-hint-btn") || "0", 10);
        const panel = hintRoot.querySelector('[data-hint-panel="' + idx + '"]');
        if (panel) panel.classList.add("visible");
        btn.classList.add("revealed");
        revealedHintCount = hintRoot.querySelectorAll("[data-hint-btn].revealed").length;
        notifyParent({{
          type: "city_geo_puzzle:hint",
          puzzle_id: PUZZLE_ID,
          hints_used: revealedHintCount
        }});
        const nextBtn = hintRoot.querySelector('[data-hint-btn="' + (idx + 1) + '"]');
        if (nextBtn) {{
          nextBtn.disabled = false;
          nextBtn.classList.remove("is-locked");
        }}
      }});
    }});
  }}

  // 7) Collapsible Detective Scratchpad
  const scratchArea = document.getElementById("detectiveScratchpad");
  const clearScratchBtn = document.getElementById("clearScratchpadBtn");
  if (scratchArea && clearScratchBtn) {{
    clearScratchBtn.addEventListener("click", function () {{
      scratchArea.value = "";
      scratchArea.focus();
    }});
  }}

{widget_js}

}})();
</script>
</body>
</html>
"""


_WIDGET_JS_BUNDLE = """
// @widget:data-caesar-widget
  // 1) Interactive Caesar Wheel widgets
  function caesarBackward(text, shift) {
    let out = "";
    const step = ((shift % 26) + 26) % 26;
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i);
      if (code >= 65 && code <= 90) {
        out += String.fromCharCode(((code - 65 - step + 26) % 26) + 65);
      } else {
        out += text[i];
      }
    }
    return out;
  }

  document.querySelectorAll("[data-caesar-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-caesar-widget");
    const ct = box.getAttribute("data-ciphertext") || "";
    const ring = box.querySelector('[data-wheel-ring="' + wid + '"]');
    const shiftEl = box.querySelector('[data-wheel-shift="' + wid + '"]');
    const previewEl = box.querySelector('[data-wheel-preview="' + wid + '"]');
    let shift = 0;
    function render() {
      const deg = -(shift * (360 / 26));
      if (ring) ring.style.transform = "rotate(" + deg.toFixed(2) + "deg)";
      if (shiftEl) shiftEl.textContent = String(shift);
      if (previewEl) previewEl.textContent = caesarBackward(ct, shift);
    }
    const dec = box.querySelector('[data-wheel-dec="' + wid + '"]');
    const inc = box.querySelector('[data-wheel-inc="' + wid + '"]');
    const rst = box.querySelector('[data-wheel-reset="' + wid + '"]');
    if (dec) dec.addEventListener("click", function () { shift = (shift + 25) % 26; render(); });
    if (inc) inc.addEventListener("click", function () { shift = (shift + 1) % 26; render(); });
    if (rst) rst.addEventListener("click", function () { shift = 0; render(); });
    render();
  });


// @widget:data-clock-widget
  // 2) Interactive 12-tick Clock Dial widgets
  document.querySelectorAll("[data-clock-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-clock-widget");
    const hand = box.querySelector('[data-clock-hand="' + wid + '"]');
    const posEl = box.querySelector('[data-clock-pos="' + wid + '"]');
    const trailEl = box.querySelector('[data-clock-trail="' + wid + '"]');
    let hourIdx = 0; // 0 = 12点
    const picked = [];
    function renderHand() {
      const deg = hourIdx * 30;
      if (hand) hand.style.transform = "rotate(" + deg + "deg)";
      if (posEl) posEl.textContent = (hourIdx === 0 ? 12 : hourIdx) + " 点";
    }
    function renderTrail() {
      if (trailEl) trailEl.textContent = picked.length ? picked.join("") : "（点击表盘上的字符依次收集）";
    }
    const dec = box.querySelector('[data-clock-dec="' + wid + '"]');
    const inc = box.querySelector('[data-clock-inc="' + wid + '"]');
    const clr = box.querySelector('[data-clock-clear="' + wid + '"]');
    if (dec) dec.addEventListener("click", function () { hourIdx = (hourIdx + 11) % 12; renderHand(); });
    if (inc) inc.addEventListener("click", function () { hourIdx = (hourIdx + 1) % 12; renderHand(); });
    if (clr) clr.addEventListener("click", function () {
      picked.length = 0;
      box.querySelectorAll(".dial-node.marked").forEach(function (n) { n.classList.remove("marked"); });
      renderTrail();
    });
    box.querySelectorAll(".dial-node").forEach(function (node) {
      node.addEventListener("click", function () {
        const ch = node.getAttribute("data-dial-char") || "";
        node.classList.toggle("marked");
        if (node.classList.contains("marked")) {
          picked.push(ch);
        } else {
          const idx = picked.lastIndexOf(ch);
          if (idx >= 0) picked.splice(idx, 1);
        }
        renderTrail();
      });
    });
    renderHand();
  });


// @widget:data-grid-container
  // 3) Clickable Grid / Walk / Binary / Trapezoid cell highlighter
  document.querySelectorAll("[data-grid-container]").forEach(function (box) {
    const gid = box.getAttribute("data-grid-container");
    const trailEl = box.querySelector('[data-grid-trail="' + gid + '"]');
    const clearBtn = box.querySelector('[data-grid-clear="' + gid + '"]');
    const seq = [];
    function renderSeq() {
      if (!trailEl) return;
      trailEl.textContent = seq.length ? seq.map(function (it) { return it.val; }).join("") : "（点击矩阵格子开始追踪）";
    }
    box.querySelectorAll('.interactive-cell[data-grid-id="' + gid + '"]').forEach(function (cell) {
      cell.addEventListener("click", function () {
        const coord = cell.getAttribute("data-cell-coord") || "";
        const val = cell.getAttribute("data-cell-val") || "";
        cell.classList.toggle("marked");
        if (cell.classList.contains("marked")) {
          seq.push({ coord: coord, val: val });
        } else {
          const i = seq.findIndex(function (it) { return it.coord === coord; });
          if (i >= 0) seq.splice(i, 1);
        }
        renderSeq();
      });
    });
    if (clearBtn) {
      clearBtn.addEventListener("click", function () {
        seq.length = 0;
        box.querySelectorAll('.interactive-cell.marked[data-grid-id="' + gid + '"]').forEach(function (c) {
          c.classList.remove("marked");
        });
        renderSeq();
      });
    }
  });


// @widget:data-mirror-widget
  // 4) Mirror-flip helper button (mirror_text & atbash)
  document.querySelectorAll("[data-mirror-widget]").forEach(function (box) {
    const mid = box.getAttribute("data-mirror-widget");
    const btn = box.querySelector('[data-mirror-toggle="' + mid + '"]');
    const target = box.querySelector('[data-mirror-target="' + mid + '"]');
    if (btn && target) {
      btn.addEventListener("click", function () {
        const active = target.classList.toggle("mirrored");
        btn.textContent = active ? "🪞 已开启镜面翻转（再次点击还原）" : "🪞 镜面翻转辅助镜（点击照镜）";
      });
    }
  });


// @widget:data-rail-widget
  // 5) Rail Fence zigzag scratchpad visualizer
  document.querySelectorAll("[data-rail-widget]").forEach(function (box) {
    const rid = box.getAttribute("data-rail-widget");
    const ct = box.getAttribute("data-rail-ct") || "";
    const valEl = box.querySelector('[data-rail-val="' + rid + '"]');
    const board = box.querySelector('[data-rail-board="' + rid + '"]');
    let rails = 3;
    function renderRail() {
      if (valEl) valEl.textContent = String(rails);
      if (!board) return;
      const n = ct.length;
      const grid = Array.from({ length: rails }, function () { return Array(n).fill("·"); });
      let r = 0, dir = 1;
      for (let i = 0; i < n; i++) {
        grid[r][i] = "○";
        if (r === 0) dir = 1;
        else if (r === rails - 1) dir = -1;
        r += dir;
      }
      board.textContent = grid.map(function (row, idx) { return "栏" + (idx + 1) + "  " + row.join(" "); }).join("\\n");
    }
    const dec = box.querySelector('[data-rail-dec="' + rid + '"]');
    const inc = box.querySelector('[data-rail-inc="' + rid + '"]');
    if (dec) dec.addEventListener("click", function () { rails = Math.max(2, rails - 1); renderRail(); });
    if (inc) inc.addEventListener("click", function () { rails = Math.min(6, rails + 1); renderRail(); });
    renderRail();
  });


// @widget:data-cardan-widget
  // 8) Mastermind 1: Cardan Grille Rotatable Architectural Stencil
  document.querySelectorAll("[data-cardan-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-cardan-widget");
    const size = parseInt(box.getAttribute("data-cg-size") || "5", 10);
    const baseHoles = JSON.parse(box.getAttribute("data-cg-holes") || "[]");
    const grid = JSON.parse(box.getAttribute("data-cg-grid") || "[]");
    const mask = box.querySelector('[data-cg-mask="' + wid + '"]');
    const angleEl = box.querySelector('[data-cg-angle="' + wid + '"]');
    const readoutEl = box.querySelector('[data-cg-readout="' + wid + '"]');
    let visualDeg = 0;

    function rotateCW(r, c, deg) {
      const norm = ((deg % 360) + 360) % 360;
      if (norm === 0) return [r, c];
      if (norm === 90) return [c, size - 1 - r];
      if (norm === 180) return [size - 1 - r, size - 1 - c];
      return [size - 1 - c, r];
    }

    function renderGrille() {
      const norm = ((visualDeg % 360) + 360) % 360;
      if (mask) mask.style.transform = "rotate(" + visualDeg + "deg)";
      if (angleEl) angleEl.textContent = norm + "°";
      const rotated = baseHoles.map(function (pt) {
        return rotateCW(pt[0], pt[1], norm);
      }).sort(function (a, b) {
        return a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1];
      });
      const litSet = {};
      rotated.forEach(function (pt) { litSet[pt[0] + "," + pt[1]] = true; });
      box.querySelectorAll(".cg-cell").forEach(function (cell) {
        const key = cell.getAttribute("data-cg-r") + "," + cell.getAttribute("data-cg-c");
        cell.classList.toggle("cg-lit", Boolean(litSet[key]));
      });
      const seq = rotated.map(function (pt) {
        return (grid[pt[0]] && grid[pt[0]][pt[1]]) ? grid[pt[0]][pt[1]] : "";
      }).join("");
      if (readoutEl) readoutEl.textContent = seq;
    }

    const cwBtn = box.querySelector('[data-cg-cw="' + wid + '"]');
    const ccwBtn = box.querySelector('[data-cg-ccw="' + wid + '"]');
    const rstBtn = box.querySelector('[data-cg-reset="' + wid + '"]');
    if (cwBtn) cwBtn.addEventListener("click", function () { visualDeg += 90; renderGrille(); });
    if (ccwBtn) ccwBtn.addEventListener("click", function () { visualDeg -= 90; renderGrille(); });
    if (rstBtn) rstBtn.addEventListener("click", function () { visualDeg = 0; renderGrille(); });
    renderGrille();
  });


// @widget:data-depth-widget
  // 9) Mastermind 2: Depth Strata Optical Focus Ring
  document.querySelectorAll("[data-depth-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-depth-widget");
    const range = box.querySelector('[data-ds-range="' + wid + '"]');
    const valEl = box.querySelector('[data-ds-val="' + wid + '"]');
    const trayEl = box.querySelector('[data-ds-tray="' + wid + '"]');
    const clearBtn = box.querySelector('[data-ds-clear="' + wid + '"]');
    const decBtn = box.querySelector('[data-ds-dec="' + wid + '"]');
    const incBtn = box.querySelector('[data-ds-inc="' + wid + '"]');
    const layers = box.querySelectorAll(".ds-layer");
    const collected = [];

    function renderTray() {
      if (trayEl) trayEl.textContent = collected.length ? collected.join("") : "（合焦后点击亮起卡片可依次暂存）";
    }

    function updateFocus() {
      const v = parseInt(range ? range.value : "50", 10);
      if (valEl) valEl.textContent = String(v);
      layers.forEach(function (ly) {
        const target = parseInt(ly.getAttribute("data-ds-target") || "50", 10);
        const isDecoy = ly.getAttribute("data-ds-decoy") === "true";
        const dist = Math.abs(v - target);
        const lockEl = ly.querySelector("[data-ds-lock]");
        const fragEl = ly.querySelector(".ds-frag-text");
        if (isDecoy) {
          const blurPx = Math.max(1.8, Math.min(13, dist * 0.42));
          const op = Math.max(0.08, 0.76 - dist / 26);
          if (fragEl) fragEl.style.filter = "blur(" + blurPx.toFixed(1) + "px)";
          ly.style.opacity = op.toFixed(2);
          ly.classList.toggle("ds-near-peak", dist <= 3);
          if (lockEl) lockEl.textContent = dist <= 3 ? "⚠ 虚影重影" : "失焦";
        } else {
          const locked = dist <= 2;
          const blurPx = locked ? 0 : Math.min(14, (dist - 1) * 0.44);
          const op = locked ? 1 : Math.max(0.10, 1 - dist / 24);
          if (fragEl) fragEl.style.filter = "blur(" + blurPx.toFixed(1) + "px)";
          ly.style.opacity = op.toFixed(2);
          ly.classList.toggle("ds-in-focus", locked);
          if (lockEl) lockEl.textContent = locked ? "● 合焦 LOCKED" : "失焦";
        }
      });
    }

    layers.forEach(function (ly) {
      ly.addEventListener("click", function () {
        if (!ly.classList.contains("ds-in-focus")) return;
        const frag = ly.getAttribute("data-ds-frag") || "";
        if (frag) {
          collected.push(frag);
          renderTray();
        }
      });
    });

    if (range) range.addEventListener("input", updateFocus);
    if (decBtn && range) decBtn.addEventListener("click", function () {
      range.value = String(Math.max(0, parseInt(range.value, 10) - 1));
      updateFocus();
    });
    if (incBtn && range) incBtn.addEventListener("click", function () {
      range.value = String(Math.min(100, parseInt(range.value, 10) + 1));
      updateFocus();
    });
    if (clearBtn) clearBtn.addEventListener("click", function () {
      collected.length = 0;
      renderTray();
    });
    updateFocus();
  });


// @widget:data-vigenere-widget
  // 10) Mastermind 3: Vigenere Deduction Helper
  document.querySelectorAll("[data-vigenere-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-vigenere-widget");
    const ct = box.getAttribute("data-vig-ct") || "";
    const keyInput = box.querySelector('[data-vig-key="' + wid + '"]');
    const clearBtn = box.querySelector('[data-vig-clear="' + wid + '"]');
    const tableWrap = box.querySelector('[data-vig-table="' + wid + '"]');
    const previewEl = box.querySelector('[data-vig-preview="' + wid + '"]');

    function renderVig() {
      const raw = (keyInput ? keyInput.value : "").toUpperCase().replace(/[^A-Z]/g, "");
      if (!raw) {
        if (tableWrap) tableWrap.innerHTML = '<div class="vig-placeholder">在上方输入你的推理拼音密钥，即可实时对照逐位逆推结果。</div>';
        if (previewEl) previewEl.textContent = "—";
        return;
      }
      let ctRow = "<th>密文</th>";
      let kRow = "<th>密钥(移位)</th>";
      let ptRow = "<th>逆推明文</th>";
      let decoded = "";
      let ki = 0;
      for (let i = 0; i < ct.length; i++) {
        const ch = ct[i];
        const code = ch.charCodeAt(0);
        if (code >= 65 && code <= 90) {
          const kch = raw[ki % raw.length];
          const shift = kch.charCodeAt(0) - 65;
          const pch = String.fromCharCode(((code - 65 - shift + 26) % 26) + 65);
          decoded += pch;
          ctRow += "<td>" + ch + "</td>";
          kRow += "<td>-" + kch + "(" + shift + ")</td>";
          ptRow += "<td>" + pch + "</td>";
          ki++;
        } else {
          decoded += ch;
          ctRow += "<td>" + ch + "</td>";
          kRow += "<td>·</td>";
          ptRow += "<td>" + ch + "</td>";
        }
      }
      if (tableWrap) {
        tableWrap.innerHTML =
          '<table class="vig-map-table"><tbody>' +
          '<tr class="vig-row-ct">' + ctRow + "</tr>" +
          '<tr class="vig-row-key">' + kRow + "</tr>" +
          '<tr class="vig-row-pt">' + ptRow + "</tr>" +
          "</tbody></table>";
      }
      if (previewEl) previewEl.textContent = decoded;
    }

    if (keyInput) keyInput.addEventListener("input", renderVig);
    if (clearBtn && keyInput) clearBtn.addEventListener("click", function () {
      keyInput.value = "";
      renderVig();
    });
  });


// @widget:data-logic-widget
  // 11) Mastermind 4: Knights & Knaves Suspect Elimination + Hypothesis Board
  document.querySelectorAll("[data-logic-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-logic-widget");
    const total = parseInt(box.getAttribute("data-mlc-total") || "5", 10);
    const remainEl = box.querySelector('[data-mlc-remain="' + wid + '"]');
    const resetBtn = box.querySelector('[data-mlc-reset="' + wid + '"]');
    const cards = box.querySelectorAll(".mlc-card");

    function updateRemain() {
      let elim = 0;
      cards.forEach(function (c) { if (c.classList.contains("eliminated")) elim++; });
      const left = total - elim;
      if (remainEl) {
        remainEl.textContent = left + " / " + total;
        remainEl.classList.toggle("mlc-locked", left === 1);
      }
    }

    function setHypState(btn, st) {
      btn.setAttribute("data-state", String(st));
      btn.classList.remove("hyp-true", "hyp-false");
      if (st === 1) {
        btn.textContent = "假设：说真话 ✓";
        btn.classList.add("hyp-true");
      } else if (st === 2) {
        btn.textContent = "假设：在说谎 ✗";
        btn.classList.add("hyp-false");
      } else {
        btn.textContent = "假设：未定";
      }
    }

    cards.forEach(function (card) {
      const hypBtn = card.querySelector("[data-mlc-hyp]");
      if (hypBtn) {
        hypBtn.addEventListener("click", function (ev) {
          ev.stopPropagation();
          const cur = parseInt(hypBtn.getAttribute("data-state") || "0", 10);
          setHypState(hypBtn, (cur + 1) % 3);
        });
      }
      function toggle() {
        card.classList.toggle("eliminated");
        updateRemain();
      }
      card.addEventListener("click", toggle);
      card.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          toggle();
        }
      });
    });

    if (resetBtn) {
      resetBtn.addEventListener("click", function () {
        cards.forEach(function (c) {
          c.classList.remove("eliminated");
          const b = c.querySelector("[data-mlc-hyp]");
          if (b) setHypState(b, 0);
        });
        updateRemain();
      });
    }
    updateRemain();
  });


// @widget:data-mxor-widget
  // 12) Mastermind 5: Mirror XOR Reveal Vector Blueprint
  document.querySelectorAll("[data-mxor-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-mxor-widget");
    const cw = parseFloat(box.getAttribute("data-mxor-w") || "640");
    const tol = parseFloat(box.getAttribute("data-mxor-tol") || "4.2");
    const segs = JSON.parse(box.getAttribute("data-mxor-segs") || "[]");
    const range = box.querySelector('[data-mxor-range="' + wid + '"]');
    const toggle = box.querySelector('[data-mxor-toggle="' + wid + '"]');
    const pctEl = box.querySelector('[data-mxor-pct="' + wid + '"]');
    const statsEl = box.querySelector('[data-mxor-stats="' + wid + '"]');
    const axisLine = box.querySelector('[data-mxor-axis-line="' + wid + '"]');
    const decBtn = box.querySelector('[data-mxor-dec="' + wid + '"]');
    const incBtn = box.querySelector('[data-mxor-inc="' + wid + '"]');
    const lineEls = box.querySelectorAll(".mxor-seg");

    function isMirrorPair(a, b, axisPx) {
      const mx1 = 2 * axisPx - a[0], my1 = a[1];
      const mx2 = 2 * axisPx - a[2], my2 = a[3];
      const d1 = Math.hypot(b[0] - mx1, b[1] - my1) <= tol && Math.hypot(b[2] - mx2, b[3] - my2) <= tol;
      if (d1) return true;
      return Math.hypot(b[0] - mx2, b[1] - my2) <= tol && Math.hypot(b[2] - mx1, b[3] - my1) <= tol;
    }

    function renderMxor() {
      const pct = parseFloat(range ? range.value : "50");
      const axisPx = (pct / 100) * cw;
      if (pctEl) pctEl.textContent = pct.toFixed(1) + "%";
      if (axisLine) {
        axisLine.setAttribute("x1", axisPx.toFixed(2));
        axisLine.setAttribute("x2", axisPx.toFixed(2));
      }
      const active = Boolean(toggle && toggle.checked);
      if (!active) {
        lineEls.forEach(function (el) {
          el.setAttribute("stroke", "#8fd7ef");
          el.setAttribute("stroke-width", "2.2");
          el.setAttribute("opacity", "0.88");
          el.removeAttribute("filter");
        });
        if (statsEl) statsEl.textContent = "未激活消影 · 共 " + segs.length + " 条矢量线";
        return;
      }
      const matched = new Array(segs.length).fill(false);
      let matchedCount = 0;
      for (let i = 0; i < segs.length; i++) {
        if (matched[i]) continue;
        for (let j = i + 1; j < segs.length; j++) {
          if (matched[j]) continue;
          if (isMirrorPair(segs[i], segs[j], axisPx)) {
            matched[i] = true;
            matched[j] = true;
            matchedCount += 2;
            break;
          }
        }
      }
      const isolated = segs.length - matchedCount;
      lineEls.forEach(function (el, idx) {
        if (matched[idx]) {
          el.setAttribute("stroke", "#4c6478");
          el.setAttribute("stroke-width", "1.2");
          el.setAttribute("opacity", "0.06");
          el.removeAttribute("filter");
        } else {
          el.setAttribute("stroke", "#ffd97d");
          el.setAttribute("stroke-width", "3.1");
          el.setAttribute("opacity", "1");
          el.setAttribute("filter", "url(#mxorGlow_" + wid + ")");
        }
      });
      if (statsEl) {
        statsEl.textContent = "已消去对称线 " + matchedCount + " 条 · 显影孤立笔画 " + isolated + " 条";
      }
    }

    if (range) range.addEventListener("input", renderMxor);
    if (toggle) toggle.addEventListener("change", renderMxor);
    if (decBtn && range) decBtn.addEventListener("click", function () {
      range.value = Math.max(20, parseFloat(range.value) - 0.5).toFixed(1);
      renderMxor();
    });
    if (incBtn && range) incBtn.addEventListener("click", function () {
      range.value = Math.min(80, parseFloat(range.value) + 0.5).toFixed(1);
      renderMxor();
    });
    renderMxor();
  });


// @widget:data-ana-widget
  // 13) Mastermind 6: Anamorphic Vanishing Point 3D Perspective Restoration
  document.querySelectorAll("[data-ana-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-ana-widget");
    const vx = parseFloat(box.getAttribute("data-ana-vx") || "0.5");
    const vy = parseFloat(box.getAttribute("data-ana-vy") || "0.5");
    const stretchY = parseFloat(box.getAttribute("data-ana-stretch") || "5.5");
    const initX = parseFloat(box.getAttribute("data-ana-initx") || "0.14");
    const initY = parseFloat(box.getAttribute("data-ana-inity") || "0.84");
    const plane = box.querySelector('[data-ana-plane="' + wid + '"]');
    const pad = box.querySelector('[data-ana-pad="' + wid + '"]');
    const cross = box.querySelector('[data-ana-crosshair="' + wid + '"]');
    const coordEl = box.querySelector('[data-ana-coord="' + wid + '"]');
    const rx = box.querySelector('[data-ana-rx="' + wid + '"]');
    const ry = box.querySelector('[data-ana-ry="' + wid + '"]');
    const rst = box.querySelector('[data-ana-reset="' + wid + '"]');
    const strokes = box.querySelectorAll(".ana-seg");
    let ux = initX, uy = initY;
    let dragging = false;

    function renderAna() {
      const dx = ux - vx;
      const dy = uy - vy;
      const dist = Math.hypot(dx, dy);
      const align = Math.max(0, 1 - dist / 0.36);
      const smooth = align * align * (3 - 2 * align);
      const rotX = 8 + smooth * 60;
      const rotY = dx * 58 * (1 - 0.85 * smooth);
      const rotZ = (dx * 22 + dy * 14) * (1 - 0.9 * smooth);
      const cosX = Math.cos((rotX * Math.PI) / 180);
      const targetComp = 1 / (stretchY * Math.max(cosX, 0.2));
      const compY = 1 - smooth * (1 - targetComp);
      const sc = 0.86 + smooth * 0.24;
      if (plane) {
        plane.style.transform =
          "rotateX(" + rotX.toFixed(2) + "deg) " +
          "rotateY(" + rotY.toFixed(2) + "deg) " +
          "rotateZ(" + rotZ.toFixed(2) + "deg) " +
          "scale(" + sc.toFixed(3) + ") " +
          "scaleY(" + compY.toFixed(3) + ")";
      }
      const isGold = smooth > 0.72;
      strokes.forEach(function (el) {
        el.setAttribute("stroke", isGold ? "#ffd97d" : "#6cd8f0");
        el.setAttribute("stroke-width", isGold ? "9.5" : "7.5");
        el.setAttribute("opacity", isGold ? "1" : "0.8");
      });
      if (cross) {
        cross.style.left = (ux * 100).toFixed(1) + "%";
        cross.style.top = (uy * 100).toFixed(1) + "%";
      }
      if (coordEl) {
        coordEl.textContent = "X " + Math.round(ux * 100) + "% · Y " + Math.round(uy * 100) + "%";
      }
      if (rx) rx.value = String(Math.round(ux * 100));
      if (ry) ry.value = String(Math.round(uy * 100));
    }

    function setFromPointer(ev) {
      if (!pad) return;
      const rect = pad.getBoundingClientRect();
      ux = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      uy = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
      renderAna();
    }

    if (pad) {
      pad.addEventListener("pointerdown", function (ev) {
        dragging = true;
        pad.setPointerCapture(ev.pointerId);
        setFromPointer(ev);
      });
      pad.addEventListener("pointermove", function (ev) {
        if (dragging) setFromPointer(ev);
      });
      pad.addEventListener("pointerup", function () { dragging = false; });
      pad.addEventListener("pointercancel", function () { dragging = false; });
    }
    if (rx) rx.addEventListener("input", function () { ux = parseFloat(rx.value) / 100; renderAna(); });
    if (ry) ry.addEventListener("input", function () { uy = parseFloat(ry.value) / 100; renderAna(); });
    if (rst) rst.addEventListener("click", function () { ux = initX; uy = initY; renderAna(); });
    renderAna();
  });


// @widget:data-polar-widget
  // 14) Mastermind 7: Polar Semaphore Astrolabe Compass
  document.querySelectorAll("[data-polar-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-polar-widget");
    const sectors = parseInt(box.getAttribute("data-polar-sectors") || "13", 10);
    const dial = box.querySelector('[data-polar-dial="' + wid + '"]');
    const shiftEl = box.querySelector('[data-polar-shift="' + wid + '"]');
    const angleEl = box.querySelector('[data-polar-angle="' + wid + '"]');
    const selEl = box.querySelector('[data-polar-selected="' + wid + '"]');
    const refG = box.querySelector('[data-polar-ref="' + wid + '"]');
    const refRay = box.querySelector('[data-polar-ref-ray="' + wid + '"]');
    const refDot = box.querySelector('[data-polar-ref-dot="' + wid + '"]');
    const decBtn = box.querySelector('[data-polar-dec="' + wid + '"]');
    const incBtn = box.querySelector('[data-polar-inc="' + wid + '"]');
    const rstBtn = box.querySelector('[data-polar-reset="' + wid + '"]');
    const runeBtns = box.querySelectorAll('[data-polar-rune="' + wid + '"]');
    let shift = 0;

    function renderPolar() {
      const deg = shift * (360 / sectors);
      if (dial) dial.style.transform = "rotate(" + deg.toFixed(2) + "deg)";
      if (shiftEl) shiftEl.textContent = "+" + shift;
      if (angleEl) angleEl.textContent = "+" + shift + " 格（" + deg.toFixed(1) + "°）";
    }

    if (decBtn) decBtn.addEventListener("click", function () { shift = (shift + sectors - 1) % sectors; renderPolar(); });
    if (incBtn) incBtn.addEventListener("click", function () { shift = (shift + 1) % sectors; renderPolar(); });
    if (rstBtn) rstBtn.addEventListener("click", function () { shift = 0; renderPolar(); });

    runeBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        runeBtns.forEach(function (b) { b.classList.remove("is-active"); });
        btn.classList.add("is-active");
        const ridx = btn.getAttribute("data-rune-idx") || "";
        const ring = parseInt(btn.getAttribute("data-rune-ring") || "0", 10);
        const ang = parseFloat(btn.getAttribute("data-rune-angle") || "0");
        const rad = ((ang - 90) * Math.PI) / 180;
        const rDist = ring === 0 ? 118 : 78;
        const rx2 = 155 + rDist * Math.cos(rad);
        const ry2 = 155 + rDist * Math.sin(rad);
        if (refRay) {
          refRay.setAttribute("x2", rx2.toFixed(1));
          refRay.setAttribute("y2", ry2.toFixed(1));
        }
        if (refDot) {
          refDot.setAttribute("cx", rx2.toFixed(1));
          refDot.setAttribute("cy", ry2.toFixed(1));
        }
        if (refG) refG.setAttribute("opacity", "1");
        if (selEl) {
          selEl.textContent = "已投射符文 #" + ridx + "（" + (ring === 0 ? "外环青色 A–M" : "内环金色 N–Z") + "），请读取绿圈所指字母。";
        }
      });
    });
    renderPolar();
  });

// @widget:data-vc-widget
  // 15) Cryptic Visual 1: Naor-Shamir 2-out-of-2 Visual Cryptography
  function decodeBitsB64(b64, total) {
    const bin = atob(b64);
    const out = new Uint8Array(total);
    let k = 0;
    for (let i = 0; i < bin.length && k < total; i++) {
      const byte = bin.charCodeAt(i);
      for (let b = 7; b >= 0 && k < total; b--) {
        out[k++] = (byte >> b) & 1;
      }
    }
    return out;
  }

  document.querySelectorAll("[data-vc-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-vc-widget");
    const sw = parseInt(box.getAttribute("data-vc-w") || "40", 10);
    const sh = parseInt(box.getAttribute("data-vc-h") || "22", 10);
    const shareA = decodeBitsB64(box.getAttribute("data-vc-a") || "", sw * sh);
    const shareB = decodeBitsB64(box.getAttribute("data-vc-b") || "", sw * sh);
    const initDx = parseInt(box.getAttribute("data-vc-dx") || "12", 10);
    const initDy = parseInt(box.getAttribute("data-vc-dy") || "-8", 10);
    const initRot = box.getAttribute("data-vc-rot") === "true";
    const canvas = box.querySelector('[data-vc-canvas="' + wid + '"]');
    const statusEl = box.querySelector('[data-vc-status="' + wid + '"]');
    const flipBtn = box.querySelector('[data-vc-flip="' + wid + '"]');
    const resetBtn = box.querySelector('[data-vc-reset="' + wid + '"]');
    if (!canvas) return;

    const scale = Math.max(4, Math.min(7, Math.floor(640 / (sw + 36))));
    const padX = 24;
    const padY = 18;
    const cw = (sw + padX * 2) * scale;
    const ch = (sh + padY * 2) * scale;
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.imageSmoothingEnabled = false;

    let dx = initDx;
    let dy = initDy;
    let rot180 = initRot;
    let dragging = false;
    let startPx = 0, startPy = 0, startDx = 0, startDy = 0;

    function renderVC() {
      if (!ctx) return;
      ctx.fillStyle = "#f4f6fa";
      ctx.fillRect(0, 0, cw, ch);
      ctx.fillStyle = "#090c12";
      for (let r = 0; r < sh; r++) {
        for (let c = 0; c < sw; c++) {
          if (shareA[r * sw + c]) {
            ctx.fillRect((padX + c) * scale, (padY + r) * scale, scale, scale);
          }
        }
      }
      for (let r = 0; r < sh; r++) {
        for (let c = 0; c < sw; c++) {
          const sr = rot180 ? (sh - 1 - r) : r;
          const sc = rot180 ? (sw - 1 - c) : c;
          if (shareB[sr * sw + sc]) {
            ctx.fillRect((padX + c + dx) * scale, (padY + r + dy) * scale, scale, scale);
          }
        }
      }
      if (statusEl) {
        statusEl.textContent = "偏移: (" + (dx >= 0 ? "+" : "") + dx + "px, " + (dy >= 0 ? "+" : "") + dy + "px) · " + (rot180 ? "倒置 180°" : "正位");
      }
    }

    canvas.addEventListener("pointerdown", function (ev) {
      dragging = true;
      canvas.focus();
      canvas.setPointerCapture(ev.pointerId);
      const rect = canvas.getBoundingClientRect();
      startPx = ev.clientX;
      startPy = ev.clientY;
      startDx = dx;
      startDy = dy;
      canvas._scaleRatio = cw / rect.width;
    });
    canvas.addEventListener("pointermove", function (ev) {
      if (!dragging) return;
      const ratio = canvas._scaleRatio || 1;
      const deltaX = Math.round(((ev.clientX - startPx) * ratio) / scale);
      const deltaY = Math.round(((ev.clientY - startPy) * ratio) / scale);
      dx = Math.max(-padX, Math.min(padX, startDx + deltaX));
      dy = Math.max(-padY, Math.min(padY, startDy + deltaY));
      renderVC();
    });
    canvas.addEventListener("pointerup", function () { dragging = false; });
    canvas.addEventListener("pointercancel", function () { dragging = false; });
    canvas.addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowLeft") { ev.preventDefault(); dx = Math.max(-padX, dx - 1); renderVC(); }
      else if (ev.key === "ArrowRight") { ev.preventDefault(); dx = Math.min(padX, dx + 1); renderVC(); }
      else if (ev.key === "ArrowUp") { ev.preventDefault(); dy = Math.max(-padY, dy - 1); renderVC(); }
      else if (ev.key === "ArrowDown") { ev.preventDefault(); dy = Math.min(padY, dy + 1); renderVC(); }
    });
    if (flipBtn) flipBtn.addEventListener("click", function () { rot180 = !rot180; renderVC(); });
    if (resetBtn) resetBtn.addEventListener("click", function () { dx = initDx; dy = initDy; rot180 = initRot; renderVC(); });
    renderVC();
  });


// @widget:data-rgb-widget
  // 16) Cryptic Visual 2: RGB Optical Three-Primary Filter Lenses
  document.querySelectorAll("[data-rgb-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-rgb-widget");
    const cw = parseInt(box.getAttribute("data-rgb-w") || "560", 10);
    const ch = parseInt(box.getAttribute("data-rgb-h") || "220", 10);
    const chData = JSON.parse(box.getAttribute("data-rgb-data") || "{}");
    const canvas = box.querySelector('[data-rgb-canvas="' + wid + '"]');
    const resetBtn = box.querySelector('[data-rgb-reset="' + wid + '"]');
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const off = document.createElement("canvas");
    off.width = cw;
    off.height = ch;
    const octx = off.getContext("2d");
    octx.fillStyle = "#000000";
    octx.fillRect(0, 0, cw, ch);
    octx.globalCompositeOperation = "lighter";
    octx.lineCap = "round";
    const colors = { r: "#ff0000", g: "#00ff00", b: "#0000ff" };
    ["r", "g", "b"].forEach(function (k) {
      const info = chData[k] || {};
      octx.strokeStyle = colors[k];
      octx.lineWidth = 2.6;
      (info.distractor_segments || []).forEach(function (s) {
        octx.beginPath();
        octx.moveTo(s[0], s[1]);
        octx.lineTo(s[2], s[3]);
        octx.stroke();
      });
      octx.lineWidth = 4.2;
      (info.text_segments || []).forEach(function (s) {
        octx.beginPath();
        octx.moveTo(s[0], s[1]);
        octx.lineTo(s[2], s[3]);
        octx.stroke();
      });
    });
    const baseImg = octx.getImageData(0, 0, cw, ch);

    const lenses = [
      { id: "r", label: "R", x: 86, y: 54, r: 58, stroke: "#ff5a6b" },
      { id: "g", label: "G", x: cw - 86, y: 54, r: 58, stroke: "#5ef284" },
      { id: "b", label: "B", x: Math.round(cw / 2), y: ch - 46, r: 58, stroke: "#58b8ff" }
    ];
    let activeLens = null;

    function renderRGB() {
      const frame = new ImageData(new Uint8ClampedArray(baseImg.data), cw, ch);
      const d = frame.data;
      for (let i = 0; i < lenses.length; i++) {
        const L = lenses[i];
        const x0 = Math.max(0, Math.floor(L.x - L.r));
        const x1 = Math.min(cw - 1, Math.ceil(L.x + L.r));
        const y0 = Math.max(0, Math.floor(L.y - L.r));
        const y1 = Math.min(ch - 1, Math.ceil(L.y + L.r));
        const r2 = L.r * L.r;
        for (let py = y0; py <= y1; py++) {
          const dy = py - L.y;
          for (let px = x0; px <= x1; px++) {
            const dx = px - L.x;
            if (dx * dx + dy * dy <= r2) {
              const idx = (py * cw + px) * 4;
              const val = L.id === "r" ? baseImg.data[idx] : (L.id === "g" ? baseImg.data[idx + 1] : baseImg.data[idx + 2]);
              const boosted = val > 24 ? 255 : 14;
              d[idx] = L.id === "r" ? boosted : (val > 24 ? 210 : 12);
              d[idx + 1] = L.id === "g" ? boosted : (val > 24 ? 210 : 12);
              d[idx + 2] = L.id === "b" ? boosted : (val > 24 ? 210 : 12);
            }
          }
        }
      }
      ctx.putImageData(frame, 0, 0);
      lenses.forEach(function (L) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(L.x, L.y, L.r, 0, Math.PI * 2);
        ctx.strokeStyle = L.stroke;
        ctx.lineWidth = 2.4;
        ctx.stroke();
        ctx.fillStyle = L.stroke;
        ctx.font = "bold 12px monospace";
        ctx.fillText(L.label, L.x - 4, L.y - L.r + 14);
        ctx.restore();
      });
    }

    function getCanvasPt(ev) {
      const rect = canvas.getBoundingClientRect();
      return {
        x: ((ev.clientX - rect.left) * cw) / rect.width,
        y: ((ev.clientY - rect.top) * ch) / rect.height
      };
    }

    canvas.addEventListener("pointerdown", function (ev) {
      const pt = getCanvasPt(ev);
      for (let i = lenses.length - 1; i >= 0; i--) {
        const L = lenses[i];
        if (Math.hypot(pt.x - L.x, pt.y - L.y) <= L.r) {
          activeLens = L;
          canvas.setPointerCapture(ev.pointerId);
          break;
        }
      }
    });
    canvas.addEventListener("pointermove", function (ev) {
      if (!activeLens) return;
      const pt = getCanvasPt(ev);
      activeLens.x = Math.max(20, Math.min(cw - 20, pt.x));
      activeLens.y = Math.max(20, Math.min(ch - 20, pt.y));
      renderRGB();
    });
    canvas.addEventListener("pointerup", function () { activeLens = null; });
    canvas.addEventListener("pointercancel", function () { activeLens = null; });

    box.querySelectorAll('[data-rgb-focus^="' + wid + ':"]').forEach(function (btn) {
      btn.addEventListener("click", function () {
        const k = btn.getAttribute("data-rgb-focus").split(":")[1];
        lenses.forEach(function (L) {
          if (L.id === k) { L.x = Math.round(cw / 2); L.y = Math.round(ch / 2); }
          else if (L.id === "r") { L.x = 70; L.y = 48; }
          else if (L.id === "g") { L.x = cw - 70; L.y = 48; }
          else { L.x = 70; L.y = ch - 44; }
        });
        renderRGB();
      });
    });
    if (resetBtn) resetBtn.addEventListener("click", function () {
      lenses[0].x = 86; lenses[0].y = 54;
      lenses[1].x = cw - 86; lenses[1].y = 54;
      lenses[2].x = Math.round(cw / 2); lenses[2].y = ch - 46;
      renderRGB();
    });
    renderRGB();
  });


// @widget:data-scytale-widget
  // 17) Cryptic Visual 3: Spartan Scytale Cylinder Wrap
  document.querySelectorAll("[data-scytale-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-scytale-widget");
    const ribbon = box.getAttribute("data-scy-ribbon") || "";
    const range = box.querySelector('[data-scy-range="' + wid + '"]');
    const valEl = box.querySelector('[data-scy-val="' + wid + '"]');
    const cyl = box.querySelector('[data-scy-cylinder="' + wid + '"]');
    const decBtn = box.querySelector('[data-scy-dec="' + wid + '"]');
    const incBtn = box.querySelector('[data-scy-inc="' + wid + '"]');

    function renderScytale() {
      const c = Math.max(2, parseInt(range ? range.value : "4", 10));
      if (valEl) valEl.textContent = String(c);
      if (!cyl) return;
      const cols = Math.max(1, Math.ceil(ribbon.length / c));
      const padded = ribbon.padEnd(c * cols, "·");
      let html = "";
      for (let r = 0; r < c; r++) {
        let rowStr = "";
        for (let col = 0; col < cols; col++) {
          rowStr += padded[col * c + r] || "·";
        }
        html += '<div class="scy-face-row"><span class="scy-face-idx">面 ' + (r + 1) + '</span><span>' + rowStr + '</span></div>';
      }
      cyl.innerHTML = html;
    }
    if (range) range.addEventListener("input", renderScytale);
    if (decBtn && range) decBtn.addEventListener("click", function () {
      range.value = String(Math.max(parseInt(range.min, 10), parseInt(range.value, 10) - 1));
      renderScytale();
    });
    if (incBtn && range) incBtn.addEventListener("click", function () {
      range.value = String(Math.min(parseInt(range.max, 10), parseInt(range.value, 10) + 1));
      renderScytale();
    });
    renderScytale();
  });


// @widget:data-arch-widget
  // 18) Cryptic Visual 4: Architecture as Code Draft Inputs
  document.querySelectorAll("[data-arch-widget]").forEach(function (box) {
    const wid = box.getAttribute("data-arch-widget");
    const inputs = box.querySelectorAll('[data-arch-input="' + wid + '"]');
    const previewEl = box.querySelector('[data-arch-preview="' + wid + '"]');
    const clearBtn = box.querySelector('[data-arch-clear="' + wid + '"]');

    function updateArchPreview() {
      let out = "";
      let any = false;
      inputs.forEach(function (inp) {
        const v = (inp.value || "").toUpperCase().replace(/[^A-Z]/g, "");
        inp.value = v;
        if (v) any = true;
        out += v || "_";
      });
      if (previewEl) previewEl.textContent = any ? out : "（逐格填入字母）";
    }

    inputs.forEach(function (inp, idx) {
      inp.addEventListener("input", function () {
        updateArchPreview();
        if (inp.value && idx + 1 < inputs.length) inputs[idx + 1].focus();
      });
      inp.addEventListener("keydown", function (ev) {
        if (ev.key === "Backspace" && !inp.value && idx > 0) inputs[idx - 1].focus();
      });
    });
    if (clearBtn) clearBtn.addEventListener("click", function () {
      inputs.forEach(function (inp) { inp.value = ""; });
      updateArchPreview();
    });
  });


// @widget:data-pn-trace-widget
  // 19) Photo-Native 1: Tracing Overlay (draggable, rotatable, scalable, flippable blueprint sheet)
  document.querySelectorAll("[data-pn-trace-widget]").forEach(function (wrap) {
    const cfgEl = wrap.querySelector("[data-pn-trace-config]");
    const stage = wrap.querySelector("[data-trace-stage]");
    const sheet = wrap.querySelector("[data-trace-sheet]");
    const angleSlider = wrap.querySelector("[data-trace-angle]");
    const scaleSlider = wrap.querySelector("[data-trace-scale]");
    const angleVal = wrap.querySelector("[data-trace-angle-val]");
    const scaleVal = wrap.querySelector("[data-trace-scale-val]");
    const flipBtn = wrap.querySelector("[data-trace-flip]");
    const resetBtn = wrap.querySelector("[data-trace-reset]");
    const confirmBtn = wrap.querySelector("[data-trace-confirm]");
    if (!cfgEl || !stage || !sheet) return;

    let cfg;
    try { cfg = JSON.parse(cfgEl.textContent || "{}"); } catch (_) { return; }
    const state = {
      x: Number(cfg.init_x || 0.5),
      y: Number(cfg.init_y || 0.5),
      angle: Number(cfg.init_angle || 0),
      scale: Number(cfg.init_scale || 1),
      flipped: Boolean(cfg.init_flipped),
      locked: false
    };

    function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
    function normAngle(a) { return ((a + 180) % 360 + 360) % 360 - 180; }
    function angDiff(a, b) {
      const d = Math.abs(normAngle(a) - normAngle(b));
      return Math.min(d, 360 - d);
    }

    function renderSheet() {
      sheet.style.left = (state.x * 100).toFixed(3) + "%";
      sheet.style.top = (state.y * 100).toFixed(3) + "%";
      const sx = state.flipped ? -state.scale : state.scale;
      sheet.style.transform =
        "translate(-50%, -50%) rotate(" + state.angle.toFixed(2) + "deg) scale(" + sx.toFixed(3) + ", " + state.scale.toFixed(3) + ")";
      if (angleSlider) angleSlider.value = String(state.angle.toFixed(1));
      if (scaleSlider) scaleSlider.value = String(state.scale.toFixed(2));
      if (angleVal) angleVal.textContent = state.angle.toFixed(1) + "°";
      if (scaleVal) scaleVal.textContent = state.scale.toFixed(2) + "x";
      if (flipBtn) {
        flipBtn.classList.toggle("flip-active", state.flipped);
        flipBtn.textContent = state.flipped ? "水平翻转描图纸（已镜像）" : "水平翻转描图纸";
      }
    }

    let dragging = false;
    let startPtrX = 0, startPtrY = 0, startX = 0, startY = 0;
    sheet.addEventListener("pointerdown", function (ev) {
      if (state.locked) return;
      dragging = true;
      startPtrX = ev.clientX;
      startPtrY = ev.clientY;
      startX = state.x;
      startY = state.y;
      sheet.setPointerCapture(ev.pointerId);
      ev.preventDefault();
    });
    sheet.addEventListener("pointermove", function (ev) {
      if (!dragging) return;
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      state.x = clamp(startX + (ev.clientX - startPtrX) / rect.width, 0.04, 0.96);
      state.y = clamp(startY + (ev.clientY - startPtrY) / rect.height, 0.04, 0.96);
      renderSheet();
    });
    function stopDrag() { dragging = false; }
    sheet.addEventListener("pointerup", stopDrag);
    sheet.addEventListener("pointercancel", stopDrag);

    if (angleSlider) angleSlider.addEventListener("input", function () {
      if (state.locked) return;
      state.angle = Number(angleSlider.value);
      renderSheet();
    });
    if (scaleSlider) scaleSlider.addEventListener("input", function () {
      if (state.locked) return;
      state.scale = Number(scaleSlider.value);
      renderSheet();
    });
    if (flipBtn) flipBtn.addEventListener("click", function () {
      if (state.locked) return;
      state.flipped = !state.flipped;
      renderSheet();
    });
    if (resetBtn) resetBtn.addEventListener("click", function () {
      state.locked = false;
      sheet.classList.remove("locked");
      state.x = Number(cfg.init_x || 0.5);
      state.y = Number(cfg.init_y || 0.5);
      state.angle = Number(cfg.init_angle || 0);
      state.scale = Number(cfg.init_scale || 1);
      state.flipped = Boolean(cfg.init_flipped);
      renderSheet();
    });

    document.addEventListener("keydown", function (ev) {
      if (state.locked) return;
      if (ev.target && /INPUT|TEXTAREA/.test(ev.target.tagName)) return;
      const step = ev.shiftKey ? 0.015 : 0.004;
      let changed = true;
      if (ev.key === "ArrowLeft") state.x = clamp(state.x - step, 0.04, 0.96);
      else if (ev.key === "ArrowRight") state.x = clamp(state.x + step, 0.04, 0.96);
      else if (ev.key === "ArrowUp") state.y = clamp(state.y - step, 0.04, 0.96);
      else if (ev.key === "ArrowDown") state.y = clamp(state.y + step, 0.04, 0.96);
      else if (ev.key === "q" || ev.key === "Q") state.angle = normAngle(state.angle - 1.5);
      else if (ev.key === "e" || ev.key === "E") state.angle = normAngle(state.angle + 1.5);
      else if (ev.key === "+" || ev.key === "=") state.scale = clamp(state.scale + 0.02, 0.50, 1.60);
      else if (ev.key === "-" || ev.key === "_") state.scale = clamp(state.scale - 0.02, 0.50, 1.60);
      else if (ev.key === "f" || ev.key === "F") state.flipped = !state.flipped;
      else changed = false;
      if (changed) {
        ev.preventDefault();
        renderSheet();
      }
    });

    if (confirmBtn) confirmBtn.addEventListener("click", function () {
      const tol = cfg.tolerances || { pos: 0.030, angle: 6.0, scale: 0.08 };
      const posErr = Math.hypot(state.x - Number(cfg.target_x), state.y - Number(cfg.target_y));
      const angErr = angDiff(state.angle, Number(cfg.target_angle || 0));
      const sclErr = Math.abs(state.scale - Number(cfg.target_scale || 1.0));
      const flipOk = (state.flipped === Boolean(cfg.target_flipped));
      if (posErr < tol.pos && angErr < tol.angle && sclErr < tol.scale && flipOk) {
        const solvedPayload = JSON.stringify({
          x: Number(state.x.toFixed(4)),
          y: Number(state.y.toFixed(4)),
          angle: Number(state.angle.toFixed(2)),
          scale: Number(state.scale.toFixed(3)),
          flipped: state.flipped
        });
        state.locked = true;
        state.x = Number(cfg.target_x);
        state.y = Number(cfg.target_y);
        state.angle = Number(cfg.target_angle || 0);
        state.scale = Number(cfg.target_scale || 1.0);
        state.flipped = Boolean(cfg.target_flipped);
        renderSheet();
        sheet.classList.add("locked");
        triggerUnlock(solvedPayload, "描图纸严丝合缝咬合建筑实景！①②③ 取景准星已发光锁定。");
      } else {
        if (feedback) {
          feedback.className = "feedback err";
          feedback.textContent = "贴合未通过：请继续紧盯建筑实景的窗棂、飞檐与柱廊比例，核对位置、旋转角、缩放或镜像正反面。";
        }
        notifyParent({
          type: "city_geo_puzzle:wrong_answer",
          puzzle_id: PUZZLE_ID,
          answer: "TRACE_MISS",
          hints_used: revealedHintCount
        });
      }
    });
    renderSheet();
  });


// @widget:data-pn-witness-widget
  // 20) Photo-Native 2: Witness Trace (dual-rule: mandatory stars + BFS dual-color region separation)
  document.querySelectorAll("[data-pn-witness-widget]").forEach(function (wrap) {
    const cfgEl = wrap.querySelector("[data-pn-witness-config]");
    const svg = wrap.querySelector("[data-witness-svg]");
    const pathLayer = wrap.querySelector("[data-witness-path-layer]");
    const starCountEl = wrap.querySelector("[data-w-star-count]");
    const nodeCountEl = wrap.querySelector("[data-w-node-count]");
    const undoBtn = wrap.querySelector("[data-w-undo]");
    const resetBtn = wrap.querySelector("[data-w-reset]");
    if (!cfgEl || !svg || !pathLayer) return;

    let cfg;
    try { cfg = JSON.parse(cfgEl.textContent || "{}"); } catch (_) { return; }
    const W = Number(cfg.width || 1000);
    const H = Number(cfg.height || 750);
    const ROWS = Number(cfg.rows || 4);
    const COLS = Number(cfg.cols || 5);
    const nodeMap = {};
    (cfg.nodes || []).forEach(function (n) {
      nodeMap[n.id] = { id: n.id, x: Number(n.x) * W, y: Number(n.y) * H };
    });
    const adj = {};
    Object.keys(nodeMap).forEach(function (id) { adj[id] = new Set(); });
    const forbSet = new Set();
    function edgeKey(a, b) { return a < b ? a + "|" + b : b + "|" + a; }
    (cfg.forbidden_edges || []).forEach(function (e) {
      if (e && e.length >= 2) forbSet.add(edgeKey(String(e[0]), String(e[1])));
    });
    (cfg.edges || []).forEach(function (e) {
      if (e && e.length >= 2) {
        const u = String(e[0]), v = String(e[1]);
        if (adj[u] && adj[v]) {
          adj[u].add(v);
          adj[v].add(u);
        }
      }
    });
    const startId = String(cfg.start_node || "");
    const endId = String(cfg.end_node || "");
    const mandatory = new Set((cfg.mandatory_nodes || []).map(String));
    const cellMarkers = cfg.cell_markers || [];
    const markerMap = {};
    cellMarkers.forEach(function (m) {
      markerMap[m.row + "_" + m.col] = m.color;
    });

    let path = [];
    let drawing = false;
    let solved = false;

    function clientToSvg(ev) {
      const rect = svg.getBoundingClientRect();
      return {
        x: ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W,
        y: ((ev.clientY - rect.top) / Math.max(1, rect.height)) * H
      };
    }

    function flashForbidden(u, v) {
      const k = edgeKey(u, v);
      const el = svg.querySelector('[data-forb-edge="' + k + '"]');
      if (el) {
        el.classList.add("flash");
        setTimeout(function () { el.classList.remove("flash"); }, 450);
      }
      if (feedback) {
        feedback.className = "feedback err";
        feedback.textContent = "前方通道为红色断口禁区，无法穿越！";
      }
    }

    function checkColorSeparation(curPath) {
      if (!cellMarkers.length || ROWS < 2 || COLS < 2) return [];
      const pathEdges = new Set();
      for (let i = 0; i + 1 < curPath.length; i++) {
        pathEdges.add(edgeKey(curPath[i], curPath[i + 1]));
      }
      const cRows = ROWS - 1, cCols = COLS - 1;
      const vis = new Set();
      const violating = [];
      for (let sr = 0; sr < cRows; sr++) {
        for (let sc = 0; sc < cCols; sc++) {
          const sk = sr + "_" + sc;
          if (vis.has(sk)) continue;
          const comp = [];
          const q = [[sr, sc]];
          vis.add(sk);
          while (q.length) {
            const cur = q.shift();
            const r = cur[0], c = cur[1];
            comp.push(cur);
            if (c + 1 < cCols && !vis.has(r + "_" + (c + 1))) {
              if (!pathEdges.has(edgeKey("r" + r + "_c" + (c + 1), "r" + (r + 1) + "_c" + (c + 1)))) {
                vis.add(r + "_" + (c + 1));
                q.push([r, c + 1]);
              }
            }
            if (c - 1 >= 0 && !vis.has(r + "_" + (c - 1))) {
              if (!pathEdges.has(edgeKey("r" + r + "_c" + c, "r" + (r + 1) + "_c" + c))) {
                vis.add(r + "_" + (c - 1));
                q.push([r, c - 1]);
              }
            }
            if (r + 1 < cRows && !vis.has((r + 1) + "_" + c)) {
              if (!pathEdges.has(edgeKey("r" + (r + 1) + "_c" + c, "r" + (r + 1) + "_c" + (c + 1)))) {
                vis.add((r + 1) + "_" + c);
                q.push([r + 1, c]);
              }
            }
            if (r - 1 >= 0 && !vis.has((r - 1) + "_" + c)) {
              if (!pathEdges.has(edgeKey("r" + r + "_c" + c, "r" + r + "_c" + (c + 1)))) {
                vis.add((r - 1) + "_" + c);
                q.push([r - 1, c]);
              }
            }
          }
          const colors = new Set();
          comp.forEach(function (cell) {
            const k = cell[0] + "_" + cell[1];
            if (markerMap[k]) colors.add(markerMap[k]);
          });
          if (colors.size > 1) {
            comp.forEach(function (cell) {
              const k = cell[0] + "_" + cell[1];
              if (markerMap[k]) violating.push(k);
            });
          }
        }
      }
      return violating;
    }

    function renderPath() {
      pathLayer.innerHTML = "";
      if (path.length >= 2) {
        const pts = path.map(function (id) {
          const n = nodeMap[id];
          return n.x.toFixed(1) + "," + n.y.toFixed(1);
        }).join(" ");
        const pl = document.createElementNS(svg.namespaceURI, "polyline");
        pl.setAttribute("points", pts);
        pl.setAttribute("class", "pn-w-path-line" + (solved ? " solved" : ""));
        pathLayer.appendChild(pl);
      }
      if (path.length >= 1) {
        const head = nodeMap[path[path.length - 1]];
        const dot = document.createElementNS(svg.namespaceURI, "circle");
        dot.setAttribute("cx", head.x.toFixed(1));
        dot.setAttribute("cy", head.y.toFixed(1));
        dot.setAttribute("r", String(Math.max(8, (cfg.scale_unit || 16) * 0.55)));
        dot.setAttribute("fill", solved ? "#6cee80" : "#fff2bd");
        pathLayer.appendChild(dot);
      }
      let collected = 0;
      svg.querySelectorAll("[data-w-star]").forEach(function (starEl) {
        const sid = starEl.getAttribute("data-w-star");
        const hit = path.indexOf(sid) !== -1;
        starEl.classList.toggle("collected", hit);
        if (hit) {
          collected++;
          starEl.classList.remove("missed");
        }
      });
      if (starCountEl) starCountEl.textContent = collected + " / " + mandatory.size;
      if (nodeCountEl) nodeCountEl.textContent = String(path.length);
    }

    function checkCompletion() {
      if (path.length < 2 || path[path.length - 1] !== endId) return;
      const visited = new Set(path);
      const missed = [];
      mandatory.forEach(function (mid) {
        if (!visited.has(mid)) missed.push(mid);
      });
      const violatingCells = checkColorSeparation(path);
      if (missed.length === 0 && violatingCells.length === 0) {
        solved = true;
        drawing = false;
        renderPath();
        triggerUnlock(
          JSON.stringify({ path: path }),
          "建筑轮廓寻路贯通！全部鎏金星标已点亮，且金/青阴阳窗格已彻底分隔！"
        );
      } else {
        drawing = false;
        missed.forEach(function (mid) {
          const el = svg.querySelector('[data-w-star="' + mid + '"]');
          if (el) {
            el.classList.add("missed");
            setTimeout(function () { el.classList.remove("missed"); }, 1500);
          }
        });
        violatingCells.forEach(function (ck) {
          const el = svg.querySelector('[data-w-cell="' + ck + '"]');
          if (el) {
            el.classList.add("violating");
            setTimeout(function () { el.classList.remove("violating"); }, 1500);
          }
        });
        const errs = [];
        if (missed.length) errs.push("遗漏 " + missed.length + " 枚必经星标");
        if (violatingCells.length) errs.push("金/青双色窗格未彻底分隔");
        if (feedback) {
          feedback.className = "feedback err";
          feedback.textContent = "规则未满足：" + errs.join("，") + "（违规标记已闪红提示）。请回退或重置路径重新推演。";
        }
      }
    }

    function tryStepTo(pt) {
      if (!path.length) return;
      const curId = path[path.length - 1];
      const neighbors = Array.from(adj[curId] || []);
      let bestId = null;
      let bestDist = Infinity;
      const snapRadius = Math.max(28, (cfg.scale_unit || 18) * 3.1);
      neighbors.forEach(function (nid) {
        const n = nodeMap[nid];
        const d = Math.hypot(pt.x - n.x, pt.y - n.y);
        if (d < snapRadius && d < bestDist) {
          bestDist = d;
          bestId = nid;
        }
      });
      if (!bestId) return;
      if (path.length >= 2 && bestId === path[path.length - 2]) {
        path.pop();
        renderPath();
        return;
      }
      if (forbSet.has(edgeKey(curId, bestId))) {
        flashForbidden(curId, bestId);
        return;
      }
      if (path.indexOf(bestId) !== -1) return;
      path.push(bestId);
      renderPath();
      if (bestId === endId) checkCompletion();
    }

    svg.addEventListener("pointerdown", function (ev) {
      if (solved) return;
      const pt = clientToSvg(ev);
      const startNode = nodeMap[startId];
      const headNode = path.length ? nodeMap[path[path.length - 1]] : null;
      const hitRadius = Math.max(30, (cfg.scale_unit || 18) * 3.0);
      if (headNode && Math.hypot(pt.x - headNode.x, pt.y - headNode.y) <= hitRadius) {
        drawing = true;
        svg.setPointerCapture(ev.pointerId);
        ev.preventDefault();
        return;
      }
      if (startNode && Math.hypot(pt.x - startNode.x, pt.y - startNode.y) <= hitRadius) {
        path = [startId];
        drawing = true;
        svg.setPointerCapture(ev.pointerId);
        renderPath();
        ev.preventDefault();
      }
    });
    svg.addEventListener("pointermove", function (ev) {
      if (!drawing || solved) return;
      tryStepTo(clientToSvg(ev));
    });
    function stopDraw() { drawing = false; }
    svg.addEventListener("pointerup", stopDraw);
    svg.addEventListener("pointercancel", stopDraw);

    if (undoBtn) undoBtn.addEventListener("click", function () {
      if (solved || path.length <= 1) return;
      path.pop();
      renderPath();
    });
    if (resetBtn) resetBtn.addEventListener("click", function () {
      solved = false;
      drawing = false;
      path = [];
      renderPath();
    });
    renderPath();
  });


// @widget:data-pn-goro-widget
  // 21) Photo-Native 3: Gorogoa Slices Workbench (drag, rotate 90°, optical blend)
  document.querySelectorAll("[data-pn-goro-widget]").forEach(function (bench) {
    const cfgEl = bench.querySelector("[data-pn-goro-config]");
    const frame = bench.querySelector("[data-goro-frame]");
    const host = bench.querySelector("[data-goro-host]");
    const emptyHint = bench.querySelector("[data-goro-empty]");
    const guide = bench.querySelector("[data-goro-guide]");
    const guideBtn = bench.querySelector("[data-goro-guide-btn]");
    const resetBtn = bench.querySelector("[data-goro-reset]");
    const opSlider = bench.querySelector("[data-goro-opacity]");
    const opVal = bench.querySelector("[data-goro-opacity-val]");
    const blendBtns = bench.querySelectorAll("[data-goro-blend]");
    if (!cfgEl || !frame || !host) return;

    let cfg;
    try { cfg = JSON.parse(cfgEl.textContent || "{}"); } catch (_) { return; }
    let blendMode = "screen";
    let opacity = 0.84;
    let selectedId = null;
    const items = {};
    (cfg.slices || []).forEach(function (s) {
      items[s.id] = {
        id: s.id,
        uri: s.uri,
        rot: Number(s.init_rot || 0),
        x: Number(s.init_x || 0.5),
        y: Number(s.init_y || 0.5),
        placed: false
      };
    });

    function renderFrame() {
      host.innerHTML = "";
      let placedCount = 0;
      Object.keys(items).forEach(function (sid) {
        const it = items[sid];
        const card = bench.querySelector('[data-goro-card="' + sid + '"]');
        const toggleBtn = bench.querySelector('[data-goro-toggle="' + sid + '"]');
        const thumbImg = card ? card.querySelector(".pn-goro-thumb-img") : null;
        if (card) card.classList.toggle("in-frame", it.placed);
        if (toggleBtn) toggleBtn.textContent = it.placed ? "移出画框" : "放入画框";
        if (thumbImg) thumbImg.style.transform = "rotate(" + it.rot + "deg)";
        if (!it.placed) return;
        placedCount++;

        const el = document.createElement("div");
        el.className = "pn-goro-placed" + (selectedId === sid ? " selected" : "");
        el.style.left = (it.x * 100).toFixed(2) + "%";
        el.style.top = (it.y * 100).toFixed(2) + "%";
        el.style.transform = "translate(-50%, -50%) rotate(" + it.rot + "deg)";
        el.style.mixBlendMode = blendMode;
        el.style.opacity = String(opacity);
        const img = document.createElement("img");
        img.src = it.uri;
        img.draggable = false;
        el.appendChild(img);

        let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0;
        el.addEventListener("pointerdown", function (ev) {
          selectedId = sid;
          dragging = true;
          sx = ev.clientX;
          sy = ev.clientY;
          ox = it.x;
          oy = it.y;
          el.setPointerCapture(ev.pointerId);
          host.querySelectorAll(".pn-goro-placed").forEach(function (n) { n.classList.remove("selected"); });
          el.classList.add("selected");
          ev.preventDefault();
        });
        el.addEventListener("pointermove", function (ev) {
          if (!dragging) return;
          const rect = frame.getBoundingClientRect();
          it.x = Math.max(0.10, Math.min(0.90, ox + (ev.clientX - sx) / Math.max(1, rect.width)));
          it.y = Math.max(0.10, Math.min(0.90, oy + (ev.clientY - sy) / Math.max(1, rect.height)));
          el.style.left = (it.x * 100).toFixed(2) + "%";
          el.style.top = (it.y * 100).toFixed(2) + "%";
        });
        function endDrag() { dragging = false; }
        el.addEventListener("pointerup", endDrag);
        el.addEventListener("pointercancel", endDrag);
        el.addEventListener("dblclick", function () {
          it.rot = (it.rot + 90) % 360;
          renderFrame();
        });
        host.appendChild(el);
      });
      if (emptyHint) emptyHint.style.display = placedCount > 0 ? "none" : "flex";
    }

    bench.querySelectorAll("[data-goro-toggle]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const sid = btn.getAttribute("data-goro-toggle");
        if (!items[sid]) return;
        items[sid].placed = !items[sid].placed;
        if (items[sid].placed) selectedId = sid;
        renderFrame();
      });
    });
    bench.querySelectorAll("[data-goro-rot]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const sid = btn.getAttribute("data-goro-rot");
        if (!items[sid]) return;
        items[sid].rot = (items[sid].rot + 90) % 360;
        renderFrame();
      });
    });
    blendBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        blendMode = btn.getAttribute("data-goro-blend") || "screen";
        blendBtns.forEach(function (b) { b.classList.toggle("active", b === btn); });
        renderFrame();
      });
    });
    if (opSlider) opSlider.addEventListener("input", function () {
      opacity = Number(opSlider.value) / 100.0;
      if (opVal) opVal.textContent = opSlider.value + "%";
      renderFrame();
    });
    if (guideBtn && guide) guideBtn.addEventListener("click", function () {
      const isHidden = guide.classList.toggle("hidden");
      guideBtn.classList.toggle("active", !isHidden);
    });
    if (resetBtn) resetBtn.addEventListener("click", function () {
      (cfg.slices || []).forEach(function (s) {
        items[s.id].rot = Number(s.init_rot || 0);
        items[s.id].x = Number(s.init_x || 0.5);
        items[s.id].y = Number(s.init_y || 0.5);
        items[s.id].placed = false;
      });
      selectedId = null;
      renderFrame();
    });
    renderFrame();
  });


// @widget:data-gs-survey-wrap
  // Toggle architectural survey overlay on Grand Synthesis photo
  document.querySelectorAll('[data-gs-survey-wrap]').forEach(function (wrap) {
    const layer = wrap.querySelector('[data-gs-survey-layer]');
    const btn = wrap.querySelector('[data-gs-survey-toggle]');
    if (!layer || !btn) return;
    btn.addEventListener('click', function () {
      const hidden = layer.classList.toggle('gs-survey-hidden');
      btn.classList.toggle('active', !hidden);
      btn.textContent = hidden ? '显示测绘线框' : '隐藏测绘线框';
    });
  });


// @widget:data-gs-polybius
  // Pure-reference Polybius 5x5 manual shift helper (zero spoiler / zero validation)
  document.querySelectorAll('[data-gs-polybius]').forEach(function (box) {
    const wid = box.getAttribute('data-gs-polybius');
    const cfgEl = box.querySelector('[data-gs-poly-cfg="' + wid + '"]');
    const shiftIn = box.querySelector('[data-gs-shift]');
    const boustroChk = box.querySelector('[data-gs-boustro]');
    const tbody = box.querySelector('[data-gs-poly-table] tbody');
    if (!cfgEl || !shiftIn || !boustroChk || !tbody) return;
    const cfg = JSON.parse(cfgEl.textContent || '{}');
    const alpha = String(cfg.alphabet || 'ABCDEFGHIKLMNOPQRSTUVWXYZ');
    const nums = cfg.numerals || ['Α', 'Β', 'Γ', 'Δ', 'Ε'];
    function renderPoly() {
      const s = ((parseInt(shiftIn.value, 10) || 0) % 25 + 25) % 25;
      const shifted = alpha.slice(s) + alpha.slice(0, s);
      const boustro = !!boustroChk.checked;
      let htmlStr = '';
      for (let r = 0; r < 5; r++) {
        let rowChars = shifted.slice(r * 5, r * 5 + 5).split('');
        if (boustro && (r % 2 === 1)) rowChars.reverse();
        htmlStr += '<tr><th>' + nums[r] + ' (' + (r + 1) + ')</th>';
        for (let c = 0; c < 5; c++) {
          const ch = rowChars[c] === 'I' ? 'I/J' : rowChars[c];
          htmlStr += '<td>' + ch + '</td>';
        }
        htmlStr += '</tr>';
      }
      tbody.innerHTML = htmlStr;
    }
    shiftIn.addEventListener('input', renderPoly);
    boustroChk.addEventListener('change', renderPoly);
  });


// @widget:data-ph-isis-widget
  // --- Puzzle Hunt Interactive Workbenches (ISIS / Star Battle / Nonogram) ---
  document.querySelectorAll('[data-ph-isis-widget]').forEach(function (root) {
    var wid = root.getAttribute('data-ph-isis-widget');
    var dots = [];
    try { dots = JSON.parse(root.getAttribute('data-isis-dots') || '[]'); } catch (e) {}
    var listEl = root.querySelector('[data-isis-list="' + wid + '"]');
    var resultEl = root.querySelector('[data-isis-result="' + wid + '"]');
    var clearBtn = root.querySelector('[data-isis-clear="' + wid + '"]');
    if (!listEl) return;

    function refreshIsis() {
      var rows = Array.prototype.slice.call(listEl.querySelectorAll('[data-isis-row]'));
      var out = [];
      rows.forEach(function (row, idx) {
        var inp = row.querySelector('[data-isis-word]');
        var badge = row.querySelector('[data-isis-pick]');
        var word = (inp && inp.value || '').replace(/\\s+/g, '');
        var d = Number(dots[idx] || 1);
        var ch = (word.length >= d) ? word.charAt(d - 1) : '·';
        if (badge) badge.textContent = ch;
        out.push(ch);
      });
      if (resultEl) {
        var joined = out.join('');
        resultEl.textContent = joined.indexOf('·') === -1 ? joined : out.join(' ');
      }
    }

    listEl.addEventListener('click', function (ev) {
      var upBtn = ev.target.closest('[data-isis-up]');
      var downBtn = ev.target.closest('[data-isis-down]');
      if (!upBtn && !downBtn) return;
      var row = ev.target.closest('[data-isis-row]');
      if (!row) return;
      if (upBtn && row.previousElementSibling) {
        listEl.insertBefore(row, row.previousElementSibling);
        refreshIsis();
      } else if (downBtn && row.nextElementSibling) {
        listEl.insertBefore(row.nextElementSibling, row);
        refreshIsis();
      }
    });
    listEl.addEventListener('input', refreshIsis);
    if (clearBtn) {
      clearBtn.addEventListener('click', function () {
        listEl.querySelectorAll('[data-isis-word]').forEach(function (inp) { inp.value = ''; });
        refreshIsis();
      });
    }
    refreshIsis();
  });


// @widget:data-ph-sb-widget
  document.querySelectorAll('[data-ph-sb-widget]').forEach(function (root) {
    var wid = root.getAttribute('data-ph-sb-widget');
    var regions = [];
    try { regions = JSON.parse(root.getAttribute('data-sb-regions') || '[]'); } catch (e) {}
    var cells = Array.prototype.slice.call(root.querySelectorAll('.ph-sb-cell'));
    var statusEl = root.querySelector('[data-sb-status="' + wid + '"]');
    var readoutEl = root.querySelector('[data-sb-readout="' + wid + '"]');
    var clearBtn = root.querySelector('[data-sb-clear="' + wid + '"]');

    function refreshSb() {
      var stars = [];
      cells.forEach(function (c) {
        c.classList.remove('sb-conflict');
        if (c.getAttribute('data-sb-state') === '1') {
          stars.push({
            el: c,
            r: Number(c.getAttribute('data-sb-r')),
            c: Number(c.getAttribute('data-sb-c')),
            reg: Number(c.getAttribute('data-sb-reg')),
            ch: c.getAttribute('data-sb-ch') || ''
          });
        }
      });
      var conflicts = 0;
      for (var i = 0; i < stars.length; i++) {
        for (var j = i + 1; j < stars.length; j++) {
          var a = stars[i], b = stars[j];
          if (a.r === b.r || a.c === b.c || a.reg === b.reg || (Math.abs(a.r - b.r) <= 1 && Math.abs(a.c - b.c) <= 1)) {
            a.el.classList.add('sb-conflict');
            b.el.classList.add('sb-conflict');
            conflicts++;
          }
        }
      }
      var rowChars = ['_', '_', '_', '_', '_'];
      stars.forEach(function (s) { if (rowChars[s.r] === '_') rowChars[s.r] = s.ch; });
      if (readoutEl) readoutEl.textContent = rowChars.join(' ');
      if (statusEl) {
        statusEl.classList.remove('sb-ok', 'sb-err');
        if (conflicts > 0) {
          statusEl.classList.add('sb-err');
          statusEl.textContent = '已点亮星灯：' + stars.length + ' / 5 · 存在规则冲突（同行/同列/同色区或相邻）';
        } else if (stars.length === 5) {
          statusEl.classList.add('sb-ok');
          statusEl.textContent = '✓ 5 颗星灯完美满足全部规则！请提交下方连读五言诗句。';
        } else {
          statusEl.textContent = '已点亮星灯：' + stars.length + ' / 5 · 等待推演';
        }
      }
    }

    cells.forEach(function (cell) {
      cell.addEventListener('click', function () {
        var st = (Number(cell.getAttribute('data-sb-state') || '0') + 1) % 3;
        cell.setAttribute('data-sb-state', String(st));
        refreshSb();
      });
    });
    if (clearBtn) {
      clearBtn.addEventListener('click', function () {
        cells.forEach(function (c) { c.setAttribute('data-sb-state', '0'); });
        refreshSb();
      });
    }
    refreshSb();
  });


// @widget:data-ph-nono-widget
  document.querySelectorAll('[data-ph-nono-widget]').forEach(function (root) {
    var wid = root.getAttribute('data-ph-nono-widget');
    var cfg = { row_clues: [], col_clues: [] };
    try { cfg = JSON.parse(root.getAttribute('data-nono-cfg') || '{}'); } catch (e) {}
    var cells = Array.prototype.slice.call(root.querySelectorAll('.ph-nono-cell'));
    var statusEl = root.querySelector('[data-nono-status="' + wid + '"]');
    var clearBtn = root.querySelector('[data-nono-clear="' + wid + '"]');

    function lineRuns(bits) {
      var runs = [], cur = 0;
      for (var i = 0; i < bits.length; i++) {
        if (bits[i]) cur++;
        else if (cur > 0) { runs.push(cur); cur = 0; }
      }
      if (cur > 0) runs.push(cur);
      return runs.length ? runs : [0];
    }
    function sameArr(a, b) {
      if (!a || !b || a.length !== b.length) return false;
      for (var i = 0; i < a.length; i++) { if (Number(a[i]) !== Number(b[i])) return false; }
      return true;
    }
    function refreshNono() {
      var grid = [[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]];
      cells.forEach(function (c) {
        var r = Number(c.getAttribute('data-nono-r'));
        var col = Number(c.getAttribute('data-nono-c'));
        grid[r][col] = c.getAttribute('data-nono-state') === '1' ? 1 : 0;
      });
      var okCount = 0;
      for (var r = 0; r < 5; r++) {
        var okR = sameArr(lineRuns(grid[r]), cfg.row_clues[r] || [0]);
        var elR = root.querySelector('[data-nono-row-clue="' + r + '"]');
        if (elR) elR.classList.toggle('nono-ok', okR);
        if (okR) okCount++;
      }
      for (var col = 0; col < 5; col++) {
        var colBits = [grid[0][col], grid[1][col], grid[2][col], grid[3][col], grid[4][col]];
        var okC = sameArr(lineRuns(colBits), cfg.col_clues[col] || [0]);
        var elC = root.querySelector('[data-nono-col-clue="' + col + '"]');
        if (elC) elC.classList.toggle('nono-ok', okC);
        if (okC) okCount++;
      }
      if (statusEl) {
        statusEl.textContent = okCount === 10
          ? '✓ 全部 10 条行列线索已满足！像素古字已显影，请结合下方合字线索作答。'
          : ('已满足行列：' + okCount + ' / 10');
      }
    }

    cells.forEach(function (cell) {
      cell.addEventListener('click', function () {
        var st = (Number(cell.getAttribute('data-nono-state') || '0') + 1) % 3;
        cell.setAttribute('data-nono-state', String(st));
        refreshNono();
      });
    });
    if (clearBtn) {
      clearBtn.addEventListener('click', function () {
        cells.forEach(function (c) { c.setAttribute('data-nono-state', '0'); });
        refreshNono();
      });
    }
    refreshNono();
  });


// @widget:data-ph-zebra-widget
  // --- Zebra 4x4 Logic Grid ---
  document.querySelectorAll('[data-ph-zebra-widget]').forEach(function (root) {
    var wid = root.getAttribute('data-ph-zebra-widget');
    var cells = Array.prototype.slice.call(root.querySelectorAll('.ph-zebra-cell'));
    var readoutEl = root.querySelector('[data-zebra-readout="' + wid + '"]');
    var clearBtn = root.querySelector('[data-zebra-clear="' + wid + '"]');
    function refreshZebra() {
      var cols = ['_', '_', '_', '_'];
      cells.forEach(function (c) {
        if (c.getAttribute('data-z-tbl') === 'p' && c.getAttribute('data-z-state') === '1') {
          var colIdx = Number(c.getAttribute('data-z-c'));
          cols[colIdx] = c.getAttribute('data-z-ch') || '_';
        }
      });
      if (readoutEl) readoutEl.textContent = cols.join(' ');
    }
    cells.forEach(function (cell) {
      cell.addEventListener('click', function () {
        var st = (Number(cell.getAttribute('data-z-state') || '0') + 1) % 3;
        cell.setAttribute('data-z-state', String(st));
        refreshZebra();
      });
    });
    if (clearBtn) {
      clearBtn.addEventListener('click', function () {
        cells.forEach(function (c) { c.setAttribute('data-z-state', '0'); });
        refreshZebra();
      });
    }
    refreshZebra();
  });


// @widget:data-ph-slither-widget
  // --- Slitherlink 4x4 Interactive Loop ---
  document.querySelectorAll('[data-ph-slither-widget]').forEach(function (root) {
    var wid = root.getAttribute('data-ph-slither-widget');
    var cfg = { clues: [] };
    try { cfg = JSON.parse(root.getAttribute('data-sl-cfg') || '{}'); } catch (e) {}
    var edges = Array.prototype.slice.call(root.querySelectorAll('.ph-sl-edge'));
    var statusEl = root.querySelector('[data-sl-status="' + wid + '"]');
    var readoutEl = root.querySelector('[data-sl-readout="' + wid + '"]');
    var clearBtn = root.querySelector('[data-sl-clear="' + wid + '"]');

    function refreshSlither() {
      var hs = [0, 0, 0, 0, 0], vs = [0, 0, 0, 0];
      edges.forEach(function (e) {
        if (e.getAttribute('data-sl-state') !== '1') return;
        var hAttr = e.getAttribute('data-sl-h');
        if (hAttr) {
          var p = hAttr.split(',');
          hs[Number(p[0])] |= (1 << Number(p[1]));
        }
        var vAttr = e.getAttribute('data-sl-v');
        if (vAttr) {
          var q = vAttr.split(',');
          vs[Number(q[0])] |= (1 << Number(q[1]));
        }
      });
      var allCluesOk = true;
      for (var r = 0; r < 4; r++) {
        for (var c = 0; c < 4; c++) {
          var cellEl = root.querySelector('[data-sl-cell="' + r + ',' + c + '"]');
          if (!cellEl) continue;
          cellEl.classList.remove('sl-clue-ok', 'sl-clue-err', 'sl-inside');
          var cl = cfg.clues[r] ? cfg.clues[r][c] : null;
          var cnt = ((hs[r] >> c) & 1) + ((hs[r + 1] >> c) & 1) + ((vs[r] >> c) & 1) + ((vs[r] >> (c + 1)) & 1);
          if (cl !== null && cl !== undefined) {
            if (cnt === cl) cellEl.classList.add('sl-clue-ok');
            else { allCluesOk = false; if (cnt > cl) cellEl.classList.add('sl-clue-err'); }
          }
        }
      }
      // Check vertex degrees & single connected loop
      var adj = {};
      var activeNodes = [];
      var degOk = true;
      for (var vr = 0; vr < 5; vr++) {
        for (var vc = 0; vc < 5; vc++) {
          var nbs = [];
          if (vc > 0 && ((hs[vr] >> (vc - 1)) & 1)) nbs.push(vr + ',' + (vc - 1));
          if (vc < 4 && ((hs[vr] >> vc) & 1)) nbs.push(vr + ',' + (vc + 1));
          if (vr > 0 && ((vs[vr - 1] >> vc) & 1)) nbs.push((vr - 1) + ',' + vc);
          if (vr < 4 && ((vs[vr] >> vc) & 1)) nbs.push((vr + 1) + ',' + vc);
          if (nbs.length !== 0 && nbs.length !== 2) degOk = false;
          if (nbs.length > 0) {
            var key = vr + ',' + vc;
            adj[key] = nbs;
            activeNodes.push(key);
          }
        }
      }
      var singleLoop = false;
      if (degOk && activeNodes.length >= 4) {
        var seen = {}, stack = [activeNodes[0]];
        seen[activeNodes[0]] = true;
        var seenCnt = 1;
        while (stack.length) {
          var u = stack.pop();
          (adj[u] || []).forEach(function (nb) {
            if (!seen[nb]) { seen[nb] = true; seenCnt++; stack.push(nb); }
          });
        }
        singleLoop = (seenCnt === activeNodes.length);
      }
      if (singleLoop) {
        var insideChars = [];
        for (var rr = 0; rr < 4; rr++) {
          var inside = false;
          for (var cc = 0; cc < 4; cc++) {
            if ((vs[rr] >> cc) & 1) inside = !inside;
            if (inside) {
              var ce = root.querySelector('[data-sl-cell="' + rr + ',' + cc + '"]');
              if (ce) {
                ce.classList.add('sl-inside');
                insideChars.push(ce.getAttribute('data-sl-ch') || '');
              }
            }
          }
        }
        if (readoutEl) readoutEl.textContent = insideChars.join('');
        if (statusEl) {
          statusEl.classList.remove('sb-ok', 'sb-err');
          if (allCluesOk) {
            statusEl.classList.add('sb-ok');
            statusEl.textContent = '✓ 单一闭合回路完美满足全部数字线索！请提交下方高亮圈内四字。';
          } else {
            statusEl.classList.add('sb-err');
            statusEl.textContent = '已形成闭合回路，但仍有数字格未满足，请继续微调。';
          }
        }
      } else {
        if (readoutEl) readoutEl.textContent = '（等待回路闭合）';
        if (statusEl) {
          statusEl.classList.remove('sb-ok', 'sb-err');
          statusEl.textContent = activeNodes.length ? '连线中… 请确保首尾相连且无分叉/无多环' : '尚未形成单一闭合回路 · 点击任意虚线边开始连线';
        }
      }
    }

    edges.forEach(function (edge) {
      edge.addEventListener('click', function () {
        var st = (Number(edge.getAttribute('data-sl-state') || '0') + 1) % 3;
        edge.setAttribute('data-sl-state', String(st));
        refreshSlither();
      });
    });
    if (clearBtn) {
      clearBtn.addEventListener('click', function () {
        edges.forEach(function (e) { e.setAttribute('data-sl-state', '0'); });
        refreshSlither();
      });
    }
    refreshSlither();
  });


// @widget:data-ph-drop-widget
  // --- Hanzi Dropquote ---
  document.querySelectorAll('[data-ph-drop-widget]').forEach(function (root) {
    var wid = root.getAttribute('data-ph-drop-widget');
    var slots = [];
    try { slots = JSON.parse(root.getAttribute('data-dq-slots') || '[]'); } catch (e) {}
    var cols = Array.prototype.slice.call(root.querySelectorAll('[data-dq-col]'));
    var readoutEl = root.querySelector('[data-dq-readout="' + wid + '"]');
    var resetBtn = root.querySelector('[data-dq-reset="' + wid + '"]');
    function refreshDrop() {
      var grid = [[], []];
      cols.forEach(function (colEl, cIdx) {
        var flipped = colEl.getAttribute('data-dq-flipped') === '1';
        var a = colEl.getAttribute('data-dq-a') || '';
        var b = colEl.getAttribute('data-dq-b') || '';
        var topVal = flipped ? b : a;
        var botVal = flipped ? a : b;
        grid[0][cIdx] = topVal;
        grid[1][cIdx] = botVal;
        var s0 = colEl.querySelector('[data-dq-row="0"] .ph-dq-val');
        var s1 = colEl.querySelector('[data-dq-row="1"] .ph-dq-val');
        if (s0) s0.textContent = topVal;
        if (s1) s1.textContent = botVal;
      });
      var out = slots.map(function (rc) { return (grid[rc[0]] && grid[rc[0]][rc[1]]) || '_'; }).join('');
      if (readoutEl) readoutEl.textContent = out;
    }
    cols.forEach(function (colEl) {
      function toggleCol() {
        var f = colEl.getAttribute('data-dq-flipped') === '1' ? '0' : '1';
        colEl.setAttribute('data-dq-flipped', f);
        refreshDrop();
      }
      colEl.querySelectorAll('[data-dq-swap], .ph-dq-slot').forEach(function (btn) {
        btn.addEventListener('click', toggleCol);
      });
    });
    if (resetBtn) {
      resetBtn.addEventListener('click', function () {
        cols.forEach(function (c) { c.setAttribute('data-dq-flipped', '0'); });
        refreshDrop();
      });
    }
    refreshDrop();
  });


// @widget:data-ph-rebus-widget
  // --- Photo Aha Rebus ---
  document.querySelectorAll('[data-ph-rebus-widget]').forEach(function (root) {
    var wid = root.getAttribute('data-ph-rebus-widget');
    var inputs = Array.prototype.slice.call(root.querySelectorAll('[data-rebus-in]'));
    var readoutEl = root.querySelector('[data-rebus-readout="' + wid + '"]');
    var clearBtn = root.querySelector('[data-rebus-clear="' + wid + '"]');
    function refreshRebus() {
      var chars = inputs.map(function (inp) {
        var v = (inp.value || '').trim();
        return v ? v.charAt(0) : '_';
      });
      if (readoutEl) readoutEl.textContent = chars.indexOf('_') === -1 ? chars.join('') : chars.join(' ');
    }
    inputs.forEach(function (inp) { inp.addEventListener('input', refreshRebus); });
    if (clearBtn) {
      clearBtn.addEventListener('click', function () {
        inputs.forEach(function (inp) { inp.value = ''; });
        refreshRebus();
      });
    }
    refreshRebus();
  });


// @widget:data-ph-coop-widget
  // --- Asymmetric 2-Player Co-op ---
  document.querySelectorAll('[data-ph-coop-widget]').forEach(function (root) {
    var wid = root.getAttribute('data-ph-coop-widget');
    var mode = root.getAttribute('data-coop-mode') || 'both';
    var circ = ['①', '②', '③', '④', '⑤', '⑥'];

    // Role-Lock switcher & ?role=a / ?role=b URL param routing (combined single-page card)
    if (mode === 'both') {
      var switchBtns = root.querySelectorAll('[data-coop-switch]');
      var copyRoleBtns = root.querySelectorAll('[data-coop-copy-role]');
      var panelA = root.querySelector('[data-coop-panel="a"]');
      var panelB = root.querySelector('[data-coop-panel="b"]');
      var heroA = document.querySelector('[data-ph-coop-hero-a]');
      var heroB = document.querySelector('[data-ph-coop-hero-b]');
      function setRole(role, syncUrl) {
        var isB = role === 'b';
        if (panelA) panelA.hidden = isB;
        if (panelB) panelB.hidden = !isB;
        if (heroA) heroA.hidden = isB;
        if (heroB) heroB.hidden = !isB;
        switchBtns.forEach(function (b) {
          b.classList.toggle('active', b.getAttribute('data-coop-switch') === (isB ? 'b' : 'a'));
        });
        if (syncUrl) {
          try {
            var u = new URL(window.location.href);
            u.searchParams.set('role', isB ? 'b' : 'a');
            window.history.replaceState(null, '', u.toString());
          } catch (e) {}
        }
      }
      switchBtns.forEach(function (btn) {
        btn.addEventListener('click', function () {
          setRole(btn.getAttribute('data-coop-switch'), true);
        });
      });
      copyRoleBtns.forEach(function (btn) {
        btn.addEventListener('click', function () {
          var targetRole = btn.getAttribute('data-coop-copy-role') || 'b';
          var shareUrl = '';
          try {
            var u = new URL(window.location.href);
            u.searchParams.set('role', targetRole);
            shareUrl = u.toString();
          } catch (e) {
            shareUrl = '?role=' + targetRole;
          }
          var orig = btn.textContent;
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(shareUrl).then(function () {
              btn.textContent = '✓ 已复制 ?role=' + targetRole;
              setTimeout(function () { btn.textContent = orig; }, 1800);
            });
          } else {
            window.prompt('复制以下链接发给队友：', shareUrl);
          }
        });
      });
      try {
        var qs = new URLSearchParams(window.location.search || '');
        var initRole = (qs.get('role') || '').toLowerCase();
        if (initRole === 'b') {
          setRole('b', false);
        } else if (initRole === 'a') {
          setRole('a', false);
        }
      } catch (e) {}
    }

    // Role A interactive cell picker
    var aCells = Array.prototype.slice.call(root.querySelectorAll('[data-coop-a-cell]'));
    var aReadout = root.querySelector('[data-coop-a-readout="' + wid + '"]');
    var aClear = root.querySelector('[data-coop-a-clear="' + wid + '"]');
    var pickedA = [];
    function refreshA() {
      aCells.forEach(function (cell) {
        var coord = cell.getAttribute('data-coop-a-cell');
        var idx = pickedA.indexOf(coord);
        cell.classList.toggle('is-picked', idx !== -1);
        var ord = cell.querySelector('[data-coop-a-order]');
        if (ord) ord.textContent = idx !== -1 ? (circ[idx] || String(idx + 1)) : '';
      });
      if (aReadout) {
        if (!pickedA.length) {
          aReadout.textContent = '_ _ _ _';
        } else {
          var chars = pickedA.map(function (coord) {
            var el = root.querySelector('[data-coop-a-cell="' + coord + '"]');
            return el ? (el.getAttribute('data-coop-a-ch') || '') : '';
          });
          aReadout.textContent = chars.join('');
        }
      }
    }
    aCells.forEach(function (cell) {
      cell.addEventListener('click', function () {
        var coord = cell.getAttribute('data-coop-a-cell');
        var idx = pickedA.indexOf(coord);
        if (idx !== -1) {
          pickedA.splice(idx, 1);
        } else if (pickedA.length < 4) {
          pickedA.push(coord);
        }
        refreshA();
      });
    });
    if (aClear) {
      aClear.addEventListener('click', function () {
        pickedA = [];
        refreshA();
      });
    }

    // Role B blueprint tabs & maze tracer
    var bpTabs = root.querySelectorAll('[data-coop-bp-tab]');
    var bpPanels = root.querySelectorAll('[data-coop-bp-panel]');
    bpTabs.forEach(function (tab) {
      tab.addEventListener('click', function () {
        var idx = tab.getAttribute('data-coop-bp-tab');
        bpTabs.forEach(function (t) { t.classList.toggle('active', t.getAttribute('data-coop-bp-tab') === idx); });
        bpPanels.forEach(function (p) { p.hidden = p.getAttribute('data-coop-bp-panel') !== idx; });
      });
    });
    bpPanels.forEach(function (panel) {
      var bCells = Array.prototype.slice.call(panel.querySelectorAll('[data-coop-b-cell]'));
      var trailEl = panel.querySelector('[data-coop-b-trail]');
      var clearBtn = panel.querySelector('[data-coop-b-clear]');
      var traced = [];
      function refreshB() {
        bCells.forEach(function (cell) {
          var coord = cell.getAttribute('data-coop-b-cell');
          cell.classList.toggle('is-traced', traced.indexOf(coord) !== -1);
        });
        if (trailEl) {
          var relays = traced.filter(function (coord) {
            var el = panel.querySelector('[data-coop-b-cell="' + coord + '"]');
            return el && el.getAttribute('data-coop-b-relay') === '1';
          });
          trailEl.textContent = relays.length ? relays.join(' → ') : '（沿通道点击格子即可做草稿标记）';
        }
      }
      bCells.forEach(function (cell) {
        cell.addEventListener('click', function () {
          var coord = cell.getAttribute('data-coop-b-cell');
          var idx = traced.indexOf(coord);
          if (idx !== -1) traced.splice(idx, 1); else traced.push(coord);
          refreshB();
        });
      });
      if (clearBtn) {
        clearBtn.addEventListener('click', function () {
          traced = [];
          refreshB();
        });
      }
    });
  });
"""


def _parse_widget_js_modules() -> list[tuple[str, str]]:
    modules: list[tuple[str, str]] = []
    current_marker: str | None = None
    buf: list[str] = []
    for line in _WIDGET_JS_BUNDLE.splitlines():
        if line.startswith("// @widget:"):
            if current_marker is not None:
                modules.append((current_marker, "\n".join(buf).strip()))
            current_marker = line[len("// @widget:"):].strip()
            buf = []
        elif current_marker is not None:
            buf.append(line)
    if current_marker is not None:
        modules.append((current_marker, "\n".join(buf).strip()))
    return modules


_WIDGET_JS_MODULES: list[tuple[str, str]] = _parse_widget_js_modules()


def _build_widget_js(cipher_html: str) -> str:
    """按需注入当前谜题卡片实际用到的交互组件 JS，减少无效脚本与监听器。"""
    if not cipher_html:
        return ""
    selected = [code for marker, code in _WIDGET_JS_MODULES if marker in cipher_html]
    return "\n\n".join(selected)

