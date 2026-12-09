"""Zero-CDN HTML & inline SVG renderers for Grand Synthesis multi-feature dossiers.

Strictly avoids any `http://` or `https://` URLs (including SVG `xmlns` URLs) and
never leaks hidden photo metrics or plaintext answers into the rendered DOM.
"""
from __future__ import annotations

import html
import json
import math
from typing import Any


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _render_clue_strip(clues: list[dict[str, Any]]) -> str:
    cards: list[str] = []
    for c in clues:
        cards.append(
            '<div class="gs-clue-card">'
            f'<div class="gs-clue-icon">{_esc(c.get("icon", "✦"))}</div>'
            '<div class="gs-clue-text">'
            f'<div class="gs-clue-title">{_esc(c.get("title", ""))}</div>'
            f'<div class="gs-clue-desc">{_esc(c.get("desc", ""))}</div>'
            "</div></div>"
        )
    return f'<div class="gs-clue-grid">{"".join(cards)}</div>'


def _render_pigpen_svg(rune: dict[str, Any], *, size: int = 58) -> str:
    """Render a single Pigpen glyph as pure inline SVG (no external xmlns URL)."""
    kind = str(rune.get("kind", "grid"))
    dot = bool(rune.get("dot", False))
    stroke = "#f5d78e"
    sw = 4.2
    elems: list[str] = []
    if kind == "grid":
        walls = str(rune.get("walls", ""))
        if "T" in walls:
            elems.append(f'<line x1="12" y1="12" x2="48" y2="12" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"/>')
        if "R" in walls:
            elems.append(f'<line x1="48" y1="12" x2="48" y2="48" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"/>')
        if "B" in walls:
            elems.append(f'<line x1="12" y1="48" x2="48" y2="48" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"/>')
        if "L" in walls:
            elems.append(f'<line x1="12" y1="12" x2="12" y2="48" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"/>')
        if dot:
            elems.append('<circle cx="30" cy="30" r="4.2" fill="#ffcf6b"/>')
    else:
        d = str(rune.get("dir", "N"))
        if d == "N":
            elems.append(f'<polyline points="12,14 30,46 48,14" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')
            if dot:
                elems.append('<circle cx="30" cy="24" r="4.2" fill="#ffcf6b"/>')
        elif d == "S":
            elems.append(f'<polyline points="12,46 30,14 48,46" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')
            if dot:
                elems.append('<circle cx="30" cy="36" r="4.2" fill="#ffcf6b"/>')
        elif d == "W":
            elems.append(f'<polyline points="14,12 46,30 14,48" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')
            if dot:
                elems.append('<circle cx="24" cy="30" r="4.2" fill="#ffcf6b"/>')
        else:  # E
            elems.append(f'<polyline points="46,12 14,30 46,48" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')
            if dot:
                elems.append('<circle cx="36" cy="30" r="4.2" fill="#ffcf6b"/>')
    return (
        f'<svg class="gs-pigpen-svg" width="{size}" height="{size}" viewBox="0 0 60 60" aria-hidden="true">'
        f'{"".join(elems)}</svg>'
    )


def _render_pigpen_reference_svg() -> str:
    """Render the 4 classic Templar/Pigpen reference grids (A-I, J-R, S-V, W-Z)."""
    def grid_panel(letters: str, dotted: bool, title: str) -> str:
        cells = []
        for idx, ch in enumerate(letters):
            r, c = divmod(idx, 3)
            cx = 22 + c * 38
            cy = 24 + r * 38
            cells.append(f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" fill="#f3e6c8" font-size="15" font-weight="700">{ch}</text>')
            if dotted:
                cells.append(f'<circle cx="{cx + 11}" cy="{cy - 9}" r="2.6" fill="#ffcf6b"/>')
        lines = (
            '<line x1="41" y1="6" x2="41" y2="118" stroke="#c89e52" stroke-width="2.4"/>'
            '<line x1="79" y1="6" x2="79" y2="118" stroke="#c89e52" stroke-width="2.4"/>'
            '<line x1="6" y1="43" x2="116" y2="43" stroke="#c89e52" stroke-width="2.4"/>'
            '<line x1="6" y1="81" x2="116" y2="81" stroke="#c89e52" stroke-width="2.4"/>'
        )
        return (
            '<div class="gs-ref-panel">'
            f'<div class="gs-ref-panel-title">{title}</div>'
            f'<svg width="122" height="124" viewBox="0 0 122 124">{lines}{"".join(cells)}</svg>'
            "</div>"
        )

    def x_panel(letters: str, dotted: bool, title: str) -> str:
        # N, W, E, S positions
        coords = [(61, 24), (24, 64), (98, 64), (61, 106)]
        dot_coords = [(61, 37), (38, 64), (84, 64), (61, 91)]
        elems = [
            '<line x1="14" y1="14" x2="108" y2="108" stroke="#c89e52" stroke-width="2.4"/>',
            '<line x1="108" y1="14" x2="14" y2="108" stroke="#c89e52" stroke-width="2.4"/>',
        ]
        for (x, y), (dx, dy), ch in zip(coords, dot_coords, letters):
            elems.append(f'<text x="{x}" y="{y + 5}" text-anchor="middle" fill="#f3e6c8" font-size="15" font-weight="700">{ch}</text>')
            if dotted:
                elems.append(f'<circle cx="{dx}" cy="{dy}" r="2.6" fill="#ffcf6b"/>')
        return (
            '<div class="gs-ref-panel">'
            f'<div class="gs-ref-panel-title">{title}</div>'
            f'<svg width="122" height="124" viewBox="0 0 122 124">{"".join(elems)}</svg>'
            "</div>"
        )

    return (
        '<div class="gs-pigpen-ref-grid">'
        + grid_panel("ABCDEFGHI", False, "井宫（无点 A-I）")
        + grid_panel("JKLMNOPQR", True, "井宫（带点 J-R）")
        + x_panel("STUV", False, "叉宫（无点 S-V）")
        + x_panel("WXYZ", True, "叉宫（带点 W-Z）")
        + "</div>"
    )


def _render_morse_digit_svg(pattern: str) -> str:
    """Render a 5-element Morse digit string (●/▬) as glowing telegraph lamps."""
    elems: list[str] = []
    x = 4
    for ch in pattern:
        if ch == "●":
            elems.append(f'<circle cx="{x + 5}" cy="9" r="4.2" fill="#ffd275"/>')
            x += 14
        else:
            elems.append(f'<rect x="{x}" y="5.5" width="16" height="7" rx="3.5" fill="#f3a948"/>')
            x += 20
    w = max(72, x + 2)
    return f'<svg class="gs-morse-svg" width="{w}" height="18" viewBox="0 0 {w} 18" aria-label="{_esc(pattern)}">{"".join(elems)}</svg>'


def _render_seal_svg(stem: str, branch: str, idx: int) -> str:
    """Render a traditional crimson-gold Chinese Gan-Zhi seal stamp SVG."""
    return (
        '<div class="gs-seal-card">'
        '<svg class="gs-seal-svg" width="84" height="84" viewBox="0 0 84 84" aria-hidden="true">'
        '<rect x="4" y="4" width="76" height="76" rx="8" fill="#5e1416" stroke="#e49b56" stroke-width="2.6"/>'
        '<rect x="10" y="10" width="64" height="64" rx="4" fill="none" stroke="#c85a4a" stroke-width="1.4" stroke-dasharray="3 2"/>'
        f'<text x="42" y="38" text-anchor="middle" fill="#f8e3bc" font-size="24" font-weight="800" font-family="serif">{_esc(stem)}</text>'
        f'<text x="42" y="65" text-anchor="middle" fill="#f8e3bc" font-size="24" font-weight="800" font-family="serif">{_esc(branch)}</text>'
        "</svg>"
        f'<div class="gs-seal-idx">印 #{idx} · {_esc(stem)}{_esc(branch)}</div>'
        "</div>"
    )


def _render_nine_grid_ref() -> str:
    labels = ["1 左上", "2 中上", "3 右上", "4 左中", "5 正中", "6 右中", "7 左下", "8 中下", "9 右下"]
    cells = "".join(f'<div class="gs-9g-cell">{lb}</div>' for lb in labels)
    return f'<div class="gs-9g-box"><div class="gs-ref-subtitle">透视消失点九宫格编号（Z = 1~9）</div><div class="gs-9g-grid">{cells}</div></div>'


def render_grand_synthesis_html(payload: dict[str, Any], *, widget_prefix: str = "gs1") -> str:
    """Render the interactive detective dossier + collapsible pure-reference guides."""
    subtype = str(payload.get("subtype", ""))
    clues_html = _render_clue_strip(list(payload.get("feature_clues") or []))

    if subtype == "greek_polybius":
        pairs = list(payload.get("pairs") or [])
        numerals = list(payload.get("greek_numerals") or ["Α", "Β", "Γ", "Δ", "Ε"])
        alphabet = str(payload.get("polybius_alphabet") or "ABCDEFGHIKLMNOPQRSTUVWXYZ")

        pair_chips = "".join(
            '<div class="gs-greek-chip">'
            f'<div class="gs-chip-idx">#{i + 1}</div>'
            f'<div class="gs-greek-val">{_esc(p.get("greek", ""))}</div>'
            f'<div class="gs-chip-sub">({int(p.get("row", 1))}, {int(p.get("col", 1))})</div>'
            "</div>"
            for i, p in enumerate(pairs)
        )

        # Build default 0-shift Polybius reference table
        hdr = "".join(f"<th>{n} ({i + 1})</th>" for i, n in enumerate(numerals))
        rows_html: list[str] = []
        for r in range(5):
            tds = "".join(
                f"<td>{'I/J' if alphabet[r * 5 + c] == 'I' else alphabet[r * 5 + c]}</td>"
                for c in range(5)
            )
            rows_html.append(f"<tr><th>{numerals[r]} ({r + 1})</th>{tds}</tr>")

        alpha_strip = " ".join(
            f'<span class="gs-alpha-item"><b>{i + 1}</b>{"I/J" if ch == "I" else ch}</span>'
            for i, ch in enumerate(alphabet)
        )
        wid = _esc(widget_prefix)
        return (
            f'<div class="gs-dossier gs-greek" data-gs-polybius="{wid}">'
            f"{clues_html}"
            '<div class="gs-artifact-box">'
            '<div class="gs-artifact-label">古希腊波利比奥斯密文手稿（行-列坐标）</div>'
            f'<div class="gs-greek-strip">{pair_chips}</div>'
            "</div>"
            '<details class="gs-ref-details">'
            "<summary>📖 查阅《古希腊波利比奥斯 5×5 参考图鉴》与九宫编号表（纯参考，无剧透）</summary>"
            '<div class="gs-ref-body">'
            '<div class="gs-poly-ctrl">'
            '<label>手动试算左移 S：<input type="number" min="0" max="24" value="0" data-gs-shift class="gs-num-input"/></label>'
            '<label class="gs-chk"><input type="checkbox" data-gs-boustro /> 偶数行（Β、Δ）牛耕式倒读</label>'
            "</div>"
            f'<table class="gs-table" data-gs-poly-table><thead><tr><th>行\\列</th>{hdr}</tr></thead><tbody>{"".join(rows_html)}</tbody></table>'
            '<div class="gs-ref-subtitle">25 字母表序号（I/J 合并，用于最后一步逆退 K 位）</div>'
            f'<div class="gs-alpha-strip">{alpha_strip}</div>'
            f"{_render_nine_grid_ref()}"
            "</div></details>"
            f'<script type="application/json" data-gs-poly-cfg="{wid}">{json.dumps({"alphabet": alphabet, "numerals": numerals}, ensure_ascii=False)}</script>'
            "</div>"
        )

    if subtype == "alchemy_pigpen":
        runes = list(payload.get("runes") or [])
        rune_cards = "".join(
            '<div class="gs-rune-card">'
            f'<div class="gs-chip-idx">#{int(r.get("index", i + 1))}</div>'
            f'{_render_pigpen_svg(r)}'
            "</div>"
            for i, r in enumerate(runes)
        )
        atbash_pairs = " ".join(
            f'<span class="gs-alpha-item">{chr(65 + i)}↔{chr(90 - i)}</span>'
            for i in range(13)
        )
        alpha_26 = " ".join(
            f'<span class="gs-alpha-item"><b>{i + 1}</b>{chr(65 + i)}</span>'
            for i in range(26)
        )
        return (
            '<div class="gs-dossier gs-alchemy">'
            f"{clues_html}"
            '<div class="gs-artifact-box">'
            '<div class="gs-artifact-label">中世纪圣殿石碑符文（已施加炼金元素相位旋转）</div>'
            f'<div class="gs-pigpen-strip">{rune_cards}</div>'
            "</div>"
            '<details class="gs-ref-details">'
            "<summary>📖 查阅《圣殿猪圈四宫图鉴》与《炼金四元素 / Atbash 对照表》（纯参考）</summary>"
            '<div class="gs-ref-body">'
            f"{_render_pigpen_reference_svg()}"
            '<div class="gs-ref-subtitle">炼金四元素相位（倾角归属 → 顺时针旋转角，破译时逆时针转回）</div>'
            '<div class="gs-elem-row">'
            '<span class="gs-elem-chip">🜂 火 · 0° (0°~45° / 180°~225°)</span>'
            '<span class="gs-elem-chip">🜁 风 · 90° (45°~90° / 225°~270°)</span>'
            '<span class="gs-elem-chip">🜄 水 · 180° (90°~135° / 270°~315°)</span>'
            '<span class="gs-elem-chip">🜃 土 · 270° (135°~180° / 315°~360°)</span>'
            "</div>"
            '<div class="gs-ref-subtitle">阿特巴什镜像表（Atbash：左翼阴 ☽ 时使用）</div>'
            f'<div class="gs-alpha-strip">{atbash_pairs}</div>'
            '<div class="gs-ref-subtitle">26 字母表（用于最后减去象形字笔画数 N）</div>'
            f'<div class="gs-alpha-strip">{alpha_26}</div>'
            "</div></details>"
            "</div>"
        )

    if subtype == "periodic_morse":
        tokens = list(payload.get("tokens") or [])
        morse_digits = dict(payload.get("morse_digits") or {})
        ref_elements = list(payload.get("reference_elements") or [])

        tok_cards: list[str] = []
        for idx, tok in enumerate(tokens):
            d_svgs = "".join(
                f'<div class="gs-morse-digit-row">{_render_morse_digit_svg(pat)}</div>'
                for pat in (tok.get("digits") or [])
            )
            tok_cards.append(
                '<div class="gs-morse-card">'
                f'<div class="gs-chip-idx">信号组 #{idx + 1}</div>'
                f'<div class="gs-morse-digits">{d_svgs}</div>'
                "</div>"
            )

        morse_ref_items = "".join(
            f'<div class="gs-morse-ref-item"><b>{_esc(k)}</b><span>{_esc(v)}</span></div>'
            for k, v in sorted(morse_digits.items())
        )
        elem_cells = "".join(
            f'<div class="gs-pt-cell"><span class="gs-pt-z">{int(e["z"])}</span>'
            f'<strong class="gs-pt-sym">{_esc(e["sym"])}</strong>'
            f'<span class="gs-pt-zh">{_esc(e["zh"])}</span></div>'
            for e in ref_elements
        )
        return (
            '<div class="gs-dossier gs-morse">'
            f"{clues_html}"
            '<div class="gs-artifact-box">'
            '<div class="gs-artifact-label">截获的光频摩斯数字密电（每张卡片对应一个移位后的原子序数）</div>'
            f'<div class="gs-morse-strip">{"".join(tok_cards)}</div>'
            "</div>"
            '<details class="gs-ref-details">'
            "<summary>📖 查阅《国际摩斯数字表 (0~9)》与《IUPAC 元素周期表速查卡》（纯参考）</summary>"
            '<div class="gs-ref-body">'
            '<div class="gs-ref-subtitle">国际摩斯数字表（● = 短点，▬ = 长划）</div>'
            f'<div class="gs-morse-ref-grid">{morse_ref_items}</div>'
            '<div class="gs-ref-subtitle">IUPAC 化学元素周期表速查卡（原子序数 Z → 元素符号）</div>'
            f'<div class="gs-pt-grid">{elem_cells}</div>'
            f"{_render_nine_grid_ref()}"
            "</div></details>"
            "</div>"
        )

    if subtype == "oriental_bagua":
        seals = list(payload.get("seals") or [])
        stems = list(payload.get("stems") or ["甲", "乙", "丙", "丁", "戊", "己"])
        branches = list(payload.get("branches") or ["子", "丑", "寅", "卯", "辰", "巳"])
        matrix = list(payload.get("matrix") or [])
        compass_labels = list(payload.get("compass_labels") or [])

        seal_html = "".join(
            _render_seal_svg(str(s.get("stem", "")), str(s.get("branch", "")), int(s.get("index", i + 1)))
            for i, s in enumerate(seals)
        )
        hdr = "".join(f"<th>{_esc(b)} ({i})</th>" for i, b in enumerate(branches))
        rows_html = []
        for r, row_vals in enumerate(matrix):
            tds = "".join(f'<td class="gs-hanzi-cell">{_esc(ch)}</td>' for ch in row_vals)
            rows_html.append(f"<tr><th>{_esc(stems[r])} ({r})</th>{tds}</tr>")

        compass_strip = "".join(
            f'<span class="gs-alpha-item"><b>{i}</b>{_esc(lb)}</span>'
            for i, lb in enumerate(compass_labels)
        )
        return (
            '<div class="gs-dossier gs-oriental">'
            f"{clues_html}"
            '<div class="gs-artifact-box">'
            '<div class="gs-artifact-label">《营造法式》朱砂干支星宿印章（依次破译四字成语）</div>'
            f'<div class="gs-seal-strip">{seal_html}</div>'
            "</div>"
            '<details class="gs-ref-details">'
            "<summary>📖 查阅《6×6 东方星宿干支矩阵》与《八方罗盘序数表》（纯参考）</summary>"
            '<div class="gs-ref-body">'
            f'<table class="gs-table gs-hanzi-table"><thead><tr><th>天干\\地支</th>{hdr}</tr></thead><tbody>{"".join(rows_html)}</tbody></table>'
            '<div class="gs-ref-subtitle">消失点八方罗盘序数（0~7）</div>'
            f'<div class="gs-alpha-strip">{compass_strip}</div>'
            "</div></details>"
            "</div>"
        )

    return f"<pre class='cipher-fallback'>{_esc(json.dumps(payload, ensure_ascii=False, indent=2))}</pre>"


def _render_astrolabe_dial_svg(angle_deg: float) -> str:
    """Render a crisp 4-element alchemy astrolabe ring with needle pointing along `angle_deg` (0..180)."""
    vis_deg = (float(angle_deg) % 180.0) * 2.0
    rad = math.radians(vis_deg - 90.0)
    nx = 100 + 68 * math.cos(rad)
    ny = 100 + 68 * math.sin(rad)
    return (
        '<svg class="gs-dial-svg" width="176" height="176" viewBox="0 0 200 200" aria-hidden="true">'
        '<circle cx="100" cy="100" r="84" fill="rgba(10,14,24,0.48)" stroke="#f5cf7b" stroke-width="2.2" stroke-dasharray="6 4"/>'
        '<circle cx="100" cy="100" r="62" fill="none" stroke="rgba(245,207,123,0.42)" stroke-width="1.2"/>'
        '<line x1="100" y1="16" x2="100" y2="184" stroke="rgba(245,207,123,0.45)" stroke-width="1.2" stroke-dasharray="3 3"/>'
        '<line x1="16" y1="100" x2="184" y2="100" stroke="rgba(245,207,123,0.45)" stroke-width="1.2" stroke-dasharray="3 3"/>'
        '<text x="140" y="62" text-anchor="middle" fill="#ffd87a" font-size="17" font-weight="700">🜂火</text>'
        '<text x="140" y="148" text-anchor="middle" fill="#9be8ff" font-size="17" font-weight="700">🜁风</text>'
        '<text x="60" y="148" text-anchor="middle" fill="#89c4ff" font-size="17" font-weight="700">🜄水</text>'
        '<text x="60" y="62" text-anchor="middle" fill="#d9c394" font-size="17" font-weight="700">🜃土</text>'
        f'<line x1="100" y1="100" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#ffdf80" stroke-width="3.6" stroke-linecap="round"/>'
        f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="5.5" fill="#ff5b5b" stroke="#fff4d2" stroke-width="1.6"/>'
        '<circle cx="100" cy="100" r="5.5" fill="#ffdf80"/>'
        '</svg>'
    )


def _render_oriental_compass_svg(clock_hour: int, compass_idx: int) -> str:
    """Render a crisp 12-hour + 8-compass golden ring with solid clock hand & vermilion compass star."""
    h_rad = math.radians((int(clock_hour) % 12) * 30.0 - 90.0)
    hx = 100 + 58 * math.cos(h_rad)
    hy = 100 + 58 * math.sin(h_rad)
    c_rad = math.radians((int(compass_idx) % 8) * 45.0 - 90.0)
    cx = 100 + 78 * math.cos(c_rad)
    cy = 100 + 78 * math.sin(c_rad)

    ticks: list[str] = []
    for h in range(1, 13):
        r = math.radians((h % 12) * 30.0 - 90.0)
        tx = 100 + 46 * math.cos(r)
        ty = 100 + 46 * math.sin(r) + 4
        ticks.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="middle" fill="#f4dca0" font-size="10.5" font-weight="700">{h}</text>')

    dirs = ["北", "东北", "东", "东南", "南", "西南", "西", "西北"]
    for i, lb in enumerate(dirs):
        r = math.radians(i * 45.0 - 90.0)
        dx = 100 + 88 * math.cos(r)
        dy = 100 + 88 * math.sin(r) + 4
        ticks.append(f'<text x="{dx:.1f}" y="{dy:.1f}" text-anchor="middle" fill="#d9c496" font-size="10" font-weight="700">{lb}</text>')

    return (
        '<svg class="gs-dial-svg" width="192" height="192" viewBox="0 0 200 200" aria-hidden="true">'
        '<circle cx="100" cy="100" r="94" fill="rgba(10,14,24,0.52)" stroke="#f5cf7b" stroke-width="2"/>'
        '<circle cx="100" cy="100" r="64" fill="none" stroke="rgba(245,207,123,0.45)" stroke-width="1.2" stroke-dasharray="4 3"/>'
        f'{ "".join(ticks) }'
        f'<line x1="100" y1="100" x2="{hx:.1f}" y2="{hy:.1f}" stroke="#ffe084" stroke-width="3.6" stroke-linecap="round"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="#e84545" stroke="#ffe8b0" stroke-width="1.8"/>'
        f'<text x="{cx:.1f}" y="{cy + 3.5:.1f}" text-anchor="middle" fill="#fff7de" font-size="10" font-weight="800">★</text>'
        '<circle cx="100" cy="100" r="5" fill="#ffe084"/>'
        '</svg>'
    )


def render_grand_synthesis_hero_html(payload: dict[str, Any], src_uri: str | None) -> str:
    """Render the HD architectural photo with a crisp, zero-ambiguity SVG survey overlay."""
    if not src_uri:
        return '<div class="photo-missing">未找到实景原图</div>'
    subtype = str(payload.get("subtype", ""))
    ov = dict(payload.get("survey_overlay") or {})
    svg_lines: list[str] = []
    pins: list[str] = []

    axis_x = float(ov.get("axis_x", 0.50))
    ax_svg = axis_x * 1000.0
    svg_lines.append(
        f'<line x1="{ax_svg:.1f}" y1="25" x2="{ax_svg:.1f}" y2="975" stroke="rgba(255,222,138,0.85)" stroke-width="3" stroke-dasharray="14 10"/>'
    )
    bpt = ov.get("break_pt_norm")
    if isinstance(bpt, (list, tuple)) and len(bpt) >= 2:
        bx, by = float(bpt[0]) * 100.0, float(bpt[1]) * 100.0
        pins.append(
            f'<div class="gs-pin gs-pin-break" style="left:{bx:.2f}%;top:{by:.2f}%;" title="对称破缺取景圈">'
            '<span class="gs-break-ring"></span></div>'
        )

    if subtype in ("greek_polybius", "periodic_morse"):
        for t in (333.3, 666.7):
            svg_lines.append(f'<line x1="{t:.1f}" y1="0" x2="{t:.1f}" y2="1000" stroke="rgba(255,255,255,0.28)" stroke-width="1.8" stroke-dasharray="8 8"/>')
            svg_lines.append(f'<line x1="0" y1="{t:.1f}" x2="1000" y2="{t:.1f}" stroke="rgba(255,255,255,0.28)" stroke-width="1.8" stroke-dasharray="8 8"/>')
        vp = ov.get("vp_norm")
        if isinstance(vp, (list, tuple)) and len(vp) >= 2:
            vx, vy = float(vp[0]), float(vp[1])
            for cx, cy in ((0, 0), (1000, 0), (0, 1000), (1000, 1000)):
                svg_lines.append(
                    f'<line x1="{cx}" y1="{cy}" x2="{vx * 1000:.1f}" y2="{vy * 1000:.1f}" stroke="rgba(255,214,107,0.34)" stroke-width="2" stroke-dasharray="10 10"/>'
                )
            pins.append(
                f'<div class="gs-pin gs-pin-vp" style="left:{vx * 100:.2f}%;top:{vy * 100:.2f}%;" title="透视消失点准星">✦</div>'
            )

    if subtype == "greek_polybius":
        rows = max(2, min(5, int(ov.get("grid_rows", 3))))
        cols = max(2, min(5, int(ov.get("grid_cols", 4))))
        x0, y0, x1, y1 = [float(v) * 1000.0 for v in (ov.get("bbox_norm") or [0.18, 0.20, 0.82, 0.80])]
        svg_lines.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" fill="rgba(248,208,108,0.08)" stroke="#ffd773" stroke-width="4"/>'
        )
        for r in range(1, rows):
            yy = y0 + (y1 - y0) * r / rows
            svg_lines.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x1:.1f}" y2="{yy:.1f}" stroke="#ffd773" stroke-width="2.6"/>')
        for c in range(1, cols):
            xx = x0 + (x1 - x0) * c / cols
            svg_lines.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}" stroke="#ffd773" stroke-width="2.6"/>')

    if subtype in ("periodic_morse", "oriental_bagua"):
        rows = max(2, min(5, int(ov.get("grid_rows", 3))))
        x0, y0, x1, y1 = [float(v) * 1000.0 for v in (ov.get("bbox_norm") or [0.18, 0.20, 0.82, 0.80])]
        rail_x = max(55.0, min(140.0, x0 * 0.55))
        svg_lines.append(f'<line x1="{rail_x:.1f}" y1="{y0:.1f}" x2="{rail_x:.1f}" y2="{y1:.1f}" stroke="#ffd773" stroke-width="4"/>')
        for r in range(rows):
            yy = y0 + (y1 - y0) * (r + 0.5) / rows
            svg_lines.append(f'<line x1="{rail_x:.1f}" y1="{yy:.1f}" x2="{rail_x + 48:.1f}" y2="{yy:.1f}" stroke="#ffd773" stroke-width="4"/>')
            svg_lines.append(f'<circle cx="{rail_x + 56:.1f}" cy="{yy:.1f}" r="9" fill="#ffd773"/>')

    if subtype == "periodic_morse":
        for pt in (ov.get("depth_markers_norm") or []):
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                dx, dy = float(pt[0]) * 100.0, float(pt[1]) * 100.0
                pins.append(
                    f'<div class="gs-pin gs-pin-depth" style="left:{dx:.2f}%;top:{dy:.2f}%;" title="景深分层标点">◆</div>'
                )

    if subtype in ("alchemy_pigpen", "oriental_bagua"):
        for seg in (ov.get("skeleton_segments_norm") or []):
            if isinstance(seg, (list, tuple)) and len(seg) >= 4:
                sx1, sy1, sx2, sy2 = [float(v) * 1000.0 for v in seg[:4]]
                svg_lines.append(
                    f'<line x1="{sx1:.1f}" y1="{sy1:.1f}" x2="{sx2:.1f}" y2="{sy2:.1f}" stroke="rgba(94,234,212,0.72)" stroke-width="3.5" stroke-linecap="round"/>'
                )
        gch = str(ov.get("glyph_char", ""))
        if gch:
            pins.append(
                f'<div class="gs-corner-emblem" title="建筑骨架象形印章"><span class="gs-emblem-label">象形骨架</span><span class="gs-emblem-char">{_esc(gch)}</span></div>'
            )

    if subtype == "alchemy_pigpen":
        ang = float(ov.get("dominant_angle_deg", 22.5))
        pins.append(f'<div class="gs-center-dial">{_render_astrolabe_dial_svg(ang)}</div>')
    elif subtype == "oriental_bagua":
        hr = int(ov.get("clock_hour", 12))
        cidx = int(ov.get("compass_idx", 0))
        pins.append(f'<div class="gs-center-dial">{_render_oriental_compass_svg(hr, cidx)}</div>')

    return (
        '<div class="gs-survey-wrap" data-gs-survey-wrap>'
        '<div class="gs-survey-stage">'
        f'<img src="{src_uri}" alt="实景建筑勘测图" class="scene-photo gs-survey-photo" />'
        '<div class="gs-survey-layer" data-gs-survey-layer>'
        f'<svg class="gs-survey-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">{ "".join(svg_lines) }</svg>'
        f'{ "".join(pins) }'
        '</div>'
        '</div>'
        '<div class="gs-survey-bar">'
        '<span class="gs-survey-note">✦ 金色测绘叠加层由实景几何提取生成（无数字剧透，人眼直读零误差）</span>'
        '<button type="button" class="mini-btn active" data-gs-survey-toggle>隐藏测绘线框</button>'
        '</div>'
        '</div>'
    )
