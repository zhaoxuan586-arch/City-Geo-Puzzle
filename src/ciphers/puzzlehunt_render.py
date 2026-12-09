"""Zero-CDN HTML & inline SVG renderers for PuzzleCat-style Puzzle Hunt mechanics.

Strictly avoids any `http://` or `https://` URLs and never leaks plaintext answers
or solver solutions into the rendered DOM.
"""
from __future__ import annotations

import html
import json
from typing import Any


def _esc(val: Any) -> str:
    return html.escape(str(val))


_STAR_REGION_COLORS: tuple[tuple[str, str], ...] = (
    ("rgba(245, 200, 95, 0.22)", "#f6cf73"),   # Gold
    ("rgba(88, 224, 255, 0.20)", "#58e8ff"),   # Cyan
    ("rgba(130, 238, 155, 0.20)", "#7ee898"),  # Emerald
    ("rgba(218, 140, 255, 0.20)", "#d896ff"),  # Violet
    ("rgba(255, 138, 130, 0.22)", "#ff8e86"),  # Coral
)


def render_puzzlehunt_hero_html(payload: dict[str, Any], src_uri: str | None) -> str:
    """Render the architectural photo with a clean, zero-ambiguity Puzzle Hunt survey overlay."""
    if not src_uri:
        return '<div class="photo-missing">未找到实景原图</div>'

    subtype = str(payload.get("subtype", ""))
    svg_elems: list[str] = []
    pins_html: list[str] = []

    if subtype == "arch_isis":
        pins = list(payload.get("pins") or [])
        # Connect pins left-to-right with a subtle golden architectural elevation line
        if len(pins) >= 2:
            pts = " ".join(f"{float(p['x']) * 1000:.1f},{float(p['y']) * 1000:.1f}" for p in pins)
            svg_elems.append(
                f'<polyline points="{pts}" fill="none" stroke="rgba(255,215,115,0.58)" stroke-width="3" stroke-dasharray="12 8"/>'
            )
        for p in pins:
            px = float(p.get("x", 0.5)) * 100.0
            py = float(p.get("y", 0.5)) * 100.0
            dots_n = max(1, min(4, int(p.get("bay_dots", 1))))
            dots_str = "●" * dots_n
            pins_html.append(
                f'<div class="ph-isis-pin" style="left:{px:.2f}%;top:{py:.2f}%;">'
                f'<div class="ph-isis-badge">'
                f'<span class="ph-isis-emblem">{_esc(p.get("emblem", "✦"))}</span>'
                f'<span class="ph-isis-name">{_esc(p.get("emblem_name", ""))}</span>'
                '</div>'
                f'<div class="ph-isis-dots" title="建筑分段索引点数：{dots_n}">{dots_str}</div>'
                '</div>'
            )
        note = "✦ 观察建筑立面从左至右的 4 枚鎏金徽记（决定排序）及每枚徽记下方的金色圆点数（决定取第几字）"
    elif subtype == "facade_star_battle":
        bbox = list(payload.get("bbox_norm") or [0.18, 0.18, 0.82, 0.82])
        x0, y0, x1, y1 = [float(v) * 1000.0 for v in bbox[:4]]
        regions = list(payload.get("regions") or [])
        cw = (x1 - x0) / 5.0
        ch = (y1 - y0) / 5.0
        for r in range(5):
            for c in range(5):
                reg = int(regions[r][c]) % len(_STAR_REGION_COLORS)
                fill, _ = _STAR_REGION_COLORS[reg]
                svg_elems.append(
                    f'<rect x="{x0 + c * cw:.1f}" y="{y0 + r * ch:.1f}" width="{cw:.1f}" height="{ch:.1f}" '
                    f'fill="{fill}" stroke="rgba(255,255,255,0.22)" stroke-width="1.5"/>'
                )
        # Thick golden borders between distinct regions
        for r in range(5):
            for c in range(5):
                rx = x0 + c * cw
                ry = y0 + r * ch
                if c + 1 < 5 and regions[r][c] != regions[r][c + 1]:
                    svg_elems.append(f'<line x1="{rx + cw:.1f}" y1="{ry:.1f}" x2="{rx + cw:.1f}" y2="{ry + ch:.1f}" stroke="#ffd773" stroke-width="4.5"/>')
                if r + 1 < 5 and regions[r][c] != regions[r + 1][c]:
                    svg_elems.append(f'<line x1="{rx:.1f}" y1="{ry + ch:.1f}" x2="{rx + cw:.1f}" y2="{ry + ch:.1f}" stroke="#ffd773" stroke-width="4.5"/>')
        svg_elems.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" fill="none" stroke="#ffd773" stroke-width="5"/>'
        )
        note = "✦ 实景立面 5×5 窗格分区蓝图（对应下方星战日谜盘面，可自由切换显示/隐藏）"
    else:  # facade_nonogram
        bbox = list(payload.get("bbox_norm") or [0.18, 0.18, 0.82, 0.82])
        x0, y0, x1, y1 = [float(v) * 1000.0 for v in bbox[:4]]
        cw = (x1 - x0) / 5.0
        ch = (y1 - y0) / 5.0
        svg_elems.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" '
            'fill="rgba(12,18,32,0.28)" stroke="#ffd773" stroke-width="4.5"/>'
        )
        for i in range(1, 5):
            svg_elems.append(f'<line x1="{x0 + i * cw:.1f}" y1="{y0:.1f}" x2="{x0 + i * cw:.1f}" y2="{y1:.1f}" stroke="rgba(255,215,115,0.65)" stroke-width="2.2"/>')
            svg_elems.append(f'<line x1="{x0:.1f}" y1="{y0 + i * ch:.1f}" x2="{x1:.1f}" y2="{y0 + i * ch:.1f}" stroke="rgba(255,215,115,0.65)" stroke-width="2.2"/>')
        note = "✦ 实景建筑 5×5 夜窗测绘框（对应下方数织亮窗工作台）"

    return (
        '<div class="gs-survey-wrap" data-gs-survey-wrap>'
        '<div class="gs-survey-stage">'
        f'<img src="{src_uri}" alt="实景建筑勘测图" class="scene-photo gs-survey-photo" />'
        '<div class="gs-survey-layer" data-gs-survey-layer>'
        f'<svg class="gs-survey-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">{"".join(svg_elems)}</svg>'
        f'{"".join(pins_html)}'
        '</div>'
        '</div>'
        '<div class="gs-survey-bar">'
        f'<span class="gs-survey-note">{note}</span>'
        '<button type="button" class="mini-btn active" data-gs-survey-toggle>隐藏测绘线框</button>'
        '</div>'
        '</div>'
    )


def render_puzzlehunt_html(payload: dict[str, Any], *, widget_prefix: str = "ph1") -> str:
    """Render the interactive Puzzle Hunt workbench (ISIS / Star Battle / Nonogram)."""
    subtype = str(payload.get("subtype", ""))
    wid = _esc(widget_prefix)

    if subtype == "arch_isis":
        clues = list(payload.get("clues") or [])
        pins = list(payload.get("pins") or [])

        pin_strip = "".join(
            '<div class="ph-isis-slot-card">'
            f'<div class="ph-isis-slot-idx">左 #{int(p["slot"])}</div>'
            f'<div class="ph-isis-slot-emb">{_esc(p["emblem"])} {_esc(p["emblem_name"])}</div>'
            f'<div class="ph-isis-slot-dots">{"●" * int(p["bay_dots"])} <span>(取第 {int(p["bay_dots"])} 字)</span></div>'
            '</div>'
            for p in pins
        )

        clue_rows = []
        for idx, c in enumerate(clues):
            cid = _esc(c.get("clue_id", f"C{idx+1}"))
            letter = _esc(c.get("letter", chr(65 + idx)))
            clue_rows.append(
                f'<div class="ph-isis-row" data-isis-row="{cid}">'
                '<div class="ph-isis-row-head">'
                f'<span class="ph-isis-tag">线索 {letter}</span>'
                '<div class="ph-isis-sort-btns">'
                '<button type="button" class="mini-btn" data-isis-up title="上移排序">↑</button>'
                '<button type="button" class="mini-btn" data-isis-down title="下移排序">↓</button>'
                '</div>'
                '</div>'
                f'<div class="ph-isis-clue-text">{_esc(c.get("clue", ""))}</div>'
                '<div class="ph-isis-input-bar">'
                f'<input type="text" maxlength="6" class="ph-isis-word-input" data-isis-word="{cid}" '
                'placeholder="填入四字成语草稿..." autocomplete="off" />'
                '<span class="ph-isis-pick-badge" data-isis-pick>—</span>'
                '</div>'
                '</div>'
            )

        dots_json = _esc(json.dumps([int(p["bay_dots"]) for p in pins]))
        return (
            f'<div class="cipher-block ph-isis-bench" data-ph-isis-widget="{wid}" data-isis-dots="{dots_json}">'
            '<div class="cipher-label">ISIS 四步提取工作台（填出成语 → 用 ↑↓ 按照片徽记从左到右排好序 → 自动按对应圆点数提取！）</div>'
            f'<div class="ph-isis-slot-strip">{pin_strip}</div>'
            f'<div class="ph-isis-list" data-isis-list="{wid}">{"".join(clue_rows)}</div>'
            '<div class="grid-toolbar">'
            f'<span class="trail-display">按当前排序自动提取结果：<strong data-isis-result="{wid}">（填好成语并排好序后实时呈现）</strong></span>'
            f'<button type="button" class="mini-btn" data-isis-clear="{wid}">清空草稿</button>'
            '</div>'
            '</div>'
        )

    if subtype == "facade_star_battle":
        regions = list(payload.get("regions") or [])
        chars = list(payload.get("chars") or [])
        cells_html = []
        for r in range(5):
            for c in range(5):
                reg = int(regions[r][c])
                ch = _esc(chars[r][c])
                fill, accent = _STAR_REGION_COLORS[reg % len(_STAR_REGION_COLORS)]
                # Region borders
                b_top = "2.5px solid #ffd773" if (r == 0 or regions[r - 1][c] != reg) else "1px solid rgba(255,255,255,0.14)"
                b_bot = "2.5px solid #ffd773" if (r == 4 or regions[r + 1][c] != reg) else "1px solid rgba(255,255,255,0.14)"
                b_lft = "2.5px solid #ffd773" if (c == 0 or regions[r][c - 1] != reg) else "1px solid rgba(255,255,255,0.14)"
                b_rgt = "2.5px solid #ffd773" if (c == 4 or regions[r][c + 1] != reg) else "1px solid rgba(255,255,255,0.14)"
                style = (
                    f"background:{fill};border-top:{b_top};border-bottom:{b_bot};"
                    f"border-left:{b_lft};border-right:{b_rgt};--sb-accent:{accent};"
                )
                cells_html.append(
                    f'<button type="button" class="ph-sb-cell" data-sb-r="{r}" data-sb-c="{c}" '
                    f'data-sb-reg="{reg}" data-sb-ch="{ch}" data-sb-state="0" style="{style}">'
                    f'<span class="ph-sb-ch">{ch}</span>'
                    '<span class="ph-sb-mark" aria-hidden="true"></span>'
                    '</button>'
                )
        reg_json = _esc(json.dumps(regions))
        return (
            f'<div class="cipher-block ph-sb-bench" data-ph-sb-widget="{wid}" data-sb-regions="{reg_json}">'
            '<div class="cipher-label">5×5 实景立面星战工作台（点击切换：空白 → ★ 星灯 → ✕ 排除；每行/每列/每色区恰 1 星且互不相邻）</div>'
            '<div class="ph-sb-stage">'
            f'<div class="ph-sb-grid" data-sb-grid="{wid}">{"".join(cells_html)}</div>'
            '</div>'
            f'<div class="ph-sb-status" data-sb-status="{wid}">已点亮星灯：0 / 5 · 等待推演</div>'
            '<div class="grid-toolbar">'
            f'<span class="trail-display">顶层→底层星灯连读：<strong data-sb-readout="{wid}">_ _ _ _ _</strong></span>'
            f'<button type="button" class="mini-btn" data-sb-clear="{wid}">重置盘面</button>'
            '</div>'
            '</div>'
        )

    if subtype == "facade_nonogram":
        row_clues = list(payload.get("row_clues") or [])
        col_clues = list(payload.get("col_clues") or [])
        synthesis_clue = _esc(payload.get("synthesis_clue", ""))

        # Top header row: corner + 5 column clue cells
        col_headers = ['<div class="ph-nono-corner">5×5</div>']
        for c_idx, cc in enumerate(col_clues):
            nums = "".join(f"<span>{int(n)}</span>" for n in cc)
            col_headers.append(f'<div class="ph-nono-col-clue" data-nono-col-clue="{c_idx}">{nums}</div>')

        grid_rows = []
        for r_idx, rc in enumerate(row_clues):
            r_nums = " ".join(str(int(n)) for n in rc)
            row_cells = [f'<div class="ph-nono-row-clue" data-nono-row-clue="{r_idx}">{r_nums}</div>']
            for c_idx in range(5):
                row_cells.append(
                    f'<button type="button" class="ph-nono-cell" data-nono-r="{r_idx}" '
                    f'data-nono-c="{c_idx}" data-nono-state="0" aria-label="第{r_idx+1}行第{c_idx+1}列"></button>'
                )
            grid_rows.append("".join(row_cells))

        cfg_json = _esc(json.dumps({"row_clues": row_clues, "col_clues": col_clues}))
        return (
            f'<div class="cipher-block ph-nono-bench" data-ph-nono-widget="{wid}" data-nono-cfg="{cfg_json}">'
            '<div class="cipher-label">5×5 实景灯火数织工作台（点击切换：■ 亮窗 → ✕ 暗窗 → 空白；行列数字全绿即显影像素古字）</div>'
            '<div class="ph-nono-stage">'
            f'<div class="ph-nono-grid">{"".join(col_headers)}{"".join(grid_rows)}</div>'
            '</div>'
            f'<div class="ph-nono-synth-bar">✨ 二段诗意合字线索：<strong>{synthesis_clue}</strong></div>'
            '<div class="grid-toolbar">'
            f'<span class="trail-display" data-nono-status="{wid}">已满足行列：0 / 10</span>'
            f'<button type="button" class="mini-btn" data-nono-clear="{wid}">清空窗灯</button>'
            '</div>'
            '</div>'
        )

    return f"<pre class='cipher-fallback'>{_esc(json.dumps(payload, ensure_ascii=False, indent=2))}</pre>"
