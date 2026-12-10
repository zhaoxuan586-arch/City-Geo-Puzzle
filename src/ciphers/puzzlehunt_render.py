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


def render_puzzlehunt_hero_html(
    payload: dict[str, Any],
    src_uri: str | None,
    *,
    coop_role: str | None = None,
) -> str:
    """Render the architectural photo with a clean, zero-ambiguity Puzzle Hunt survey overlay."""
    subtype = str(payload.get("subtype", ""))
    if subtype == "asymmetric_coop" and coop_role == "b":
        return (
            '<div class="ph-coop-role-b-banner">'
            '<div class="ph-coop-banner-kicker">🔒 档案员 B 信息隔离视角 · 不含实景照片与文字盘面</div>'
            '<div class="ph-coop-banner-desc">请听取队友<strong>观测员 A</strong>口头报出的两处金色菱形地标坐标（如 R1C2），'
            '在下方三张测绘蓝图中锁定唯一匹配的真蓝图，再从「起」到「终」沿唯一通道口头导航，并报出途中 4 处星标中继点坐标！</div>'
            '</div>'
        )

    if not src_uri:
        return '<div class="photo-missing">未找到实景原图</div>'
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
    elif subtype == "arch_logic_zebra":
        wpins = list(payload.get("window_pins") or [])
        if len(wpins) >= 2:
            pts = " ".join(f"{float(p['x_pct']) * 10:.1f},{float(p['y_pct']) * 10:.1f}" for p in wpins)
            svg_elems.append(
                f'<polyline points="{pts}" fill="none" stroke="rgba(255,215,115,0.58)" stroke-width="3" stroke-dasharray="12 8"/>'
            )
        for p in wpins:
            px = float(p.get("x_pct", 50.0))
            py = float(p.get("y_pct", 50.0))
            pins_html.append(
                f'<div class="ph-isis-pin" style="left:{px:.2f}%;top:{py:.2f}%;">'
                '<div class="ph-isis-badge">'
                f'<span class="ph-isis-emblem">⊞</span>'
                f'<span class="ph-isis-name">{_esc(p.get("label", ""))}</span>'
                '</div>'
                '</div>'
            )
        note = "✦ 实景建筑四窗测绘门牌（从左至右 ①→②→③→④，配合下方 4×4 逻辑阵锁定对应人物）"
    elif subtype == "facade_slitherlink":
        x0, y0, x1, y1 = 180.0, 180.0, 820.0, 820.0
        cw, ch = (x1 - x0) / 4.0, (y1 - y0) / 4.0
        svg_elems.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" '
            'fill="rgba(10,14,24,0.28)" stroke="rgba(255,215,115,0.45)" stroke-width="2" stroke-dasharray="10 8"/>'
        )
        for r in range(5):
            for c in range(5):
                svg_elems.append(
                    f'<circle cx="{x0 + c * cw:.1f}" cy="{y0 + r * ch:.1f}" r="6.5" fill="#ffd773"/>'
                )
        note = "✦ 实景立面 4×4 建筑点阵蓝图（对应下方数回 Slitherlink 唯一闭合回路工作台）"
    elif subtype == "hanzi_dropquote":
        xs = [180.0, 340.0, 500.0, 660.0, 820.0]
        for idx, xv in enumerate(xs):
            svg_elems.append(
                f'<line x1="{xv:.1f}" y1="120" x2="{xv:.1f}" y2="880" stroke="rgba(255,215,115,0.72)" stroke-width="3.5" stroke-dasharray="14 8"/>'
            )
            pins_html.append(
                f'<div class="ph-isis-pin" style="left:{xv / 10.0:.1f}%;top:14%;">'
                f'<div class="ph-isis-badge"><span class="ph-isis-emblem">柱</span><span class="ph-isis-name">第 {idx + 1} 列</span></div>'
                '</div>'
            )
        note = "✦ 实景建筑五立柱测绘垂线（每列悬挂汉字只能落入正下方同一列诗格）"
    elif subtype == "photo_aha_rebus":
        frames = list(payload.get("frames") or [])
        for f in frames:
            px = float(f.get("x_pct", 50.0))
            py = float(f.get("y_pct", 50.0))
            fx, fy = px * 10.0, py * 10.0
            svg_elems.append(
                f'<rect x="{fx - 70:.1f}" y="{fy - 55:.1f}" width="140" height="110" rx="12" '
                'fill="rgba(12,14,22,0.34)" stroke="#ffd773" stroke-width="3.5"/>'
            )
            pins_html.append(
                f'<div class="ph-isis-pin" style="left:{px:.2f}%;top:{py:.2f}%;">'
                f'<div class="ph-isis-badge"><span class="ph-isis-emblem">✦</span><span class="ph-isis-name">取景框 {_esc(f.get("frame", ""))}</span></div>'
                '</div>'
            )
        note = "✦ 实景照片 A/B/C/D 四处取景框（对应下方四张中文视觉离合会意字谜卡）"
    elif subtype == "asymmetric_coop":
        role_a = payload.get("role_a") or {}
        bbox = list(role_a.get("bbox_norm") or [0.16, 0.16, 0.84, 0.84])
        x0, y0, x1, y1 = [float(v) * 1000.0 for v in bbox[:4]]
        cw = (x1 - x0) / 5.0
        ch = (y1 - y0) / 5.0
        svg_elems.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" '
            'fill="rgba(10,16,28,0.28)" stroke="#ffd773" stroke-width="4.5"/>'
        )
        for i in range(1, 5):
            svg_elems.append(f'<line x1="{x0 + i * cw:.1f}" y1="{y0:.1f}" x2="{x0 + i * cw:.1f}" y2="{y1:.1f}" stroke="rgba(255,215,115,0.45)" stroke-width="2"/>')
            svg_elems.append(f'<line x1="{x0:.1f}" y1="{y0 + i * ch:.1f}" x2="{x1:.1f}" y2="{y0 + i * ch:.1f}" stroke="rgba(255,215,115,0.45)" stroke-width="2"/>')
        landmarks = list(role_a.get("landmarks") or [])
        for r, c in landmarks:
            cx = x0 + (int(c) + 0.5) * cw
            cy = y0 + (int(r) + 0.5) * ch
            svg_elems.append(
                f'<polygon points="{cx:.1f},{cy - 26:.1f} {cx + 26:.1f},{cy:.1f} {cx:.1f},{cy + 26:.1f} {cx - 26:.1f},{cy:.1f}" '
                'fill="rgba(255,215,115,0.88)" stroke="#0b111c" stroke-width="3"/>'
            )
            pins_html.append(
                f'<div class="ph-isis-pin" style="left:{cx / 10.0:.2f}%;top:{cy / 10.0:.2f}%;">'
                f'<div class="ph-isis-badge"><span class="ph-isis-emblem">◆</span><span class="ph-isis-name">R{int(r)+1}C{int(c)+1}</span></div>'
                '</div>'
            )
        note = "✦ 观测员 A 实景勘测图：请向队友档案员 B 口头报出图中两处金色菱形地标坐标（切勿让 B 看到你的汉字盘面！）"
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

    is_combined_coop = subtype == "asymmetric_coop" and coop_role is None
    hero_attr = ' data-ph-coop-hero-a' if is_combined_coop else ""
    role_b_banner_hidden = (
        '<div class="ph-coop-role-b-banner" data-ph-coop-hero-b hidden>'
        '<div class="ph-coop-banner-kicker">🔒 档案员 B 视角（已隐藏实景照片与文字盘面）</div>'
        '<div class="ph-coop-banner-desc">请听取队友<strong>观测员 A</strong>口头报出的两处金色菱形地标坐标（如 R1C2），'
        '在下方三张测绘蓝图中锁定唯一匹配的真蓝图，再从「起」到「终」沿唯一通道口头导航，并报出途中 4 处星标中继点坐标！</div>'
        '</div>'
        if is_combined_coop
        else ""
    )
    return (
        f'<div class="gs-survey-wrap" data-gs-survey-wrap{hero_attr}>'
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
        f'{role_b_banner_hidden}'
    )


def render_puzzlehunt_html(
    payload: dict[str, Any],
    *,
    widget_prefix: str = "ph1",
    coop_role: str | None = None,
) -> str:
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

    if subtype == "arch_logic_zebra":
        win_labels = list(payload.get("window_labels") or [])
        people = list(payload.get("people") or [])
        artifacts = list(payload.get("artifacts") or [])
        clues = list(payload.get("clues") or [])

        clues_li = "".join(f'<li>{_esc(c)}</li>' for c in clues)
        head_ths = "".join(f'<th>{_esc(wl)}</th>' for wl in win_labels)

        people_rows = []
        for p_idx, p in enumerate(people):
            cells = "".join(
                f'<td><button type="button" class="ph-zebra-cell" data-z-tbl="p" data-z-r="{p_idx}" data-z-c="{w}" data-z-ch="{_esc(p["char"])}" data-z-state="0"></button></td>'
                for w in range(4)
            )
            people_rows.append(
                f'<tr><th>{_esc(p["name"])} <span class="ph-zebra-ch">「{_esc(p["char"])}」</span></th>{cells}</tr>'
            )

        art_rows = []
        for a_idx, art in enumerate(artifacts):
            cells = "".join(
                f'<td><button type="button" class="ph-zebra-cell" data-z-tbl="a" data-z-r="{a_idx}" data-z-c="{w}" data-z-state="0"></button></td>'
                for w in range(4)
            )
            art_rows.append(f'<tr><th>{_esc(art)}</th>{cells}</tr>')

        return (
            f'<div class="cipher-block ph-zebra-bench" data-ph-zebra-widget="{wid}">'
            '<div class="cipher-label">4×4 爱因斯坦逻辑阵工作台（点击格子切换：空白 → ✓ 确认 → ✕ 排除；按 ①→④ 窗序自动提取藏字）</div>'
            f'<ol class="ph-zebra-clues">{clues_li}</ol>'
            '<div class="ph-zebra-grids">'
            '<div class="table-scroll">'
            '<div class="ph-zebra-subcap">表一：人物 × 窗位（锁定每人所在拱窗）</div>'
            f'<table class="cipher-table ph-zebra-table"><thead><tr><th>人物（藏字）</th>{head_ths}</tr></thead><tbody>{"".join(people_rows)}</tbody></table>'
            '</div>'
            '<div class="table-scroll">'
            '<div class="ph-zebra-subcap">表二：器物 × 窗位（辅助推理草稿表）</div>'
            f'<table class="cipher-table ph-zebra-table"><thead><tr><th>建筑器物</th>{head_ths}</tr></thead><tbody>{"".join(art_rows)}</tbody></table>'
            '</div>'
            '</div>'
            '<div class="grid-toolbar">'
            f'<span class="trail-display">按 ①→②→③→④ 窗序实时提取：<strong data-zebra-readout="{wid}">_ _ _ _</strong></span>'
            f'<button type="button" class="mini-btn" data-zebra-clear="{wid}">重置逻辑表</button>'
            '</div>'
            '</div>'
        )

    if subtype == "facade_slitherlink":
        clues = list(payload.get("clues") or [])
        chars = list(payload.get("chars") or [])
        # Build a 9x9 CSS grid: even-even = dot, even-odd = H edge, odd-even = V edge, odd-odd = cell
        grid_elems: list[str] = []
        for gr in range(9):
            for gc in range(9):
                if gr % 2 == 0 and gc % 2 == 0:
                    grid_elems.append('<div class="ph-sl-dot"></div>')
                elif gr % 2 == 0 and gc % 2 == 1:
                    hr, hc = gr // 2, gc // 2
                    grid_elems.append(
                        f'<button type="button" class="ph-sl-edge ph-sl-h" data-sl-h="{hr},{hc}" data-sl-state="0" aria-label="水平边{hr}-{hc}"></button>'
                    )
                elif gr % 2 == 1 and gc % 2 == 0:
                    vr, vc = gr // 2, gc // 2
                    grid_elems.append(
                        f'<button type="button" class="ph-sl-edge ph-sl-v" data-sl-v="{vr},{vc}" data-sl-state="0" aria-label="垂直边{vr}-{vc}"></button>'
                    )
                else:
                    r, c = gr // 2, gc // 2
                    cl = clues[r][c]
                    cl_html = f'<span class="ph-sl-num">{int(cl)}</span>' if cl is not None else '<span class="ph-sl-num is-blank"></span>'
                    ch = _esc(chars[r][c])
                    grid_elems.append(
                        f'<div class="ph-sl-cell" data-sl-cell="{r},{c}" data-sl-ch="{ch}">{cl_html}<span class="ph-sl-ch">{ch}</span></div>'
                    )
        cfg_json = _esc(json.dumps({"clues": clues}))
        return (
            f'<div class="cipher-block ph-sl-bench" data-ph-slither-widget="{wid}" data-sl-cfg="{cfg_json}">'
            '<div class="cipher-label">4×4 实景数回（Slitherlink）工作台（点击虚线边切换：金线 → ✕ 排除 → 空白；围出唯一闭合回路读出圈内四字）</div>'
            '<div class="ph-sl-stage">'
            f'<div class="ph-sl-grid">{ "".join(grid_elems) }</div>'
            '</div>'
            f'<div class="ph-sb-status" data-sl-status="{wid}">尚未形成单一闭合回路 · 点击任意虚线边开始连线</div>'
            '<div class="grid-toolbar">'
            f'<span class="trail-display">回路内部汉字（闭合后高亮）：<strong data-sl-readout="{wid}">（等待回路闭合）</strong></span>'
            f'<button type="button" class="mini-btn" data-sl-clear="{wid}">清空连线</button>'
            '</div>'
            '</div>'
        )

    if subtype == "hanzi_dropquote":
        columns = list(payload.get("columns") or [])
        extract_slots = list(payload.get("extract_slots") or [])
        slot_rank = {(int(r), int(c)): idx + 1 for idx, (r, c) in enumerate(extract_slots)}
        circ_nums = ["①", "②", "③", "④"]

        col_htmls: list[str] = []
        for c_idx, col_chars in enumerate(columns):
            top_ch = _esc(col_chars[0])
            bot_ch = _esc(col_chars[1])
            b0 = f'<span class="ph-dq-rank">{circ_nums[slot_rank[(0, c_idx)] - 1]}</span>' if (0, c_idx) in slot_rank else ""
            b1 = f'<span class="ph-dq-rank">{circ_nums[slot_rank[(1, c_idx)] - 1]}</span>' if (1, c_idx) in slot_rank else ""
            cls0 = " is-extract" if (0, c_idx) in slot_rank else ""
            cls1 = " is-extract" if (1, c_idx) in slot_rank else ""
            col_htmls.append(
                f'<div class="ph-dq-col" data-dq-col="{c_idx}" data-dq-flipped="0" data-dq-a="{top_ch}" data-dq-b="{bot_ch}">'
                '<div class="ph-dq-lanterns">'
                f'<span class="ph-dq-tile">{top_ch}</span><span class="ph-dq-tile">{bot_ch}</span>'
                '</div>'
                '<div class="ph-dq-pillar-line"></div>'
                f'<button type="button" class="ph-dq-slot{cls0}" data-dq-row="0">{b0}<span class="ph-dq-val">{top_ch}</span></button>'
                f'<button type="button" class="ph-dq-slot{cls1}" data-dq-row="1">{b1}<span class="ph-dq-val">{bot_ch}</span></button>'
                '<button type="button" class="mini-btn ph-dq-swap-btn" data-dq-swap>上下对调 ⇅</button>'
                '</div>'
            )
        slots_json = _esc(json.dumps(extract_slots))
        return (
            f'<div class="cipher-block ph-dq-bench" data-ph-drop-widget="{wid}" data-dq-slots="{slots_json}">'
            '<div class="cipher-label">建筑立柱落字诗工作台（点击任意立柱「上下对调 ⇅」或直接点击诗格，还原五言名联并读取 ①②③④ 鎏金槽）</div>'
            f'<div class="ph-dq-board">{ "".join(col_htmls) }</div>'
            '<div class="grid-toolbar">'
            f'<span class="trail-display">鎏金槽 ①→④ 实时提取：<strong data-dq-readout="{wid}">_ _ _ _</strong></span>'
            f'<button type="button" class="mini-btn" data-dq-reset="{wid}">恢复初始打乱</button>'
            '</div>'
            '</div>'
        )

    if subtype == "photo_aha_rebus":
        frames = list(payload.get("frames") or [])
        cards: list[str] = []
        for idx, f in enumerate(frames):
            kind = str(f.get("svg_kind", "side_by_side"))
            if kind == "side_by_side":
                svg_inner = (
                    f'<text x="68" y="76" text-anchor="middle" font-size="44" font-weight="700" fill="#ffd773">{_esc(f.get("left", ""))}</text>'
                    '<line x1="110" y1="24" x2="110" y2="96" stroke="rgba(255,255,255,0.16)" stroke-dasharray="4 4"/>'
                    f'<text x="152" y="76" text-anchor="middle" font-size="44" font-weight="700" fill="#f8efd8">{_esc(f.get("right", ""))}</text>'
                )
            elif kind == "top_bottom":
                svg_inner = (
                    f'<text x="110" y="48" text-anchor="middle" font-size="36" font-weight="700" fill="#ffd773">{_esc(f.get("top", ""))}</text>'
                    '<line x1="46" y1="62" x2="174" y2="62" stroke="rgba(255,255,255,0.18)" stroke-dasharray="4 4"/>'
                    f'<text x="110" y="102" text-anchor="middle" font-size="36" font-weight="700" fill="#f8efd8">{_esc(f.get("bottom", ""))}</text>'
                )
            elif kind == "enclose":
                svg_inner = (
                    '<rect x="48" y="16" width="124" height="88" rx="12" fill="rgba(214,178,110,0.08)" stroke="#ffd773" stroke-width="2" stroke-dasharray="6 4"/>'
                    f'<text x="66" y="44" text-anchor="middle" font-size="24" font-weight="700" fill="#ffd773">{_esc(f.get("outer", ""))}</text>'
                    f'<text x="122" y="78" text-anchor="middle" font-size="38" font-weight="700" fill="#f8efd8">{_esc(f.get("inner", ""))}</text>'
                )
            elif kind == "minus_part":
                svg_inner = (
                    f'<text x="82" y="76" text-anchor="middle" font-size="46" font-weight="700" fill="#f8efd8">{_esc(f.get("base", ""))}</text>'
                    f'<rect x="120" y="42" width="76" height="32" rx="8" fill="rgba(248,113,113,0.18)" stroke="#f87171"/>'
                    f'<text x="158" y="63" text-anchor="middle" font-size="15" font-weight="700" fill="#fca5a5">− {_esc(f.get("sub", ""))}</text>'
                )
            else:  # triple_stream
                svg_inner = (
                    f'<text x="62" y="76" text-anchor="middle" font-size="42" font-weight="700" fill="#ffd773">{_esc(f.get("left", ""))}</text>'
                    f'<text x="110" y="76" text-anchor="middle" font-size="42" font-weight="700" fill="#f8efd8">{_esc(f.get("mid", ""))}</text>'
                    f'<text x="158" y="76" text-anchor="middle" font-size="42" font-weight="700" fill="#ffd773">{_esc(f.get("right", ""))}</text>'
                )
            cards.append(
                '<div class="ph-rebus-card">'
                f'<div class="ph-rebus-head">取景框 {_esc(f.get("frame", ""))}</div>'
                f'<svg class="ph-rebus-svg" viewBox="0 0 220 120" aria-hidden="true">{svg_inner}</svg>'
                f'<div class="ph-rebus-cap">{_esc(f.get("caption", ""))}</div>'
                f'<input type="text" maxlength="2" class="ph-rebus-input" data-rebus-in="{idx}" placeholder="猜一字" autocomplete="off" />'
                '</div>'
            )
        return (
            f'<div class="cipher-block ph-rebus-bench" data-ph-rebus-widget="{wid}">'
            '<div class="cipher-label">四框视觉离合会意工作台（观察每帧笔画/部首构型，填入单字草稿，A→D 自动连读四字成语）</div>'
            f'<div class="ph-rebus-grid">{ "".join(cards) }</div>'
            '<div class="grid-toolbar">'
            f'<span class="trail-display">A→B→C→D 连读草稿：<strong data-rebus-readout="{wid}">_ _ _ _</strong></span>'
            f'<button type="button" class="mini-btn" data-rebus-clear="{wid}">清空草稿</button>'
            '</div>'
            '</div>'
        )

    if subtype == "asymmetric_coop":
        role_mode = coop_role if coop_role in ("a", "b") else "both"
        role_a = payload.get("role_a") or {}
        role_b = payload.get("role_b") or {}

        role_a_html = ""
        if role_mode in ("a", "both"):
            lm_set = {(int(r), int(c)) for r, c in (role_a.get("landmarks") or [])}
            lm_labels = list(role_a.get("landmark_labels") or [])
            sr, sc = [int(v) for v in (role_a.get("start") or [0, 0])]
            gr, gc = [int(v) for v in (role_a.get("goal") or [4, 4])]
            chars = list(role_a.get("chars") or [])
            cells_a: list[str] = []
            for r in range(5):
                for c in range(5):
                    ch = _esc(chars[r][c]) if r < len(chars) and c < len(chars[r]) else ""
                    coord = f"R{r + 1}C{c + 1}"
                    badges: list[str] = []
                    extra_cls: list[str] = []
                    if (r, c) in lm_set:
                        badges.append('<span class="ph-coop-tag is-lm">◆</span>')
                        extra_cls.append("is-landmark")
                    if (r, c) == (sr, sc):
                        badges.append('<span class="ph-coop-tag is-start">起</span>')
                        extra_cls.append("is-start")
                    if (r, c) == (gr, gc):
                        badges.append('<span class="ph-coop-tag is-goal">终</span>')
                        extra_cls.append("is-goal")
                    cells_a.append(
                        f'<button type="button" class="ph-coop-a-cell {" ".join(extra_cls)}" '
                        f'data-coop-a-cell="{coord}" data-coop-a-ch="{ch}">'
                        f'<span class="ph-coop-coord">{coord}</span>'
                        f'<span class="ph-coop-tags">{"".join(badges)}</span>'
                        f'<span class="ph-coop-ch">{ch}</span>'
                        '<span class="ph-coop-order" data-coop-a-order></span>'
                        '</button>'
                    )
            lm_text = "、".join(_esc(lbl) for lbl in lm_labels)
            role_a_html = (
                '<div class="ph-coop-panel" data-coop-panel="a">'
                '<div class="ph-coop-role-head is-a">'
                '<span class="ph-coop-role-pill">👁️ 观测员 A 专属盘面</span>'
                f'<span class="ph-coop-role-meta">金色地标：<strong>{lm_text}</strong> · 起 R{sr+1}C{sc+1} → 终 R{gr+1}C{gc+1}</span>'
                '</div>'
                '<div class="ph-coop-tip">① 先把你的两处金色地标坐标报给<strong>档案员 B</strong>；② 按 B 口头报出的 4 个星标中继点坐标依次点击下方对应格，自动拼出四字密语！</div>'
                f'<div class="ph-coop-a-grid" data-coop-a-grid="{wid}">{"".join(cells_a)}</div>'
                '<div class="grid-toolbar">'
                f'<span class="trail-display">已点击中继点连读：<strong data-coop-a-readout="{wid}">_ _ _ _</strong></span>'
                f'<button type="button" class="mini-btn" data-coop-a-clear="{wid}">清空标记</button>'
                '</div>'
                '</div>'
            )

        role_b_html = ""
        if role_mode in ("b", "both"):
            blueprints = list(role_b.get("blueprints") or [])
            tab_btns: list[str] = []
            bp_panels: list[str] = []
            for bp_idx, bp in enumerate(blueprints):
                code = _esc(bp.get("code", f"蓝图 {bp_idx + 1}"))
                lm_lbls = "、".join(_esc(x) for x in (bp.get("landmark_labels") or []))
                active_cls = " active" if bp_idx == 0 else ""
                tab_btns.append(
                    f'<button type="button" class="ph-coop-bp-tab{active_cls}" data-coop-bp-tab="{bp_idx}">'
                    f'<strong>{code}</strong><span>地标 {lm_lbls}</span>'
                    '</button>'
                )
                h_walls = list(bp.get("h_walls") or [])
                v_walls = list(bp.get("v_walls") or [])
                lm_set_b = {(int(r), int(c)) for r, c in (bp.get("landmarks") or [])}
                relay_set_b = {(int(r), int(c)) for r, c in (bp.get("relay_cells") or [])}
                bsr, bsc = [int(v) for v in (bp.get("start") or [0, 0])]
                bgr, bgc = [int(v) for v in (bp.get("goal") or [4, 4])]

                cells_b: list[str] = []
                for r in range(5):
                    for c in range(5):
                        coord = f"R{r + 1}C{c + 1}"
                        w_top = "3px solid #ffd773" if (r == 0 or int(h_walls[r - 1][c]) == 1) else "1px dashed rgba(255,255,255,0.12)"
                        w_bot = "3px solid #ffd773" if (r == 4 or int(h_walls[r][c]) == 1) else "1px dashed rgba(255,255,255,0.12)"
                        w_lft = "3px solid #ffd773" if (c == 0 or int(v_walls[r][c - 1]) == 1) else "1px dashed rgba(255,255,255,0.12)"
                        w_rgt = "3px solid #ffd773" if (c == 4 or int(v_walls[r][c]) == 1) else "1px dashed rgba(255,255,255,0.12)"
                        style = f"border-top:{w_top};border-bottom:{w_bot};border-left:{w_lft};border-right:{w_rgt};"
                        marks: list[str] = []
                        cls_b: list[str] = []
                        if (r, c) == (bsr, bsc):
                            marks.append('<span class="ph-coop-tag is-start">起</span>')
                            cls_b.append("is-start")
                        if (r, c) == (bgr, bgc):
                            marks.append('<span class="ph-coop-tag is-goal">终</span>')
                            cls_b.append("is-goal")
                        if (r, c) in lm_set_b:
                            marks.append('<span class="ph-coop-tag is-lm">◆</span>')
                            cls_b.append("is-landmark")
                        is_relay = (r, c) in relay_set_b
                        if is_relay:
                            marks.append('<span class="ph-coop-tag is-relay">★</span>')
                            cls_b.append("is-relay")
                        cells_b.append(
                            f'<button type="button" class="ph-coop-b-cell {" ".join(cls_b)}" style="{style}" '
                            f'data-coop-b-cell="{coord}" data-coop-b-relay="{"1" if is_relay else "0"}">'
                            f'<span class="ph-coop-b-coord">{coord}</span>'
                            f'<span class="ph-coop-b-marks">{"".join(marks)}</span>'
                            '</button>'
                        )

                hidden_attr = "" if bp_idx == 0 else " hidden"
                bp_panels.append(
                    f'<div class="ph-coop-bp-panel" data-coop-bp-panel="{bp_idx}"{hidden_attr}>'
                    f'<div class="ph-coop-bp-meta">{code} · 校验地标：<strong>{lm_lbls}</strong> · 起点 R{bsr+1}C{bsc+1} → 终点 R{bgr+1}C{bgc+1}</div>'
                    f'<div class="ph-coop-b-grid">{"".join(cells_b)}</div>'
                    '<div class="grid-toolbar">'
                    '<span class="trail-display">你标记的路线星标顺序：<strong data-coop-b-trail>（沿通道点击格子即可做草稿标记）</strong></span>'
                    '<button type="button" class="mini-btn" data-coop-b-clear>清空草稿</button>'
                    '</div>'
                    '</div>'
                )

            role_b_html = (
                f'<div class="ph-coop-panel" data-coop-panel="b"{" hidden" if role_mode == "both" else ""}>'
                '<div class="ph-coop-role-head is-b">'
                '<span class="ph-coop-role-pill">📐 档案员 B 专属蓝图库</span>'
                '<span class="ph-coop-role-meta">粗金线 = 墙壁（不可穿行）· 虚线 = 通道 · ★ = 中继点</span>'
                '</div>'
                '<div class="ph-coop-tip">① 听取<strong>观测员 A</strong>报出的两处金色地标坐标，切换并锁定下方唯一匹配的真蓝图；② 从「起」沿唯一通路走到「终」，按经过顺序把 4 处 <strong>★</strong> 坐标报给 A！</div>'
                f'<div class="ph-coop-bp-tabs">{"".join(tab_btns)}</div>'
                f'{"".join(bp_panels)}'
                '</div>'
            )

        switcher_html = ""
        if role_mode == "both":
            switcher_html = (
                '<div class="ph-coop-switcher" data-coop-switcher>'
                '<div class="ph-coop-switch-btns">'
                '<button type="button" class="ph-coop-switch-btn active" data-coop-switch="a">👁️ 观测员 A 视角（照片 + 汉字盘）</button>'
                '<button type="button" class="ph-coop-switch-btn" data-coop-switch="b">📐 档案员 B 视角（三张迷宫蓝图）</button>'
                '</div>'
                '<div class="ph-coop-switch-share" style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-top:8px;">'
                '<span class="ph-coop-switch-note" style="margin-top:0;">🔒 支持 URL 参数 <code>?role=a</code> / <code>?role=b</code> 直接分发给两位队友，也可单机切换视角。</span>'
                '<div style="display:flex;gap:6px;flex-wrap:wrap;">'
                '<button type="button" class="mini-btn" data-coop-copy-role="a">📋 复制 ?role=a</button>'
                '<button type="button" class="mini-btn" data-coop-copy-role="b">📋 复制 ?role=b</button>'
                '</div>'
                '</div>'
                '</div>'
            )

        return (
            f'<div class="cipher-block ph-coop-bench" data-ph-coop-widget="{wid}" data-coop-mode="{role_mode}">'
            '<div class="cipher-label">双人非对称协作工作台 · 盲导星廊（信息物理隔离 · 语音协作破译）</div>'
            f'{switcher_html}'
            f'{role_a_html}'
            f'{role_b_html}'
            '</div>'
        )

    return f"<pre class='cipher-fallback'>{_esc(json.dumps(payload, ensure_ascii=False, indent=2))}</pre>"
