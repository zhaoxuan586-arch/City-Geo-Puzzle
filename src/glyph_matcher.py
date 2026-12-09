"""Pure OpenCV + Pillow architectural wireframe to Chinese glyph shape matcher.

Core pipeline:
1. Curated 27-character architectural glyph pool (clean 2~8 stroke silhouettes; dense/noisy
   characters excluded from visual matching while full 66-char GLYPH_CATALOG is preserved for KB).
2. Macro skeleton purification: strips border artifacts & short texture fragments, deduplicates
   overlapping slivers, retains the top 15~28 dominant structural lines, and extracts a compact
   subject ROI (excluding open sky and empty margins).
3. 4-orientation channel matching (Horizontal / Vertical / Pie / Na) with thin-stroke glyph
   skeletons, per-channel bidirectional Chamfer + soft IoU, stroke fill-density complexity penalty,
   calibrated score separation, and exact `matched_lines` attribution.
4. Architectural-magazine overlay rendering: soft cyan wireframe + glowing gold/cinnabar highlight
   on true matched building lines + ultra-subtle (alpha ~0.20) thin glyph contour aligned to ROI +
   translucent inset diagram card `[Purified Skeleton] -> [Glyph + Score]`.
"""
from __future__ import annotations

from functools import lru_cache
from math import atan2, degrees, hypot
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEMPLATE_SIZE = 128
MAX_MACRO_LINES = 26
MIN_MACRO_LINES = 15

# Full 66-character catalog retained for riddle KB validation & backward compatibility.
GLYPH_CATALOG: list[dict[str, Any]] = [
    # grid affinity (14)
    {"char": "田", "affinities": ("grid", "symmetry"), "reason": "四方窗格与纵横交错的田字立面矩阵"},
    {"char": "井", "affinities": ("grid",), "reason": "横竖平行线交错围合的井字格栅结构"},
    {"char": "日", "affinities": ("grid", "circle"), "reason": "规整竖矩形外框与中横分割的窗洞轮廓"},
    {"char": "目", "affinities": ("grid",), "reason": "多层纵向堆叠的规整矩形窗阵结构"},
    {"char": "品", "affinities": ("grid", "symmetry"), "reason": "多方格错落叠合的立体建筑体块"},
    {"char": "亚", "affinities": ("grid", "symmetry"), "reason": "中轴阶梯收束与对称窗框几何骨架"},
    {"char": "回", "affinities": ("grid", "circle"), "reason": "同心嵌套与闭合方圆环廊结构"},
    {"char": "网", "affinities": ("grid",), "reason": "外框笼罩与内部斜交格栅的网状立面"},
    {"char": "曲", "affinities": ("grid",), "reason": "底部闭合与竖向多柱并列的格栅骨架"},
    {"char": "用", "affinities": ("grid",), "reason": "外框围合且内部横竖均分的多格立面"},
    {"char": "申", "affinities": ("grid", "symmetry"), "reason": "规则方窗被中轴纵线上下贯通的对称窗格"},
    {"char": "电", "affinities": ("grid",), "reason": "规整矩形窗阵配下方折线延展的几何轮廓"},
    {"char": "白", "affinities": ("grid", "circle"), "reason": "顶角挑出与下方规整双层窗框的立面结构"},
    {"char": "百", "affinities": ("grid", "symmetry"), "reason": "顶部平直挑檐覆于规整窗框之上的立面"},
    # symmetry affinity (20)
    {"char": "门", "affinities": ("symmetry",), "reason": "左右立柱对峙与中轴门廊对称结构"},
    {"char": "山", "affinities": ("symmetry",), "reason": "中峰挺立、两翼对称呼应的三段式轮廓"},
    {"char": "中", "affinities": ("symmetry", "circle"), "reason": "中轴垂线贯通闭合框体的严格对称构图"},
    {"char": "王", "affinities": ("symmetry", "grid"), "reason": "三层水平檐口与中轴立柱交汇的古典秩序"},
    {"char": "工", "affinities": ("symmetry",), "reason": "上下横梁平衡、中央主柱支撑的稳固框架"},
    {"char": "干", "affinities": ("symmetry",), "reason": "双层水平挑檐与居中主柱构成的对称骨架"},
    {"char": "十", "affinities": ("symmetry", "grid"), "reason": "横竖正交十字中轴的极简对称几何"},
    {"char": "丰", "affinities": ("symmetry",), "reason": "多层水平挑檐与中央主轴贯穿的对称骨架"},
    {"char": "非", "affinities": ("symmetry", "grid"), "reason": "双排对称伸展的肋梁与平行廊柱阵列"},
    {"char": "川", "affinities": ("symmetry", "grid"), "reason": "三道挺拔竖向立柱并列排布的古典韵律"},
    {"char": "吕", "affinities": ("symmetry", "grid"), "reason": "上下双层方框沿中轴叠立的镜面立面"},
    {"char": "串", "affinities": ("symmetry",), "reason": "多层闭合方框被中轴纵线贯穿的对称结构"},
    {"char": "凸", "affinities": ("symmetry",), "reason": "中央塔楼高耸、两翼平展的阶梯对称轮廓"},
    {"char": "凹", "affinities": ("symmetry",), "reason": "两翼高起、中央内凹形成中庭的天际线"},
    {"char": "土", "affinities": ("symmetry",), "reason": "稳固水平基座托起中央立柱与短横梁的对称结构"},
    {"char": "圭", "affinities": ("symmetry",), "reason": "双层阶梯基座叠立的庄重中轴对称轮廓"},
    {"char": "立", "affinities": ("symmetry",), "reason": "顶盖平展、双柱斜撑于基座之上的对称殿堂"},
    {"char": "正", "affinities": ("symmetry", "grid"), "reason": "平直横梁与规整阶梯直角构成的端庄秩序"},
    {"char": "止", "affinities": ("symmetry", "grid"), "reason": "稳固水平基线之上高低立柱错落排布的轮廓"},
    {"char": "丁", "affinities": ("symmetry",), "reason": "平直挑檐与居中独柱支撑的极简 T 形结构"},
    # circle affinity (9 + cross-affinity 回/日/中/白)
    {"char": "口", "affinities": ("circle", "grid"), "reason": "四周闭合围合的方形天井或环形框口"},
    {"char": "旦", "affinities": ("circle", "symmetry"), "reason": "上方闭合圆方窗体与底部水平地平线承托"},
    {"char": "圆", "affinities": ("circle",), "reason": "大圆环外框包裹内部精致几何结构的穹顶轮廓"},
    {"char": "团", "affinities": ("circle",), "reason": "闭合环框内含十字放射骨架的饱满穹顶轮廓"},
    {"char": "围", "affinities": ("circle", "grid"), "reason": "外周环形围合且内部多层横梁交错的圆厅结构"},
    {"char": "由", "affinities": ("circle", "symmetry"), "reason": "闭合方圆主体向上延伸出中轴尖顶的结构"},
    {"char": "甲", "affinities": ("circle", "symmetry"), "reason": "上方闭合框架向下延展出中轴立柱的轮廓"},
    {"char": "古", "affinities": ("circle", "symmetry"), "reason": "上方十字尖顶高耸、下方闭合框洞承托的轮廓"},
    {"char": "早", "affinities": ("circle", "symmetry"), "reason": "上方圆方窗洞与下方十字支撑对称平衡的结构"},
    # perspective affinity (23)
    {"char": "人", "affinities": ("perspective",), "reason": "两条强斜线向顶部消失点汇聚的夹角透视"},
    {"char": "入", "affinities": ("perspective",), "reason": "左右斜向轮廓交汇收敛的深邃入口透视"},
    {"char": "八", "affinities": ("perspective",), "reason": "左右对称斜线向远端敞开收束的纵深长廊"},
    {"char": "米", "affinities": ("perspective", "circle"), "reason": "多方向斜线与横竖线向中心焦点放射汇聚"},
    {"char": "交", "affinities": ("perspective",), "reason": "上下斜向支撑与交叉桁架汇聚的透视节点"},
    {"char": "合", "affinities": ("perspective", "symmetry"), "reason": "顶部人字坡屋面收敛与下方门洞闭合的构图"},
    {"char": "大", "affinities": ("perspective", "symmetry"), "reason": "水平横梁与下方双斜线展开的宏阔透视架构"},
    {"char": "个", "affinities": ("perspective", "symmetry"), "reason": "顶部斜檐汇聚与中央主轴纵深延伸的通道轮廓"},
    {"char": "矢", "affinities": ("perspective",), "reason": "如箭矢指向远方消失点的强烈纵深汇聚线条"},
    {"char": "众", "affinities": ("perspective",), "reason": "多重人字坡面层叠递进的纵深建筑群落"},
    {"char": "木", "affinities": ("perspective", "symmetry"), "reason": "中轴立柱与左右斜撑向地面展开的桁架透视"},
    {"char": "林", "affinities": ("perspective", "symmetry"), "reason": "双列对称立柱与林荫树干纵深排布的通道构图"},
    {"char": "森", "affinities": ("perspective", "symmetry"), "reason": "三重层叠柱列与林木纵深递进的宏阔透视"},
    {"char": "禾", "affinities": ("perspective",), "reason": "顶部斜檐与下方辐射斜撑构成的轻盈透视骨架"},
    {"char": "水", "affinities": ("perspective", "symmetry"), "reason": "中央主轴与左右斜线向外舒展的流线透视结构"},
    {"char": "从", "affinities": ("perspective",), "reason": "双组斜向轮廓并排递进的连贯透视韵律"},
    {"char": "又", "affinities": ("perspective",), "reason": "两条锐利斜线交叉汇聚形成的张力透视节点"},
    {"char": "双", "affinities": ("perspective", "symmetry"), "reason": "左右成对交叉斜撑并列排布的现代钢构透视"},
    {"char": "天", "affinities": ("perspective", "symmetry"), "reason": "双层水平檐梁与下方八字斜线展开的开阔透视"},
    {"char": "夫", "affinities": ("perspective", "symmetry"), "reason": "双横梁贯穿中轴并向下方两翼斜展的透视架构"},
    {"char": "广", "affinities": ("perspective",), "reason": "顶部斜坡屋檐与单侧立柱围合出的半开放长廊"},
    {"char": "厂", "affinities": ("perspective",), "reason": "平直长檐与单侧斜撑构成简洁利落的悬挑透视"},
    {"char": "上", "affinities": ("perspective", "symmetry"), "reason": "稳固地平基线托起向上延伸的立柱与横向挑臂"},
    {"char": "下", "affinities": ("perspective", "symmetry"), "reason": "平直顶梁向下延展立柱与斜向支撑的悬垂结构"},
]

GLYPH_BY_CHAR = {entry["char"]: entry for entry in GLYPH_CATALOG}

# Curated high-clarity architectural glyph pool (2~8 strokes, clean geometric silhouettes).
# Excludes dense multi-stroke characters like 森/众/炎/串/丰 that can over-fill the canvas.
VISUAL_MATCH_POOL_BY_MODE: dict[str, tuple[str, ...]] = {
    "grid": ("田", "井", "日", "目", "品", "回", "亚"),
    "symmetry": ("门", "山", "中", "王", "工", "非", "合", "川", "凸", "凹", "干"),
    "circle": ("回", "口", "日", "中", "旦", "米"),
    "perspective": ("人", "入", "八", "米", "交", "合", "大", "个"),
}


def _build_visual_glyph_catalog() -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    affinities_map: dict[str, list[str]] = {}
    order: list[str] = []
    for mode_name, chars in VISUAL_MATCH_POOL_BY_MODE.items():
        for ch in chars:
            if ch not in affinities_map:
                affinities_map[ch] = []
                order.append(ch)
            if mode_name not in affinities_map[ch]:
                affinities_map[ch].append(mode_name)
    catalog: list[dict[str, Any]] = []
    for ch in order:
        base = GLYPH_BY_CHAR[ch]
        catalog.append(
            {
                "char": ch,
                "affinities": tuple(affinities_map[ch]),
                "reason": base["reason"],
            }
        )
    return tuple(order), catalog


VISUAL_MATCH_CHARS, VISUAL_GLYPH_CATALOG = _build_visual_glyph_catalog()

# Prefer lighter-weight CJK fonts for crisp thin-stroke templates (avoids thick black blobs).
THIN_FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)

FONT_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)


@lru_cache(maxsize=1)
def find_cjk_font_path() -> str | None:
    """Locate a crisp sans/heiti CJK font on macOS or Linux/Jetson."""
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            try:
                ImageFont.truetype(str(path), 64)
                return str(path)
            except OSError:
                continue
    return None


@lru_cache(maxsize=1)
def _find_thin_cjk_font_path() -> str | None:
    """Locate a light/regular CJK font for thin-stroke template generation."""
    # Respect test monkeypatches on find_cjk_font_path returning None.
    if find_cjk_font_path() is None:
        return None
    for candidate in THIN_FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            try:
                ImageFont.truetype(str(path), 64)
                return str(path)
            except OSError:
                continue
    return find_cjk_font_path()


def _angle_to_channel(angle_deg: float) -> int:
    """Map an unsigned tangent angle in [0, 180) to one of 4 orientation channels.

    0: Horizontal (横)  0° ± 20°  -> [0, 20] U [160, 180)
    1: Vertical   (竖) 90° ± 20°  -> [70, 110]
    2: Pie        (撇) 135° ± 25° -> (110, 160)
    3: Na         (捺)  45° ± 25° -> (20, 70)
    """
    a = angle_deg % 180.0
    if a <= 20.0 or a >= 160.0:
        return 0
    if 70.0 <= a <= 110.0:
        return 1
    if 110.0 < a < 160.0:
        return 2
    return 3


def _draw_fallback_glyph(char: str, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Deterministic thin geometric stroke fallback if no system CJK font is installed."""
    canvas = np.zeros((size, size), dtype=np.uint8)
    m = int(size * 0.16)
    c = size // 2
    hi = size - m
    t = max(2, size // 42)

    if char in ("田", "井", "目", "日", "口", "回", "亚", "品", "旦"):
        if char == "井":
            x1, x2 = int(size * 0.34), int(size * 0.66)
            y1, y2 = int(size * 0.34), int(size * 0.66)
            cv2.line(canvas, (m, y1), (hi, y1), 255, t)
            cv2.line(canvas, (m, y2), (hi, y2), 255, t)
            cv2.line(canvas, (x1, m), (x1, hi), 255, t)
            cv2.line(canvas, (x2, m), (x2, hi), 255, t)
        elif char == "回":
            cv2.rectangle(canvas, (m, m), (hi, hi), 255, t)
            m2 = int(size * 0.34)
            cv2.rectangle(canvas, (m2, m2), (size - m2, size - m2), 255, t)
        elif char == "旦":
            cv2.rectangle(canvas, (int(size * 0.25), m), (int(size * 0.75), int(size * 0.68)), 255, t)
            cv2.line(canvas, (int(size * 0.25), int(size * 0.42)), (int(size * 0.75), int(size * 0.42)), 255, t)
            cv2.line(canvas, (m, hi), (hi, hi), 255, t)
        else:
            cv2.rectangle(canvas, (m, m), (hi, hi), 255, t)
            if char == "田":
                cv2.line(canvas, (c, m), (c, hi), 255, t)
                cv2.line(canvas, (m, c), (hi, c), 255, t)
            elif char in ("日", "目"):
                cv2.line(canvas, (m, c), (hi, c), 255, t)
                if char == "目":
                    cv2.line(canvas, (m, (m + c) // 2), (hi, (m + c) // 2), 255, t)
                    cv2.line(canvas, (m, (c + hi) // 2), (hi, (c + hi) // 2), 255, t)
    elif char in ("人", "入", "八", "大", "个", "合", "米", "交"):
        cv2.line(canvas, (c, m), (m, hi), 255, t)
        cv2.line(canvas, (c, m), (hi, hi), 255, t)
        if char in ("米", "交", "大"):
            cv2.line(canvas, (m, c), (hi, c), 255, t)
        if char in ("米", "个"):
            cv2.line(canvas, (c, m), (c, hi), 255, t)
        if char == "合":
            cv2.line(canvas, (int(size * 0.30), c), (int(size * 0.70), c), 255, t)
            cv2.rectangle(canvas, (int(size * 0.28), int(size * 0.62)), (int(size * 0.72), hi), 255, t)
    else:
        # Symmetry family fallback (门, 山, 中, 王, 工, 干, 非, 川, 凸, 凹)
        if char == "川":
            for frac in (0.24, 0.50, 0.76):
                x = int(size * frac)
                cv2.line(canvas, (x, m), (x, hi), 255, t)
        elif char in ("山", "凹"):
            cv2.line(canvas, (m, m), (m, hi), 255, t)
            cv2.line(canvas, (hi, m), (hi, hi), 255, t)
            cv2.line(canvas, (m, hi), (hi, hi), 255, t)
            if char == "山":
                cv2.line(canvas, (c, m // 2 + 4), (c, hi), 255, t)
        elif char in ("王", "工", "干"):
            cv2.line(canvas, (c, m), (c, hi), 255, t)
            cv2.line(canvas, (m, m), (hi, m), 255, t)
            cv2.line(canvas, (m, c), (hi, c), 255, t)
            if char in ("王", "工"):
                cv2.line(canvas, (m, hi), (hi, hi), 255, t)
        elif char == "中":
            cv2.rectangle(canvas, (m, int(size * 0.28)), (hi, int(size * 0.72)), 255, t)
            cv2.line(canvas, (c, m), (c, hi), 255, t)
        else:
            cv2.line(canvas, (m, m), (m, hi), 255, t)
            cv2.line(canvas, (hi, m), (hi, hi), 255, t)
            cv2.line(canvas, (m, m), (hi, m), 255, t)
    return canvas


def _tight_center_square(mask: np.ndarray, size: int = TEMPLATE_SIZE, pad_fraction: float = 0.10) -> np.ndarray:
    """Tightly crop non-zero pixels and center inside a `size x size` binary canvas preserving aspect ratio."""
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return np.zeros((size, size), dtype=np.uint8)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = mask[y0:y1, x0:x1]
    ch, cw = crop.shape
    pad = max(4, int(round(size * pad_fraction)))
    avail = max(8, size - 2 * pad)
    scale = avail / float(max(ch, cw))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    out = np.zeros((size, size), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = (resized > 64).astype(np.uint8) * 255
    return out


def _morphological_skeleton(binary_mask: np.ndarray) -> np.ndarray:
    """Pure OpenCV morphological skeletonization producing clean 1~2px stroke centerlines."""
    img = (binary_mask > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    work = img.copy()
    for _ in range(32):
        eroded = cv2.erode(work, element)
        opened = cv2.dilate(eroded, element)
        temp = cv2.subtract(work, opened)
        skel = cv2.bitwise_or(skel, temp)
        work = eroded
        if cv2.countNonZero(work) == 0:
            break
    if cv2.countNonZero(skel) < 16:
        return img
    # Gently thicken to a uniform crisp 2px stroke so distance transforms & Sobel tangents are smooth.
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(skel, k2, iterations=1)


def _render_glyph_binary(char: str, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Render a Chinese character into a clean 128x128 thin-stroke binary mask."""
    font_path = _find_thin_cjk_font_path()
    if font_path is None:
        return _tight_center_square(_draw_fallback_glyph(char, size=size), size=size)

    work = size * 2
    img = Image.new("L", (work, work), 0)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(font_path, int(work * 0.72))
        bbox = draw.textbbox((0, 0), char, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (work - tw) // 2 - bbox[0]
        ty = (work - th) // 2 - bbox[1]
        draw.text((tx, ty), char, fill=255, font=font)
        arr = np.asarray(img, dtype=np.uint8)
        if np.count_nonzero(arr > 80) < 30:
            return _tight_center_square(_draw_fallback_glyph(char, size=size), size=size)
        raw_bin = (arr > 80).astype(np.uint8) * 255
        # Thin strokes at 256x256 before resizing to 128x128 for crisp wireframe-like strokes.
        thinned = _morphological_skeleton(raw_bin)
        return _tight_center_square(thinned, size=size)
    except OSError:
        return _tight_center_square(_draw_fallback_glyph(char, size=size), size=size)


def _decompose_mask_4ch(binary_mask: np.ndarray) -> list[np.ndarray]:
    """Split a thin-stroke binary mask into 4 orientation channel masks (H / V / Pie / Na)."""
    blurred = cv2.GaussianBlur(binary_mask.astype(np.float32), (5, 5), 1.1)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    # Gradient is perpendicular to stroke tangent -> add 90 degrees to get tangent in [0, 180).
    tangent = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
    fg = binary_mask > 0

    ch_h = fg & ((tangent <= 20.0) | (tangent >= 160.0))
    ch_v = fg & (tangent >= 70.0) & (tangent <= 110.0)
    ch_pie = fg & (tangent > 110.0) & (tangent < 160.0)
    ch_na = fg & (tangent > 20.0) & (tangent < 70.0)

    return [
        (ch_h.astype(np.uint8) * 255),
        (ch_v.astype(np.uint8) * 255),
        (ch_pie.astype(np.uint8) * 255),
        (ch_na.astype(np.uint8) * 255),
    ]


def _build_single_template(entry: dict[str, Any]) -> dict[str, Any]:
    """Precompute 4-channel masks, distance transforms, dilated masks, energy vector, and density."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = _render_glyph_binary(entry["char"], size=TEMPLATE_SIZE)
    ch_masks = _decompose_mask_4ch(mask)
    ch_bools: list[np.ndarray] = []
    ch_dts: list[np.ndarray] = []
    ch_dils: list[np.ndarray] = []
    ch_counts: list[float] = []
    max_dist = float(TEMPLATE_SIZE)

    for cm in ch_masks:
        cnt = int(np.count_nonzero(cm))
        # Suppress tiny corner/junction noise (< 8 px) in a channel that isn't a real stroke.
        if cnt < 8:
            cm = np.zeros_like(cm)
            cnt = 0
        ch_counts.append(float(cnt))
        ch_bools.append(cm > 0)
        if cnt > 0:
            ch_dts.append(cv2.distanceTransform(cv2.bitwise_not(cm), cv2.DIST_L2, 3))
            ch_dils.append(cv2.dilate(cm, kernel, iterations=1) > 0)
        else:
            ch_dts.append(np.full((TEMPLATE_SIZE, TEMPLATE_SIZE), max_dist, dtype=np.float32))
            ch_dils.append(np.zeros((TEMPLATE_SIZE, TEMPLATE_SIZE), dtype=bool))

    energy = np.array(ch_counts, dtype=np.float32)
    enorm = float(np.linalg.norm(energy))
    energy_unit = energy / enorm if enorm > 1e-6 else np.zeros(4, dtype=np.float32)
    density = float(np.count_nonzero(mask > 0)) / float(TEMPLATE_SIZE * TEMPLATE_SIZE)

    return {
        "mask": mask,
        "ch_masks": ch_masks,
        "ch_bools": ch_bools,
        "ch_dts": ch_dts,
        "ch_dils": ch_dils,
        "ch_counts": ch_counts,
        "energy_unit": energy_unit,
        "density": density,
        "entry": entry,
    }


@lru_cache(maxsize=1)
def _precomputed_templates() -> dict[str, dict[str, Any]]:
    """Build and cache 4-channel templates for the curated 27-character visual matching pool."""
    return {entry["char"]: _build_single_template(entry) for entry in VISUAL_GLYPH_CATALOG}


@lru_cache(maxsize=64)
def _get_template_for_char(char: str) -> dict[str, Any]:
    """Fetch precomputed template from visual pool, or build on demand for any character."""
    templates = _precomputed_templates()
    if char in templates:
        return templates[char]
    entry = GLYPH_BY_CHAR.get(char, {"char": char, "affinities": (), "reason": "建筑几何轮廓"})
    return _build_single_template(entry)


def _parse_valid_lines(wireframe_lines) -> list[tuple[float, float, float, float, float]]:
    parsed = []
    if wireframe_lines is None:
        return parsed
    for item in wireframe_lines:
        try:
            arr = np.asarray(item, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if arr.size != 4 or not np.all(np.isfinite(arr)):
            continue
        x1, y1, x2, y2 = map(float, arr)
        length = hypot(x2 - x1, y2 - y1)
        if length > 1.0:
            parsed.append((x1, y1, x2, y2, length))
    return parsed


def _is_border_artifact(x1: float, y1: float, x2: float, y2: float, w: int, h: int, margin: float) -> bool:
    """Return True if a line segment hugs the outer image frame border."""
    if x1 <= margin and x2 <= margin:
        return True
    if x1 >= w - margin and x2 >= w - margin:
        return True
    if y1 <= margin and y2 <= margin:
        return True
    if y1 >= h - margin and y2 >= h - margin:
        return True
    return False


def _purify_macro_wireframe(
    parsed_lines: list[tuple[float, float, float, float, float]],
    image_shape: tuple[int, ...],
    max_lines: int = MAX_MACRO_LINES,
) -> tuple[list[tuple[float, float, float, float, float]], tuple[int, int, int, int] | None]:
    """Filter border noise & short texture slivers, keep top 15~28 macro lines, extract compact ROI."""
    h, w = int(image_shape[0]), int(image_shape[1])
    if not parsed_lines or h < 2 or w < 2:
        return [], None

    min_side = float(min(h, w))
    border_margin = max(4.0, min_side * 0.025)

    # 1. Strip image-border artifacts
    interior = [
        ln for ln in parsed_lines
        if not _is_border_artifact(ln[0], ln[1], ln[2], ln[3], w, h, border_margin)
    ]
    if len(interior) < 4:
        interior = list(parsed_lines)

    # 2. Sort descending by length and filter out short fine-texture lines
    ordered = sorted(interior, key=lambda x: -x[4])
    min_len = max(12.0, min_side * 0.055)
    long_lines = [ln for ln in ordered if ln[4] >= min_len]
    if len(long_lines) < MIN_MACRO_LINES:
        # Relax length floor gracefully for smaller/sparser wireframes
        long_lines = ordered[: max(MIN_MACRO_LINES, min(len(ordered), max_lines * 2))]

    # 3. Deduplicate nearly overlapping parallel fragments so one thick beam doesn't hog the budget
    dup_dist = max(6.0, min_side * 0.020)
    kept: list[tuple[float, float, float, float, float]] = []
    kept_meta: list[tuple[float, float, float, float]] = []  # (angle, mx, my, length)

    for ln in long_lines:
        x1, y1, x2, y2, length = ln
        ang = degrees(atan2(y2 - y1, x2 - x1)) % 180.0
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        is_dup = False
        for kang, kmx, kmy, klen in kept_meta:
            adiff = abs(ang - kang)
            adiff = min(adiff, 180.0 - adiff)
            if adiff < 7.5 and hypot(mx - kmx, my - kmy) < dup_dist and length <= klen * 1.15:
                is_dup = True
                break
        if not is_dup:
            kept.append(ln)
            kept_meta.append((ang, mx, my, length))
            if len(kept) >= max_lines:
                break

    if not kept:
        kept = ordered[: min(len(ordered), max_lines)]

    # 4. Extract compact subject ROI (excludes pure sky / isolated corner noise)
    xs_list: list[float] = []
    ys_list: list[float] = []
    for x1, y1, x2, y2, length in kept:
        # Weight endpoints by segment length so dominant beams/columns anchor the ROI
        rep = max(1, min(8, int(round(length / max(15.0, min_side * 0.06)))))
        for _ in range(rep):
            xs_list.extend((x1, x2))
            ys_list.extend((y1, y2))

    xs = np.array(xs_list, dtype=np.float32)
    ys = np.array(ys_list, dtype=np.float32)
    if len(kept) >= 12:
        rx0 = float(np.percentile(xs, 4))
        rx1 = float(np.percentile(xs, 96))
        ry0 = float(np.percentile(ys, 4))
        ry1 = float(np.percentile(ys, 96))
    else:
        rx0, rx1 = float(xs.min()), float(xs.max())
        ry0, ry1 = float(ys.min()), float(ys.max())

    bw = max(4.0, rx1 - rx0)
    bh = max(4.0, ry1 - ry0)
    pad_x = bw * 0.04
    pad_y = bh * 0.04
    x0 = max(0, int(np.floor(rx0 - pad_x)))
    x1 = min(w, int(np.ceil(rx1 + pad_x)))
    y0 = max(0, int(np.floor(ry0 - pad_y)))
    y1 = min(h, int(np.ceil(ry1 + pad_y)))

    if x1 - x0 < 8 or y1 - y0 < 8:
        x0, y0, x1, y1 = 0, 0, w, h

    return kept, (x0, y0, x1, y1)


def _roi_to_template_transform(
    roi_bbox: tuple[int, int, int, int],
    size: int = TEMPLATE_SIZE,
    pad_fraction: float = 0.10,
) -> tuple[float, float, float, int, int]:
    """Return (scale, ox, oy, x0, y0) mapping image coordinates into `size x size` template space."""
    x0, y0, x1, y1 = roi_bbox
    bw = max(1.0, float(x1 - x0))
    bh = max(1.0, float(y1 - y0))
    pad = float(max(4, int(round(size * pad_fraction))))
    avail = max(8.0, float(size) - 2.0 * pad)
    scale = avail / max(bw, bh)
    ox = (float(size) - bw * scale) * 0.5
    oy = (float(size) - bh * scale) * 0.5
    return scale, ox, oy, x0, y0


def _rasterize_macro_4ch(
    macro_lines: list[tuple[float, float, float, float, float]],
    roi_bbox: tuple[int, int, int, int],
    size: int = TEMPLATE_SIZE,
) -> dict[str, Any]:
    """Rasterize purified macro wireframe lines into 4 orientation channels in template space."""
    scale, ox, oy, x0, y0 = _roi_to_template_transform(roi_bbox, size=size)
    work = size * 2
    w_scale = scale * 2.0
    w_ox = ox * 2.0
    w_oy = oy * 2.0

    work_canvases = [np.zeros((work, work), dtype=np.uint8) for _ in range(4)]
    line_channels: list[int] = []
    line_tpl_coords: list[tuple[float, float, float, float]] = []

    for lx1, ly1, lx2, ly2, _ in macro_lines:
        ang = degrees(atan2(ly2 - ly1, lx2 - lx1)) % 180.0
        ch = _angle_to_channel(ang)
        line_channels.append(ch)

        tx1 = (lx1 - x0) * scale + ox
        ty1 = (ly1 - y0) * scale + oy
        tx2 = (lx2 - x0) * scale + ox
        ty2 = (ly2 - y0) * scale + oy
        line_tpl_coords.append((tx1, ty1, tx2, ty2))

        p1 = (int(round((lx1 - x0) * w_scale + w_ox)), int(round((ly1 - y0) * w_scale + w_oy)))
        p2 = (int(round((lx2 - x0) * w_scale + w_ox)), int(round((ly2 - y0) * w_scale + w_oy)))
        cv2.line(work_canvases[ch], p1, p2, 255, 3, cv2.LINE_AA)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ch_masks: list[np.ndarray] = []
    ch_bools: list[np.ndarray] = []
    ch_dts: list[np.ndarray] = []
    ch_dils: list[np.ndarray] = []
    ch_counts: list[float] = []
    max_dist = float(size)

    union_mask = np.zeros((size, size), dtype=np.uint8)
    for wc in work_canvases:
        small = cv2.resize(wc, (size, size), interpolation=cv2.INTER_AREA)
        cm = (small > 36).astype(np.uint8) * 255
        cnt = int(np.count_nonzero(cm))
        ch_masks.append(cm)
        ch_counts.append(float(cnt))
        ch_bools.append(cm > 0)
        union_mask = cv2.bitwise_or(union_mask, cm)
        if cnt > 0:
            ch_dts.append(cv2.distanceTransform(cv2.bitwise_not(cm), cv2.DIST_L2, 3))
            ch_dils.append(cv2.dilate(cm, kernel, iterations=1) > 0)
        else:
            ch_dts.append(np.full((size, size), max_dist, dtype=np.float32))
            ch_dils.append(np.zeros((size, size), dtype=bool))

    energy = np.array(ch_counts, dtype=np.float32)
    enorm = float(np.linalg.norm(energy))
    energy_unit = energy / enorm if enorm > 1e-6 else np.zeros(4, dtype=np.float32)

    return {
        "union_mask": union_mask,
        "ch_masks": ch_masks,
        "ch_bools": ch_bools,
        "ch_dts": ch_dts,
        "ch_dils": ch_dils,
        "ch_counts": ch_counts,
        "energy_unit": energy_unit,
        "line_channels": line_channels,
        "line_tpl_coords": line_tpl_coords,
    }


def _extract_matched_lines(
    macro_lines: list[tuple[float, float, float, float, float]],
    wire_4ch: dict[str, Any],
    tpl: dict[str, Any],
    *,
    dist_thresh: float = 11.5,
    min_hit_ratio: float = 0.42,
) -> list[list[float]]:
    """Identify the real architectural lines whose orientation & position align with the glyph."""
    if not macro_lines:
        return []

    scored_hits: list[tuple[float, float, list[float]]] = []
    fallback_hits: list[tuple[float, list[float]]] = []

    for ln, ch, (tx1, ty1, tx2, ty2) in zip(
        macro_lines,
        wire_4ch["line_channels"],
        wire_4ch["line_tpl_coords"],
    ):
        if tpl["ch_counts"][ch] <= 0:
            continue
        dt = tpl["ch_dts"][ch]
        xs = np.clip(np.round(np.linspace(tx1, tx2, 16)).astype(int), 0, TEMPLATE_SIZE - 1)
        ys = np.clip(np.round(np.linspace(ty1, ty2, 16)).astype(int), 0, TEMPLATE_SIZE - 1)
        dists = dt[ys, xs]
        hit_ratio = float(np.mean(dists <= dist_thresh))
        mean_dist = float(np.mean(dists))
        seg = [round(float(ln[0]), 1), round(float(ln[1]), 1), round(float(ln[2]), 1), round(float(ln[3]), 1)]

        if hit_ratio >= min_hit_ratio or mean_dist <= 9.5:
            scored_hits.append((hit_ratio * ln[4], -mean_dist, seg))
        else:
            fallback_hits.append((mean_dist, seg))

    scored_hits.sort(key=lambda item: (-item[0], -item[1]))
    matched = [item[2] for item in scored_hits]

    # Ensure at least a few best-aligned same-channel lines are highlighted if the scene is unusual.
    if len(matched) < 3 and fallback_hits:
        fallback_hits.sort(key=lambda item: item[0])
        for _, seg in fallback_hits[: max(0, 4 - len(matched))]:
            matched.append(seg)

    return matched


def _score_wire_vs_template(
    wire_4ch: dict[str, Any],
    tpl: dict[str, Any],
    mode: str | None,
) -> float:
    """Compute raw 4-channel directional similarity minus stroke-density complexity penalty."""
    total_mass = sum(wire_4ch["ch_counts"][c] + tpl["ch_counts"][c] for c in range(4))
    if total_mass <= 0.0:
        return 0.0

    s_4ch = 0.0
    for c in range(4):
        wc = wire_4ch["ch_counts"][c]
        gc = tpl["ch_counts"][c]
        mass_c = wc + gc
        if mass_c <= 0.0:
            continue
        weight_c = mass_c / total_mass
        if wc > 0.0 and gc > 0.0:
            d_w2g = float(np.mean(tpl["ch_dts"][c][wire_4ch["ch_bools"][c]]))
            d_g2w = float(np.mean(wire_4ch["ch_dts"][c][tpl["ch_bools"][c]]))
            sym_chamfer = 0.5 * (d_w2g + d_g2w)
            s_chamfer = float(np.exp(-sym_chamfer / 14.5))

            inter = int(np.count_nonzero(wire_4ch["ch_dils"][c] & tpl["ch_dils"][c]))
            union = int(np.count_nonzero(wire_4ch["ch_dils"][c] | tpl["ch_dils"][c]))
            s_iou = float(inter / max(1, union))
            s_c = 0.62 * s_chamfer + 0.38 * s_iou
        else:
            # Strict directional discipline: missing/extra orientation channel scores 0.
            s_c = 0.0
        s_4ch += weight_c * s_c

    # 4-channel orientation energy cosine similarity
    s_dist = float(np.clip(np.dot(wire_4ch["energy_unit"], tpl["energy_unit"]), 0.0, 1.0))

    # Complexity penalty on glyph stroke fill density (prevents dense multi-stroke characters cheating)
    density = float(tpl["density"])
    density_penalty = max(0.0, (density - 0.095) * 0.95)

    # Gentle mode affinity tie-breaker when mode is explicitly known
    affinity_bonus = 0.035 if (mode and mode in tpl["entry"]["affinities"]) else 0.0

    return float(max(0.0, 0.76 * s_4ch + 0.24 * s_dist - density_penalty + affinity_bonus))


def _calibrate_scores(raw_entries: list[tuple[float, str, dict[str, Any]]]) -> list[tuple[float, str, dict[str, Any]]]:
    """Calibrate raw 4-channel scores with temperature contrast so Top-1/Top-2/Top-3 separate cleanly."""
    if not raw_entries:
        return []
    raw_vals = np.array([item[0] for item in raw_entries], dtype=np.float64)
    best_raw = float(raw_vals.max())
    med_raw = float(np.median(raw_vals))
    spread = max(0.06, best_raw - med_raw)

    calibrated: list[tuple[float, str, dict[str, Any]]] = []
    for raw, ch, tpl in raw_entries:
        # Preserve absolute fit quality while stretching local contrast above median
        # Absolute anchor: maps strong raw fits (~0.55~0.85) cleanly into ~0.68~0.92
        abs_quality = float(np.clip(raw * 1.18, 0.0, 0.96))
        # Relative sharpness: exp(-((best - raw) / tau)) creates clear separation when raw differs
        gap = max(0.0, best_raw - raw)
        rel_factor = float(np.exp(-gap / (spread * 0.42)))
        score = float(np.clip(abs_quality * (0.58 + 0.42 * rel_factor), 0.05, 0.96))
        calibrated.append((score, ch, tpl))

    calibrated.sort(key=lambda item: (-item[0], item[1]))
    return calibrated


def match_chinese_glyph(
    wireframe_lines,
    image_shape: tuple[int, ...],
    mode: str | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Match architectural wireframe lines against the curated 27-char pool via 4-channel directional matching."""
    templates = _precomputed_templates()
    parsed = _parse_valid_lines(wireframe_lines)
    top_k = max(1, int(top_k))

    if not parsed:
        preferred = [e for e in VISUAL_GLYPH_CATALOG if mode and mode in e["affinities"]] or VISUAL_GLYPH_CATALOG
        return [
            {
                "char": entry["char"],
                "score": 0.25,
                "reason": entry["reason"],
                "affinities": list(entry["affinities"]),
                "matched_lines": [],
            }
            for entry in preferred[:top_k]
        ]

    macro_lines, roi_bbox = _purify_macro_wireframe(parsed, image_shape, max_lines=MAX_MACRO_LINES)
    if not macro_lines or roi_bbox is None:
        preferred = [e for e in VISUAL_GLYPH_CATALOG if mode and mode in e["affinities"]] or VISUAL_GLYPH_CATALOG
        return [
            {
                "char": entry["char"],
                "score": 0.25,
                "reason": entry["reason"],
                "affinities": list(entry["affinities"]),
                "matched_lines": [],
            }
            for entry in preferred[:top_k]
        ]

    wire_4ch = _rasterize_macro_4ch(macro_lines, roi_bbox, size=TEMPLATE_SIZE)
    if not np.any(wire_4ch["union_mask"] > 0):
        preferred = [e for e in VISUAL_GLYPH_CATALOG if mode and mode in e["affinities"]] or VISUAL_GLYPH_CATALOG
        return [
            {
                "char": entry["char"],
                "score": 0.25,
                "reason": entry["reason"],
                "affinities": list(entry["affinities"]),
                "matched_lines": [],
            }
            for entry in preferred[:top_k]
        ]

    raw_scored: list[tuple[float, str, dict[str, Any]]] = []
    for ch, tpl in templates.items():
        raw = _score_wire_vs_template(wire_4ch, tpl, mode)
        raw_scored.append((raw, ch, tpl))

    calibrated = _calibrate_scores(raw_scored)

    results: list[dict[str, Any]] = []
    for score, ch, tpl in calibrated[:top_k]:
        matched_lines = _extract_matched_lines(macro_lines, wire_4ch, tpl)
        results.append(
            {
                "char": ch,
                "score": round(float(score), 4),
                "reason": tpl["entry"]["reason"],
                "affinities": list(tpl["entry"]["affinities"]),
                "matched_lines": matched_lines,
                "roi_bbox": [int(v) for v in roi_bbox],
            }
        )
    return results


def _render_thin_glyph_contour_rgba(
    char: str,
    target_w: int,
    target_h: int,
    contour_rgba: tuple[int, int, int, int],
) -> Image.Image:
    """Render a delicate, low-opacity thin stroke outline of `char` fitted to (target_w, target_h)."""
    side = max(48, min(target_w, target_h))
    font_path = _find_thin_cjk_font_path()
    mask_u8 = np.zeros((side, side), dtype=np.uint8)

    rendered = False
    if font_path is not None:
        try:
            pil_m = Image.new("L", (side, side), 0)
            draw_m = ImageDraw.Draw(pil_m)
            font = ImageFont.truetype(font_path, max(32, int(side * 0.86)))
            tb = draw_m.textbbox((0, 0), char, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tx = (side - tw) // 2 - tb[0]
            ty = (side - th) // 2 - tb[1]
            draw_m.text((tx, ty), char, fill=255, font=font)
            arr = np.asarray(pil_m, dtype=np.uint8)
            if np.count_nonzero(arr > 80) >= 24:
                mask_u8 = (arr > 80).astype(np.uint8) * 255
                rendered = True
        except OSError:
            rendered = False

    if not rendered:
        mask_u8 = _draw_fallback_glyph(char, size=side)

    # Extract crisp 2px outline contour (never a solid heavy watermark block).
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    contour = cv2.morphologyEx(mask_u8, cv2.MORPH_GRADIENT, k)
    if side >= 360:
        contour = cv2.dilate(contour, k, iterations=1)

    rgba = np.zeros((side, side, 4), dtype=np.uint8)
    # Ultra-subtle interior tint (alpha ~0.04) + restrained outline contour (alpha ~0.20)
    fill_alpha = max(6, int(contour_rgba[3] * 0.22))
    rgba[mask_u8 > 0] = (contour_rgba[0], contour_rgba[1], contour_rgba[2], fill_alpha)
    rgba[contour > 0] = contour_rgba
    return Image.fromarray(rgba, mode="RGBA")


def _draw_magazine_badge(
    pil_layer: Image.Image,
    macro_lines: list[tuple[float, float, float, float, float]],
    matched_lines: list[list[float]],
    roi_bbox: tuple[int, int, int, int] | None,
    matched_char: str,
    score: float | None,
    accent: str,
) -> None:
    """Draw a sleek architectural-magazine inset card: [Purified Skeleton] -> [Glyph + Score]."""
    w, h = pil_layer.size
    draw = ImageDraw.Draw(pil_layer)

    # Card geometry proportional to image size, positioned cleanly at bottom-right.
    card_h = max(84, min(148, int(h * 0.175)))
    pad = max(10, int(card_h * 0.11))
    skel_size = max(56, card_h - 2 * pad)
    arrow_w = max(26, int(card_h * 0.28))
    right_w = max(92, int(card_h * 1.15))
    card_w = min(w - 24, pad + skel_size + arrow_w + right_w + pad)

    margin = max(12, int(min(w, h) * 0.022))
    x1 = w - margin
    y1 = h - margin
    x0 = max(margin, x1 - card_w)
    y0 = max(margin, y1 - card_h)

    accent_rgb = (242, 198, 98) if accent != "cinnabar" else (244, 108, 86)

    # Dark translucent glass card with refined hairline border
    radius = max(8, int(card_h * 0.11))
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=radius,
        fill=(12, 15, 22, 218),
        outline=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 125),
        width=1,
    )

    # Left mini-panel: purified architectural white-line skeleton (+ matched lines in accent)
    sx0 = x0 + pad
    sy0 = y0 + pad
    sx1 = sx0 + skel_size
    sy1 = sy0 + skel_size
    draw.rounded_rectangle(
        (sx0, sy0, sx1, sy1),
        radius=max(5, radius // 2),
        fill=(18, 24, 36, 245),
        outline=(88, 232, 255, 65),
        width=1,
    )

    if macro_lines and roi_bbox is not None:
        scale, ox, oy, rx0, ry0 = _roi_to_template_transform(roi_bbox, size=skel_size, pad_fraction=0.14)
        matched_set = {
            (round(seg[0], 1), round(seg[1], 1), round(seg[2], 1), round(seg[3], 1))
            for seg in matched_lines
        }
        # Draw all purified macro lines in crisp white
        for lx1, ly1, lx2, ly2, _ in macro_lines:
            p1 = (sx0 + (lx1 - rx0) * scale + ox, sy0 + (ly1 - ry0) * scale + oy)
            p2 = (sx0 + (lx2 - rx0) * scale + ox, sy0 + (ly2 - ry0) * scale + oy)
            key = (round(lx1, 1), round(ly1, 1), round(lx2, 1), round(ly2, 1))
            if key in matched_set:
                draw.line([p1, p2], fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 250), width=max(2, skel_size // 38))
            else:
                draw.line([p1, p2], fill=(226, 236, 248, 175), width=1)

    # Center arrow: skeleton -> glyph
    ax0 = sx1 + max(4, arrow_w // 5)
    ax1 = sx1 + arrow_w - max(4, arrow_w // 5)
    ay = (y0 + y1) // 2
    draw.line([(ax0, ay), (ax1, ay)], fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 210), width=2)
    draw.polygon(
        [(ax1, ay), (ax1 - 6, ay - 4), (ax1 - 6, ay + 4)],
        fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 210),
    )

    # Right panel: matched Chinese character + similarity score
    rx_start = sx1 + arrow_w
    rx_center = (rx_start + x1 - pad) // 2
    font_path = find_cjk_font_path()
    score_str = f"{score * 100:.0f}%" if score is not None else "MATCH"

    if font_path is not None:
        try:
            glyph_px = max(28, int(skel_size * 0.62))
            gfont = ImageFont.truetype(font_path, glyph_px)
            sfont = ImageFont.truetype(font_path, max(11, int(skel_size * 0.19)))

            gb = draw.textbbox((0, 0), matched_char, font=gfont)
            gw, gh = gb[2] - gb[0], gb[3] - gb[1]
            gx = rx_center - gw // 2 - gb[0]
            gy = y0 + pad + int(skel_size * 0.04) - gb[1]
            draw.text((gx, gy), matched_char, font=gfont, fill=(250, 240, 214, 248))

            sub_text = f"象形 {score_str}"
            sb = draw.textbbox((0, 0), sub_text, font=sfont)
            sw = sb[2] - sb[0]
            sx = rx_center - sw // 2 - sb[0]
            sy = y1 - pad - (sb[3] - sb[1]) - sb[1] - 1
            draw.text((sx, sy), sub_text, font=sfont, fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 235))
            return
        except OSError:
            pass

    # Fallback mini-glyph inside badge if no system font
    fb = _draw_fallback_glyph(matched_char, size=max(32, int(skel_size * 0.64)))
    fh, fw = fb.shape
    fb_rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
    fb_rgba[fb > 0] = (250, 240, 214, 240)
    pil_layer.alpha_composite(
        Image.fromarray(fb_rgba, mode="RGBA"),
        (max(0, rx_center - fw // 2), max(0, y0 + pad)),
    )


def render_glyph_overlay(
    image_bgr: np.ndarray,
    wireframe_lines,
    matched_char: str,
    *,
    score: float | None = None,
    accent: str = "gold",
    matched_lines: list[list[float]] | None = None,
) -> np.ndarray:
    """Render architectural-magazine glyph overlay: cyan skeleton + glowing matched lines + subtle outline + inset card."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be HxWx3 BGR uint8")
    h, w = image_bgr.shape[:2]

    # 1. Slightly dim background photo (0.72x) so architectural lines take center stage
    base = (image_bgr.astype(np.float32) * 0.72).astype(np.uint8)
    parsed = _parse_valid_lines(wireframe_lines)
    macro_lines, roi_bbox = _purify_macro_wireframe(parsed, (h, w), max_lines=MAX_MACRO_LINES)

    # Compute true matched architectural lines if caller didn't pre-supply them
    if matched_lines is None:
        if macro_lines and roi_bbox is not None:
            wire_4ch = _rasterize_macro_4ch(macro_lines, roi_bbox, size=TEMPLATE_SIZE)
            tpl = _get_template_for_char(matched_char)
            matched_lines = _extract_matched_lines(macro_lines, wire_4ch, tpl)
        else:
            matched_lines = []

    # 2. Draw all extracted structural lines in soft translucent cyan
    cyan_layer = base.copy()
    thin_w = max(1, min(2, round(min(h, w) / 480)))
    # Very faint context wireframe for secondary lines (optional architectural depth)
    for x1, y1, x2, y2, _ in sorted(parsed, key=lambda x: -x[4])[:90]:
        cv2.line(
            cyan_layer,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (215, 200, 82),  # soft cyan BGR
            thin_w,
            cv2.LINE_AA,
        )
    composed = cv2.addWeighted(cyan_layer, 0.34, base, 0.66, 0.0)

    # Stronger crisp cyan for the purified macro skeleton lines
    macro_layer = composed.copy()
    macro_w = max(1, min(3, round(min(h, w) / 380)))
    for x1, y1, x2, y2, _ in macro_lines:
        cv2.line(
            macro_layer,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (242, 232, 98),  # luminous cyan BGR
            macro_w,
            cv2.LINE_AA,
        )
    composed = cv2.addWeighted(macro_layer, 0.62, composed, 0.38, 0.0)

    # 3. Highlight true matched architectural lines in glowing gilded gold (or cinnabar)
    if matched_lines:
        is_cinnabar = accent == "cinnabar"
        glow_bgr = (68, 92, 245) if is_cinnabar else (65, 192, 255)
        core_bgr = (92, 118, 255) if is_cinnabar else (112, 224, 255)
        inner_bgr = (195, 212, 255) if is_cinnabar else (206, 244, 255)

        glow_w = max(7, min(18, int(round(min(h, w) / 72))))
        core_w = max(3, min(6, int(round(min(h, w) / 190))))

        glow_canvas = np.zeros_like(composed)
        for seg in matched_lines:
            p1 = (int(round(seg[0])), int(round(seg[1])))
            p2 = (int(round(seg[2])), int(round(seg[3])))
            cv2.line(glow_canvas, p1, p2, glow_bgr, glow_w, cv2.LINE_AA)

        ksize = glow_w * 2 + 1
        glow_blur = cv2.GaussianBlur(glow_canvas, (ksize, ksize), glow_w * 0.65)
        composed = np.clip(
            composed.astype(np.float32) + glow_blur.astype(np.float32) * 0.85,
            0,
            255,
        ).astype(np.uint8)

        for seg in matched_lines:
            p1 = (int(round(seg[0])), int(round(seg[1])))
            p2 = (int(round(seg[2])), int(round(seg[3])))
            cv2.line(composed, p1, p2, core_bgr, core_w, cv2.LINE_AA)
            cv2.line(composed, p1, p2, inner_bgr, max(1, core_w // 2), cv2.LINE_AA)

    # 4. Restrained, ultra-subtle thin glyph outline aligned to subject ROI (alpha ~0.20)
    if roi_bbox is not None and (roi_bbox[2] - roi_bbox[0]) >= w * 0.18 and (roi_bbox[3] - roi_bbox[1]) >= h * 0.18:
        bx0, by0, bx1, by1 = roi_bbox
    else:
        pad_x, pad_y = int(w * 0.14), int(h * 0.14)
        bx0, by0, bx1, by1 = pad_x, pad_y, w - pad_x, h - pad_y

    box_w = max(48, bx1 - bx0)
    box_h = max(48, by1 - by0)
    cx = (bx0 + bx1) // 2
    cy = (by0 + by1) // 2

    rgb = cv2.cvtColor(composed, cv2.COLOR_BGR2RGB)
    pil_base = Image.fromarray(rgb).convert("RGBA")
    overlay_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    # Subtle architectural survey corner brackets around ROI
    ov_draw = ImageDraw.Draw(overlay_layer)
    tick = max(12, min(28, int(min(box_w, box_h) * 0.06)))
    bracket_rgba = (242, 214, 146, 78) if accent != "cinnabar" else (245, 160, 145, 78)
    for (cx_corner, cy_corner, dx, dy) in (
        (bx0, by0, 1, 1),
        (bx1, by0, -1, 1),
        (bx0, by1, 1, -1),
        (bx1, by1, -1, -1),
    ):
        ov_draw.line([(cx_corner, cy_corner), (cx_corner + dx * tick, cy_corner)], fill=bracket_rgba, width=2)
        ov_draw.line([(cx_corner, cy_corner), (cx_corner, cy_corner + dy * tick)], fill=bracket_rgba, width=2)

    contour_rgba = (250, 224, 152, 54) if accent != "cinnabar" else (255, 146, 130, 56)  # alpha ~0.21
    contour_img = _render_thin_glyph_contour_rgba(matched_char, box_w, box_h, contour_rgba)
    cw, ch = contour_img.size
    ox = max(0, min(w - cw, cx - cw // 2))
    oy = max(0, min(h - ch, cy - ch // 2))
    overlay_layer.alpha_composite(contour_img, (ox, oy))

    # 5. Architectural-magazine inset diagram card at bottom-right
    _draw_magazine_badge(
        overlay_layer,
        macro_lines,
        matched_lines,
        roi_bbox,
        matched_char,
        score,
        accent,
    )

    merged = Image.alpha_composite(pil_base, overlay_layer).convert("RGB")
    return cv2.cvtColor(np.asarray(merged, dtype=np.uint8), cv2.COLOR_RGB2BGR)
