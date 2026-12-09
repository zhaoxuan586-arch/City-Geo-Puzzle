"""Four MIT Mystery Hunt / escape-room grade cryptic visual & encoding cipher plugins.

All 4 plugins are zero-option, impossible to guess by luck, and strictly zero-spoiler:
- visual_crypto: Naor-Shamir 2-out-of-2 visual cryptography (snowflake shares)
- rgb_filter: RGB three-primary optical channel steganography
- scytale_wrap: Spartan Scytale cylinder wrap keyed by countable architectural features
- hidden_arch_code: Architecture-as-Code (Braille facade / Pigpen sigils / Semaphore dials)
"""
from __future__ import annotations

import base64
import math
import random
from typing import Any

import numpy as np

from .base import CipherPlugin, normalize_answer, split_secret_into_chunks
from .vector_glyphs import SUPPORTED_CHARS, text_to_segments

# ---------------------------------------------------------------------------
# 1. Built-in 5x7 Pixel Bitmap Font (A-Z, 0-9) for Visual Cryptography
# ---------------------------------------------------------------------------

PIXEL_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
}

# Standard Naor-Shamir 2x2 subpixel basis patterns (each has 2 black & 2 white subpixels)
_NAOR_SHAMIR_PATTERNS: tuple[np.ndarray, ...] = (
    np.array([[1, 1], [0, 0]], dtype=np.uint8),
    np.array([[0, 0], [1, 1]], dtype=np.uint8),
    np.array([[1, 0], [1, 0]], dtype=np.uint8),
    np.array([[0, 1], [0, 1]], dtype=np.uint8),
    np.array([[1, 0], [0, 1]], dtype=np.uint8),
    np.array([[0, 1], [1, 0]], dtype=np.uint8),
)

VISUAL_CRYPTO_SECRETS: tuple[str, ...] = (
    "BABEL",
    "PRISM",
    "CIPHER",
    "MIRAGE",
    "VORTEX",
    "ZENITH",
    "BEACON",
    "AURORA",
    "VECTOR",
)

RGB_FILTER_SECRETS: tuple[str, ...] = (
    "SPECTRUM",
    "PRISMATIC",
    "CHROMA",
    "MERIDIAN",
    "LABYRINTH",
    "OBSERVATORY",
    "ARCHITECT",
    "SOLSTICE",
    "HORIZON",
)

SCYTALE_SECRETS: tuple[str, ...] = (
    "SPARTA",
    "COLUMN",
    "HELIX",
    "PILLAR",
    "SCROLL",
    "RIBBON",
    "ARCHWAY",
    "ROTUNDA",
    "CIPHER",
)

ARCH_CODE_SECRETS: tuple[str, ...] = (
    "FACADE",
    "LOUVER",
    "ARCADE",
    "PORTAL",
    "CUPOLA",
    "OBELISK",
    "FRESCO",
    "LATTICE",
    "SANCTUM",
)


def render_bitmap_text(text: str, *, pad: int = 2, spacing: int = 2) -> np.ndarray:
    """Render uppercase A-Z/0-9 string into a compact binary bitmap (1=ink, 0=bg)."""
    chars = [ch for ch in text.upper() if ch in PIXEL_FONT_5X7]
    if not chars:
        chars = ["C", "I", "P", "H", "E", "R"]
    char_w, char_h = 5, 7
    total_w = pad * 2 + len(chars) * char_w + max(0, len(chars) - 1) * spacing
    total_h = pad * 2 + char_h
    bmp = np.zeros((total_h, total_w), dtype=np.uint8)
    for idx, ch in enumerate(chars):
        glyph = PIXEL_FONT_5X7[ch]
        x0 = pad + idx * (char_w + spacing)
        for r in range(char_h):
            row_str = glyph[r]
            for c in range(char_w):
                if row_str[c] == "1":
                    bmp[pad + r, x0 + c] = 1
    return bmp


def generate_naor_shamir_shares(
    bitmap: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate genuine 2-out-of-2 Naor-Shamir visual cryptography shares (2*H x 2*W)."""
    h, w = bitmap.shape
    share_a = np.zeros((h * 2, w * 2), dtype=np.uint8)
    share_b = np.zeros((h * 2, w * 2), dtype=np.uint8)
    for r in range(h):
        for c in range(w):
            pat = _NAOR_SHAMIR_PATTERNS[rng.randrange(6)]
            r2, c2 = r * 2, c * 2
            share_a[r2 : r2 + 2, c2 : c2 + 2] = pat
            if int(bitmap[r, c]) == 1:
                share_b[r2 : r2 + 2, c2 : c2 + 2] = 1 - pat
            else:
                share_b[r2 : r2 + 2, c2 : c2 + 2] = pat
    return share_a, share_b


def pack_binary_matrix_b64(mat: np.ndarray) -> str:
    """Pack a 2D binary (0/1) array row-major into MSB-first Base64 string."""
    flat = np.asarray(mat, dtype=np.uint8).ravel()
    packed = np.packbits(flat, bitorder="big")
    return base64.b64encode(packed.tobytes()).decode("ascii")


def unpack_binary_matrix_b64(b64_str: str, height: int, width: int) -> np.ndarray:
    """Unpack MSB-first Base64 bitstring back into a (height, width) uint8 array."""
    raw = np.frombuffer(base64.b64decode(b64_str.encode("ascii")), dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="big")[: height * width]
    return bits.reshape((height, width))


class VisualCryptoCipher(CipherPlugin):
    name = "visual_crypto"
    mode = "mastermind"
    display_name = "雪花视觉密码"
    badge_en = "VISUAL CRYPTOGRAPHY"
    description = "基于 Naor-Shamir 2-out-of-2 视觉密码学生成两张 50% 黑白纯随机雪花图，像素级对齐叠加即显密语"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        if secret:
            cleaned = "".join(c for c in normalize_answer(secret) if c in PIXEL_FONT_5X7)
            if len(cleaned) < 4:
                cleaned = (cleaned + "PRISM")[:5]
            elif len(cleaned) > 7:
                cleaned = cleaned[:7]
            answer = cleaned
        else:
            answer = VISUAL_CRYPTO_SECRETS[rng.randrange(len(VISUAL_CRYPTO_SECRETS))]

        bmp = render_bitmap_text(answer, pad=2, spacing=2)
        share_a, share_b = generate_naor_shamir_shares(bmp, rng)
        sh_h, sh_w = share_a.shape

        metrics = analysis.get("metrics") or {}
        anom = list(metrics.get("anomalous_cells") or [])
        vp = metrics.get("vanishing_point")
        if anom and isinstance(anom[0], (list, tuple)) and len(anom[0]) >= 2:
            dx_sign = -1 if int(anom[0][1]) % 2 == 0 else 1
            dy_sign = -1 if int(anom[0][0]) % 2 == 0 else 1
        elif isinstance(vp, (list, tuple)) and len(vp) == 2:
            dx_sign = -1 if int(vp[0]) % 2 == 0 else 1
            dy_sign = 1 if int(vp[1]) % 2 == 0 else -1
        else:
            dx_sign = rng.choice([-1, 1])
            dy_sign = rng.choice([-1, 1])

        init_dx = dx_sign * rng.randint(10, 22)
        init_dy = dy_sign * rng.randint(6, 14)
        init_rot180 = bool(rng.randrange(2))

        hints = [
            "单看任何一张雪花底片，黑白像素都严格各占 50%，绝无任何隐藏图案。试着用鼠标或手指拖动上层透明底片，使两张雪花的 2×2 子像素块严丝合缝。",
            "若始终只见一片灰蒙蒙的噪点，请留意上层底片是否处于倒置状态（可点击「翻转 180°」按钮），并用键盘方向键进行 1 像素级微调，直到灰雾中骤然凝出纯黑笔画。",
            f"这是一道标准 2-out-of-2 视觉密码（Visual Cryptography）：先确认 180° 翻转状态{'为「需翻转归正」' if init_rot180 else '保持正位'}，再将上层雪花底片拖回正中对齐（相对初始偏移复位 {-init_dx:+d}px, {-init_dy:+d}px），即可在 50% 灰雪花中读出 {len(answer)} 位纯黑单词（首字母 `{answer[0]}`）。",
        ]

        return {
            "submode": "mastermind_visual_crypto",
            "riddle_title": "雪花重影 · 残片光学显影",
            "riddle_body": (
                "档案室截获了两张看似毫无意义的黑白噪点底片——单独凝望其中任何一张，都只是均匀分布的雪花。"
                "唯有将两张半透明胶片置于同一束光下缓缓滑动、旋转对齐，当黑与白在亚像素尺度上咬合，"
                "沉睡的密语才会在满屏噪点中骤然浮现。"
            ),
            "cipher_payload": {
                "type": "visual_crypto",
                "width": int(sh_w),
                "height": int(sh_h),
                "share_a_b64": pack_binary_matrix_b64(share_a),
                "share_b_b64": pack_binary_matrix_b64(share_b),
                "init_dx": int(init_dx),
                "init_dy": int(init_dy),
                "init_rotated_180": init_rot180,
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                f"两张雪花底片（{sh_w}×{sh_h}）采用 2-out-of-2 子像素扩展编码：单张黑白比例严格 50%，单独观察泄漏信息量为 0。",
                f"{'先点击「旋转 180°」将上层底片倒转归正，再' if init_rot180 else ''}拖动上层底片并使用方向键微调，消除初始错位 ({init_dx:+d}px, {init_dy:+d}px)。",
                "当两层像素完全对齐叠合（OR 运算）时，背景呈现 50% 灰噪点，而文字笔画互补叠合为 100% 纯黑。",
                f"直接读出雪花中浮现的清晰单词：{answer}。",
            ],
        }


# ---------------------------------------------------------------------------
# 2. RGB Optical Three-Primary Filter Steganography
# ---------------------------------------------------------------------------

def _generate_channel_distractors(
    canvas_w: float,
    canvas_h: float,
    rng: random.Random,
    *,
    count: int = 24,
) -> list[list[float]]:
    """Generate geometric architectural clutter segments for one RGB channel."""
    segs: list[list[float]] = []
    for i in range(count):
        kind = i % 3
        if kind == 0:
            x = rng.uniform(18.0, canvas_w - 18.0)
            y1 = rng.uniform(10.0, canvas_h * 0.4)
            y2 = rng.uniform(canvas_h * 0.6, canvas_h - 10.0)
            segs.append([round(x, 1), round(y1, 1), round(x + rng.uniform(-12, 12), 1), round(y2, 1)])
        elif kind == 1:
            y = rng.uniform(16.0, canvas_h - 16.0)
            x1 = rng.uniform(14.0, canvas_w * 0.45)
            x2 = rng.uniform(canvas_w * 0.55, canvas_w - 14.0)
            segs.append([round(x1, 1), round(y, 1), round(x2, 1), round(y + rng.uniform(-8, 8), 1)])
        else:
            cx = rng.uniform(40.0, canvas_w - 40.0)
            cy = rng.uniform(30.0, canvas_h - 30.0)
            ang = rng.uniform(0.0, math.pi)
            rad = rng.uniform(22.0, 56.0)
            segs.append([
                round(cx - rad * math.cos(ang), 1),
                round(cy - rad * math.sin(ang), 1),
                round(cx + rad * math.cos(ang), 1),
                round(cy + rad * math.sin(ang), 1),
            ])
    return segs


class RgbFilterCipher(CipherPlugin):
    name = "rgb_filter"
    mode = "mastermind"
    display_name = "三原色光学滤镜"
    badge_en = "RGB OPTICAL FILTER"
    description = "将密文藏于红/绿/蓝三原色正交光谱通道，需拖动独立光学滤镜剥离杂色并按实景空间序拼合"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        if secret:
            cleaned = "".join(c for c in normalize_answer(secret) if c in SUPPORTED_CHARS)
            if len(cleaned) < 5:
                cleaned = (cleaned + "CHROMA")[:6]
            elif len(cleaned) > 12:
                cleaned = cleaned[:12]
            answer = cleaned
        else:
            answer = RGB_FILTER_SECRETS[rng.randrange(len(RGB_FILTER_SECRETS))]

        fragments = split_secret_into_chunks(answer, 3)
        canvas_w, canvas_h = 560.0, 220.0

        # Order channels deterministically (either R->G->B or B->G->R) linked to spatial metaphor
        reverse_order = bool(rng.randrange(2))
        channel_order = ("b", "g", "r") if reverse_order else ("r", "g", "b")
        order_poetic = (
            "从深邃冷冽的远方暮蓝出发，穿过中段苍翠，最终落于近处炽热的暖红"
            if reverse_order
            else "从近处炽热的暖红出发，穿过中段苍翠，最终汇入深邃冷冽的远方暮蓝"
        )
        order_cn = "蓝(B) → 绿(G) → 红(R)" if reverse_order else "红(R) → 绿(G) → 蓝(B)"

        # Place all 3 fragments overlapping across the center with slight vertical stagger
        # so the raw additive composite is an unreadable polychromatic tangle.
        channel_data: dict[str, dict[str, Any]] = {}
        y_offsets = {"r": -14.0, "g": 0.0, "b": 14.0}
        x_offsets = {"r": -10.0, "g": 4.0, "b": 12.0}
        for frag, ch_key in zip(fragments, channel_order):
            text_segs = text_to_segments(
                frag,
                canvas_w,
                canvas_h,
                pad_x=0.14,
                pad_y=0.28,
                letter_spacing=0.34,
                offset_x=x_offsets[ch_key],
                offset_y=y_offsets[ch_key],
                aspect_ratio=0.58,
            )
            distractors = _generate_channel_distractors(canvas_w, canvas_h, rng, count=20)
            channel_data[ch_key] = {
                "text_segments": [[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)] for x1, y1, x2, y2 in text_segs],
                "distractor_segments": distractors,
            }

        hints = [
            "画布上交织的红绿蓝光斑并非杂乱涂鸦，而是三道彼此正交的光谱密文。拖动下方红、绿、蓝三枚光学滤镜到画布上，每枚滤镜都会剥离其余两色，只显出单一通道的隐藏字符。",
            f"三枚滤镜分别揭开一段英文片段。重读谜面中关于空间层次的顺序隐喻（{order_poetic}），将三段片段按此光谱顺序衔接。",
            f"依次拖动蓝/绿/红三枚圆形光学滤镜读取各通道片段，按【{order_cn}】顺序拼合（首段为 `{fragments[0]}`），即可得到完整通关密语。",
        ]

        return {
            "submode": "mastermind_rgb_filter",
            "riddle_title": "三色叠影 · 光谱剥离密卷",
            "riddle_body": (
                "建筑师将一道密语拆成三束光，泼洒在同一张暗室底片上，肉眼所见尽是刺目的重叠色网。"
                f"拿起桌上的三枚光学滤镜在画布上缓缓巡游，{order_poetic}，把被各自光谱守护的字母依次串联起来。"
            ),
            "cipher_payload": {
                "type": "rgb_filter",
                "canvas_width": int(canvas_w),
                "canvas_height": int(canvas_h),
                "channels": channel_data,
                "channel_order": list(channel_order),
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                "将红(R)、绿(G)、蓝(B)三枚圆形光学滤镜依次拖至画布中央，执行单通道像素提取以剥离另外两色的叠加干扰。",
                f"分别读出三个光谱通道中隐藏的片段：{'、'.join(f'{k.upper()}={frag}' for k, frag in zip(channel_order, fragments))}。",
                f"依据谜面「{order_cn}」的光谱空间顺序将三段片段依次衔接。",
                f"拼合还原最终通关密码：{answer}。",
            ],
        }


# ---------------------------------------------------------------------------
# 3. Spartan Scytale Cylinder Wrap
# ---------------------------------------------------------------------------

def scytale_encrypt(plaintext: str, circumference: int) -> str:
    """Encrypt plaintext onto a Scytale cylinder of `circumference` turns/faces.

    Plaintext is laid along the `circumference` longitudinal rows (`rows = circumference`,
    `cols = ceil(len / circumference)`), then unwrapped spirally turn-by-turn.
    """
    c = max(2, int(circumference))
    cols = max(1, math.ceil(len(plaintext) / c))
    padded = plaintext.ljust(c * cols, "·")
    ribbon: list[str] = []
    for col in range(cols):
        for row in range(c):
            ribbon.append(padded[row * cols + col])
    return "".join(ribbon)


def scytale_decrypt(ribbon: str, circumference: int) -> str:
    """Unwrap `ribbon` on a Scytale cylinder of `circumference` faces back into rows."""
    c = max(2, int(circumference))
    cols = max(1, math.ceil(len(ribbon) / c))
    padded = ribbon.ljust(c * cols, "·")
    rows: list[str] = []
    for row in range(c):
        rows.append("".join(padded[col * c + row] for col in range(cols)))
    return "".join(rows)


def _resolve_scytale_circumference(analysis: dict[str, Any], rng: random.Random) -> tuple[int, str]:
    """Extract a human-countable integer circumference in [4, 9] from photo metrics."""
    mode = str(analysis.get("mode", "grid"))
    metrics = analysis.get("metrics") or {}

    if mode == "grid":
        cols = metrics.get("cols")
        rows = metrics.get("rows")
        for val, label in ((cols, "立面横向窗格列数"), (rows, "立面纵向窗格行数")):
            if isinstance(val, int) and 4 <= val <= 9:
                return val, f"实景照片中{label}为 {val}"
        if isinstance(cols, int) and cols > 0:
            c = max(4, min(9, cols))
            return c, f"实景照片立面主列数基准为 {c}"

    if mode == "circle":
        spokes = metrics.get("spoke_count")
        if isinstance(spokes, int) and spokes > 0:
            if 4 <= spokes <= 9:
                return spokes, f"实景圆形穹顶放射骨架数为 {spokes}"
            half = spokes // 2
            if 4 <= half <= 9:
                return half, f"实景圆形穹顶对称骨架对数（{spokes}÷2）为 {half}"
            c = 4 + (spokes % 6)
            return c, f"实景圆环几何等分周长为 {c}"

    line_count = metrics.get("line_count")
    if isinstance(line_count, int) and line_count > 0:
        c = 4 + (line_count % 6)
        return c, f"实景主柱廊/线条周期数为 {c}"

    c = rng.randint(4, 8)
    return c, f"实景建筑空间节律周期数为 {c}"


class ScytaleWrapCipher(CipherPlugin):
    name = "scytale_wrap"
    mode = "mastermind"
    display_name = "斯巴达密码棒"
    badge_en = "SPARTAN SCYTALE"
    description = "将羊皮纸字母带缠绕在对应实景几何周长的多棱柱体上，沿棱柱侧面横读出唯一通顺密语"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        if secret:
            cleaned = "".join(c for c in normalize_answer(secret) if c in SUPPORTED_CHARS)
            if len(cleaned) < 4:
                cleaned = (cleaned + "HELIX")[:5]
            elif len(cleaned) > 10:
                cleaned = cleaned[:10]
            answer = cleaned
        else:
            answer = SCYTALE_SECRETS[rng.randrange(len(SCYTALE_SECRETS))]

        circumference, circ_desc = _resolve_scytale_circumference(analysis, rng)
        plaintext = f"KEY:{answer}"
        cols = math.ceil(len(plaintext) / circumference)
        # Ensure at least 3 turns so the wrap looks substantial
        cols = max(3, cols)
        padded_pt = plaintext.ljust(circumference * cols, "·")
        ribbon = scytale_encrypt(padded_pt, circumference)

        if scytale_decrypt(ribbon, circumference) != padded_pt:
            raise RuntimeError("Scytale round-trip verification failed")

        hints = [
            "这条羊皮纸长带上的字母并非打乱替换，而是顺序被空间折叠了。拖动下方圆柱体的「周长面数」滑块，当缠绕的圈宽恰好与原柱匹配时，柱面上就会出现可读的英文前缀。",
            "观察上方实景照片中可数的周期性建筑特征（如立面列数或穹顶骨架数），将圆柱周长滑块调至该整数附近，寻找出现 `KEY:` 字样的那一圈。",
            f"这是一道斯巴达密码棒（Scytale）置换密码：结合实景特征（{circ_desc}），将圆柱周长滑块调至 {circumference}，沿圆柱各棱面从上到下横读出 `KEY:{answer}`，提交冒号后的单词即可。",
        ]

        return {
            "submode": "mastermind_scytale_wrap",
            "riddle_title": "绕柱回环 · 羊皮纸卷密码",
            "riddle_body": (
                "一条写满零散字母的羊皮纸长带被从石柱上解了下来——平铺在桌面上时，"
                "它们毫无章法；唯有寻回与眼前建筑节律相契合的那根多棱石柱，将纸带一圈圈紧密缠绕上去，"
                "沿着柱身棱面横望过去，断裂的诗行才会重新接续成真言。"
            ),
            "cipher_payload": {
                "type": "scytale_wrap",
                "ribbon": ribbon,
                "circumference": circumference,
                "turns": cols,
                "min_circumference": 3,
                "max_circumference": 11,
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                f"观察实景照片建筑结构，确定多棱柱的匹配周长面数：{circ_desc}。",
                f"在下方交互密码棒工作台将圆柱周长滑块调至 {circumference}，使长度为 {len(ribbon)} 的纸带按每圈 {circumference} 格螺旋缠绕 {cols} 圈。",
                f"沿圆柱侧面由上至下逐行横读，清晰拼出完整明文：`{padded_pt.rstrip('·')}`。",
                f"提取冒号后的通关密语：{answer}。",
            ],
        }


# ---------------------------------------------------------------------------
# 4. Architecture as Code (Braille Facade / Pigpen Sigils / Semaphore Dials)
# ---------------------------------------------------------------------------

# Standard 6-dot Braille (d1..d3 left col top->bottom, d4..d6 right col top->bottom)
BRAILLE_TABLE: dict[str, tuple[int, int, int, int, int, int]] = {
    "A": (1, 0, 0, 0, 0, 0),
    "B": (1, 1, 0, 0, 0, 0),
    "C": (1, 0, 0, 1, 0, 0),
    "D": (1, 0, 0, 1, 1, 0),
    "E": (1, 0, 0, 0, 1, 0),
    "F": (1, 1, 0, 1, 0, 0),
    "G": (1, 1, 0, 1, 1, 0),
    "H": (1, 1, 0, 0, 1, 0),
    "I": (0, 1, 0, 1, 0, 0),
    "J": (0, 1, 0, 1, 1, 0),
    "K": (1, 0, 1, 0, 0, 0),
    "L": (1, 1, 1, 0, 0, 0),
    "M": (1, 0, 1, 1, 0, 0),
    "N": (1, 0, 1, 1, 1, 0),
    "O": (1, 0, 1, 0, 1, 0),
    "P": (1, 1, 1, 1, 0, 0),
    "Q": (1, 1, 1, 1, 1, 0),
    "R": (1, 1, 1, 0, 1, 0),
    "S": (0, 1, 1, 1, 0, 0),
    "T": (0, 1, 1, 1, 1, 0),
    "U": (1, 0, 1, 0, 0, 1),
    "V": (1, 1, 1, 0, 0, 1),
    "W": (0, 1, 0, 1, 1, 1),
    "X": (1, 0, 1, 1, 0, 1),
    "Y": (1, 0, 1, 1, 1, 1),
    "Z": (1, 0, 1, 0, 1, 1),
}

# Standard Pigpen Cipher: (shape_type, walls_or_dir, has_dot)
# grid walls: combination of T(top), R(right), B(bottom), L(left)
# x wedge: N(top V), W(left >), E(right <), S(bottom ^)
PIGPEN_TABLE: dict[str, dict[str, Any]] = {
    "A": {"kind": "grid", "walls": "RB", "dot": False},
    "B": {"kind": "grid", "walls": "LRB", "dot": False},
    "C": {"kind": "grid", "walls": "LB", "dot": False},
    "D": {"kind": "grid", "walls": "TRB", "dot": False},
    "E": {"kind": "grid", "walls": "TRBL", "dot": False},
    "F": {"kind": "grid", "walls": "TLB", "dot": False},
    "G": {"kind": "grid", "walls": "TR", "dot": False},
    "H": {"kind": "grid", "walls": "TLR", "dot": False},
    "I": {"kind": "grid", "walls": "TL", "dot": False},
    "J": {"kind": "grid", "walls": "RB", "dot": True},
    "K": {"kind": "grid", "walls": "LRB", "dot": True},
    "L": {"kind": "grid", "walls": "LB", "dot": True},
    "M": {"kind": "grid", "walls": "TRB", "dot": True},
    "N": {"kind": "grid", "walls": "TRBL", "dot": True},
    "O": {"kind": "grid", "walls": "TLB", "dot": True},
    "P": {"kind": "grid", "walls": "TR", "dot": True},
    "Q": {"kind": "grid", "walls": "TLR", "dot": True},
    "R": {"kind": "grid", "walls": "TL", "dot": True},
    "S": {"kind": "x", "dir": "N", "dot": False},
    "T": {"kind": "x", "dir": "W", "dot": False},
    "U": {"kind": "x", "dir": "E", "dot": False},
    "V": {"kind": "x", "dir": "S", "dot": False},
    "W": {"kind": "x", "dir": "N", "dot": True},
    "X": {"kind": "x", "dir": "W", "dot": True},
    "Y": {"kind": "x", "dir": "E", "dot": True},
    "Z": {"kind": "x", "dir": "S", "dot": True},
}

# Standard Flag Semaphore: angles in degrees clockwise from 12 o'clock (0,45,90,135,180,225,270,315)
SEMAPHORE_TABLE: dict[str, tuple[int, int]] = {
    "A": (225, 180),
    "B": (270, 180),
    "C": (315, 180),
    "D": (0, 180),
    "E": (180, 45),
    "F": (180, 90),
    "G": (180, 135),
    "H": (270, 225),
    "I": (315, 225),
    "J": (0, 90),
    "K": (225, 0),
    "L": (225, 45),
    "M": (225, 90),
    "N": (225, 135),
    "O": (270, 315),
    "P": (270, 0),
    "Q": (270, 45),
    "R": (270, 90),
    "S": (270, 135),
    "T": (315, 0),
    "U": (315, 45),
    "V": (0, 135),
    "W": (45, 90),
    "X": (45, 135),
    "Y": (315, 90),
    "Z": (135, 90),
}


def encode_arch_code(word: str, variant: str) -> list[dict[str, Any]]:
    """Encode uppercase A-Z word into `braille`, `pigpen`, or `semaphore` symbol payloads."""
    symbols: list[dict[str, Any]] = []
    for idx, ch in enumerate(word.upper()):
        if ch not in BRAILLE_TABLE:
            continue
        if variant == "braille":
            symbols.append({"index": idx + 1, "variant": "braille", "dots": list(BRAILLE_TABLE[ch])})
        elif variant == "pigpen":
            symbols.append({"index": idx + 1, "variant": "pigpen", **PIGPEN_TABLE[ch]})
        elif variant == "semaphore":
            a1, a2 = SEMAPHORE_TABLE[ch]
            symbols.append({"index": idx + 1, "variant": "semaphore", "angles": [a1, a2]})
        else:
            raise ValueError(f"Unknown hidden_arch_code variant: {variant!r}")
    return symbols


def decode_arch_code(symbols: list[dict[str, Any]]) -> str:
    """Decode `braille`, `pigpen`, or `semaphore` symbol payloads back to uppercase A-Z."""
    braille_rev = {v: k for k, v in BRAILLE_TABLE.items()}
    pigpen_rev = {
        (v["kind"], v.get("walls", ""), v.get("dir", ""), bool(v["dot"])): k
        for k, v in PIGPEN_TABLE.items()
    }
    sem_rev = {tuple(sorted(v)): k for k, v in SEMAPHORE_TABLE.items()}
    out: list[str] = []
    for sym in symbols:
        var = sym["variant"]
        if var == "braille":
            out.append(braille_rev[tuple(int(x) for x in sym["dots"])])
        elif var == "pigpen":
            key = (sym["kind"], sym.get("walls", ""), sym.get("dir", ""), bool(sym["dot"]))
            out.append(pigpen_rev[key])
        elif var == "semaphore":
            key = tuple(sorted(int(x) for x in sym["angles"]))
            out.append(sem_rev[key])
        else:
            raise ValueError(f"Unknown hidden_arch_code variant: {var!r}")
    return "".join(out)


def resolve_arch_code_variant(mode: str) -> str:
    m = str(mode or "grid").strip().lower()
    if m == "grid":
        return "braille"
    if m == "circle":
        return "semaphore"
    return "pigpen"


class HiddenArchCodeCipher(CipherPlugin):
    name = "hidden_arch_code"
    mode = "mastermind"
    display_name = "建筑隐匿密码"
    badge_en = "ARCHITECTURE AS CODE"
    description = "将建筑立面窗格、壁龛线框或表盘双针隐匿编码为国际标准盲文、猪圈密码或旗语双针符号"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        if secret:
            cleaned = "".join(c for c in normalize_answer(secret) if "A" <= c <= "Z")
            if len(cleaned) < 4:
                cleaned = (cleaned + "FACADE")[:6]
            elif len(cleaned) > 9:
                cleaned = cleaned[:9]
            answer = cleaned
        else:
            answer = ARCH_CODE_SECRETS[rng.randrange(len(ARCH_CODE_SECRETS))]

        mode = str(analysis.get("mode", "grid"))
        variant = resolve_arch_code_variant(mode)
        symbols = encode_arch_code(answer, variant)
        if decode_arch_code(symbols) != answer:
            raise RuntimeError(f"HiddenArchCode round-trip failed for variant={variant}")

        if variant == "braille":
            riddle_title = "灯窗点阵 · 立面盲文铭刻"
            riddle_body = (
                "夜幕降临，建筑立面上一组组 2×3 窗格亮起又熄灭。"
                "在常人眼中它们只是随意的灯光分布，但在触觉与编码的世界里，"
                "每一组六格明暗都精确对应着一枚字母。逐一破译这些窗格符号，拼出建筑的低语。"
            )
            hints = [
                "每个符号都是一个 2 列 × 3 行的六点矩阵，亮起的金色窗格代表凸起圆点，暗窗代表空白。",
                "这是一种国际通用的六点触觉编码体系——按左列自上而下（1-2-3）、右列自上而下（4-5-6）对照常见字母点位规律，在符号下方草稿格逐个试填。",
                f"本关采用国际标准 6 点盲文（Braille）编码（第 3 阶提示已为你解锁下方完整 26 字母对照表）。首字母为 `{answer[0]}`。",
            ]
            variant_label = "六点盲文窗格阵（Braille Facade）"
        elif variant == "semaphore":
            riddle_title = "双针罗盘 · 圆环方位密语"
            riddle_body = (
                "穹顶下的罗盘仪失去了数字刻度，只剩下两根指向八个基本方位的指针。"
                "它们并非指向时间，而是以双臂张合的夹角传递着远航的讯息。"
                "读取每一枚双针表盘的方位组合，破译其中封存的单词。"
            )
            hints = [
                "每枚圆形表盘有两根指针，分别指向 8 个正交/斜交方位（12点、1点半、3点、4点半、6点、7点半、9点、10点半）。",
                "这是一种源自航海与铁路通信的双臂信号编码体系——观察双针共同构成的方位姿态（注意指针从下方向顺时针张开的规律），在草稿格中逐字推演。",
                f"本关采用国际标准旗语（Flag Semaphore）双针方位编码（第 3 阶提示已为你解锁下方完整 26 字母对照表）。首字母为 `{answer[0]}`。",
            ]
            variant_label = "双针方位旗语表盘（Semaphore Dials）"
        else:
            riddle_title = "壁龛符印 · 几何线框密码"
            riddle_body = (
                "走廊石壁上刻着一排由折线、方框与孤点构成的建筑壁龛符印。"
                "它们看似是结构平面图的局部切片，实则遵循着一套古老的几何替换法则。"
                "拆解每一枚符印的边框方向与圆点有无，还原隐匿其间的密语。"
            )
            hints = [
                "仔细观察这些几何符印：一部分是井字格的局部边框（带点或不带点），另一部分是交叉斜线切出的 V 形尖角（带点或不带点）。",
                "这是一种经典的几何图形替代密码——两组 3×3 井字格与两组 X 形斜线格恰好容纳 26 个字母，圆点决定属于前一组还是后一组。",
                f"本关采用标准猪圈密码（Pigpen / Masonic Cipher）几何编码（第 3 阶提示已为你解锁下方完整 26 字母对照表）。首字母为 `{answer[0]}`。",
            ]
            variant_label = "猪圈几何壁龛符印（Pigpen Architecture）"

        return {
            "submode": f"mastermind_hidden_arch_{variant}",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "hidden_arch_code",
                "variant": variant,
                "variant_label": variant_label,
                "symbol_count": len(symbols),
                "symbols": symbols,
            },
            "hint": hints[0],
            "hints": hints,
            "answer": answer,
            "solution_steps": [
                f"识别出建筑符号所隐匿的编码体系：{variant_label}。",
                f"逐一对照标准 26 字母编码规则，将 {len(symbols)} 枚建筑符号分别译为单个大写字母。",
                f"顺次拼合译出的字母序列，得到完整通关密语：{answer}。",
            ],
        }


CRYPTIC_VISUAL_CIPHERS: tuple[CipherPlugin, ...] = (
    VisualCryptoCipher(),
    RgbFilterCipher(),
    ScytaleWrapCipher(),
    HiddenArchCodeCipher(),
)

__all__ = [
    "ARCH_CODE_SECRETS",
    "BRAILLE_TABLE",
    "CRYPTIC_VISUAL_CIPHERS",
    "PIGPEN_TABLE",
    "PIXEL_FONT_5X7",
    "RGB_FILTER_SECRETS",
    "SCYTALE_SECRETS",
    "SEMAPHORE_TABLE",
    "VISUAL_CRYPTO_SECRETS",
    "HiddenArchCodeCipher",
    "RgbFilterCipher",
    "ScytaleWrapCipher",
    "VisualCryptoCipher",
    "decode_arch_code",
    "encode_arch_code",
    "generate_naor_shamir_shares",
    "pack_binary_matrix_b64",
    "render_bitmap_text",
    "resolve_arch_code_variant",
    "scytale_decrypt",
    "scytale_encrypt",
    "unpack_binary_matrix_b64",
]
