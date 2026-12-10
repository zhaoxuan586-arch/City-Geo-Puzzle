"""Grand Synthesis multi-feature architectural ciphers.

Each cipher fuses 3+ real geometric dimensions extracted simultaneously from a single
architectural photograph (via `src.multifeature_extractor.extract_multifeature_profile`)
with cross-disciplinary cryptography & symbolism:
  1. `greek_polybius_manuscript`  — Ancient Greek Polybius Square + Boustrophedon + VP Isopsephy
  2. `alchemy_pigpen_astrolabe`   — Templar/Pigpen Runes + 4-Element Rotation + Atbash + Glyph Stroke Shift
  3. `periodic_morse_telegraph`   — Architectural Morse Light-Pulses + Perspective/Grid Delta + IUPAC Periodic Table
  4. `oriental_bagua_architecture`— 6x6 Gan-Zhi Celestial Seal Matrix + Stroke/Grid/Compass/Symmetry Vector Shift

Zero brute-forceable sliders, zero multiple-choice options: players observe the real
photograph, cross-reference collapsible pure field guides, deduce intermediate keys,
and enter the final answer.
"""
from __future__ import annotations

import random
from typing import Any

from src.multifeature_extractor import COMPASS_8, VP_ZONE_LABELS, extract_multifeature_profile

from .base import CipherPlugin, atbash_transform, caesar_shift_text, normalize_answer
from .cryptic_visual_ciphers import PIGPEN_TABLE

# ---------------------------------------------------------------------------
# 1. Ancient Greek Polybius Manuscript
# ---------------------------------------------------------------------------
GREEK_NUMERALS: tuple[str, ...] = ("Α", "Β", "Γ", "Δ", "Ε")
POLYBIUS_ALPHABET: str = "ABCDEFGHIKLMNOPQRSTUVWXYZ"  # 25 letters (I/J merged)

GREEK_MANUSCRIPT_WORDS: tuple[str, ...] = (
    "AGORA",
    "DORIC",
    "IONIC",
    "DELPHI",
    "THOLOS",
    "ARCHON",
    "ATRIUM",
    "ORACLE",
    "SPHINX",
    "STOA",
    "HELIOS",
    "COLUMN",
    "TEMPLE",
    "PALACE",
)


def _polybius_shift_char(ch: str, step: int) -> str:
    c = "I" if ch == "J" else ch
    idx = POLYBIUS_ALPHABET.index(c)
    return POLYBIUS_ALPHABET[(idx + step) % 25]


def build_greek_polybius_grid(polybius_shift: int, boustrophedon: bool) -> list[list[str]]:
    """Construct the 5x5 shifted Polybius square with optional Boustrophedon row reversal."""
    s = int(polybius_shift) % 25
    shifted = POLYBIUS_ALPHABET[s:] + POLYBIUS_ALPHABET[:s]
    grid: list[list[str]] = []
    for r in range(5):
        row = list(shifted[r * 5 : (r + 1) * 5])
        if boustrophedon and (r % 2 == 1):
            row.reverse()
        grid.append(row)
    return grid


def encode_greek_polybius(
    plaintext: str,
    *,
    polybius_shift: int,
    boustrophedon: bool,
    final_shift: int,
) -> list[dict[str, Any]]:
    """Encode uppercase plaintext (A-Z, I/J merged) into Greek numeral coordinate pairs."""
    grid = build_greek_polybius_grid(polybius_shift, boustrophedon)
    lookup: dict[str, tuple[int, int]] = {}
    for r in range(5):
        for c in range(5):
            lookup[grid[r][c]] = (r, c)
    pairs: list[dict[str, Any]] = []
    for ch in normalize_answer(plaintext):
        if "A" <= ch <= "Z":
            shifted_ch = _polybius_shift_char(ch, int(final_shift))
            r, c = lookup[shifted_ch]
            pairs.append({
                "row": r + 1,
                "col": c + 1,
                "greek": f"{GREEK_NUMERALS[r]}-{GREEK_NUMERALS[c]}",
            })
    return pairs


def decode_greek_polybius(
    pairs: list[dict[str, Any]],
    *,
    polybius_shift: int,
    boustrophedon: bool,
    final_shift: int,
) -> str:
    """Decode Greek numeral coordinate pairs back to uppercase plaintext."""
    grid = build_greek_polybius_grid(polybius_shift, boustrophedon)
    out: list[str] = []
    for item in pairs:
        r = int(item["row"]) - 1
        c = int(item["col"]) - 1
        inter = grid[r][c]
        out.append(_polybius_shift_char(inter, -int(final_shift)))
    return "".join(out)


# ---------------------------------------------------------------------------
# 2. Alchemy & Templar Pigpen Astrolabe
# ---------------------------------------------------------------------------
ALCHEMY_ASTROLABE_WORDS: tuple[str, ...] = (
    "AETHER",
    "SOLAR",
    "LUNAR",
    "CRYPT",
    "VAULT",
    "GRAIL",
    "CODEX",
    "SIGIL",
    "PRISM",
    "SPIRE",
    "OBELISK",
    "RUNIC",
)

_WALL_CW = {"T": "R", "R": "B", "B": "L", "L": "T"}
_WALL_ORDER = {"T": 0, "R": 1, "B": 2, "L": 3}
_DIR_CW = {"N": "E", "E": "S", "S": "W", "W": "N"}


def _canonical_walls(walls: str) -> str:
    return "".join(sorted(set(walls), key=lambda x: _WALL_ORDER[x]))


def rotate_pigpen_glyph(glyph: dict[str, Any], deg_cw: int) -> dict[str, Any]:
    """Rotate a Pigpen glyph dictionary clockwise by a multiple of 90 degrees."""
    steps = (int(deg_cw) // 90) % 4
    out = dict(glyph)
    if out["kind"] == "grid":
        w = str(out["walls"])
        for _ in range(steps):
            w = "".join(_WALL_CW[c] for c in w)
        out["walls"] = _canonical_walls(w)
    else:
        d = str(out["dir"])
        for _ in range(steps):
            d = _DIR_CW[d]
        out["dir"] = d
    return out


_PIGPEN_REV: dict[tuple[str, str, str, bool], str] = {
    (
        v["kind"],
        _canonical_walls(v["walls"]) if v["kind"] == "grid" else "",
        v.get("dir", ""),
        bool(v["dot"]),
    ): k
    for k, v in PIGPEN_TABLE.items()
}


def encode_alchemy_pigpen(
    plaintext: str,
    *,
    element_rot: int,
    stroke_shift: int,
    reverse_atbash: bool,
) -> list[dict[str, Any]]:
    """Encode uppercase A-Z text into element-rotated Templar/Pigpen runes."""
    step1 = caesar_shift_text(normalize_answer(plaintext), int(stroke_shift))
    step2 = atbash_transform(step1) if reverse_atbash else step1
    runes: list[dict[str, Any]] = []
    for idx, ch in enumerate(step2):
        if "A" <= ch <= "Z":
            base_g = PIGPEN_TABLE[ch]
            rot_g = rotate_pigpen_glyph(base_g, int(element_rot))
            runes.append({
                "index": idx + 1,
                "kind": rot_g["kind"],
                "walls": rot_g.get("walls", ""),
                "dir": rot_g.get("dir", ""),
                "dot": bool(rot_g["dot"]),
            })
    return runes


def decode_alchemy_pigpen(
    runes: list[dict[str, Any]],
    *,
    element_rot: int,
    stroke_shift: int,
    reverse_atbash: bool,
) -> str:
    """Decode element-rotated Pigpen runes back to uppercase plaintext."""
    ccw = (360 - (int(element_rot) % 360)) % 360
    chars: list[str] = []
    for r in runes:
        upright = rotate_pigpen_glyph(r, ccw)
        key = (
            upright["kind"],
            _canonical_walls(upright["walls"]) if upright["kind"] == "grid" else "",
            upright.get("dir", ""),
            bool(upright["dot"]),
        )
        chars.append(_PIGPEN_REV[key])
    mid = "".join(chars)
    if reverse_atbash:
        mid = atbash_transform(mid)
    return caesar_shift_text(mid, -int(stroke_shift))


# ---------------------------------------------------------------------------
# 3. Periodic Table & Optical Morse Telegraph
# ---------------------------------------------------------------------------
MORSE_DIGITS: dict[str, str] = {
    "0": "▬▬▬▬▬",
    "1": "●▬▬▬▬",
    "2": "●●▬▬▬",
    "3": "●●●▬▬",
    "4": "●●●●▬",
    "5": "●●●●●",
    "6": "▬●●●●",
    "7": "▬▬●●●",
    "8": "▬▬▬●●",
    "9": "▬▬▬▬●",
}
MORSE_DIGITS_REV: dict[str, str] = {v: k for k, v in MORSE_DIGITS.items()}

# IUPAC Periodic Table subset covering all puzzle elements + rich reference decoys
IUPAC_ELEMENTS: dict[int, tuple[str, str]] = {
    1: ("H", "氢"), 2: ("He", "氦"), 3: ("Li", "锂"), 4: ("Be", "铍"), 5: ("B", "硼"),
    6: ("C", "碳"), 7: ("N", "氮"), 8: ("O", "氧"), 9: ("F", "氟"), 10: ("Ne", "氖"),
    11: ("Na", "钠"), 12: ("Mg", "镁"), 13: ("Al", "铝"), 14: ("Si", "硅"), 15: ("P", "磷"),
    16: ("S", "硫"), 17: ("Cl", "氯"), 18: ("Ar", "氩"), 19: ("K", "钾"), 20: ("Ca", "钙"),
    22: ("Ti", "钛"), 24: ("Cr", "铬"), 26: ("Fe", "铁"), 27: ("Co", "钴"), 28: ("Ni", "镍"),
    29: ("Cu", "铜"), 30: ("Zn", "锌"), 32: ("Ge", "锗"), 33: ("As", "砷"), 34: ("Se", "硒"),
    35: ("Br", "溴"), 36: ("Kr", "氪"), 47: ("Ag", "银"), 49: ("In", "铟"), 50: ("Sn", "锡"),
    53: ("I", "碘"), 54: ("Xe", "氙"), 55: ("Cs", "铯"), 56: ("Ba", "钡"), 59: ("Pr", "镨"),
    62: ("Sm", "钐"), 67: ("Ho", "钬"), 74: ("W", "钨"), 75: ("Re", "铼"), 77: ("Ir", "铱"),
    78: ("Pt", "铂"), 79: ("Au", "金"), 80: ("Hg", "汞"), 82: ("Pb", "铅"), 88: ("Ra", "镭"),
    89: ("Ac", "锕"), 92: ("U", "铀"),
}

PERIODIC_WORD_BANK: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("PRISM", (59, 53, 62)),
    ("OPTICS", (8, 78, 53, 55)),
    ("SPHERE", (16, 15, 2, 75)),
    ("BEACON", (4, 89, 8, 7)),
    ("CARBON", (6, 18, 5, 8, 7)),
    ("GENIUS", (32, 28, 92, 16)),
    ("COSMIC", (27, 62, 53, 6)),
    ("FUSION", (9, 92, 14, 8, 7)),
    ("BRAIN", (5, 88, 49)),
    ("ARCHON", (18, 6, 67, 7)),
    ("IRONIC", (77, 8, 28, 6)),
    ("SCALAR", (16, 6, 13, 18)),
)

_SYM_TO_Z: dict[str, int] = {sym.upper(): z for z, (sym, _) in IUPAC_ELEMENTS.items()}


def _spell_word_with_elements(word: str) -> tuple[int, ...] | None:
    """Attempt to decompose an arbitrary uppercase English word into IUPAC atomic numbers."""
    target = normalize_answer(word)
    for w, zs in PERIODIC_WORD_BANK:
        if w == target:
            return zs
    memo: dict[int, tuple[int, ...] | None] = {}

    def dfs(i: int) -> tuple[int, ...] | None:
        if i == len(target):
            return ()
        if i in memo:
            return memo[i]
        for length in (2, 1):
            if i + length <= len(target):
                chunk = target[i : i + length]
                if chunk in _SYM_TO_Z:
                    rest = dfs(i + length)
                    if rest is not None:
                        memo[i] = (_SYM_TO_Z[chunk],) + rest
                        return memo[i]
        memo[i] = None
        return None

    return dfs(0)


def encode_periodic_morse(
    atomic_numbers: tuple[int, ...] | list[int],
    *,
    delta: int,
    reversed_stream: bool,
) -> list[dict[str, Any]]:
    """Shift IUPAC atomic numbers by `delta`, optionally reverse order, and encode digits as Morse."""
    seq = [int(z) + int(delta) for z in atomic_numbers]
    if reversed_stream:
        seq.reverse()
    tokens: list[dict[str, Any]] = []
    for idx, num in enumerate(seq):
        digits_morse = [MORSE_DIGITS[d] for d in str(num)]
        tokens.append({
            "index": idx + 1,
            "digits": digits_morse,
        })
    return tokens


def decode_periodic_morse(
    morse_tokens: list[dict[str, Any]],
    *,
    delta: int,
    reversed_stream: bool,
) -> str:
    """Decode Morse light-pulse tokens back into the IUPAC element-spelled word."""
    nums: list[int] = []
    for tok in morse_tokens:
        raw_str = "".join(MORSE_DIGITS_REV[d] for d in tok["digits"])
        nums.append(int(raw_str))
    if reversed_stream:
        nums.reverse()
    symbols: list[str] = []
    for n in nums:
        z = n - int(delta)
        if z not in IUPAC_ELEMENTS:
            return f"?{z}"
        symbols.append(IUPAC_ELEMENTS[z][0].upper())
    return "".join(symbols)


# ---------------------------------------------------------------------------
# 4. Oriental Bagua & Gan-Zhi Architectural Compass
# ---------------------------------------------------------------------------
HEAVENLY_STEMS_6: tuple[str, ...] = ("甲", "乙", "丙", "丁", "戊", "己")
EARTHLY_BRANCHES_6: tuple[str, ...] = ("子", "丑", "寅", "卯", "辰", "巳")

ORIENTAL_IDIOMS: tuple[str, ...] = (
    "飞檐走壁",
    "雕梁画栋",
    "琼楼玉宇",
    "金碧辉煌",
    "亭台楼阁",
    "曲径通幽",
    "水天一色",
    "格物致知",
    "饮水思源",
    "思源致远",
)

ORIENTAL_CHAR_POOL: str = (
    "飞檐走壁雕梁画栋琼楼玉宇金碧辉煌亭台楼阁曲径通幽水天一色格物致知饮思源远"
    "星斗玄黄宫阙廊桥拱门窗棂轩榭石阶钟鼓楼台风云月影"
)


def build_oriental_matrix(idiom: str, rng: random.Random) -> list[list[str]]:
    """Build a 6x6 unique-character architectural matrix containing all 4 idiom chars."""
    chars = list(idiom)
    seen = set(chars)
    for ch in ORIENTAL_CHAR_POOL:
        if len(chars) >= 36:
            break
        if ch not in seen:
            chars.append(ch)
            seen.add(ch)
    rng.shuffle(chars)
    return [chars[r * 6 : (r + 1) * 6] for r in range(6)]


def encode_oriental_bagua(
    idiom: str,
    matrix: list[list[str]],
    *,
    dr: int,
    dc: int,
    direction: int,
) -> list[dict[str, Any]]:
    """Encode a 4-character idiom into 4 Gan-Zhi seal coordinates shifted by (dr, dc) * direction."""
    pos: dict[str, tuple[int, int]] = {}
    for r in range(6):
        for c in range(6):
            pos[matrix[r][c]] = (r, c)
    seals: list[dict[str, Any]] = []
    sgn = 1 if int(direction) >= 0 else -1
    for idx, ch in enumerate(idiom):
        r0, c0 = pos[ch]
        r_enc = (r0 + sgn * int(dr)) % 6
        c_enc = (c0 + sgn * int(dc)) % 6
        seals.append({
            "index": idx + 1,
            "row": r_enc,
            "col": c_enc,
            "stem": HEAVENLY_STEMS_6[r_enc],
            "branch": EARTHLY_BRANCHES_6[c_enc],
            "label": f"{HEAVENLY_STEMS_6[r_enc]}{EARTHLY_BRANCHES_6[c_enc]}",
        })
    return seals


def decode_oriental_bagua(
    seals: list[dict[str, Any]],
    matrix: list[list[str]],
    *,
    dr: int,
    dc: int,
    direction: int,
) -> str:
    """Decode 4 Gan-Zhi seal coordinates back into the 4-character idiom."""
    sgn = 1 if int(direction) >= 0 else -1
    out: list[str] = []
    for s in seals:
        r_enc = int(s["row"])
        c_enc = int(s["col"])
        r0 = (r_enc - sgn * int(dr)) % 6
        c0 = (c_enc - sgn * int(dc)) % 6
        out.append(matrix[r0][c0])
    return "".join(out)


def _get_profile(analysis: dict[str, Any]) -> dict[str, Any]:
    prof = analysis.get("_multifeature")
    if isinstance(prof, dict) and "grid" in prof and "symmetry" in prof:
        return prof
    return extract_multifeature_profile(
        analysis.get("_image_bgr"),
        analysis=analysis,
        wireframe_lines=analysis.get("_wireframe_lines"),
        glyph_match=analysis.get("glyph_match"),
    )


# ---------------------------------------------------------------------------
# CipherPlugin Implementations
# ---------------------------------------------------------------------------
class GreekPolybiusManuscriptCipher(CipherPlugin):
    name = "greek_polybius_manuscript"
    mode = "grand_synthesis"
    display_name = "亚历山大失落手稿"
    badge_en = "GREEK POLYBIUS DOSSIER"
    description = "融合建筑窗格行列移位、对称破缺牛耕式反转与消失点九宫退位，破译古希腊波利比奥斯密文"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        prof = _get_profile(analysis)
        rows = int(prof["grid"]["rows"])
        cols = int(prof["grid"]["cols"])
        break_side = str(prof["symmetry"]["break_side"])
        vp_zone = int(prof["perspective"]["vp_zone"])
        vp_label = str(prof["perspective"]["vp_zone_label"])

        polybius_shift = (rows + cols) % 25
        if polybius_shift == 0:
            polybius_shift = 5
        boustrophedon = break_side == "left"
        final_shift = (vp_zone % 7) + 1  # 1..7

        if secret and any("A" <= c <= "Z" for c in normalize_answer(secret)):
            answer = "".join("I" if c == "J" else c for c in normalize_answer(secret) if "A" <= c <= "Z")
        else:
            answer = GREEK_MANUSCRIPT_WORDS[rng.randrange(len(GREEK_MANUSCRIPT_WORDS))]

        pairs = encode_greek_polybius(
            answer,
            polybius_shift=polybius_shift,
            boustrophedon=boustrophedon,
            final_shift=final_shift,
        )
        decoded_check = decode_greek_polybius(
            pairs,
            polybius_shift=polybius_shift,
            boustrophedon=boustrophedon,
            final_shift=final_shift,
        )
        if decoded_check != answer:
            raise RuntimeError(f"Polybius round-trip mismatch: {decoded_check} != {answer}")

        riddle_body = (
            "这份残缺的古希腊建筑师手稿上，留着一组以希腊数字（Α=1 至 Ε=5）刻写的波利比奥斯双坐标密文。\n"
            "请直接观察上方实景照片中的「金色建筑师测绘叠加层」，读取三重无歧义几何标注：\n"
            "① 数清金色测绘框内的格子行数（R）与列数（C），将 25 字母方阵（I/J 合并）整体左移 S = (R + C) mod 25 格；\n"
            "② 看清朱红破缺取景圈（○）落在虚线中轴的哪一侧：若在左翼（阴 ☽），方阵偶数行（Β、Δ）须依古希腊「牛耕式」自右向左倒读；若在右翼（阳 ☉），各行皆顺读；\n"
            "③ 看清透视汇聚的金色八芒星准星（✦）落在虚线九宫格的第几格 Z（左上=1…正中=5…右下=9），将查得的每个字母在 25 字母表上逆向退回 K = (Z mod 7) + 1 位。"
        )
        hints = [
            "微光提示：不用盲猜照片细节——直接观察照片上的金色测绘线框：① 数清金色网格框的行数与列数；② 看朱红圆圈在虚线中轴的左翼还是右翼；③ 看金色星标 ✦ 落在九宫格第几格。",
            "破局提示：展开下方《古希腊波利比奥斯 5×5 参考图鉴》，输入你数出的 S=R+C，若红圈在左翼则勾选「牛耕式倒读」；查出希腊坐标对应的中间字母后，再按 25 字母表全部逆退 K=(Z mod 7)+1 位。",
            f"实景测绘参数（明示）：金色测绘网格为 {rows}行 × {cols}列（移位 S={polybius_shift}）；朱红破缺圈位于「{'左翼·阴☽（偶数行牛耕式倒读）' if boustrophedon else '右翼·阳☉（全表正序顺读）'}」；金色星标落于九宫格第 {vp_zone} 格（{vp_label}，退位步长 K={final_shift}）。请结合下方参考表完成最终破译！",
        ]
        solution_steps = [
            f"1. 数清照片金色测绘框内的 {rows}×{cols} 网格，得方阵移位 S = ({rows}+{cols}) mod 25 = {polybius_shift}。",
            f"2. 观察朱红破缺圈位于中轴 {'左翼（阴 ☽，Β/Δ 行牛耕式倒读）' if boustrophedon else '右翼（阳 ☉，各行正序）'}。",
            f"3. 依希腊数字对 {', '.join(p['greek'] for p in pairs)} 查移位后的 5×5 波利比奥斯方阵，得中间字母串。",
            f"4. 观察金色星标 ✦ 落于九宫格第 {vp_zone} 格（{vp_label}），计算 K = ({vp_zone} mod 7) + 1 = {final_shift}，各字母在 25 字母表逆退 {final_shift} 位得「{answer}」。",
        ]

        return {
            "submode": "grand_synthesis_greek_polybius",
            "riddle_title": "亚历山大建筑师的失落手稿",
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "grand_synthesis",
                "subtype": "greek_polybius",
                "pairs": pairs,
                "greek_numerals": list(GREEK_NUMERALS),
                "polybius_alphabet": POLYBIUS_ALPHABET,
                "survey_overlay": {
                    "grid_rows": rows,
                    "grid_cols": cols,
                    "bbox_norm": list(prof["grid"].get("bbox_norm") or [0.18, 0.20, 0.82, 0.80]),
                    "axis_x": float(prof["symmetry"].get("axis_x", 0.50)),
                    "break_pt_norm": list(prof["symmetry"].get("break_pt_norm") or [0.72, 0.48]),
                    "vp_norm": list(prof["perspective"].get("vp_norm") or [0.50, 0.44]),
                },
                "feature_clues": [
                    {"icon": "⊞", "title": "维度一 · 金色测绘网格", "desc": "数清照片金色框内的行数 R 与列数 C，算移位 S = (R + C) mod 25"},
                    {"icon": "⚖", "title": "维度二 · 朱红破缺取景圈", "desc": "红圈在中轴左翼（阴 ☽）→ 偶数行 Β/Δ 倒读；右翼（阳 ☉）→ 顺读"},
                    {"icon": "✦", "title": "维度三 · 金色八芒星准星", "desc": "看清准星 ✦ 落在九宫格第几格 Z（1~9），查得字母逆退 K = (Z mod 7) + 1 位"},
                ],
                "photo_metrics_hidden_for_audit": {
                    "rows": rows,
                    "cols": cols,
                    "polybius_shift": polybius_shift,
                    "break_side": break_side,
                    "boustrophedon": boustrophedon,
                    "vp_zone": vp_zone,
                    "final_shift": final_shift,
                },
            },
            "hint": hints[2],
            "hints": hints,
            "answer": answer,
            "solution_steps": solution_steps,
        }


class AlchemyPigpenAstrolabeCipher(CipherPlugin):
    name = "alchemy_pigpen_astrolabe"
    mode = "grand_synthesis"
    display_name = "中世纪炼金星盘暗码"
    badge_en = "ALCHEMY PIGPEN ASTROLABE"
    description = "融合建筑倾角四元素相位旋转、对称破缺阿特巴什镜像与建筑象形笔画移位，破译圣殿猪圈符文"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        prof = _get_profile(analysis)
        elem = prof["circle_angle"]["element"]
        element_rot = int(elem["rot"])
        dom_angle = float(prof["circle_angle"]["dominant_angle_deg"])
        break_side = str(prof["symmetry"]["break_side"])
        reverse_atbash = break_side == "left"
        glyph_char = str(prof["glyph"]["char"])
        stroke_shift = int(prof["glyph"]["stroke_count"])

        if secret and any("A" <= c <= "Z" for c in normalize_answer(secret)):
            answer = "".join(c for c in normalize_answer(secret) if "A" <= c <= "Z")
        else:
            answer = ALCHEMY_ASTROLABE_WORDS[rng.randrange(len(ALCHEMY_ASTROLABE_WORDS))]

        runes = encode_alchemy_pigpen(
            answer,
            element_rot=element_rot,
            stroke_shift=stroke_shift,
            reverse_atbash=reverse_atbash,
        )
        decoded_check = decode_alchemy_pigpen(
            runes,
            element_rot=element_rot,
            stroke_shift=stroke_shift,
            reverse_atbash=reverse_atbash,
        )
        if decoded_check != answer:
            raise RuntimeError(f"Alchemy Pigpen round-trip mismatch: {decoded_check} != {answer}")

        riddle_body = (
            "石碑上刻着一排源自中世纪圣殿骑士团的「猪圈暗码（Pigpen）」符文，但所有符文都已被建筑自身的炼金星盘扭转。\n"
            "请直接读取上方实景照片「炼金星盘测绘层」上的三重清晰标注：\n"
            "① 看清照片中央星盘的金色指针指向哪一炼金元素扇区：🜂火(0°)、🜁风(90°)、🜄水(180°)、🜃土(270°)，将每个石碑符文逆时针转回对应角度后查猪圈图鉴；\n"
            "② 看清朱红破缺取景圈（○）落在虚线中轴的哪一侧：若在左翼（阴 ☽），须对读出的字母施加阿特巴什镜像（A↔Z, B↔Y…）；若在右翼（阳 ☉），保持原字母不变；\n"
            "③ 读取照片右上角由建筑青金骨架提炼出的「建筑象形印章汉字」，数清其标准笔画数 N，将每个字母在 26 字母表上向前逆推 N 位，即得圣殿密语。"
        )
        hints = [
            "微光提示：不用肉眼瞎猜角度或字形——直接看照片中央星盘指针指着哪个炼金元素符号、朱红圆圈在中轴哪一侧，以及右上角象形印章汉字共有几画。",
            "破局提示：展开下方《圣殿猪圈四宫图鉴》与《四元素相位 / Atbash 对照表》，按「逆时针回转元素角 → 查猪圈表 → 按红圈左右决定是否 A↔Z 镜像 → 减去象形印章笔画数 N」四步即可无歧义破译。",
            f"实景测绘参数（明示）：星盘指针指向炼金元素「{elem['symbol']} {elem['zh']}（符文已顺时针旋转 {element_rot}°，请逆时针转回 {element_rot}°）」；朱红破缺圈位于「{'左翼·阴☽（需执行 A↔Z 镜像）' if reverse_atbash else '右翼·阳☉（无需镜像）'}」；象形印章为「{glyph_char}」（标准笔画数 N={stroke_shift}，最后退位 -{stroke_shift}）。",
        ]
        solution_steps = [
            f"1. 读取照片星盘指针指向炼金元素 {elem['symbol']}{elem['zh']}（{element_rot}°），将所有猪圈符文逆时针转回 {element_rot}° 并查猪圈图鉴。",
            f"2. 观察朱红破缺圈位于中轴 {'左翼（阴 ☽），执行阿特巴什镜像 A↔Z' if reverse_atbash else '右翼（阳 ☉），保持字母不变'}。",
            f"3. 读取建筑象形印章「{glyph_char}」，标准笔画数 N={stroke_shift}，各字母在 26 字母表逆退 {stroke_shift} 位得「{answer}」。",
        ]

        return {
            "submode": "grand_synthesis_alchemy_pigpen",
            "riddle_title": "中世纪炼金星盘与圣殿暗码",
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "grand_synthesis",
                "subtype": "alchemy_pigpen",
                "runes": runes,
                "survey_overlay": {
                    "dominant_angle_deg": dom_angle,
                    "axis_x": float(prof["symmetry"].get("axis_x", 0.50)),
                    "break_pt_norm": list(prof["symmetry"].get("break_pt_norm") or [0.72, 0.48]),
                    "glyph_char": glyph_char,
                    "skeleton_segments_norm": list(prof["glyph"].get("skeleton_segments_norm") or []),
                },
                "feature_clues": [
                    {"icon": "🜂", "title": "维度一 · 星盘元素指针", "desc": "看照片星盘指针指向 🜂火0° / 🜁风90° / 🜄水180° / 🜃土270°，将符文逆时针扶正"},
                    {"icon": "☽", "title": "维度二 · 朱红破缺取景圈", "desc": "红圈在中轴左翼（阴 ☽）→ Atbash 镜像 (A↔Z)；右翼（阳 ☉）→ 保持不变"},
                    {"icon": "笔", "title": "维度三 · 建筑象形印章", "desc": "数清照片右上角象形印章汉字的笔画数 N，各字母逆退 N 位"},
                ],
                "photo_metrics_hidden_for_audit": {
                    "dominant_angle_deg": dom_angle,
                    "element": elem,
                    "element_rot": element_rot,
                    "break_side": break_side,
                    "reverse_atbash": reverse_atbash,
                    "glyph_char": glyph_char,
                    "stroke_shift": stroke_shift,
                },
            },
            "hint": hints[2],
            "hints": hints,
            "answer": answer,
            "solution_steps": solution_steps,
        }


class PeriodicMorseTelegraphCipher(CipherPlugin):
    name = "periodic_morse_telegraph"
    mode = "grand_synthesis"
    display_name = "元素周期表与光频密电"
    badge_en = "IUPAC MORSE TELEGRAPH"
    description = "融合透视消失点九宫、空间景深层数、窗格行数偏移与对称逆序规则，由摩斯光码还原化学元素拼词"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        prof = _get_profile(analysis)
        rows = int(prof["grid"]["rows"])
        vp_zone = int(prof["perspective"]["vp_zone"])
        vp_label = str(prof["perspective"]["vp_zone_label"])
        depth_layers = int(prof["perspective"]["depth_layers"])
        break_side = str(prof["symmetry"]["break_side"])
        reversed_stream = break_side == "left"
        delta = vp_zone + depth_layers + rows

        chosen_word: str
        chosen_zs: tuple[int, ...]
        if secret:
            decomp = _spell_word_with_elements(secret)
            if decomp is not None:
                chosen_word = normalize_answer(secret)
                chosen_zs = decomp
            else:
                chosen_word, chosen_zs = PERIODIC_WORD_BANK[rng.randrange(len(PERIODIC_WORD_BANK))]
        else:
            chosen_word, chosen_zs = PERIODIC_WORD_BANK[rng.randrange(len(PERIODIC_WORD_BANK))]

        tokens = encode_periodic_morse(
            chosen_zs,
            delta=delta,
            reversed_stream=reversed_stream,
        )
        decoded_check = decode_periodic_morse(
            tokens,
            delta=delta,
            reversed_stream=reversed_stream,
        )
        if decoded_check != chosen_word:
            raise RuntimeError(f"Periodic Morse mismatch: {decoded_check} != {chosen_word}")

        riddle_body = (
            "建筑顶部的信号灯塔截获了一段由明暗点划（● / ▬）构成的国际摩斯数字密电，但频段被建筑的空间参数抬高了。\n"
            "请直接观察上方实景照片中的「光学测绘叠加层」，读取全部无歧义标定：\n"
            "① 先用国际摩斯数字表（0~9）将每组信号灯译为十进制整数；\n"
            "② 看清朱红破缺取景圈（○）落在虚线中轴的哪一侧：若在左翼（阴 ☽），整段密电系逆序发射，须先将整数序列首尾颠倒；若在右翼（阳 ☉），保持原顺序；\n"
            "③ 计算空间频偏 Δ = 金色星标 ✦ 所在九宫格编号 Z（1~9）+ 照片上青色景深菱形标点（◆）的个数 D + 照片左侧金色楼层刻度标尺的层数 R，将每个整数减去 Δ，即得真实化学元素的原子序数（IUPAC）！按顺序拼合元素符号即得密语。"
        )
        hints = [
            "微光提示：直接从照片测绘层读数——① 金色星标 ✦ 在九宫格第几格（Z）；② 数清青色菱形标点 ◆ 有几个（D）；③ 数清左侧金色横向刻度有几层（R）；④ 红圈在中轴哪一侧决定是否倒序。",
            "破局提示：展开下方《国际摩斯数字表》与《元素周期表速查卡》，先译出每组数字；若红圈在左翼则倒排序列；全部减去 Δ=Z+D+R 后查出对应元素符号（如 Pr+I+Sm = PRISM）拼成英文词。",
            f"实景测绘参数（明示）：金色星标落于九宫格第 {vp_zone} 格（{vp_label}），青色景深菱形 D={depth_layers} 个，金色楼层刻度 R={rows} 层 → 总频偏 Δ = {vp_zone}+{depth_layers}+{rows} = {delta}；朱红破缺圈位于「{'左翼·阴☽（请先将整串数字序列首尾倒序！）' if reversed_stream else '右翼·阳☉（保持正序读取）'}」。请减去 {delta} 后对照元素周期表拼出英文词！",
        ]
        sym_chain = " + ".join(f"{z}({IUPAC_ELEMENTS[z][0]})" for z in chosen_zs)
        solution_steps = [
            "1. 对照国际摩斯数字表，将每组点划信号灯译为十进制整数序列。",
            f"2. 观察照片朱红破缺圈位于中轴 {'左翼（阴 ☽），将整数序列首尾倒排' if reversed_stream else '右翼（阳 ☉），保持原序'}。",
            f"3. 从测绘叠加层读出 Z={vp_zone}、菱形标点 D={depth_layers}、楼层刻度 R={rows}，得 Δ = {delta}，逐一减去 {delta} 得原子序数序列：{sym_chain}。",
            f"4. 按顺序拼合化学元素符号，得到最终通关词「{chosen_word}」。",
        ]

        ref_elements = sorted(
            [{"z": z, "sym": sym, "zh": zh} for z, (sym, zh) in IUPAC_ELEMENTS.items()],
            key=lambda x: x["z"],
        )

        return {
            "submode": "grand_synthesis_periodic_morse",
            "riddle_title": "元素周期表与光频密电",
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "grand_synthesis",
                "subtype": "periodic_morse",
                "tokens": tokens,
                "morse_digits": MORSE_DIGITS,
                "reference_elements": ref_elements,
                "survey_overlay": {
                    "vp_norm": list(prof["perspective"].get("vp_norm") or [0.50, 0.44]),
                    "depth_markers_norm": list(prof["perspective"].get("depth_markers_norm") or [[0.28, 0.78], [0.38, 0.62], [0.46, 0.50]]),
                    "grid_rows": rows,
                    "bbox_norm": list(prof["grid"].get("bbox_norm") or [0.18, 0.20, 0.82, 0.80]),
                    "axis_x": float(prof["symmetry"].get("axis_x", 0.50)),
                    "break_pt_norm": list(prof["symmetry"].get("break_pt_norm") or [0.72, 0.48]),
                },
                "feature_clues": [
                    {"icon": "⚡", "title": "维度一 · 摩斯光码译数", "desc": "将每组 ● / ▬ 灯光序列按国际摩斯数字表译为十进制数"},
                    {"icon": "⚖", "title": "维度二 · 朱红破缺取景圈", "desc": "红圈在中轴左翼（阴 ☽）→ 整段数字序列倒排；右翼（阳 ☉）→ 正序"},
                    {"icon": "⚛", "title": "维度三 · 测绘空间频偏 Δ", "desc": "Δ = 星标九宫 Z + 青色菱形个数 D + 金色楼层刻度 R；减 Δ 后查元素表拼词"},
                ],
                "photo_metrics_hidden_for_audit": {
                    "vp_zone": vp_zone,
                    "depth_layers": depth_layers,
                    "rows": rows,
                    "delta": delta,
                    "break_side": break_side,
                    "reversed_stream": reversed_stream,
                    "atomic_numbers": list(chosen_zs),
                },
            },
            "hint": hints[2],
            "hints": hints,
            "answer": chosen_word,
            "solution_steps": solution_steps,
        }


class OrientalBaguaArchitectureCipher(CipherPlugin):
    name = "oriental_bagua_architecture"
    mode = "grand_synthesis"
    display_name = "东方营造星宿罗盘"
    badge_en = "ORIENTAL GAN-ZHI COMPASS"
    description = "融合建筑象形笔画、窗格行数、主轴钟点、消失点罗盘方位与对称阴阳顺逆，破译六宫干支星宿印章"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        prof = _get_profile(analysis)
        glyph_char = str(prof["glyph"]["char"])
        stroke_count = int(prof["glyph"]["stroke_count"])
        rows = int(prof["grid"]["rows"])
        clock_hour = int(prof["circle_angle"]["clock_hour"])
        compass_idx = int(prof["perspective"]["compass_idx"])
        compass_label = str(prof["perspective"]["compass_label"])
        break_side = str(prof["symmetry"]["break_side"])
        direction = 1 if break_side == "right" else -1

        dr = ((stroke_count + rows) % 5) + 1  # 1..5
        dc = ((clock_hour + compass_idx) % 2) + 1  # 1..2 (never 3, guarantees +dc != -dc mod 6)

        if secret and len(secret.strip()) == 4 and all("\u4e00" <= ch <= "\u9fff" for ch in secret.strip()):
            answer = secret.strip()
        else:
            answer = ORIENTAL_IDIOMS[rng.randrange(len(ORIENTAL_IDIOMS))]

        matrix = build_oriental_matrix(answer, rng)
        seals = encode_oriental_bagua(answer, matrix, dr=dr, dc=dc, direction=direction)
        decoded_check = decode_oriental_bagua(seals, matrix, dr=dr, dc=dc, direction=direction)
        if decoded_check != answer:
            raise RuntimeError(f"Oriental Bagua mismatch: {decoded_check} != {answer}")

        riddle_body = (
            "古籍《营造法式》残页上钤有四枚朱砂干支印章（行坐标为天干 甲0~己5，列坐标为地支 子0~巳5），"
            "每枚印章皆按建筑的「星宿测绘叠加层」在六宫矩阵中发生了星移斗转。\n"
            "请直接读取上方实景照片叠加层上的三重清晰标注：\n"
            "① 天干行移步长 dr = ((右上角建筑象形印章笔画数 + 左侧金色楼层刻度层数 R) mod 5) + 1；\n"
            "② 地支列移步长 dc = ((中央罗盘金色长针所指钟点 1~12 + 朱红方位星标所指八方序数 0~7) mod 2) + 1；\n"
            "③ 看清朱红破缺取景圈（○）在中轴哪一侧：若在右翼（阳 ☉），四枚印章在 6×6 矩阵中按「行减 dr、列减 dc（模 6 循环）」逆回原位；若在左翼（阴 ☽），按「行加 dr、列加 dc（模 6 循环）」顺归原位，连读四字即得营造吉语！"
        )
        hints = [
            "微光提示：所有实景参数都已直观刻画在照片测绘层上——看右上角象形印章笔画、数左侧金色层数刻度、读中央罗盘长针钟点与朱红方位星，以及破缺圈在中轴哪一侧。",
            "破局提示：展开下方《6×6 东方星宿干支矩阵》与《八方罗盘序数表》，算出 dr 和 dc 后，按红圈在右翼（减）或左翼（加）将四枚印章模 6 循环移位，即可读出四字成语。",
            f"实景测绘参数（明示）：象形印章「{glyph_char}」（{stroke_count}画）+ 左侧楼层刻度 R={rows} → dr = {dr}；罗盘长针指向 {clock_hour}点 + 朱红方位星指「{compass_label}」（序数 {compass_idx}）→ dc = {dc}；朱红破缺圈位于「{'右翼·阳☉（每枚印章行减 ' + str(dr) + '、列减 ' + str(dc) + '，模6循环）' if direction > 0 else '左翼·阴☽（每枚印章行加 ' + str(dr) + '、列加 ' + str(dc) + '，模6循环）'}」。",
        ]
        solution_steps = [
            f"1. 读取照片象形印章「{glyph_char}」({stroke_count}画)与左侧楼层刻度 R={rows}，得天干行步长 dr = (({stroke_count}+{rows}) mod 5) + 1 = {dr}。",
            f"2. 读取照片罗盘长针钟点 {clock_hour} 与朱红方位星「{compass_label}」(序数 {compass_idx})，得地支列步长 dc = (({clock_hour}+{compass_idx}) mod 2) + 1 = {dc}。",
            f"3. 观察朱红破缺圈位于中轴 {'右翼（阳 ☉，行减 dr、列减 dc 模 6）' if direction > 0 else '左翼（阴 ☽，行加 dr、列加 dc 模 6）'}。",
            f"4. 将四枚朱砂印章 {', '.join(s['label'] for s in seals)} 在 6×6 星宿矩阵中归位，依次读出四字成语「{answer}」。",
        ]

        return {
            "submode": "grand_synthesis_oriental_bagua",
            "riddle_title": "东方营造法式与星宿罗盘",
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "grand_synthesis",
                "subtype": "oriental_bagua",
                "seals": seals,
                "stems": list(HEAVENLY_STEMS_6),
                "branches": list(EARTHLY_BRANCHES_6),
                "matrix": matrix,
                "compass_labels": list(COMPASS_8),
                "survey_overlay": {
                    "glyph_char": glyph_char,
                    "skeleton_segments_norm": list(prof["glyph"].get("skeleton_segments_norm") or []),
                    "grid_rows": rows,
                    "bbox_norm": list(prof["grid"].get("bbox_norm") or [0.18, 0.20, 0.82, 0.80]),
                    "clock_hour": clock_hour,
                    "compass_idx": compass_idx,
                    "axis_x": float(prof["symmetry"].get("axis_x", 0.50)),
                    "break_pt_norm": list(prof["symmetry"].get("break_pt_norm") or [0.72, 0.48]),
                },
                "feature_clues": [
                    {"icon": "干", "title": "维度一 · 象形印章与刻度 (dr)", "desc": "dr = ((右上角象形印章笔画 + 左侧金色刻度层数 R) mod 5) + 1"},
                    {"icon": "支", "title": "维度二 · 实景星宿罗盘 (dc)", "desc": "dc = ((金色长针钟点 1~12 + 朱红方位星序数 0~7) mod 2) + 1"},
                    {"icon": "☯", "title": "维度三 · 朱红破缺取景圈", "desc": "红圈在右翼（阳 ☉）→ 减 (dr,dc)；左翼（阴 ☽）→ 加 (dr,dc) 模 6"},
                ],
                "photo_metrics_hidden_for_audit": {
                    "glyph_char": glyph_char,
                    "stroke_count": stroke_count,
                    "rows": rows,
                    "clock_hour": clock_hour,
                    "compass_idx": compass_idx,
                    "break_side": break_side,
                    "direction": direction,
                    "dr": dr,
                    "dc": dc,
                },
            },
            "hint": hints[2],
            "hints": hints,
            "answer": answer,
            "solution_steps": solution_steps,
        }


GRAND_SYNTHESIS_CIPHERS: tuple[CipherPlugin, ...] = (
    GreekPolybiusManuscriptCipher(),
    AlchemyPigpenAstrolabeCipher(),
    PeriodicMorseTelegraphCipher(),
    OrientalBaguaArchitectureCipher(),
)

__all__ = [
    "ALCHEMY_ASTROLABE_WORDS",
    "EARTHLY_BRANCHES_6",
    "GRAND_SYNTHESIS_CIPHERS",
    "GREEK_MANUSCRIPT_WORDS",
    "GREEK_NUMERALS",
    "HEAVENLY_STEMS_6",
    "IUPAC_ELEMENTS",
    "MORSE_DIGITS",
    "ORIENTAL_IDIOMS",
    "PERIODIC_WORD_BANK",
    "POLYBIUS_ALPHABET",
    "AlchemyPigpenAstrolabeCipher",
    "GreekPolybiusManuscriptCipher",
    "OrientalBaguaArchitectureCipher",
    "PeriodicMorseTelegraphCipher",
    "build_greek_polybius_grid",
    "build_oriental_matrix",
    "decode_alchemy_pigpen",
    "decode_greek_polybius",
    "decode_oriental_bagua",
    "decode_periodic_morse",
    "encode_alchemy_pigpen",
    "encode_greek_polybius",
    "encode_oriental_bagua",
    "encode_periodic_morse",
    "rotate_pigpen_glyph",
]
