"""Two-layer chained puzzle wrapper for `--difficulty hard`."""
from __future__ import annotations

import random
from typing import Any

from .base import caesar_shift_text, normalize_answer, pick_default_secret

HARD_LAYER2_WORDS = [
    "LABYRINTH", "OBSERVATORY", "ARCHITECT", "PALIMPSEST",
    "MERIDIAN", "CHRONICLE", "CATHEDRAL", "CITADEL",
    "ASTROLOBE", "SOLSTICE", "PAVILION", "COLOSSUS",
]

HANZI_KEYSTRIP_FILLERS = list("山水门田日月木火土金石桥塔楼廊阁窗影光风")


def _derive_layer2_shift(layer1_key: str, rng: random.Random) -> tuple[int, str, dict[str, Any]]:
    """Derive a 100% hand-computable Caesar shift k2 (1..25) from layer1_key."""
    clean = normalize_answer(layer1_key)
    # Case 1: Pure digits or digit-separated code (e.g., "8-4-0" or "92")
    digits = [int(ch) for ch in clean if ch.isdigit()]
    if digits and not any("A" <= ch <= "Z" for ch in clean):
        raw_sum = sum(digits)
        k2 = (raw_sum % 23) + 2
        rule = f"将第一层求得数字密码的各位数字相加（得 S），计算第二层凯撒偏移量 K₂ = (S mod 23) + 2"
        return k2, rule, {"key_mode": "digit_sum", "formula": "K₂ = (各位数字之和 mod 23) + 2"}

    # Case 2: Starts with ASCII letter (e.g., "BABEL", "NORTH", "VALDRADA")
    ascii_letters = [ch for ch in clean if "A" <= ch <= "Z"]
    if ascii_letters:
        first_val = ord(ascii_letters[0]) - ord("A") + 1
        k2 = ((first_val + len(ascii_letters)) % 23) + 2
        rule = (
            "取第一层明文密码的首字母序号（A=1, B=2, ..., Z=26）加上第一层密码字母总数 L，"
            "按公式 K₂ = ((首字母序号 + L) mod 23) + 2 得到第二层凯撒偏移量"
        )
        return k2, rule, {
            "key_mode": "letter_a1z26",
            "formula": "K₂ = ((首字母A1Z26 + 字母长度L) mod 23) + 2",
        }

    # Case 3: Chinese glyph answer (e.g., "思", "门", "旦") -> embed in a 6-character literary keystrip!
    key_char = clean[0] if clean else "门"
    fillers = [ch for ch in HANZI_KEYSTRIP_FILLERS if ch != key_char]
    rng.shuffle(fillers)
    strip = fillers[:5]
    pos_idx = rng.randrange(6)  # 0..5 -> 1-based position 1..6
    strip.insert(pos_idx, key_char)
    pos_1based = pos_idx + 1
    k2 = pos_1based * 3 + 1  # 4, 7, 10, 13, 16, 19
    rule = (
        f"在下方 6 字密钥标尺「{' · '.join(f'{i+1}:{ch}' for i, ch in enumerate(strip))}」中"
        "找出第一层解出的汉字所在序号 P（1~6），计算第二层凯撒偏移量 K₂ = P × 3 + 1"
    )
    return k2, rule, {
        "key_mode": "hanzi_keystrip",
        "keystrip": [{"pos": i + 1, "char": ch} for i, ch in enumerate(strip)],
        "formula": "K₂ = P × 3 + 1",
    }


def apply_hard_layer(
    core: dict[str, Any],
    mode: str,
    literature: dict[str, Any],
    secret: str | None,
    rng: random.Random,
) -> dict[str, Any]:
    """Wrap any base cipher output into a two-layer chained puzzle (Layer 1 -> K2 -> Layer 2)."""
    layer1_key = str(core["answer"])
    # Final answer: if user passed explicit secret, use it for Layer 2 if it differs, or pick a rich Layer 2 word.
    if secret and normalize_answer(secret) != normalize_answer(layer1_key):
        final_answer = normalize_answer(secret)
    else:
        candidates = [w for w in HARD_LAYER2_WORDS if w != normalize_answer(layer1_key)]
        final_answer = candidates[rng.randrange(len(candidates))] if candidates else pick_default_secret(mode, rng)

    k2, rule_text, key_meta = _derive_layer2_shift(layer1_key, rng)
    layer2_ciphertext = caesar_shift_text(final_answer, k2)

    orig_steps = list(core.get("solution_steps") or [])
    layered_steps = [f"【第一层 · 几何提取】{s}" for s in orig_steps]
    layered_steps.extend([
        f"【第二层 · 密钥派生】由第一层结果 `{layer1_key}` 依规则算得第二层凯撒偏移量 K₂ = {k2}。",
        f"【第二层 · 文学解密】将第二层密文 `{layer2_ciphertext}` 每个字母向左逆推 {k2} 位，还原最终通关密码：{final_answer}。",
    ])

    return {
        "submode": f"{core['submode']}_hard",
        "riddle_title": f"{core['riddle_title']} · 双层套娃进阶版",
        "riddle_body": (
            f"【进阶双层解密】本关为两层关联套娃谜题：\n"
            f"第一层（实景几何）：{core['riddle_body']}\n"
            f"第二层（文学密文）：{rule_text}；随后将下方第二层凯撒密文向左逆推 K₂ 位，即可得出最终通关密码！"
        ),
        "cipher_payload": {
            "type": "hard_chained",
            "layer1": core["cipher_payload"],
            "layer2": {
                "type": "caesar_cipher",
                "ciphertext": layer2_ciphertext,
                "direction": "decrypt_backward",
                "alphabet": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                "key_rule": rule_text,
                "key_meta": key_meta,
            },
        },
        "hint": (
            f"第一层提示：{core['hint']} ｜ 第二层提示：算出的偏移量 K₂ = {k2}，将 `{layer2_ciphertext}` 每个字母向左回退 {k2} 位。"
        ),
        "answer": final_answer,
        "solution_steps": layered_steps,
    }
