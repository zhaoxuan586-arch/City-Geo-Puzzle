"""Circle-mode cipher plugins: caesar_wheel, clock_dial, rail_fence."""
from __future__ import annotations

import random
from typing import Any

from src.geometry_analyzers import quantize_circle_angle

from .base import (
    CipherPlugin,
    caesar_shift_text,
    normalize_answer,
    pick_default_secret,
    rail_fence_encrypt,
    split_secret_into_chunks,
    stable_seed,
)


def _legacy_seed_key(analysis: dict[str, Any], literature: dict[str, Any]) -> str:
    image_info = analysis.get("image") or {}
    return f"{image_info.get('filename', 'scene')}:{analysis.get('mode', 'circle')}:{literature.get('id', '')}"


class CaesarWheelCipher(CipherPlugin):
    name = "caesar_wheel"
    mode = "circle"
    display_name = "圆心角凯撒转盘"
    badge_en = "CAESAR WHEEL"
    description = "将主指针偏转角（每 30° 移 1 位）或穹顶辐射骨架数化作凯撒偏移量，逆向拨动转盘还原密文。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return str(analysis.get("mode", "")) == "circle"

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        seed_key = _legacy_seed_key(analysis, literature)
        local_rng = random.Random(stable_seed(seed_key))

        answer = normalize_answer(secret) if secret else pick_default_secret("circle", local_rng)
        status = str(metrics.get("status", ""))
        angle_deg = metrics.get("angle_deg")
        spoke_count = metrics.get("spoke_count")

        quantized_sector = None
        if status == "ok" and angle_deg is not None:
            quantized_sector, _ = quantize_circle_angle(float(angle_deg))

        if status == "ok" and angle_deg is not None and quantized_sector is not None:
            shift = quantized_sector if quantized_sector != 0 else 12
            ciphertext = caesar_shift_text(answer, shift)
            riddle_title = f"《{literature['work'].strip('《》')}》· 圆心角凯撒转盘"
            riddle_body = (
                "请以实景圆形表盘/轮盘的 12 点钟方向为 0°，顺时针测量主指针的偏转角度，"
                "每 30° 对应字母表偏移 1 位（12 点扇区取 12）。"
                "将下方密文中的每个英文字母按该偏移量「逆向倒推」还原，即可得到真实口令。（可拖动下方 SVG 密码转盘辅助破译！）"
            )
            hint = f"指针大约指向顺时针 {round(float(angle_deg), 1)}° 方向，对应凯撒移位约 {shift} 位（例如密文 {ciphertext[0]} 向前倒推 {shift} 位）。"
            solution_steps = [
                f"1. 几何引擎拟合主圆盘并定位主指针方向角为 {float(angle_deg):.1f}°。",
                f"2. 按 12 扇区量化（12 点回绕，每 30° 一格）：sector = {quantized_sector}，凯撒偏移量 = {shift}。",
                f"3. 将密文 `{ciphertext}` 每个字母向左回退 {shift} 位，还原明文：{answer}。",
            ]
            submode = "circle_pointer_caesar"
        elif status == "ok_spokes" and spoke_count is not None:
            raw_shift = int(spoke_count) % 26
            shift = raw_shift if raw_shift != 0 else 12
            ciphertext = caesar_shift_text(answer, shift)
            riddle_title = f"《{literature['work'].strip('《》')}》· 穹顶星盘凯撒密文"
            riddle_body = (
                "仰望实景中的圆形穹顶与放射状肋拱结构，请数出围绕圆心均匀分布的辐射骨架总数作为凯撒偏移量 N。"
                "将下方密文中的每个英文字母向左「逆向倒推 N 位」，即可解开星盘密语。（可转动下方 SVG 密码转盘对齐刻度！）"
            )
            hint = f"穹顶辐射骨架呈周期性放射分布，总数为 {spoke_count} 根，即凯撒移位 N = {shift}。"
            solution_steps = [
                f"1. 几何引擎识别到高置信度圆形穹顶（边缘支持度 {metrics.get('disk_rim_support')}），在 0.45R~0.85R 环带做圆周频谱分析。",
                f"2. 统计到辐射骨架总数 spoke_count = {spoke_count}，凯撒偏移量 N = {shift}。",
                f"3. 将密文 `{ciphertext}` 每个字母向左回退 {shift} 位，还原明文：{answer}。",
            ]
            submode = "circle_spokes_caesar"
        else:
            shift = 13
            ciphertext = caesar_shift_text(answer, shift)
            riddle_title = f"《{literature['work'].strip('《》')}》· 半周镜像凯撒密文"
            riddle_body = (
                "实景圆环未呈现单一指针或清晰周期骨架，转盘默认旋转半周（180°，即偏移 13 位，ROT13）。"
                "请将下方密文中的每个英文字母回退 13 位还原真实口令。"
            )
            hint = "ROT13 加密中，A↔N、B↔O、C↔P，依此类推。"
            solution_steps = [
                "1. 未检测到可靠单一指针或周期辐射骨架，启用半周默认偏移（shift = 13）。",
                f"2. 将密文 `{ciphertext}` 执行 ROT13 还原，得到明文：{answer}。",
            ]
            submode = "circle_rot13_fallback"

        return {
            "submode": submode,
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "caesar_cipher",
                "ciphertext": ciphertext,
                "direction": "decrypt_backward",
                "alphabet": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            },
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }


class ClockDialCipher(CipherPlugin):
    name = "clock_dial"
    mode = "circle"
    display_name = "表盘方位跳格解码"
    badge_en = "CLOCK DIAL"
    description = "在 12 刻度圆形表盘上排布字符，依据指针方向或骨架数推算起始刻度并按固定跨步依次读出 4 位通关词。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return str(analysis.get("mode", "")) == "circle"

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        status = str(metrics.get("status", ""))
        angle_deg = metrics.get("angle_deg")
        spoke_count = metrics.get("spoke_count")

        raw_secret = normalize_answer(secret) if secret else pick_default_secret("circle", rng, length=4)
        chunks = split_secret_into_chunks(raw_secret, 4)

        # Pick start_hour in 1..12 and step in {3, 5} (both guarantee 4 distinct slots on a 12-tick dial!).
        dial_sector = None
        if status == "ok" and angle_deg is not None:
            dial_sector, _ = quantize_circle_angle(float(angle_deg))

        if status == "ok" and angle_deg is not None and dial_sector is not None:
            start_hour = dial_sector or 12
            step = 3 if (start_hour % 2 == 0) else 5
            start_rule = "起始刻度 = 实景指针所指的 12 小时制整点刻度（12 点为 0°，每 30° 一格）"
            geo_step = f"1. 几何引擎测得表盘指针方向角为 {float(angle_deg):.1f}°，对应表盘 {start_hour} 点钟方向。"
            hint = f"主指针大致指向 {start_hour} 点刻度，记下该刻度字符后，顺时针每次跨 {step} 格连读 4 次。"
        elif status == "ok_spokes" and spoke_count is not None:
            spokes = max(1, int(spoke_count))
            start_hour = ((spokes - 1) % 12) + 1
            step = 3 if (spokes % 2 == 0) else 5
            start_rule = "起始刻度 = 穹顶辐射骨架总数对 12 取余（余 0 取 12 点）"
            geo_step = f"1. 几何引擎识别到穹顶辐射骨架总数 spoke_count = {spokes}，映射至 12 刻度表盘起点为 {start_hour} 点。"
            hint = f"穹顶共有 {spokes} 根辐射骨架，换算到 12 刻度表盘即从 {start_hour} 点起步，顺时针每次跨 {step} 格。"
        else:
            start_hour = 12
            step = 3
            start_rule = "起始刻度 = 正上方 12 点钟方向（默认基准）"
            geo_step = "1. 未检测到显著单一指针或周期辐射骨架，默认以 12 点钟方向为表盘起点。"
            hint = f"从表盘正上方 12 点起步，顺时针每次跨 {step} 格（12 → 3 → 6 → 9）依次读出 4 格字符。"

        # 0-indexed dial positions: idx 0 = 12点, idx 1 = 1点, ..., idx 11 = 11点.
        start_idx = start_hour % 12
        visited_indices = [(start_idx + i * step) % 12 for i in range(4)]

        alpha_pool = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
        chunk_len = max(1, len(chunks[0]))
        dial_chars = [
            "".join(alpha_pool[rng.randrange(len(alpha_pool))] for _ in range(chunk_len))
            for _ in range(12)
        ]
        for idx, tok in zip(visited_indices, chunks):
            dial_chars[idx] = tok

        visited_hours = [12 if idx == 0 else idx for idx in visited_indices]
        read_trace = " → ".join(f"{h}点({tok})" for h, tok in zip(visited_hours, chunks))

        riddle_title = f"《{literature['work'].strip('《》')}》· 表盘方位跳格解码"
        riddle_body = (
            f"下方 12 刻度圆形星盘上刻有 12 枚字符。请先根据实景圆环几何确定起始刻度（{start_rule}），"
            f"读出起点刻度的字符后，顺时针每次跨 **{step} 格**，依次共读取 **4 个刻度**并顺次拼接，即可得到通关密码。"
            "（可使用下方转盘的「向左转 / 向右转」按钮旋转指针校准刻度！）"
        )
        solution_steps = [
            geo_step,
            f"2. 从 {start_hour} 点出发，顺时针以步长 {step} 连续跳读 4 格，经过刻度：{' → '.join(f'{h}点' for h in visited_hours)}。",
            f"3. 依次读出对应字符：{read_trace}，拼得最终密码：{raw_secret}。",
        ]
        return {
            "submode": "clock_dial",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "clock_dial",
                "dial_chars": dial_chars,  # index 0 = 12点, 1..11 = 1..11点
                "step": step,
                "read_count": 4,
                "direction": "clockwise",
                "start_rule": start_rule,
            },
            "hint": hint,
            "answer": raw_secret,
            "solution_steps": solution_steps,
        }


class RailFenceCipher(CipherPlugin):
    name = "rail_fence"
    mode = "circle"
    display_name = "圆环栅栏密码"
    badge_en = "RAIL FENCE"
    description = "将圆心角/骨架数映射为 2~6 栏经典栅栏密码（Rail Fence）的栏数，还原波浪形排布的密语。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return str(analysis.get("mode", "")) == "circle"

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        status = str(metrics.get("status", ""))
        angle_deg = metrics.get("angle_deg")
        spoke_count = metrics.get("spoke_count")
        caesar_shift = metrics.get("caesar_shift")

        if secret:
            answer = normalize_answer(secret)
        else:
            pool = ["ASTROLOBE", "MERIDIAN", "COMPASS", "ROTUNDA", "HOROLOGY", "EQUINOX", "SOLSTICE"]
            answer = pool[rng.randrange(len(pool))]

        rail_sector = None
        if caesar_shift is not None:
            raw_shift = int(caesar_shift) % 12
            rail_sector = raw_shift
        elif status == "ok" and angle_deg is not None:
            rail_sector, _ = quantize_circle_angle(float(angle_deg))
            raw_shift = int(rail_sector) if rail_sector is not None else 3
        elif status == "ok_spokes" and spoke_count is not None:
            raw_shift = int(spoke_count) % 26
        else:
            raw_shift = 3

        # Deterministic mapping into 2..6 rails, capped at len(answer)-1 so encryption is non-trivial.
        rails = (raw_shift % 5) + 2
        if len(answer) > 2:
            rails = min(rails, len(answer) - 1)
        else:
            rails = 2

        ciphertext = rail_fence_encrypt(answer, rails)
        if status == "ok" and angle_deg is not None and rail_sector is not None:
            key_rule = f"指针角 {round(float(angle_deg), 1)}° 换算 12 扇区位移 S = {raw_shift}，栏数 R = (S mod 5) + 2"
            geo_desc = f"1. 几何引擎测得指针角 {float(angle_deg):.1f}°，基础位移 S = {raw_shift}。"
        elif status == "ok_spokes" and spoke_count is not None:
            key_rule = f"穹顶辐射骨架数 S = {spoke_count}，栏数 R = (S mod 5) + 2"
            geo_desc = f"1. 几何引擎识别到穹顶辐射骨架总数 S = {spoke_count}。"
        else:
            key_rule = f"圆环默认基础位移 S = {raw_shift}，栏数 R = (S mod 5) + 2"
            geo_desc = f"1. 圆环默认基础位移 S = {raw_shift}。"

        riddle_title = f"《{literature['work'].strip('《》')}》· 圆环栅栏密语"
        riddle_body = (
            f"下方密文采用经典的「锯齿波浪栅栏密码（Rail Fence）」加密：明文按上下折返写入 R 栏，再逐栏拼接而成。"
            f"栏数 R 由实景圆环几何决定：先求圆环基础位移 S（指针角每 30° 为 1，或穹顶骨架总数），"
            f"再计算 R = (S mod 5) + 2（范围 2~6 栏）。请还原这串长度为 {len(answer)} 的密文。"
        )
        hint = f"由实景参数计算得栏数 R = {rails}（{key_rule}），密文共 {len(answer)} 位，按 {rails} 栏折返波形即可复原。"
        solution_steps = [
            geo_desc,
            f"2. 按公式 R = ({raw_shift} mod 5) + 2 计算栅栏栏数 R = {rails}。",
            f"3. 将长度 {len(answer)} 的密文 `{ciphertext}` 按 {rails} 栏锯齿波形逆向拆栏还原，得到明文：{answer}。",
        ]
        return {
            "submode": "rail_fence",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "rail_fence",
                "ciphertext": ciphertext,
                "length": len(answer),
                "rails_range": "2~6",
                "formula": "R = (S mod 5) + 2",
            },
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }
