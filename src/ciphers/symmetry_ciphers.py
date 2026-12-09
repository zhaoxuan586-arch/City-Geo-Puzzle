"""Symmetry-mode cipher plugins: mirror_zone, mirror_text, atbash."""
from __future__ import annotations

import random
from typing import Any

from .base import (
    MIRROR_COLS,
    MIRROR_ROWS,
    CipherPlugin,
    atbash_transform,
    normalize_answer,
    pick_decoys,
    pick_default_secret,
    stable_seed,
)


def _legacy_seed_key(analysis: dict[str, Any], literature: dict[str, Any]) -> str:
    image_info = analysis.get("image") or {}
    return f"{image_info.get('filename', 'scene')}:{analysis.get('mode', 'symmetry')}:{literature.get('id', '')}"


class MirrorZoneCipher(CipherPlugin):
    name = "mirror_zone"
    mode = "symmetry"
    display_name = "镜像破缺六宫格"
    badge_en = "MIRROR ZONE"
    description = "以建筑中轴为镜，定位唯一打破左右对称的破缺象限，在 2×3 镜像口令表中读取对应口令。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return str(analysis.get("mode", "")) == "symmetry"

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

        anomaly_side = metrics.get("anomaly_side")
        anomaly_bbox = metrics.get("anomaly_bbox")
        sym_score = metrics.get("symmetry_score")

        if anomaly_side in ("left", "right") and anomaly_bbox and "normalized" in anomaly_bbox:
            answer = normalize_answer(secret) if secret else pick_default_secret("symmetry", local_rng)
            _, y1, _, y2 = anomaly_bbox["normalized"]
            cy = 0.5 * (float(y1) + float(y2))
            if cy < 1.0 / 3.0:
                band, band_zh = "top", "上部"
            elif cy < 2.0 / 3.0:
                band, band_zh = "middle", "中部"
            else:
                band, band_zh = "bottom", "下部"
            side_zh = "左翼" if anomaly_side == "left" else "右翼"

            decoys = pick_decoys("symmetry", 5, answer, local_rng)
            d_idx = 0
            grid_table = []
            for r_key, r_label in MIRROR_ROWS:
                row_cells = []
                for c_key, c_label in MIRROR_COLS:
                    if c_key == anomaly_side and r_key == band:
                        code = answer
                    else:
                        code = decoys[d_idx]
                        d_idx += 1
                    row_cells.append({"region": f"{c_label}·{r_label}", "key": f"{c_key}_{r_key}", "code": code})
                grid_table.append(row_cells)

            riddle_title = f"《{literature['work'].strip('《》')}》· 镜像破缺六宫格"
            riddle_body = (
                "以画面中心垂线为镜轴，将建筑立面划分为「左翼 / 右翼 × 上部 / 中部 / 下部」六个镜像区域。"
                "唯有那一处背叛左右镜像对称的破缺之处藏着真实口令——请找出实景中的唯一破缺区域，并在下方 2×3 镜像口令表中读取对应口令。"
            )
            hint = f"沿中轴细看建筑主体（忽略顶部天空云朵），破缺特征集中在画面的「{side_zh}」一侧。"
            solution_steps = [
                f"1. DINOv2 语义镜像比对计算整体对称度为 {round(float(sym_score or 0.0) * 100, 1)}%。",
                f"2. 屏蔽边缘与顶部天际线后，锁定唯一语义破缺位于「{side_zh}·{band_zh}」（归一化纵坐标中心 {cy:.2f}）。",
                f"3. 在 2×3 镜像口令表中查找「{side_zh}·{band_zh}」，得到密码：{answer}。",
            ]
            return {
                "submode": "symmetry_mirror_6grid",
                "riddle_title": riddle_title,
                "riddle_body": riddle_body,
                "cipher_payload": {
                    "type": "mirror_6grid",
                    "rows": [label for _, label in MIRROR_ROWS],
                    "cols": [label for _, label in MIRROR_COLS],
                    "table": grid_table,
                },
                "hint": hint,
                "answer": answer,
                "solution_steps": solution_steps,
            }

        pct = int(round(float(sym_score if sym_score is not None else 0.90) * 100))
        if secret:
            answer = normalize_answer(secret)
            bands = [
                ("0% - 69%", 0, 69),
                ("70% - 79%", 70, 79),
                ("80% - 84%", 80, 84),
                ("85% - 89%", 85, 89),
                ("90% - 94%", 90, 94),
                ("95% - 100%", 95, 100),
            ]
            decoys = pick_decoys("symmetry", 5, answer, local_rng)
            d_idx = 0
            entries = []
            matched_label = bands[-1][0]
            for label, lo, hi in bands:
                if lo <= pct <= hi:
                    code = answer
                    matched_label = label
                else:
                    code = decoys[d_idx]
                    d_idx += 1
                entries.append({"range": label, "code": code})
            riddle_body = (
                f"这座建筑呈现出近乎完美的左右镜像平衡（未能区分单侧破缺），整体对称度指数为 {pct}%。"
                f"请对照下方镜面对称度口令表，读取 {pct}% 所在区间对应的通行口令。"
            )
            payload = {"type": "symmetry_score_table", "symmetry_percent": pct, "entries": entries}
            hint = f"该建筑左右对称度极高，落在「{matched_label}」区间。"
            solution_steps = [
                f"1. 建筑左右高度对称（status={metrics.get('status')}），引擎优雅切换为对称度区间密码。",
                f"2. DINOv2 语义对称度为 {pct}%，对应区间「{matched_label}」。",
                f"3. 查表得到最终密码：{answer}。",
            ]
        else:
            answer = str(pct)
            riddle_body = (
                "这座建筑呈现出近乎完美的左右镜像平衡，未发现单侧显著破缺。"
                f"根据镜面语义比对，它的对称度四舍五入后为一个两位整数百分比（当前实测提示：{pct - 2}% ~ {min(100, pct + 2)}% 区间内的精确整数，详见提示），"
                "请输入该对称度百分比整数（不含 % 号）解锁解析。"
            )
            payload = {"type": "symmetry_percent_code", "unit": "%", "example": "92"}
            hint = f"DINOv2 测得的精确镜像对称度四舍五入为 {pct}（直接输入数字 {pct}）。"
            solution_steps = [
                "1. 建筑左右高度对称（anomaly_side 为空），引擎优雅降级为对称度百分比数字密码。",
                f"2. 计算 round(symmetry_score × 100) = {pct}。",
                f"3. 输入数字密码：{answer}。",
            ]
        return {
            "submode": "symmetry_score_fallback",
            "riddle_title": f"《{literature['work'].strip('《》')}》· 完美镜像对称度密码",
            "riddle_body": riddle_body,
            "cipher_payload": payload,
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }


class MirrorTextCipher(CipherPlugin):
    name = "mirror_text"
    mode = "symmetry"
    display_name = "镜面反转拼字密码"
    badge_en = "MIRROR TEXT"
    description = "将真假密语分置镜轴两侧并以水平镜像反转排版，依据建筑破缺侧（或对称度奇偶）翻镜读出真密码。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return str(analysis.get("mode", "")) == "symmetry"

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        anomaly_side = metrics.get("anomaly_side")
        sym_score = metrics.get("symmetry_score")
        pct = int(round(float(sym_score if sym_score is not None else 0.90) * 100))

        answer = normalize_answer(secret) if secret else pick_default_secret("symmetry", rng)
        decoys = pick_decoys("symmetry", 4, answer, rng)
        decoy = decoys[0]

        if anomaly_side in ("left", "right"):
            true_side = anomaly_side
            side_zh = "左翼" if true_side == "left" else "右翼"
            rule_text = "请先在实景中辨认打破左右对称的破缺位于「左翼」还是「右翼」，真实密语正藏在该侧的镜面铭文中。"
            geo_step = f"1. 语义镜像检测锁定建筑破缺位于「{side_zh}」（对称度 {pct}%）。"
            hint = f"建筑破缺集中在「{side_zh}」，请点击「镜面翻转辅助镜」按钮翻转并读取{side_zh}铭文。"
        else:
            true_side = "left" if (pct % 2 == 0) else "right"
            side_zh = "左翼" if true_side == "left" else "右翼"
            parity_zh = "偶数" if (pct % 2 == 0) else "奇数"
            rule_text = (
                f"这座建筑呈现近乎完美的左右镜像（对称度指数为 {pct}%）。"
                "按镜像法则：对称度百分比为「偶数」取左翼铭文、为「奇数」取右翼铭文。"
            )
            geo_step = f"1. 建筑左右高度对称（对称度 {pct}%，为{parity_zh}），依规则锚定「{side_zh}」为真实侧。"
            hint = f"对称度 {pct}% 是{parity_zh}，对应「{side_zh}」；点击「镜面翻转辅助镜」按钮即可将反转文字还原可读。"

        # Store reversed strings for terminal readability; HTML renders visually mirrored with scaleX(-1) toggle!
        left_rev = answer[::-1] if true_side == "left" else decoy[::-1]
        right_rev = answer[::-1] if true_side == "right" else decoy[::-1]

        riddle_title = f"《{literature['work'].strip('《》')}》· 镜面反转拼字"
        riddle_body = (
            f"中轴两侧各刻有一段被镜面水平反转的铭文。{rule_text}"
            "将对应那一侧的反转字符从右向左倒序还原（或点击下方「镜面翻转辅助镜」一键照镜），即可读出真实通行密码。"
        )
        solution_steps = [
            geo_step,
            f"2. 读取「{side_zh}」侧镜像铭文：`{answer[::-1]}`。",
            f"3. 将其水平镜面反转（逆序拼读），还原最终密码：{answer}。",
        ]
        return {
            "submode": "mirror_text",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "mirror_text",
                "left_reversed": left_rev,
                "right_reversed": right_rev,
                "symmetry_percent": pct,
                "has_anomaly_side": anomaly_side in ("left", "right"),
            },
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }


class AtbashCipher(CipherPlugin):
    name = "atbash"
    mode = "symmetry"
    display_name = "Atbash 字母镜像对称密码"
    badge_en = "ATBASH MIRROR"
    description = "采用字母表首尾镜像映射（A↔Z, B↔Y...）加密口令，并结合建筑对称度决定保留顺序或二次翻转。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return str(analysis.get("mode", "")) == "symmetry"

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        sym_score = metrics.get("symmetry_score")
        pct = int(round(float(sym_score if sym_score is not None else 0.90) * 100))

        answer = normalize_answer(secret) if secret else pick_default_secret("symmetry", rng)
        atbash_core = atbash_transform(answer)

        # High symmetry (>= 85%): pure Atbash mirror; broken symmetry (< 85%): Atbash + reverse!
        if pct >= 85:
            ciphertext = atbash_core
            rule_variant = "pure_atbash"
            rule_desc = (
                f"这座建筑整体镜像对称度高达 {pct}%（≥ 85%），属于忠实镜面："
                "只需将下方密文中的每个字母按 Atbash 首尾镜像表（A↔Z, B↔Y, ..., M↔N）逐位替换，保持原有顺序即可还原密码。"
            )
            step2 = f"2. 对称度 {pct}% ≥ 85%，采用标准 Atbash 映射（不倒序）：`{ciphertext}` → `{answer}`。"
            hint = f"对称度 {pct}% ≥ 85%，无需倒序。展开下方 Atbash 对照条，例如密文首字母 {ciphertext[0]} 镜像对应 {answer[0]}。"
        else:
            ciphertext = atbash_core[::-1]
            rule_variant = "reverse_atbash"
            rule_desc = (
                f"这座建筑整体镜像对称度为 {pct}%（< 85%），镜面存在破缺扭曲："
                "请先点击「镜面翻转辅助镜」将下方密文**整体左右倒序**，再按 Atbash 首尾镜像表（A↔Z, B↔Y, ..., M↔N）逐字母替换还原。"
            )
            step2 = f"2. 对称度 {pct}% < 85%，先将密文 `{ciphertext}` 倒序得 `{atbash_core}`，再逐字母执行 Atbash（A↔Z）映射得 `{answer}`。"
            hint = f"对称度 {pct}% < 85%，需先倒序再查 Atbash 表：倒序后首字母为 {atbash_core[0]}，镜像对应 {answer[0]}。"

        riddle_title = f"《{literature['work'].strip('《》')}》· Atbash 镜面密文"
        riddle_body = (
            f"Atbash 密码将 26 个英文字母沿中轴首尾镜像对映（A↔Z, B↔Y, C↔X ... M↔N）。{rule_desc}"
        )
        solution_steps = [
            f"1. 视觉对称分析测得建筑镜像对称度为 {pct}%。",
            step2,
            f"3. 最终通关密码：{answer}。",
        ]
        return {
            "submode": "atbash",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "atbash",
                "ciphertext": ciphertext,
                "symmetry_percent": pct,
                "rule_variant": rule_variant,
                "alphabet_top": "ABCDEFGHIJKLM",
                "alphabet_bottom": "ZYXWVUTSRQPON",
            },
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }
