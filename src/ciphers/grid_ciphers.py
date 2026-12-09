"""Grid-mode cipher plugins: book_cipher, grid_walk, binary_grid."""
from __future__ import annotations

import random
from typing import Any

from .base import (
    CipherPlugin,
    extract_hanzi,
    normalize_answer,
    pick_decoys,
    pick_default_secret,
    split_secret_into_chunks,
    stable_seed,
)


def _legacy_seed_key(analysis: dict[str, Any], literature: dict[str, Any]) -> str:
    image_info = analysis.get("image") or {}
    return f"{image_info.get('filename', 'scene')}:{analysis.get('mode', 'grid')}:{literature.get('id', '')}"


class BookCipher(CipherPlugin):
    name = "book_cipher"
    mode = "grid"
    display_name = "文学方阵书本密码"
    badge_en = "BOOK CIPHER"
    description = "以建筑异常亮窗的行列坐标为索引，在文学密码方阵中精准挑字拼出通关密码。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return str(analysis.get("mode", "")) == "grid"

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        rows = int(metrics.get("rows") or 0)
        cols = int(metrics.get("cols") or 0)
        anomalous = list(metrics.get("anomalous_cells") or [])
        seed_key = _legacy_seed_key(analysis, literature)
        local_rng = random.Random(stable_seed(seed_key))

        if anomalous and rows > 0 and cols > 0:
            max_r, max_c = 6, 8
            raw_secret = normalize_answer(secret) if secret else pick_default_secret("grid", local_rng)
            selected = anomalous[: min(len(anomalous), max(1, len(raw_secret)), 6)]
            selected_sorted = sorted(selected, key=lambda rc: (rc[0], rc[1]))

            min_r = min(rc[0] for rc in selected_sorted)
            max_ar = max(rc[0] for rc in selected_sorted)
            min_c = min(rc[1] for rc in selected_sorted)
            max_ac = max(rc[1] for rc in selected_sorted)

            disp_rows = min(rows, max(max_r, max_ar - min_r + 1))
            disp_cols = min(cols, max(max_c, max_ac - min_c + 1))
            row_start = max(1, min(min_r, rows - disp_rows + 1))
            col_start = max(1, min(min_c, cols - disp_cols + 1))
            row_end = row_start + disp_rows - 1
            col_end = col_start + disp_cols - 1

            chunks = split_secret_into_chunks(raw_secret, len(selected_sorted))
            target_map = {(rc[0], rc[1]): chunk for rc, chunk in zip(selected_sorted, chunks)}

            excerpt_chars = extract_hanzi(literature.get("excerpt", ""))
            decoys = pick_decoys("grid", disp_rows * disp_cols + 4, raw_secret, local_rng)
            matrix: list[list[str]] = []
            d_idx = 0
            for r in range(row_start, row_end + 1):
                row_vals = []
                for c in range(col_start, col_end + 1):
                    if (r, c) in target_map:
                        row_vals.append(target_map[(r, c)])
                    elif len(selected_sorted) == 1:
                        row_vals.append(decoys[d_idx % len(decoys)])
                        d_idx += 1
                    else:
                        chunk_len = len(chunks[0])
                        token = decoys[d_idx % len(decoys)][:chunk_len]
                        if not token and excerpt_chars:
                            token = excerpt_chars[d_idx % len(excerpt_chars)]
                        row_vals.append(token or "X")
                        d_idx += 1
                matrix.append(row_vals)

            crop_note = (
                f"（立面网格共 {rows} 行 × {cols} 列，下方矩阵截取第 {row_start}~{row_end} 行、第 {col_start}~{col_end} 列）"
                if (disp_rows < rows or disp_cols < cols)
                else f"（对应建筑立面共 {rows} 行 × {cols} 列窗格）"
            )
            coord_str = "、".join(f"R{r}C{c}" for r, c in selected_sorted)
            riddle_title = f"《{literature['work'].strip('《》')}》· 巴别书本矩阵"
            riddle_body = (
                f"请观察实景建筑外立面的规则窗格矩阵{crop_note}，"
                f"找出其中亮度或纵深明显异于周围的异常窗格坐标（行号从上到下、列号从左到右均从 1 开始计数），"
                f"在下方文学密码矩阵中按「从上到下、从左到右」依次读出对应格子的口令并拼接，即为通行密码。"
            )
            hint = f"立面检测到 {len(selected_sorted)} 处显著异常窗格，锁定第 {selected_sorted[0][0]} 行附近最突出的亮窗/开窗。"
            solution_steps = [
                f"1. 几何引擎提取立面网格边界，共 {rows} 行 × {cols} 列。",
                f"2. 融合局部亮度偏差与 3D 深度异常，锁定异常窗格坐标：{coord_str}。",
                f"3. 在文学矩阵中按坐标查表并依次拼接，得到最终密码：{raw_secret}。",
            ]
            return {
                "submode": "grid_book_matrix",
                "riddle_title": riddle_title,
                "riddle_body": riddle_body,
                "cipher_payload": {
                    "type": "grid_matrix",
                    "rows": disp_rows,
                    "cols": disp_cols,
                    "total_rows": rows,
                    "total_cols": cols,
                    "row_start": row_start,
                    "col_start": col_start,
                    "matrix": matrix,
                },
                "hint": hint,
                "answer": raw_secret,
                "solution_steps": solution_steps,
            }

        eff_rows = max(1, rows)
        eff_cols = max(1, cols)
        dim_key = f"{eff_rows}X{eff_cols}"
        if secret:
            answer = normalize_answer(secret)
            decoys = pick_decoys("grid", 3, answer, local_rng)
            alt_dims = [
                f"{max(1, eff_rows - 1)}X{eff_cols}",
                f"{eff_rows}X{max(1, eff_cols - 1)}",
                f"{eff_rows + 1}X{eff_cols}",
            ]
            entries = [(dim_key, answer)] + list(zip(alt_dims, decoys))
            entries.sort(key=lambda item: item[0])
            riddle_body = (
                "这座建筑立面的所有窗格均保持高度一致的秩序，没有单独突出的异窗。"
                "请仔细清点主立面网格的总行数与总列数（格式为「行数×列数」），"
                "在下方维度索引表中找出对应维度所指向的口令。"
            )
            payload = {
                "type": "dimension_table",
                "rows": eff_rows,
                "cols": eff_cols,
                "entries": [{"dimension": k, "code": v} for k, v in entries],
            }
            hint = f"立面网格呈现规整矩阵，行数约在 {max(1, eff_rows - 1)}~{eff_rows + 1} 之间，列数约在 {max(1, eff_cols - 1)}~{eff_cols + 1} 之间。"
            solution_steps = [
                "1. 几何引擎识别到规整均匀立面（无单格异常），自动切换为网格维度密码。",
                f"2. 统计立面主网格维度为 {eff_rows} 行 × {eff_cols} 列（即 {dim_key}）。",
                f"3. 查维度索引表得最终密码：{answer}。",
            ]
        else:
            answer = dim_key
            riddle_body = (
                "这座建筑立面所有窗格高度齐整、未出现单格异窗。"
                "请清点建筑立面主网格的「总行数」与「总列数」，"
                "按 `行数X列数`（例如 `4X5`）格式输入网格维度密码即可通关。"
            )
            payload = {"type": "dimension_code", "format": "RXC", "example": "4X5"}
            hint = f"请数清水平分割形成的行数（约 {eff_rows} 行）与竖直分割形成的列数（约 {eff_cols} 列），中间用大写字母 X 连接。"
            solution_steps = [
                "1. 立面窗格均匀无异常，引擎优雅降级为网格维度密码。",
                f"2. 几何边界聚类结果为 {eff_rows} 行 × {eff_cols} 列。",
                f"3. 组合维度校验码得到最终密码：{answer}。",
            ]
        return {
            "submode": "grid_dimension_fallback",
            "riddle_title": f"《{literature['work'].strip('《》')}》· 建筑维度密码",
            "riddle_body": riddle_body,
            "cipher_payload": payload,
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }


class GridWalkCipher(CipherPlugin):
    name = "grid_walk"
    mode = "grid"
    display_name = "棋盘走步寻字"
    badge_en = "GRID WALK"
    description = "以主异常亮窗（或中心格）为起点，沿方向步数指令在文学棋盘上穿行并沿途拾字拼密。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        if str(analysis.get("mode", "")) != "grid":
            return False
        m = analysis.get("metrics") or {}
        return int(m.get("rows") or 0) >= 3 and int(m.get("cols") or 0) >= 3

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        rows = max(4, int(metrics.get("rows") or 5))
        cols = max(4, int(metrics.get("cols") or 5))
        anomalous = list(metrics.get("anomalous_cells") or [])

        if anomalous:
            sr = max(1, min(rows, int(anomalous[0][0])))
            sc = max(1, min(cols, int(anomalous[0][1])))
            used_anomaly = True
        else:
            sr = (rows + 1) // 2
            sc = (cols + 1) // 2
            used_anomaly = False

        # Display window capped at 5x6 around start cell.
        disp_rows = min(rows, 5)
        disp_cols = min(cols, 6)
        row_start = max(1, min(sr - disp_rows // 2, rows - disp_rows + 1))
        col_start = max(1, min(sc - disp_cols // 2, cols - disp_cols + 1))

        # Local 0-indexed coordinates inside display matrix
        cur_r = sr - row_start
        cur_c = sc - col_start

        raw_secret = normalize_answer(secret) if secret else pick_default_secret("grid", rng, length=5)
        # Ensure 4..6 tokens (start + 3..5 steps).
        if len(raw_secret) < 4:
            chunks = list(raw_secret)
        elif len(raw_secret) <= 6:
            chunks = list(raw_secret)
        else:
            chunks = split_secret_into_chunks(raw_secret, 5)
        num_steps = len(chunks) - 1

        # Generate a deterministic non-self-intersecting walk of `num_steps` moves.
        dirs = [
            ("→", 0, 1),
            ("↓", 1, 0),
            ("←", 0, -1),
            ("↑", -1, 0),
        ]
        path: list[tuple[int, int]] = [(cur_r, cur_c)]
        steps_meta: list[dict[str, Any]] = []
        visited = {(cur_r, cur_c)}
        last_axis: int | None = None  # 0=horiz, 1=vert

        for _ in range(num_steps):
            candidates: list[tuple[str, int, int, int, int]] = []
            for d_idx, (arrow, dr, dc) in enumerate(dirs):
                axis = 0 if dr == 0 else 1
                max_dist = 2 if (disp_rows >= 4 and disp_cols >= 4) else 1
                for dist in range(1, max_dist + 1):
                    nr, nc = cur_r + dr * dist, cur_c + dc * dist
                    if 0 <= nr < disp_rows and 0 <= nc < disp_cols and (nr, nc) not in visited:
                        # Prefer alternating axes for an interesting zigzag path.
                        pref = 0 if (last_axis is None or axis != last_axis) else 1
                        candidates.append((pref, arrow, dist, nr, nc, axis))
            if not candidates:
                # Fallback: pick any unvisited cell in same row or col
                for nr in range(disp_rows):
                    for nc in range(disp_cols):
                        if (nr, nc) not in visited and (nr == cur_r or nc == cur_c):
                            dr, dc = nr - cur_r, nc - cur_c
                            arrow = "→" if dc > 0 else ("←" if dc < 0 else ("↓" if dr > 0 else "↑"))
                            dist = abs(dr) + abs(dc)
                            axis = 0 if dr == 0 else 1
                            candidates.append((2, arrow, dist, nr, nc, axis))
            candidates.sort(key=lambda item: item[0])
            best_pref = candidates[0][0]
            top_cands = [c for c in candidates if c[0] == best_pref]
            _, arrow, dist, nr, nc, axis = top_cands[rng.randrange(len(top_cands))]
            cur_r, cur_c = nr, nc
            last_axis = axis
            visited.add((nr, nc))
            path.append((nr, nc))
            steps_meta.append({"dir": arrow, "count": dist, "label": f"{arrow}{dist}"})

        # Fill matrix: path cells hold `chunks`, other cells hold matching-style distractors.
        is_ascii = all(ord(c) < 128 for c in raw_secret)
        hanzi_pool = extract_hanzi(literature.get("excerpt", "")) or list("巴别图书馆光影回廊矩阵窗格秩序密码")
        alpha_pool = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
        chunk_len = len(chunks[0])

        path_map = {pos: tok for pos, tok in zip(path, chunks)}
        matrix: list[list[str]] = []
        for r in range(disp_rows):
            row_vals = []
            for c in range(disp_cols):
                if (r, c) in path_map:
                    row_vals.append(path_map[(r, c)])
                else:
                    if is_ascii:
                        tok = "".join(alpha_pool[rng.randrange(len(alpha_pool))] for _ in range(chunk_len))
                    else:
                        tok = "".join(hanzi_pool[rng.randrange(len(hanzi_pool))] for _ in range(chunk_len))
                    row_vals.append(tok)
            matrix.append(row_vals)

        step_string = "  ".join(s["label"] for s in steps_meta)
        path_coords_str = " → ".join(f"R{row_start + r}C{col_start + c}({tok})" for (r, c), tok in zip(path, chunks))
        if used_anomaly:
            start_desc = "以实景建筑立面中「最显著的异常亮窗」所在行列坐标为起点"
            start_rule = "起点 = 实景主异常亮窗 (R, C)"
            hint = f"先锁定实景第 {sr} 行附近的异常亮窗作为起点格（记下该格字符），再依次按 `{step_string}` 走步并记录每个落脚格的字符。"
            step1 = f"1. 几何引擎在 {rows}×{cols} 立面网格中锁定主异常亮窗坐标为 R{sr}C{sc}。"
        else:
            start_desc = f"立面窗格高度均齐，请以网格正中心格 `R{sr}C{sc}` 为起点"
            start_rule = f"起点 = 网格正中心格 R{sr}C{sc}"
            hint = f"直接从网格中心格 R{sr}C{sc} 出发（计入起点格字符），顺次按 `{step_string}` 移动并点击高亮每一步的落脚格。"
            step1 = f"1. 立面窗格均匀无单格异常，自动锚定 {rows}×{cols} 网格中心格 R{sr}C{sc} 为起点。"

        riddle_title = f"《{literature['work'].strip('《》')}》· 棋盘走步寻字"
        riddle_body = (
            f"{start_desc}，记下起点格的字符；随后在下方文学字符棋盘上依次执行方向指令"
            f"「{step_string}」，将起点及每一步落脚格的字符顺次拼接，即可拼出通关密码。"
            "（点击下方棋盘格可点亮追踪路径！）"
        )
        solution_steps = [
            step1,
            f"2. 在棋盘矩阵中从起点 R{sr}C{sc} 出发，严格执行步进指令 `{step_string}`。",
            f"3. 沿途经过坐标与字符：{path_coords_str}，拼接得最终密码：{raw_secret}。",
        ]
        return {
            "submode": "grid_walk",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "grid_walk",
                "rows": disp_rows,
                "cols": disp_cols,
                "total_rows": rows,
                "total_cols": cols,
                "row_start": row_start,
                "col_start": col_start,
                "matrix": matrix,
                "steps": steps_meta,
                "step_string": step_string,
                "start_rule": start_rule,
                "include_start": True,
            },
            "hint": hint,
            "answer": raw_secret,
            "solution_steps": solution_steps,
        }


class BinaryGridCipher(CipherPlugin):
    name = "binary_grid"
    mode = "grid"
    display_name = "窗格二进制编码"
    badge_en = "BINARY GRID"
    description = "将建筑窗格的明暗/异常状态编码为 0/1 二进制串，按位权转为十进制数字锁或 A1Z26 字母密码。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        if str(analysis.get("mode", "")) != "grid":
            return False
        m = analysis.get("metrics") or {}
        return int(m.get("rows") or 0) >= 2 and int(m.get("cols") or 0) >= 4

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        metrics = dict(analysis.get("metrics") or {})
        rows = max(3, int(metrics.get("rows") or 4))
        cols = max(5, int(metrics.get("cols") or 5))
        anomalous = [(int(rc[0]), int(rc[1])) for rc in (metrics.get("anomalous_cells") or [])]

        # 5-bit columns (weights 16, 8, 4, 2, 1) -> naturally encodes A1Z26 (1..26) or decimal 0..31!
        bit_width = 5
        weights = [16, 8, 4, 2, 1]

        if secret:
            clean_secret = normalize_answer(secret)
            # If ASCII letters only and len <= 6, encode via A1Z26 5-bit binary rows!
            if clean_secret.isalpha() and len(clean_secret) <= 6:
                encoding_mode = "a1z26"
                row_bits: list[list[int]] = []
                row_values: list[int] = []
                for ch in clean_secret:
                    val = ord(ch) - ord("A") + 1
                    row_values.append(val)
                    row_bits.append([(val >> shift) & 1 for shift in range(bit_width - 1, -1, -1)])
                answer = clean_secret
                row_start = 1
                col_start = 1
            else:
                # Encode digits or generic token by mapping each char to decimal row values (fallback A1Z26 on default)
                encoding_mode = "decimal_lock"
                digits = [int(ch) for ch in clean_secret if ch.isdigit()]
                if not digits:
                    digits = [((ord(ch) - ord("A") + 1) % 31) or 1 for ch in clean_secret[:4]]
                    answer = "-".join(str(d) for d in digits)
                else:
                    digits = digits[:4]
                    answer = "".join(str(d) for d in digits)
                row_values = digits
                row_bits = [[(v >> shift) & 1 for shift in range(bit_width - 1, -1, -1)] for v in row_values]
                row_start = 1
                col_start = 1
        elif anomalous:
            # Ground directly in the real detected anomalous window cells!
            anom_set = set(anomalous)
            min_r = min(r for r, _ in anomalous)
            min_c = min(c for _, c in anomalous)
            disp_rows = min(rows, 4)
            row_start = max(1, min(min_r, rows - disp_rows + 1))
            col_start = max(1, min(min_c, max(1, cols - bit_width + 1)))

            row_bits = []
            row_values = []
            for r in range(row_start, row_start + disp_rows):
                bits = [1 if (r, col_start + offset) in anom_set else 0 for offset in range(bit_width)]
                val = sum(b * w for b, w in zip(bits, weights))
                row_bits.append(bits)
                row_values.append(val)

            encoding_mode = "decimal_lock"
            answer = "-".join(str(v) for v in row_values)
        else:
            # Uniform facade -> encode a crisp 4-letter A1Z26 architectural keyword as a 4x5 binary window matrix
            encoding_mode = "a1z26"
            answer = pick_default_secret("grid", rng, length=4)
            row_bits = []
            row_values = []
            for ch in answer:
                val = ord(ch) - ord("A") + 1
                row_values.append(val)
                row_bits.append([(val >> shift) & 1 for shift in range(bit_width - 1, -1, -1)])
            row_start = 1
            col_start = 1

        if encoding_mode == "a1z26":
            riddle_title = f"《{literature['work'].strip('《》')}》· 窗格二进制 A1Z26 密电"
            riddle_body = (
                f"将下方 {len(row_bits)} 行 × 5 列建筑窗格点阵视作二进制密电："
                "亮窗「●」代表 `1`，暗窗「○」代表 `0`，从左到右 5 列位权依次为 `16, 8, 4, 2, 1`。"
                "先算出每一行对应的十进制数，再按字母表序号 `A=1, B=2, ..., Z=26` 逐行译出英文字母并拼接，即为通关口令。"
            )
            hint = f"第 1 行二进制为 `{''.join(str(b) for b in row_bits[0])}`，相加得十进制 {row_values[0]}，对应第 {row_values[0]} 个英文字母。"
            step_lines = [
                f"R{row_start + i}: {''.join(str(b) for b in bits)}₂ = {val} → {answer[i]}"
                for i, (bits, val) in enumerate(zip(row_bits, row_values))
            ]
            solution_steps = [
                f"1. 将立面 {rows}×{cols} 窗格抽象为 {len(row_bits)}×5 二进制逻辑门阵列（●=1, ○=0，位权 16-8-4-2-1）。",
                "2. 逐行计算二进制转十进制并映射 A1Z26：" + "；".join(step_lines) + "。",
                f"3. 依次拼接所有字母，得到最终密码：{answer}。",
            ]
        else:
            riddle_title = f"《{literature['work'].strip('《》')}》· 窗格二进制数字锁"
            riddle_body = (
                f"观察实景建筑立面第 {row_start}~{row_start + len(row_bits) - 1} 行、第 {col_start}~{col_start + bit_width - 1} 列的窗格状态"
                "（下方点阵已同步映射：异常亮窗「●」= `1`，常态窗「○」= `0`）。"
                "每行 5 列从左到右对应二进制位权 `16, 8, 4, 2, 1`，请算出每行的十进制数值，"
                + ("并用短横线 `-` 依次连接（如 `16-0-4`）即可解锁。" if "-" in answer else "依次拼接为数字锁密码即可解锁。")
            )
            hint = f"第 1 行（R{row_start}）二进制为 `{''.join(str(b) for b in row_bits[0])}`，十进制值为 {row_values[0]}。"
            step_lines = [
                f"R{row_start + i}: {''.join(str(b) for b in bits)}₂ = {val}"
                for i, (bits, val) in enumerate(zip(row_bits, row_values))
            ]
            solution_steps = [
                f"1. 几何引擎提取立面 {rows}×{cols} 网格中异常窗格分布，截取第 {row_start}~{row_start + len(row_bits) - 1} 行 × 5 列子窗口。",
                "2. 按位权 (16, 8, 4, 2, 1) 逐行解码：" + "；".join(step_lines) + "。",
                f"3. 组合数字锁密码：{answer}。",
            ]

        return {
            "submode": "binary_grid",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "binary_grid",
                "encoding_mode": encoding_mode,
                "weights": weights,
                "row_start": row_start,
                "col_start": col_start,
                "rows": len(row_bits),
                "cols": bit_width,
                "bit_matrix": row_bits,
                "a1z26_tip": "A=1 B=2 C=3 D=4 E=5 F=6 G=7 H=8 I=9 J=10 K=11 L=12 M=13 N=14 O=15 P=16 Q=17 R=18 S=19 T=20 U=21 V=22 W=23 X=24 Y=25 Z=26",
            },
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }
