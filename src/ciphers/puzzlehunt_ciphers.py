"""PuzzleCat / P&KU-inspired architectural Puzzle Hunt ciphers.

Three genuinely clever, zero-CV-ambiguity, high-Aha-moment mechanics:
  1. `arch_isis_extract`  — Architectural ISIS Pipeline (Identify -> Sort -> Index -> Solve)
  2. `facade_star_battle` — 5x5 Architectural Facade Star Battle (Nikoli Logic -> 5-char Verse)
  3. `facade_nonogram`    — 5x5 Illuminated Facade Nonogram (Nikoli Logic -> Pixel Hanzi -> Poetic Char Synthesis)

Every Star Battle and Nonogram puzzle is mathematically verified via exact backtracking
solvers to possess a unique logical solution (zero guessing, zero CV ambiguity).
"""
from __future__ import annotations

import random
from typing import Any

from src.multifeature_extractor import extract_multifeature_profile

from .base import CipherPlugin


# ---------------------------------------------------------------------------
# Exact Backtracking Solvers (Guarantee 100% Unique Logical Solutions)
# ---------------------------------------------------------------------------
def solve_star_battle_5x5(regions: list[list[int]]) -> list[tuple[int, ...]]:
    """Return all valid 1-star-per-row/col/region (no orthogonal/diagonal touch) solutions."""
    sols: list[tuple[int, ...]] = []
    cols_used: set[int] = set()
    regs_used: set[int] = set()
    placed: list[int] = []

    def dfs(r: int) -> None:
        if r == 5:
            sols.append(tuple(placed))
            return
        for c in range(5):
            if c in cols_used:
                continue
            reg = int(regions[r][c])
            if reg in regs_used:
                continue
            if placed and abs(placed[-1] - c) <= 1:
                continue
            cols_used.add(c)
            regs_used.add(reg)
            placed.append(c)
            dfs(r + 1)
            placed.pop()
            regs_used.remove(reg)
            cols_used.remove(c)

    dfs(0)
    return sols


def nonogram_line_clues(bits: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Compute Nikoli run-length clues for a binary line."""
    runs: list[int] = []
    cnt = 0
    for b in bits:
        if int(b):
            cnt += 1
        elif cnt:
            runs.append(cnt)
            cnt = 0
    if cnt:
        runs.append(cnt)
    return tuple(runs) if runs else (0,)


def solve_nonogram_5x5(
    row_clues: list[tuple[int, ...]],
    col_clues: list[tuple[int, ...]],
) -> list[list[list[int]]]:
    """Return all binary 5x5 matrices satisfying `row_clues` and `col_clues`."""
    valid_rows: list[list[list[int]]] = []
    for rc in row_clues:
        opts: list[list[int]] = []
        for mask in range(32):
            bits = [(mask >> (4 - c)) & 1 for c in range(5)]
            if nonogram_line_clues(bits) == tuple(rc):
                opts.append(bits)
        valid_rows.append(opts)

    sols: list[list[list[int]]] = []
    cur: list[list[int]] = []

    def dfs(r: int) -> None:
        if r == 5:
            for c in range(5):
                col = [cur[rr][c] for rr in range(5)]
                if nonogram_line_clues(col) != tuple(col_clues[c]):
                    return
            sols.append([list(row) for row in cur])
            return
        for opt in valid_rows[r]:
            cur.append(opt)
            dfs(r + 1)
            cur.pop()

    dfs(0)
    return sols


# ---------------------------------------------------------------------------
# 1. Architectural ISIS Extraction (Identify -> Sort -> Index -> Solve)
# ---------------------------------------------------------------------------
# Each pack has 4 micro-riddles whose 4-char answers map 1-to-1 to 4 distinct
# architectural emblems pinned left-to-right on the building photo; each pin's
# bay-dot count (1..4) indexes the exact character from that sorted answer.
ISIS_PUZZLE_PACKS: tuple[dict[str, Any], ...] = (
    {
        "id": "mingyueqingfeng",
        "answer": "明月清风",
        "theme_title": "清夜建筑手记",
        "items": [
            {
                "emblem": "☀",
                "emblem_name": "日晷",
                "word": "光明磊落",
                "index": 2,  # 明
                "clue": "形容人襟怀坦白、毫无私心；开头二字恰与「日晷」所沐之辉相映（四字成语）",
            },
            {
                "emblem": "🌙",
                "emblem_name": "弯月",
                "word": "花好月圆",
                "index": 3,  # 月
                "clue": "常用来祝颂佳节团圆美满，第三字即夜空清辉（四字成语）",
            },
            {
                "emblem": "🌊",
                "emblem_name": "水波",
                "word": "山清水秀",
                "index": 2,  # 清
                "clue": "赞美江南园林与山水灵秀澄澈，中间二字与水流相关（四字成语）",
            },
            {
                "emblem": "🎐",
                "emblem_name": "檐铃",
                "word": "春风化雨",
                "index": 2,  # 风
                "clue": "比喻师长潜移默化的教化，正如吹响古建檐角铜铃的和煦气息（四字成语）",
            },
        ],
    },
    {
        "id": "hainabaichuan",
        "answer": "海纳百川",
        "theme_title": "水岸营造札记",
        "items": [
            {
                "emblem": "🌊",
                "emblem_name": "沧波",
                "word": "沧海桑田",
                "index": 2,  # 海
                "clue": "比喻世事沧桑巨变，古人曾见东海三度化为农田（四字成语）",
            },
            {
                "emblem": "🌿",
                "emblem_name": "吐翠",
                "word": "吐故纳新",
                "index": 3,  # 纳
                "clue": "原指道家呼吸养生，今喻舍弃旧物、吸纳新生力量（四字成语）",
            },
            {
                "emblem": "🌸",
                "emblem_name": "百花",
                "word": "百花齐放",
                "index": 1,  # 百
                "clue": "形容春日群芳竞艳，亦喻学术与艺术流派各展其长（四字成语）",
            },
            {
                "emblem": "🌉",
                "emblem_name": "长桥",
                "word": "川流不息",
                "index": 1,  # 川
                "clue": "形容桥下江河奔涌或街巷行人车马连绵不断（四字成语）",
            },
        ],
    },
    {
        "id": "gewuzhizhi",
        "answer": "格物致知",
        "theme_title": "格致楼勘测卷",
        "items": [
            {
                "emblem": "⊞",
                "emblem_name": "窗格",
                "word": "别具一格",
                "index": 4,  # 格
                "clue": "赞美一座建筑或作品独辟蹊径、自成一派风骨（四字成语）",
            },
            {
                "emblem": "🧭",
                "emblem_name": "罗盘",
                "word": "物换星移",
                "index": 1,  # 物
                "clue": "《滕王阁序》名句，感叹四时流转、星辰移位（四字成语）",
            },
            {
                "emblem": "📜",
                "emblem_name": "书卷",
                "word": "学以致用",
                "index": 3,  # 致
                "clue": "强调读书求学不可纸上谈兵，而应落到实处（四字成语）",
            },
            {
                "emblem": "🔔",
                "emblem_name": "古钟",
                "word": "温故知新",
                "index": 3,  # 知
                "clue": "《论语》治学名言：复习旧闻而领悟新理，可以为师矣（四字成语）",
            },
        ],
    },
    {
        "id": "shangaoshuichang",
        "answer": "山高水长",
        "theme_title": "山水亭台题壁",
        "items": [
            {
                "emblem": "⛰",
                "emblem_name": "重峦",
                "word": "开门见山",
                "index": 4,  # 山
                "clue": "比喻说话写文章直截了当，宛如推开轩窗便望见远峰（四字成语）",
            },
            {
                "emblem": "🗼",
                "emblem_name": "高塔",
                "word": "登高望远",
                "index": 2,  # 高
                "clue": "重阳登塔或临楼俯瞰，站得越上、眼界越阔（四字成语）",
            },
            {
                "emblem": "💧",
                "emblem_name": "清泉",
                "word": "饮水思源",
                "index": 2,  # 水
                "clue": "喝清泉时不忘其源头，亦为百年名校广为传颂的校训精神（四字成语）",
            },
            {
                "emblem": "🏛",
                "emblem_name": "长廊",
                "word": "源远流长",
                "index": 4,  # 长
                "clue": "原指河源遥远、水流绵延，今喻历史文化底蕴深厚（四字成语）",
            },
        ],
    },
    {
        "id": "xinghechangming",
        "answer": "星河长明",
        "theme_title": "观星台密录",
        "items": [
            {
                "emblem": "✦",
                "emblem_name": "星芒",
                "word": "披星戴月",
                "index": 2,  # 星
                "clue": "形容建筑师或旅人早出晚归、在夜色星光下奔波辛劳（四字成语）",
            },
            {
                "emblem": "🌊",
                "emblem_name": "大河",
                "word": "气吞山河",
                "index": 4,  # 河
                "clue": "形容气魄宏伟壮阔，仿佛能将群峰与大江尽收胸怀（四字成语）",
            },
            {
                "emblem": "🌲",
                "emblem_name": "古柏",
                "word": "万古长青",
                "index": 3,  # 长
                "clue": "借千年松柏不凋之姿，祝愿精神与事业永葆生机（四字成语）",
            },
            {
                "emblem": "🏮",
                "emblem_name": "宫灯",
                "word": "灯火通明",
                "index": 4,  # 明
                "clue": "形容入夜后的图书馆或殿堂灯烛辉煌、亮如白昼（四字成语）",
            },
        ],
    },
    {
        "id": "wanxianggengxin",
        "answer": "万象更新",
        "theme_title": "岁首营造志",
        "items": [
            {
                "emblem": "🏯",
                "emblem_name": "千檐",
                "word": "气象万千",
                "index": 3,  # 万
                "clue": "范仲淹《岳阳楼记》赞洞庭湖光山色变化无穷、宏丽壮观（四字成语）",
            },
            {
                "emblem": "🐘",
                "emblem_name": "石象",
                "word": "包罗万象",
                "index": 4,  # 象
                "clue": "形容典籍或博物馆馆藏极其丰富，宇宙百态无所不包（四字成语）",
            },
            {
                "emblem": "⏳",
                "emblem_name": "漏刻",
                "word": "半夜三更",
                "index": 4,  # 更
                "clue": "古代以铜壶滴漏分夜为五段，子时正中即是此时辰（四字成语）",
            },
            {
                "emblem": "✨",
                "emblem_name": "新星",
                "word": "推陈出新",
                "index": 4,  # 新
                "clue": "在旧建筑肌理中注入当代设计生命，去芜存菁、创造新局（四字成语）",
            },
        ],
    },
)


def _get_profile(analysis: dict[str, Any]) -> dict[str, Any]:
    prof = analysis.get("_multifeature")
    if isinstance(prof, dict) and "grid" in prof:
        return prof
    return extract_multifeature_profile(
        analysis.get("_image_bgr"),
        analysis=analysis,
        wireframe_lines=analysis.get("_wireframe_lines"),
        glyph_match=analysis.get("glyph_match"),
    )


class ArchISISExtractCipher(CipherPlugin):
    name = "arch_isis_extract"
    mode = "puzzle_hunt"
    display_name = "建筑 ISIS 四步提取"
    badge_en = "PUZZLE HUNT · ISIS"
    description = "经典 PuzzleCat / P&KU 四步提取链（识别线索 → 按建筑实景徽记排序 → 按窗格分段索引抠字 → 拼出暗语）"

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
        bbox = list(prof["grid"].get("bbox_norm") or [0.14, 0.22, 0.86, 0.78])
        x0, y0, x1, y1 = [float(v) for v in bbox[:4]]

        pack = None
        if secret:
            cleaned_s = secret.strip()
            for p in ISIS_PUZZLE_PACKS:
                if p["answer"] == cleaned_s:
                    pack = p
                    break
        if pack is None:
            pack = ISIS_PUZZLE_PACKS[rng.randrange(len(ISIS_PUZZLE_PACKS))]

        ordered_items = list(pack["items"])
        answer = str(pack["answer"])

        # Verify extraction invariant
        extracted = "".join(it["word"][int(it["index"]) - 1] for it in ordered_items)
        if extracted != answer:
            raise RuntimeError(f"ISIS extraction mismatch: {extracted} != {answer}")

        # Place 4 unmistakable architectural landmark pins cleanly left-to-right across the facade
        pins: list[dict[str, Any]] = []
        span_x = max(0.48, x1 - x0)
        start_x = max(0.14, min(0.24, x0 + span_x * 0.08))
        end_x = min(0.86, max(0.76, x1 - span_x * 0.08))
        mid_y = (y0 + y1) * 0.5
        y_offsets = (-0.08, 0.07, -0.06, 0.08)
        for i, it in enumerate(ordered_items):
            px = start_x + (end_x - start_x) * (i / 3.0)
            py = max(0.24, min(0.76, mid_y + y_offsets[i]))
            pins.append({
                "slot": i + 1,
                "x": round(px, 4),
                "y": round(py, 4),
                "emblem": it["emblem"],
                "emblem_name": it["emblem_name"],
                "bay_dots": int(it["index"]),  # 1..4 unmistakable dots/ticks
            })

        # Shuffle clues so player MUST discover the left-to-right architectural sort order
        clue_indices = list(range(len(ordered_items)))
        rng.shuffle(clue_indices)
        if clue_indices == [0, 1, 2, 3]:
            clue_indices = [2, 0, 3, 1]

        clues_public: list[dict[str, Any]] = []
        for disp_idx, orig_idx in enumerate(clue_indices):
            it = ordered_items[orig_idx]
            clues_public.append({
                "clue_id": f"C{disp_idx + 1}",
                "letter": chr(ord("A") + disp_idx),
                "clue": it["clue"],
                "word_len": len(it["word"]),
            })

        riddle_body = (
            "这是一道经典华语 Puzzle Hunt 风格的「ISIS 四步提取题（识别 → 排序 → 索引 → 破译）」——没有任何冷门密码表。\n"
            "下方散落着 4 条被打乱顺序的文化微谜（谜底均为四字成语），而上方实景照片的建筑立面上从左至右钉着 4 枚「鎏金测绘徽记」：\n"
            "① 先逐条解出 4 道微谜的四字成语（可在下方草稿格填入）；\n"
            "② 观察每条线索与哪一枚建筑徽记意象呼应，按照片中徽记**从左到右**的位置将 4 个成语排好队；\n"
            "③ 数清每枚徽记下方亮起的金色分段圆点个数 N（1~4 颗，清晰无歧义），从对应成语中提取第 N 个汉字，连读即得暗语！"
        )
        hints = [
            "微光提示：先别急着看数字，把下方 4 道微谜的四字成语都填出来；你会发现每一条线索都在悄悄点题照片上的一枚图标徽记。",
            "破局提示：将 4 个成语按照对应徽记在照片中「从左到右」的顺序排列，再看每枚徽记下方有几颗金色圆点（●），就取该成语的第几个字！",
            "明示规则：从左到右四枚徽记对应的成语与取字位分别是——"
            + "；".join(
                f"{p['emblem']}{p['emblem_name']} →「{it['word']}」取第 {it['index']} 字"
                for p, it in zip(pins, ordered_items)
            )
            + "。",
        ]
        solution_steps = [
            "1. 识别四道微谜的四字成语：" + "、".join(f"「{it['word']}」" for it in ordered_items) + "。",
            "2. 对照建筑照片从左至右的 4 枚测绘徽记（"
            + " → ".join(f"{p['emblem']}{p['emblem_name']}" for p in pins)
            + "），将 4 个成语按对应意象排好顺序。",
            "3. 读取各徽记下方的金色分段圆点数（"
            + ", ".join(str(p["bay_dots"]) for p in pins)
            + "），依次提取每个成语的第 N 个字："
            + " + ".join(f"{it['word']}[{it['index']}]={it['word'][it['index']-1]}" for it in ordered_items)
            + f" → 最终暗语「{answer}」。",
        ]

        return {
            "submode": "puzzlehunt_arch_isis",
            "riddle_title": f"建筑 ISIS 提取 · {pack['theme_title']}",
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "puzzle_hunt",
                "subtype": "arch_isis",
                "pins": pins,
                "clues": clues_public,
            },
            "hint": hints[2],
            "hints": hints,
            "answer": answer,
            "solution_steps": solution_steps,
        }


# ---------------------------------------------------------------------------
# 2. Facade Star Battle (5x5 Nikoli Architectural Partition -> 5-char Verse)
# ---------------------------------------------------------------------------
# All 8 connected 5x5 architectural window-zone partitions verified via
# `solve_star_battle_5x5` to have EXACTLY 1 unique solution!
STAR_BATTLE_5X5_BANK: tuple[dict[str, Any], ...] = (
    {
        "id": "sb_haishang",
        "verse": "海上生明月",
        "poet": "张九龄《望月怀远》",
        "regions": [
            [0, 3, 2, 2, 2],
            [0, 3, 2, 2, 2],
            [0, 1, 1, 2, 2],
            [0, 0, 1, 1, 4],
            [0, 0, 0, 1, 4],
        ],
        "solution": (1, 3, 0, 2, 4),
    },
    {
        "id": "sb_mingyue",
        "verse": "明月松间照",
        "poet": "王维《山居秋暝》",
        "regions": [
            [0, 0, 4, 4, 4],
            [3, 3, 3, 4, 4],
            [1, 1, 3, 4, 2],
            [1, 1, 1, 2, 2],
            [1, 1, 2, 2, 2],
        ],
        "solution": (1, 4, 2, 0, 3),
    },
    {
        "id": "sb_huidang",
        "verse": "会当凌绝顶",
        "poet": "杜甫《望岳》",
        "regions": [
            [4, 4, 4, 2, 2],
            [4, 4, 4, 1, 1],
            [3, 4, 1, 1, 1],
            [3, 3, 3, 3, 0],
            [3, 3, 3, 0, 0],
        ],
        "solution": (3, 0, 2, 4, 1),
    },
    {
        "id": "sb_xingchui",
        "verse": "星垂平野阔",
        "poet": "杜甫《旅夜书怀》",
        "regions": [
            [0, 0, 4, 4, 4],
            [0, 0, 0, 4, 4],
            [3, 3, 2, 2, 4],
            [3, 3, 2, 2, 2],
            [1, 1, 2, 2, 2],
        ],
        "solution": (4, 2, 0, 3, 1),
    },
    {
        "id": "sb_damo",
        "verse": "大漠孤烟直",
        "poet": "王维《使至塞上》",
        "regions": [
            [3, 3, 0, 0, 0],
            [0, 0, 0, 4, 4],
            [2, 2, 2, 4, 4],
            [2, 2, 1, 1, 1],
            [2, 2, 1, 1, 1],
        ],
        "solution": (0, 2, 4, 1, 3),
    },
    {
        "id": "sb_changfeng",
        "verse": "长风破浪会",
        "poet": "李白《行路难》",
        "regions": [
            [3, 3, 3, 4, 4],
            [3, 3, 3, 4, 4],
            [3, 3, 0, 1, 4],
            [0, 0, 0, 1, 1],
            [0, 0, 2, 2, 2],
        ],
        "solution": (4, 1, 3, 0, 2),
    },
    {
        "id": "sb_shuying",
        "verse": "疏影横斜水",
        "poet": "林逋《山园小梅》",
        "regions": [
            [4, 4, 0, 0, 0],
            [4, 4, 4, 0, 0],
            [4, 4, 3, 3, 0],
            [4, 2, 3, 1, 0],
            [2, 2, 2, 1, 1],
        ],
        "solution": (2, 0, 3, 1, 4),
    },
    {
        "id": "sb_bairi",
        "verse": "白日依山尽",
        "poet": "王之涣《登鹳雀楼》",
        "regions": [
            [1, 1, 1, 4, 4],
            [1, 1, 1, 4, 4],
            [2, 3, 0, 0, 4],
            [2, 3, 0, 0, 0],
            [2, 2, 0, 0, 0],
        ],
        "solution": (2, 4, 1, 3, 0),
    },
)

STAR_BATTLE_DECOY_POOL: str = (
    "风云雪雨花草竹石松柏亭台楼阁廊桥拱窗轩榭钟鼓琴瑟星斗云霄江河湖泽青山碧水烟霞霜露晨昏晓暮"
)


class FacadeStarBattleCipher(CipherPlugin):
    name = "facade_star_battle"
    mode = "puzzle_hunt"
    display_name = "实景立面星战日谜"
    badge_en = "PUZZLE HUNT · STAR BATTLE"
    description = "纯逻辑 5×5 Nikoli 建筑窗格星战（唯一解）：每行、每列、每块建筑分区恰亮 1 盏星灯且互不相邻，逐层提取五言诗"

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
        bbox = list(prof["grid"].get("bbox_norm") or [0.18, 0.18, 0.82, 0.82])

        entry = STAR_BATTLE_5X5_BANK[rng.randrange(len(STAR_BATTLE_5X5_BANK))]
        regions = [list(row) for row in entry["regions"]]
        sols = solve_star_battle_5x5(regions)
        if not (len(sols) == 1 and sols[0] == tuple(entry["solution"])):
            raise RuntimeError("Star Battle uniqueness check failed")
        solution_cols = sols[0]

        if secret and len(secret.strip()) == 5 and all("\u4e00" <= ch <= "\u9fff" for ch in secret.strip()):
            answer = secret.strip()
            poet_hint = "自定五字诗眼"
        else:
            answer = str(entry["verse"])
            poet_hint = str(entry["poet"])

        # Populate 5x5 poetic character matrix (unique decoys, exact verse on the 5 star cells)
        used = set(answer)
        decoys = [ch for ch in STAR_BATTLE_DECOY_POOL if ch not in used]
        rng.shuffle(decoys)
        d_idx = 0
        char_grid: list[list[str]] = []
        for r in range(5):
            row_chars: list[str] = []
            for c in range(5):
                if c == solution_cols[r]:
                    row_chars.append(answer[r])
                else:
                    row_chars.append(decoys[d_idx % len(decoys)])
                    d_idx += 1
            char_grid.append(row_chars)

        # Find smallest region (great Tier-1 logical entry point!)
        reg_sizes = {reg: sum(1 for r in range(5) for c in range(5) if regions[r][c] == reg) for reg in range(5)}
        smallest_reg = min(reg_sizes, key=lambda k: reg_sizes[k])
        smallest_cnt = reg_sizes[smallest_reg]

        riddle_body = (
            "建筑立面的 5×5 窗阵被纵横窗棂划分为了 5 个不规则彩色建筑分区，这是一道 100% 纯逻辑唯一解的 **Nikoli 立面星战（Star Battle）**。\n"
            "请遵循三条铁律点亮建筑星灯（点击窗格循环切换：空白 → ★ 星灯 → ✕ 排除）：\n"
            "① **每行（每层楼）** 恰好点亮 1 盏星灯；\n"
            "② **每列（每纵列）** 恰好点亮 1 盏星灯；\n"
            "③ **每个同色建筑分区** 恰好点亮 1 盏星灯，且**任意两盏星灯不可上下、左右或斜对角相邻**！\n"
            "推演出唯一布局后，**从顶层第 1 行到底层第 5 行**依次连读 5 盏星灯所在窗格的汉字，即得一句五言名句！"
        )
        hints = [
            f"微光提示：星战日谜永远从「格子最少」的分区破冰！观察盘面中仅占 {smallest_cnt} 格的最小分区，它直接锁死了相邻行列的大片禁区。",
            f"破局提示：当一盏星灯亮起，它所在的整行、整列、整个分区以及周围 8 格（含斜对角）全部可以打 ✕ 排除。最终连读的五字出自「{poet_hint}」。",
            "明示规则：5 盏星灯由上至下的唯一坐标为 "
            + "、".join(f"R{r+1}C{c+1}" for r, c in enumerate(solution_cols))
            + "，依次连读对应窗格汉字即可通关！",
        ]
        solution_steps = [
            "1. 利用最小分区与「九宫互不相邻」约束逐格排除，5×5 立面星战存在数学上唯一的星灯布局。",
            "2. 唯一解坐标（第 1 行至第 5 行）："
            + " → ".join(f"R{r+1}C{c+1}({answer[r]})" for r, c in enumerate(solution_cols))
            + "。",
            f"3. 从顶层到底层连读 5 盏星灯汉字，得到五言诗句「{answer}」（{poet_hint}）。",
        ]

        return {
            "submode": "puzzlehunt_facade_star_battle",
            "riddle_title": "实景立面星战 · 五层灯火诗阵",
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "puzzle_hunt",
                "subtype": "facade_star_battle",
                "size": 5,
                "regions": regions,
                "chars": char_grid,
                "bbox_norm": bbox,
            },
            "hint": hints[2],
            "hints": hints,
            "answer": answer,
            "solution_steps": solution_steps,
        }


# ---------------------------------------------------------------------------
# 3. Facade Nonogram (5x5 Illuminated Windows -> Pixel Hanzi -> Poetic Char)
# ---------------------------------------------------------------------------
# All 8 patterns verified via `solve_nonogram_5x5` to have EXACTLY 1 unique solution!
NONOGRAM_5X5_BANK: tuple[dict[str, Any], ...] = (
    {
        "id": "nono_tian_si",
        "glyph": "田",
        "answer": "思",
        "synthesis_clue": "方田之下生一心，念念不忘百年源（猜一单字）",
        "matrix": [
            [1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1],
            [1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1],
            [1, 1, 1, 1, 1],
        ],
    },
    {
        "id": "nono_ri_ming",
        "glyph": "日",
        "answer": "明",
        "synthesis_clue": "白日已现窗格间，右侧再添一弯新「月」（猜一单字）",
        "matrix": [
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
        ],
    },
    {
        "id": "nono_shan_yan",
        "glyph": "山",
        "answer": "岩",
        "synthesis_clue": "重山凌空显影，其下稳托一块坚「石」（猜一单字）",
        "matrix": [
            [0, 0, 1, 0, 0],
            [1, 0, 1, 0, 1],
            [1, 0, 1, 0, 1],
            [1, 0, 1, 0, 1],
            [1, 1, 1, 1, 1],
        ],
    },
    {
        "id": "nono_zhong_zhong",
        "glyph": "中",
        "answer": "忠",
        "synthesis_clue": "中轴端正立于上，赤诚一「心」托于下（猜一单字）",
        "matrix": [
            [0, 0, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1],
            [1, 1, 1, 1, 1],
            [0, 0, 1, 0, 0],
        ],
    },
    {
        "id": "nono_wang_quan",
        "glyph": "王",
        "answer": "全",
        "synthesis_clue": "三横一竖显于灯窗，顶上覆以「人」字屋脊（猜一单字）",
        "matrix": [
            [1, 1, 1, 1, 1],
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
            [1, 1, 1, 1, 1],
        ],
    },
    {
        "id": "nono_mu_lin",
        "glyph": "木",
        "answer": "林",
        "synthesis_clue": "独木不成风景，将灯窗显影之字左右并立成双（猜一单字）",
        "matrix": [
            [0, 0, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [1, 0, 1, 0, 1],
        ],
    },
    {
        "id": "nono_men_wen",
        "glyph": "门",
        "answer": "问",
        "synthesis_clue": "百年校门轮廓已亮，门内藏一「口」以扣疑解惑（猜一单字）",
        "matrix": [
            [1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 1, 1],
        ],
    },
    {
        "id": "nono_jing_geng",
        "glyph": "井",
        "answer": "进",
        "synthesis_clue": "纵横井栏灯火通明，外侧绕以走之底「辶」步步向前（猜一单字）",
        "matrix": [
            [0, 1, 0, 1, 0],
            [1, 1, 1, 1, 1],
            [0, 1, 0, 1, 0],
            [1, 1, 1, 1, 1],
            [0, 1, 0, 1, 0],
        ],
    },
)


class FacadeNonogramCipher(CipherPlugin):
    name = "facade_nonogram"
    mode = "puzzle_hunt"
    display_name = "实景灯火数织日谜"
    badge_en = "PUZZLE HUNT · NONOGRAM"
    description = "纯逻辑 5×5 Nikoli 建筑亮窗数织（唯一解）：按行列数字点亮建筑夜窗，显影像素古字后再经诗意合字破译"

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
        bbox = list(prof["grid"].get("bbox_norm") or [0.18, 0.18, 0.82, 0.82])

        entry = None
        if secret:
            cleaned_s = secret.strip()
            for item in NONOGRAM_5X5_BANK:
                if item["answer"] == cleaned_s:
                    entry = item
                    break
        if entry is None:
            entry = NONOGRAM_5X5_BANK[rng.randrange(len(NONOGRAM_5X5_BANK))]

        mat = entry["matrix"]
        row_clues = [list(nonogram_line_clues(r)) for r in mat]
        col_clues = [list(nonogram_line_clues([mat[r][c] for r in range(5)])) for c in range(5)]
        sols = solve_nonogram_5x5([tuple(r) for r in row_clues], [tuple(c) for c in col_clues])
        if not (len(sols) == 1 and sols[0] == mat):
            raise RuntimeError(f"Nonogram uniqueness failed for {entry['id']}")

        glyph = str(entry["glyph"])
        answer = str(entry["answer"])
        synthesis_clue = str(entry["synthesis_clue"])

        riddle_body = (
            "入夜后的建筑立面亮起了一组 5×5 窗灯阵列，这是一道 100% 唯一解的 **Nikoli 实景数织（Nonogram）**。\n"
            "① 每一行左侧与每一列顶部的数字，代表该行/列**连续亮灯窗户**的段长（例如 `1 1 1` 表示三段长度为 1 的亮窗，段间至少隔 1 扇暗窗；`0` 表示整列全暗）。\n"
            "② 点击窗格切换「■ 亮窗 / ✕ 暗窗 / 空白」，全部行列数字变绿即完成显影；\n"
            f"③ 退后半步辨认亮窗拼出的**像素汉字**，再结合下方诗意合字线索求出最终单字：**「{synthesis_clue}」**"
        )
        hints = [
            "微光提示：优先填满数字为「5」的整行/整列，以及数字为「0」的全暗列，其余行列的连续段很快就能唯一推出！",
            f"破局提示：当你让全部行列数字都亮起绿灯时，金色亮窗会在盘面上拼出一个非常工整的汉字轮廓，再依线索「{synthesis_clue}」合成最终单字。",
            f"明示规则：5×5 数织唯一解显影出的像素古字为「{glyph}」，依诗意合字线索「{synthesis_clue}」即可拼出最终答案！",
        ]
        solution_steps = [
            f"1. 依据 5×5 行列数织提示进行唯一逻辑推演（先锁 5 与 0，再交错确定 1/3 段位）。",
            f"2. 全部亮窗点亮后，立面灯火清晰构成像素汉字「{glyph}」。",
            f"3. 结合诗意合字线索「{synthesis_clue}」，合成为最终单字「{answer}」。",
        ]

        return {
            "submode": "puzzlehunt_facade_nonogram",
            "riddle_title": "实景灯火数织 · 夜窗像素古字",
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "puzzle_hunt",
                "subtype": "facade_nonogram",
                "size": 5,
                "row_clues": row_clues,
                "col_clues": col_clues,
                "synthesis_clue": synthesis_clue,
                "bbox_norm": bbox,
            },
            "hint": hints[2],
            "hints": hints,
            "answer": answer,
            "solution_steps": solution_steps,
        }


from src.ciphers.asymmetric_coop import AsymmetricCoopCipher
from src.ciphers.puzzlehunt_extra import EXTRA_PUZZLE_HUNT_CIPHERS

PUZZLE_HUNT_CIPHERS: tuple[CipherPlugin, ...] = (
    ArchISISExtractCipher(),
    FacadeStarBattleCipher(),
    FacadeNonogramCipher(),
    *EXTRA_PUZZLE_HUNT_CIPHERS,
    AsymmetricCoopCipher(),
)

__all__ = [
    "ISIS_PUZZLE_PACKS",
    "NONOGRAM_5X5_BANK",
    "PUZZLE_HUNT_CIPHERS",
    "STAR_BATTLE_5X5_BANK",
    "ArchISISExtractCipher",
    "AsymmetricCoopCipher",
    "FacadeNonogramCipher",
    "FacadeStarBattleCipher",
    "nonogram_line_clues",
    "solve_nonogram_5x5",
    "solve_star_battle_5x5",
]
