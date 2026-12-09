"""Additional PuzzleCat-inspired Puzzle Hunt ciphers (Zero CV ambiguity, 100% logic & wordplay).

Adds 4 high-craft Puzzle Hunt mechanics to ``mode="puzzle_hunt"``:
1. ``arch_logic_zebra``  — 建筑微推理 · 爱因斯坦逻辑阵 (4×4 Logic Grid, proven unique solution)
2. ``facade_slitherlink`` — 实景建筑回路 · 数回 Slitherlink (4×4 unique single closed loop)
3. ``hanzi_dropquote``   — 建筑立柱落字诗 · 飞檐落字 (Dropquote on architectural columns)
4. ``photo_aha_rebus``   — 实景双关字谜 · 视觉离合会意 (4-frame SVG Visual Rebus)
"""
from __future__ import annotations

import hashlib
from itertools import permutations
import random
from typing import Any

from src.ciphers.base import CipherPlugin


def _det_rng(seed_str: str) -> random.Random:
    digest = hashlib.sha256(seed_str.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# ==============================================================================
# 1. Exact Mathematical Solvers (Slitherlink 4x4 & Zebra 4x4)
# ==============================================================================


def solve_slitherlink_4x4(
    clues: list[list[int | None]],
    *,
    limit: int = 2,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return up to ``limit`` valid single-loop solutions ``(hs, vs)`` for a 4×4 Slitherlink."""
    solutions: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def check_cell_row(r: int, ht: int, vr: int, hb: int) -> bool:
        for c in range(4):
            cl = clues[r][c]
            if cl is not None:
                cnt = (
                    ((ht >> c) & 1)
                    + ((hb >> c) & 1)
                    + ((vr >> c) & 1)
                    + ((vr >> (c + 1)) & 1)
                )
                if cnt != cl:
                    return False
        return True

    def check_vertex_row(v_above: int | None, h_row: int, v_below: int | None) -> bool:
        for c in range(5):
            deg = 0
            if v_above is not None:
                deg += (v_above >> c) & 1
            if v_below is not None:
                deg += (v_below >> c) & 1
            if c > 0:
                deg += (h_row >> (c - 1)) & 1
            if c < 4:
                deg += (h_row >> c) & 1
            if deg not in (0, 2):
                return False
        return True

    def is_single_loop(hs_arr: list[int], vs_arr: list[int]) -> bool:
        adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
        ec = 0
        for r in range(5):
            for c in range(4):
                if (hs_arr[r] >> c) & 1:
                    u, w = (r, c), (r, c + 1)
                    adj.setdefault(u, []).append(w)
                    adj.setdefault(w, []).append(u)
                    ec += 1
        for r in range(4):
            for c in range(5):
                if (vs_arr[r] >> c) & 1:
                    u, w = (r, c), (r + 1, c)
                    adj.setdefault(u, []).append(w)
                    adj.setdefault(w, []).append(u)
                    ec += 1
        if ec == 0:
            return False
        start = next(iter(adj))
        seen = {start}
        stack = [start]
        while stack:
            u = stack.pop()
            for nb in adj[u]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return len(seen) == len(adj)

    hs = [0] * 5
    vs = [0] * 4

    def dfs(r: int) -> None:
        if len(solutions) >= limit:
            return
        if r == 0:
            for ht in range(16):
                for vr in range(32):
                    if not check_vertex_row(None, ht, vr):
                        continue
                    hs[0], vs[0] = ht, vr
                    dfs(1)
                    if len(solutions) >= limit:
                        return
        elif r <= 3:
            for hc in range(16):
                if not check_cell_row(r - 1, hs[r - 1], vs[r - 1], hc):
                    continue
                for vc in range(32):
                    if not check_vertex_row(vs[r - 1], hc, vc):
                        continue
                    hs[r], vs[r] = hc, vc
                    dfs(r + 1)
                    if len(solutions) >= limit:
                        return
        else:
            for hb in range(16):
                if not check_cell_row(3, hs[3], vs[3], hb):
                    continue
                if not check_vertex_row(vs[3], hb, None):
                    continue
                hs[4] = hb
                if is_single_loop(hs, vs):
                    solutions.append((tuple(hs), tuple(vs)))
                    if len(solutions) >= limit:
                        return

    dfs(0)
    return solutions


def inside_cells_from_slitherlink(
    hs: tuple[int, ...],
    vs: tuple[int, ...],
) -> list[tuple[int, int]]:
    """Return sorted ``(r, c)`` cells strictly enclosed by the Slitherlink loop."""
    inside_list: list[tuple[int, int]] = []
    for r in range(4):
        inside = False
        for c in range(4):
            if (vs[r] >> c) & 1:
                inside = not inside
            if inside:
                inside_list.append((r, c))
    return inside_list


def solve_zebra_4x4(constraints: list[tuple[str, Any]]) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Exhaustively solve a 4-window Zebra puzzle over (person_perm, artifact_perm).

    Positions are window indices 0, 1, 2, 3 (left to right: ① ② ③ ④).
    Each constraint is a tuple:
      - ("person_at", person_idx, pos)
      - ("person_not_at", person_idx, pos)
      - ("artifact_at", art_idx, pos)
      - ("artifact_not_at", art_idx, pos)
      - ("person_has_artifact", person_idx, art_idx)
      - ("person_not_artifact", person_idx, art_idx)
      - ("person_left_of_person", p1, p2)         # pos(p1) < pos(p2)
      - ("person_immediate_left_of_person", p1, p2) # pos(p1) + 1 == pos(p2)
      - ("person_adjacent_artifact", p1, a1)      # |pos(p1) - pos(a1)| == 1
      - ("artifact_left_of_artifact", a1, a2)     # pos(a1) < pos(a2)
      - ("artifact_immediate_left_of_person", a1, p1) # pos(a1) + 1 == pos(p1)
    Returns list of ``(pos_of_person, pos_of_artifact)`` tuples where index is entity id and value is window 0..3.
    """
    valid: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    perms = list(permutations(range(4)))
    for p_pos in perms:
        ok_p = True
        for kind, *args in constraints:
            if kind == "person_at" and p_pos[args[0]] != args[1]:
                ok_p = False; break
            if kind == "person_not_at" and p_pos[args[0]] == args[1]:
                ok_p = False; break
            if kind == "person_left_of_person" and not (p_pos[args[0]] < p_pos[args[1]]):
                ok_p = False; break
            if kind == "person_immediate_left_of_person" and not (p_pos[args[0]] + 1 == p_pos[args[1]]):
                ok_p = False; break
        if not ok_p:
            continue
        for a_pos in perms:
            ok_a = True
            for kind, *args in constraints:
                if kind == "artifact_at" and a_pos[args[0]] != args[1]:
                    ok_a = False; break
                if kind == "artifact_not_at" and a_pos[args[0]] == args[1]:
                    ok_a = False; break
                if kind == "person_has_artifact" and p_pos[args[0]] != a_pos[args[1]]:
                    ok_a = False; break
                if kind == "person_not_artifact" and p_pos[args[0]] == a_pos[args[1]]:
                    ok_a = False; break
                if kind == "person_adjacent_artifact" and abs(p_pos[args[0]] - a_pos[args[1]]) != 1:
                    ok_a = False; break
                if kind == "artifact_left_of_artifact" and not (a_pos[args[0]] < a_pos[args[1]]):
                    ok_a = False; break
                if kind == "artifact_immediate_left_of_person" and not (a_pos[args[0]] + 1 == p_pos[args[1]]):
                    ok_a = False; break
            if ok_a:
                valid.append((p_pos, a_pos))
    return valid


# ==============================================================================
# 2. Cipher A: 建筑微推理 · 爱因斯坦逻辑阵 (arch_logic_zebra)
# ==============================================================================

ZEBRA_PUZZLE_PACKS: tuple[dict[str, Any], ...] = (
    {
        "id": "bell_tower_four_windows",
        "title": "钟楼四窗秘闻",
        "answer": "曲径通幽",
        "people": [
            {"name": "林工", "char": "曲"},
            {"name": "沈砚", "char": "径"},
            {"name": "顾青", "char": "通"},
            {"name": "周岚", "char": "幽"},
        ],
        "artifacts": ["铜浑仪", "青花壶", "古拓本", "琉璃灯"],
        "window_labels": ["①号拱窗", "②号拱窗", "③号拱窗", "④号拱窗"],
        # Unique solution:
        # pos: 0=林工(曲)+古拓本, 1=沈砚(径)+铜浑仪, 2=顾青(通)+琉璃灯, 3=周岚(幽)+青花壶
        "constraints": [
            ("person_has_artifact", 1, 0),            # 沈砚持有铜浑仪
            ("person_immediate_left_of_person", 0, 1), # 林工紧挨在沈砚的左侧
            ("artifact_at", 3, 2),                    # 琉璃灯在③号拱窗
            ("person_has_artifact", 2, 3),            # 顾青持有琉璃灯
            ("artifact_left_of_artifact", 2, 1),      # 古拓本在青花壶的左侧（不必相邻）
            ("person_not_at", 3, 0),                  # 周岚不在①号拱窗
        ],
        "clues_text": [
            "沈砚的窗台摆着「铜浑仪」。",
            "林工的拱窗紧挨在沈砚的**正左侧**。",
            "「琉璃灯」正悬挂在 **③号拱窗**，而顾青正是它的主人。",
            "「古拓本」所在的拱窗位于「青花壶」的**左侧**（不必相邻）。",
            "周岚并不在 ①号拱窗。",
        ],
    },
    {
        "id": "academy_four_studios",
        "title": "书院四斋藏书",
        "answer": "水木清华",
        "people": [
            {"name": "陆生", "char": "清"},
            {"name": "苏墨", "char": "水"},
            {"name": "谢羽", "char": "华"},
            {"name": "许衡", "char": "木"},
        ],
        "artifacts": ["端砚", "竹简", "古琴", "青瓷"],
        "window_labels": ["①号斋窗", "②号斋窗", "③号斋窗", "④号斋窗"],
        # Order from window ①->④: 苏墨(水), 许衡(木), 陆生(清), 谢羽(华) -> 水木清华
        # p_pos: 陆生=2, 苏墨=0, 谢羽=3, 许衡=1
        # a_pos: 端砚=1, 竹简=3, 古琴=0, 青瓷=2
        "constraints": [
            ("person_at", 1, 0),                      # 苏墨在①号斋窗
            ("person_has_artifact", 1, 2),            # 苏墨携带古琴
            ("person_immediate_left_of_person", 3, 0), # 许衡紧挨在陆生的正左侧
            ("person_has_artifact", 3, 0),            # 许衡案头放着端砚
            ("artifact_at", 1, 3),                    # 竹简藏在④号斋窗
            ("person_not_artifact", 0, 1),            # 陆生不持有竹简
        ],
        "clues_text": [
            "苏墨独坐于 **①号斋窗**，身旁摆着一把「古琴」。",
            "许衡的斋窗紧挨在陆生的**正左侧**，且许衡案头放着一方「端砚」。",
            "一卷「竹简」被安放在最右侧的 **④号斋窗**。",
            "陆生并不持有「竹简」。",
        ],
    },
    {
        "id": "cloister_four_seasons",
        "title": "回廊四时茶席",
        "answer": "春华秋实",
        "people": [
            {"name": "孟君", "char": "秋"},
            {"name": "季白", "char": "春"},
            {"name": "仲明", "char": "实"},
            {"name": "叔和", "char": "华"},
        ],
        "artifacts": ["龙井", "白毫", "铁观音", "普洱"],
        "window_labels": ["①号廊亭", "②号廊亭", "③号廊亭", "④号廊亭"],
        # Order ①->④: 季白(春)=0, 叔和(华)=1, 孟君(秋)=2, 仲明(实)=3 -> 春华秋实
        # a_pos: 龙井=0, 白毫=2, 铁观音=1, 普洱=3
        "constraints": [
            ("artifact_at", 0, 0),                    # ①号廊亭烹的是龙井
            ("person_has_artifact", 1, 0),            # 季白饮龙井
            ("artifact_immediate_left_of_person", 2, 0), # 铁观音紧挨在孟君的正左侧
            ("person_has_artifact", 0, 1),            # 孟君饮白毫
            ("person_left_of_person", 3, 2),          # 叔和在仲明的左侧
            ("artifact_not_at", 3, 1),                # 普洱不在②号廊亭
        ],
        "clues_text": [
            "**①号廊亭** 烹的是「龙井」，由季白主茶。",
            "烹煮「铁观音」的廊亭紧挨在孟君的**正左侧**。",
            "孟君所饮的茶品是「白毫」。",
            "叔和坐在仲明的**左侧**（不必相邻）。",
            "「普洱」并不在 ②号廊亭。",
        ],
    },
    {
        "id": "dome_four_astronomers",
        "title": "穹顶四象观星",
        "answer": "星移斗转",
        "people": [
            {"name": "秦观测", "char": "斗"},
            {"name": "韩司历", "char": "星"},
            {"name": "赵星官", "char": "转"},
            {"name": "魏推步", "char": "移"},
        ],
        "artifacts": ["六分仪", "星图卷", "沙漏", "铜矩尺"],
        "window_labels": ["①号天窗", "②号天窗", "③号天窗", "④号天窗"],
        # Order ①->④: 韩司历(星)=0, 魏推步(移)=1, 秦观测(斗)=2, 赵星官(转)=3 -> 星移斗转
        # a_pos: 六分仪=2, 星图卷=0, 沙漏=3, 铜矩尺=1
        "constraints": [
            ("person_has_artifact", 0, 0),            # 秦观测使用六分仪
            ("artifact_at", 0, 2),                    # 六分仪架在③号天窗
            ("person_immediate_left_of_person", 1, 3), # 韩司历紧挨在魏推步的正左侧
            ("person_has_artifact", 2, 2),            # 赵星官带着沙漏
            ("artifact_left_of_artifact", 1, 3),      # 星图卷在铜矩尺的左侧
            ("person_not_at", 2, 0),                  # 赵星官不在①号天窗
        ],
        "clues_text": [
            "秦观测使用「六分仪」，且它正架设在 **③号天窗**。",
            "韩司历的天窗紧挨在魏推步的**正左侧**。",
            "赵星官随身带着一只「沙漏」，且他不在 ①号天窗。",
            "「星图卷」所在的观测位在「铜矩尺」的**左侧**。",
        ],
    },
    {
        "id": "pagoda_four_lanterns",
        "title": "古塔四层守夜",
        "answer": "风雅颂歌",
        "people": [
            {"name": "程画师", "char": "颂"},
            {"name": "杜诗人", "char": "风"},
            {"name": "温乐师", "char": "雅"},
            {"name": "柳书生", "char": "歌"},
        ],
        "artifacts": ["荷花灯", "走马灯", "宫灯", "琉璃盏"],
        "window_labels": ["①号塔窗", "②号塔窗", "③号塔窗", "④号塔窗"],
        # Order ①->④: 杜诗人(风)=0, 温乐师(雅)=1, 程画师(颂)=2, 柳书生(歌)=3 -> 风雅颂歌
        # a_pos: 荷花灯=1, 走马灯=3, 宫灯=0, 琉璃盏=2
        "constraints": [
            ("person_has_artifact", 2, 0),            # 温乐师点着荷花灯
            ("artifact_at", 0, 1),                    # 荷花灯在②号塔窗
            ("person_immediate_left_of_person", 0, 3), # 程画师紧挨在柳书生的正左侧
            ("person_has_artifact", 1, 2),            # 杜诗人提着宫灯
            ("artifact_at", 1, 3),                    # 走马灯挂在④号塔窗
            ("person_not_artifact", 0, 1),            # 程画师不持有走马灯
        ],
        "clues_text": [
            "温乐师点着一盏「荷花灯」，正好位于 **②号塔窗**。",
            "程画师的塔窗紧挨在柳书生的**正左侧**。",
            "杜诗人提着一盏「宫灯」。",
            "「走马灯」高挂在最右侧的 **④号塔窗**，且程画师并不持有它。",
        ],
    },
    {
        "id": "pavilion_four_seals",
        "title": "石亭四印铭文",
        "answer": "匠心独运",
        "people": [
            {"name": "欧阳匠", "char": "独"},
            {"name": "公输子", "char": "匠"},
            {"name": "墨守拙", "char": "心"},
            {"name": "班巧手", "char": "运"},
        ],
        "artifacts": ["墨斗", "鲁班尺", "青铜规", "玉悬锤"],
        "window_labels": ["①号石龛", "②号石龛", "③号石龛", "④号石龛"],
        # Order ①->④: 公输子(匠)=0, 墨守拙(心)=1, 欧阳匠(独)=2, 班巧手(运)=3 -> 匠心独运
        # a_pos: 墨斗=0, 鲁班尺=2, 青铜规=1, 玉悬锤=3
        "constraints": [
            ("person_at", 1, 0),                      # 公输子在①号石龛
            ("person_has_artifact", 1, 0),            # 公输子使用墨斗
            ("person_has_artifact", 0, 1),            # 欧阳匠使用鲁班尺
            ("artifact_immediate_left_of_person", 2, 0), # 青铜规紧挨在欧阳匠的正左侧
            ("person_left_of_person", 2, 3),          # 墨守拙在班巧手的左侧
            ("artifact_at", 3, 3),                    # 玉悬锤在④号石龛
        ],
        "clues_text": [
            "公输子立于 **①号石龛**，手持一只「墨斗」。",
            "欧阳匠的宝器是「鲁班尺」。",
            "「青铜规」所在的石龛紧挨在欧阳匠的**正左侧**。",
            "「玉悬锤」安放在 **④号石龛**，且墨守拙位于班巧手的**左侧**。",
        ],
    },
)


class ArchLogicZebraCipher(CipherPlugin):
    name = "arch_logic_zebra"
    mode = "puzzle_hunt"
    display_name = "建筑微推理 · 爱因斯坦逻辑阵"
    badge_en = "LOGIC GRID · ZEBRA"
    description = "PuzzleCat 经典 4×4 逻辑阵：零机器误差，依据精炼线索唯一锁定四窗人物与器物，按①→④窗序提取四字密语。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str,
        rng: random.Random,
    ) -> dict[str, Any]:
        pack = rng.choice(ZEBRA_PUZZLE_PACKS)
        sols = solve_zebra_4x4(list(pack["constraints"]))
        if len(sols) != 1:
            raise ValueError(f"Zebra pack {pack['id']} does not have unique solution (got {len(sols)})")
        p_pos, a_pos = sols[0]
        # Build ordered answer from window 0..3
        win_to_person = {pos: idx for idx, pos in enumerate(p_pos)}
        win_to_art = {pos: idx for idx, pos in enumerate(a_pos)}
        answer = "".join(pack["people"][win_to_person[w]]["char"] for w in range(4))

        # 4 crisp SVG architectural window badges placed across the photo
        window_pins = []
        x_slots = [18.0, 39.5, 60.5, 82.0]
        for w in range(4):
            window_pins.append(
                {
                    "slot": w + 1,
                    "label": pack["window_labels"][w],
                    "x_pct": x_slots[w],
                    "y_pct": round(42.0 + (4.5 if w % 2 else -4.5), 1),
                }
            )

        payload = {
            "type": "puzzle_hunt",
            "subtype": "arch_logic_zebra",
            "title": pack["title"],
            "window_pins": window_pins,
            "window_labels": list(pack["window_labels"]),
            "people": list(pack["people"]),
            "artifacts": list(pack["artifacts"]),
            "clues": list(pack["clues_text"]),
        }

        hints = [
            f"微光提示：先在下方逻辑矩阵中把已经明确给出窗号的线索直接标上「✓」，并将同行同列的其余格标「✕」。",
            f"破局提示：利用「正左侧」相邻关系锁死连续两窗，再结合唯一器物归属即可推出全部 4 扇窗的对应人物。",
            f"明示指引：①→④ 号窗的人物依次为：{' → '.join(pack['people'][win_to_person[w]]['name'] for w in range(4))}，连读每人对应的藏字即得最终密语。",
        ]
        steps = [
            "利用 4×4 逻辑阵逐条排除，本案在数学上仅有唯一解：",
            "；".join(
                f"{pack['window_labels'][w]}＝{pack['people'][win_to_person[w]]['name']}（藏字「{pack['people'][win_to_person[w]]['char']}」/ {pack['artifacts'][win_to_art[w]]}）"
                for w in range(4)
            )
            + "。",
            f"按 ①→②→③→④ 窗序连读四枚藏字，得到最终密语「{answer}」。",
        ]
        return {
            "submode": self.name,
            "cipher": self.name,
            "cipher_display_name": self.display_name,
            "cipher_badge_en": self.badge_en,
            "riddle_title": f"建筑微推理 · {pack['title']}",
            "riddle_body": (
                f"实景建筑立面上标出了由左至右 4 扇编号窗位（①→④）。请阅读下方 {len(pack['clues_text'])} 条逻辑线索，"
                "在交互推理矩阵中点击切换「✓ 确认 / ✕ 排除」，唯一锁定每位人物所在的窗位；"
                "最后按 **①→②→③→④** 从左到右依次连读每人对应的「藏字」，拼出四字密语！"
            ),
            "answer": answer,
            "accepted_answers": [answer],
            "cipher_payload": payload,
            "hint": hints[2],
            "hints": hints,
            "solution_steps": steps,
            "visual_clues_used": ["实景立面四窗测绘门牌（纯逻辑推理 · 零 CV 误差）"],
        }


# ==============================================================================
# 3. Cipher B: 实景建筑回路 · 数回 Slitherlink 4×4 (facade_slitherlink)
# ==============================================================================

SLITHERLINK_4X4_BANK: tuple[dict[str, Any], ...] = (
    {
        "id": "sl_qujing",
        "answer": "曲径通幽",
        "clues": [
            [1, None, None, 0],
            [None, 2, 2, 0],
            [1, 2, None, None],
            [None, 1, 1, None],
        ],
        "inside": [(0, 1), (1, 1), (2, 1), (2, 2)],
    },
    {
        "id": "sl_qingfeng",
        "answer": "清风明月",
        "clues": [
            [None, 1, 1, 0],
            [None, 1, None, 1],
            [2, None, None, None],
            [0, None, 0, 0],
        ],
        "inside": [(1, 0), (1, 1), (1, 2), (2, 1)],
    },
    {
        "id": "sl_shanshui",
        "answer": "山水清音",
        "clues": [
            [None, 1, 1, 0],
            [2, 2, 3, 1],
            [None, None, 2, None],
            [1, None, None, None],
        ],
        "inside": [(1, 1), (1, 2), (2, 0), (2, 1)],
    },
    {
        "id": "sl_fangyuan",
        "answer": "方圆有度",
        "clues": [
            [0, 1, None, 0],
            [None, 2, None, 1],
            [1, None, None, None],
            [None, 1, 1, 0],
        ],
        "inside": [(1, 1), (1, 2), (2, 1), (2, 2)],
    },
    {
        "id": "sl_xinghe",
        "answer": "星河长明",
        "clues": [
            [None, 1, 3, None],
            [0, 2, 2, 1],
            [None, None, None, None],
            [None, 1, 1, 0],
        ],
        "inside": [(0, 2), (1, 2), (2, 1), (2, 2)],
    },
    {
        "id": "sl_yanzhu",
        "answer": "云卷云舒",
        "clues": [
            [3, 2, 2, None],
            [None, 2, None, 1],
            [0, 1, None, None],
            [0, None, 0, None],
        ],
        "inside": [(0, 0), (0, 1), (1, 1), (1, 2)],
    },
)

_SLITHER_DECOY_CHARS = "石砖瓦木廊桥亭阁轩榭楼台钟鼓泉竹松柏梅兰菊鹤霜露霞虹烟岚"


class FacadeSlitherlinkCipher(CipherPlugin):
    name = "facade_slitherlink"
    mode = "puzzle_hunt"
    display_name = "实景建筑回路 · 数回 4×4"
    badge_en = "NIKOLI · SLITHERLINK"
    description = "Nikoli 经典 4×4 唯一解数回：沿建筑立面点阵围出唯一不交叉闭合回路，读出圈内四枚汉字密语。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str,
        rng: random.Random,
    ) -> dict[str, Any]:
        pack = rng.choice(SLITHERLINK_4X4_BANK)
        clues = pack["clues"]
        answer = pack["answer"]
        inside_cells = list(pack["inside"])
        inside_map = {pos: answer[idx] for idx, pos in enumerate(inside_cells)}

        # Fill decoy chars for outside cells without reusing answer chars
        decoys = [ch for ch in _SLITHER_DECOY_CHARS if ch not in answer]
        rng.shuffle(decoys)
        chars_grid: list[list[str]] = []
        d_idx = 0
        for r in range(4):
            row_ch: list[str] = []
            for c in range(4):
                if (r, c) in inside_map:
                    row_ch.append(inside_map[(r, c)])
                else:
                    row_ch.append(decoys[d_idx % len(decoys)])
                    d_idx += 1
            chars_grid.append(row_ch)

        payload = {
            "type": "puzzle_hunt",
            "subtype": "facade_slitherlink",
            "clues": clues,
            "chars": chars_grid,
        }
        hints = [
            "微光提示：先从数字「0」四周全部画 ✕ 排除入手，再观察数字「3」与边缘的必连边。",
            "破局提示：闭合回路不能分叉、不能自交，且整张盘面只能有**一条**完整回路；每格数字变绿即表示该格边数恰好满足。",
            f"明示指引：唯一闭合回路恰好圈住以下 4 格（行,列，1起算）：{' → '.join(f'R{r+1}C{c+1}' for r, c in inside_cells)}，顺读即得四字密语。",
        ]
        steps = [
            "依 Nikoli 数回规则（每格四周选边数等于格内数字、全盘形成唯一不交叉单一闭合回路），本盘面在数学上有唯一解。",
            "唯一回路内部恰好包含 4 个建筑窗格："
            + " → ".join(f"R{r+1}C{c+1}({inside_map[(r, c)]})" for r, c in inside_cells)
            + "。",
            f"按从上到下、从左到右连读圈内四字，得到最终密语「{answer}」。",
        ]
        return {
            "submode": self.name,
            "cipher": self.name,
            "cipher_display_name": self.display_name,
            "cipher_badge_en": self.badge_en,
            "riddle_title": "实景建筑回路 · 数回 4×4",
            "riddle_body": (
                "建筑立面展开为一座 100% 唯一解的 **4×4 数回（Slitherlink）** 点阵。\n"
                "① 点击相邻点之间的边，切换「发光金线 / ✕ 排除 / 空白」，使每个数字格四周的连线数恰好等于该数字；\n"
                "② 所有金线必须首尾相连，形成**唯一一条**不分叉、不交叉的闭合回路；\n"
                "③ 回路闭合后，按**从上到下、从左到右**顺读**被回路圈在内部**的 4 个汉字，即得最终密语！"
            ),
            "answer": answer,
            "accepted_answers": [answer],
            "cipher_payload": payload,
            "hint": hints[2],
            "hints": hints,
            "solution_steps": steps,
            "visual_clues_used": ["实景立面 4×4 数回唯一解回路（纯逻辑 · 零 CV 误差）"],
        }


# ==============================================================================
# 4. Cipher C: 建筑立柱落字诗 · 飞檐落字 (hanzi_dropquote)
# ==============================================================================

DROPQUOTE_PACKS: tuple[dict[str, Any], ...] = (
    {
        "id": "dq_haishang",
        "title": "飞檐望月联",
        "poet": "张九龄《望月怀远》",
        "rows": ["海上生明月", "天涯共此时"],
        # Highlighted (row, col) extraction slots -> 4 chars: 明月共时? Better: real idiom/phrase!
        # Let's extract a meaningful 4-char poetic phrase: 海(0,0) 月(0,4) 天(1,0) 时(1,4)?
        # Even better: 4 real idiom chars!
        # 行1: 海 上 生 明 月  行2: 天 涯 共 此 时 -> 海(0,0) 天(1,0) 明(0,3) 月(0,4) -> 海天明月!
        "extract_slots": [(0, 0), (1, 0), (0, 3), (0, 4)],
        "answer": "海天明月",
    },
    {
        "id": "dq_huanghe",
        "title": "登楼望川联",
        "poet": "王之涣《登鹳雀楼》",
        "rows": ["白日依山尽", "黄河入海流"],
        # 山(0,3) 河(1,1) 日(0,1) 尽? Better: 白(0,0) 日(0,1) 山(0,3) 河(1,1) -> 山河日白? No:
        # 山(0,3) 河(1,1) 入(1,2) 海(1,3) -> 山河入海!
        "extract_slots": [(0, 3), (1, 1), (1, 2), (1, 3)],
        "answer": "山河入海",
    },
    {
        "id": "dq_chunxiao",
        "title": "春晓听风联",
        "poet": "孟浩然《春晓》",
        "rows": ["春眠不觉晓", "处处闻啼鸟"],
        # 春(0,0) 晓(0,4) 闻(1,2) 鸟(1,4) -> 春晓闻鸟? Even better:
        # 处(1,0) 处(1,1) 春(0,0) 晓(0,4) -> 春晓处处? No, let's use distinct cols or natural order!
        # (0,0)春 (0,4)晓 (1,2)闻 (1,3)啼 -> 春晓闻啼 (still 4 distinct chars)
        # Better poem with famous 4-char phrase:
        # 杜甫《春望》: 国破山河在 / 城春草木深 -> 山(0,2) 河(0,3) 草(1,2) 木(1,3) -> 山河草木!
        "poet": "杜甫《春望》",
        "rows": ["国破山河在", "城春草木深"],
        "extract_slots": [(0, 2), (0, 3), (1, 2), (1, 3)],
        "answer": "山河草木",
    },
    {
        "id": "dq_shanju",
        "title": "秋暝松泉联",
        "poet": "王维《山居秋暝》",
        "rows": ["明月松间照", "清泉石上流"],
        # 明(0,0) 月(0,1) 清(1,0) 泉(1,1) -> 明月清泉!
        "extract_slots": [(0, 0), (0, 1), (1, 0), (1, 1)],
        "answer": "明月清泉",
    },
    {
        "id": "dq_jingsi",
        "title": "静夜霜月联",
        "poet": "李白《静夜思》",
        "rows": ["床前明月光", "疑是地上霜"],
        # 明(0,2) 月(0,3) 上(1,3) 霜(1,4)? Even better:
        # 前(0,1) 光? No: 明(0,2) 月(0,3) 如? -> 月(0,3) 光(0,4) 地(1,2) 霜(1,4) -> 月光地霜?
        # Let's use 王勃/杜甫: 星垂平野阔 / 月涌大江流 -> 星(0,0) 月(1,0) 江(1,3) 流(1,4) -> 星月江流!
        "poet": "杜甫《旅夜书怀》",
        "rows": ["星垂平野阔", "月涌大江流"],
        "extract_slots": [(0, 0), (1, 0), (1, 3), (1, 4)],
        "answer": "星月江流",
    },
    {
        "id": "dq_xihu",
        "title": "曲院荷风联",
        "poet": "杨万里 / 经典楹联",
        "rows": ["泉眼无声惜", "树阴照水爱"],
        # Better: 完整五言绝句名联! 韦应物/柳宗元: 千山鸟飞绝 / 万径人踪灭 -> 千(0,0) 山(0,1) 万(1,0) 径(1,1) -> 千山万径!
        "poet": "柳宗元《江雪》",
        "rows": ["千山鸟飞绝", "万径人踪灭"],
        "extract_slots": [(0, 0), (0, 1), (1, 0), (1, 1)],
        "answer": "千山万径",
    },
)


class HanziDropquoteCipher(CipherPlugin):
    name = "hanzi_dropquote"
    mode = "puzzle_hunt"
    display_name = "建筑立柱落字诗 · 飞檐落字"
    badge_en = "DROPQUOTE · COLUMNS"
    description = "PuzzleCat 经典中文落字谜：每根建筑立柱悬挂打乱的汉字瓦当，落入下方还原五言名联，按鎏金编号槽提取四字暗语。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str,
        rng: random.Random,
    ) -> dict[str, Any]:
        pack = rng.choice(DROPQUOTE_PACKS)
        rows = list(pack["rows"])
        extract_slots = list(pack["extract_slots"])
        answer = "".join(rows[r][c] for r, c in extract_slots)

        # Build 5 columns with shuffled hanging characters (deterministic swap so it's never trivially unshuffled)
        columns: list[list[str]] = []
        for c in range(5):
            col_chars = [rows[0][c], rows[1][c]]
            # Swap roughly half of columns deterministically so player must deduce each column
            if (c % 2 == 0) ^ (rng.random() < 0.5):
                col_chars.reverse()
            columns.append(col_chars)

        # Guarantee at least 3 columns are swapped
        swapped = sum(1 for c in range(5) if columns[c][0] != rows[0][c])
        if swapped < 3:
            for c in range(5):
                if columns[c][0] == rows[0][c]:
                    columns[c].reverse()
                    swapped += 1
                if swapped >= 3:
                    break

        payload = {
            "type": "puzzle_hunt",
            "subtype": "hanzi_dropquote",
            "title": pack["title"],
            "poet_hint": pack["poet"],
            "columns": columns,
            "num_rows": 2,
            "num_cols": 5,
            "extract_slots": [[r, c] for r, c in extract_slots],
        }
        hints = [
            "微光提示：每根立柱顶部的 2 枚汉字只能落入**正下方同一列**的上下两格中（或上或下），不可跨列移动。",
            f"破局提示：这是一联脍炙人口的五言名句，出自「{pack['poet']}」。点击同一列中的任意格即可一键对调上下两字。",
            f"明示指引：还原后的两句诗为「{rows[0]} / {rows[1]}」，依次读取标有 ①②③④ 的鎏金槽位即得最终暗语。",
        ]
        steps = [
            f"逐列将 5 根立柱的汉字瓦当落入正下方两行，还原五言名联：「{rows[0]}，{rows[1]}」（{pack['poet']}）。",
            "按鎏金序号 ①→②→③→④ 提取指定槽位汉字："
            + " + ".join(
                f"第{r+1}行第{c+1}列({rows[r][c]})" for r, c in extract_slots
            )
            + f" → 最终暗语「{answer}」。",
        ]
        return {
            "submode": self.name,
            "cipher": self.name,
            "cipher_display_name": self.display_name,
            "cipher_badge_en": self.badge_en,
            "riddle_title": f"建筑立柱落字诗 · {pack['title']}",
            "riddle_body": (
                "实景建筑立面垂下 5 根测绘立柱，每根立柱上方悬挂着 2 枚被打乱上下的汉字瓦当。\n"
                "① 每列汉字只能落入**正下方同一列**的两行诗格中；点击任意一列即可上下对调落字；\n"
                "② 将 5 列全部落准、还原整联五言名诗后，按鎏金编号 **①→②→③→④** 依次读取高亮槽位汉字，拼出四字暗语！"
            ),
            "answer": answer,
            "accepted_answers": [answer],
            "cipher_payload": payload,
            "hint": hints[2],
            "hints": hints,
            "solution_steps": steps,
            "visual_clues_used": ["实景建筑五立柱测绘线框（中文落字诗 · 零 CV 误差）"],
        }


# ==============================================================================
# 5. Cipher D: 实景双关字谜 · 视觉离合会意 (photo_aha_rebus)
# ==============================================================================

REBUS_PACKS: tuple[dict[str, Any], ...] = (
    {
        "id": "rebus_mingyue",
        "title": "窗棂四象离合谜",
        "answer": "明月清风",
        "frames": [
            {
                "frame": "A",
                "svg_kind": "side_by_side",
                "left": "日",
                "right": "月",
                "caption": "晨曦与银钩并肩同框",
                "char": "明",
                "explain": "日 + 月 并肩合字 → 明",
            },
            {
                "frame": "B",
                "svg_kind": "minus_part",
                "base": "朋",
                "sub": "一半",
                "caption": "故友成双，独留其半",
                "char": "月",
                "explain": "「朋」去其半 → 月",
            },
            {
                "frame": "C",
                "svg_kind": "side_by_side",
                "left": "氵",
                "right": "青",
                "caption": "三点碧水润丹青",
                "char": "清",
                "explain": "氵 + 青 合字 → 清",
            },
            {
                "frame": "D",
                "svg_kind": "enclose",
                "outer": "几",
                "inner": "乂",
                "caption": "玉几之下，双翼交错生凉",
                "char": "风",
                "explain": "几 中藏 乂（简体风字构型）→ 风",
            },
        ],
    },
    {
        "id": "rebus_siyuan",
        "title": "百年门楣拆字谜",
        "answer": "思源致远",
        "frames": [
            {
                "frame": "A",
                "svg_kind": "top_bottom",
                "top": "田",
                "bottom": "心",
                "caption": "方寸良田，深植于心",
                "char": "思",
                "explain": "上「田」下「心」→ 思",
            },
            {
                "frame": "B",
                "svg_kind": "side_by_side",
                "left": "氵",
                "right": "原",
                "caption": "活水出高原，饮之不忘",
                "char": "源",
                "explain": "氵 + 原 → 源",
            },
            {
                "frame": "C",
                "svg_kind": "side_by_side",
                "left": "至",
                "right": "攵",
                "caption": "既已抵「至」，更以「攵」行之",
                "char": "致",
                "explain": "至 + 攵 → 致",
            },
            {
                "frame": "D",
                "svg_kind": "enclose",
                "outer": "辶",
                "inner": "元",
                "caption": "初「元」踏上漫漫行路",
                "char": "远",
                "explain": "走之底「辶」承托「元」→ 远",
            },
        ],
    },
    {
        "id": "rebus_shiguang",
        "title": "廊影四境会意谜",
        "answer": "时光静好",
        "frames": [
            {
                "frame": "A",
                "svg_kind": "side_by_side",
                "left": "日",
                "right": "寸",
                "caption": "一寸光阴一寸金",
                "char": "时",
                "explain": "日 + 寸 → 时",
            },
            {
                "frame": "B",
                "svg_kind": "top_bottom",
                "top": "⺌",
                "bottom": "兀",
                "caption": "高台之上，三束晨芒绽放",
                "char": "光",
                "explain": "⺌ 覆于 兀 上 → 光",
            },
            {
                "frame": "C",
                "svg_kind": "side_by_side",
                "left": "青",
                "right": "争",
                "caption": "青色之中，不再相争",
                "char": "静",
                "explain": "青 + 争 → 静",
            },
            {
                "frame": "D",
                "svg_kind": "side_by_side",
                "left": "女",
                "right": "子",
                "caption": "母子相依，岁岁安然",
                "char": "好",
                "explain": "女 + 子 → 好",
            },
        ],
    },
    {
        "id": "rebus_xingchen",
        "title": "穹顶星辰离合谜",
        "answer": "星火燎原",
        "frames": [
            {
                "frame": "A",
                "svg_kind": "top_bottom",
                "top": "日",
                "bottom": "生",
                "caption": "白日坠落，生出漫天微芒",
                "char": "星",
                "explain": "上「日」下「生」→ 星",
            },
            {
                "frame": "B",
                "svg_kind": "minus_part",
                "base": "炎",
                "sub": "去其上",
                "caption": "双焰熄其半，尚留一点明",
                "char": "火",
                "explain": "「炎」去上部一火 → 火",
            },
            {
                "frame": "C",
                "svg_kind": "side_by_side",
                "left": "火",
                "right": "尞",
                "caption": "星芒遇「尞」，漫野成焰",
                "char": "燎",
                "explain": "火 + 尞 → 燎",
            },
            {
                "frame": "D",
                "svg_kind": "enclose",
                "outer": "厂",
                "inner": "白小",
                "caption": "崖壁之下，白水细流",
                "char": "原",
                "explain": "厂 内含 白 + 小 → 原",
            },
        ],
    },
    {
        "id": "rebus_qingyun",
        "title": "飞阁流云会意谜",
        "answer": "闲云野鹤",
        "frames": [
            {
                "frame": "A",
                "svg_kind": "enclose",
                "outer": "门",
                "inner": "木",
                "caption": "柴门半掩，古木静立其间",
                "char": "闲",
                "explain": "门 中藏 木 → 闲",
            },
            {
                "frame": "B",
                "svg_kind": "top_bottom",
                "top": "二",
                "bottom": "厶",
                "caption": "天际两横，下托一团轻絮",
                "char": "云",
                "explain": "上「二」下「厶」→ 云",
            },
            {
                "frame": "C",
                "svg_kind": "side_by_side",
                "left": "里",
                "right": "予",
                "caption": "乡里之外，天地所予",
                "char": "野",
                "explain": "里 + 予 → 野",
            },
            {
                "frame": "D",
                "svg_kind": "side_by_side",
                "left": "隺",
                "right": "鸟",
                "caption": "高飞之「隺」，羽翼成「鸟」",
                "char": "鹤",
                "explain": "隺 + 鸟 → 鹤",
            },
        ],
    },
    {
        "id": "rebus_guangming",
        "title": "石阶四景双关谜",
        "answer": "海纳百川",
        "frames": [
            {
                "frame": "A",
                "svg_kind": "side_by_side",
                "left": "氵",
                "right": "每",
                "caption": "水聚每一滴，终成浩渺",
                "char": "海",
                "explain": "氵 + 每 → 海",
            },
            {
                "frame": "B",
                "svg_kind": "side_by_side",
                "left": "纟",
                "right": "内",
                "caption": "丝缕尽收于「内」",
                "char": "纳",
                "explain": "纟 + 内 → 纳",
            },
            {
                "frame": "C",
                "svg_kind": "top_bottom",
                "top": "一",
                "bottom": "白",
                "caption": "一横覆于纯白之上",
                "char": "百",
                "explain": "上「一」下「白」→ 百",
            },
            {
                "frame": "D",
                "svg_kind": "triple_stream",
                "left": "丿",
                "mid": "丨",
                "right": "丨",
                "caption": "三道纵流并驱入海",
                "char": "川",
                "explain": "三水并流象形 → 川",
            },
        ],
    },
)


class PhotoAhaRebusCipher(CipherPlugin):
    name = "photo_aha_rebus"
    mode = "puzzle_hunt"
    display_name = "实景双关字谜 · 视觉离合"
    badge_en = "VISUAL REBUS · AHA"
    description = "PuzzleCat 视觉离合会意谜：照片叠加 4 个取景框，每框呈献一道中文构型视觉字谜，按 A→B→C→D 连读得出四字成语。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str,
        rng: random.Random,
    ) -> dict[str, Any]:
        pack = rng.choice(REBUS_PACKS)
        frames = list(pack["frames"])
        answer = "".join(f["char"] for f in frames)

        # Strip answer/explain from public payload so ZERO spoilers leak!
        public_frames = []
        x_slots = [19.0, 40.0, 60.0, 81.0]
        for idx, f in enumerate(frames):
            pub = {k: v for k, v in f.items() if k not in ("char", "explain")}
            pub["x_pct"] = x_slots[idx]
            pub["y_pct"] = round(36.0 + (18.0 if idx % 2 else 0.0), 1)
            public_frames.append(pub)

        payload = {
            "type": "puzzle_hunt",
            "subtype": "photo_aha_rebus",
            "title": pack["title"],
            "frames": public_frames,
        }
        hints = [
            "微光提示：每张取景卡都是一道经典的中文视觉离合/会意字谜，直接观察图中偏旁部首的「左右并列 / 上下叠放 / 内外包裹 / 减半」空间关系即可。",
            f"破局提示：4 张取景卡按 A→B→C→D 依次拼出的是一则耳熟能详的四字成语；前两字构成意象「{frames[0]['caption']} / {frames[1]['caption']}」。",
            "明示拆解：" + "；".join(f"框{f['frame']}（{f['explain']}）" for f in frames) + "。",
        ]
        steps = [
            "逐框破译 4 张实景视觉离合卡：",
            *[f"取景框 {f['frame']}：{f['explain']}。" for f in frames],
            f"按 A→B→C→D 顺序连读四字，得到最终成语「{answer}」。",
        ]
        return {
            "submode": self.name,
            "cipher": self.name,
            "cipher_display_name": self.display_name,
            "cipher_badge_en": self.badge_en,
            "riddle_title": f"实景双关字谜 · {pack['title']}",
            "riddle_body": (
                "建筑实景上锁定了 **A、B、C、D** 四处取景框，每处取景框各封存着一张中文「视觉离合会意」字谜卡。\n"
                "观察每张卡片中笔画与部首的空间位置关系（并列、上下、包裹或裁剪），逐一猜出对应的单个汉字，按 **A→B→C→D** 连读即得四字密语！"
            ),
            "answer": answer,
            "accepted_answers": [answer],
            "cipher_payload": payload,
            "hint": hints[2],
            "hints": hints,
            "solution_steps": steps,
            "visual_clues_used": ["实景照片四取景框 SVG 视觉离合字谜（零 CV 误差）"],
        }


EXTRA_PUZZLE_HUNT_CIPHERS: tuple[CipherPlugin, ...] = (
    ArchLogicZebraCipher(),
    FacadeSlitherlinkCipher(),
    HanziDropquoteCipher(),
    PhotoAhaRebusCipher(),
)
