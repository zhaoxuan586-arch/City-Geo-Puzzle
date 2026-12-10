"""2-Player Asymmetric Co-op Architectural Puzzle (`asymmetric_coop`).

Inspired by *Keep Talking and Nobody Explodes* and PuzzleCat team hunts:
  - **Role A (外勤观测员 · Observer)**: Sees the real architectural photo overlaid
    with 2 unmistakable landmark beacons (▲/◆ + R_C_ coordinates) and a 5×5 Hanzi
    facade grid with Start (S) and Goal (★) — NO walls and NO relay numbers.
  - **Role B (后方档案员 · Archivist)**: Sees NO photo and NO Hanzi characters.
    Instead, B holds 3 candidate architectural floorplan blueprints (甲/乙/丙),
    each showing its 2 landmark coordinates, internal load-bearing walls, and
    4 golden relay nodes (①②③④) along the unique path from S to ★.

Two-way asymmetry guarantees neither player can solve alone:
  1. A → B: A reports the 2 landmark coordinates from the photo so B locks onto
     the single matching blueprint out of 3.
  2. B → A: B verbally guides A step-by-step around the invisible walls and calls
     out each of the 4 golden relay nodes (①→②→③→④).
  3. A reads the 4 Hanzi characters at ①②③④ in order to form the final 4-char idiom.

Every maze is mathematically verified by `solve_coop_maze_5x5` to possess a unique
simple path from `start` to `goal`.
"""
from __future__ import annotations

from collections import deque
import random
from typing import Any

from src.multifeature_extractor import extract_multifeature_profile

from .base import CipherPlugin


def solve_coop_maze_5x5(
    h_walls: list[list[int]],
    v_walls: list[list[int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    max_paths: int = 4,
) -> list[list[tuple[int, int]]]:
    """Return all simple paths (up to `max_paths`) from `start` to `goal` in a 5×5 wall maze.

    `h_walls[r][c] == 1` blocks movement between `(r, c)` and `(r + 1, c)` (`0 <= r < 4`).
    `v_walls[r][c] == 1` blocks movement between `(r, c)` and `(r, c + 1)` (`0 <= c < 4`).
    """
    paths: list[list[tuple[int, int]]] = []
    visited: set[tuple[int, int]] = {start}
    cur: list[tuple[int, int]] = [start]

    def neighbors(r: int, c: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        if r > 0 and not h_walls[r - 1][c]:
            out.append((r - 1, c))
        if r < 4 and not h_walls[r][c]:
            out.append((r + 1, c))
        if c > 0 and not v_walls[r][c - 1]:
            out.append((r, c - 1))
        if c < 4 and not v_walls[r][c]:
            out.append((r, c + 1))
        return out

    def dfs(node: tuple[int, int]) -> None:
        if len(paths) >= max_paths:
            return
        if node == goal:
            paths.append(list(cur))
            return
        for nxt in neighbors(node[0], node[1]):
            if nxt in visited:
                continue
            visited.add(nxt)
            cur.append(nxt)
            dfs(nxt)
            cur.pop()
            visited.remove(nxt)

    dfs(start)
    return paths


def _build_tree_maze(
    open_edges: list[tuple[tuple[int, int], tuple[int, int]]],
) -> tuple[list[list[int]], list[list[int]]]:
    """Build `(h_walls, v_walls)` from a list of open adjacent cell pairs."""
    h_walls = [[1] * 5 for _ in range(4)]
    v_walls = [[1] * 4 for _ in range(5)]
    for (r1, c1), (r2, c2) in open_edges:
        if r1 == r2 and abs(c1 - c2) == 1:
            v_walls[r1][min(c1, c2)] = 0
        elif c1 == c2 and abs(r1 - r2) == 1:
            h_walls[min(r1, r2)][c1] = 0
        else:
            raise ValueError(f"Non-adjacent maze edge: {(r1, c1)} - {(r2, c2)}")
    return h_walls, v_walls


def _make_spanning_maze(
    main_path: list[tuple[int, int]],
    seed: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Deterministically extend a simple `main_path` into a 5×5 spanning-tree maze.

    Because the result is a tree (24 open edges over 25 cells), `main_path` is
    mathematically guaranteed to be the UNIQUE simple path between `main_path[0]`
    and `main_path[-1]`, while remaining cells form realistic dead-end corridors.
    """
    rng = random.Random(seed)
    open_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    in_tree: set[tuple[int, int]] = set(main_path)
    for i in range(len(main_path) - 1):
        open_edges.append((main_path[i], main_path[i + 1]))

    all_cells = [(r, c) for r in range(5) for c in range(5)]
    while len(in_tree) < 25:
        frontier: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for r, c in all_cells:
            if (r, c) in in_tree:
                continue
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 5 and 0 <= nc < 5 and (nr, nc) in in_tree:
                    frontier.append(((nr, nc), (r, c)))
        rng.shuffle(frontier)
        parent, child = frontier[0]
        open_edges.append((parent, child))
        in_tree.add(child)

    return _build_tree_maze(open_edges)


def _format_rc(rc: tuple[int, int]) -> str:
    return f"R{rc[0] + 1}C{rc[1] + 1}"


def _build_pack(
    pack_id: str,
    theme_title: str,
    answer: str,
    main_path: list[tuple[int, int]],
    relay_indices: tuple[int, int, int, int],
    landmarks: tuple[tuple[int, int], tuple[int, int]],
    decoy_a_path: list[tuple[int, int]],
    decoy_a_landmarks: tuple[tuple[int, int], tuple[int, int]],
    decoy_b_path: list[tuple[int, int]],
    decoy_b_landmarks: tuple[tuple[int, int], tuple[int, int]],
    seed: int,
) -> dict[str, Any]:
    h_w, v_w = _make_spanning_maze(main_path, seed)
    relay_cells = [main_path[i] for i in relay_indices]
    dh1, dv1 = _make_spanning_maze(decoy_a_path, seed + 101)
    d1_relays = [decoy_a_path[min(i, len(decoy_a_path) - 2)] for i in (2, 4, 6, 8)]
    dh2, dv2 = _make_spanning_maze(decoy_b_path, seed + 202)
    d2_relays = [decoy_b_path[min(i, len(decoy_b_path) - 2)] for i in (2, 4, 6, 8)]
    return {
        "id": pack_id,
        "theme_title": theme_title,
        "answer": answer,
        "start": main_path[0],
        "goal": main_path[-1],
        "main_path": main_path,
        "relay_cells": relay_cells,
        "landmarks": landmarks,
        "h_walls": h_w,
        "v_walls": v_w,
        "decoys": [
            {
                "start": decoy_a_path[0],
                "goal": decoy_a_path[-1],
                "relay_cells": d1_relays,
                "landmarks": decoy_a_landmarks,
                "h_walls": dh1,
                "v_walls": dv1,
            },
            {
                "start": decoy_b_path[0],
                "goal": decoy_b_path[-1],
                "relay_cells": d2_relays,
                "landmarks": decoy_b_landmarks,
                "h_walls": dh2,
                "v_walls": dv2,
            },
        ],
    }


COOP_MAZE_5X5_BANK: tuple[dict[str, Any], ...] = (
    _build_pack(
        "coop_xinyoulingxi",
        "星廊盲导 · 拱券暗墙",
        "心有灵犀",
        main_path=[
            (0, 0), (0, 1), (1, 1), (2, 1), (2, 2), (2, 3),
            (1, 3), (1, 4), (2, 4), (3, 4), (3, 3), (4, 3), (4, 4),
        ],
        relay_indices=(2, 5, 8, 11),
        landmarks=((0, 3), (3, 1)),
        decoy_a_path=[
            (0, 0), (1, 0), (2, 0), (2, 1), (3, 1), (3, 2),
            (2, 2), (1, 2), (1, 3), (2, 3), (3, 3), (4, 3), (4, 4),
        ],
        decoy_a_landmarks=((0, 3), (4, 1)),
        decoy_b_path=[
            (0, 0), (0, 1), (0, 2), (1, 2), (1, 3), (0, 3),
            (0, 4), (1, 4), (2, 4), (2, 3), (3, 3), (3, 4), (4, 4),
        ],
        decoy_b_landmarks=((1, 4), (3, 1)),
        seed=4101,
    ),
    _build_pack(
        "coop_tongzhougongji",
        "长廊渡口 · 双端测绘",
        "同舟共济",
        main_path=[
            (4, 0), (3, 0), (3, 1), (2, 1), (1, 1), (1, 2),
            (0, 2), (0, 3), (1, 3), (2, 3), (2, 4), (1, 4), (0, 4),
        ],
        relay_indices=(2, 5, 8, 10),
        landmarks=((0, 1), (4, 3)),
        decoy_a_path=[
            (4, 0), (4, 1), (4, 2), (3, 2), (2, 2), (2, 1),
            (1, 1), (1, 2), (1, 3), (1, 4), (0, 4),
        ],
        decoy_a_landmarks=((0, 1), (3, 4)),
        decoy_b_path=[
            (4, 0), (3, 0), (2, 0), (1, 0), (1, 1), (2, 1),
            (2, 2), (2, 3), (1, 3), (0, 3), (0, 4),
        ],
        decoy_b_landmarks=((1, 2), (4, 3)),
        seed=4202,
    ),
    _build_pack(
        "coop_zhulianbihe",
        "穹顶连璧 · 盲区穿行",
        "珠联璧合",
        main_path=[
            (0, 4), (0, 3), (1, 3), (1, 2), (0, 2), (0, 1),
            (1, 1), (2, 1), (2, 2), (3, 2), (3, 1), (4, 1), (4, 0),
        ],
        relay_indices=(2, 5, 8, 11),
        landmarks=((2, 4), (3, 0)),
        decoy_a_path=[
            (0, 4), (1, 4), (2, 4), (2, 3), (2, 2), (1, 2),
            (1, 1), (1, 0), (2, 0), (3, 0), (4, 0),
        ],
        decoy_a_landmarks=((2, 4), (4, 2)),
        decoy_b_path=[
            (0, 4), (0, 3), (0, 2), (1, 2), (2, 2), (3, 2),
            (4, 2), (4, 1), (3, 1), (3, 0), (4, 0),
        ],
        decoy_b_landmarks=((1, 4), (3, 0)),
        seed=4303,
    ),
    _build_pack(
        "coop_qinseheming",
        "钟楼和鸣 · 回廊密码",
        "琴瑟和鸣",
        main_path=[
            (0, 0), (1, 0), (1, 1), (1, 2), (0, 2), (0, 3),
            (1, 3), (2, 3), (2, 2), (3, 2), (3, 3), (3, 4), (4, 4),
        ],
        relay_indices=(2, 5, 8, 11),
        landmarks=((0, 4), (4, 1)),
        decoy_a_path=[
            (0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1),
            (3, 1), (4, 1), (4, 2), (4, 3), (4, 4),
        ],
        decoy_a_landmarks=((0, 4), (3, 0)),
        decoy_b_path=[
            (0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (1, 2),
            (1, 3), (1, 4), (2, 4), (3, 4), (4, 4),
        ],
        decoy_b_landmarks=((2, 4), (4, 1)),
        seed=4404,
    ),
    _build_pack(
        "coop_moqiwujian",
        "双塔默契 · 隔空解码",
        "默契无间",
        main_path=[
            (4, 4), (4, 3), (3, 3), (3, 2), (4, 2), (4, 1),
            (3, 1), (2, 1), (2, 2), (1, 2), (1, 1), (0, 1), (0, 0),
        ],
        relay_indices=(2, 5, 8, 11),
        landmarks=((1, 4), (2, 0)),
        decoy_a_path=[
            (4, 4), (3, 4), (2, 4), (2, 3), (1, 3), (1, 2),
            (1, 1), (2, 1), (2, 0), (1, 0), (0, 0),
        ],
        decoy_a_landmarks=((1, 4), (3, 0)),
        decoy_b_path=[
            (4, 4), (4, 3), (4, 2), (3, 2), (2, 2), (1, 2),
            (0, 2), (0, 1), (1, 1), (1, 0), (0, 0),
        ],
        decoy_b_landmarks=((0, 3), (2, 0)),
        seed=4505,
    ),
    _build_pack(
        "coop_bingjiantongxing",
        "飞檐同行 · 双视角接力",
        "并肩同行",
        main_path=[
            (2, 0), (1, 0), (0, 0), (0, 1), (1, 1), (1, 2),
            (2, 2), (3, 2), (3, 1), (4, 1), (4, 2), (4, 3), (3, 3), (2, 3), (2, 4),
        ],
        relay_indices=(3, 6, 9, 13),
        landmarks=((0, 4), (4, 0)),
        decoy_a_path=[
            (2, 0), (3, 0), (4, 0), (4, 1), (3, 1), (2, 1),
            (1, 1), (1, 2), (1, 3), (2, 3), (2, 4),
        ],
        decoy_a_landmarks=((0, 4), (4, 4)),
        decoy_b_path=[
            (2, 0), (2, 1), (1, 1), (0, 1), (0, 2), (0, 3),
            (1, 3), (1, 4), (2, 4),
        ],
        decoy_b_landmarks=((0, 3), (4, 0)),
        seed=4606,
    ),
)

COOP_DECOY_POOL: str = (
    "星月风云山河亭台楼阁廊桥拱窗轩榭钟鼓琴瑟松柏竹梅霜露烟霞江海湖泽青砖碧瓦雕梁画栋"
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


class AsymmetricCoopCipher(CipherPlugin):
    name = "asymmetric_coop"
    mode = "puzzle_hunt"
    display_name = "双人非对称协作 · 盲导星廊"
    badge_en = "PUZZLE HUNT · CO-OP A/B"
    description = "双人信息隔离协作（观测员 A 看实景地标与汉字盘 + 档案员 B 看三选一暗墙蓝图与节点序），双向口述接力破译"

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
        bbox = list(prof["grid"].get("bbox_norm") or [0.16, 0.16, 0.84, 0.84])

        pack = None
        if secret:
            cleaned = secret.strip()
            for p in COOP_MAZE_5X5_BANK:
                if p["answer"] == cleaned:
                    pack = p
                    break
        if pack is None:
            pack = COOP_MAZE_5X5_BANK[rng.randrange(len(COOP_MAZE_5X5_BANK))]

        # Mathematically verify uniqueness of the main maze path
        sols = solve_coop_maze_5x5(pack["h_walls"], pack["v_walls"], pack["start"], pack["goal"])
        if not (len(sols) == 1 and sols[0] == pack["main_path"]):
            raise RuntimeError(f"Co-op maze uniqueness failed: {pack['id']}")

        if secret and len(secret.strip()) == 4 and all("\u4e00" <= ch <= "\u9fff" for ch in secret.strip()):
            answer = secret.strip()
        else:
            answer = str(pack["answer"])

        # Populate 5x5 Hanzi grid for Role A (relay cells hold the 4 answer chars)
        relay_map = {tuple(rc): answer[idx] for idx, rc in enumerate(pack["relay_cells"])}
        used = set(answer)
        decoys = [ch for ch in COOP_DECOY_POOL if ch not in used]
        rng.shuffle(decoys)
        d_idx = 0
        char_grid: list[list[str]] = []
        for r in range(5):
            row: list[str] = []
            for c in range(5):
                if (r, c) in relay_map:
                    row.append(relay_map[(r, c)])
                else:
                    row.append(decoys[d_idx % len(decoys)])
                    d_idx += 1
            char_grid.append(row)

        # Build 3 shuffled blueprints for Role B (NO correctness marker leaked!)
        raw_bps = [
            {
                "landmarks": [list(pack["landmarks"][0]), list(pack["landmarks"][1])],
                "landmark_labels": [_format_rc(pack["landmarks"][0]), _format_rc(pack["landmarks"][1])],
                "start": list(pack["start"]),
                "goal": list(pack["goal"]),
                "relay_cells": [list(rc) for rc in pack["relay_cells"]],
                "h_walls": pack["h_walls"],
                "v_walls": pack["v_walls"],
                "_is_true": True,
            },
            *[
                {
                    "landmarks": [list(d["landmarks"][0]), list(d["landmarks"][1])],
                    "landmark_labels": [_format_rc(d["landmarks"][0]), _format_rc(d["landmarks"][1])],
                    "start": list(d["start"]),
                    "goal": list(d["goal"]),
                    "relay_cells": [list(rc) for rc in d["relay_cells"]],
                    "h_walls": d["h_walls"],
                    "v_walls": d["v_walls"],
                    "_is_true": False,
                }
                for d in pack["decoys"]
            ],
        ]
        rng.shuffle(raw_bps)
        bp_names = ("甲号蓝图", "乙号蓝图", "丙号蓝图")
        true_bp_name = bp_names[0]
        public_blueprints: list[dict[str, Any]] = []
        for idx, bp in enumerate(raw_bps):
            if bp["_is_true"]:
                true_bp_name = bp_names[idx]
            public_blueprints.append(
                {
                    "code": bp_names[idx],
                    "landmarks": bp["landmarks"],
                    "landmark_labels": bp["landmark_labels"],
                    "start": bp["start"],
                    "goal": bp["goal"],
                    "relay_cells": bp["relay_cells"],
                    "h_walls": bp["h_walls"],
                    "v_walls": bp["v_walls"],
                }
            )

        lm1, lm2 = pack["landmarks"]
        relay_coords_str = " → ".join(
            f"{'①②③④'[i]}({_format_rc(tuple(rc))})" for i, rc in enumerate(pack["relay_cells"])
        )

        riddle_body = (
            "这是一道专为**双人组队**设计的「非对称信息隔离协作题（观测员 A × 档案员 B）」，双方各自只掌握一半情报，**严禁偷看对方屏幕**，请通过口头语音接力破译：\n"
            "① **核对地标（A → B）**：外勤观测员 A 观察建筑实景图上亮起的两枚测绘地标（▲ 飞檐、◆ 拱门）所在坐标，口述报给后方档案员 B；B 在 3 份候选蓝图（甲/乙/丙）中锁定唯一吻合的真蓝图；\n"
            "② **盲导穿行（B → A）**：真蓝图上标有 A 看不见的承重暗墙与 ①②③④ 四个鎏金节点；B 从起点 S 出发，逐步口述方向指挥 A 绕墙走向终点 ★；\n"
            "③ **接力提字（A + B）**：每当走到 ①、②、③、④ 号节点，B 喊停并由 A 念出自己画面里对应窗格的汉字，按 ①②③④ 顺序连读即得四字暗语！"
        )
        hints = [
            "微光提示：先别急着走迷宫！观测员 A 必须先把 ▲ 与 ◆ 两枚建筑地标的精确行列坐标（R行C列）念给档案员 B，B 才能在甲/乙/丙三份蓝图中锁定唯一真蓝图。",
            f"破局提示：本次两枚建筑地标位于 ▲ {_format_rc(lm1)} 与 ◆ {_format_rc(lm2)}，唯一吻合的是「{true_bp_name}」。请沿该蓝图从 S 到 ★ 的唯一通路前进，在 ①②③④ 处依次停步读字。",
            f"明示规则：锁定「{true_bp_name}」后，四个鎏金节点依次为 {relay_coords_str}，由观测员 A 读取这 4 格汉字拼出四字成语即可通关！",
        ]
        solution_steps = [
            f"1. 观测员 A 读取建筑照片上的两枚地标坐标：▲ {_format_rc(lm1)}、◆ {_format_rc(lm2)}。",
            f"2. 档案员 B 比对甲/乙/丙三份蓝图，锁定唯一吻合的「{true_bp_name}」。",
            f"3. 沿「{true_bp_name}」从起点 {_format_rc(pack['start'])} 到终点 {_format_rc(pack['goal'])} 的唯一无墙通路，依次经过四个鎏金节点：{relay_coords_str}。",
            "4. 观测员 A 按 ①→②→③→④ 读取对应格汉字："
            + " + ".join(
                f"{_format_rc(tuple(rc))}={answer[i]}" for i, rc in enumerate(pack["relay_cells"])
            )
            + f" → 最终暗语「{answer}」。",
        ]

        return {
            "submode": "puzzlehunt_asymmetric_coop",
            "riddle_title": f"双人非对称协作 · {pack['theme_title']}",
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "puzzle_hunt",
                "subtype": "asymmetric_coop",
                "size": 5,
                "role_a": {
                    "landmarks": [list(lm1), list(lm2)],
                    "landmark_labels": [_format_rc(lm1), _format_rc(lm2)],
                    "start": list(pack["start"]),
                    "goal": list(pack["goal"]),
                    "chars": char_grid,
                    "bbox_norm": bbox,
                },
                "role_b": {
                    "blueprints": public_blueprints,
                },
            },
            "hint": hints[2],
            "hints": hints,
            "answer": answer,
            "solution_steps": solution_steps,
        }


__all__ = [
    "COOP_MAZE_5X5_BANK",
    "AsymmetricCoopCipher",
    "solve_coop_maze_5x5",
]
