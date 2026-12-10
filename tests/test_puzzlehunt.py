"""Tests for all 8 PuzzleCat-inspired Puzzle Hunt mechanics (incl. 2P Asymmetric Co-op) and both Shell Meta campaigns."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2

try:
    from fastapi.testclient import TestClient
    from web_app import create_app
except ModuleNotFoundError:
    TestClient = None  # type: ignore[assignment]
    create_app = None  # type: ignore[assignment]

from src.ciphers import (
    ALL_REGISTERED_CIPHERS,
    COOP_MAZE_5X5_BANK,
    FULL_CIPHER_REGISTRY,
    PUZZLE_HUNT_CIPHERS,
    PUZZLE_HUNT_REGISTRY,
    inside_cells_from_slitherlink,
    nonogram_line_clues,
    solve_coop_maze_5x5,
    solve_nonogram_5x5,
    solve_slitherlink_4x4,
    solve_star_battle_5x5,
    solve_zebra_4x4,
)
from src.ciphers.puzzlehunt_ciphers import (
    ISIS_PUZZLE_PACKS,
    NONOGRAM_5X5_BANK,
    STAR_BATTLE_5X5_BANK,
)
from src.ciphers.puzzlehunt_extra import (
    DROPQUOTE_PACKS,
    REBUS_PACKS,
    SLITHERLINK_4X4_BANK,
    ZEBRA_PUZZLE_PACKS,
)
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import build_puzzle_from_analysis, verify_puzzle_answer

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_IMAGES = ROOT_DIR / "data" / "images"

ALL_8_PH_NAMES = (
    "facade_star_battle",
    "facade_nonogram",
    "arch_isis_extract",
    "arch_logic_zebra",
    "facade_slitherlink",
    "hanzi_dropquote",
    "photo_aha_rebus",
    "asymmetric_coop",
)


class PuzzleHuntMechanicsTest(unittest.TestCase):
    def test_registry_and_counts(self) -> None:
        self.assertEqual(len(PUZZLE_HUNT_CIPHERS), 8)
        self.assertEqual(set(PUZZLE_HUNT_REGISTRY.keys()), set(ALL_8_PH_NAMES))
        self.assertEqual(len(ALL_REGISTERED_CIPHERS), 41)
        self.assertEqual(len(FULL_CIPHER_REGISTRY), 41)

    def test_all_star_battle_packs_have_unique_solution(self) -> None:
        self.assertEqual(len(STAR_BATTLE_5X5_BANK), 8)
        for idx, pack in enumerate(STAR_BATTLE_5X5_BANK):
            sols = solve_star_battle_5x5(pack["regions"])
            self.assertEqual(len(sols), 1, f"Star Battle pack #{idx} must be unique")
            self.assertEqual(tuple(sols[0]), tuple(pack["solution"]))
            self.assertEqual(len(pack["verse"]), 5)

    def test_all_nonogram_packs_have_unique_solution(self) -> None:
        self.assertEqual(len(NONOGRAM_5X5_BANK), 8)
        for idx, pack in enumerate(NONOGRAM_5X5_BANK):
            grid = pack["matrix"]
            row_clues = [nonogram_line_clues(row) for row in grid]
            col_clues = [nonogram_line_clues([grid[r][c] for r in range(5)]) for c in range(5)]
            sols = solve_nonogram_5x5(row_clues, col_clues)
            self.assertEqual(len(sols), 1, f"Nonogram pack #{idx} must be unique")
            self.assertEqual(sols[0], grid)

    def test_all_isis_packs_extract_cleanly(self) -> None:
        self.assertEqual(len(ISIS_PUZZLE_PACKS), 6)
        for pack in ISIS_PUZZLE_PACKS:
            extracted = "".join(item["word"][int(item["index"]) - 1] for item in pack["items"])
            self.assertEqual(extracted, pack["answer"])

    def test_all_zebra_packs_have_unique_solution(self) -> None:
        self.assertEqual(len(ZEBRA_PUZZLE_PACKS), 6)
        for pack in ZEBRA_PUZZLE_PACKS:
            sols = solve_zebra_4x4(list(pack["constraints"]))
            self.assertEqual(len(sols), 1, f"Zebra pack {pack['id']} must be unique")
            p_pos, _ = sols[0]
            w2p = {pos: i for i, pos in enumerate(p_pos)}
            extracted = "".join(pack["people"][w2p[w]]["char"] for w in range(4))
            self.assertEqual(extracted, pack["answer"])

    def test_all_slitherlink_packs_have_unique_solution(self) -> None:
        self.assertEqual(len(SLITHERLINK_4X4_BANK), 6)
        for pack in SLITHERLINK_4X4_BANK:
            sols = solve_slitherlink_4x4(pack["clues"], limit=2)
            self.assertEqual(len(sols), 1, f"Slitherlink pack {pack['id']} must be unique")
            ins = inside_cells_from_slitherlink(*sols[0])
            self.assertEqual(ins, pack["inside"])
            self.assertEqual(len(pack["answer"]), 4)

    def test_all_dropquote_and_rebus_packs_extract_cleanly(self) -> None:
        self.assertEqual(len(DROPQUOTE_PACKS), 6)
        for pack in DROPQUOTE_PACKS:
            extracted = "".join(pack["rows"][r][c] for r, c in pack["extract_slots"])
            self.assertEqual(extracted, pack["answer"])

        self.assertEqual(len(REBUS_PACKS), 6)
        for pack in REBUS_PACKS:
            extracted = "".join(f["char"] for f in pack["frames"])
            self.assertEqual(extracted, pack["answer"])

    def test_all_asymmetric_coop_mazes_unique_and_distinct_landmarks(self) -> None:
        self.assertEqual(len(COOP_MAZE_5X5_BANK), 6)
        for pack in COOP_MAZE_5X5_BANK:
            sols = solve_coop_maze_5x5(pack["h_walls"], pack["v_walls"], pack["start"], pack["goal"])
            self.assertEqual(len(sols), 1, f"Co-op pack {pack['id']} main maze must have unique path")
            self.assertEqual(sols[0], pack["main_path"])
            self.assertEqual(len(pack["relay_cells"]), 4)
            self.assertEqual(len(pack["answer"]), 4)
            path_idx = [pack["main_path"].index(rc) for rc in pack["relay_cells"]]
            self.assertEqual(path_idx, sorted(path_idx))
            lm_sets = [frozenset(pack["landmarks"])]
            for dec in pack["decoys"]:
                dec_sols = solve_coop_maze_5x5(dec["h_walls"], dec["v_walls"], dec["start"], dec["goal"])
                self.assertEqual(len(dec_sols), 1, f"Co-op decoy in {pack['id']} must have unique path")
                lm_sets.append(frozenset(dec["landmarks"]))
            self.assertEqual(len(set(lm_sets)), 3, f"Co-op pack {pack['id']} blueprints must have distinct landmark pairs")

    def test_asymmetric_coop_physical_role_ab_isolation_and_zero_cdn(self) -> None:
        sample_img_path = DATA_IMAGES / "grid" / "grid_001.jpg"
        image_bgr = cv2.imread(str(sample_img_path))
        analysis = {"mode": "grid", "grid": {"rows": 6, "cols": 6}}
        lit = {"id": "lit_coop", "author": "李白", "work": "赠汪伦", "excerpt": "桃花潭水深千尺", "genre": "classical_poetry"}
        puzzle = build_puzzle_from_analysis(
            analysis,
            lit,
            source_image=str(sample_img_path),
            cipher="asymmetric_coop",
            riddle_seed="test_coop_isolation",
            image_bgr=image_bgr,
        )
        ans = str(puzzle["answer"])
        self.assertTrue(verify_puzzle_answer(puzzle, ans)["passed"])

        html_a = render_puzzle_card_html(puzzle, source_image_path=sample_img_path, coop_role="a")
        html_a_dom = html_a.split("<script>")[0]
        self.assertIn("data:image/", html_a)
        self.assertIn('data-coop-panel="a"', html_a_dom)
        self.assertNotIn('data-coop-panel="b"', html_a_dom)
        self.assertNotIn("data-coop-b-cell", html_a_dom)
        self.assertNotIn("data-coop-bp-tab", html_a_dom)
        self.assertNotIn("http://", html_a)
        self.assertNotIn("https://", html_a)
        self.assertNotIn(ans, html_a.split('class="unlock-title"')[0])

        html_b = render_puzzle_card_html(puzzle, source_image_path=sample_img_path, coop_role="b")
        html_b_dom = html_b.split("<script>")[0]
        self.assertNotIn("data:image/", html_b)
        self.assertIn('data-coop-panel="b"', html_b_dom)
        self.assertIn("甲号蓝图", html_b_dom)
        self.assertIn("乙号蓝图", html_b_dom)
        self.assertIn("丙号蓝图", html_b_dom)
        self.assertNotIn('data-coop-panel="a"', html_b_dom)
        self.assertNotIn("data-coop-a-cell", html_b_dom)
        self.assertNotIn("http://", html_b)
        self.assertNotIn("https://", html_b)
        self.assertNotIn(ans, html_b.split('class="unlock-title"')[0])

        html_both = render_puzzle_card_html(puzzle, source_image_path=sample_img_path)
        html_both_dom = html_both.split("<script>")[0]
        self.assertIn("data-coop-switcher", html_both_dom)
        self.assertIn("data-ph-coop-hero-a", html_both_dom)
        self.assertIn("data-ph-coop-hero-b", html_both_dom)
        self.assertIn('data-coop-copy-role="a"', html_both_dom)
        self.assertIn('data-coop-copy-role="b"', html_both_dom)
        self.assertIn('data-coop-panel="a"', html_both_dom)
        self.assertIn('data-coop-panel="b"', html_both_dom)
        self.assertIn("URLSearchParams", html_both)
        self.assertNotIn("http://", html_both)
        self.assertNotIn("https://", html_both)
        self.assertNotIn(ans, html_both.split('class="unlock-title"')[0])

    def test_html_cards_zero_cdn_and_zero_spoiler_for_all_8_ciphers(self) -> None:
        sample_img_path = DATA_IMAGES / "grid" / "grid_001.jpg"
        image_bgr = cv2.imread(str(sample_img_path))
        analysis = {
            "mode": "grid",
            "grid": {"rows": 6, "cols": 6},
            "circle": {"dominant_angle_deg": 45.0},
            "symmetry": {"score": 0.88},
            "perspective": {"vanishing_point": [0.5, 0.5]},
        }
        lit = {
            "id": "lit_test_01",
            "author": "王维",
            "work": "山居秋暝",
            "excerpt": "明月松间照，清泉石上流。",
            "genre": "classical_poetry",
        }
        for cname in ALL_8_PH_NAMES:
            puzzle = build_puzzle_from_analysis(
                analysis,
                lit,
                source_image=str(sample_img_path),
                cipher=cname,
                riddle_seed=f"test_{cname}",
                image_bgr=image_bgr,
            )
            ans = str(puzzle["answer"])
            self.assertTrue(verify_puzzle_answer(puzzle, ans)["passed"])
            self.assertFalse(verify_puzzle_answer(puzzle, "错误答案XYZ")["passed"])

            html_str = render_puzzle_card_html(puzzle, source_image_path=sample_img_path)
            self.assertNotIn("http://", html_str)
            self.assertNotIn("https://", html_str)
            payload_json = json.dumps(puzzle["cipher_payload"], ensure_ascii=False)
            self.assertNotIn(ans, payload_json, f"Plaintext answer '{ans}' leaked in {cname} payload!")
            html_before_reveal = html_str.split('class="unlock-title"')[0]
            if len(ans) >= 2:
                self.assertNotIn(ans, html_before_reveal, f"Plaintext answer '{ans}' leaked in {cname} HTML!")

    def test_both_shell_meta_campaigns_valid(self) -> None:
        specs = [
            (
                "sjtu_geometry_hunt.json",
                ["facade_star_battle", "arch_isis_extract", "facade_nonogram", "periodic_morse_telegraph"],
                ["集思广益", "世外桃源", "学以致用", "远见卓识"],
                "思源致远",
            ),
            (
                "puzzlecat_city_hunt.json",
                ["facade_slitherlink", "arch_logic_zebra", "hanzi_dropquote", "photo_aha_rebus"],
                ["曲尽其妙", "大相径庭", "四通八达", "探幽索隐"],
                "曲径通幽",
            ),
        ]
        for filename, expected_ciphers, expected_feeders, expected_meta in specs:
            camp_path = ROOT_DIR / "data" / "campaigns" / filename
            camp = json.loads(camp_path.read_text(encoding="utf-8"))
            cps = camp["checkpoints"]
            self.assertEqual(len(cps), 4)
            self.assertEqual([c["recommended_cipher"] for c in cps], expected_ciphers)
            self.assertEqual([c["fragment_char"] for c in cps], expected_feeders)
            axes = camp["meta_puzzle"]["meta_shell"]["axes"]
            self.assertEqual(len(axes), 4)
            extracted = "".join(expected_feeders[i][int(axes[i]["extract_index"]) - 1] for i in range(4))
            self.assertEqual(extracted, expected_meta)
            self.assertIn(expected_meta, camp["meta_puzzle"]["accepted_answers"])

    @unittest.skipIf(TestClient is None, "requires fastapi in project conda env")
    def test_web_api_generate_and_verify_all_8_puzzle_hunt_subtypes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs_dir = Path(tmpdir) / "outputs"
            app = create_app(
                geometry_only=True,
                auto_detect_lora=False,
                outputs_dir=outputs_dir,
                data_images_dir=DATA_IMAGES,
            )
            client = TestClient(app)

            ciphers_resp = client.get("/api/ciphers").json()
            self.assertEqual(ciphers_resp["total"], 41)
            self.assertEqual(ciphers_resp["puzzle_hunt_total"], 8)

            for cname in ("puzzle_hunt", *ALL_8_PH_NAMES):
                gen_resp = client.post(
                    "/api/generate",
                    data={
                        "sample_path": "data/images/grid/grid_001.jpg",
                        "mode": "auto",
                        "cipher": cname,
                        "difficulty": "normal",
                        "full_diagnostic": "false",
                    },
                )
                self.assertEqual(gen_resp.status_code, 200, f"Generate failed for {cname}: {gen_resp.text}")
                gen_data = gen_resp.json()
                self.assertIn(gen_data["cipher"], PUZZLE_HUNT_REGISTRY)
                if cname == "asymmetric_coop":
                    self.assertTrue(gen_data.get("role_a_card_url"))
                    self.assertTrue(gen_data.get("role_b_card_url"))
                    clinks = gen_data.get("coop_links") or {}
                    self.assertEqual(clinks.get("role_a_url"), gen_data.get("role_a_card_url"))
                    self.assertEqual(clinks.get("role_b_url"), gen_data.get("role_b_card_url"))
                    self.assertTrue(str(clinks.get("single_page_role_b_url", "")).endswith("?role=b"))
                    api_links = client.get(f"/api/puzzles/{gen_data['puzzle_id']}/coop-links")
                    self.assertEqual(api_links.status_code, 200)
                    self.assertTrue(api_links.json()["is_coop"])

                pid = gen_data["puzzle_id"]
                puzzles_dir = outputs_dir / "web_puzzles"
                real_ans = None
                for fp in puzzles_dir.glob("*_puzzle.json"):
                    d = json.loads(fp.read_text(encoding="utf-8"))
                    if d.get("puzzle_id") == pid:
                        real_ans = str(d["answer"])
                        break
                self.assertIsNotNone(real_ans)

                ver_resp = client.post("/api/verify", json={"puzzle_id": pid, "answer": real_ans})
                self.assertEqual(ver_resp.status_code, 200)
                self.assertTrue(ver_resp.json()["correct"])


if __name__ == "__main__":
    unittest.main()
