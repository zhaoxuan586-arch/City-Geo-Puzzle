"""Closed-loop unit tests for all 14 pluggable geometric ciphers, hard mode, and interactive HTML cards."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.ciphers import (
    ALL_CIPHERS,
    CIPHER_REGISTRY,
    DEFAULT_GLYPH_IDIOMS_PATH,
    WING_INDICES,
    atbash_transform,
    load_glyph_idioms,
    rail_fence_decrypt,
    select_cipher,
    solve_mirror_logic_chain,
)
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import (
    DEFAULT_KB_PATH,
    build_puzzle_from_analysis,
    load_literature_kb,
    match_literature,
    verify_puzzle_answer,
)


def _sample_analysis_for_mode(mode: str, *, variant: str = "rich") -> dict:
    if mode == "grid":
        if variant == "uniform":
            return {
                "mode": "grid",
                "reliable": True,
                "status": "ok",
                "image": {"filename": "grid_uniform.jpg", "width": 800, "height": 600},
                "metrics": {"rows": 6, "cols": 8, "anomalous_cells": []},
            }
        return {
            "mode": "grid",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "grid_anom.jpg", "width": 800, "height": 600},
            "metrics": {"rows": 5, "cols": 6, "anomalous_cells": [[2, 3], [4, 5]]},
        }
    if mode == "circle":
        if variant == "spokes":
            return {
                "mode": "circle",
                "reliable": True,
                "status": "ok_spokes",
                "image": {"filename": "circle_dome.jpg", "width": 768, "height": 768},
                "metrics": {"status": "ok_spokes", "spoke_count": 12, "caesar_shift": 12, "disk_rim_support": 0.96},
            }
        return {
            "mode": "circle",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "circle_clock.jpg", "width": 600, "height": 600},
            "metrics": {"status": "ok", "angle_deg": 90.0, "caesar_shift": 3},
        }
    if mode == "symmetry":
        if variant == "perfect":
            return {
                "mode": "symmetry",
                "reliable": False,
                "status": "ambiguous_anomaly_side",
                "image": {"filename": "sym_perfect.jpg", "width": 1024, "height": 682},
                "metrics": {
                    "status": "ambiguous_anomaly_side",
                    "symmetry_score": 0.92,
                    "anomaly_side": None,
                    "anomaly_bbox": None,
                },
            }
        return {
            "mode": "symmetry",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "sym_broken.jpg", "width": 1024, "height": 682},
            "metrics": {
                "status": "ok",
                "symmetry_score": 0.78,
                "anomaly_side": "left",
                "anomaly_bbox": {"normalized": [0.1, 0.45, 0.25, 0.85]},
            },
        }
    if mode == "perspective":
        return {
            "mode": "perspective",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "persp_corridor.jpg", "width": 900, "height": 600},
            "metrics": {"status": "ok", "vanishing_point": [180.0, 300.0]},
        }
    if mode == "glyph":
        return {
            "mode": "glyph",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "glyph_gate.jpg", "width": 640, "height": 640},
            "metrics": {
                "glyph_match": [
                    {"char": "门", "score": 0.82, "reason": "双柱对峙对称门廊"},
                    {"char": "田", "score": 0.65, "reason": "四方窗格"},
                ]
            },
        }
    raise ValueError(mode)


class GlyphIdiomsDataTests(unittest.TestCase):
    def test_glyph_idioms_coverage_and_exact_intersections(self):
        idioms = load_glyph_idioms(DEFAULT_GLYPH_IDIOMS_PATH)
        self.assertGreaterEqual(len(idioms), 35, "Expected at least 35 characters in glyph_idioms.json")
        required = list("田门山井日目回中王人八米交口木水大十工上下正")
        for ch in required:
            self.assertIn(ch, idioms, f"Missing required char {ch!r} in glyph_idioms.json")
        for ch, pairs in idioms.items():
            self.assertTrue(len(pairs) >= 1, f"No idiom pairs for {ch!r}")
            for item in pairs:
                across = item["across"]
                down = item["down"]
                a_idx = item["across_idx"]
                d_idx = item["down_idx"]
                self.assertEqual(len(across), 4, f"Across idiom {across!r} not 4 chars")
                self.assertEqual(len(down), 4, f"Down idiom {down!r} not 4 chars")
                self.assertEqual(across[a_idx], ch, f"{across}[{a_idx}] != {ch}")
                self.assertEqual(down[d_idx], ch, f"{down}[{d_idx}] != {ch}")
                self.assertTrue(item["across_clue"].strip())
                self.assertTrue(item["down_clue"].strip())


class All14CiphersClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_literature_kb(DEFAULT_KB_PATH)
        cls.dummy_img = np.full((240, 320, 3), 120, dtype=np.uint8)

    def test_registry_has_exactly_14_ciphers(self):
        self.assertEqual(len(ALL_CIPHERS), 14)
        self.assertEqual(len(CIPHER_REGISTRY), 14)
        expected = {
            "book_cipher", "grid_walk", "binary_grid",
            "caesar_wheel", "clock_dial", "rail_fence",
            "mirror_zone", "mirror_text", "atbash",
            "vp_crosshair", "converging_ray",
            "radical_combine", "idiom_crossword", "stroke_transform",
        }
        self.assertEqual(set(CIPHER_REGISTRY.keys()), expected)

    def test_all_14_ciphers_closed_loop_and_html_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_img = Path(tmp) / "scene.jpg"
            diag_img = Path(tmp) / "diag.png"
            cv2.imwrite(str(src_img), self.dummy_img)
            cv2.imwrite(str(diag_img), self.dummy_img)

            for plugin in ALL_CIPHERS:
                with self.subTest(cipher=plugin.name):
                    analysis = _sample_analysis_for_mode(plugin.mode)
                    self.assertTrue(plugin.can_handle(analysis))
                    lit = match_literature(self.dummy_img, plugin.mode if plugin.mode != "glyph" else "symmetry", self.kb)
                    puzzle = build_puzzle_from_analysis(
                        analysis,
                        lit,
                        cipher=plugin.name,
                        difficulty="normal",
                    )
                    ans = puzzle["answer"]
                    self.assertTrue(isinstance(ans, str) and len(ans.strip()) > 0)
                    self.assertEqual(puzzle["cipher"], plugin.name)
                    self.assertTrue(len(puzzle["solution_steps"]) >= 2)

                    # Verify correct answer passes and wrong answer fails.
                    ok = verify_puzzle_answer(puzzle, ans)
                    self.assertTrue(ok["passed"], f"{plugin.name} failed to verify own answer {ans!r}")
                    bad = verify_puzzle_answer(puzzle, ans + "_WRONG")
                    self.assertFalse(bad["passed"], f"{plugin.name} accepted wrong answer")

                    # Render interactive zero-CDN HTML card.
                    html_doc = render_puzzle_card_html(
                        puzzle,
                        source_image_path=src_img,
                        diagnostic_image_path=diag_img,
                    )
                    self.assertIn("<!DOCTYPE html>", html_doc)
                    self.assertNotIn("http://", html_doc)
                    self.assertNotIn("https://", html_doc)
                    self.assertIn(puzzle["verify_hash"], html_doc)
                    self.assertIn("sha256Hex", html_doc)

    def test_grid_walk_exact_path_reconstructs_answer(self):
        analysis = _sample_analysis_for_mode("grid")
        lit = match_literature(self.dummy_img, "grid", self.kb)
        puzzle = build_puzzle_from_analysis(analysis, lit, cipher="grid_walk", secret="BABEL")
        payload = puzzle["cipher_payload"]
        mat = payload["matrix"]
        r = 2 - payload["row_start"]
        c = 3 - payload["col_start"]
        collected = [mat[r][c]]
        delta = {"→": (0, 1), "←": (0, -1), "↓": (1, 0), "↑": (-1, 0)}
        for step in payload["steps"]:
            dr, dc = delta[step["dir"]]
            r += dr * step["count"]
            c += dc * step["count"]
            collected.append(mat[r][c])
        self.assertEqual("".join(collected), "BABEL")
        self.assertTrue(verify_puzzle_answer(puzzle, "BABEL")["passed"])

    def test_clock_dial_exact_hop_reconstructs_answer(self):
        analysis = _sample_analysis_for_mode("circle")  # 90 deg -> 3 o'clock
        lit = match_literature(self.dummy_img, "circle", self.kb)
        puzzle = build_puzzle_from_analysis(analysis, lit, cipher="clock_dial", secret="NOON")
        payload = puzzle["cipher_payload"]
        dial = payload["dial_chars"]
        step = payload["step"]
        idx = 3 % 12
        word = "".join(dial[(idx + i * step) % 12] for i in range(4))
        self.assertEqual(word, "NOON")

    def test_rail_fence_decrypt_reconstructs_answer(self):
        analysis = _sample_analysis_for_mode("circle")  # caesar_shift=3 -> rails=(3%5)+2=5
        lit = match_literature(self.dummy_img, "circle", self.kb)
        puzzle = build_puzzle_from_analysis(analysis, lit, cipher="rail_fence", secret="MERIDIAN")
        ct = puzzle["cipher_payload"]["ciphertext"]
        self.assertEqual(rail_fence_decrypt(ct, 5), "MERIDIAN")

    def test_atbash_high_and_low_symmetry(self):
        lit = match_literature(self.dummy_img, "symmetry", self.kb)
        # High symmetry (92% >= 85%): pure Atbash
        p_hi = build_puzzle_from_analysis(
            _sample_analysis_for_mode("symmetry", variant="perfect"),
            lit,
            cipher="atbash",
            secret="MIRROR",
        )
        self.assertEqual(p_hi["cipher_payload"]["rule_variant"], "pure_atbash")
        self.assertEqual(atbash_transform(p_hi["cipher_payload"]["ciphertext"]), "MIRROR")

        # Low symmetry (78% < 85%): reverse + Atbash
        p_lo = build_puzzle_from_analysis(
            _sample_analysis_for_mode("symmetry", variant="rich"),
            lit,
            cipher="atbash",
            secret="MIRROR",
        )
        self.assertEqual(p_lo["cipher_payload"]["rule_variant"], "reverse_atbash")
        self.assertEqual(atbash_transform(p_lo["cipher_payload"]["ciphertext"][::-1]), "MIRROR")

    def test_converging_ray_left_edge_reconstructs_answer(self):
        analysis = _sample_analysis_for_mode("perspective")  # x=180/900=0.20 -> left edge
        lit = match_literature(self.dummy_img, "perspective", self.kb)
        puzzle = build_puzzle_from_analysis(analysis, lit, cipher="converging_ray", secret="DEPTH")
        rows = puzzle["cipher_payload"]["rows"]
        left_edge = "".join(row[0] for row in rows)
        self.assertEqual(left_edge, "DEPTH")

    def test_hard_difficulty_chained_mode_across_all_modes(self):
        for mode, cipher_name in [
            ("grid", "grid_walk"),
            ("circle", "clock_dial"),
            ("symmetry", "atbash"),
            ("perspective", "converging_ray"),
            ("glyph", "idiom_crossword"),
        ]:
            with self.subTest(mode=mode, cipher=cipher_name):
                analysis = _sample_analysis_for_mode(mode)
                lit = match_literature(self.dummy_img, mode if mode != "glyph" else "symmetry", self.kb)
                puzzle = build_puzzle_from_analysis(
                    analysis,
                    lit,
                    cipher=cipher_name,
                    difficulty="hard",
                )
                self.assertEqual(puzzle["difficulty"], "hard")
                self.assertEqual(puzzle["cipher_payload"]["type"], "hard_chained")
                self.assertTrue(verify_puzzle_answer(puzzle, puzzle["answer"])["passed"])
                self.assertFalse(verify_puzzle_answer(puzzle, "WRONGANSWER")["passed"])
                html_doc = render_puzzle_card_html(puzzle)
                self.assertIn("STAGE 1", html_doc)
                self.assertIn("STAGE 2", html_doc)
                self.assertNotIn("http://", html_doc)
                self.assertNotIn("https://", html_doc)

    def test_auto_cipher_selection_diversifies_across_images(self):
        analysis = _sample_analysis_for_mode("grid")
        chosen = {
            select_cipher(analysis, cipher_name="auto", seed_key=f"img_{i}.jpg:grid:grid_01").name
            for i in range(20)
        }
        self.assertGreaterEqual(len(chosen), 2, "Auto selection should diversify across grid ciphers")

    def test_mirror_logic_chain_knights_knaves_math_and_zero_spoiler(self):
        spoiler_tokens = (
            "破缺位于画面左翼",
            "破缺位于画面右翼",
            "对称度",
            "方位:",
            "奇偶:",
            "层次:",
            "意象:",
            "角度是",
            "焦距是",
        )
        for mode, expected_wing in [
            ("symmetry", "left"),
            ("perspective", "left"),
            ("grid", "left"),
            ("circle", "right"),
        ]:
            analysis = _sample_analysis_for_mode(mode)
            lit = match_literature(self.dummy_img, mode, self.kb)
            for seed in range(6):
                with self.subTest(mode=mode, seed=seed):
                    puzzle = build_puzzle_from_analysis(
                        analysis,
                        lit,
                        cipher="mirror_logic_chain",
                        difficulty="mastermind",
                        seed=5000 + seed,
                    )
                    payload = puzzle["cipher_payload"]
                    dossiers = payload["dossiers"]
                    self.assertEqual(len(dossiers), 5)

                    # 1) With photo-anchored visual wing axiom -> strictly 1 unique world state
                    with_photo = solve_mirror_logic_chain(
                        dossiers,
                        allowed_targets=WING_INDICES[expected_wing],
                    )
                    self.assertEqual(len(with_photo), 1)
                    self.assertEqual(with_photo[0]["target_code"], puzzle["answer"])

                    # 2) Without photo-anchored axiom -> MUST have >= 2 solutions & >= 2 distinct targets
                    without_photo = solve_mirror_logic_chain(dossiers, allowed_targets=None)
                    self.assertGreaterEqual(len(without_photo), 2)
                    self.assertGreaterEqual(
                        len({s["target_code"] for s in without_photo}),
                        2,
                        "Puzzle must NOT be uniquely solvable without observing the photo!",
                    )

                    # 3) Strict zero-spoiler check on riddle_body, photo_axiom, Tier 1-2 hints, and cards
                    visible_text = "\n".join(
                        [
                            puzzle["riddle_body"],
                            payload["photo_axiom"],
                            puzzle["hints"][0],
                            puzzle["hints"][1],
                        ]
                    )
                    self.assertNotIn(puzzle["answer"], visible_text)
                    for tok in spoiler_tokens:
                        self.assertNotIn(tok, visible_text)
                    for d in dossiers:
                        for bad_key in ("orientation", "depth", "parity", "motif"):
                            self.assertNotIn(bad_key, d)
                    self.assertTrue(verify_puzzle_answer(puzzle, puzzle["answer"])["passed"])


if __name__ == "__main__":
    unittest.main()
