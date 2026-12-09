"""Strict closed-loop unit tests for the 4 Mastermind detective ciphers, 3-tier hints, and interactive workbench."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.ciphers import (
    ALL_CIPHERS,
    ALL_MASTERMIND_CIPHERS,
    ALL_REGISTERED_CIPHERS,
    GLYPH_PINYIN_MAP,
    GLYPH_STROKES,
    MASTERMIND_CIPHERS,
    MASTERMIND_CORE_POOL,
    MASTERMIND_REGISTRY,
    SUPPORTED_CHARS,
    compute_depth_strata_features,
    decode_polar_semaphore,
    encode_polar_semaphore,
    find_symmetric_segment_indices,
    get_cipher,
    read_cardan_grille,
    select_cipher,
    solve_mirror_logic_chain,
    text_to_segments,
    vigenere_decrypt,
)
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import (
    DEFAULT_KB_PATH,
    build_puzzle_from_analysis,
    load_literature_kb,
    match_literature,
    verify_puzzle_answer,
)


def _sample_analysis(mode: str, *, glyph_char: str = "门") -> dict:
    if mode == "grid":
        return {
            "mode": "grid",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "grid_001.jpg", "width": 800, "height": 600},
            "metrics": {
                "rows": 5,
                "cols": 6,
                "anomalous_cells": [[1, 2], [2, 4], [4, 1], [5, 5]],
            },
            "glyph_match": [{"char": "田", "score": 0.85, "reason": "四方窗格"}],
        }
    if mode == "symmetry":
        return {
            "mode": "symmetry",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "symmetry_001.jpg", "width": 1024, "height": 682},
            "metrics": {
                "status": "ok",
                "symmetry_score": 0.81,
                "anomaly_side": "left",
                "anomaly_bbox": {"normalized": [0.12, 0.42, 0.28, 0.78]},
            },
            "glyph_match": [{"char": glyph_char, "score": 0.84, "reason": "左右立柱对峙"}],
        }
    if mode == "circle":
        return {
            "mode": "circle",
            "reliable": True,
            "status": "ok_spokes",
            "image": {"filename": "circle_001.jpg", "width": 768, "height": 768},
            "metrics": {"status": "ok_spokes", "spoke_count": 12, "caesar_shift": 12},
            "glyph_match": [{"char": "回", "score": 0.81, "reason": "同心圆环"}],
        }
    if mode == "perspective":
        return {
            "mode": "perspective",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "perspective_065.jpg", "width": 900, "height": 600},
            "metrics": {
                "status": "ok",
                "vanishing_point": [450.0, 290.0],
                "line_count": 23,
            },
            "glyph_match": [{"char": "人", "score": 0.80, "reason": "斜线汇聚"}],
        }
    raise ValueError(mode)


class MastermindCiphersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_literature_kb(DEFAULT_KB_PATH)
        cls.dummy_img = np.full((240, 320, 3), 120, dtype=np.uint8)

    def test_registry_preserves_14_classic_and_adds_11_mastermind(self):
        self.assertEqual(len(ALL_CIPHERS), 14)
        self.assertEqual(len(MASTERMIND_CIPHERS), 7)
        self.assertEqual(len(ALL_MASTERMIND_CIPHERS), 11)
        self.assertEqual(len(ALL_REGISTERED_CIPHERS), 33)
        expected_mm = {
            "mirror_xor_reveal",
            "anamorphic_vp",
            "polar_semaphore",
            "cardan_grille",
            "depth_strata",
            "vigenere_deduction",
            "mirror_logic_chain",
            "visual_crypto",
            "rgb_filter",
            "scytale_wrap",
            "hidden_arch_code",
        }
        self.assertEqual(set(MASTERMIND_REGISTRY.keys()), expected_mm)
        self.assertEqual(len(MASTERMIND_CORE_POOL), 10)
        self.assertNotIn("mirror_logic_chain", MASTERMIND_CORE_POOL)
        for name in expected_mm:
            self.assertEqual(get_cipher(name).name, name)

    def test_mastermind_auto_selection_routes_to_zero_option_primaries(self):
        expected_primary = {
            "symmetry": "mirror_xor_reveal",
            "perspective": "anamorphic_vp",
            "circle": "polar_semaphore",
            "grid": "cardan_grille",
        }
        for mode, primary_name in expected_primary.items():
            analysis = _sample_analysis(mode)
            lit = match_literature(self.dummy_img, mode, self.kb)
            puzzle = build_puzzle_from_analysis(
                analysis,
                lit,
                cipher="auto",
                difficulty="mastermind",
            )
            self.assertEqual(puzzle["cipher"], primary_name)
            self.assertNotEqual(puzzle["cipher"], "mirror_logic_chain")
            self.assertEqual(puzzle["difficulty"], "mastermind")
            self.assertIsInstance(puzzle["hints"], list)
            self.assertEqual(len(puzzle["hints"]), 3)
            self.assertTrue(all(isinstance(h, str) and len(h.strip()) > 0 for h in puzzle["hints"]))
            self.assertTrue(verify_puzzle_answer(puzzle, puzzle["answer"])["passed"])

    def test_vector_glyphs_full_alphanumeric_coverage(self):
        expected_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        self.assertTrue(expected_chars.issubset(set(GLYPH_STROKES.keys())))
        self.assertTrue(expected_chars.issubset(set(SUPPORTED_CHARS)))
        for ch in sorted(expected_chars):
            strokes = GLYPH_STROKES[ch]
            self.assertGreater(len(strokes), 0, f"Glyph {ch} has no strokes")
            for x1, y1, x2, y2 in strokes:
                for coord in (x1, y1, x2, y2):
                    self.assertGreaterEqual(coord, 0.0)
                    self.assertLessEqual(coord, 1.0)
        segs = text_to_segments("VALDRADA2026", 640.0, 240.0)
        self.assertGreater(len(segs), 20)
        for x1, y1, x2, y2 in segs:
            self.assertGreaterEqual(min(x1, x2), 0.0)
            self.assertLessEqual(max(x1, x2), 640.0)
            self.assertGreaterEqual(min(y1, y2), 0.0)
            self.assertLessEqual(max(y1, y2), 240.0)

    def test_mirror_xor_reveal_exact_cancellation_and_wrong_axis_failure(self):
        analysis = _sample_analysis("symmetry")
        lit = match_literature(self.dummy_img, "symmetry", self.kb)
        for idx, secret in enumerate(["VALDRADA", "PALACE", "MIRAGE", "REFLECT", None]):
            p1 = build_puzzle_from_analysis(
                analysis, lit, cipher="mirror_xor_reveal", difficulty="mastermind", secret=secret, seed=5000 + idx
            )
            p2 = build_puzzle_from_analysis(
                analysis, lit, cipher="mirror_xor_reveal", difficulty="mastermind", secret=secret, seed=5000 + idx
            )
            self.assertEqual(p1["answer"], p2["answer"])
            self.assertEqual(p1["cipher_payload"]["segments"], p2["cipher_payload"]["segments"])

            payload = p1["cipher_payload"]
            cw = float(payload["canvas_width"])
            tol = float(payload["tolerance"])
            target_ax = float(payload["target_axis_x"])
            self.assertGreaterEqual(target_ax, 0.42)
            self.assertLessEqual(target_ax, 0.58)
            self.assertGreaterEqual(payload["distractor_count"], 50)
            self.assertLessEqual(payload["distractor_count"], 70)

            segs = payload["segments"]
            matched_at_target = find_symmetric_segment_indices(segs, target_ax * cw, tol=tol)
            self.assertEqual(len(matched_at_target), payload["distractor_count"])
            self.assertEqual(len(segs) - len(matched_at_target), payload["glyph_segment_count"])

            # At wrong axes, distractors MUST NOT cancel out
            for wrong_ax in (0.25, 0.34, 0.68, 0.76):
                matched_wrong = find_symmetric_segment_indices(segs, wrong_ax * cw, tol=tol)
                self.assertLess(len(matched_wrong), payload["distractor_count"] // 2)

            self.assertTrue(verify_puzzle_answer(p1, p1["answer"])["passed"])

    def test_anamorphic_vp_deterministic_and_vp_clamping(self):
        analysis = _sample_analysis("perspective")
        lit = match_literature(self.dummy_img, "perspective", self.kb)
        p1 = build_puzzle_from_analysis(
            analysis, lit, cipher="anamorphic_vp", difficulty="mastermind", seed=6001
        )
        p2 = build_puzzle_from_analysis(
            analysis, lit, cipher="anamorphic_vp", difficulty="mastermind", seed=6001
        )
        self.assertEqual(p1["answer"], p2["answer"])
        self.assertEqual(p1["cipher_payload"]["segments"], p2["cipher_payload"]["segments"])
        payload = p1["cipher_payload"]
        self.assertGreaterEqual(payload["vx_norm"], 0.15)
        self.assertLessEqual(payload["vx_norm"], 0.85)
        self.assertGreaterEqual(payload["vy_norm"], 0.15)
        self.assertLessEqual(payload["vy_norm"], 0.85)
        self.assertAlmostEqual(payload["stretch_y"], 5.5)
        self.assertGreater(len(payload["segments"]), 10)
        self.assertTrue(verify_puzzle_answer(p1, p1["answer"])["passed"])

        # Out-of-bounds VP must be safely clamped into [0.15, 0.85]
        extreme = _sample_analysis("perspective")
        extreme["metrics"]["vanishing_point"] = [5.0, 595.0]
        p_ext = build_puzzle_from_analysis(
            extreme, lit, cipher="anamorphic_vp", difficulty="mastermind", seed=6002
        )
        self.assertEqual(p_ext["cipher_payload"]["vx_norm"], 0.15)
        self.assertEqual(p_ext["cipher_payload"]["vy_norm"], 0.85)

    def test_polar_semaphore_deterministic_and_round_trip(self):
        # Full A-Z x shifts 1..12 round-trip verification
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for shift in range(1, 13):
            runes = encode_polar_semaphore(alphabet, shift)
            self.assertEqual(len(runes), 26)
            self.assertEqual(decode_polar_semaphore(runes, shift), alphabet)

        analysis = _sample_analysis("circle")
        lit = match_literature(self.dummy_img, "circle", self.kb)
        p1 = build_puzzle_from_analysis(
            analysis, lit, cipher="polar_semaphore", difficulty="mastermind", seed=7001
        )
        p2 = build_puzzle_from_analysis(
            analysis, lit, cipher="polar_semaphore", difficulty="mastermind", seed=7001
        )
        self.assertEqual(p1["answer"], p2["answer"])
        self.assertEqual(p1["cipher_payload"]["runes"], p2["cipher_payload"]["runes"])
        payload = p1["cipher_payload"]
        self.assertGreaterEqual(payload["shift"], 1)
        self.assertLessEqual(payload["shift"], 12)
        self.assertEqual(decode_polar_semaphore(payload["runes"], payload["shift"]), p1["answer"])
        self.assertTrue(verify_puzzle_answer(p1, p1["answer"])["passed"])

    def test_cardan_grille_unique_nonzero_rotation_reconstruction(self):
        analysis = _sample_analysis("grid")
        lit = match_literature(self.dummy_img, "grid", self.kb)

        for seed in range(25):
            secret = "BABEL" if seed % 2 == 0 else None
            puzzle = build_puzzle_from_analysis(
                analysis,
                lit,
                cipher="cardan_grille",
                difficulty="mastermind",
                secret=secret,
                seed=1000 + seed,
            )
            payload = puzzle["cipher_payload"]
            target_rot = payload["target_rotation"]
            self.assertIn(target_rot, (90, 180, 270), "target_rotation must NEVER be 0°")

            grid = payload["grid"]
            holes = payload["base_holes"]
            answer = puzzle["answer"]

            # Target rotation MUST read exact answer
            self.assertEqual(read_cardan_grille(grid, holes, target_rot), answer)

            # All other 3 rotations MUST NOT equal answer
            for deg in (0, 90, 180, 270):
                if deg != target_rot:
                    self.assertNotEqual(
                        read_cardan_grille(grid, holes, deg),
                        answer,
                        f"Seed {seed}: non-target rotation {deg}° collided with answer {answer!r}",
                    )

            # Zero-spoiler riddle body check
            self.assertNotIn("卡尔达诺", puzzle["riddle_body"])
            self.assertNotIn(f"{target_rot}°", puzzle["riddle_body"])
            self.assertTrue(verify_puzzle_answer(puzzle, answer)["passed"])

    def test_depth_strata_deterministic_reconstruction_and_depth_sources(self):
        # 1) With synthetic Depth Anything V2 depth map
        yy = np.linspace(0.0, 1.0, 120, dtype=np.float32)[:, None]
        fake_depth = np.repeat(yy, 160, axis=1)
        strata_v2 = compute_depth_strata_features(self.dummy_img, depth_map=fake_depth)
        self.assertEqual(strata_v2["source"], "depth_anything_v2")

        # 2) Offline fallback without depth_map
        strata_fb = compute_depth_strata_features(self.dummy_img, depth_map=None)
        self.assertEqual(strata_fb["source"], "perspective_gradient_fallback")

        for strata_info in (strata_v2, strata_fb):
            analysis = _sample_analysis("perspective")
            analysis["metrics"]["depth_strata"] = strata_info
            lit = match_literature(self.dummy_img, "perspective", self.kb)
            for seed in range(10):
                puzzle = build_puzzle_from_analysis(
                    analysis,
                    lit,
                    cipher="depth_strata",
                    difficulty="mastermind",
                    seed=2000 + seed,
                )
                payload = puzzle["cipher_payload"]
                layers = payload["layers"]
                real_layers = [ly for ly in layers if not ly["is_decoy"]]
                decoy_layers = [ly for ly in layers if ly["is_decoy"]]
                self.assertEqual(len(real_layers), 3)
                self.assertEqual(len(decoy_layers), 2)

                by_stratum = {ly["stratum"]: ly["fragment"] for ly in real_layers}
                if payload["direction"] == "near_to_far":
                    reconstructed = by_stratum["NEAR"] + by_stratum["MID"] + by_stratum["FAR"]
                else:
                    reconstructed = by_stratum["FAR"] + by_stratum["MID"] + by_stratum["NEAR"]
                self.assertEqual(reconstructed, puzzle["answer"])
                self.assertTrue(verify_puzzle_answer(puzzle, reconstructed)["passed"])

    def test_vigenere_deduction_all_24_core_glyphs_and_zero_spoiler(self):
        required_24 = {
            "田": "TIAN", "门": "MEN", "山": "SHAN", "回": "HUI",
            "井": "JING", "合": "HE", "米": "MI", "人": "REN",
            "八": "BA", "日": "RI", "目": "MU", "中": "ZHONG",
            "王": "WANG", "工": "GONG", "口": "KOU", "川": "CHUAN",
            "品": "PIN", "亚": "YA", "非": "FEI", "交": "JIAO",
            "凸": "TU", "凹": "AO", "干": "GAN", "旦": "DAN",
        }
        for ch, expected_py in required_24.items():
            self.assertEqual(GLYPH_PINYIN_MAP.get(ch), expected_py)

        lit = match_literature(self.dummy_img, "symmetry", self.kb)
        for ch, expected_py in required_24.items():
            with self.subTest(glyph=ch, pinyin=expected_py):
                analysis = _sample_analysis("symmetry", glyph_char=ch)
                puzzle = build_puzzle_from_analysis(
                    analysis,
                    lit,
                    cipher="vigenere_deduction",
                    difficulty="mastermind",
                    secret="OBSERVATORY",
                )
                ct = puzzle["cipher_payload"]["ciphertext"]
                self.assertEqual(vigenere_decrypt(ct, expected_py), "OBSERVATORY")
                self.assertEqual(puzzle["answer"], "OBSERVATORY")
                # Zero-spoiler check: never leak glyph char, pinyin, or algorithm name in riddle_body
                self.assertNotIn(ch, puzzle["riddle_body"])
                self.assertNotIn(expected_py, puzzle["riddle_body"])
                self.assertNotIn("维吉尼亚", puzzle["riddle_body"])
                self.assertTrue(verify_puzzle_answer(puzzle, "OBSERVATORY")["passed"])

    def test_mirror_logic_chain_strict_unique_solution_and_photo_dependency(self):
        mode_wings = {
            "symmetry": "left",
            "perspective": "right",
            "grid": "left",
            "circle": "right",
        }
        for mode, expected_wing in mode_wings.items():
            analysis = _sample_analysis(mode)
            lit = match_literature(self.dummy_img, mode, self.kb)
            for seed in range(5):
                puzzle = build_puzzle_from_analysis(
                    analysis,
                    lit,
                    cipher="mirror_logic_chain",
                    difficulty="mastermind",
                    seed=3000 + seed,
                )
                payload = puzzle["cipher_payload"]
                dossiers = payload["dossiers"]
                self.assertEqual(len(dossiers), 5)
                self.assertIn("photo_axiom", payload)

                with_photo = solve_mirror_logic_chain(
                    dossiers,
                    allowed_targets=(0, 1) if expected_wing == "left" else (3, 4),
                )
                self.assertEqual(len(with_photo), 1)
                self.assertEqual(with_photo[0]["target_code"], puzzle["answer"])

                without_photo = solve_mirror_logic_chain(dossiers, allowed_targets=None)
                self.assertGreaterEqual(len(without_photo), 2)
                self.assertGreaterEqual(len({s["target_code"] for s in without_photo}), 2)

                self.assertNotIn(puzzle["answer"], puzzle["riddle_body"])
                self.assertNotIn("对称度", puzzle["riddle_body"])
                self.assertNotIn("对称度", payload["photo_axiom"])
                self.assertTrue(verify_puzzle_answer(puzzle, puzzle["answer"])["passed"])

    def test_detective_workbench_html_zero_cdn_and_all_widgets(self):
        widget_markers = {
            "mirror_xor_reveal": ("symmetry", "data-mxor-widget"),
            "anamorphic_vp": ("perspective", "data-ana-widget"),
            "polar_semaphore": ("circle", "data-polar-widget"),
            "cardan_grille": ("grid", "data-cardan-widget"),
            "depth_strata": ("perspective", "data-depth-widget"),
            "vigenere_deduction": ("circle", "data-vigenere-widget"),
            "mirror_logic_chain": ("symmetry", "data-logic-widget"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            src_img = Path(tmp) / "scene.jpg"
            cv2.imwrite(str(src_img), self.dummy_img)

            for cipher_name, (mode, marker) in widget_markers.items():
                with self.subTest(cipher=cipher_name):
                    analysis = _sample_analysis(mode)
                    lit = match_literature(self.dummy_img, mode, self.kb)
                    puzzle = build_puzzle_from_analysis(
                        analysis,
                        lit,
                        cipher=cipher_name,
                        difficulty="mastermind",
                    )
                    html_doc = render_puzzle_card_html(puzzle, source_image_path=src_img)
                    self.assertIn("<!DOCTYPE html>", html_doc)
                    self.assertNotIn("http://", html_doc)
                    self.assertNotIn("https://", html_doc)
                    self.assertIn("MASTERMIND CASE", html_doc)
                    self.assertIn("侦探烧脑 · MASTERMIND", html_doc)
                    self.assertIn('data-hint-btn="0"', html_doc)
                    self.assertIn('data-hint-btn="1"', html_doc)
                    self.assertIn('data-hint-btn="2"', html_doc)
                    self.assertIn("detectiveScratchpad", html_doc)
                    self.assertIn(marker, html_doc)
                    self.assertIn(puzzle["verify_hash"], html_doc)
                    if cipher_name in ("mirror_xor_reveal", "anamorphic_vp", "polar_semaphore"):
                        pre_unlock = html_doc.split('id="unlockPanel"')[0]
                        self.assertNotIn(puzzle["answer"], pre_unlock)
                        if cipher_name == "mirror_xor_reveal":
                            self.assertNotIn("target_axis_x", pre_unlock)


if __name__ == "__main__":
    unittest.main()
