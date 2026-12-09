"""Unit tests for Phase 2: dome spokes, sky masking, literature KB, puzzle engine, HTML card & eval."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.eval_lora import compute_retrieval_metrics
from src.geometry_analyzers import analyze_circle_angle, analyze_symmetry
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import (
    DEFAULT_KB_DIR,
    DEFAULT_KB_PATH,
    build_puzzle_from_analysis,
    caesar_shift_text,
    get_or_compute_text_embeddings,
    load_literature_kb,
    match_literature,
    verify_puzzle_answer,
)
from src.validate_kb import run_validation

ROOT = Path(__file__).resolve().parents[1]


class LiteratureKBTests(unittest.TestCase):
    def test_kb_schema_and_coverage(self):
        # Backward-compatible legacy single-file KB
        legacy_entries = load_literature_kb(DEFAULT_KB_PATH)
        self.assertGreaterEqual(len(legacy_entries), 32)

        # Default auto-merged multi-file KB under data/kb/*.json
        entries = load_literature_kb()
        self.assertGreaterEqual(len(entries), 200)
        self.assertEqual(len(entries), len(load_literature_kb(DEFAULT_KB_DIR)))

        passed, report = run_validation()
        self.assertTrue(passed, f"KB validation failed: {report.get('errors')}")
        self.assertGreaterEqual(report["literature"]["total_entries"], 200)
        self.assertGreaterEqual(report["glyphs"]["glyph_catalog_count"], 60)
        self.assertGreaterEqual(report["glyphs"]["total_riddles"], 150)

    def test_genre_filter_and_clip_vector_cache_hit_and_invalidation(self):
        kb = load_literature_kb()
        img = np.full((120, 160, 3), 120, dtype=np.uint8)

        # Genre filter on offline fallback + Top-3 candidates
        lit = match_literature(img, "circle", kb, genre="classical_poetry", top_k=3)
        self.assertEqual(lit["genre"], "classical_poetry")
        self.assertEqual(len(lit["top_candidates"]), 3)
        for cand in lit["top_candidates"]:
            self.assertEqual(cand["genre"], "classical_poetry")

        # Mock VisionModels exposing encode_texts / encode_image to verify .npz cache hit & invalidation
        class FakeVision:
            def __init__(self, lora_path=None):
                self.clip_lora_path = lora_path
                self.text_calls = 0
                self.image_calls = 0

            def encode_texts(self, texts, *, batch_size=32, release=False):
                self.text_calls += 1
                mat = np.zeros((len(texts), 8), dtype=np.float32)
                for i, t in enumerate(texts):
                    mat[i, i % 8] = 1.0
                    if "拱" in t or "圆" in t:
                        mat[i, 0] += 0.5
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                return mat / np.maximum(norms, 1e-8)

            def encode_image(self, image_bgr, *, release=None):
                self.image_calls += 1
                v = np.zeros(8, dtype=np.float32)
                v[0] = 1.0
                return v

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            fv = FakeVision()
            # 1st call: cache miss -> encode_texts called once
            m1 = match_literature(img, "circle", kb, vision=fv, top_k=3, cache_dir=cache_dir)
            self.assertFalse(m1["cache_hit"])
            self.assertEqual(fv.text_calls, 1)
            self.assertEqual(fv.image_calls, 1)
            self.assertEqual(len(m1["top_candidates"]), 3)

            # 2nd call with different mode/genre: cache HIT -> encode_texts NOT called again!
            m2 = match_literature(img, "grid", kb, vision=fv, genre="architecture_math", top_k=3, cache_dir=cache_dir)
            self.assertTrue(m2["cache_hit"])
            self.assertEqual(fv.text_calls, 1)
            self.assertEqual(fv.image_calls, 2)
            self.assertEqual(m2["genre"], "architecture_math")
            self.assertIn("cached", m2["matching_method"])

            # 3rd call with modified KB entry -> automatic cache invalidation (miss)
            kb_mod = [dict(e) for e in kb]
            kb_mod[0]["retrieval_text"] = kb_mod[0]["retrieval_text"] + "变化"
            _, hit_after_edit = get_or_compute_text_embeddings(kb_mod, fv, cache_dir=cache_dir)
            self.assertFalse(hit_after_edit)
            self.assertEqual(fv.text_calls, 2)


class GeometryPhase2Tests(unittest.TestCase):
    def test_circle_dome_radial_spokes_fallback(self):
        # Synthetic 12-spoke dome with crisp rim and radial ribs.
        img = np.full((420, 420, 3), 230, dtype=np.uint8)
        cx, cy, r = 210, 210, 145
        cv2.circle(img, (cx, cy), r, (30, 30, 30), 6)
        cv2.circle(img, (cx, cy), 22, (40, 40, 40), -1)
        for k in range(12):
            ang = math.radians(k * 30.0)
            x1 = int(round(cx + 28 * math.cos(ang)))
            y1 = int(round(cy + 28 * math.sin(ang)))
            x2 = int(round(cx + (r - 4) * math.cos(ang)))
            y2 = int(round(cy + (r - 4) * math.sin(ang)))
            cv2.line(img, (x1, y1), (x2, y2), (35, 35, 35), 4)

        res = analyze_circle_angle(img, [])
        m = res["metrics"]
        self.assertEqual(m["status"], "ok_spokes")
        self.assertTrue(m["reliable"])
        self.assertIsNotNone(m["spoke_count"])
        self.assertTrue(10 <= m["spoke_count"] <= 14, f"Unexpected spoke_count={m['spoke_count']}")
        self.assertEqual(m["caesar_shift"], m["spoke_count"] % 26)

    def test_real_circle_001_dome_triggers_ok_spokes(self):
        path = ROOT / "data" / "images" / "circle" / "circle_001.jpg"
        if not path.is_file():
            self.skipTest("Sample image circle_001.jpg not present")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        res = analyze_circle_angle(img, [])
        m = res["metrics"]
        self.assertEqual(m["status"], "ok_spokes")
        self.assertTrue(m["reliable"])
        self.assertGreaterEqual(m["spoke_count"], 4)
        self.assertLessEqual(m["spoke_count"], 24)

    def test_symmetry_sky_and_depth_masking_ignores_top_clouds(self):
        # 20x20 patch grid: huge asymmetry in top sky row (row 1), smaller real building break at row 12.
        h_p, w_p, dim = 20, 20, 8
        img = np.full((320, 320, 3), 180, dtype=np.uint8)
        base = np.zeros((h_p, w_p, dim), dtype=np.float32)
        base[:, :, 0] = 1.0
        # Top cloud asymmetry on right top (row 1, col 15) — within top 15% sky ignore band.
        base[1, 15, :] = 0.0
        base[1, 15, 1] = 1.0
        # Also test depth sky masking at row 5 (25% down, outside 15% band) with near-zero depth.
        base[5, 15, :] = 0.0
        base[5, 15, 2] = 1.0
        # Real architectural anomaly on left lower-middle (rows 11..13, cols 4..6).
        base[11:14, 4:7, :] = 0.0
        base[11:14, 4:7, 3] = 1.0

        depth = np.full((320, 320), 0.75, dtype=np.float32)
        depth[:120, :] = 0.03  # Far sky in upper region.

        res = analyze_symmetry(img, base, depth_map=depth)
        m = res["metrics"]
        self.assertEqual(m["status"], "ok")
        self.assertTrue(m["reliable"])
        self.assertEqual(m["anomaly_side"], "left")
        _, y1, _, y2 = m["anomaly_bbox"]["normalized"]
        self.assertGreaterEqual(0.5 * (y1 + y2), 0.45)


class PuzzleEngineClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_literature_kb(DEFAULT_KB_PATH)
        cls.dummy_img = np.full((240, 320, 3), 128, dtype=np.uint8)

    def _assert_closed_loop(self, puzzle: dict, expected_answer: str | None = None):
        ans = puzzle["answer"]
        if expected_answer is not None:
            self.assertEqual(ans, expected_answer)
        ok_exact = verify_puzzle_answer(puzzle, ans)
        self.assertTrue(ok_exact["passed"])
        ok_case_ws = verify_puzzle_answer(puzzle, f"  {ans.lower()}  ")
        self.assertTrue(ok_case_ws["passed"])
        bad = verify_puzzle_answer(puzzle, ans + "X")
        self.assertFalse(bad["passed"])

    def test_grid_book_matrix_and_uniform_fallback(self):
        lit = match_literature(self.dummy_img, "grid", self.kb)
        # 1) Normal anomalous cells
        analysis_anom = {
            "mode": "grid",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "g1.jpg", "width": 640, "height": 480},
            "metrics": {"rows": 5, "cols": 6, "anomalous_cells": [[2, 3], [4, 5]]},
        }
        p1 = build_puzzle_from_analysis(analysis_anom, lit, secret="BABEL")
        self.assertEqual(p1["submode"], "grid_book_matrix")
        self._assert_closed_loop(p1, "BABEL")
        # Verify player can actually read cells R2C3 and R4C5 from matrix and get BABEL!
        mat = p1["cipher_payload"]["matrix"]
        r0 = p1["cipher_payload"]["row_start"]
        c0 = p1["cipher_payload"]["col_start"]
        reconstructed = mat[2 - r0][3 - c0] + mat[4 - r0][5 - c0]
        self.assertEqual(reconstructed, "BABEL")

        # 2) Uniform facade fallback without secret -> "8X17"
        analysis_uniform = {
            "mode": "grid",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "g2.jpg", "width": 1024, "height": 682},
            "metrics": {"rows": 8, "cols": 17, "anomalous_cells": []},
        }
        p2 = build_puzzle_from_analysis(analysis_uniform, lit)
        self.assertEqual(p2["submode"], "grid_dimension_fallback")
        self._assert_closed_loop(p2, "8X17")

        # 3) Uniform facade fallback with custom secret
        p3 = build_puzzle_from_analysis(analysis_uniform, lit, secret="SIYUAN")
        self._assert_closed_loop(p3, "SIYUAN")

    def test_circle_pointer_spokes_and_rot13(self):
        lit = match_literature(self.dummy_img, "circle", self.kb)
        # 1) Single pointer (90 deg -> shift 3)
        p1 = build_puzzle_from_analysis(
            {
                "mode": "circle",
                "reliable": True,
                "status": "ok",
                "image": {"filename": "c1.jpg", "width": 500, "height": 500},
                "metrics": {"status": "ok", "angle_deg": 90.0, "caesar_shift": 3},
            },
            lit,
            secret="NORTH",
        )
        self.assertEqual(p1["submode"], "circle_pointer_caesar")
        self.assertEqual(p1["cipher_payload"]["ciphertext"], caesar_shift_text("NORTH", 3))
        self._assert_closed_loop(p1, "NORTH")

        # 2) Dome spokes (13 spokes -> shift 13)
        p2 = build_puzzle_from_analysis(
            {
                "mode": "circle",
                "reliable": True,
                "status": "ok_spokes",
                "image": {"filename": "c2.jpg", "width": 768, "height": 1024},
                "metrics": {"status": "ok_spokes", "spoke_count": 13, "caesar_shift": 13, "disk_rim_support": 0.99},
            },
            lit,
            secret="SIYUAN",
        )
        self.assertEqual(p2["submode"], "circle_spokes_caesar")
        self.assertEqual(p2["cipher_payload"]["ciphertext"], caesar_shift_text("SIYUAN", 13))
        self._assert_closed_loop(p2, "SIYUAN")

        # 3) Fallback ROT13
        p3 = build_puzzle_from_analysis(
            {
                "mode": "circle",
                "reliable": False,
                "status": "pointer_not_found",
                "image": {"filename": "c3.jpg", "width": 500, "height": 500},
                "metrics": {"status": "pointer_not_found"},
            },
            lit,
            secret="COMPASS",
        )
        self.assertEqual(p3["submode"], "circle_rot13_fallback")
        self._assert_closed_loop(p3, "COMPASS")

    def test_symmetry_mirror_6grid_and_symmetric_fallback(self):
        lit = match_literature(self.dummy_img, "symmetry", self.kb)
        # 1) Clear left-bottom break
        p1 = build_puzzle_from_analysis(
            {
                "mode": "symmetry",
                "reliable": True,
                "status": "ok",
                "image": {"filename": "s1.jpg", "width": 1024, "height": 682},
                "metrics": {
                    "status": "ok",
                    "symmetry_score": 0.7945,
                    "anomaly_side": "left",
                    "anomaly_bbox": {"normalized": [0.06, 0.4, 0.2, 0.95]},
                },
            },
            lit,
            secret="VALDRADA",
        )
        self.assertEqual(p1["submode"], "symmetry_mirror_6grid")
        self._assert_closed_loop(p1, "VALDRADA")
        # cy = 0.675 -> bottom, left -> table[2][0]
        self.assertEqual(p1["cipher_payload"]["table"][2][0]["code"], "VALDRADA")

        # 2) Completely symmetric fallback without secret -> percentage integer
        p2 = build_puzzle_from_analysis(
            {
                "mode": "symmetry",
                "reliable": False,
                "status": "ambiguous_anomaly_side",
                "image": {"filename": "s65.jpg", "width": 1024, "height": 682},
                "metrics": {
                    "status": "ambiguous_anomaly_side",
                    "symmetry_score": 0.924,
                    "anomaly_side": None,
                    "anomaly_bbox": None,
                },
            },
            lit,
        )
        self.assertEqual(p2["submode"], "symmetry_score_fallback")
        self._assert_closed_loop(p2, "92")

        # 3) Completely symmetric fallback with custom secret
        p3 = build_puzzle_from_analysis(
            {
                "mode": "symmetry",
                "reliable": False,
                "status": "ambiguous_anomaly_side",
                "image": {"filename": "s65.jpg", "width": 1024, "height": 682},
                "metrics": {
                    "status": "ambiguous_anomaly_side",
                    "symmetry_score": 0.924,
                    "anomaly_side": None,
                    "anomaly_bbox": None,
                },
            },
            lit,
            secret="MIRROR",
        )
        self._assert_closed_loop(p3, "MIRROR")

    def test_perspective_9grid(self):
        lit = match_literature(self.dummy_img, "perspective", self.kb)
        p1 = build_puzzle_from_analysis(
            {
                "mode": "perspective",
                "reliable": True,
                "status": "ok",
                "image": {"filename": "p1.jpg", "width": 900, "height": 900},
                "metrics": {"status": "ok", "vanishing_point": [120.0, 450.0]},
            },
            lit,
            secret="HORIZON",
        )
        self.assertEqual(p1["submode"], "perspective_vp_9grid")
        # x=120/900 -> col 0 ('1'), y=450/900 -> row 1 ('B') => B1
        self.assertEqual(p1["cipher_payload"]["table"][1][0]["quadrant"], "B1")
        self.assertEqual(p1["cipher_payload"]["table"][1][0]["code"], "HORIZON")
        self._assert_closed_loop(p1, "HORIZON")

    def test_html_card_self_contained_no_cdn(self):
        lit = match_literature(self.dummy_img, "circle", self.kb)
        puzzle = build_puzzle_from_analysis(
            {
                "mode": "circle",
                "reliable": True,
                "status": "ok_spokes",
                "image": {"filename": "c2.jpg", "width": 320, "height": 240},
                "metrics": {"status": "ok_spokes", "spoke_count": 12, "caesar_shift": 12, "disk_rim_support": 0.95},
            },
            lit,
            secret="SECRETWORD",
        )
        with tempfile.TemporaryDirectory() as tmp:
            src_img = Path(tmp) / "scene.jpg"
            diag_img = Path(tmp) / "diag.png"
            cv2.imwrite(str(src_img), self.dummy_img)
            cv2.imwrite(str(diag_img), self.dummy_img)
            html_out = render_puzzle_card_html(
                puzzle,
                source_image_path=src_img,
                diagnostic_image_path=diag_img,
            )
        self.assertIn("data:image/jpeg;base64,", html_out)
        self.assertIn("data:image/png;base64,", html_out)
        self.assertNotIn("http://", html_out)
        self.assertNotIn("https://", html_out)
        self.assertIn(puzzle["verify_hash"], html_out)
        self.assertIn("sha256Hex", html_out)
        # Ensure plaintext secret is NOT exposed inside the JS verification block.
        script_part = html_out.split("<script>", 1)[1]
        self.assertNotIn("SECRETWORD", script_part)


class EvalMetricsTests(unittest.TestCase):
    def test_compute_retrieval_metrics(self):
        sim = np.array(
            [
                [0.9, 0.2, 0.1],
                [0.3, 0.4, 0.8],
                [0.1, 0.2, 0.95],
            ],
            dtype=np.float32,
        )
        cats = ["grid", "circle", "circle"]
        res = compute_retrieval_metrics(sim, cats)
        self.assertAlmostEqual(res["i2t_top1"], round(2 / 3, 4))
        self.assertAlmostEqual(res["i2t_top3"], 1.0)
        self.assertAlmostEqual(res["i2t_category_top1"], 1.0)


if __name__ == "__main__":
    unittest.main()
