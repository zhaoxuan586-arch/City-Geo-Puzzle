"""Unit tests for Multi-Label Arbitration and Dual-Geometry Chained ("一图双关") Cipher."""
from __future__ import annotations

import random
import unittest

import numpy as np

from src.ciphers import ALL_CIPHERS, DUAL_GEO_CIPHERS, DualGeoChainCipher, list_ciphers
from src.mode_arbitrator import arbitrate_geometry_mode
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import build_puzzle_from_analysis, verify_puzzle_answer


class TestDualGeoChain(unittest.TestCase):
    def test_backward_compatible_registry(self) -> None:
        self.assertEqual(len(ALL_CIPHERS), 14)
        self.assertGreaterEqual(len(DUAL_GEO_CIPHERS), 1)
        dual_list = list_ciphers(mode="dual_geo")
        self.assertTrue(any(c.name == "dual_geo_chain" for c in dual_list))

    def test_dual_geo_pairs_generate_verify_and_render(self) -> None:
        plugin = DualGeoChainCipher()
        lit = {
            "id": "test_lit",
            "author": "测试作者",
            "work": "建筑几何志",
            "excerpt": "对称与网格共筑一隅。",
            "similarity_score": 0.88,
            "matching_method": "unit_test",
        }
        pairs = [
            ("symmetry", "grid"),
            ("grid", "perspective"),
            ("circle", "symmetry"),
            ("perspective", "circle"),
        ]
        for idx, (mode_a, mode_b) in enumerate(pairs):
            with self.subTest(pair=(mode_a, mode_b)):
                analysis = {
                    "schema_version": 1,
                    "mode": mode_a,
                    "status": "ok",
                    "reliable": True,
                    "image": {"filename": "test.jpg", "width": 640, "height": 480},
                    "classification": {
                        "multilabel": True,
                        "active_modes": [mode_a, mode_b],
                        "dual_geo_ready": True,
                    },
                    "metrics": {
                        "anomaly_side": "left",
                        "anomaly_band": "top",
                        "rows": 4,
                        "cols": 6,
                        "quadrant_row": 0,
                        "quadrant_col": 2,
                        "angle_deg": 90.0,
                    },
                    "dual_geo_metrics": {
                        mode_a: {
                            "anomaly_side": "left",
                            "anomaly_band": "top",
                            "rows": 4,
                            "cols": 6,
                            "quadrant_row": 0,
                            "quadrant_col": 2,
                            "angle_deg": 90.0,
                        },
                        mode_b: {"rows": 4, "cols": 4},
                    },
                }
                self.assertTrue(plugin.can_handle(analysis))
                puzzle = build_puzzle_from_analysis(
                    analysis,
                    lit,
                    secret="ARCHI",
                    cipher="dual_geo_chain",
                    riddle_seed=f"seed_{idx}",
                )
                self.assertEqual(puzzle["cipher"], "dual_geo_chain")
                payload = puzzle["cipher_payload"]
                self.assertEqual(payload["type"], "dual_geo_chain")
                self.assertEqual(payload["mode_a"], mode_a)
                self.assertEqual(payload["mode_b"], mode_b)
                self.assertIn("layer1", payload)
                self.assertIn("layer2", payload)
                self.assertTrue(verify_puzzle_answer(puzzle, puzzle["answer"])["passed"])

                html = render_puzzle_card_html(puzzle)
                self.assertIn("一图双关", html)
                self.assertIn("第一重", html)
                self.assertIn("第二重", html)

    def test_arbitrate_geometry_mode_with_sigmoid_multilabel(self) -> None:
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        softmax_scores = {"symmetry": 0.48, "grid": 0.42, "circle": 0.05, "perspective": 0.05}
        sigmoid_scores = {"symmetry": 0.86, "grid": 0.78, "circle": 0.12, "perspective": 0.18}
        res = arbitrate_geometry_mode(
            img,
            softmax_scores,
            sigmoid_scores=sigmoid_scores,
            multilabel_threshold=0.50,
        )
        self.assertTrue(res["multilabel"])
        self.assertTrue(res["dual_geo_ready"])
        self.assertIn("symmetry", res["active_modes"])
        self.assertIn("grid", res["active_modes"])
        cand_map = {c["mode"]: c for c in res["candidates"]}
        self.assertAlmostEqual(cand_map["symmetry"]["sigmoid_score"], 0.86, places=3)
        self.assertTrue(cand_map["symmetry"]["active"])
        self.assertFalse(cand_map["circle"]["active"])


if __name__ == "__main__":
    unittest.main()
