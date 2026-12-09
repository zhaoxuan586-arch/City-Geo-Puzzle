"""Unit tests for CLIP + OpenCV composite geometry arbitration."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.mode_arbitrator import arbitrate_geometry_mode


class ModeArbitratorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dummy_img = np.full((256, 256, 3), 120, dtype=np.uint8)

    def test_confident_single_mode_not_overridden(self) -> None:
        scores = {"grid": 0.88, "symmetry": 0.06, "circle": 0.04, "perspective": 0.02}
        with patch("src.mode_arbitrator.probe_opencv_geometry") as mock_probe:
            out = arbitrate_geometry_mode(self.dummy_img, scores)
            mock_probe.assert_not_called()
        self.assertEqual(out["selected_mode"], "grid")
        self.assertFalse(out["arbitrated"])
        self.assertFalse(out["is_composite"])
        self.assertEqual(len(out["candidates"]), 4)
        self.assertTrue(out["candidates"][0]["selected"])

    def test_symmetry_hubness_arbitrated_to_verified_circle(self) -> None:
        scores = {"symmetry": 0.48, "circle": 0.36, "grid": 0.10, "perspective": 0.06}
        fake_probes = {
            "symmetry": {"score": 0.62, "reliable": True, "status": "ok"},
            "circle": {"score": 0.90, "reliable": True, "status": "ok"},
        }
        with patch("src.mode_arbitrator.probe_opencv_geometry", return_value=fake_probes):
            out = arbitrate_geometry_mode(self.dummy_img, scores)
        self.assertEqual(out["clip_top1"], "symmetry")
        self.assertEqual(out["selected_mode"], "circle")
        self.assertTrue(out["arbitrated"])
        self.assertTrue(out["is_composite"])
        self.assertIn("圆环穹顶", out["arbitration_reason"])

    def test_unverified_circle_does_not_override_symmetry(self) -> None:
        scores = {"symmetry": 0.50, "circle": 0.35, "grid": 0.10, "perspective": 0.05}
        fake_probes = {
            "symmetry": {"score": 0.80, "reliable": True, "status": "ok"},
            "circle": {"score": 0.10, "reliable": False, "status": "no_circle"},
        }
        with patch("src.mode_arbitrator.probe_opencv_geometry", return_value=fake_probes):
            out = arbitrate_geometry_mode(self.dummy_img, scores)
        self.assertEqual(out["selected_mode"], "symmetry")
        self.assertFalse(out["arbitrated"])
        self.assertTrue(out["is_composite"])


if __name__ == "__main__":
    unittest.main()
