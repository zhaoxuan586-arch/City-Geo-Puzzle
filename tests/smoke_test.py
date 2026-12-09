"""Deterministic geometry fixtures; run with python -m tests.smoke_test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.geometry_analyzers import (
    analyze_circle_angle, analyze_grid, analyze_perspective, analyze_symmetry,
)
from src.visualizer import make_diagnostic

ROOT = Path(__file__).resolve().parents[1]

def grid_fixture():
    width, height = 360, 308
    xs, ys = [30, 90, 150, 210, 270, 330], [28, 90, 152, 214, 276]
    photo = Image.new("RGB", (width, height), (26, 26, 26))
    painter = ImageDraw.Draw(photo)
    depth = np.full((height, width), 0.5, np.float32)
    for row, (top, bottom) in enumerate(zip(ys, ys[1:]), 1):
        for col, (left, right) in enumerate(zip(xs, xs[1:]), 1):
            shade = 100 + 7 * row + 2 * col
            if (row, col) == (2, 3):
                shade = 236
                depth[top + 5:bottom - 5, left + 5:right - 5] = 0.11
            painter.rectangle((left + 2, top + 2, right - 2, bottom - 2), fill=(shade, shade, shade))
    lines = [(a, ys[0], a, ys[-1]) for a in xs] + [(xs[0], y, xs[-1], y) for y in ys]
    return np.asarray(photo).copy(), depth, lines  # monochrome fixture: RGB equals BGR

def symmetry_fixture(broken=False):
    # Basis-like semantics are mirrored across a slightly irregular patch grid.
    rng = np.random.default_rng(4)
    half = rng.normal(size=(12, 9, 32)).astype(np.float32)
    grid = np.concatenate([half, half[:, ::-1]], axis=1)
    if broken:
        grid[4:8, 2:5] = -grid[4:8, 2:5]
    photo = np.full((240, 360, 3), 80, np.uint8)
    return photo, grid

def run_cli(out):
    out.mkdir(parents=True, exist_ok=True)
    image = out / "synthetic_grid.png"
    grid, _, _ = grid_fixture()
    Image.fromarray(grid).save(image)
    result = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--image", str(image), "--mode", "grid",
         "--geometry-only", "--out", str(out)],
        capture_output=True, text=True, cwd=ROOT, check=True, timeout=45,
    )
    return json.loads(result.stdout)

class TestAnalyzers(unittest.TestCase):
    def test_grid_recovers_exact_anchor(self):
        photo, depth, lines = grid_fixture()
        out = analyze_grid(photo, depth, lines)
        metrics = out["metrics"]
        self.assertEqual((metrics["rows"], metrics["cols"]), (4, 5))
        self.assertEqual(metrics["anomalous_cells"], [[2, 3]])
        self.assertEqual(out["overlay"].shape, photo.shape)
        self.assertTrue(np.isfinite(out["overlay"]).all())
        self.assertIn([2, 3], analyze_grid(photo, None, lines)["metrics"]["anomalous_cells"])

    def test_grid_depth_only_is_real_evidence(self):
        photo, depth, lines = grid_fixture()
        photo[92:151, 152:209] = 122
        out = analyze_grid(photo, depth, lines)["metrics"]
        self.assertEqual(out["anomalous_cells"], [[2, 3]])
        self.assertTrue(out["depth_available"])
        self.assertEqual(analyze_grid(photo, None, lines)["metrics"]["anomalous_cells"], [])

    def test_symmetry_missing_patch_support(self):
        photo, patches = symmetry_fixture(True)
        patches[:] = 0
        out = analyze_symmetry(photo, patches)
        self.assertIsNone(out["metrics"]["symmetry_score"])
        self.assertIsNone(out["metrics"]["anomaly_bbox"])

    def test_symmetry_score_and_heatmap_dimensions(self):
        photo, patches = symmetry_fixture()
        mirrored = analyze_symmetry(photo, patches)
        self.assertGreater(mirrored["metrics"]["symmetry_score"], 0.98)
        self.assertIsNone(mirrored["metrics"]["anomaly_bbox"])
        broken = analyze_symmetry(*symmetry_fixture(True))
        self.assertLess(broken["metrics"]["symmetry_score"], mirrored["metrics"]["symmetry_score"])
        box = broken["metrics"]["anomaly_bbox"]
        self.assertIsNotNone(box)
        x1, y1, x2, y2 = box["normalized"]
        self.assertTrue(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1)
        self.assertEqual(broken["heatmap"].shape, photo.shape[:2])
        self.assertTrue(np.isfinite(broken["heatmap"]).all())
        self.assertTrue(np.all((0 <= broken["heatmap"]) & (broken["heatmap"] <= 1)))

    def test_circle_pointer_clockwise(self):
        photo = np.full((320, 320, 3), 244, np.uint8)
        cv2.circle(photo, (160, 160), 104, (20, 20, 20), 3)
        cv2.arrowedLine(photo, (160, 160), (242, 160), (24, 24, 24), 3, tipLength=0.16)
        metrics = analyze_circle_angle(photo, [(160, 160, 242, 160)])["metrics"]
        self.assertIsNotNone(metrics["center"])
        self.assertLess(np.linalg.norm(np.array(metrics["center"]) - [160, 160]), 8)
        self.assertAlmostEqual(metrics["angle_deg"], 90, delta=7)
        self.assertEqual(metrics["caesar_shift"], 3)

    def test_perspective_and_unresolved_candidate(self):
        photo = np.zeros((240, 360, 3), np.uint8)
        target = (176, 63)
        edges = [(22, 235), (70, 210), (295, 227), (352, 232), (287, 169), (44, 148)]
        lines = [(*e, *(tuple(np.rint(np.array(target) + 0.33 * (np.array(e) - target)))))
                 for e in edges]
        result = analyze_perspective(photo, lines)
        self.assertLess(np.linalg.norm(np.array(result["metrics"]["vanishing_point"]) - target), 6)
        self.assertIsNone(analyze_perspective(photo, [(0, 8, 359, 8)])["metrics"]["vanishing_point"])
        self.assertIsNone(analyze_circle_angle(photo, [])["metrics"]["angle_deg"])

    def test_diagnostic_full_dimensions(self):
        photo, depth, lines = grid_fixture()
        plotted = analyze_grid(photo, depth, lines)["overlay"]
        full = make_diagnostic(photo, plotted, lines, depth, np.zeros(photo.shape[:2], np.float32),
                               mode="grid", line_backend="fixture")
        fallback = make_diagnostic(photo, plotted, lines, None, None,
                                   mode="grid", line_backend="opencv_lsd")
        self.assertEqual(full.shape, (919, 1328, 3))
        self.assertEqual(full.dtype, np.uint8)
        self.assertGreater(np.count_nonzero(full != fallback), 1000)

    def test_cli_stdout_and_native_lsd(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            payload = run_cli(out)
            self.assertEqual(payload["mode"], "grid")
            self.assertEqual(payload["models"]["wireframe"], "opencv_lsd")
            self.assertEqual(payload["models"]["depth_anything_v2"], "disabled")
            self.assertIn([2, 3], payload["metrics"]["anomalous_cells"])
            self.assertEqual(payload, json.loads(Path(payload["outputs"]["json"]).read_text()))
            with Image.open(payload["outputs"]["diagnostic"]) as image:
                self.assertEqual(image.size, (1328, 919))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    print(json.dumps(run_cli(parser.parse_args().out), ensure_ascii=False, indent=2))
