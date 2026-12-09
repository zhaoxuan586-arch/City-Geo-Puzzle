"""Deterministic geometry, lazy-loading, CLI, and training dry-run tests; run with python -m unittest tests/smoke_test.py."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.geometry_analyzers import (
    analyze_circle_angle,
    analyze_grid,
    analyze_perspective,
    analyze_symmetry,
)
from src.train_chinese_clip_lora import (
    CHINESE_CLIP_MAX_TEXT_LENGTH,
    build_cosine_warmup_scheduler,
    main as train_main,
    pair_batches,
    save_training_curves,
    symmetric_clip_loss,
)
from src.visualizer import make_diagnostic

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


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


def symmetry_fixture(broken=False, border_artifact=False):
    rng = np.random.default_rng(4)
    half = rng.normal(size=(12, 9, 32)).astype(np.float32)
    grid = np.concatenate([half, half[:, ::-1]], axis=1)
    if border_artifact:
        # Perturb only the outer 5.5% leftmost column to simulate handheld crop edge skew.
        grid[2:10, 0] = -grid[2:10, 0]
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
        [
            sys.executable,
            str(ROOT / "main.py"),
            "--image",
            str(image),
            "--mode",
            "grid",
            "--geometry-only",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
        timeout=45,
    )
    return json.loads(result.stdout)


class TestAnalyzers(unittest.TestCase):
    def test_grid_recovers_exact_anchor_and_confidence_ranking(self):
        photo, depth, lines = grid_fixture()
        out = analyze_grid(photo, depth, lines)
        metrics = out["metrics"]
        self.assertTrue(metrics["reliable"])
        self.assertEqual((metrics["rows"], metrics["cols"]), (4, 5))
        self.assertEqual(metrics["anomalous_cells"], [[2, 3]])
        self.assertGreater(metrics["cell_evidence"][0]["confidence"], 0.5)
        self.assertEqual(metrics["cell_evidence"][0]["evidence_cue"], "luma+depth")
        self.assertEqual(out["overlay"].shape, photo.shape)
        self.assertTrue(np.isfinite(out["overlay"]).all())
        self.assertIn([2, 3], analyze_grid(photo, None, lines)["metrics"]["anomalous_cells"])

    def test_grid_handheld_tilt_and_ghost_lines(self):
        photo, depth, lines = grid_fixture()
        h, w = photo.shape[:2]
        # Rotate photo, depth, and lines clockwise by 7 degrees (simulating handheld roll).
        rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -7.0, 1.0)
        tilted_photo = cv2.warpAffine(photo, rot, (w, h), borderValue=(26, 26, 26))
        tilted_depth = cv2.warpAffine(depth, rot, (w, h), borderValue=0.5)

        def rot_pt(x, y):
            return (
                float(rot[0, 0] * x + rot[0, 1] * y + rot[0, 2]),
                float(rot[1, 0] * x + rot[1, 1] * y + rot[1, 2]),
            )

        tilted_lines = []
        for x1, y1, x2, y2 in lines:
            p1, p2 = rot_pt(x1, y1), rot_pt(x2, y2)
            tilted_lines.append((*p1, *p2))
            # Add a shorter adjacent ghost line 5px offset to verify ghost-line deduplication.
            tilted_lines.append((p1[0] + 5.0, p1[1] + 5.0, (p1[0] + p2[0]) / 2 + 5.0, (p1[1] + p2[1]) / 2 + 5.0))

        metrics = analyze_grid(tilted_photo, tilted_depth, tilted_lines)["metrics"]
        self.assertTrue(metrics["reliable"])
        self.assertAlmostEqual(metrics["estimated_tilt_deg"], 7.0, delta=1.5)
        self.assertEqual((metrics["rows"], metrics["cols"]), (4, 5))
        self.assertEqual(metrics["anomalous_cells"], [[2, 3]])

    def test_grid_depth_only_and_glare_suppression(self):
        photo, depth, lines = grid_fixture()
        photo[92:151, 152:209] = 122
        out = analyze_grid(photo, depth, lines)["metrics"]
        self.assertEqual(out["anomalous_cells"], [[2, 3]])
        self.assertTrue(out["depth_available"])
        self.assertEqual(analyze_grid(photo, None, lines)["metrics"]["anomalous_cells"], [])

        # Large flat 4-cell glass glare patch (uniform depth=0.5) should not outrank the real depth anomaly.
        glare_photo = photo.copy()
        glare_photo[154:274, 32:148] = 235  # 2x2 bright glare patch at R3-4, C1-2
        glare_metrics = analyze_grid(glare_photo, depth, lines)["metrics"]
        self.assertEqual(glare_metrics["anomalous_cells"][0], [2, 3])

    def test_symmetry_missing_patch_support(self):
        photo, patches = symmetry_fixture(True)
        patches[:] = 0
        out = analyze_symmetry(photo, patches)
        self.assertFalse(out["metrics"]["reliable"])
        self.assertIsNone(out["metrics"]["symmetry_score"])
        self.assertIsNone(out["metrics"]["anomaly_bbox"])

    def test_symmetry_score_border_immunity_and_heatmap_dimensions(self):
        photo, patches = symmetry_fixture()
        mirrored = analyze_symmetry(photo, patches)
        self.assertTrue(mirrored["metrics"]["reliable"])
        self.assertGreater(mirrored["metrics"]["symmetry_score"], 0.98)
        self.assertIsNone(mirrored["metrics"]["anomaly_bbox"])

        # Outer border artifact must be ignored instead of triggering a false anomaly.
        border_only = analyze_symmetry(*symmetry_fixture(broken=False, border_artifact=True))
        self.assertIsNone(border_only["metrics"]["anomaly_bbox"])
        self.assertGreater(border_only["metrics"]["symmetry_score"], 0.98)

        broken = analyze_symmetry(*symmetry_fixture(broken=True))
        self.assertTrue(broken["metrics"]["reliable"])
        self.assertLess(broken["metrics"]["symmetry_score"], mirrored["metrics"]["symmetry_score"])
        self.assertGreater(broken["metrics"]["anomaly_confidence"], 0.4)
        box = broken["metrics"]["anomaly_bbox"]
        self.assertIsNotNone(box)
        x1, y1, x2, y2 = box["normalized"]
        self.assertTrue(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1)
        self.assertEqual(broken["heatmap"].shape, photo.shape[:2])
        self.assertTrue(np.isfinite(broken["heatmap"]).all())
        self.assertTrue(np.all((0 <= broken["heatmap"]) & (broken["heatmap"] <= 1)))

    def test_circle_pointer_clockwise_and_clutter_rejection(self):
        photo = np.full((320, 320, 3), 244, np.uint8)
        # Main centered dial + thick pointer at 90 deg (shift 3)
        cv2.circle(photo, (160, 160), 104, (20, 20, 20), 3)
        cv2.arrowedLine(photo, (160, 160), (242, 160), (24, 24, 24), 4, tipLength=0.16)
        # Off-center background arc clutter in top-left corner
        cv2.ellipse(photo, (25, 25), (35, 35), 0, 0, 120, (30, 30, 30), 2)
        metrics = analyze_circle_angle(photo, [(160, 159, 242, 159), (160, 161, 242, 161)])["metrics"]
        self.assertTrue(metrics["reliable"])
        self.assertIsNotNone(metrics["center"])
        self.assertLess(np.linalg.norm(np.array(metrics["center"]) - [160, 160]), 8)
        self.assertAlmostEqual(metrics["angle_deg"], 90, delta=7)
        self.assertEqual(metrics["caesar_shift"], 3)
        self.assertGreater(metrics["pointer_confidence"], 0.4)

    def test_perspective_convergence_quality_and_outlier_rejection(self):
        photo = np.zeros((240, 360, 3), np.uint8)
        target = (176, 63)
        edges = [(22, 235), (70, 210), (295, 227), (352, 232), (287, 169), (44, 148)]
        lines = [
            (*e, *(tuple(np.rint(np.array(target) + 0.33 * (np.array(e) - target)))))
            for e in edges
        ]
        # Inject near-horizontal, near-vertical, and diagonal outlier distractors.
        lines.extend([
            (10, 120, 350, 124),  # near-horizontal (must be filtered)
            (180, 10, 182, 230),  # near-vertical (must be filtered)
            (10, 20, 120, 190),   # random diagonal outlier
        ])
        result = analyze_perspective(photo, lines)
        metrics = result["metrics"]
        self.assertTrue(metrics["reliable"])
        self.assertGreater(metrics["convergence_quality"], 0.5)
        self.assertLess(np.linalg.norm(np.array(metrics["vanishing_point"]) - target), 6)

        unresolved = analyze_perspective(photo, [(0, 8, 359, 8)])["metrics"]
        self.assertFalse(unresolved["reliable"])
        self.assertIsNone(unresolved["vanishing_point"])

        empty_circle = analyze_circle_angle(photo, [])["metrics"]
        self.assertFalse(empty_circle["reliable"])
        self.assertIsNone(empty_circle["angle_deg"])

    def test_diagnostic_full_dimensions(self):
        photo, depth, lines = grid_fixture()
        plotted = analyze_grid(photo, depth, lines)["overlay"]
        full = make_diagnostic(
            photo,
            plotted,
            lines,
            depth,
            np.zeros(photo.shape[:2], np.float32),
            mode="grid",
            line_backend="fixture",
            reliable=True,
        )
        fallback = make_diagnostic(
            photo,
            plotted,
            lines,
            None,
            None,
            mode="grid",
            line_backend="opencv_lsd",
            reliable=False,
        )
        self.assertEqual(full.shape, (919, 1328, 3))
        self.assertEqual(full.dtype, np.uint8)
        self.assertGreater(np.count_nonzero(full != fallback), 1000)

    def test_cli_stdout_reliable_and_lazy_mode_routing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            payload = run_cli(out)
            self.assertEqual(payload["mode"], "grid")
            self.assertTrue(payload["reliable"])
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["models"]["wireframe"], "opencv_lsd")
            self.assertEqual(payload["models"]["depth_anything_v2"], "disabled")
            self.assertIn([2, 3], payload["metrics"]["anomalous_cells"])
            self.assertEqual(payload, json.loads(Path(payload["outputs"]["json"]).read_text()))
            with Image.open(payload["outputs"]["diagnostic"]) as image:
                self.assertEqual(image.size, (1328, 919))

            # Verify circle mode in non-geometry-only path does NOT load depth, DINOv2, or CLIP.
            import main as app_main

            circle_img = out / "circle.png"
            canvas = np.full((320, 320, 3), 244, np.uint8)
            cv2.circle(canvas, (160, 160), 104, (20, 20, 20), 3)
            cv2.arrowedLine(canvas, (160, 160), (242, 160), (24, 24, 24), 3, tipLength=0.16)
            Image.fromarray(canvas).save(circle_img)

            class SpyVision:
                def __init__(self, *a, **kw):
                    self.device = "cpu"
                    self.called = []

                def detect_lines(self, img):
                    self.called.append("detect_lines")
                    return [(160.0, 160.0, 242.0, 160.0)], "opencv_lsd"

                def estimate_depth(self, img):
                    raise AssertionError("circle mode must not load depth model")

                def dinov2_patch_grid(self, img):
                    raise AssertionError("circle mode must not load DINOv2")

                def classify(self, img, prompts):
                    raise AssertionError("explicit circle mode must not load Chinese-CLIP")

                def release_model(self, name):
                    pass

                def release(self):
                    pass

            args = app_main.cli_parser().parse_args(
                ["--image", str(circle_img), "--mode", "circle", "--out", str(out)]
            )
            with patch.object(app_main, "VisionModels", SpyVision):
                doc = json.loads(app_main.run(args))
            self.assertEqual(doc["mode"], "circle")
            self.assertTrue(doc["reliable"])
            self.assertEqual(doc["models"]["dinov2"], "not_requested")
            self.assertEqual(doc["models"]["depth_anything_v2"], "not_requested")


class TestTrainingDryRunAndLoss(unittest.TestCase):
    def test_anti_duplicate_text_batching(self):
        texts = ["A", "A", "B", "B", "C", "C", "D", "D"]
        batches = pair_batches(list(range(len(texts))), batch_size=4, texts=texts)
        self.assertEqual(len(batches), 2)
        for batch in batches:
            batch_texts = [texts[i] for i in batch]
            self.assertEqual(len(batch_texts), len(set(batch_texts)))

    @unittest.skipUnless(HAS_TORCH, "torch required for contrastive loss and scheduler tests")
    def test_soft_target_clip_loss_and_cosine_warmup(self):
        import torch
        import torch.nn.functional as F

        # Diagonal positives must match standard symmetric cross-entropy identically.
        logits = torch.tensor([[3.0, 0.2, -1.0], [0.1, 2.8, 0.0], [-0.5, 0.2, 3.2]])
        diag = torch.eye(3, dtype=torch.bool)
        loss_diag = symmetric_clip_loss(logits, diag)
        labels = torch.arange(3)
        expected = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        self.assertAlmostEqual(loss_diag.item(), expected.item(), places=6)

        # Co-positive identical texts (0 and 1 share text) must be rewarded, not punished.
        dup_pos = torch.tensor(
            [[True, True, False], [True, True, False], [False, False, True]], dtype=torch.bool
        )
        aligned_logits = torch.tensor([[3.0, 3.0, -2.0], [3.0, 3.0, -2.0], [-2.0, -2.0, 3.0]])
        pushed_apart_logits = torch.tensor([[3.0, -3.0, -2.0], [-3.0, 3.0, -2.0], [-2.0, -2.0, 3.0]])
        self.assertLess(
            symmetric_clip_loss(aligned_logits, dup_pos).item(),
            symmetric_clip_loss(pushed_apart_logits, dup_pos).item(),
        )

        # Cosine warmup scheduler rises during warmup then decays smoothly.
        param = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([param], lr=5e-5, weight_decay=0.05)
        sched = build_cosine_warmup_scheduler(opt, total_steps=20, warmup_ratio=0.1)
        lrs = []
        for _ in range(20):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        self.assertLess(lrs[0], lrs[1])
        self.assertGreater(lrs[2], lrs[-1])
        self.assertEqual(CHINESE_CLIP_MAX_TEXT_LENGTH, 52)

    def test_training_check_data_and_curve_plot(self):
        train_jsonl = ROOT / "data" / "train_pairs.jsonl"
        val_jsonl = ROOT / "data" / "val_pairs.jsonl"
        if train_jsonl.is_file() and val_jsonl.is_file():
            rc = train_main(
                [
                    "--pairs",
                    str(train_jsonl),
                    "--val-pairs",
                    str(val_jsonl),
                    "--image-root",
                    str(ROOT),
                    "--check-data",
                ]
            )
            self.assertEqual(rc, 0)

        with tempfile.TemporaryDirectory() as tmp:
            curve_path = Path(tmp) / "training_curves.png"
            history = [
                {"epoch": 1, "train_loss": 1.62, "val_loss": 1.48, "val_i2t_top1": 0.42, "val_cat_top1": 0.78},
                {"epoch": 2, "train_loss": 1.15, "val_loss": 1.10, "val_i2t_top1": 0.58, "val_cat_top1": 0.89},
                {"epoch": 3, "train_loss": 0.84, "val_loss": 0.92, "val_i2t_top1": 0.69, "val_cat_top1": 0.94},
            ]
            saved = save_training_curves(history, curve_path)
            if importlib.util.find_spec("matplotlib") is not None:
                self.assertTrue(saved)
                self.assertTrue(curve_path.is_file())
                self.assertGreater(curve_path.stat().st_size, 1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    print(json.dumps(run_cli(parser.parse_args().out), ensure_ascii=False, indent=2))
