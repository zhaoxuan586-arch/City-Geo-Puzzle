"""Unit tests for the 3 upgraded Photo-Native interactive architectural canvas ciphers."""
from __future__ import annotations

from collections import deque
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.ciphers import (
    GOROGOA_GLYPH_TEMPLATES,
    GOROGOA_POETIC_DEDUCTION,
    PHOTO_NATIVE_REGISTRY,
    check_color_separation,
    compute_cell_regions,
    list_ciphers,
    select_cipher,
    verify_gorogoa_slices,
    verify_tracing_overlay,
    verify_witness_trace,
)
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import build_puzzle_from_analysis, verify_puzzle_answer


def _make_synthetic_building_image(width: int = 480, height: int = 360) -> tuple[np.ndarray, list[list[float]]]:
    """Create a crisp architectural facade image with real horizontal/vertical/diagonal lines."""
    img = np.full((height, width, 3), 38, dtype=np.uint8)
    lines: list[list[float]] = []

    cv2.rectangle(img, (60, 40), (420, 330), (92, 98, 108), -1)

    for x in (90, 150, 210, 270, 330, 390):
        cv2.line(img, (x, 50), (x, 325), (215, 222, 232), 3)
        lines.append([float(x), 50.0, float(x), 325.0])

    for y in (70, 130, 190, 250, 310):
        cv2.line(img, (85, y), (395, y), (205, 212, 220), 3)
        lines.append([85.0, float(y), 395.0, float(y)])

    # Bright lit windows (salient spots for witness_trace star placement)
    cv2.rectangle(img, (162, 142), (198, 178), (248, 240, 200), -1)
    cv2.rectangle(img, (282, 202), (318, 238), (246, 236, 195), -1)
    cv2.rectangle(img, (222, 82), (258, 118), (240, 230, 185), -1)

    cv2.line(img, (120, 110), (200, 60), (220, 210, 190), 3)
    lines.append([120.0, 110.0, 200.0, 60.0])
    cv2.line(img, (280, 60), (360, 110), (220, 210, 190), 3)
    lines.append([280.0, 60.0, 360.0, 110.0])
    return img, lines


def _sample_literature() -> dict:
    return {
        "id": "lit_test_01",
        "author": "卡尔维诺",
        "work": "《看不见的城市》",
        "excerpt": "城市不会泄露自己的过去，只会把它像手纹一样藏起来，写在街角、窗格和阶梯扶手上。",
        "similarity_score": 0.78,
    }


def _sample_analysis(mode: str = "grid") -> dict:
    return {
        "mode": mode,
        "image_size": [480, 360],
        "metrics": {
            "rows": 4,
            "cols": 5,
            "symmetry_axis_x": 0.50,
            "vanishing_point": [240.0, 160.0],
        },
    }


def _naive_shortest_path(payload: dict) -> list[str]:
    """Find a naive shortest path from start to end ignoring stars & color separation."""
    forb = {tuple(sorted((str(a), str(b)))) for a, b in (payload.get("forbidden_edges") or [])}
    adj: dict[str, list[str]] = {str(n["id"]): [] for n in payload["nodes"]}
    for a, b in payload["edges"]:
        u, v = str(a), str(b)
        if tuple(sorted((u, v))) in forb:
            continue
        adj[u].append(v)
        adj[v].append(u)
    start, end = str(payload["start_node"]), str(payload["end_node"])
    q: deque[list[str]] = deque([[start]])
    seen = {start}
    while q:
        cur_path = q.popleft()
        last = cur_path[-1]
        if last == end:
            return cur_path
        for nb in adj[last]:
            if nb not in seen:
                seen.add(nb)
                q.append(cur_path + [nb])
    raise AssertionError("No shortest path exists")


class TestPhotoNativeCiphers(unittest.TestCase):
    def setUp(self) -> None:
        self.img, self.lines = _make_synthetic_building_image()
        self.lit = _sample_literature()

    def test_registry_registration_and_selection(self) -> None:
        self.assertEqual(
            set(PHOTO_NATIVE_REGISTRY.keys()),
            {"tracing_overlay", "witness_trace", "gorogoa_slices"},
        )
        pn_list = list_ciphers(mode="photo_native")
        self.assertEqual(len(pn_list), 3)
        chosen = select_cipher(_sample_analysis("grid"), cipher_name="photo_native")
        self.assertIn(chosen.name, PHOTO_NATIVE_REGISTRY)

    def test_tracing_overlay_flip_strict_rejection_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "facade.jpg"
            cv2.imwrite(str(img_path), self.img)

            puzzle = build_puzzle_from_analysis(
                _sample_analysis("symmetry"),
                self.lit,
                source_image=str(img_path),
                cipher="tracing_overlay",
                image_bgr=self.img,
                wireframe_lines=self.lines,
            )
            self.assertEqual(puzzle["cipher"], "tracing_overlay")
            payload = puzzle["cipher_payload"]
            self.assertEqual(payload["type"], "tracing_overlay")
            self.assertGreaterEqual(payload["sheet_w"], 0.27)
            self.assertLessEqual(payload["sheet_w"], 0.39)
            self.assertIn("target_flipped", payload)
            self.assertIn("init_flipped", payload)
            self.assertEqual([c["label"] for c in payload["crosshairs"]], ["①", "②", "③"])

            # Exact alignment + exact flip state passes
            ok_submission = {
                "x": payload["target_x"],
                "y": payload["target_y"],
                "angle": payload["target_angle"],
                "scale": payload["target_scale"],
                "flipped": payload["target_flipped"],
            }
            self.assertTrue(verify_tracing_overlay(payload, ok_submission)["passed"])
            self.assertTrue(verify_puzzle_answer(puzzle, ok_submission)["passed"])
            self.assertTrue(verify_puzzle_answer(puzzle, json.dumps(ok_submission))["passed"])

            # Exact x/y/angle/scale but WRONG mirror flip state MUST be rejected!
            wrong_flip_submission = dict(ok_submission)
            wrong_flip_submission["flipped"] = not bool(payload["target_flipped"])
            flip_verdict = verify_tracing_overlay(payload, wrong_flip_submission)
            self.assertFalse(flip_verdict["passed"])
            self.assertFalse(flip_verdict["flip_ok"])
            self.assertFalse(verify_puzzle_answer(puzzle, wrong_flip_submission)["passed"])

            # Zero-CDN HTML rendering with flip control & no cheat bar
            html_doc = render_puzzle_card_html(puzzle, source_image_path=img_path)
            self.assertIn("data-pn-trace-widget", html_doc)
            self.assertIn("data-trace-flip", html_doc)
            self.assertIn("水平翻转描图纸", html_doc)
            self.assertNotIn("http://", html_doc)
            self.assertNotIn("https://", html_doc)

    def test_witness_trace_dual_color_separation_and_rejects_naive_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "grid.jpg"
            cv2.imwrite(str(img_path), self.img)

            for mode, diff, min_rows in (("grid", "normal", 4), ("perspective", "hard", 5)):
                puzzle = build_puzzle_from_analysis(
                    _sample_analysis(mode),
                    self.lit,
                    source_image=str(img_path),
                    cipher="witness_trace",
                    difficulty=diff,
                    image_bgr=self.img,
                    wireframe_lines=self.lines,
                )
                payload = puzzle["cipher_payload"]
                self.assertEqual(payload["type"], "witness_trace")
                self.assertGreaterEqual(payload["rows"], min_rows)
                self.assertGreaterEqual(len(payload["mandatory_nodes"]), 3)
                self.assertGreaterEqual(len(payload["cell_markers"]), 4)
                colors = {m["color"] for m in payload["cell_markers"]}
                self.assertEqual(colors, {"gold", "cyan"})

                # Generated canonical solution must pass BFS dual-color separation & full verification
                sol_path = json.loads(puzzle["answer"])["path"]
                comps = compute_cell_regions(payload["rows"], payload["cols"], sol_path)
                self.assertGreaterEqual(len(comps), 2)
                sep_ok, viol = check_color_separation(
                    payload["rows"], payload["cols"], sol_path, payload["cell_markers"]
                )
                self.assertTrue(sep_ok, f"Expected clean separation, got violating cells: {viol}")
                self.assertEqual(viol, [])
                self.assertTrue(verify_witness_trace(payload, sol_path)["passed"])
                self.assertTrue(verify_puzzle_answer(puzzle, {"path": sol_path})["passed"])

                # Naive shortest straight path MUST be rejected!
                naive_path = _naive_shortest_path(payload)
                naive_verdict = verify_witness_trace(payload, naive_path)
                self.assertFalse(naive_verdict["passed"], "Naive shortest path should not solve dual-rule Witness puzzle!")

                # Zero-CDN HTML rendering with dual-color cell markers
                html_doc = render_puzzle_card_html(puzzle, source_image_path=img_path)
                self.assertIn("data-pn-witness-widget", html_doc)
                self.assertIn("pn-w-cell-gold", html_doc)
                self.assertIn("pn-w-cell-cyan", html_doc)
                self.assertNotIn("http://", html_doc)
                self.assertNotIn("https://", html_doc)

    def test_gorogoa_slices_distractor_and_poetic_deduction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "persp.jpg"
            slices_dir = Path(tmpdir) / "slices"
            cv2.imwrite(str(img_path), self.img)

            puzzle = build_puzzle_from_analysis(
                _sample_analysis("perspective"),
                self.lit,
                source_image=str(img_path),
                cipher="gorogoa_slices",
                image_bgr=self.img,
                wireframe_lines=self.lines,
                slices_dir=slices_dir,
            )
            self.assertEqual(puzzle["cipher"], "gorogoa_slices")
            payload = puzzle["cipher_payload"]
            self.assertEqual(payload["type"], "gorogoa_slices")
            self.assertTrue(payload["has_distractor"])
            self.assertEqual(payload["distractor_count"], 1)
            self.assertEqual(payload["slice_count"], payload["real_slice_count"] + 1)

            distractors = [s for s in payload["slices"] if s.get("is_distractor")]
            self.assertEqual(len(distractors), 1)
            for sl in payload["slices"]:
                fp = Path(sl["file_path"])
                self.assertTrue(fp.is_file(), f"Expected cropped slice image at {fp}")
                self.assertGreater(fp.stat().st_size, 100)
                self.assertIn(sl["init_rot"], (0, 90, 180, 270))

            # Poetic secondary deduction answer verification & zero spoiler
            final_pool = {pair[1] for pair in GOROGOA_POETIC_DEDUCTION.values()}
            self.assertIn(puzzle["answer"], final_pool)
            self.assertTrue(payload.get("poetic_clue"))
            self.assertNotIn(puzzle["answer"], puzzle["riddle_body"])
            self.assertTrue(verify_gorogoa_slices(puzzle["answer"], puzzle["answer"])["passed"])
            self.assertTrue(verify_puzzle_answer(puzzle, puzzle["answer"])["passed"])
            self.assertFalse(verify_puzzle_answer(puzzle, "错")["passed"])

            # Zero-CDN HTML rendering with embedded base64 slice images & poetic bar
            html_doc = render_puzzle_card_html(puzzle, source_image_path=img_path)
            self.assertIn("data-pn-goro-widget", html_doc)
            self.assertIn("pn-goro-poetic-bar", html_doc)
            self.assertIn("data:image/png;base64,", html_doc)
            self.assertNotIn("http://", html_doc)
            self.assertNotIn("https://", html_doc)


if __name__ == "__main__":
    unittest.main()
