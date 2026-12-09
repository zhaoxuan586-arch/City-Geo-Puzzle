"""Unit tests for Chinese glyph shape matching, glyph riddles, overlay rendering, and --mode glyph."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import src.glyph_matcher as gm
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import (
    DEFAULT_GLYPH_RIDDLES_PATH,
    DEFAULT_KB_PATH,
    build_puzzle_from_analysis,
    load_glyph_riddles,
    load_literature_kb,
    match_literature,
    verify_puzzle_answer,
)


class GlyphMatcherTests(unittest.TestCase):
    def test_all_catalog_chars_have_riddles(self):
        riddles = load_glyph_riddles(DEFAULT_GLYPH_RIDDLES_PATH)
        self.assertGreaterEqual(len(gm.GLYPH_CATALOG), 60)
        total = 0
        for entry in gm.GLYPH_CATALOG:
            ch = entry["char"]
            self.assertIn(ch, riddles, f"Missing riddle for glyph {ch}")
            self.assertGreaterEqual(len(riddles[ch]), 2, f"Glyph {ch} should have >= 2 riddles")
            total += len(riddles[ch])
            for item in riddles[ch]:
                self.assertTrue(item["answer"].strip())
                self.assertTrue(item["clue_prose"].strip())
                self.assertTrue(item["formula_hint"].strip())
        self.assertGreaterEqual(total, 150)

    def test_match_grid_and_perspective_wireframes_scores_in_range(self):
        # Synthetic "田" wireframe
        grid_lines = [
            (60, 60, 260, 60),
            (60, 160, 260, 160),
            (60, 260, 260, 260),
            (60, 60, 60, 260),
            (160, 60, 160, 260),
            (260, 60, 260, 260),
        ]
        res_grid = gm.match_chinese_glyph(grid_lines, (320, 320), mode="grid", top_k=3)
        self.assertEqual(len(res_grid), 3)
        for item in res_grid:
            self.assertGreaterEqual(item["score"], 0.0)
            self.assertLessEqual(item["score"], 1.0)
            self.assertTrue(item["char"])
            self.assertTrue(item["reason"])
        self.assertIn(res_grid[0]["char"], {"田", "井", "日", "目", "回", "口", "曲", "亚", "网"})

        # Synthetic "人 / 八" perspective lines
        persp_lines = [
            (160, 40, 40, 280),
            (160, 40, 280, 280),
            (155, 50, 50, 275),
            (165, 50, 270, 275),
        ]
        res_persp = gm.match_chinese_glyph(persp_lines, (320, 320), mode="perspective", top_k=3)
        self.assertEqual(len(res_persp), 3)
        for item in res_persp:
            self.assertGreaterEqual(item["score"], 0.0)
            self.assertLessEqual(item["score"], 1.0)
        self.assertIn(res_persp[0]["char"], {"人", "入", "八", "大", "个", "合", "众", "矢", "交", "米"})

    def test_empty_lines_and_missing_font_fallback_never_crash(self):
        res_empty = gm.match_chinese_glyph([], (240, 320), mode="symmetry", top_k=3)
        self.assertEqual(len(res_empty), 3)
        for item in res_empty:
            self.assertTrue(0.0 <= item["score"] <= 1.0)

        res_none = gm.match_chinese_glyph(None, (240, 320), mode=None, top_k=3)
        self.assertEqual(len(res_none), 3)

        # Simulate missing system CJK font
        gm._precomputed_templates.cache_clear()
        try:
            with patch.object(gm, "find_cjk_font_path", return_value=None):
                res_fb = gm.match_chinese_glyph(
                    [(40, 40, 200, 40), (40, 40, 40, 200), (200, 40, 200, 200)],
                    (240, 240),
                    mode="symmetry",
                    top_k=3,
                )
                self.assertEqual(len(res_fb), 3)
                img = np.full((240, 240, 3), 120, dtype=np.uint8)
                overlay = gm.render_glyph_overlay(img, [], res_fb[0]["char"], score=res_fb[0]["score"])
                self.assertEqual(overlay.shape, img.shape)
                self.assertEqual(overlay.dtype, np.uint8)
        finally:
            gm._precomputed_templates.cache_clear()

    def test_render_glyph_overlay_dimensions(self):
        img = np.full((300, 400, 3), 90, dtype=np.uint8)
        lines = [(80, 50, 320, 50), (80, 50, 80, 260), (320, 50, 320, 260)]
        overlay = gm.render_glyph_overlay(img, lines, "门", score=0.81)
        self.assertEqual(overlay.shape, img.shape)
        self.assertEqual(overlay.dtype, np.uint8)
        self.assertGreater(np.count_nonzero(overlay != img), 1000)


class GlyphPuzzleClosedLoopTests(unittest.TestCase):
    def test_glyph_mode_generate_verify_and_html_card(self):
        kb = load_literature_kb(DEFAULT_KB_PATH)
        img = np.full((240, 320, 3), 110, dtype=np.uint8)
        lit = match_literature(img, "glyph", kb)
        glyph_match = [
            {"char": "门", "score": 0.84, "reason": "左右立柱对峙与中轴门廊对称结构"},
            {"char": "回", "score": 0.72, "reason": "同心嵌套与闭合方圆环廊结构"},
            {"char": "中", "score": 0.68, "reason": "中轴垂线贯通闭合框体的严格对称构图"},
        ]
        analysis = {
            "mode": "glyph",
            "reliable": True,
            "status": "ok",
            "image": {"filename": "arch_gate.jpg", "width": 320, "height": 240},
            "metrics": {"glyph_match": glyph_match},
        }
        puzzle = build_puzzle_from_analysis(
            analysis,
            lit,
            glyph_match=glyph_match,
        )
        self.assertEqual(puzzle["mode"], "glyph")
        self.assertEqual(puzzle["submode"], "glyph_char_riddle")
        self.assertIn(puzzle["answer"], {"间", "闪", "闲"})
        self.assertTrue(verify_puzzle_answer(puzzle, puzzle["answer"])["passed"])
        self.assertFalse(verify_puzzle_answer(puzzle, "错")["passed"])

        # Verify riddle_seed diversifies riddle selection across seeds for the same glyph
        seeded_answers = {
            build_puzzle_from_analysis(analysis, lit, glyph_match=glyph_match, riddle_seed=f"s{i}")["answer"]
            for i in range(12)
        }
        self.assertGreaterEqual(len(seeded_answers), 2)

        with tempfile.TemporaryDirectory() as tmp:
            src_img = Path(tmp) / "src.jpg"
            ov_img = Path(tmp) / "ov.png"
            cv2.imwrite(str(src_img), img)
            cv2.imwrite(str(ov_img), gm.render_glyph_overlay(img, [], "门", score=0.84))
            html_out = render_puzzle_card_html(
                puzzle,
                source_image_path=src_img,
                glyph_overlay_path=ov_img,
            )
        self.assertIn("实景象形组字谜", html_out)
        self.assertIn("象形组字推演式", html_out)
        self.assertIn("建筑线框 × 象形汉字对照揭晓", html_out)
        self.assertNotIn("<li>1. ", html_out)
        self.assertNotIn("<li>2. ", html_out)
        self.assertNotIn("http://", html_out)
        self.assertNotIn("https://", html_out)
        self.assertIn("data:image/jpeg;base64,", html_out)

    def test_curated_visual_pool_excludes_dense_chars_and_returns_matched_lines(self):
        for banned in ("森", "众", "炎", "串", "丰"):
            self.assertNotIn(banned, gm.VISUAL_MATCH_CHARS)
        lines = [
            (160, 40, 60, 140),
            (160, 40, 260, 140),
            (80, 150, 240, 150),
            (90, 180, 230, 180),
            (90, 260, 230, 260),
            (90, 180, 90, 260),
            (230, 180, 230, 260),
        ]
        res = gm.match_chinese_glyph(lines, (320, 320), mode=None, top_k=3)
        self.assertEqual(len(res), 3)
        for item in res:
            self.assertIn(item["char"], gm.VISUAL_MATCH_CHARS)
            self.assertIn("matched_lines", item)
            self.assertIsInstance(item["matched_lines"], list)
        self.assertGreater(len(res[0]["matched_lines"]), 0)


if __name__ == "__main__":
    unittest.main()
