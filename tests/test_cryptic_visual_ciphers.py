"""Comprehensive unit tests for the 4 MIT Mystery Hunt / escape-room grade cryptic visual ciphers."""
from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

import cv2
import numpy as np

from src.ciphers import (
    ALL_CIPHERS,
    ALL_MASTERMIND_CIPHERS,
    ALL_REGISTERED_CIPHERS,
    BRAILLE_TABLE,
    MASTERMIND_CIPHERS,
    PIGPEN_TABLE,
    PIXEL_FONT_5X7,
    SEMAPHORE_TABLE,
    decode_arch_code,
    encode_arch_code,
    generate_naor_shamir_shares,
    get_cipher,
    render_bitmap_text,
    resolve_arch_code_variant,
    scytale_decrypt,
    scytale_encrypt,
    unpack_binary_matrix_b64,
)
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import (
    DEFAULT_KB_PATH,
    build_puzzle_from_analysis,
    load_literature_kb,
    match_literature,
    verify_puzzle_answer,
)


def _sample_analysis(mode: str) -> dict:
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
                "symmetry_axis_x": 0.50,
            },
            "glyph_match": [{"char": "门", "score": 0.84, "reason": "左右立柱"}],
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


class CrypticVisualCiphersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_literature_kb(DEFAULT_KB_PATH)
        cls.dummy_img = np.full((240, 320, 3), 120, dtype=np.uint8)

    def test_registry_counts_and_lookup(self):
        self.assertEqual(len(ALL_CIPHERS), 14)
        self.assertEqual(len(MASTERMIND_CIPHERS), 7)
        self.assertEqual(len(ALL_MASTERMIND_CIPHERS), 11)
        self.assertEqual(len(ALL_REGISTERED_CIPHERS), 40)
        for name in ("visual_crypto", "rgb_filter", "scytale_wrap", "hidden_arch_code"):
            self.assertEqual(get_cipher(name).name, name)

    def test_visual_crypto_naor_shamir_security_and_alignment_recovery(self):
        # Verify 5x7 font covers A-Z and 0-9
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
            self.assertIn(ch, PIXEL_FONT_5X7)
            rows = PIXEL_FONT_5X7[ch]
            self.assertEqual(len(rows), 7)
            self.assertTrue(all(len(r) == 5 and set(r).issubset({"0", "1"}) for r in rows))

        # Mathematical guarantee: each 2x2 block of share_a and share_b has exact 50% black (2/4)
        bmp = render_bitmap_text("PRISM", pad=2, spacing=2)
        share_a, share_b = generate_naor_shamir_shares(bmp, random.Random(42))
        self.assertEqual(share_a.shape, (bmp.shape[0] * 2, bmp.shape[1] * 2))
        self.assertEqual(share_b.shape, share_a.shape)

        # Every 2x2 subpixel block in share_a and share_b independently has sum == 2 (50% black, zero leakage)
        for r in range(bmp.shape[0]):
            for c in range(bmp.shape[1]):
                blk_a = share_a[r * 2 : r * 2 + 2, c * 2 : c * 2 + 2]
                blk_b = share_b[r * 2 : r * 2 + 2, c * 2 : c * 2 + 2]
                self.assertEqual(int(blk_a.sum()), 2)
                self.assertEqual(int(blk_b.sum()), 2)
                or_sum = int(np.bitwise_or(blk_a, blk_b).sum())
                if int(bmp[r, c]) == 1:
                    self.assertEqual(or_sum, 4)  # 100% black ink
                else:
                    self.assertEqual(or_sum, 2)  # 50% gray background

        # Misaligned overlay breaks both 100% ink density and 50% background uniformity
        shifted_b = np.roll(share_b, shift=3, axis=1)
        aligned_or = np.bitwise_or(share_a, share_b)
        misaligned_or = np.bitwise_or(share_a, shifted_b)
        ink_mask = np.repeat(np.repeat(bmp == 1, 2, axis=0), 2, axis=1)
        bg_mask = ~ink_mask
        self.assertAlmostEqual(float(aligned_or[ink_mask].mean()), 1.0, places=6)
        self.assertAlmostEqual(float(aligned_or[bg_mask].mean()), 0.5, places=6)
        self.assertLess(float(misaligned_or[ink_mask].mean()), 0.95)
        self.assertGreater(float(misaligned_or[bg_mask].mean()), 0.6)

        # End-to-end puzzle generation & bitstring unpacking
        analysis = _sample_analysis("symmetry")
        lit = match_literature(self.dummy_img, "symmetry", self.kb)
        puzzle = build_puzzle_from_analysis(
            analysis, lit, cipher="visual_crypto", difficulty="mastermind", secret="BABEL", seed=8101
        )
        payload = puzzle["cipher_payload"]
        unpacked_a = unpack_binary_matrix_b64(payload["share_a_b64"], payload["height"], payload["width"])
        unpacked_b = unpack_binary_matrix_b64(payload["share_b_b64"], payload["height"], payload["width"])
        self.assertEqual(unpacked_a.shape, (payload["height"], payload["width"]))
        self.assertAlmostEqual(float(unpacked_a.mean()), 0.5, places=6)
        self.assertAlmostEqual(float(unpacked_b.mean()), 0.5, places=6)
        self.assertNotEqual((payload["init_dx"], payload["init_dy"]), (0, 0))
        self.assertNotIn("Naor", puzzle["riddle_body"])
        self.assertNotIn("BABEL", puzzle["riddle_body"])
        self.assertTrue(verify_puzzle_answer(puzzle, "BABEL")["passed"])

    def test_rgb_filter_orthogonal_channels_and_zero_spoiler(self):
        analysis = _sample_analysis("perspective")
        lit = match_literature(self.dummy_img, "perspective", self.kb)
        p1 = build_puzzle_from_analysis(
            analysis, lit, cipher="rgb_filter", difficulty="mastermind", secret="SPECTRUM", seed=8201
        )
        p2 = build_puzzle_from_analysis(
            analysis, lit, cipher="rgb_filter", difficulty="mastermind", secret="SPECTRUM", seed=8201
        )
        self.assertEqual(p1["answer"], p2["answer"])
        self.assertEqual(p1["cipher_payload"], p2["cipher_payload"])

        payload = p1["cipher_payload"]
        self.assertEqual(set(payload["channels"].keys()), {"r", "g", "b"})
        self.assertIn(tuple(payload["channel_order"]), (("r", "g", "b"), ("b", "g", "r")))
        for ch_key in ("r", "g", "b"):
            ch_obj = payload["channels"][ch_key]
            self.assertGreater(len(ch_obj["text_segments"]), 0)
            self.assertGreaterEqual(len(ch_obj["distractor_segments"]), 15)

        self.assertNotIn("SPECTRUM", p1["riddle_body"])
        self.assertNotIn("RGB", p1["riddle_body"])
        self.assertTrue(verify_puzzle_answer(p1, "SPECTRUM")["passed"])

    def test_scytale_wrap_round_trip_and_circumference_bounds(self):
        for circ in range(3, 12):
            pt = "KEY:SPARTA"
            ribbon = scytale_encrypt(pt, circ)
            self.assertEqual(scytale_decrypt(ribbon, circ).rstrip("·"), pt)

        for mode in ("grid", "circle", "perspective", "symmetry"):
            analysis = _sample_analysis(mode)
            lit = match_literature(self.dummy_img, mode, self.kb)
            puzzle = build_puzzle_from_analysis(
                analysis, lit, cipher="scytale_wrap", difficulty="mastermind", secret="HELIX", seed=8301
            )
            payload = puzzle["cipher_payload"]
            c = payload["circumference"]
            self.assertGreaterEqual(c, 4)
            self.assertLessEqual(c, 9)
            decoded = scytale_decrypt(payload["ribbon"], c).rstrip("·")
            self.assertEqual(decoded, "KEY:HELIX")
            self.assertNotIn("斯巴达", puzzle["riddle_body"])
            self.assertNotIn("HELIX", puzzle["riddle_body"])
            self.assertTrue(verify_puzzle_answer(puzzle, "HELIX")["passed"])

    def test_hidden_arch_code_all_variants_and_mode_routing(self):
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        self.assertEqual(set(BRAILLE_TABLE.keys()), set(alphabet))
        self.assertEqual(set(PIGPEN_TABLE.keys()), set(alphabet))
        self.assertEqual(set(SEMAPHORE_TABLE.keys()), set(alphabet))

        # Every variant must have 26 unique encodings and exact round-trip
        for variant in ("braille", "pigpen", "semaphore"):
            syms = encode_arch_code(alphabet, variant)
            self.assertEqual(len(syms), 26)
            self.assertEqual(decode_arch_code(syms), alphabet)

        # Auto mode switching
        self.assertEqual(resolve_arch_code_variant("grid"), "braille")
        self.assertEqual(resolve_arch_code_variant("circle"), "semaphore")
        self.assertEqual(resolve_arch_code_variant("perspective"), "pigpen")
        self.assertEqual(resolve_arch_code_variant("symmetry"), "pigpen")

        for mode, expected_var in (
            ("grid", "braille"),
            ("circle", "semaphore"),
            ("perspective", "pigpen"),
        ):
            analysis = _sample_analysis(mode)
            lit = match_literature(self.dummy_img, mode, self.kb)
            puzzle = build_puzzle_from_analysis(
                analysis, lit, cipher="hidden_arch_code", difficulty="mastermind", secret="ARCADE", seed=8401
            )
            payload = puzzle["cipher_payload"]
            self.assertEqual(payload["variant"], expected_var)
            self.assertEqual(decode_arch_code(payload["symbols"]), "ARCADE")
            self.assertNotIn("ARCADE", puzzle["riddle_body"])
            self.assertNotIn("盲文", puzzle["riddle_body"])
            self.assertNotIn("猪圈", puzzle["riddle_body"])
            self.assertNotIn("旗语", puzzle["riddle_body"])
            self.assertTrue(verify_puzzle_answer(puzzle, "ARCADE")["passed"])

    def test_html_card_rendering_zero_cdn_and_tier3_ref_chart_gating(self):
        cases = [
            ("visual_crypto", "symmetry", "data-vc-widget", "BABEL"),
            ("rgb_filter", "perspective", "data-rgb-widget", "CHROMA"),
            ("scytale_wrap", "grid", "data-scytale-widget", "SPARTA"),
            ("hidden_arch_code", "grid", "data-arch-widget", "LOUVER"),
            ("hidden_arch_code", "perspective", "data-arch-widget", "PORTAL"),
            ("hidden_arch_code", "circle", "data-arch-widget", "CUPOLA"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            src_img = Path(tmp) / "scene.jpg"
            cv2.imwrite(str(src_img), self.dummy_img)

            for cipher_name, mode, marker, secret in cases:
                with self.subTest(cipher=cipher_name, mode=mode):
                    analysis = _sample_analysis(mode)
                    lit = match_literature(self.dummy_img, mode, self.kb)
                    puzzle = build_puzzle_from_analysis(
                        analysis,
                        lit,
                        cipher=cipher_name,
                        difficulty="mastermind",
                        secret=secret,
                        seed=8500,
                    )
                    html_doc = render_puzzle_card_html(puzzle, source_image_path=src_img)
                    self.assertIn("<!DOCTYPE html>", html_doc)
                    self.assertNotIn("http://", html_doc)
                    self.assertNotIn("https://", html_doc)
                    self.assertIn(marker, html_doc)
                    self.assertIn(puzzle["verify_hash"], html_doc)

                    # Plaintext secret must NEVER leak before Tier-3 hint or unlockPanel
                    pre_tier3 = html_doc.split('data-hint-panel="2"')[0]
                    self.assertNotIn(secret, pre_tier3)

                    # For hidden_arch_code, 26-letter reference chart MUST ONLY appear inside Tier-3 hint panel
                    if cipher_name == "hidden_arch_code":
                        self.assertIn('data-arch-ref-chart="true"', html_doc)
                        panel0 = html_doc.split('data-hint-panel="0"')[1].split('data-hint-panel="1"')[0]
                        panel1 = html_doc.split('data-hint-panel="1"')[1].split('data-hint-panel="2"')[0]
                        panel2 = html_doc.split('data-hint-panel="2"')[1].split('class="scratchpad"')[0]
                        self.assertNotIn("data-arch-ref-chart", panel0)
                        self.assertNotIn("data-arch-ref-chart", panel1)
                        self.assertIn('data-arch-ref-chart="true"', panel2)


if __name__ == "__main__":
    unittest.main()
