"""Unit & integration tests for Grand Synthesis multi-feature architectural ciphers."""
from __future__ import annotations

from pathlib import Path
import random
import unittest

import cv2

from src.ciphers import (
    ALL_REGISTERED_CIPHERS,
    FULL_CIPHER_REGISTRY,
    GRAND_SYNTHESIS_CIPHERS,
    GRAND_SYNTHESIS_REGISTRY,
    decode_alchemy_pigpen,
    decode_greek_polybius,
    decode_oriental_bagua,
    decode_periodic_morse,
    list_ciphers,
    select_cipher,
)
from src.multifeature_extractor import extract_multifeature_profile
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import build_puzzle_from_analysis, compute_verify_hash

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PHOTOS = {
    "greek_polybius_manuscript": ("grid", ROOT / "data" / "images" / "grid" / "grid_001.jpg"),
    "alchemy_pigpen_astrolabe": ("symmetry", ROOT / "data" / "images" / "symmetry" / "symmetry_001.jpg"),
    "oriental_bagua_architecture": ("circle", ROOT / "data" / "images" / "circle" / "circle_001.jpg"),
    "periodic_morse_telegraph": ("perspective", ROOT / "data" / "images" / "perspective" / "perspective_065.jpg"),
}

DUMMY_LIT = {
    "id": "lit_test_gs",
    "author": "卡尔维诺",
    "work": "《看不见的城市》",
    "excerpt": "城市由几何与记忆的二重奏构成。",
    "similarity_score": 0.42,
    "matching_method": "unit_test",
}


class GrandSynthesisCipherTests(unittest.TestCase):
    def test_registry_and_routing(self):
        self.assertEqual(len(GRAND_SYNTHESIS_CIPHERS), 4)
        self.assertEqual(len(GRAND_SYNTHESIS_REGISTRY), 4)
        self.assertEqual(len(ALL_REGISTERED_CIPHERS), 40)
        self.assertEqual(len(FULL_CIPHER_REGISTRY), 40)
        self.assertEqual(len(list_ciphers(mode="grand_synthesis")), 4)

        picked = select_cipher({"mode": "grid"}, cipher_name="grand_synthesis", seed_key="demo-seed")
        self.assertIn(picked.name, GRAND_SYNTHESIS_REGISTRY)

    def test_multifeature_extractor_on_real_photos(self):
        for cipher_name, (mode, path) in SAMPLE_PHOTOS.items():
            img = cv2.imread(str(path))
            self.assertIsNotNone(img, f"Missing sample photo {path}")
            prof = extract_multifeature_profile(img, analysis={"mode": mode, "metrics": {}})
            for dim in ("grid", "symmetry", "perspective", "circle_angle", "glyph"):
                self.assertIn(dim, prof, f"{cipher_name} missing dimension {dim}")
            self.assertGreaterEqual(prof["grid"]["rows"], 2)
            self.assertLessEqual(prof["grid"]["rows"], 5)
            self.assertGreaterEqual(prof["grid"]["cols"], 2)
            self.assertLessEqual(prof["grid"]["cols"], 5)
            self.assertIn(prof["symmetry"]["break_side"], ("left", "right"))
            self.assertIn(prof["perspective"]["vp_zone"], range(1, 10))
            self.assertGreaterEqual(prof["perspective"]["depth_layers"], 2)
            self.assertLessEqual(prof["perspective"]["depth_layers"], 4)
            self.assertIn(prof["circle_angle"]["element"]["rot"], (0, 90, 180, 270))
            self.assertGreaterEqual(prof["glyph"]["stroke_count"], 2)

    def test_greek_polybius_roundtrip_and_single_factor_sensitivity(self):
        img = cv2.imread(str(SAMPLE_PHOTOS["greek_polybius_manuscript"][1]))
        puzzle = build_puzzle_from_analysis(
            {"mode": "grid", "metrics": {}, "image": {"filename": "grid_001.jpg"}},
            DUMMY_LIT,
            cipher="greek_polybius_manuscript",
            image_bgr=img,
            seed=42,
        )
        payload = puzzle["cipher_payload"]
        meta = payload["photo_metrics_hidden_for_audit"]
        ans = puzzle["answer"]
        self.assertEqual(compute_verify_hash(puzzle["puzzle_id"], ans), puzzle["verify_hash"])
        self.assertNotIn(ans, puzzle["riddle_body"])
        self.assertEqual(len(puzzle["hints"]), 3)

        # Exact decode
        decoded = decode_greek_polybius(
            payload["pairs"],
            polybius_shift=meta["polybius_shift"],
            boustrophedon=meta["boustrophedon"],
            final_shift=meta["final_shift"],
        )
        self.assertEqual(decoded, ans)

        # Perturb factor 1 (grid shift)
        wrong_s = decode_greek_polybius(
            payload["pairs"],
            polybius_shift=(meta["polybius_shift"] + 1) % 25,
            boustrophedon=meta["boustrophedon"],
            final_shift=meta["final_shift"],
        )
        self.assertNotEqual(wrong_s, ans)

        # Perturb factor 3 (VP final shift)
        wrong_k = decode_greek_polybius(
            payload["pairs"],
            polybius_shift=meta["polybius_shift"],
            boustrophedon=meta["boustrophedon"],
            final_shift=(meta["final_shift"] % 7) + 1,
        )
        self.assertNotEqual(wrong_k, ans)

    def test_alchemy_pigpen_roundtrip_and_single_factor_sensitivity(self):
        img = cv2.imread(str(SAMPLE_PHOTOS["alchemy_pigpen_astrolabe"][1]))
        puzzle = build_puzzle_from_analysis(
            {"mode": "symmetry", "metrics": {}, "image": {"filename": "symmetry_001.jpg"}},
            DUMMY_LIT,
            cipher="alchemy_pigpen_astrolabe",
            image_bgr=img,
            seed=101,
        )
        payload = puzzle["cipher_payload"]
        meta = payload["photo_metrics_hidden_for_audit"]
        ans = puzzle["answer"]
        self.assertEqual(compute_verify_hash(puzzle["puzzle_id"], ans), puzzle["verify_hash"])
        self.assertNotIn(ans, puzzle["riddle_body"])

        decoded = decode_alchemy_pigpen(
            payload["runes"],
            element_rot=meta["element_rot"],
            stroke_shift=meta["stroke_shift"],
            reverse_atbash=meta["reverse_atbash"],
        )
        self.assertEqual(decoded, ans)

        # Perturb element rotation
        self.assertNotEqual(
            decode_alchemy_pigpen(
                payload["runes"],
                element_rot=(meta["element_rot"] + 90) % 360,
                stroke_shift=meta["stroke_shift"],
                reverse_atbash=meta["reverse_atbash"],
            ),
            ans,
        )
        # Perturb symmetry Atbash flag
        self.assertNotEqual(
            decode_alchemy_pigpen(
                payload["runes"],
                element_rot=meta["element_rot"],
                stroke_shift=meta["stroke_shift"],
                reverse_atbash=not meta["reverse_atbash"],
            ),
            ans,
        )
        # Perturb glyph stroke shift
        self.assertNotEqual(
            decode_alchemy_pigpen(
                payload["runes"],
                element_rot=meta["element_rot"],
                stroke_shift=meta["stroke_shift"] + 1,
                reverse_atbash=meta["reverse_atbash"],
            ),
            ans,
        )

    def test_periodic_morse_roundtrip_and_single_factor_sensitivity(self):
        img = cv2.imread(str(SAMPLE_PHOTOS["periodic_morse_telegraph"][1]))
        puzzle = build_puzzle_from_analysis(
            {"mode": "perspective", "metrics": {}, "image": {"filename": "perspective_065.jpg"}},
            DUMMY_LIT,
            cipher="periodic_morse_telegraph",
            image_bgr=img,
            seed=77,
        )
        payload = puzzle["cipher_payload"]
        meta = payload["photo_metrics_hidden_for_audit"]
        ans = puzzle["answer"]
        self.assertEqual(compute_verify_hash(puzzle["puzzle_id"], ans), puzzle["verify_hash"])
        self.assertNotIn(ans, puzzle["riddle_body"])

        decoded = decode_periodic_morse(
            payload["tokens"],
            delta=meta["delta"],
            reversed_stream=meta["reversed_stream"],
        )
        self.assertEqual(decoded, ans)

        # Perturb delta
        self.assertNotEqual(
            decode_periodic_morse(
                payload["tokens"],
                delta=meta["delta"] + 1,
                reversed_stream=meta["reversed_stream"],
            ),
            ans,
        )
        # Perturb stream reversal
        self.assertNotEqual(
            decode_periodic_morse(
                payload["tokens"],
                delta=meta["delta"],
                reversed_stream=not meta["reversed_stream"],
            ),
            ans,
        )

    def test_oriental_bagua_roundtrip_and_single_factor_sensitivity(self):
        img = cv2.imread(str(SAMPLE_PHOTOS["oriental_bagua_architecture"][1]))
        puzzle = build_puzzle_from_analysis(
            {"mode": "circle", "metrics": {}, "image": {"filename": "circle_001.jpg"}},
            DUMMY_LIT,
            cipher="oriental_bagua_architecture",
            image_bgr=img,
            seed=99,
        )
        payload = puzzle["cipher_payload"]
        meta = payload["photo_metrics_hidden_for_audit"]
        ans = puzzle["answer"]
        self.assertEqual(len(ans), 4)
        self.assertEqual(compute_verify_hash(puzzle["puzzle_id"], ans), puzzle["verify_hash"])
        self.assertNotIn(ans, puzzle["riddle_body"])

        decoded = decode_oriental_bagua(
            payload["seals"],
            payload["matrix"],
            dr=meta["dr"],
            dc=meta["dc"],
            direction=meta["direction"],
        )
        self.assertEqual(decoded, ans)

        # Perturb dr
        self.assertNotEqual(
            decode_oriental_bagua(
                payload["seals"],
                payload["matrix"],
                dr=(meta["dr"] % 5) + 1,
                dc=meta["dc"],
                direction=meta["direction"],
            ),
            ans,
        )
        # Perturb dc
        self.assertNotEqual(
            decode_oriental_bagua(
                payload["seals"],
                payload["matrix"],
                dr=meta["dr"],
                dc=(meta["dc"] % 5) + 1,
                direction=meta["direction"],
            ),
            ans,
        )
        # Perturb symmetry direction
        self.assertNotEqual(
            decode_oriental_bagua(
                payload["seals"],
                payload["matrix"],
                dr=meta["dr"],
                dc=meta["dc"],
                direction=-meta["direction"],
            ),
            ans,
        )

    def test_zero_cdn_html_rendering_for_all_four_dossiers(self):
        for cipher_name, (mode, path) in SAMPLE_PHOTOS.items():
            img = cv2.imread(str(path))
            puzzle = build_puzzle_from_analysis(
                {"mode": mode, "metrics": {}, "image": {"filename": path.name}},
                DUMMY_LIT,
                cipher=cipher_name,
                source_image=str(path),
                image_bgr=img,
                seed=1234,
            )
            html_doc = render_puzzle_card_html(puzzle, source_image_path=path)
            self.assertNotIn("http://", html_doc, f"{cipher_name} HTML leaked http:// URL")
            self.assertNotIn("https://", html_doc, f"{cipher_name} HTML leaked https:// URL")
            self.assertIn("全维实景综合档案", html_doc)
            self.assertIn(puzzle["puzzle_id"], html_doc)
            # Plaintext answer must never appear directly in rendered HTML card
            self.assertNotIn(f">{puzzle['answer']}<", html_doc)


if __name__ == "__main__":
    unittest.main()
