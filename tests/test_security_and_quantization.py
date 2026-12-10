"""Tests for Batch 1 security hardening, official card hash stripping, and circle angle quantization."""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from src.ciphers.circle_ciphers import CaesarWheelCipher, ClockDialCipher, RailFenceCipher
from src.geometry_analyzers import analyze_circle_angle, quantize_circle_angle
from src.puzzle_card import render_puzzle_card_html

ROOT_DIR = Path(__file__).resolve().parent.parent

try:
    from fastapi.testclient import TestClient
    import web_app

    HAS_FASTAPI = True
except Exception:
    HAS_FASTAPI = False


def _make_dial_image(angle_deg: float, size: int = 360) -> tuple[np.ndarray, np.ndarray]:
    """Render a high-contrast synthetic clock dial with a single pointer at clockwise angle_deg (0=12 o'clock)."""
    img = np.full((size, size, 3), 245, dtype=np.uint8)
    cx = cy = size // 2
    radius = int(size * 0.36)
    cv2.circle(img, (cx, cy), radius, (25, 25, 25), 5, cv2.LINE_AA)
    rad = math.radians(angle_deg)
    tip_x = int(round(cx + radius * 0.82 * math.sin(rad)))
    tip_y = int(round(cy - radius * 0.82 * math.cos(rad)))
    cv2.line(img, (cx, cy), (tip_x, tip_y), (15, 15, 15), 5, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 6, (15, 15, 15), -1, cv2.LINE_AA)
    lines = np.array([[float(cx), float(cy), float(tip_x), float(tip_y)]], dtype=np.float32)
    return img, lines


class TestCircleAngleQuantization(unittest.TestCase):
    def test_12_oclock_wrap_no_jitter(self) -> None:
        for deg in (359.0, 359.9, 0.0, 0.1, 1.0, 10.5):
            sector, margin = quantize_circle_angle(deg)
            self.assertEqual(sector, 0, f"angle={deg} should wrap to sector 0")
            self.assertGreater(margin, 4.0)

        sector_31, _ = quantize_circle_angle(31.0)
        sector_29, _ = quantize_circle_angle(29.0)
        self.assertEqual(sector_31, 1)
        self.assertEqual(sector_29, 1)

        sector_90, margin_90 = quantize_circle_angle(90.0)
        self.assertEqual(sector_90, 3)
        self.assertAlmostEqual(margin_90, 15.0, places=3)

    def test_boundary_deadzone_returns_none(self) -> None:
        for deg in (15.0, 11.5, 18.5, 45.0, 105.0, 345.0, 348.5):
            sector, margin = quantize_circle_angle(deg, deadzone_deg=4.0)
            self.assertIsNone(sector, f"angle={deg} should fall inside boundary dead-zone")
            self.assertLessEqual(margin, 4.0)

        sector_ok, margin_ok = quantize_circle_angle(19.5, deadzone_deg=4.0)
        self.assertEqual(sector_ok, 1)
        self.assertGreater(margin_ok, 4.0)

    def test_analyze_circle_angle_boundary_marks_unreliable(self) -> None:
        boundary_img, boundary_lines = _make_dial_image(15.0)
        res_boundary = analyze_circle_angle(boundary_img, boundary_lines)
        m_b = res_boundary["metrics"]
        self.assertEqual(m_b["status"], "boundary_ambiguous")
        self.assertFalse(m_b["reliable"])
        self.assertIsNone(m_b["caesar_shift"])
        self.assertLessEqual(m_b["boundary_margin_deg"], 4.0)

        clean_img, clean_lines = _make_dial_image(90.0)
        res_clean = analyze_circle_angle(clean_img, clean_lines)
        m_c = res_clean["metrics"]
        self.assertEqual(m_c["status"], "ok")
        self.assertTrue(m_c["reliable"])
        self.assertEqual(m_c["caesar_shift"], 3)
        self.assertGreater(m_c["boundary_margin_deg"], 10.0)

    def test_circle_ciphers_wrap_consistently_and_fallback_in_deadzone(self) -> None:
        lit = {"id": "lit_test", "work": "《几何手记》", "author": "测试", "quote": "圆规丈量群星。"}
        base_359 = {"mode": "circle", "image": {"filename": "dial.jpg"}, "metrics": {"status": "ok", "angle_deg": 359.0}}
        base_001 = {"mode": "circle", "image": {"filename": "dial.jpg"}, "metrics": {"status": "ok", "angle_deg": 1.0}}
        base_dead = {"mode": "circle", "image": {"filename": "dial.jpg"}, "metrics": {"status": "ok", "angle_deg": 15.0}}

        cw = CaesarWheelCipher()
        p359 = cw.generate(base_359, lit, "ORBIT", random.Random(7))
        p001 = cw.generate(base_001, lit, "ORBIT", random.Random(7))
        pdead = cw.generate(base_dead, lit, "ORBIT", random.Random(7))
        self.assertEqual(p359["cipher_payload"]["ciphertext"], p001["cipher_payload"]["ciphertext"])
        self.assertEqual(p359["submode"], "circle_pointer_caesar")
        self.assertEqual(pdead["submode"], "circle_rot13_fallback")

        cd = ClockDialCipher()
        d359 = cd.generate(base_359, lit, "MOON", random.Random(7))
        d001 = cd.generate(base_001, lit, "MOON", random.Random(7))
        ddead = cd.generate(base_dead, lit, "MOON", random.Random(7))
        self.assertEqual(d359["cipher_payload"]["dial_chars"], d001["cipher_payload"]["dial_chars"])
        self.assertEqual(d359["cipher_payload"]["step"], d001["cipher_payload"]["step"])
        self.assertIn("默认基准", ddead["cipher_payload"]["start_rule"])

        rf = RailFenceCipher()
        r359 = rf.generate(base_359, lit, "MERIDIAN", random.Random(7))
        r001 = rf.generate(base_001, lit, "MERIDIAN", random.Random(7))
        rdead = rf.generate(base_dead, lit, "MERIDIAN", random.Random(7))
        self.assertEqual(r359["cipher_payload"]["ciphertext"], r001["cipher_payload"]["ciphertext"])
        self.assertIn("默认基础位移 S = 3", rdead["solution_steps"][0])


class TestOfficialCardStripsVerifyHash(unittest.TestCase):
    def _sample_puzzle(self) -> dict:
        return {
            "puzzle_id": "pz_test_official_001",
            "mode": "circle",
            "cipher": "caesar_wheel",
            "riddle_title": "测试圆环谜题",
            "riddle_body": "请还原密文。",
            "ciphertext": "ADKUF",
            "answer": "ORBIT",
            "verify_hash": "deadbeef1234567890abcdef1234567890abcdef1234567890abcdef12345678",
            "hints": ["提示1", "提示2", "提示3"],
            "solution_steps": ["1. 测试解析步骤"],
            "literature": {"work": "《测试典籍》", "author": "测试作者", "quote": "测试引文。"},
            "widget_data": {},
        }

    def test_strip_solution_omits_verify_hash(self) -> None:
        puzzle = self._sample_puzzle()
        html = render_puzzle_card_html(puzzle, strip_solution=True)
        self.assertNotIn(puzzle["verify_hash"], html)
        self.assertIn('const EXPECTED_HASH = "";', html)
        self.assertIn('fetch("/api/verify"', html)

    def test_practice_card_keeps_offline_verify_hash(self) -> None:
        puzzle = self._sample_puzzle()
        html = render_puzzle_card_html(puzzle, strip_solution=False)
        self.assertIn(puzzle["verify_hash"], html)
        self.assertIn(f'const EXPECTED_HASH = "{puzzle["verify_hash"]}";', html)


class TestWebSecurityHardening(unittest.TestCase):
    def test_static_security_invariants_in_web_app(self) -> None:
        src = (ROOT_DIR / "web_app.py").read_text(encoding="utf-8")
        self.assertNotIn('"testclient"', src)
        self.assertNotIn("import main as analyzer_main", src)
        self.assertIn("from src.pipeline import", src)
        self.assertIn("CITY_GEO_ALLOW_LOCALHOST_ADMIN", src)
        self.assertIn("_has_proxy_headers", src)
        self.assertIn("class EndpointRateLimiter:", src)
        self.assertIn("max_length=128", src)
        self.assertIn("max_length=256", src)

    def test_shared_pipeline_geometry_only_and_fallback_contract(self) -> None:
        from src.pipeline import AnalysisConfig, run_geometry_pipeline

        img, _ = _make_dial_image(90.0)
        out = run_geometry_pipeline(
            img,
            config=AnalysisConfig(mode="circle", geometry_only=True),
        )
        self.assertEqual(out["mode"], "circle")
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["reliable"])
        self.assertEqual(out["metrics"]["caesar_shift"], 3)
        self.assertEqual(out["line_backend"], "opencv_lsd")

        # Strict CLI contract: geometry_only rejects auto and symmetry without fallback
        with self.assertRaises(ValueError):
            run_geometry_pipeline(img, config=AnalysisConfig(mode="auto", geometry_only=True))
        with self.assertRaises(ValueError):
            run_geometry_pipeline(img, config=AnalysisConfig(mode="symmetry", geometry_only=True))

        # Web contract: auto falls back to grid when explicitly opted in
        out_fb = run_geometry_pipeline(
            img,
            config=AnalysisConfig(
                mode="auto",
                geometry_only=True,
                auto_fallback_to_grid_on_geometry_only=True,
            ),
        )
        self.assertEqual(out_fb["mode"], "grid")
        self.assertTrue(any("grid" in w for w in out_fb["warnings"]))

    def test_dhash_perceptual_duplicate_resists_recompression(self) -> None:
        from src.pipeline import compute_image_dhash, dhash_hamming_distance

        img, _ = _make_dial_image(60.0)
        with tempfile.TemporaryDirectory() as tmp:
            p_orig = Path(tmp) / "orig.png"
            p_recomp = Path(tmp) / "recomp.jpg"
            cv2.imwrite(str(p_orig), img)
            small = cv2.resize(img, (320, 320), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(p_recomp), small, [int(cv2.IMWRITE_JPEG_QUALITY), 45])

            h1 = compute_image_dhash(p_orig)
            h2 = compute_image_dhash(p_recomp)
            self.assertIsNotNone(h1)
            self.assertIsNotNone(h2)
            self.assertLessEqual(dhash_hamming_distance(h1, h2), 8)

            other = np.zeros((360, 360, 3), dtype=np.uint8)
            for x in range(0, 360, 24):
                cv2.line(other, (x, 0), (x, 359), (240, 240, 240), 4)
            h_other = compute_image_dhash(other)
            self.assertIsNotNone(h_other)
            self.assertGreater(dhash_hamming_distance(h1, h_other), 8)

    def test_checkin_negative_prompts_and_wilson_ci_and_leakage_guard(self) -> None:
        from src.eval_lora import check_checkpoint_leakage
        from src.pipeline import CHECKIN_PROMPTS, compute_manifest_fingerprint, wilson_ci

        self.assertIn("non_architecture", CHECKIN_PROMPTS)
        self.assertGreaterEqual(len(CHECKIN_PROMPTS["non_architecture"]), 3)

        low, high = wilson_ci(85, 98)
        self.assertGreater(low, 0.78)
        self.assertLess(high, 0.93)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_jsonl = tmp_dir / "train.jsonl"
            train_jsonl.write_text(
                '{"image": "data/images/grid/a.jpg", "category": "grid", "text": "t1"}\n'
                '{"image": "data/images/circle/b.jpg", "category": "circle", "text": "t2"}\n',
                encoding="utf-8",
            )
            fp = compute_manifest_fingerprint(train_jsonl)
            self.assertEqual(fp["count"], 2)
            self.assertEqual(len(fp["manifest_sha256"]), 64)

            ckpt_dir = tmp_dir / "ckpt"
            ckpt_dir.mkdir()
            (ckpt_dir / "training_metadata.json").write_text(
                '{"train_manifest": {"images": ["data/images/grid/a.jpg"]}}',
                encoding="utf-8",
            )
            overlap = check_checkpoint_leakage(
                ckpt_dir,
                [
                    {"image": "data/images/grid/a.jpg", "category": "grid"},
                    {"image": "data/images/circle/c.jpg", "category": "circle"},
                ],
            )
            self.assertEqual(overlap, ["data/images/grid/a.jpg"])

    @unittest.skipUnless(HAS_FASTAPI, "fastapi/TestClient not installed in this Python interpreter")
    def test_admin_auth_fail_closed_and_ephemeral_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = web_app.create_app(geometry_only=True, outputs_dir=Path(tmp))
            client = TestClient(app)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CITY_GEO_ADMIN_TOKEN", None)
                os.environ.pop("CITY_GEO_ALLOW_LOCALHOST_ADMIN", None)

                # Fail-closed without token
                self.assertEqual(client.get("/api/history").status_code, 403)
                # Ephemeral startup token works
                resp_ok = client.get("/api/history", headers={"X-Admin-Token": app.state.admin_token})
                self.assertEqual(resp_ok.status_code, 200)

                # Explicit localhost override still blocked when proxy headers are present
                with mock.patch.dict(os.environ, {"CITY_GEO_ALLOW_LOCALHOST_ADMIN": "1"}):
                    resp_proxy = client.get("/api/history", headers={"X-Forwarded-For": "203.0.113.9"})
                    self.assertEqual(resp_proxy.status_code, 403)

    @unittest.skipUnless(HAS_FASTAPI, "fastapi/TestClient not installed in this Python interpreter")
    def test_verify_bounds_and_rate_limiter_lockout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                os.environ,
                {
                    "ENDPOINT_RATE_WINDOW_SEC": "60",
                    "ENDPOINT_RATE_MAX_REQUESTS": "20",
                    "ENDPOINT_RATE_MAX_FAILURES": "3",
                    "ENDPOINT_RATE_LOCKOUT_SEC": "30",
                },
            ):
                app = web_app.create_app(geometry_only=True, outputs_dir=Path(tmp))
                client = TestClient(app)

                # Oversize puzzle_id -> 422
                r_id = client.post("/api/verify", json={"puzzle_id": "x" * 200, "answer": "A"})
                self.assertEqual(r_id.status_code, 422)

                # Oversize answer -> 400
                r_ans = client.post("/api/verify", json={"puzzle_id": "pz_bounds", "answer": "A" * 2500})
                self.assertEqual(r_ans.status_code, 400)

                # Oversize payload -> 400
                r_pay = client.post(
                    "/api/verify",
                    json={"puzzle_id": "pz_bounds", "payload": {"blob": "B" * 70000}},
                )
                self.assertEqual(r_pay.status_code, 400)

                # Consecutive failed joins trigger lockout (429 + Retry-After)
                for _ in range(3):
                    r_bad = client.post("/api/campaigns/join", json={"join_code": "ZZZZZZ", "member_name": "测试"})
                    self.assertEqual(r_bad.status_code, 404)
                r_locked = client.post("/api/campaigns/join", json={"join_code": "ZZZZZZ", "member_name": "测试"})
                self.assertEqual(r_locked.status_code, 429)
                self.assertIn("Retry-After", r_locked.headers)


if __name__ == "__main__":
    unittest.main()
