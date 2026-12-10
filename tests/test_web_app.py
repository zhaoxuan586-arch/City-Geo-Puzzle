"""Automated API tests for web_app.py using FastAPI TestClient."""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
from fastapi import HTTPException
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from web_app import InferenceLimiter, create_app


def _make_synthetic_dome_jpeg() -> bytes:
    """Create a crisp synthetic circular dome photo (reliably triggers circle geometry)."""
    img = np.full((360, 360, 3), 232, dtype=np.uint8)
    cx, cy, r = 180, 180, 130
    cv2.circle(img, (cx, cy), r, (28, 28, 28), 6)
    cv2.circle(img, (cx, cy), 20, (35, 35, 35), -1)
    for k in range(12):
        ang = math.radians(k * 30.0)
        x1 = int(round(cx + 26 * math.cos(ang)))
        y1 = int(round(cy + 26 * math.sin(ang)))
        x2 = int(round(cx + (r - 4) * math.cos(ang)))
        y2 = int(round(cy + (r - 4) * math.sin(ang)))
        cv2.line(img, (x1, y1), (x2, y2), (35, 35, 35), 4)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.out_dir = Path(self._tmpdir.name) / "outputs"
        self.app = create_app(
            device="cpu",
            auto_detect_lora=False,
            low_memory=True,
            geometry_only=True,
            outputs_dir=self.out_dir,
        )
        self.client = TestClient(self.app)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_index_health_ciphers_and_samples(self):
        # 1) GET /
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("城隅几何眼", home.text)

        # 2) GET /api/health
        health_resp = self.client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        health = health_resp.json()
        self.assertEqual(health["status"], "ok")
        self.assertIn("device", health)
        self.assertIn("clip_lora_path", health)
        self.assertGreaterEqual(health["kb_count"], 200)
        self.assertEqual(health["cipher_count"], 41)

        # 3) GET /api/ciphers
        ciphers_resp = self.client.get("/api/ciphers")
        self.assertEqual(ciphers_resp.status_code, 200)
        ciphers_data = ciphers_resp.json()
        self.assertEqual(ciphers_data["total"], 41)
        self.assertEqual(len(ciphers_data["ciphers"]), 41)
        names = {c["name"] for c in ciphers_data["ciphers"]}
        self.assertIn("caesar_wheel", names)
        self.assertIn("book_cipher", names)
        self.assertIn("idiom_crossword", names)

        # 4) GET /api/samples
        samples_resp = self.client.get("/api/samples")
        self.assertEqual(samples_resp.status_code, 200)
        samples = samples_resp.json()["samples"]
        self.assertGreaterEqual(len(samples), 4)
        first_thumb = self.client.get(samples[0]["url"])
        self.assertEqual(first_thumb.status_code, 200)

    def test_generate_card_verify_and_history_flow(self):
        img_bytes = _make_synthetic_dome_jpeg()
        gen_resp = self.client.post(
            "/api/generate",
            files={"file": ("dome_test.jpg", img_bytes, "image/jpeg")},
            data={
                "mode": "circle",
                "cipher": "caesar_wheel",
                "genre": "classical_poetry",
                "difficulty": "normal",
                "secret": "SIYUAN",
                "full_diagnostic": "true",
            },
        )
        self.assertEqual(gen_resp.status_code, 200, gen_resp.text)
        puzzle = gen_resp.json()

        # Verify required fields and that plaintext answer is NOT leaked to frontend.
        self.assertNotIn("answer", puzzle)
        self.assertNotIn("solution_steps", puzzle)
        self.assertTrue(puzzle["puzzle_id"].startswith("geo-circle-"))
        self.assertEqual(puzzle["mode"], "circle")
        self.assertEqual(puzzle["cipher"], "caesar_wheel")
        self.assertTrue(puzzle["card_url"].startswith("/outputs/web_puzzles/"))
        self.assertTrue(puzzle["diagnostic_url"].startswith("/outputs/web_puzzles/"))
        self.assertIn("literature", puzzle)
        self.assertIsNotNone(puzzle["elapsed_sec"])

        # Card HTML and diagnostic PNG are directly accessible via /outputs mount.
        card_resp = self.client.get(puzzle["card_url"])
        self.assertEqual(card_resp.status_code, 200)
        self.assertIn("sha256Hex", card_resp.text)
        self.assertIn(puzzle["puzzle_id"], card_resp.text)

        diag_resp = self.client.get(puzzle["diagnostic_url"])
        self.assertEqual(diag_resp.status_code, 200)

        # Verify saved *_puzzle.json exists on disk.
        saved_jsons = list((self.out_dir / "web_puzzles").glob("*_puzzle.json"))
        self.assertEqual(len(saved_jsons), 1)
        saved_record = json.loads(saved_jsons[0].read_text(encoding="utf-8"))
        self.assertEqual(saved_record["answer"], "SIYUAN")

        # POST /api/verify — accept correct answer (case-insensitive) and reject wrong answer.
        ok_resp = self.client.post(
            "/api/verify",
            json={"puzzle_id": puzzle["puzzle_id"], "answer": " siyuan "},
        )
        self.assertEqual(ok_resp.status_code, 200)
        ok_body = ok_resp.json()
        self.assertTrue(ok_body["passed"])
        self.assertEqual(ok_body["puzzle_id"], puzzle["puzzle_id"])

        bad_resp = self.client.post(
            "/api/verify",
            json={"puzzle_id": puzzle["puzzle_id"], "answer": "WRONG_CODE"},
        )
        self.assertEqual(bad_resp.status_code, 200)
        self.assertFalse(bad_resp.json()["passed"])

        # GET /api/history requires admin token and returns the generated item without leaking answer.
        self.assertEqual(self.client.get("/api/history").status_code, 403)
        hist_resp = self.client.get("/api/history", headers={"X-Admin-Token": self.app.state.admin_token})
        self.assertEqual(hist_resp.status_code, 200)
        hist = hist_resp.json()
        self.assertEqual(hist["total"], 1)
        item = hist["items"][0]
        self.assertEqual(item["puzzle_id"], puzzle["puzzle_id"])
        self.assertEqual(item["card_url"], puzzle["card_url"])
        self.assertNotIn("answer", item)

        # Security: /outputs static mount MUST block direct HTTP access to *_puzzle.json (403).
        json_url = f"/outputs/web_puzzles/{saved_jsons[0].name}"
        blocked_resp = self.client.get(json_url)
        self.assertEqual(blocked_resp.status_code, 403)

    def test_outputs_blocks_sensitive_json_and_cache_hits_on_reroll(self):
        # 1) Create a campaign session so sessions.json exists on disk, then verify HTTP 403.
        start_resp = self.client.post(
            "/api/campaigns/sjtu_geometry_hunt/start",
            json={"team_name": "安全测试队"},
        )
        self.assertEqual(start_resp.status_code, 200)
        self.assertTrue((self.out_dir / "campaigns" / "sessions.json").is_file())
        self.assertEqual(self.client.get("/outputs/campaigns/sessions.json").status_code, 403)

        # 2) Trigger /api/device/trigger in log mode and verify /api/agent/last-event + 403 on raw logs.
        trig_resp = self.client.post(
            "/api/device/trigger",
            headers={"X-Admin-Token": self.app.state.admin_token},
            json={
                "team_name": "安全测试队",
                "event": "test_trigger",
                "message": "硬件联调测试",
                "mode": "log",
                "score": 880,
                "rank": 1,
            },
        )
        self.assertEqual(trig_resp.status_code, 200)
        trig_data = trig_resp.json()
        self.assertTrue(trig_data["results"]["log"]["ok"])
        self.assertEqual(trig_data["event"]["team_name"], "安全测试队")
        last_ev = self.client.get("/api/agent/last-event")
        self.assertEqual(last_ev.status_code, 200)
        self.assertEqual(last_ev.json()["last_device_trigger"]["event"]["team_name"], "安全测试队")
        self.assertEqual(self.client.get("/outputs/campaigns/last_device_trigger.json").status_code, 403)
        self.assertEqual(self.client.get("/outputs/campaigns/hardware_trigger_log.jsonl").status_code, 403)

        # 3) Visual-analysis LRU cache: rerolling cipher on the same photo should hit cache.
        img_bytes = _make_synthetic_dome_jpeg()
        r1 = self.client.post(
            "/api/generate",
            files={"file": ("cache_dome.jpg", img_bytes, "image/jpeg")},
            data={"mode": "circle", "cipher": "puzzle_hunt", "full_diagnostic": "true"},
        )
        self.assertEqual(r1.status_code, 200, r1.text)
        p1 = r1.json()
        h1 = self.client.get("/api/health").json()
        self.assertGreaterEqual(h1["analysis_cache_entries"], 1)
        hits_before = h1["analysis_cache_hits"]

        r2 = self.client.post(
            "/api/generate",
            data={
                "sample_path": p1["source_path"],
                "mode": "circle",
                "cipher": "puzzle_hunt",
                "exclude_cipher": p1["cipher"],
                "full_diagnostic": "true",
            },
        )
        self.assertEqual(r2.status_code, 200, r2.text)
        p2 = r2.json()
        self.assertNotEqual(p1["cipher"], p2["cipher"])
        h2 = self.client.get("/api/health").json()
        self.assertEqual(h2["analysis_cache_hits"], hits_before + 1)

    def test_static_assets_and_pwa_endpoints(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("/static/styles.css", home.text)
        self.assertIn("/static/app.js", home.text)
        self.assertIn("campAdminTokenBtn", home.text)

        css_resp = self.client.get("/static/styles.css")
        self.assertEqual(css_resp.status_code, 200)
        self.assertIn(":root", css_resp.text)

        js_resp = self.client.get("/static/app.js")
        self.assertEqual(js_resp.status_code, 200)
        self.assertIn("adminFetch", js_resp.text)

        manifest_resp = self.client.get("/manifest.webmanifest")
        self.assertEqual(manifest_resp.status_code, 200)
        manifest = manifest_resp.json()
        self.assertIn("name", manifest)

        sw_resp = self.client.get("/sw.js")
        self.assertEqual(sw_resp.status_code, 200)
        self.assertEqual(sw_resp.headers.get("service-worker-allowed"), "/")
        self.assertIn("/static/app.js", sw_resp.text)

    def test_admin_endpoint_token_protection(self):
        token = "secret-admin-token-p1"
        with mock.patch.dict(os.environ, {"CITY_GEO_ADMIN_TOKEN": token}):
            health = self.client.get("/api/health").json()
            self.assertTrue(health["admin_token_configured"])

            payload = {
                "team_name": "权限测试队",
                "event": "token_test",
                "message": "验证令牌保护",
                "mode": "log",
            }
            self.assertEqual(self.client.post("/api/device/trigger", json=payload).status_code, 403)
            self.assertEqual(
                self.client.post(
                    "/api/device/trigger",
                    json=payload,
                    headers={"X-Admin-Token": "wrong-token"},
                ).status_code,
                403,
            )
            ok_resp = self.client.post(
                "/api/device/trigger",
                json=payload,
                headers={"X-Admin-Token": token},
            )
            self.assertEqual(ok_resp.status_code, 200)

            start_resp = self.client.post(
                "/api/campaigns/sjtu_geometry_hunt/start",
                json={"team_name": "权限测试队"},
            )
            self.assertEqual(start_resp.status_code, 200)
            sid = start_resp.json()["session_id"]

            self.assertEqual(
                self.client.post(
                    f"/api/campaigns/session/{sid}/broadcast",
                    json={"message": "无令牌广播"},
                ).status_code,
                403,
            )
            bearer_resp = self.client.post(
                f"/api/campaigns/session/{sid}/broadcast",
                json={"message": "授权广播"},
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(bearer_resp.status_code, 200)

    def test_inference_limiter_queue_full_and_timeout(self):
        health = self.client.get("/api/health").json()
        self.assertIn("inference_limiter", health)
        self.assertGreaterEqual(health["inference_limiter"]["max_concurrent"], 1)

        limiter_full = InferenceLimiter(max_concurrent=1, max_waiting=0, queue_timeout_sec=1.0)
        entered = threading.Event()
        release = threading.Event()

        def hold_slot(lim):
            with lim.acquire_slot():
                entered.set()
                release.wait(timeout=3.0)

        t1 = threading.Thread(target=hold_slot, args=(limiter_full,))
        t1.start()
        try:
            self.assertTrue(entered.wait(timeout=2.0))
            with self.assertRaises(HTTPException) as ctx_429:
                with limiter_full.acquire_slot():
                    pass
            self.assertEqual(ctx_429.exception.status_code, 429)
        finally:
            release.set()
            t1.join(timeout=3.0)

        limiter_timeout = InferenceLimiter(max_concurrent=1, max_waiting=1, queue_timeout_sec=0.1)
        entered.clear()
        release.clear()
        t2 = threading.Thread(target=hold_slot, args=(limiter_timeout,))
        t2.start()
        try:
            self.assertTrue(entered.wait(timeout=2.0))
            with self.assertRaises(HTTPException) as ctx_503:
                with limiter_timeout.acquire_slot():
                    pass
            self.assertEqual(ctx_503.exception.status_code, 503)
        finally:
            release.set()
            t2.join(timeout=3.0)

    def test_storage_retention_prunes_oldest_uploads_and_puzzles(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "outputs"
            with mock.patch.dict(
                os.environ,
                {"MAX_STORED_UPLOADS": "2", "MAX_STORED_PUZZLES": "2"},
            ):
                app = create_app(
                    device="cpu",
                    auto_detect_lora=False,
                    low_memory=True,
                    geometry_only=True,
                    outputs_dir=out_dir,
                )
                client = TestClient(app)

                health = client.get("/api/health").json()
                self.assertEqual(
                    health["storage_limits"],
                    {"max_stored_uploads": 2, "max_stored_puzzles": 2},
                )

                img_bytes = _make_synthetic_dome_jpeg()
                created_ids = []
                for idx in range(3):
                    resp = client.post(
                        "/api/generate",
                        files={"file": (f"prune_{idx}.jpg", img_bytes, "image/jpeg")},
                        data={
                            "mode": "circle",
                            "cipher": "caesar_wheel",
                            "secret": f"CODE{idx}",
                        },
                    )
                    self.assertEqual(resp.status_code, 200, resp.text)
                    created_ids.append(resp.json()["puzzle_id"])
                    time.sleep(0.02)

                uploads = [p for p in (out_dir / "web_uploads").iterdir() if p.is_file()]
                puzzle_jsons = list((out_dir / "web_puzzles").glob("*_puzzle.json"))
                self.assertEqual(len(uploads), 2)
                self.assertEqual(len(puzzle_jsons), 2)

                hist = client.get("/api/history", headers={"X-Admin-Token": app.state.admin_token}).json()
                hist_ids = {item["puzzle_id"] for item in hist["items"]}
                self.assertEqual(hist["total"], 2)
                self.assertNotIn(created_ids[0], hist_ids)
                self.assertIn(created_ids[-1], hist_ids)


if __name__ == "__main__":
    unittest.main()
