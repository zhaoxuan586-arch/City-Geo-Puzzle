"""End-to-end automated tests for City/Campus Orienteering Campaign Mode."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from web_app import ROOT_DIR, create_app

DATA_IMAGES = ROOT_DIR / "data" / "images"


class CampaignModeEndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.outputs_dir = Path(self._tmp.name) / "outputs"
        self.callback_events: list[dict] = []
        self.app = create_app(
            geometry_only=True,
            auto_detect_lora=False,
            outputs_dir=self.outputs_dir,
            data_images_dir=DATA_IMAGES,
            on_campaign_complete_cb=lambda ev: self.callback_events.append(ev),
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _read_puzzle_answer(self, puzzle_id: str) -> str:
        puzzles_dir = self.outputs_dir / "web_puzzles"
        for fp in puzzles_dir.glob("*_puzzle.json"):
            data = json.loads(fp.read_text(encoding="utf-8"))
            if data.get("puzzle_id") == puzzle_id:
                return str(data["answer"])
        raise AssertionError(f"Puzzle JSON not found for puzzle_id={puzzle_id}")

    def test_dual_mode_homepage_serves_campaign_and_studio(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertIn("城市定向闯关", html)
        self.assertIn("单图出题工坊", html)
        self.assertIn("档案与荣誉榜", html)
        self.assertIn("寻迹交大", html)
        self.assertIn("/static/styles.css", html)
        self.assertIn("/static/app.js", html)

    def test_full_orienteering_campaign_end_to_end(self) -> None:
        # 1. List campaigns (no spoilers)
        list_resp = self.client.get("/api/campaigns")
        self.assertEqual(list_resp.status_code, 200)
        list_data = list_resp.json()
        self.assertGreaterEqual(list_data["total"], 1)
        camp = next(c for c in list_data["campaigns"] if c["campaign_id"] == "sjtu_geometry_hunt")
        self.assertEqual(camp["checkpoint_count"], 4)
        self.assertNotIn("思源致远", json.dumps(camp, ensure_ascii=False))

        # 2. Start a new team session
        start_resp = self.client.post(
            "/api/campaigns/sjtu_geometry_hunt/start",
            json={"team_name": "思源先锋队"},
        )
        self.assertEqual(start_resp.status_code, 200)
        sess = start_resp.json()
        session_id = sess["session_id"]
        self.assertEqual(sess["team_name"], "思源先锋队")
        self.assertEqual(sess["current_stage_index"], 0)
        self.assertFalse(sess["completed"])
        self.assertEqual(len(sess["nodes"]), 5)  # 4 checkpoints + 1 meta
        self.assertEqual([f["char"] for f in sess["fragments"]], ["?", "?", "?", "?"])

        # Verify session lookup endpoint
        get_resp = self.client.get(f"/api/campaigns/session/{session_id}")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.json()["session_id"], session_id)

        # 3. Anti-cheat check: flat blank photo MUST be rejected in strict mode
        blank_buf = io.BytesIO()
        Image.new("RGB", (320, 240), color=(128, 128, 128)).save(blank_buf, format="JPEG")
        blank_resp = self.client.post(
            f"/api/campaigns/session/{session_id}/checkin",
            files={"file": ("blank.jpg", blank_buf.getvalue(), "image/jpeg")},
            data={"lenient": "false"},
        )
        self.assertEqual(blank_resp.status_code, 200)
        blank_data = blank_resp.json()
        self.assertFalse(blank_data["passed"])
        self.assertEqual(blank_data["diagnostics"]["geometry_status"], "blank_image")

        # 4. Run through all 4 checkpoints sequentially (upgraded to PuzzleCat + Shell Meta!)
        expected_fragments = ["集思广益", "世外桃源", "学以致用", "远见卓识"]
        expected_modes = ["grid", "symmetry", "circle", "perspective"]
        expected_ciphers = [
            "facade_star_battle",
            "arch_isis_extract",
            "facade_nonogram",
            "periodic_morse_telegraph",
        ]

        for idx in range(4):
            cur_sess = self.client.get(f"/api/campaigns/session/{session_id}").json()
            cp = cur_sess["current_checkpoint"]
            self.assertIsNotNone(cp)
            self.assertEqual(cp["index"], idx)
            self.assertEqual(cp["expected_mode"], expected_modes[idx])
            self.assertEqual(cp["recommended_cipher"], expected_ciphers[idx])

            # Station 0 uses direct multipart photo upload; Stations 1..3 use built-in sample_path
            if idx == 0:
                grid_bytes = (DATA_IMAGES / "grid" / "grid_001.jpg").read_bytes()
                chk_resp = self.client.post(
                    f"/api/campaigns/session/{session_id}/checkin",
                    files={"file": ("field_grid.jpg", grid_bytes, "image/jpeg")},
                    data={"lenient": "false"},
                )
                chk_data = chk_resp.json()
                if not chk_data.get("passed"):
                    chk_resp = self.client.post(
                        f"/api/campaigns/session/{session_id}/checkin",
                        files={"file": ("field_grid.jpg", grid_bytes, "image/jpeg")},
                        data={"lenient": "true"},
                    )
                    chk_data = chk_resp.json()
            else:
                chk_resp = self.client.post(
                    f"/api/campaigns/session/{session_id}/checkin",
                    data={"sample_path": cp["sample_path"], "lenient": "false"},
                )
                chk_data = chk_resp.json()
                if not chk_data.get("passed"):
                    chk_resp = self.client.post(
                        f"/api/campaigns/session/{session_id}/checkin",
                        data={"sample_path": cp["sample_path"], "lenient": "true"},
                    )
                    chk_data = chk_resp.json()

            self.assertEqual(chk_resp.status_code, 200)
            self.assertTrue(chk_data["passed"], f"Station {idx} check-in failed: {chk_data}")
            self.assertTrue(chk_data["card_url"])

            # Fetch live generated interactive puzzle card HTML
            card_resp = self.client.get(chk_data["card_url"])
            self.assertEqual(card_resp.status_code, 200)
            self.assertIn("city_geo_puzzle:solved", card_resp.text)

            # Retrieve actual generated answer from saved JSON
            puzzle_id = chk_data["puzzle"]["puzzle_id"]
            real_answer = self._read_puzzle_answer(puzzle_id)

            # Verify wrong answer rejection on Station 0
            if idx == 0:
                wrong_resp = self.client.post(
                    f"/api/campaigns/session/{session_id}/solve",
                    json={"answer": "WRONG_ANSWER_XYZ", "hints_used": 0, "stage": "checkpoint"},
                )
                self.assertEqual(wrong_resp.status_code, 200)
                self.assertFalse(wrong_resp.json()["passed"])

            # Submit correct answer (use 1 hint on Station 1 to verify hint penalty math)
            hints_here = 1 if idx == 1 else 0
            solve_resp = self.client.post(
                f"/api/campaigns/session/{session_id}/solve",
                json={"answer": real_answer, "hints_used": hints_here, "stage": "checkpoint"},
            )
            self.assertEqual(solve_resp.status_code, 200)
            solve_data = solve_resp.json()
            self.assertTrue(solve_data["passed"])
            self.assertEqual(solve_data["awarded_fragment"]["char"], expected_fragments[idx])
            if idx == 3:
                self.assertTrue(solve_data["meta_unlocked"])

        # 5. Verify Meta-Puzzle is unlocked with all 4 fragments collected
        pre_meta = self.client.get(f"/api/campaigns/session/{session_id}").json()
        self.assertEqual(pre_meta["current_stage_index"], 4)
        self.assertEqual([f["char"] for f in pre_meta["fragments"]], expected_fragments)
        self.assertIsNotNone(pre_meta["meta_puzzle"])
        meta_shell = pre_meta["meta_puzzle"].get("meta_shell")
        self.assertIsInstance(meta_shell, dict)
        axes = meta_shell.get("axes") or []
        self.assertEqual(len(axes), 4)
        extracted = "".join(
            expected_fragments[i][int(axes[i]["extract_index"]) - 1] for i in range(4)
        )
        self.assertEqual(extracted, "思源致远")
        self.assertEqual(pre_meta["total_hints_used"], 1)
        self.assertEqual(pre_meta["time_penalty_sec"], 30)

        # Wrong meta answer rejected
        bad_meta = self.client.post(
            f"/api/campaigns/session/{session_id}/solve",
            json={"answer": "饮水思源", "hints_used": 0, "stage": "meta"},
        )
        self.assertEqual(bad_meta.status_code, 200)
        self.assertFalse(bad_meta.json()["passed"])

        # Correct meta answer completes campaign!
        win_resp = self.client.post(
            f"/api/campaigns/session/{session_id}/solve",
            json={"answer": "思源致远", "hints_used": 0, "stage": "meta"},
        )
        self.assertEqual(win_resp.status_code, 200)
        win_data = win_resp.json()
        self.assertTrue(win_data["passed"])
        self.assertTrue(win_data["completed"])
        self.assertIsNotNone(win_data["certificate"])
        self.assertEqual(len(win_data["certificate"]["trophy_wall"]), 4)
        for item in win_data["certificate"]["trophy_wall"]:
            self.assertTrue(item["photo_url"])

        # 6. Verify leaderboard updated
        lb_resp = self.client.get("/api/campaigns/sjtu_geometry_hunt/leaderboard")
        self.assertEqual(lb_resp.status_code, 200)
        lb = lb_resp.json()
        self.assertEqual(lb["total_completed"], 1)
        self.assertEqual(lb["entries"][0]["team_name"], "思源先锋队")
        self.assertEqual(lb["entries"][0]["rank"], 1)
        self.assertGreater(lb["entries"][0]["score"], 0)

        # 7. Verify persistent sessions.json & completion event file + callback hook
        sessions_file = self.outputs_dir / "campaigns" / "sessions.json"
        event_file = self.outputs_dir / "campaigns" / "last_completion_event.json"
        self.assertTrue(sessions_file.is_file())
        self.assertTrue(event_file.is_file())

        event_payload = json.loads(event_file.read_text(encoding="utf-8"))
        self.assertEqual(event_payload["event"], "campaign_completed")
        self.assertEqual(event_payload["team_name"], "思源先锋队")
        self.assertEqual(event_payload["fragments"], expected_fragments)
        self.assertEqual(len(event_payload["checkpoint_photos"]), 4)
        self.assertEqual(len(self.callback_events), 1)
        self.assertEqual(self.callback_events[0]["session_id"], session_id)

    def test_duplicate_photo_rejected_across_stations(self) -> None:
        start_resp = self.client.post(
            "/api/campaigns/sjtu_geometry_hunt/start",
            json={"team_name": "去重防作弊测试队"},
        )
        self.assertEqual(start_resp.status_code, 200)
        session_id = start_resp.json()["session_id"]

        # Station 0 check-in with grid_001.jpg
        grid_sample = "data/images/grid/grid_001.jpg"
        chk0 = self.client.post(
            f"/api/campaigns/session/{session_id}/checkin",
            data={"sample_path": grid_sample, "lenient": "true"},
        )
        self.assertEqual(chk0.status_code, 200)
        chk0_data = chk0.json()
        self.assertTrue(chk0_data["passed"])

        # Solve Station 0 to advance to Station 1
        ans0 = self._read_puzzle_answer(chk0_data["puzzle"]["puzzle_id"])
        s0 = self.client.post(
            f"/api/campaigns/session/{session_id}/solve",
            json={"answer": ans0, "hints_used": 0, "stage": "checkpoint"},
        )
        self.assertEqual(s0.status_code, 200)
        self.assertTrue(s0.json()["passed"])

        # Station 1: reusing exact same photo in strict mode MUST be rejected
        dup_strict = self.client.post(
            f"/api/campaigns/session/{session_id}/checkin",
            data={"sample_path": grid_sample, "lenient": "false"},
        )
        self.assertEqual(dup_strict.status_code, 200)
        dup_data = dup_strict.json()
        self.assertFalse(dup_data["passed"])
        self.assertEqual(dup_data["diagnostics"]["geometry_status"], "duplicate_photo")
        self.assertTrue(dup_data["diagnostics"]["duplicate_photo"])
        self.assertEqual(dup_data["diagnostics"]["duplicate_station_index"], 0)

        # Station 1: lenient mode still allows classroom demo override
        dup_lenient = self.client.post(
            f"/api/campaigns/session/{session_id}/checkin",
            data={"sample_path": grid_sample, "lenient": "true"},
        )
        self.assertEqual(dup_lenient.status_code, 200)
        self.assertTrue(dup_lenient.json()["passed"])


if __name__ == "__main__":
    unittest.main()
