"""Automated regression suite for P0 (Geo/PWA), P1 (Multiplayer SSE + GM Console), and P2 (Custom Route Builder).

Runs cleanly under both:
  - Full project environment (with FastAPI TestClient HTTP tests enabled)
  - Minimal stdlib-only Python environment (unit + state-machine + SSE queue + PWA + frontend DOM checks)
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import types
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from fastapi import HTTPException as _FastAPIHTTPException  # type: ignore
    from fastapi.testclient import TestClient  # type: ignore
    from web_app import create_app  # type: ignore

    HAS_FASTAPI = True
except Exception:
    HAS_FASTAPI = False
    TestClient = None  # type: ignore
    create_app = None  # type: ignore

    class _FallbackHTTPException(Exception):
        def __init__(self, status_code: int = 400, detail: str = "") -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    if "fastapi" not in sys.modules:
        _fake_fastapi = types.ModuleType("fastapi")
        _fake_fastapi.HTTPException = _FallbackHTTPException  # type: ignore[attr-defined]
        sys.modules["fastapi"] = _fake_fastapi

    if "main" not in sys.modules:
        _fake_main = types.ModuleType("main")
        _fake_main.run_pipeline = lambda *a, **kw: {}  # type: ignore[attr-defined]

        def _atomic_write(path: Path | str, data: bytes | str) -> None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8"))

        _fake_main._atomic_write = _atomic_write  # type: ignore[attr-defined]
        sys.modules["main"] = _fake_main

    if "src.ciphers" not in sys.modules:
        _fake_ciphers = types.ModuleType("src.ciphers")
        _fake_ciphers.normalize_answer = lambda s: (s or "").strip().upper()  # type: ignore[attr-defined]
        sys.modules["src.ciphers"] = _fake_ciphers

    _FastAPIHTTPException = sys.modules["fastapi"].HTTPException  # type: ignore[attr-defined]

from src.campaign_manager import (  # noqa: E402
    BUILTIN_CAMPAIGN_IDS,
    JOIN_CODE_ALPHABET,
    CampaignManager,
    _haversine_meters,
)


class P0GeoAndPwaTest(unittest.TestCase):
    """P0: WGS-84 coordinates, Haversine distance, PWA manifest & service worker."""

    def test_haversine_meters_accuracy(self) -> None:
        # Same point -> 0m
        self.assertAlmostEqual(_haversine_meters(31.02472, 121.43018, 31.02472, 121.43018), 0.0, places=3)
        # ~0.001 deg latitude is ~111.2m
        dist = _haversine_meters(31.02472, 121.43018, 31.02572, 121.43018)
        self.assertGreater(dist, 105.0)
        self.assertLess(dist, 118.0)

    def test_builtin_campaigns_have_geo_coordinates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CampaignManager(
                campaigns_dir=ROOT_DIR / "data" / "campaigns",
                outputs_dir=Path(tmpdir) / "outputs",
            )
            camps = mgr.list_campaigns()
            self.assertGreaterEqual(len(camps), 2)
            for camp in camps:
                if camp["campaign_id"] in BUILTIN_CAMPAIGN_IDS:
                    self.assertFalse(camp["is_custom"])
                    for cp in camp["checkpoints"]:
                        self.assertIsNotNone(cp["lat"], f"Missing lat in {camp['campaign_id']}:{cp['id']}")
                        self.assertIsNotNone(cp["lng"], f"Missing lng in {camp['campaign_id']}:{cp['id']}")
                        self.assertGreaterEqual(cp["geofence_m"], 20)

    def test_pwa_manifest_and_sw_assets(self) -> None:
        manifest_path = ROOT_DIR / "src" / "web" / "manifest.webmanifest"
        sw_path = ROOT_DIR / "src" / "web" / "sw.js"
        self.assertTrue(manifest_path.is_file(), "manifest.webmanifest missing")
        self.assertTrue(sw_path.is_file(), "sw.js missing")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertIn("name", manifest)
        self.assertIn("start_url", manifest)
        self.assertEqual(manifest.get("display"), "standalone")

        sw_text = sw_path.read_text(encoding="utf-8")
        self.assertIn("self.addEventListener", sw_text)
        self.assertIn("fetch", sw_text)


class P1MultiplayerSseAndGmTest(unittest.TestCase):
    """P1: 6-char join code, SSE pub/sub queue events, GM broadcast, emergency skip, all-teams monitor."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.mgr = CampaignManager(
            campaigns_dir=ROOT_DIR / "data" / "campaigns",
            outputs_dir=Path(self._tmp.name) / "outputs",
        )
        self.campaign_id = self.mgr.list_campaigns()[0]["campaign_id"]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_multiplayer_join_sse_broadcast_skip_and_overview(self) -> None:
        sess = self.mgr.start_session(self.campaign_id, "测绘先锋队", member_name="领队老张")
        sid = sess["session_id"]
        code = sess["join_code"]

        self.assertEqual(len(code), 6)
        self.assertTrue(all(ch in JOIN_CODE_ALPHABET for ch in code))
        self.assertTrue(sess["team_join_urls"]["invite"].endswith(f"join={code}"))
        self.assertIn("role_a", sess["team_join_urls"])
        self.assertIn("role_b", sess["team_join_urls"])
        self.assertEqual(len(sess["members"]), 1)
        self.assertEqual(sess["members"][0]["role"], "captain")

        # Subscribe SSE queue
        sub_q, init_sess = self.mgr.subscribe_session(sid)
        self.assertEqual(init_sess["online_subscribers"], 1)

        # Teammate joins via 6-char code
        joined = self.mgr.join_session(code, member_name="观测员小陈")
        self.assertEqual(len(joined["members"]), 2)
        ev_join = sub_q.get(timeout=1.0)
        self.assertEqual(ev_join["event"], "member_joined")
        self.assertEqual(ev_join["data"]["member_name"], "观测员小陈")

        # Captain/GM broadcast
        bcast = self.mgr.broadcast_message(sid, sender="领队老张", message="15:00 思源门集合")
        self.assertTrue(bcast["ok"])
        self.assertEqual(bcast["session"]["latest_dispatch"]["message"], "15:00 思源门集合")
        self.assertTrue(bcast["session"]["latest_dispatch"]["sent_at"])
        ev_bcast = sub_q.get(timeout=1.0)
        self.assertEqual(ev_bcast["event"], "gm_broadcast")
        self.assertEqual(ev_bcast["data"]["dispatch"]["message"], "15:00 思源门集合")

        # Emergency stage skip (+0 score, unlocks fragment, advances stage)
        skipped = self.mgr.skip_stage(sid, reason="建筑立面施工")
        self.assertTrue(skipped["ok"])
        self.assertEqual(skipped["session"]["score"], 0)
        self.assertEqual(skipped["session"]["current_stage_index"], 1)
        self.assertTrue(skipped["session"]["fragments"][0]["unlocked"])
        ev_skip = sub_q.get(timeout=1.0)
        self.assertEqual(ev_skip["event"], "stage_skipped")
        self.assertEqual(ev_skip["data"]["stage_index"], 0)

        # GM all-teams overview
        overview = self.mgr.list_sessions_overview(self.campaign_id)
        self.assertEqual(overview["total_sessions"], 1)
        row = overview["sessions"][0]
        self.assertEqual(row["join_code"], code)
        self.assertEqual(row["member_count"], 2)
        self.assertEqual(row["online_subscribers"], 1)
        self.assertTrue(row["stage_label"])

        # Unsubscribe cleans up subscriber count
        self.mgr.unsubscribe_session(sid, sub_q)
        self.assertEqual(self.mgr.get_session(sid)["online_subscribers"], 0)

    def test_invalid_join_code_returns_404(self) -> None:
        with self.assertRaises(_FastAPIHTTPException) as ctx:
            self.mgr.join_session("ZZZZZZ", member_name="测试员")
        self.assertEqual(ctx.exception.status_code, 404)


class P2CustomRouteBuilderTest(unittest.TestCase):
    """P2: Custom campaign JSON CRUD, built-in route protection, hot-reload, and immediate launch."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.campaigns_dir = Path(self._tmp.name) / "campaigns"
        shutil.copytree(ROOT_DIR / "data" / "campaigns", self.campaigns_dir)
        self.mgr = CampaignManager(
            campaigns_dir=self.campaigns_dir,
            outputs_dir=Path(self._tmp.name) / "outputs",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _sample_custom_payload(self, cid: str = "bund_night_hunt") -> dict:
        return {
            "campaign_id": cid,
            "title": "外滩几何夜行",
            "subtitle": "2 站实景测试路线",
            "campus": "上海外滩",
            "story_intro": "沿着中山东一路探寻经典立面几何密码。",
            "checkpoints": [
                {
                    "name": "海关大楼",
                    "location_name": "中山东一路 13 号",
                    "lat": 31.2369,
                    "lng": 121.4904,
                    "geofence_m": 80,
                    "expected_mode": "symmetry",
                    "fragment_char": "海",
                },
                {
                    "name": "和平饭店",
                    "location_name": "南京东路 20 号",
                    "lat": 31.2403,
                    "lng": 121.4906,
                    "geofence_m": 80,
                    "expected_mode": "grid",
                    "fragment_char": "平",
                },
            ],
            "meta_puzzle": {
                "title": "外滩星盘终极合印",
                "lat": 31.2390,
                "lng": 121.4910,
                "geofence_m": 100,
                "riddle_prompt": "将两站残片按序合印。",
                "hints": ["第一站为海，第二站为平"],
                "accepted_answers": ["海平", "HAIPING"],
            },
        }

    def test_builtin_routes_are_protected(self) -> None:
        with self.assertRaises(_FastAPIHTTPException) as ctx_save:
            self.mgr.save_custom_campaign(self._sample_custom_payload("sjtu_geometry_hunt"))
        self.assertEqual(ctx_save.exception.status_code, 400)

        with self.assertRaises(_FastAPIHTTPException) as ctx_del:
            self.mgr.delete_custom_campaign("sjtu_geometry_hunt")
        self.assertEqual(ctx_del.exception.status_code, 400)

    def test_custom_campaign_create_reload_start_and_delete(self) -> None:
        saved = self.mgr.save_custom_campaign(self._sample_custom_payload("bund_night_hunt"))
        self.assertTrue(saved["ok"])
        self.assertEqual(saved["campaign_id"], "bund_night_hunt")
        self.assertTrue((self.campaigns_dir / "bund_night_hunt.json").is_file())

        listed = next(c for c in saved["campaigns"] if c["campaign_id"] == "bund_night_hunt")
        self.assertTrue(listed["is_custom"])
        self.assertEqual(listed["checkpoint_count"], 2)

        defn = self.mgr.get_campaign_definition("bund_night_hunt")
        self.assertTrue(defn["is_custom"])
        self.assertEqual(defn["definition"]["title"], "外滩几何夜行")

        # Immediately playable via start_session
        sess = self.mgr.start_session("bund_night_hunt", "外滩测绘组")
        self.assertEqual(sess["campaign_id"], "bund_night_hunt")
        self.assertEqual(len(sess["join_code"]), 6)

        # Delete & verify hot-reload removes it
        deleted = self.mgr.delete_custom_campaign("bund_night_hunt")
        self.assertTrue(deleted["ok"])
        self.assertFalse((self.campaigns_dir / "bund_night_hunt.json").exists())
        self.assertFalse(any(c["campaign_id"] == "bund_night_hunt" for c in deleted["campaigns"]))


class P3ReplayAndPosterTest(unittest.TestCase):
    """P3: Spoiler-safe expedition replay timeline, Haversine distance, and poster payload."""

    def test_replay_spoiler_safety_and_distance_accumulation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CampaignManager(
                campaigns_dir=ROOT_DIR / "data" / "campaigns",
                outputs_dir=Path(tmpdir) / "outputs",
            )
            cid = mgr.list_campaigns()[0]["campaign_id"]
            sess = mgr.start_session(cid, "回放测绘队", member_name="领队")
            sid = sess["session_id"]

            # Before solving any stage, locked stations must NOT leak fragment_char
            r0 = mgr.get_session_replay(sid)
            self.assertEqual(r0["team_name"], "回放测绘队")
            self.assertEqual(r0["total_distance_m"], 0.0)
            self.assertEqual(r0["timeline"][0]["status"], "in_progress")
            self.assertIsNone(r0["timeline"][0]["fragment_char"])
            self.assertEqual(r0["timeline"][1]["status"], "locked")
            self.assertIsNone(r0["timeline"][1]["fragment_char"])

            # Skip stage 1 and stage 2 -> 2 stations unlocked with positive Haversine route distance
            mgr.skip_stage(sid, reason="测试放行1")
            mgr.skip_stage(sid, reason="测试放行2")
            r2 = mgr.get_session_replay(sid)
            self.assertEqual(r2["timeline"][0]["status"], "skipped")
            self.assertIsNotNone(r2["timeline"][0]["fragment_char"])
            self.assertEqual(r2["timeline"][1]["status"], "skipped")
            self.assertIsNotNone(r2["timeline"][1]["fragment_char"])
            self.assertGreater(r2["total_distance_m"], 0.0)


class FrontendIntegrityTest(unittest.TestCase):
    """Verify index.html DOM ID consistency and required P0/P1/P2/P3 UI anchors."""

    def test_dom_ids_and_required_anchors(self) -> None:
        html = (ROOT_DIR / "src" / "web" / "index.html").read_text(encoding="utf-8")
        app_js = (ROOT_DIR / "src" / "web" / "static" / "app.js").read_text(encoding="utf-8")
        combined = html + "\n" + app_js
        for token in (
            "城隅几何眼",
            "城市定向闯关",
            "单图出题工坊",
            "寻迹交大",
            "/static/styles.css",
            "/static/app.js",
            "campCopyTeamBBtn",
            "campJoinCodeInput",
            "campSseStatusPill",
            "campGmConsole",
            "campGmPanel",
            "campAdminTokenBtn",
            "routeBuilderSection",
            "rbTopoSvg",
            "rbSavePublishBtn",
            "certReplayTimeline",
            "certGenPosterBtn",
            "certPosterCanvas",
            "netStatusBanner",
            "pwaInstallBanner",
            "EventSource",
            "adminFetch",
        ):
            self.assertIn(token, combined, f"Missing expected anchor token: {token}")

        html_ids = set(re.findall(r'\bid="([^"]+)"', combined))
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
        js_code = "\n".join(scripts) + "\n" + app_js
        ref_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js_code))
        missing = sorted(ref_ids - html_ids)
        self.assertEqual(missing, [], f"JS references missing DOM IDs: {missing}")


@unittest.skipUnless(HAS_FASTAPI, "FastAPI TestClient not installed in this environment")
class FastApiP0P1P2HttpTest(unittest.TestCase):
    """Full HTTP integration tests when FastAPI + TestClient are available."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.outputs_dir = Path(self._tmp.name) / "outputs"
        self.app = create_app(
            geometry_only=True,
            auto_detect_lora=False,
            outputs_dir=self.outputs_dir,
            data_images_dir=ROOT_DIR / "data" / "images",
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pwa_and_p1_p2_http_endpoints(self) -> None:
        # P0 PWA routes
        r_manifest = self.client.get("/manifest.webmanifest")
        self.assertEqual(r_manifest.status_code, 200)
        r_sw = self.client.get("/sw.js")
        self.assertEqual(r_sw.status_code, 200)

        # P1 multiplayer start -> join -> broadcast -> skip -> overview
        camps = self.client.get("/api/campaigns").json()["campaigns"]
        cid = camps[0]["campaign_id"]
        sess = self.client.post(f"/api/campaigns/{cid}/start", json={"team_name": "HTTP测试队", "member_name": "队长"}).json()
        sid, code = sess["session_id"], sess["join_code"]

        r_join = self.client.post("/api/campaigns/join", json={"join_code": code, "member_name": "队员B"})
        self.assertEqual(r_join.status_code, 200)
        self.assertEqual(len(r_join.json()["members"]), 2)

        admin_headers = {"X-Admin-Token": self.client.app.state.admin_token}
        r_bcast = self.client.post(f"/api/campaigns/session/{sid}/broadcast", headers=admin_headers, json={"sender": "队长", "message": "测试广播"})
        self.assertEqual(r_bcast.status_code, 200)

        r_skip = self.client.post(f"/api/campaigns/session/{sid}/skip-stage", headers=admin_headers, json={"reason": "测试放行"})
        self.assertEqual(r_skip.status_code, 200)
        self.assertEqual(r_skip.json()["session"]["current_stage_index"], 1)

        r_overview = self.client.get(f"/api/campaigns/{cid}/sessions", headers=admin_headers)
        self.assertEqual(r_overview.status_code, 200)
        self.assertGreaterEqual(r_overview.json()["total_sessions"], 1)

        # P2 definition endpoint
        r_def = self.client.get(f"/api/campaigns/{cid}/definition", headers=admin_headers)
        self.assertEqual(r_def.status_code, 200)
        self.assertIn("definition", r_def.json())


if __name__ == "__main__":
    unittest.main()
