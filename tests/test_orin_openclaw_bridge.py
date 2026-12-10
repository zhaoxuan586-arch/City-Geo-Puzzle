"""Offline unit tests for hardware bridge, OpenClaw skill CLI, and web_app agent endpoints."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

try:
    from fastapi.testclient import TestClient
    import web_app
except ImportError:
    TestClient = None  # type: ignore[assignment]
    web_app = None  # type: ignore[assignment]

from src.hardware_bridge import dispatch_device_trigger


ROOT_DIR = Path(__file__).resolve().parents[1]
CLAW_BRIDGE_PATH = ROOT_DIR / "openclaw_skill" / "city-geo-puzzle" / "scripts" / "claw_bridge.py"


def _load_claw_bridge():
    spec = importlib.util.spec_from_file_location("claw_bridge_mod", CLAW_BRIDGE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeHTTPResponse:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self.status = status
        self._data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestHardwareBridge(unittest.TestCase):
    def test_log_and_thermal_printer_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            record = dispatch_device_trigger(
                {
                    "event": "campaign_completed",
                    "campaign_title": "寻迹交大 · 几何诗境",
                    "team_name": "测试小队",
                    "score": 950,
                    "rank": 1,
                    "fragments": ["思", "源"],
                },
                modes="log,thermal_printer",
                state_dir=state_dir,
            )
            self.assertIn("log", record["modes"])
            self.assertIn("thermal_printer", record["modes"])
            self.assertTrue(record["results"]["log"]["ok"])
            self.assertTrue(record["results"]["thermal_printer"]["ok"])
            self.assertTrue((state_dir / "hardware_trigger_log.jsonl").is_file())
            self.assertTrue((state_dir / "last_device_trigger.json").is_file())
            ticket_path = state_dir / "last_ticket.txt"
            self.assertTrue(ticket_path.is_file())
            ticket_text = ticket_path.read_text(encoding="utf-8")
            self.assertIn("测试小队", ticket_text)
            self.assertIn("[思] [源]", ticket_text)

    def test_webhook_delivery_mocked(self) -> None:
        captured: list[tuple[str, dict]] = []

        def fake_urlopen(req, timeout=8):
            body = json.loads(req.data.decode("utf-8"))
            captured.append((req.full_url, body))
            return _FakeHTTPResponse({"ok": True}, status=200)

        old_url = os.environ.get("OPENCLAW_WEBHOOK_URL")
        old_dev_url = os.environ.get("DEVICE_WEBHOOK_URL")
        try:
            os.environ["OPENCLAW_WEBHOOK_URL"] = "http://orin.local:9000/hook"
            os.environ.pop("DEVICE_WEBHOOK_URL", None)
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                with tempfile.TemporaryDirectory() as tmp:
                    record = dispatch_device_trigger(
                        {"event": "manual_trigger", "team_name": "小龙虾测试队", "message": "通关联动"},
                        modes="webhook",
                        state_dir=Path(tmp),
                    )
            self.assertTrue(record["results"]["webhook"]["ok"])
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0][0], "http://orin.local:9000/hook")
            self.assertEqual(captured[0][1]["team_name"], "小龙虾测试队")
            self.assertEqual(captured[0][1]["message"], "通关联动")
        finally:
            if old_url is None:
                os.environ.pop("OPENCLAW_WEBHOOK_URL", None)
            else:
                os.environ["OPENCLAW_WEBHOOK_URL"] = old_url
            if old_dev_url is not None:
                os.environ["DEVICE_WEBHOOK_URL"] = old_dev_url

    def test_hardware_bridge_timeout_isolation(self) -> None:
        def slow_urlopen(req, timeout=5):
            time.sleep(1.2)
            return _FakeHTTPResponse({"ok": True}, status=200)

        with mock.patch.dict(os.environ, {"OPENCLAW_WEBHOOK_URL": "http://orin.local:9000/slow"}, clear=False):
            with mock.patch("urllib.request.urlopen", side_effect=slow_urlopen):
                with tempfile.TemporaryDirectory() as tmp:
                    t0 = time.monotonic()
                    record = dispatch_device_trigger(
                        {"event": "timeout_test", "team_name": "超时隔离测试队"},
                        modes="log,webhook",
                        state_dir=Path(tmp),
                        timeout_sec=0.15,
                    )
                    elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.8)
        self.assertTrue(record["results"]["log"]["ok"])
        self.assertFalse(record["results"]["webhook"]["ok"])
        self.assertTrue(record["results"]["webhook"].get("timeout"))


class TestWebAgentAndClawBridge(unittest.TestCase):
    @unittest.skipIf(TestClient is None or web_app is None, "requires fastapi and project venv")
    def test_agent_endpoints_in_web_app(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = web_app.create_app(
                device="cpu",
                auto_detect_lora=False,
                geometry_only=True,
                outputs_dir=Path(tmp),
            )
            client = TestClient(app)

            r0 = client.get("/api/agent/last-event")
            self.assertEqual(r0.status_code, 200)
            body0 = r0.json()
            self.assertFalse(body0["has_completion_event"])
            self.assertIsNone(body0["last_device_trigger"])

            admin_headers = {"X-Admin-Token": app.state.admin_token}
            r1 = client.post(
                "/api/device/trigger",
                headers=admin_headers,
                json={
                    "team_name": "交大定向队",
                    "event": "demo_check",
                    "message": "现场联调通过",
                    "mode": "log,thermal_printer",
                    "score": 888,
                    "rank": 2,
                    "fragments": ["致", "远"],
                },
            )
            self.assertEqual(r1.status_code, 200)
            trig = r1.json()
            self.assertEqual(trig["event"]["team_name"], "交大定向队")
            self.assertTrue(trig["results"]["log"]["ok"])
            self.assertTrue(trig["results"]["thermal_printer"]["ok"])

            r2 = client.get("/api/agent/last-event")
            self.assertEqual(r2.status_code, 200)
            body2 = r2.json()
            self.assertIsNotNone(body2["last_device_trigger"])
            self.assertEqual(body2["last_device_trigger"]["event"]["score"], 888)

            r_async = client.post(
                "/api/device/trigger",
                headers=admin_headers,
                json={
                    "team_name": "异步外设测试队",
                    "event": "async_demo",
                    "mode": "log",
                    "async_mode": True,
                },
            )
            self.assertEqual(r_async.status_code, 200)
            async_body = r_async.json()
            self.assertTrue(async_body["accepted"])
            self.assertTrue(async_body["async"])
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                ev = client.get("/api/agent/last-event").json().get("last_device_trigger")
                if ev and ev.get("event", {}).get("team_name") == "异步外设测试队":
                    break
                time.sleep(0.03)
            ev_final = client.get("/api/agent/last-event").json().get("last_device_trigger")
            self.assertIsNotNone(ev_final)
            self.assertEqual(ev_final["event"]["team_name"], "异步外设测试队")

    def test_claw_bridge_cli_mocked_http(self) -> None:
        claw = _load_claw_bridge()
        hits: list[tuple[str, str]] = []

        def fake_urlopen(req, timeout=30):
            method = req.get_method()
            url = req.full_url
            hits.append((method, url))
            if url.endswith("/api/health"):
                return _FakeHTTPResponse({"status": "ok", "device": "CUDA", "low_memory": True})
            if url.endswith("/api/campaigns"):
                return _FakeHTTPResponse({"total": 1, "campaigns": [{"id": "sjtu_geometry_hunt"}]})
            if url.endswith("/api/agent/last-event"):
                return _FakeHTTPResponse({"has_completion_event": False, "last_device_trigger": None})
            if url.endswith("/api/device/trigger"):
                data = json.loads(req.data.decode("utf-8"))
                return _FakeHTTPResponse({"ok": True, "echo": data})
            raise AssertionError(f"Unexpected URL: {url}")

        base_url = "http://orin.local:8000"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with mock.patch("sys.stdout", new=io.StringIO()):
                self.assertEqual(claw.main(["--url", base_url, "health"]), 0)
                self.assertEqual(claw.main(["--url", base_url, "campaigns"]), 0)
                self.assertEqual(claw.main(["--url", base_url, "last-event"]), 0)
                self.assertEqual(
                    claw.main(
                        [
                            "--url",
                            base_url,
                            "trigger-device",
                            "--team",
                            "小龙虾队",
                            "--message",
                            "OK",
                            "--mode",
                            "log",
                        ]
                    ),
                    0,
                )

        self.assertIn(("GET", f"{base_url}/api/health"), hits)
        self.assertIn(("GET", f"{base_url}/api/campaigns"), hits)
        self.assertIn(("GET", f"{base_url}/api/agent/last-event"), hits)
        self.assertIn(("POST", f"{base_url}/api/device/trigger"), hits)

    def test_claw_bridge_forwards_admin_token(self) -> None:
        claw = _load_claw_bridge()
        captured_headers: list[dict[str, str]] = []

        def fake_urlopen(req, timeout=30):
            captured_headers.append(dict(req.header_items()))
            return _FakeHTTPResponse({"ok": True})

        with mock.patch.dict(os.environ, {"CITY_GEO_ADMIN_TOKEN": "orin-p2-token"}):
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                with mock.patch("sys.stdout", new=io.StringIO()):
                    rc = claw.main([
                        "--url",
                        "http://orin.local:8000",
                        "trigger-device",
                        "--team",
                        "令牌测试队",
                        "--mode",
                        "log",
                    ])
        self.assertEqual(rc, 0)
        self.assertEqual(len(captured_headers), 1)
        lowered = {k.lower(): v for k, v in captured_headers[0].items()}
        self.assertEqual(lowered.get("x-admin-token"), "orin-p2-token")


if __name__ == "__main__":
    unittest.main()
