"""Regression tests for the 10-point Web & Puzzle quality overhaul."""

from __future__ import annotations

import ast
import hashlib
import random
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestOrientalBaguaFormulaConsistency(unittest.TestCase):
    def test_mod2_formula_matches_implementation_and_no_mod5(self) -> None:
        from src.ciphers.grand_synthesis import OrientalBaguaArchitectureCipher

        cipher = OrientalBaguaArchitectureCipher()
        analysis = {
            "mode": "grid",
            "clock_hour": 7,
            "compass_dir": "东南",
            "grid_rows": 4,
            "grid_cols": 5,
            "symmetry_score": 0.85,
            "vanishing_point": [0.5, 0.45],
            "features": {
                "clock_hour": 7,
                "compass_dir": "东南",
                "grid_rows": 4,
                "grid_cols": 5,
            },
        }
        import json
        payload = cipher.generate(analysis, {}, "TEST", random.Random(42))
        cp = payload.get("cipher_payload") or {}
        joined_steps = "\n".join(payload.get("solution_steps") or [])
        joined_clues = json.dumps(cp.get("feature_clues") or [], ensure_ascii=False)

        self.assertIn("mod 2", joined_steps)
        self.assertIn("mod 2", joined_clues)
        dc_step_lines = [s for s in (payload.get("solution_steps") or []) if "dc =" in s]
        self.assertTrue(dc_step_lines and all("mod 2" in s and "mod 5" not in s for s in dc_step_lines))


class TestCampaignScoringAndGpsFeedback(unittest.TestCase):
    def test_custom_campaign_canonical_scoring_keys_and_penalties(self) -> None:
        injected_stub = False
        if "fastapi" not in sys.modules:
            try:
                __import__("fastapi")
            except ModuleNotFoundError:
                stub = types.ModuleType("fastapi")

                class _HTTPException(Exception):
                    def __init__(self, status_code: int = 400, detail: str = ""):
                        super().__init__(detail)
                        self.status_code = status_code
                        self.detail = detail

                stub.HTTPException = _HTTPException
                sys.modules["fastapi"] = stub
                injected_stub = True

        try:
            from src.campaign_manager import CampaignManager

            with tempfile.TemporaryDirectory() as tmp:
                mgr = CampaignManager(campaigns_dir=Path(tmp) / "campaigns", outputs_dir=Path(tmp) / "outputs")
                camp = mgr.save_custom_campaign(
                    {
                        "title": "自定义测试路线",
                        "scoring": {
                            "checkpoint_base_score": 250,
                            "meta_base_score": 500,
                            "hint_score_penalty": 35,  # legacy alias should normalize
                            "wrong_attempt_penalty": 15,
                            "hint_penalty_sec": 45,  # legacy alias should normalize
                        },
                        "checkpoints": [
                            {
                                "name": "测试站点 A",
                                "expected_mode": "grid",
                                "location_name": "测试广场",
                                "clue": "测试线索",
                                "fragment_char": "光",
                                "lat": 31.025,
                                "lng": 121.437,
                                "geofence_radius_m": 150,
                            },
                            {
                                "name": "测试站点 B",
                                "expected_mode": "symmetry",
                                "location_name": "测试中轴",
                                "clue": "测试线索 B",
                                "fragment_char": "影",
                                "lat": 31.026,
                                "lng": 121.438,
                                "geofence_radius_m": 150,
                            },
                        ],
                        "meta_puzzle": {
                            "title": "终极汇合",
                            "riddle_prompt": "拼合二字",
                            "accepted_answers": ["光影"],
                            "hints": ["第一字是光"],
                        },
                    }
                )
                cid = camp["campaign_id"]
                full_camp = mgr._campaigns[cid]
                scoring = full_camp["scoring"]
                self.assertEqual(scoring["checkpoint_base_score"], 250)
                self.assertEqual(scoring["meta_base_score"], 500)
                self.assertEqual(scoring["hint_penalty"], 35)
                self.assertEqual(scoring["wrong_attempt_penalty"], 15)
                self.assertEqual(scoring["hint_time_penalty_sec"], 45)

                sess = mgr.start_session(cid, "测试探秘队")
                sid = sess["session_id"]

                seen_full_diag = []

                class _FakePuzzleService:
                    def verify_checkin_geometry(
                        self, image_path, expected_mode, lenient=False, **kwargs
                    ):
                        return {
                            "strict_passed": True,
                            "passed": True,
                            "clip_predicted_mode": expected_mode,
                            "confidence": 0.92,
                            "reason": "视觉特征匹配",
                        }

                    def generate_puzzle(self, **kwargs):
                        seen_full_diag.append(kwargs.get("full_diagnostic"))
                        pid = "test_pid_1"
                        ans = "ALPHA"
                        return {
                            "puzzle_id": pid,
                            "answer": ans,
                            "verify_hash": hashlib.sha256(f"{pid}:{ans}".encode("utf-8")).hexdigest(),
                            "card_url": "/cards/test.html",
                            "mode": kwargs.get("mode", "grid"),
                        }

                    def verify_answer(self, puzzle_id, answer):
                        return {"passed": str(answer).strip().upper() == "ALPHA"}

                svc = _FakePuzzleService()
                dummy_img = Path(tmp) / "dummy.jpg"
                dummy_img.write_bytes(b"\xff\xd8\xff\xd9")
                chk = mgr.checkin_stage(
                    sid,
                    puzzle_service=svc,
                    image_path=dummy_img,
                    source_rel_path="dummy.jpg",
                    user_lat=31.0251,
                    user_lng=121.4371,
                    gps_accuracy_m=12.0,
                )
                self.assertTrue(chk["passed"])
                self.assertEqual(seen_full_diag, [False])
                reason_text = chk.get("reason") or (chk.get("diagnostics") or {}).get("reason", "")
                self.assertIn("GPS", reason_text)

                wrong_res = mgr.solve_stage(
                    sid, answer="WRONG", puzzle_service=svc, stage="checkpoint", hints_used=0
                )
                self.assertFalse(wrong_res["passed"])

                ok_res = mgr.solve_stage(
                    sid, answer="ALPHA", puzzle_service=svc, stage="checkpoint", hints_used=1
                )
                self.assertTrue(ok_res["passed"])
                # 250 base - 1*35 hint - 1*15 wrong = 200
                self.assertEqual(ok_res["session"]["score"], 200)
                self.assertEqual(ok_res["session"]["time_penalty_sec"], 45)
        finally:
            if injected_stub:
                sys.modules.pop("fastapi", None)


class TestPuzzleCardDaylightOriginAndOnDemandJS(unittest.TestCase):
    def test_daylight_origin_and_conditional_widget_js(self) -> None:
        from src.puzzle_card import _WIDGET_JS_MODULES, _build_widget_js, render_puzzle_card_html

        self.assertGreaterEqual(len(_WIDGET_JS_MODULES), 25)

        caesar_only = _build_widget_js('<div data-caesar-widget="1"></div>')
        self.assertIn("data-caesar-widget", caesar_only)
        self.assertNotIn("data-pn-witness-widget", caesar_only)
        self.assertNotIn("data-ph-slither-widget", caesar_only)

        empty_js = _build_widget_js("<div>plain static html</div>")
        self.assertEqual(empty_js, "")

        puzzle = {
            "puzzle_id": "p_test_01",
            "riddle_title": "测试卡片",
            "riddle_body": "这是一道测试谜题",
            "verify_hash": hashlib.sha256(b"p_test_01:TEST").hexdigest(),
            "mode": "grid",
            "mode_title": "方格阵列",
            "cipher": "caesar_cipher",
            "cipher_payload": {
                "type": "caesar_cipher",
                "display_name": "凯撒轮盘",
                "ciphertext": "WHVW",
                "shift": 3,
                "solution_steps": ["向左回拨 3 格"],
                "feature_clues": ["立面共 3 层"],
            },
            "hints": ["提示一", "提示二"],
        }
        html = render_puzzle_card_html(puzzle)
        self.assertIn('html[data-theme="daylight"]', html)
        self.assertIn("city_geo_puzzle:theme", html)
        self.assertNotIn('window.parent.postMessage(payload, "*")', html)
        self.assertIn("data-caesar-widget", html)
        self.assertNotIn("data-pn-witness-widget", html)
        self.assertNotIn("data-ph-slither-widget", html)

        node_bin = shutil.which("node") or (
            "/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").exists() else None
        )
        if node_bin:
            start = html.index("<script>") + len("<script>")
            end = html.index("</script>", start)
            script_code = html[start:end]
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(script_code)
                js_path = tf.name
            try:
                proc = subprocess.run([node_bin, "--check", js_path], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, f"Card JS syntax error: {proc.stderr}")
            finally:
                Path(js_path).unlink(missing_ok=True)


class TestLazyPipelineDecisionAndStaticContracts(unittest.TestCase):
    def test_lazy_pipeline_logic_in_web_app_ast(self) -> None:
        src = (ROOT / "web_app.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        found_method = False
        found_https_helper = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_should_run_heavy_diagnostic":
                found_method = True
            if isinstance(node, ast.FunctionDef) and node.name == "_ensure_self_signed_lan_cert":
                found_https_helper = True
        self.assertTrue(found_method, "Missing _should_run_heavy_diagnostic in web_app.py")
        self.assertTrue(found_https_helper, "Missing _ensure_self_signed_lan_cert in web_app.py")
        self.assertIn('"--https"', src)

    def test_frontend_and_launcher_contracts(self) -> None:
        index_html = (ROOT / "src/web/index.html").read_text(encoding="utf-8")
        self.assertIn('class="camp-solve-fallback"', index_html)

        app_js = (ROOT / "src/web/static/app.js").read_text(encoding="utf-8")
        self.assertIn("function escapeHtml(", app_js)
        self.assertIn("function getOptionalGps(", app_js)
        self.assertIn("function syncIframeTheme(", app_js)
        self.assertIn("ev.origin !== window.location.origin", app_js)
        self.assertNotIn("metaShellAutoFillBtn", app_js)
        self.assertNotIn('cEls.lobbyError.classList.add("show")', app_js)
        self.assertNotIn('rbEls.feedback.classList.add("show"', app_js)

        run_sh = (ROOT / "run_web.sh").read_text(encoding="utf-8")
        self.assertIn("--https", run_sh)
        self.assertIn("--ssl-certfile", run_sh)

        web_src = (ROOT / "web_app.py").read_text(encoding="utf-8")
        self.assertIn('ROOT_DIR / ".private" / "certs"', web_src)
        self.assertNotIn('PROJECT_ROOT / ".private" / "certs"', web_src)
        self.assertNotIn('DEFAULT_OUTPUTS_DIR / "certs"', web_src)
        self.assertIn("ALLOWED_SUFFIXES", web_src)


class TestAuditFixesBatch1And2And3(unittest.TestCase):
    def test_multifeature_perspective_samples_separate_left_and_right(self) -> None:
        import cv2
        import numpy as np
        from src.multifeature_extractor import extract_multifeature_profile

        p1 = ROOT / "data/images/perspective/perspective_001.jpg"
        p2 = ROOT / "data/images/perspective/perspective_002.jpg"
        if p1.is_file() and p2.is_file():
            prof1 = extract_multifeature_profile(cv2.imread(str(p1)))
            prof2 = extract_multifeature_profile(cv2.imread(str(p2)))
            self.assertEqual(prof1["perspective"]["vp_zone"], 4)
            self.assertEqual(prof1["perspective"]["vp_zone_label"], "左中")
            self.assertTrue(prof1["perspective"]["reliable"])
            self.assertEqual(prof1["feature_sources"]["perspective"], "photo_detected")

            self.assertEqual(prof2["perspective"]["vp_zone"], 6)
            self.assertEqual(prof2["perspective"]["vp_zone_label"], "右中")
            self.assertTrue(prof2["perspective"]["reliable"])
            self.assertEqual(prof2["feature_sources"]["perspective"], "photo_detected")

        blank = np.full((300, 400, 3), 180, dtype=np.uint8)
        prof_blank = extract_multifeature_profile(blank)
        self.assertFalse(prof_blank["perspective"]["reliable"])
        self.assertEqual(prof_blank["feature_sources"]["perspective"], "preset_fallback")

    def test_literary_excerpt_anti_spoiler_seals_overlapping_answer(self) -> None:
        from src.puzzle_card import render_puzzle_card_html

        puzzle = {
            "puzzle_id": "p_spoiler_test",
            "riddle_title": "星战防剧透测试",
            "riddle_body": "请解开 5x5 星战棋盘",
            "answer": "床前明月光",
            "verify_hash": hashlib.sha256("p_spoiler_test:床前明月光".encode("utf-8")).hexdigest(),
            "mode": "grid",
            "mode_title": "方格阵列",
            "cipher": "caesar_cipher",
            "literature": {
                "author": "李白",
                "work": "《静夜思》",
                "excerpt": "床前明月光，疑是地上霜。",
            },
            "cipher_payload": {"type": "caesar_cipher", "ciphertext": "ABCD", "shift": 1},
            "hints": ["提示一"],
        }
        html = render_puzzle_card_html(puzzle)
        unlock_idx = html.index('id="unlockPanel"')
        pre_solve_html = html[:unlock_idx]
        post_solve_html = html[unlock_idx:]
        self.assertNotIn("床前明月光", pre_solve_html)
        self.assertIn("lit-quote-sealed", pre_solve_html)
        self.assertIn("床前明月光", post_solve_html)

    def test_official_mode_idempotency_and_unlocked_inference(self) -> None:
        import threading
        import time

        injected_stub = False
        if "fastapi" not in sys.modules:
            try:
                __import__("fastapi")
            except ModuleNotFoundError:
                stub = types.ModuleType("fastapi")

                class _HTTPException(Exception):
                    def __init__(self, status_code: int = 400, detail: str = ""):
                        super().__init__(detail)
                        self.status_code = status_code
                        self.detail = detail

                stub.HTTPException = _HTTPException
                sys.modules["fastapi"] = stub
                injected_stub = True

        try:
            from src.campaign_manager import CampaignManager

            with tempfile.TemporaryDirectory() as tmp:
                mgr = CampaignManager(
                    campaigns_dir=Path(tmp) / "campaigns",
                    outputs_dir=Path(tmp) / "outputs",
                )
                camp = mgr.save_custom_campaign(
                    {
                        "title": "正式赛并发与幂等测试",
                        "checkpoints": [
                            {
                                "name": "第一站",
                                "expected_mode": "grid",
                                "location_name": "图书馆",
                                "clue": "拍立面",
                                "fragment_char": "思",
                            },
                            {
                                "name": "第二站",
                                "expected_mode": "symmetry",
                                "location_name": "校门",
                                "clue": "拍中轴",
                                "fragment_char": "源",
                            },
                        ],
                        "meta_puzzle": {
                            "title": "终局",
                            "riddle_prompt": "合二字",
                            "accepted_answers": ["思源"],
                        },
                    }
                )
                cid = camp["campaign_id"]
                off_sess = mgr.start_session(cid, "正式参赛队", session_mode="official")
                prac_sess = mgr.start_session(cid, "演练测试队", session_mode="practice")
                self.assertEqual(off_sess["session_mode"], "official")
                self.assertEqual(prac_sess["session_mode"], "practice")

                dummy_img = Path(tmp) / "real.jpg"
                dummy_img.write_bytes(b"\xff\xd8\xff\xd9")

                started_evt = threading.Event()
                release_evt = threading.Event()
                gen_calls = []

                class _SlowService:
                    def verify_checkin_geometry(self, **kwargs):
                        return {"strict_passed": True, "passed": True, "clip_predicted_mode": "grid"}

                    def generate_puzzle(self, **kwargs):
                        gen_calls.append(1)
                        started_evt.set()
                        release_evt.wait(timeout=2.0)
                        return {
                            "puzzle_id": "pid_unique_1",
                            "card_url": "/outputs/pid_unique_1.html",
                            "cipher": "facade_star_battle",
                            "mode": "grid",
                        }

                svc = _SlowService()
                with self.assertRaises(Exception):
                    mgr.checkin_stage(
                        off_sess["session_id"],
                        puzzle_service=svc,
                        image_path=dummy_img,
                        source_rel_path="real.jpg",
                        is_sample=True,
                    )

                result_holder: dict[str, object] = {}

                def _worker() -> None:
                    result_holder["res"] = mgr.checkin_stage(
                        off_sess["session_id"],
                        puzzle_service=svc,
                        image_path=dummy_img,
                        source_rel_path="real.jpg",
                        is_sample=False,
                    )

                t = threading.Thread(target=_worker)
                t.start()
                self.assertTrue(started_evt.wait(timeout=2.0))
                t0 = time.monotonic()
                other_view = mgr.get_session(prac_sess["session_id"])
                read_dt = time.monotonic() - t0
                self.assertEqual(other_view["session_id"], prac_sess["session_id"])
                self.assertLess(read_dt, 0.5)
                release_evt.set()
                t.join(timeout=2.0)
                first_res = result_holder["res"]
                self.assertTrue(first_res["passed"])
                self.assertEqual(len(gen_calls), 1)

                second_res = mgr.checkin_stage(
                    off_sess["session_id"],
                    puzzle_service=svc,
                    image_path=dummy_img,
                    source_rel_path="real.jpg",
                    is_sample=False,
                )
                self.assertTrue(second_res["passed"])
                self.assertTrue(second_res.get("idempotent"))
                self.assertEqual(second_res["puzzle"]["puzzle_id"], "pid_unique_1")
                self.assertEqual(len(gen_calls), 1)

                lb_off = mgr.get_leaderboard(cid, session_mode="official")
                lb_prac = mgr.get_leaderboard(cid, session_mode="practice")
                self.assertEqual(lb_off["active_teams"], 1)
                self.assertEqual(lb_prac["active_teams"], 1)
        finally:
            if injected_stub:
                sys.modules.pop("fastapi", None)

    def test_audit2_tab_visibility_css_and_mobile_touch_targets(self) -> None:
        css = (ROOT / "src" / "web" / "static" / "styles.css").read_text(encoding="utf-8")
        self.assertIn(".tab-pane:not(.active)", css)
        self.assertIn("display: none !important;", css)
        self.assertIn(".tab-pane.container.active", css)
        self.assertIn("min-height: 44px;", css)

    def test_audit2_deploy_scripts_and_nonogram_spoiler(self) -> None:
        run_orin = (ROOT / "deploy" / "run_orin.sh").read_text(encoding="utf-8")
        self.assertIn("set -a", run_orin)
        self.assertIn("set +a", run_orin)

        svc_tpl = (ROOT / "deploy" / "city-geo-puzzle.service.template").read_text(encoding="utf-8")
        self.assertNotIn("/home/%i/", svc_tpl)
        self.assertIn("<ORIN_USER>", svc_tpl)

        web_src = (ROOT / "web_app.py").read_text(encoding="utf-8")
        self.assertNotIn("PROJECT_ROOT / \".private\"", web_src)
        self.assertIn("ROOT_DIR / \".private\" / \"certs\"", web_src)

        from src.ciphers.puzzlehunt_ciphers import NONOGRAM_5X5_BANK
        for item in NONOGRAM_5X5_BANK:
            self.assertNotIn(item["answer"], item["synthesis_clue"])

    def test_audit2_strip_solution_omits_plaintext_steps_in_competition_card(self) -> None:
        from src.puzzle_card import render_puzzle_card_html

        secret_step = "唯一答案是 SECRET_TOKEN_9981，无需推理"
        puzzle = {
            "puzzle_id": "pid_strip_test",
            "mode": "grid",
            "cipher": "caesar",
            "riddle_title": "测试题卡",
            "riddle_body": "请观察建筑立面",
            "verify_hash": "0" * 64,
            "solution_steps": [secret_step],
            "literature": {
                "quote": "这是一段应当在解密后才显示的诗句",
                "author": "测试作者",
                "title": "测试篇目",
            },
            "cipher_payload": {"type": "caesar", "ciphertext": "XYZ"},
        }
        stripped = render_puzzle_card_html(puzzle, strip_solution=True)
        self.assertNotIn(secret_step, stripped)
        self.assertNotIn("这是一段应当在解密后才显示的诗句", stripped)
        self.assertIn("const STRIP_SOLUTION = true;", stripped)
        self.assertIn("fetchServerUnlock(", stripped)

        full_card = render_puzzle_card_html(puzzle, strip_solution=False)
        self.assertIn(secret_step, full_card)
        self.assertIn("const STRIP_SOLUTION = false;", full_card)

    def test_audit2_official_cipher_override_blocked_and_server_gated_hints(self) -> None:
        import sys
        import types

        injected_stub = False
        if "fastapi" not in sys.modules:
            stub = types.ModuleType("fastapi")

            class _HTTPException(Exception):
                def __init__(self, status_code: int = 400, detail: str = "") -> None:
                    super().__init__(detail)
                    self.status_code = status_code
                    self.detail = detail

            stub.HTTPException = _HTTPException  # type: ignore[attr-defined]
            sys.modules["fastapi"] = stub
            injected_stub = True

        try:
            from src.campaign_manager import CampaignManager

            with tempfile.TemporaryDirectory() as tmp:
                mgr = CampaignManager(
                    campaigns_dir=ROOT / "data" / "campaigns",
                    outputs_dir=Path(tmp),
                )
                cid = mgr.list_campaigns()[0]["campaign_id"]
                off_sess = mgr.start_session(cid, "正式队", session_mode="official")
                dummy_img = Path(tmp) / "real.jpg"
                dummy_img.write_bytes(b"\xff\xd8\xff\xd9")

                captured_kwargs: list[dict] = []

                class _MockSvc:
                    def verify_checkin_geometry(self, **kwargs):
                        return {"strict_passed": True, "passed": True, "clip_predicted_mode": "grid"}

                    def generate_puzzle(self, **kwargs):
                        captured_kwargs.append(dict(kwargs))
                        return {
                            "puzzle_id": "pid_off_1",
                            "card_url": "/outputs/pid_off_1.html",
                            "cipher": "facade_star_battle",
                            "mode": "grid",
                        }

                svc = _MockSvc()
                # Official mode must reject arbitrary cipher_override
                with self.assertRaises(Exception) as ctx:
                    mgr.checkin_stage(
                        off_sess["session_id"],
                        puzzle_service=svc,
                        image_path=dummy_img,
                        source_rel_path="real.jpg",
                        cipher_override="caesar",
                        is_sample=False,
                    )
                self.assertEqual(getattr(ctx.exception, "status_code", None), 403)

                # Valid official check-in must pass strip_solution=True
                res = mgr.checkin_stage(
                    off_sess["session_id"],
                    puzzle_service=svc,
                    image_path=dummy_img,
                    source_rel_path="real.jpg",
                    is_sample=False,
                )
                self.assertTrue(res["passed"])
                self.assertTrue(captured_kwargs and captured_kwargs[0].get("strip_solution") is True)

                # Checkpoint hint tracking is monotonic (client cannot reset to 0)
                h1 = mgr.request_hint(off_sess["session_id"], stage="checkpoint", count=2)
                self.assertEqual(h1["hints_used"], 2)
                h2 = mgr.request_hint(off_sess["session_id"], stage="checkpoint", count=0)
                self.assertEqual(h2["hints_used"], 2)

                # Advance session to meta stage and verify progressive server-gated meta hints
                raw_sess = mgr._sessions[off_sess["session_id"]]
                camp = mgr._get_campaign_or_404(cid)
                raw_sess["current_stage_index"] = len(camp["checkpoints"])
                raw_sess["stage_status"] = "meta_active"
                pub0 = mgr.get_session(off_sess["session_id"])
                self.assertEqual(pub0["meta_puzzle"]["hints"], [])
                self.assertGreaterEqual(pub0["meta_puzzle"]["total_hints"], 1)

                mh1 = mgr.request_hint(off_sess["session_id"], stage="meta")
                self.assertEqual(mh1["hints_used"], 1)
                self.assertEqual(len(mh1["session"]["meta_puzzle"]["hints"]), 1)
        finally:
            if injected_stub:
                sys.modules.pop("fastapi", None)

    def test_audit2_symmetry_fallback_dark_anomaly_and_noise_rejection(self) -> None:
        import numpy as np
        import cv2

        web_src = (ROOT / "web_app.py").read_text(encoding="utf-8")
        # Extract _analyze_symmetry_opencv_fallback via AST so it runs even without FastAPI
        tree = ast.parse(web_src)
        fn_node = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_analyze_symmetry_opencv_fallback"
        )
        ns: dict[str, object] = {"cv2": cv2, "np": np, "Any": object}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "web_app.py", "exec"), ns)
        sym_fn = ns["_analyze_symmetry_opencv_fallback"]

        # Build a strongly symmetric architectural facade with a DARK textured anomaly on the RIGHT half
        img = np.full((256, 256, 3), 215, dtype=np.uint8)
        cv2.rectangle(img, (24, 24), (232, 232), (80, 80, 80), 4)
        for x in (36, 68, 100):
            cv2.rectangle(img, (x, 40), (x + 20, 216), (90, 90, 90), -1)
            mx = 256 - x - 20
            cv2.rectangle(img, (mx, 40), (mx + 20, 216), (90, 90, 90), -1)
        cv2.rectangle(img, (176, 102), (210, 148), (20, 20, 20), -1)
        cv2.line(img, (176, 102), (210, 148), (240, 240, 240), 2)
        cv2.line(img, (210, 102), (176, 148), (240, 240, 240), 2)

        sym_res = sym_fn(img)
        self.assertEqual(sym_res["metrics"]["anomaly_side"], "right")
        self.assertTrue(sym_res["metrics"]["reliable"])

        # Purely symmetric image without clear side difference must be marked ambiguous_side / unreliable
        sym_only = np.full((256, 256, 3), 210, dtype=np.uint8)
        for x in (32, 64, 96):
            cv2.rectangle(sym_only, (x, 40), (x + 16, 210), (100, 100, 100), 2)
            mx = 256 - x - 16
            cv2.rectangle(sym_only, (mx, 40), (mx + 16, 210), (100, 100, 100), 2)
        amb_res = sym_fn(sym_only)
        self.assertFalse(amb_res["metrics"]["reliable"])
        self.assertEqual(amb_res["metrics"]["status"], "ambiguous_side")

        # Verify noise rejection & CLIP-primary contracts in web_app.py
        self.assertIn("noise_or_unstructured", web_src)
        self.assertIn("strict_passed = bool(clip_matched)", web_src)
        self.assertIn("_require_admin_access(request)", web_src)
        self.assertIn("/api/campaigns/session/{session_id}/hint", web_src)

        # If FastAPI is available, also run end-to-end noise rejection on WebPuzzleService
        try:
            import web_app
        except Exception:
            return
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(42)
            noise = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
            noise_path = Path(tmp) / "noise.png"
            cv2.imwrite(str(noise_path), noise)

            svc = web_app.PuzzleWebService(
                geometry_only=True,
                outputs_dir=Path(tmp) / "outputs",
            )
            ver = svc.verify_checkin_geometry(image_path=noise_path, expected_mode="circle")
            self.assertFalse(ver["strict_passed"])
            self.assertEqual(ver["geometry_status"], "noise_or_unstructured")

    def test_audit3_circle_moon_gate_rejected_fast_and_zero_runtime_asserts(self) -> None:
        import time
        import cv2
        from src.geometry_analyzers import analyze_circle_angle
        from src.vision_models import detect_opencv_lines

        # 1. Pointerless garden moon gate must be rejected quickly without fabricating a shift
        moon_gate = ROOT / "data" / "images" / "circle" / "circle_cn_019.jpg"
        if moon_gate.is_file():
            img = cv2.imread(str(moon_gate))
            t0 = time.perf_counter()
            metrics = analyze_circle_angle(img, detect_opencv_lines(img))["metrics"]
            dt = time.perf_counter() - t0
            self.assertLess(dt, 2.5)
            self.assertFalse(metrics["reliable"])
            self.assertIsNone(metrics["caesar_shift"])

        # 2. Zero runtime `assert` statements in src/ciphers/ so `python -O` never skips checks
        for py_file in (ROOT / "src" / "ciphers").glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(assert_nodes, [], f"Found runtime assert in {py_file.name}")

    def test_audit3_official_mode_enforce_geofence(self) -> None:
        import os
        import sys
        import types

        injected_stub = False
        if "fastapi" not in sys.modules:
            stub = types.ModuleType("fastapi")

            class _HTTPException(Exception):
                def __init__(self, status_code: int = 400, detail: str = "") -> None:
                    super().__init__(detail)
                    self.status_code = status_code
                    self.detail = detail

            stub.HTTPException = _HTTPException  # type: ignore[attr-defined]
            sys.modules["fastapi"] = stub
            injected_stub = True

        prev_env = os.environ.get("CITY_GEO_ENFORCE_GEOFENCE")
        os.environ["CITY_GEO_ENFORCE_GEOFENCE"] = "1"
        try:
            from src.campaign_manager import CampaignManager

            with tempfile.TemporaryDirectory() as tmp:
                mgr = CampaignManager(
                    campaigns_dir=ROOT / "data" / "campaigns",
                    outputs_dir=Path(tmp),
                )
                cid = mgr.list_campaigns()[0]["campaign_id"]
                off_sess = mgr.start_session(cid, "围栏测试队", session_mode="official")
                dummy_img = Path(tmp) / "real.jpg"
                dummy_img.write_bytes(b"\xff\xd8\xff\xd9")

                class _OkSvc:
                    def verify_checkin_geometry(self, **kwargs):
                        return {"strict_passed": True, "passed": True, "clip_predicted_mode": "grid"}

                    def generate_puzzle(self, **kwargs):
                        return {"puzzle_id": "pid_geo_1", "card_url": "/outputs/pid_geo_1.html", "mode": "grid"}

                svc = _OkSvc()
                res_missing = mgr.checkin_stage(
                    off_sess["session_id"],
                    puzzle_service=svc,
                    image_path=dummy_img,
                    source_rel_path="real.jpg",
                )
                self.assertFalse(res_missing["passed"])
                self.assertIn("地理围栏", res_missing["reason"])

                res_far = mgr.checkin_stage(
                    off_sess["session_id"],
                    puzzle_service=svc,
                    image_path=dummy_img,
                    source_rel_path="real.jpg",
                    user_lat=0.0,
                    user_lng=0.0,
                )
                self.assertFalse(res_far["passed"])
                self.assertIn("地理围栏", res_far["reason"])
        finally:
            if prev_env is None:
                os.environ.pop("CITY_GEO_ENFORCE_GEOFENCE", None)
            else:
                os.environ["CITY_GEO_ENFORCE_GEOFENCE"] = prev_env
            if injected_stub:
                sys.modules.pop("fastapi", None)


if __name__ == "__main__":
    unittest.main()
