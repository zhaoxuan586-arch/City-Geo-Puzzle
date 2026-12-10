#!/usr/bin/env python3
"""Zero-dependency CLI bridge for OpenClaw (小龙虾) to control City Geo Puzzle on Jetson Orin Nano / Mac.

Uses only the Python 3 standard library so it works inside any OpenClaw agent sandbox
without needing the project's virtualenv activated.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

DEFAULT_API_URL = os.environ.get("CITY_GEO_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _resolve_admin_token(explicit: str | None = None) -> str:
    if explicit is not None and explicit.strip():
        return explicit.strip()
    return os.environ.get("CITY_GEO_ADMIN_TOKEN", "").strip()


def _request_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    timeout: float = 120.0,
    admin_token: str | None = None,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
    data: bytes | None = None
    headers = {"Accept": "application/json"}
    token = _resolve_admin_token(admin_token)
    if token:
        headers["X-Admin-Token"] = token
    if json_body is not None:
        data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"status": "ok"}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body)
        except Exception:
            detail = body
        return {"ok": False, "error": f"HTTP {exc.code}", "detail": detail, "url": url}
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "url": url,
            "hint": "请确认 Orin/本机服务已启动（bash deploy/run_orin.sh 或 ./run_web.sh）且端口可达。",
        }


def _multipart_post(
    base_url: str,
    path: str,
    *,
    fields: dict[str, str],
    file_field: str | None = None,
    file_path: Path | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    boundary = f"----CityGeoBridge{uuid.uuid4().hex}"
    chunks: list[bytes] = []

    for k, v in fields.items():
        if v is None:
            continue
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(f"{v}\r\n".encode("utf-8"))

    if file_field and file_path is not None:
        fp = Path(file_path).expanduser().resolve()
        if not fp.is_file():
            return {"ok": False, "error": f"图片文件不存在: {fp}"}
        ctype = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{file_field}"; filename="{fp.name}"\r\n'.encode("utf-8")
        )
        chunks.append(f"Content-Type: {ctype}\r\n\r\n".encode("utf-8"))
        chunks.append(fp.read_bytes())
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)

    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"status": "ok"}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(err_body)
        except Exception:
            detail = err_body
        return {"ok": False, "error": f"HTTP {exc.code}", "detail": detail, "url": url}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "url": url}


def _capture_camera(out_path: Path, camera_index: int) -> dict[str, Any]:
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = f"/dev/video{camera_index}"

    # 1. Try OpenCV if available in current Python
    try:
        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(camera_index)
        try:
            if cap.isOpened():
                # Warm up a few frames for auto-exposure
                frame = None
                for _ in range(5):
                    ok, f = cap.read()
                    if ok and f is not None:
                        frame = f
                if frame is not None and cv2.imwrite(str(out_path), frame):
                    h, w = frame.shape[:2]
                    return {"ok": True, "backend": "opencv", "image": str(out_path), "width": w, "height": h}
        finally:
            cap.release()
    except Exception:
        pass

    # 2. Fallback to fswebcam (common on Jetson Linux)
    if shutil.which("fswebcam"):
        proc = subprocess.run(
            ["fswebcam", "-d", device, "-r", "1280x720", "--no-banner", str(out_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and out_path.is_file():
            return {"ok": True, "backend": "fswebcam", "image": str(out_path), "device": device}

    # 3. Fallback to ffmpeg
    if shutil.which("ffmpeg") and Path(device).exists():
        proc = subprocess.run(
            ["ffmpeg", "-y", "-f", "v4l2", "-i", device, "-frames:v", "1", str(out_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and out_path.is_file():
            return {"ok": True, "backend": "ffmpeg", "image": str(out_path), "device": device}

    return {
        "ok": False,
        "error": f"未能从摄像头 {camera_index} ({device}) 抓拍图像",
        "hint": "请确认 USB 摄像头已插好，或直接传入本地照片路径给 generate / campaign-checkin。",
    }


def _absolutize_urls(payload: dict[str, Any], base_url: str) -> dict[str, Any]:
    base = base_url.rstrip("/")
    for key in ("card_url", "diagnostic_url", "glyph_overlay_url", "source_url"):
        val = payload.get(key)
        if isinstance(val, str) and val.startswith("/"):
            payload[f"{key}_full"] = f"{base}{val}"
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenClaw (小龙虾) <-> 城隅几何眼 (Orin Nano) 桥接工具")
    parser.add_argument("--url", type=str, default=DEFAULT_API_URL, help=f"服务端地址（默认 {DEFAULT_API_URL}）")
    parser.add_argument("--admin-token", type=str, default=None, help="管理员令牌（默认读取 CITY_GEO_ADMIN_TOKEN）")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="检查 Orin 视觉服务、LoRA 与典籍库状态")
    sub.add_parser("ciphers", help="列出全部可用解密玩法")
    sub.add_parser("campaigns", help="列出全部城市定向路线")
    sub.add_parser("last-event", help="获取最近一次队伍完赛事件与外设触发状态")

    p_cap = sub.add_parser("capture", help="从 Orin USB 摄像头现场抓拍一张照片")
    p_cap.add_argument("--out", type=str, default="/tmp/orin_capture.jpg", help="保存路径")
    p_cap.add_argument("--camera", type=int, default=int(os.environ.get("CAMERA_INDEX", "0")), help="摄像头编号")

    p_gen = sub.add_parser("generate", help="上传照片或使用样例图实时生成谜题卡")
    p_gen.add_argument("--image", type=str, default=None, help="本地照片路径")
    p_gen.add_argument("--sample", type=str, default=None, help="内置样例路径，如 data/images/grid/grid_001.jpg")
    p_gen.add_argument("--mode", type=str, default="auto", help="auto|grid|symmetry|circle|perspective|glyph")
    p_gen.add_argument("--cipher", type=str, default="photo_native", help="玩法名称，默认 photo_native")
    p_gen.add_argument("--difficulty", type=str, default="normal", help="normal|hard|mastermind")
    p_gen.add_argument("--genre", type=str, default="all", help="典籍风格过滤")
    p_gen.add_argument("--secret", type=str, default=None, help="自定义密码答案")

    p_ver = sub.add_parser("verify", help="校验玩家提交的谜题答案")
    p_ver.add_argument("--puzzle-id", type=str, required=True)
    p_ver.add_argument("--answer", type=str, required=True)

    p_cs = sub.add_parser("campaign-start", help="为队伍开启一场城市定向闯关")
    p_cs.add_argument("--campaign-id", type=str, default="sjtu_geometry_hunt")
    p_cs.add_argument("--team", type=str, required=True, help="参赛队名")

    p_cst = sub.add_parser("campaign-status", help="查询队伍当前定向进度与碎片")
    p_cst.add_argument("--session-id", type=str, required=True)

    p_cc = sub.add_parser("campaign-checkin", help="上传现场照片执行当前点位视觉打卡验真")
    p_cc.add_argument("--session-id", type=str, required=True)
    p_cc.add_argument("--image", type=str, default=None, help="现场照片路径")
    p_cc.add_argument("--sample", type=str, default=None, help="样例图路径")
    p_cc.add_argument("--lenient", action="store_true", help="演示宽容模式")

    p_csol = sub.add_parser("campaign-solve", help="提交当前定向关卡或终极关答案")
    p_csol.add_argument("--session-id", type=str, required=True)
    p_csol.add_argument("--answer", type=str, required=True)
    p_csol.add_argument("--hints-used", type=int, default=0)

    p_lb = sub.add_parser("leaderboard", help="查询定向路线实时排行榜")
    p_lb.add_argument("--campaign-id", type=str, default="sjtu_geometry_hunt")

    p_dev = sub.add_parser("trigger-device", help="手动触发 Orin 连接的物理外设反馈")
    p_dev.add_argument("--team", type=str, default="探索小队")
    p_dev.add_argument("--message", type=str, default="")
    p_dev.add_argument("--mode", type=str, default="", help="覆盖 DEVICE_TRIGGER_MODE，如 log,tts")
    p_dev.add_argument("--async-mode", action="store_true", help="后台异步派发外设动作，立即返回")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    url = args.url.rstrip("/")

    if args.command == "health":
        res = _request_json(url, "/api/health")
    elif args.command == "ciphers":
        res = _request_json(url, "/api/ciphers")
    elif args.command == "campaigns":
        res = _request_json(url, "/api/campaigns")
    elif args.command == "last-event":
        res = _request_json(url, "/api/agent/last-event")
    elif args.command == "capture":
        res = _capture_camera(Path(args.out), args.camera)
    elif args.command == "generate":
        fields: dict[str, str] = {
            "mode": args.mode,
            "cipher": args.cipher,
            "difficulty": args.difficulty,
            "genre": args.genre,
            "full_diagnostic": "true",
        }
        if args.secret:
            fields["secret"] = args.secret
        if args.sample:
            fields["sample_path"] = args.sample
            res = _multipart_post(url, "/api/generate", fields=fields)
        elif args.image:
            res = _multipart_post(url, "/api/generate", fields=fields, file_field="file", file_path=Path(args.image))
        else:
            res = {"ok": False, "error": "请提供 --image <照片路径> 或 --sample <样例路径>"}
        if isinstance(res, dict):
            _absolutize_urls(res, url)
    elif args.command == "verify":
        res = _request_json(
            url,
            "/api/verify",
            method="POST",
            json_body={"puzzle_id": args.puzzle_id, "answer": args.answer},
        )
    elif args.command == "campaign-start":
        cid = urllib.parse.quote(args.campaign_id, safe="")
        res = _request_json(
            url,
            f"/api/campaigns/{cid}/start",
            method="POST",
            json_body={"team_name": args.team},
        )
    elif args.command == "campaign-status":
        sid = urllib.parse.quote(args.session_id, safe="")
        res = _request_json(url, f"/api/campaigns/session/{sid}")
    elif args.command == "campaign-checkin":
        sid = urllib.parse.quote(args.session_id, safe="")
        fields = {"lenient": "true" if args.lenient else "false"}
        if args.sample:
            fields["sample_path"] = args.sample
            res = _multipart_post(url, f"/api/campaigns/session/{sid}/checkin", fields=fields)
        elif args.image:
            res = _multipart_post(
                url,
                f"/api/campaigns/session/{sid}/checkin",
                fields=fields,
                file_field="file",
                file_path=Path(args.image),
            )
        else:
            res = {"ok": False, "error": "请提供 --image <现场照片> 或 --sample <样例路径>"}
        if isinstance(res, dict):
            _absolutize_urls(res, url)
    elif args.command == "campaign-solve":
        sid = urllib.parse.quote(args.session_id, safe="")
        res = _request_json(
            url,
            f"/api/campaigns/session/{sid}/solve",
            method="POST",
            json_body={"answer": args.answer, "hints_used": args.hints_used},
        )
    elif args.command == "leaderboard":
        cid = urllib.parse.quote(args.campaign_id, safe="")
        res = _request_json(url, f"/api/campaigns/{cid}/leaderboard")
    elif args.command == "trigger-device":
        body: dict[str, Any] = {"team_name": args.team, "event": "openclaw_trigger"}
        if args.message:
            body["message"] = args.message
        if args.mode:
            body["mode"] = args.mode
        if getattr(args, "async_mode", False):
            body["async_mode"] = True
        res = _request_json(
            url,
            "/api/device/trigger",
            method="POST",
            json_body=body,
            admin_token=getattr(args, "admin_token", None),
        )
    else:
        res = {"ok": False, "error": f"Unknown command: {args.command}"}

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok", True) is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())
