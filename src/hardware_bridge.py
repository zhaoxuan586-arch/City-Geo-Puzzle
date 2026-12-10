"""Pluggable hardware & OpenClaw event bridge for City Geo Puzzle.

Invoked automatically by CampaignManager (via CAMPAIGN_COMPLETE_CMD) when a team
finishes an orienteering campaign, or manually via HTTP (/api/device/trigger) and
OpenClaw Skill (claw_bridge.py trigger-device).

Supported modes in DEVICE_TRIGGER_MODE (comma-separated, e.g. "log,tts,webhook"):
  - log / mock      : Append JSONL audit record & update last_device_trigger.json (always enabled)
  - tts             : Local voice broadcast (macOS `say` / Linux `espeak-ng` / `espeak` / `spd-say`)
  - thermal_printer : Write ESC/POS commemorative ticket to THERMAL_PRINTER_DEV + save text preview
  - serial_arm      : Send single-action trigger command (e.g. STAMP\\n) to USB serial robot arm/MCU
  - webhook         : HTTP JSON POST to DEVICE_WEBHOOK_URL and/or OPENCLAW_WEBHOOK_URL
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any
import urllib.request

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_STATE_DIR = ROOT_DIR / "outputs" / "campaigns"
_LOG_LOCK = threading.Lock()


def _parse_timeout_env(name: str, default: float, *, minimum: float = 0.2) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as fp:
            tmp = Path(fp.name)
            fp.write(text.encode("utf-8"))
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _parse_modes(raw: str | None) -> list[str]:
    text = (raw if raw is not None else os.environ.get("DEVICE_TRIGGER_MODE", "log")).strip()
    if not text:
        return ["log"]
    seen: list[str] = []
    for part in text.replace(";", ",").split(","):
        m = part.strip().lower()
        if m == "mock":
            m = "log"
        if m and m not in seen:
            seen.append(m)
    if "log" not in seen:
        seen.insert(0, "log")
    return seen


def _format_announcement(event: dict[str, Any]) -> str:
    custom = str(event.get("message") or "").strip()
    if custom:
        return custom
    team = str(event.get("team_name") or "探索小队").strip()
    title = str(event.get("campaign_title") or "城市几何定向").strip()
    score = event.get("score")
    rank = event.get("rank")
    frags = "".join(str(x) for x in (event.get("fragments") or []))
    parts = [f"恭喜{team}顺利通关{title}！"]
    if frags:
        parts.append(f"已集齐全部碎片：{frags}。")
    if score is not None:
        parts.append(f"最终得分 {score} 分")
    if rank is not None:
        parts.append(f"当前排名第 {rank} 名。")
    return "".join(parts)


def _format_ticket_text(event: dict[str, Any]) -> str:
    team = str(event.get("team_name") or "探索小队")
    title = str(event.get("campaign_title") or "城隅几何眼 · 城市定向")
    score = event.get("score", "-")
    rank = event.get("rank", "-")
    elapsed = event.get("elapsed_sec", "-")
    frags = " ".join(f"[{c}]" for c in (event.get("fragments") or [])) or "[完赛]"
    ts = str(event.get("timestamp") or _now_iso())
    custom = str(event.get("message") or "").strip()
    lines = [
        "================================",
        "   城隅几何眼 · 定向通关纪念票",
        "================================",
        f"路线: {title}",
        f"队名: {team}",
        f"碎片: {frags}",
        f"得分: {score}   排名: #{rank}",
        f"用时: {elapsed}s",
        f"时间: {ts}",
    ]
    if custom:
        lines.append("--------------------------------")
        lines.append(custom)
    lines.extend(
        [
            "--------------------------------",
            "以几何之眼，丈量城市与校园的诗意秩序",
            "  Powered by Orin Nano + OpenClaw",
            "================================",
            "",
        ]
    )
    return "\n".join(lines)


def _run_tts(message: str) -> dict[str, Any]:
    system = platform.system().lower()
    cmd: list[str] | None = None
    if system == "darwin" and shutil.which("say"):
        voice = os.environ.get("TTS_VOICE_MAC", "").strip()
        cmd = ["say", "-v", voice, message] if voice else ["say", message]
    else:
        for candidate, base_args in (
            ("espeak-ng", ["espeak-ng", "-v", "zh", message]),
            ("espeak", ["espeak", "-v", "zh", message]),
            ("spd-say", ["spd-say", message]),
        ):
            if shutil.which(candidate):
                cmd = base_args
                break
    if cmd is None:
        return {"ok": False, "skipped": True, "detail": "未检测到系统 TTS 语音引擎 (say/espeak-ng/spd-say)"}
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": True, "backend": cmd[0], "message": message}
    except Exception as exc:
        return {"ok": False, "detail": f"TTS 启动失败: {exc}"}


def _run_thermal_printer(event: dict[str, Any], state_dir: Path) -> dict[str, Any]:
    ticket_text = _format_ticket_text(event)
    preview_path = state_dir / "last_ticket.txt"
    _atomic_write_text(preview_path, ticket_text)

    dev_path = os.environ.get("THERMAL_PRINTER_DEV", "").strip()
    if not dev_path:
        for auto_dev in ("/dev/usb/lp0", "/dev/usb/lp1"):
            if Path(auto_dev).exists():
                dev_path = auto_dev
                break

    if not dev_path or not Path(dev_path).exists():
        return {
            "ok": True,
            "printed": False,
            "preview_path": str(preview_path),
            "detail": "未检测到热敏打印机设备节点，已保存小票预览文件",
        }

    # Standard ESC/POS init + GB18030 text + feed + partial cut
    esc_init = b"\x1b@"
    esc_feed_cut = b"\n\n\n\x1dV\x42\x00"
    payload = esc_init + ticket_text.encode("gb18030", errors="replace") + esc_feed_cut
    try:
        with open(dev_path, "wb") as fp:
            fp.write(payload)
            fp.flush()
        return {"ok": True, "printed": True, "device": dev_path, "preview_path": str(preview_path)}
    except Exception as exc:
        return {"ok": False, "printed": False, "device": dev_path, "preview_path": str(preview_path), "detail": str(exc)}


def _run_serial_arm(event: dict[str, Any]) -> dict[str, Any]:
    port = os.environ.get("SERIAL_ARM_PORT", "").strip()
    baud = int(os.environ.get("SERIAL_ARM_BAUD", "115200") or "115200")
    cmd_str = os.environ.get("SERIAL_ARM_CMD", "STAMP\\n").encode("utf-8").decode("unicode_escape")
    if not port:
        for candidate in ("/dev/ttyUSB0", "/dev/ttyACM0"):
            if Path(candidate).exists():
                port = candidate
                break
    if not port or not Path(port).exists():
        return {"ok": False, "skipped": True, "detail": "未检测到串口机械臂/单片机设备 (请设置 SERIAL_ARM_PORT)"}

    try:
        import serial  # type: ignore[import-not-found]

        with serial.Serial(port, baudrate=baud, timeout=2, write_timeout=2) as ser:
            ser.write(cmd_str.encode("utf-8"))
            ser.flush()
        return {"ok": True, "port": port, "baud": baud, "command": repr(cmd_str), "backend": "pyserial"}
    except ImportError:
        try:
            with open(port, "wb") as fp:
                fp.write(cmd_str.encode("utf-8"))
                fp.flush()
            return {"ok": True, "port": port, "command": repr(cmd_str), "backend": "raw_write"}
        except Exception as exc:
            return {"ok": False, "port": port, "detail": f"串口写入失败 (建议安装 pyserial): {exc}"}
    except Exception as exc:
        return {"ok": False, "port": port, "detail": f"串口机械臂触发失败: {exc}"}


def _run_webhooks(event: dict[str, Any], *, timeout_sec: float | None = None) -> dict[str, Any]:
    urls: list[str] = []
    for key in ("DEVICE_WEBHOOK_URL", "OPENCLAW_WEBHOOK_URL"):
        val = os.environ.get(key, "").strip()
        if val and val not in urls:
            urls.append(val)
    if not urls:
        return {"ok": False, "skipped": True, "detail": "未配置 DEVICE_WEBHOOK_URL 或 OPENCLAW_WEBHOOK_URL"}

    req_timeout = (
        max(0.2, float(timeout_sec))
        if timeout_sec is not None
        else _parse_timeout_env("DEVICE_WEBHOOK_TIMEOUT_SEC", 5.0)
    )
    body = json.dumps(event, ensure_ascii=False).encode("utf-8")
    deliveries: list[dict[str, Any]] = []
    all_ok = True
    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                deliveries.append({"url": url, "ok": True, "status_code": int(resp.status)})
        except Exception as exc:
            all_ok = False
            deliveries.append({"url": url, "ok": False, "detail": str(exc)})
    return {"ok": all_ok, "deliveries": deliveries}


def _execute_external_mode(
    mode: str,
    enriched: dict[str, Any],
    announcement: str,
    state_dir: Path,
    webhook_timeout: float,
) -> dict[str, Any]:
    if mode == "tts":
        return _run_tts(announcement)
    if mode == "thermal_printer":
        return _run_thermal_printer(enriched, state_dir)
    if mode == "serial_arm":
        return _run_serial_arm(enriched)
    if mode in ("webhook", "http_device"):
        return _run_webhooks(enriched, timeout_sec=webhook_timeout)
    return {"ok": False, "skipped": True, "detail": f"未知外设模式: {mode}"}


def dispatch_device_trigger(
    event: dict[str, Any],
    *,
    modes: str | None = None,
    state_dir: Path = DEFAULT_STATE_DIR,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Execute configured hardware/AI bridge actions with per-mode timeout isolation and persist audit logs."""
    state_dir = Path(state_dir).resolve()
    state_dir.mkdir(parents=True, exist_ok=True)

    active_modes = _parse_modes(modes)
    mode_timeout = (
        max(0.1, float(timeout_sec))
        if timeout_sec is not None
        else _parse_timeout_env("DEVICE_TRIGGER_TIMEOUT_SEC", 5.0)
    )
    webhook_timeout = min(mode_timeout, _parse_timeout_env("DEVICE_WEBHOOK_TIMEOUT_SEC", mode_timeout))

    enriched = dict(event)
    enriched.setdefault("event", "manual_trigger")
    enriched.setdefault("timestamp", _now_iso())
    announcement = _format_announcement(enriched)
    enriched["announcement"] = announcement

    results: dict[str, Any] = {}
    external_modes: list[tuple[str, str]] = []
    for mode in active_modes:
        if mode == "log":
            results["log"] = {"ok": True}
        elif mode in ("tts", "thermal_printer", "serial_arm", "webhook", "http_device"):
            result_key = "webhook" if mode == "http_device" else mode
            external_modes.append((mode, result_key))
        else:
            results[mode] = {"ok": False, "skipped": True, "detail": f"未知外设模式: {mode}"}

    if external_modes:
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=min(4, len(external_modes)),
            thread_name_prefix="hw-bridge",
        )
        future_map = {
            executor.submit(_execute_external_mode, mode, enriched, announcement, state_dir, webhook_timeout): result_key
            for mode, result_key in external_modes
        }
        try:
            done, not_done = concurrent.futures.wait(future_map.keys(), timeout=mode_timeout)
            for fut in done:
                key = future_map[fut]
                try:
                    results[key] = fut.result()
                except Exception as exc:
                    results[key] = {"ok": False, "detail": str(exc)}
            for fut in not_done:
                key = future_map[fut]
                fut.cancel()
                results[key] = {
                    "ok": False,
                    "timeout": True,
                    "detail": f"外设响应超时 (>{mode_timeout:.1f}s)",
                }
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    record = {
        "triggered_at": _now_iso(),
        "modes": active_modes,
        "event": enriched,
        "results": results,
    }
    log_path = state_dir / "hardware_trigger_log.jsonl"
    last_path = state_dir / "last_device_trigger.json"
    with _LOG_LOCK:
        with open(log_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
        _atomic_write_text(last_path, json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


def dispatch_device_trigger_async(
    event: dict[str, Any],
    *,
    modes: str | None = None,
    state_dir: Path = DEFAULT_STATE_DIR,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Fire-and-forget hardware dispatch on a background daemon thread."""
    active_modes = _parse_modes(modes)
    enriched = dict(event)
    enriched.setdefault("event", "manual_trigger")
    enriched.setdefault("timestamp", _now_iso())
    enriched["announcement"] = _format_announcement(enriched)

    def _worker() -> None:
        try:
            dispatch_device_trigger(enriched, modes=modes, state_dir=state_dir, timeout_sec=timeout_sec)
        except Exception:
            pass

    thread = threading.Thread(target=_worker, name="hw-bridge-async", daemon=True)
    thread.start()
    return {
        "ok": True,
        "accepted": True,
        "async": True,
        "queued_at": _now_iso(),
        "modes": active_modes,
        "event": enriched,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="城隅几何眼 · 物理外设与 OpenClaw 事件桥接器")
    parser.add_argument("--event-file", type=str, default=None, help="事件 JSON 文件路径（默认读 CAMPAIGN_EVENT_FILE）")
    parser.add_argument("--mode", type=str, default=None, help="覆盖 DEVICE_TRIGGER_MODE，如 log,tts,webhook")
    parser.add_argument("--test", action="store_true", help="发送一条自测事件")
    parser.add_argument("--team", type=str, default="交大几何探索队", help="自测队名")
    parser.add_argument("--message", type=str, default="", help="自定义播报/打印内容")
    parser.add_argument("--state-dir", type=str, default=str(DEFAULT_STATE_DIR), help="日志输出目录")
    args = parser.parse_args(argv)

    event_path_str = args.event_file or os.environ.get("CAMPAIGN_EVENT_FILE", "").strip()
    event: dict[str, Any]
    if event_path_str and Path(event_path_str).is_file():
        event = json.loads(Path(event_path_str).read_text(encoding="utf-8"))
    elif args.test or args.message:
        event = {
            "event": "device_self_test" if args.test else "manual_trigger",
            "timestamp": _now_iso(),
            "campaign_title": "寻迹交大 · 几何诗境",
            "team_name": args.team,
            "rank": 1,
            "score": 980,
            "elapsed_sec": 312.5,
            "fragments": ["思", "源", "致", "远"],
            "message": args.message,
        }
    else:
        event = {
            "event": "campaign_completed",
            "timestamp": _now_iso(),
            "team_name": os.environ.get("CAMPAIGN_TEAM_NAME", "探索小队"),
            "score": int(os.environ.get("CAMPAIGN_SCORE", "0") or "0"),
        }

    if args.message:
        event["message"] = args.message

    result = dispatch_device_trigger(event, modes=args.mode, state_dir=Path(args.state_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
