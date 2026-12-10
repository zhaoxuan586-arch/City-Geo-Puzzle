"""Lightweight local FastAPI + Uvicorn web workbench for City Geo Puzzle."""
from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict, deque
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
import logging
import os
from pathlib import Path
import queue
import secrets
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import uuid
import warnings

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.campaign_manager import CampaignManager, DEFAULT_CAMPAIGNS_DIR
from src.pipeline import (
    AnalysisConfig,
    CHECKIN_PROMPTS,
    MAX_IMAGE_PIXELS,
    PROMPTS,
    atomic_write,
    build_classification_payload,
    load_photo,
    run_geometry_pipeline,
)
from src.ciphers import (
    ALL_CIPHERS,
    ALL_REGISTERED_CIPHERS,
    CIPHER_REGISTRY,
    FULL_CIPHER_REGISTRY,
    GRAND_SYNTHESIS_REGISTRY,
    PHOTO_NATIVE_REGISTRY,
    PUZZLE_HUNT_REGISTRY,
    compute_depth_strata_features,
    estimate_symmetry_axis_x,
    get_cipher,
)
from src.geometry_analyzers import (
    analyze_circle_angle,
    analyze_grid,
    analyze_perspective,
    analyze_symmetry,
)
from src.glyph_matcher import match_chinese_glyph, render_glyph_overlay
from src.mode_arbitrator import arbitrate_geometry_mode
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import (
    build_puzzle_from_analysis,
    load_literature_kb,
    match_literature,
    verify_puzzle_answer,
)
from src.vision_models import VisionModels, detect_opencv_lines
from src.visualizer import make_diagnostic

logger = logging.getLogger("city_geo_puzzle.web")

ROOT_DIR = Path(__file__).resolve().parent
DATA_IMAGES_DIR = ROOT_DIR / "data" / "images"
DEFAULT_OUTPUTS_DIR = ROOT_DIR / "outputs"
WEB_INDEX_PATH = ROOT_DIR / "src" / "web" / "index.html"
WEB_STATIC_DIR = ROOT_DIR / "src" / "web" / "static"
WEB_MANIFEST_PATH = ROOT_DIR / "src" / "web" / "manifest.webmanifest"
WEB_SW_PATH = ROOT_DIR / "src" / "web" / "sw.js"
LORA_ROOT_DIR = ROOT_DIR / "checkpoints" / "cn_clip_geo_lora"

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
ALLOWED_MODES = ("auto", "grid", "circle", "symmetry", "perspective", "glyph")

MODE_TITLES = {
    "puzzle_hunt": "解谜工坊 (Puzzle Hunt)",
    "grand_synthesis": "全维综合档案 (Grand Synthesis)",
    "photo_native": "实景画布模式 (Photo-Native)",
    "grid": "网格模式",
    "circle": "圆环模式",
    "symmetry": "对称模式",
    "perspective": "透视模式",
    "glyph": "象形字模式",
    "dual_geo": "一图双关模式 (Dual-Geo)",
    "mastermind": "高阶侦探级 (Mastermind)",
}

GENRE_LABELS = {
    "classical_poetry": "古典诗词",
    "mystery": "推理悬疑",
    "scifi_modern": "科幻现代",
    "architecture_math": "建筑几何",
    "world_literature": "世界文学",
}

GENRE_ALIASES = {
    "all": None,
    "全部": None,
    "": None,
    "古风": "classical_poetry",
    "古典": "classical_poetry",
    "诗词": "classical_poetry",
    "classical_poetry": "classical_poetry",
    "推理": "mystery",
    "悬疑": "mystery",
    "mystery": "mystery",
    "科幻": "scifi_modern",
    "现代": "scifi_modern",
    "scifi_modern": "scifi_modern",
    "建筑": "architecture_math",
    "几何": "architecture_math",
    "architecture_math": "architecture_math",
    "世界文学": "world_literature",
    "文学": "world_literature",
    "world_literature": "world_literature",
}

SAMPLE_CATEGORY_QUOTA = (
    ("grid", "网格立面", 2),
    ("circle", "圆环穹顶", 2),
    ("symmetry", "中轴对称", 1),
    ("perspective", "纵深透视", 1),
)


def discover_latest_lora(lora_root: Path = LORA_ROOT_DIR) -> Path | None:
    """Find the most recent complete LoRA adapter under `checkpoints/cn_clip_geo_lora/run-*/adapter`."""
    if not lora_root.is_dir():
        return None
    candidates: list[tuple[float, str, Path]] = []
    for run_dir in lora_root.glob("run-*"):
        adapter_dir = run_dir / "adapter"
        cfg = adapter_dir / "adapter_config.json"
        weights = adapter_dir / "adapter_model.safetensors"
        if cfg.is_file() and weights.is_file() and weights.stat().st_size > 0:
            candidates.append((weights.stat().st_mtime, run_dir.name, adapter_dir))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _load_lora_multilabel_meta(lora_path: Path | None) -> tuple[bool, float]:
    """Read multilabel flag and cosine margin from adapter training_metadata.json."""
    if lora_path is None:
        return False, 0.24
    meta_path = lora_path / "training_metadata.json"
    if not meta_path.is_file():
        return False, 0.24
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return bool(meta.get("multilabel", False)), float(meta.get("multilabel_margin", 0.24))
    except Exception:
        return False, 0.24


def resolve_device_label(requested: str = "auto") -> str:
    """Resolve effective compute device string without crashing if torch is absent."""
    try:
        from src.device_utils import choose_device

        return str(choose_device(requested))
    except Exception:
        return "cpu" if requested == "auto" else str(requested)


def resolve_genre(raw_genre: str | None) -> str | None:
    if raw_genre is None:
        return None
    cleaned = str(raw_genre).strip()
    if cleaned in GENRE_ALIASES:
        return GENRE_ALIASES[cleaned]
    lowered = cleaned.lower()
    if lowered in GENRE_ALIASES:
        return GENRE_ALIASES[lowered]
    return cleaned if cleaned in GENRE_LABELS else None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


LOCAL_ADMIN_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
MAX_VERIFY_ANSWER_CHARS = 2000
MAX_VERIFY_PAYLOAD_BYTES = 65536


def _parse_int_env(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _parse_float_env(name: str, default: float, *, minimum: float = 0.1) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _admin_token_configured() -> bool:
    return bool(os.environ.get("CITY_GEO_ADMIN_TOKEN", "").strip())


def _localhost_admin_override_enabled() -> bool:
    raw = os.environ.get("CITY_GEO_ALLOW_LOCALHOST_ADMIN", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _has_proxy_headers(request: Request) -> bool:
    return bool(
        (request.headers.get("X-Forwarded-For") or "").strip()
        or (request.headers.get("X-Real-IP") or "").strip()
        or (request.headers.get("Forwarded") or "").strip()
    )


def _client_ip_key(request: Request) -> str:
    xff = (request.headers.get("X-Forwarded-For") or "").strip()
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    real_ip = (request.headers.get("X-Real-IP") or "").strip()
    if real_ip:
        return real_ip
    return ((request.client.host if request.client else "") or "unknown").strip().lower()


def _extract_admin_token(request: Request) -> str:
    direct = (request.headers.get("X-Admin-Token") or "").strip()
    if direct:
        return direct
    auth = (request.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _require_admin_access(request: Request) -> None:
    """Fail-closed admin guard using CITY_GEO_ADMIN_TOKEN or startup ephemeral token."""
    env_token = os.environ.get("CITY_GEO_ADMIN_TOKEN", "").strip()
    provided = _extract_admin_token(request)
    if env_token:
        if not provided or not hmac.compare_digest(provided, env_token):
            raise HTTPException(
                status_code=403,
                detail="管理接口鉴权失败：请提供有效的 X-Admin-Token 或 Authorization: Bearer 令牌。",
            )
        return

    ephemeral_token = str(getattr(request.app.state, "admin_token", "") or "").strip()
    if ephemeral_token and provided and hmac.compare_digest(provided, ephemeral_token):
        return

    client_host = ((request.client.host if request.client else "") or "").strip().lower()
    if (
        _localhost_admin_override_enabled()
        and not _has_proxy_headers(request)
        and client_host in LOCAL_ADMIN_HOSTS
    ):
        return

    raise HTTPException(
        status_code=403,
        detail="管理接口鉴权失败：请提供 CITY_GEO_ADMIN_TOKEN 或启动时生成的临时管理令牌（X-Admin-Token / Authorization: Bearer）。",
    )


class EndpointRateLimiter:
    """Thread-safe sliding-window rate limiter with consecutive-failure lockout."""

    def __init__(
        self,
        *,
        window_sec: float = 60.0,
        max_requests: int = 30,
        max_failures: int = 8,
        lockout_sec: float = 120.0,
    ) -> None:
        self.window_sec = max(1.0, float(window_sec))
        self.max_requests = max(1, int(max_requests))
        self.max_failures = max(1, int(max_failures))
        self.lockout_sec = max(1.0, float(lockout_sec))
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._failures: dict[tuple[str, str], int] = {}
        self._lockouts: dict[tuple[str, str], float] = {}

    @classmethod
    def from_env(cls) -> "EndpointRateLimiter":
        return cls(
            window_sec=_parse_float_env("ENDPOINT_RATE_WINDOW_SEC", 60.0, minimum=1.0),
            max_requests=_parse_int_env("ENDPOINT_RATE_MAX_REQUESTS", 30, minimum=1),
            max_failures=_parse_int_env("ENDPOINT_RATE_MAX_FAILURES", 8, minimum=1),
            lockout_sec=_parse_float_env("ENDPOINT_RATE_LOCKOUT_SEC", 120.0, minimum=1.0),
        )

    def check(self, scope: str, client_key: str) -> None:
        now = time.monotonic()
        bucket = (scope, client_key)
        with self._lock:
            until = self._lockouts.get(bucket, 0.0)
            if until > now:
                retry_after = max(1, int(until - now + 0.999))
                raise HTTPException(
                    status_code=429,
                    detail=f"连续尝试失败次数过多，已临时锁定，请 {retry_after} 秒后再试。",
                    headers={"Retry-After": str(retry_after)},
                )
            if until > 0.0:
                self._lockouts.pop(bucket, None)
                self._failures.pop(bucket, None)

            q = self._hits.setdefault(bucket, deque())
            cutoff = now - self.window_sec
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(q[0] + self.window_sec - now + 0.999))
                raise HTTPException(
                    status_code=429,
                    detail=f"请求过于频繁，请 {retry_after} 秒后再试。",
                    headers={"Retry-After": str(retry_after)},
                )
            q.append(now)

    def record_failure(self, scope: str, client_key: str) -> None:
        now = time.monotonic()
        bucket = (scope, client_key)
        with self._lock:
            count = self._failures.get(bucket, 0) + 1
            if count >= self.max_failures:
                self._lockouts[bucket] = now + self.lockout_sec
                self._failures[bucket] = 0
            else:
                self._failures[bucket] = count

    def record_success(self, scope: str, client_key: str) -> None:
        bucket = (scope, client_key)
        with self._lock:
            self._failures.pop(bucket, None)
            self._lockouts.pop(bucket, None)


class InferenceLimiter:
    """Outer-route concurrency & queue limiter for heavy visual inference endpoints."""

    def __init__(
        self,
        *,
        max_concurrent: int = 1,
        max_waiting: int = 8,
        queue_timeout_sec: float = 15.0,
    ) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self.max_waiting = max(0, int(max_waiting))
        self.queue_timeout_sec = max(0.1, float(queue_timeout_sec))
        self._sem = threading.BoundedSemaphore(self.max_concurrent)
        self._guard = threading.Lock()
        self._active = 0
        self._waiting = 0
        self._rejected_queue_full = 0
        self._rejected_timeout = 0

    @classmethod
    def from_env(cls) -> "InferenceLimiter":
        return cls(
            max_concurrent=_parse_int_env("MAX_CONCURRENT_INFERENCE", 1, minimum=1),
            max_waiting=_parse_int_env("MAX_INFERENCE_WAITING", 8, minimum=0),
            queue_timeout_sec=_parse_float_env("INFERENCE_QUEUE_TIMEOUT_SEC", 15.0, minimum=0.1),
        )

    @contextlib.contextmanager
    def acquire_slot(self):
        with self._guard:
            if self._sem.acquire(blocking=False):
                self._active += 1
                acquired_immediately = True
            else:
                if self._waiting >= self.max_waiting:
                    self._rejected_queue_full += 1
                    raise HTTPException(
                        status_code=429,
                        detail="当前视觉推理排队已满，请稍后再试。",
                    )
                self._waiting += 1
                acquired_immediately = False

        if not acquired_immediately:
            acquired = self._sem.acquire(timeout=self.queue_timeout_sec)
            with self._guard:
                self._waiting = max(0, self._waiting - 1)
                if acquired:
                    self._active += 1
                else:
                    self._rejected_timeout += 1
            if not acquired:
                raise HTTPException(
                    status_code=503,
                    detail="视觉推理队列繁忙且等待超时，请稍后重试。",
                )

        try:
            yield
        finally:
            with self._guard:
                self._active = max(0, self._active - 1)
            self._sem.release()

    def snapshot(self) -> dict[str, Any]:
        with self._guard:
            return {
                "max_concurrent": self.max_concurrent,
                "max_waiting": self.max_waiting,
                "queue_timeout_sec": self.queue_timeout_sec,
                "active": self._active,
                "waiting": self._waiting,
                "rejected_queue_full": self._rejected_queue_full,
                "rejected_timeout": self._rejected_timeout,
            }


class SafeOutputsStaticFiles(StaticFiles):
    """Serve only allowlisted public cards/images while strictly blocking private keys, certs, logs & JSON."""

    ALLOWED_SUFFIXES = (".html", ".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif", ".css", ".js")
    BLOCKED_SEGMENTS = {"certs", ".private", "sessions", "campaigns", "logs"}

    async def get_response(self, path: str, scope) -> Any:
        norm = str(path or "").strip().replace("\\", "/").lstrip("/")
        parts = [p.lower() for p in norm.split("/") if p]
        lowered = norm.lower()
        if (
            not parts
            or any(p.startswith(".") or p in self.BLOCKED_SEGMENTS for p in parts)
            or not any(lowered.endswith(ext) for ext in self.ALLOWED_SUFFIXES)
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "禁止通过静态目录直接访问私有产物、证书密钥或会话数据。"},
            )
        return await super().get_response(path, scope)


def _rel_url(path: Path | None, root: Path, url_prefix: str) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        rel = path.resolve().relative_to(root.resolve())
        return f"{url_prefix.rstrip('/')}/{rel.as_posix()}"
    except ValueError:
        return None


def _build_coop_links(record: dict[str, Any]) -> dict[str, str] | None:
    """Build split-screen teammate distribution URLs for 2-player asymmetric co-op puzzles."""
    role_a = record.get("role_a_card_url")
    role_b = record.get("role_b_card_url")
    card_url = record.get("card_url")
    if not (role_a and role_b):
        return None
    links: dict[str, str] = {
        "role_a_url": str(role_a),
        "role_b_url": str(role_b),
    }
    if card_url:
        links["single_page_role_a_url"] = f"{card_url}?role=a"
        links["single_page_role_b_url"] = f"{card_url}?role=b"
    return links


def _sanitize_public_puzzle(record: dict[str, Any]) -> dict[str, Any]:
    """Build a frontend-safe summary dict that NEVER leaks plaintext `answer` or `solution_steps`."""
    lit = record.get("literature") or {}
    return {
        "puzzle_id": record.get("puzzle_id"),
        "run_id": record.get("run_id"),
        "riddle_title": record.get("riddle_title"),
        "mode": record.get("mode"),
        "mode_title": MODE_TITLES.get(str(record.get("mode", "")), str(record.get("mode", ""))),
        "cipher": record.get("cipher"),
        "cipher_display_name": record.get("cipher_display_name"),
        "cipher_badge_en": record.get("cipher_badge_en"),
        "difficulty": record.get("difficulty", "normal"),
        "reliable": bool(record.get("reliable", False)),
        "status": record.get("status"),
        "card_url": record.get("card_url"),
        "role_a_card_url": record.get("role_a_card_url"),
        "role_b_card_url": record.get("role_b_card_url"),
        "coop_links": _build_coop_links(record),
        "diagnostic_url": record.get("diagnostic_url"),
        "glyph_overlay_url": record.get("glyph_overlay_url"),
        "source_url": record.get("source_url"),
        "source_path": record.get("source_rel_path"),
        "literature": {
            "id": lit.get("id"),
            "author": lit.get("author"),
            "work": lit.get("work"),
            "excerpt": lit.get("excerpt"),
            "similarity_score": lit.get("similarity_score"),
            "matching_method": lit.get("matching_method"),
            "genre": lit.get("genre"),
        },
        "glyph_match": record.get("glyph_match") or [],
        "classification": record.get("classification"),
        "elapsed_sec": record.get("elapsed_sec"),
        "created_at": record.get("created_at"),
        "warnings": record.get("warnings") or [],
    }


def _analyze_symmetry_opencv_fallback(image_bgr: np.ndarray) -> dict[str, Any]:
    """Lightweight offline bilateral symmetry analyzer (used in geometry_only mode without DINOv2)."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    flipped = np.fliplr(small)
    diff_map = np.abs(small - flipped)
    mad = float(np.mean(diff_map))
    flat_a = small - float(np.mean(small))
    flat_b = flipped - float(np.mean(flipped))
    denom = float(np.linalg.norm(flat_a) * np.linalg.norm(flat_b))
    corr = float(np.sum(flat_a * flat_b) / denom) if denom > 1e-6 else 0.0
    sym_score = float(np.clip(0.55 * max(0.0, corr) + 0.45 * max(0.0, 1.0 - mad * 2.5), 0.0, 1.0))

    bands = [("top", 0, 42), ("middle", 42, 86), ("bottom", 86, 128)]
    best_band = "middle"
    best_val = -1.0
    for name, r0, r1 in bands:
        v = float(np.mean(diff_map[r0:r1, :]))
        if v > best_val:
            best_val = v
            best_band = name
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    asym_struct = diff_map * (0.25 + grad_mag)
    left_asym = float(np.mean(asym_struct[:, :64]))
    right_asym = float(np.mean(asym_struct[:, 64:]))
    side_margin = abs(left_asym - right_asym) / (left_asym + right_asym + 1e-6)
    side_clear = bool(side_margin >= 0.08)
    anomaly_side = "left" if left_asym >= right_asym else "right"

    heatmap_2d = np.clip(diff_map, 0.0, 1.0).astype(np.float32)
    overlay = image_bgr.copy()
    cv2.line(overlay, (w // 2, 0), (w // 2, h), (255, 232, 88), 2)
    base_reliable = bool(sym_score >= 0.48 and float(np.std(gray)) >= 8.0)
    reliable = bool(base_reliable and side_clear)
    status_str = "ok" if reliable else ("ambiguous_side" if base_reliable else "low_symmetry")
    metrics = {
        "status": status_str,
        "reliable": reliable,
        "symmetry_score": round(sym_score, 4),
        "mean_abs_diff": round(mad, 4),
        "anomaly_side": anomaly_side,
        "anomaly_band": best_band,
        "side_margin": round(side_margin, 4),
        "backend": "opencv_bilateral_fallback",
    }
    return {"metrics": metrics, "overlay": overlay, "heatmap": heatmap_2d}


class VerifyRequest(BaseModel):
    puzzle_id: str = Field(..., min_length=1, max_length=128, description="Generated puzzle_id")
    answer: Any = Field(default=None, description="Player submitted text or structured answer")
    payload: dict[str, Any] | list[Any] | None = Field(default=None, description="Optional structured interactive payload")


class CampaignStartRequest(BaseModel):
    team_name: str = Field(..., min_length=1, max_length=64, description="参赛队名")
    member_name: str | None = Field(default=None, max_length=32, description="队长昵称")
    session_mode: str = Field(default="practice", description="演练模式 practice 或正式计分 official")


class CampaignJoinRequest(BaseModel):
    join_code: str = Field(..., min_length=4, max_length=12, description="6 位队伍邀请码")
    member_name: str = Field(default="", max_length=32, description="队员昵称")


class CampaignBroadcastRequest(BaseModel):
    sender: str = Field(default="领队", max_length=32, description="发送者称呼")
    message: str = Field(..., min_length=1, max_length=240, description="广播战术指令或提示")


class CampaignSkipRequest(BaseModel):
    reason: str = Field(default="", max_length=120, description="放行原因")


class CampaignSolveRequest(BaseModel):
    answer: str = Field(..., min_length=1, max_length=256, description="玩家提交的谜题答案或终极口令")
    hints_used: int = Field(default=0, ge=0, le=3, description="本关使用提示阶数")
    stage: str = Field(default="auto", description="auto | checkpoint | meta")


class CampaignHintRequest(BaseModel):
    stage: str = Field(default="auto", description="auto | checkpoint | meta")
    count: int | None = Field(default=None, ge=0, le=5, description="可选提示阶数同步")


class DeviceTriggerRequest(BaseModel):
    team_name: str = Field(default="探索小队", max_length=64, description="触发队名或玩家名")
    event: str = Field(default="manual_trigger", max_length=64, description="事件类型")
    message: str = Field(default="", max_length=500, description="自定义播报/小票附言")
    mode: str | None = Field(default=None, description="可选覆盖 DEVICE_TRIGGER_MODE，如 log,tts,thermal_printer")
    score: int | None = Field(default=None, description="可选得分")
    rank: int | None = Field(default=None, description="可选排名")
    fragments: list[str] = Field(default_factory=list, description="可选碎片字符列表")
    async_mode: bool = Field(default=False, description="是否后台异步派发外设动作，避免阻塞 HTTP 响应")


class PuzzleWebService:
    """Thread-safe singleton coordinator for vision models, puzzle generation, and history."""

    def __init__(
        self,
        *,
        device: str = "auto",
        clip_lora: Path | None = None,
        auto_detect_lora: bool = True,
        low_memory: bool = False,
        local_files_only: bool = False,
        geometry_only: bool = False,
        outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
        data_images_dir: Path = DATA_IMAGES_DIR,
        kb_path: Path | None = None,
    ) -> None:
        self.requested_device = device
        self.device_label = "cpu" if geometry_only else resolve_device_label(device)
        self.low_memory = bool(low_memory)
        self.local_files_only = bool(local_files_only)
        self.geometry_only = bool(geometry_only)

        self.outputs_dir = Path(outputs_dir).resolve()
        self.uploads_dir = self.outputs_dir / "web_uploads"
        self.puzzles_dir = self.outputs_dir / "web_puzzles"
        self.data_images_dir = Path(data_images_dir).resolve()

        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.puzzles_dir.mkdir(parents=True, exist_ok=True)
        self.max_stored_uploads = _parse_int_env("MAX_STORED_UPLOADS", 200, minimum=0)
        self.max_stored_puzzles = _parse_int_env("MAX_STORED_PUZZLES", 200, minimum=0)

        if clip_lora is not None:
            resolved_lora = Path(clip_lora).expanduser().resolve()
            if not (resolved_lora / "adapter_config.json").is_file():
                raise ValueError(f"--clip-lora directory missing adapter_config.json: {resolved_lora}")
            self.clip_lora_path: Path | None = resolved_lora
        elif auto_detect_lora and not geometry_only:
            self.clip_lora_path = discover_latest_lora()
        else:
            self.clip_lora_path = None

        self.kb_entries = load_literature_kb(kb_path)
        self._lock = threading.Lock()
        self._vision: VisionModels | None = None
        self._puzzle_index: dict[str, Path] = {}
        self._analysis_cache: OrderedDict[tuple[str, str, bool], dict[str, Any]] = OrderedDict()
        self._analysis_cache_max = 24
        self._analysis_cache_hits = 0
        self._refresh_puzzle_index()

    def _refresh_puzzle_index(self) -> None:
        if not self.puzzles_dir.is_dir():
            return
        for fp in self.puzzles_dir.glob("*_puzzle.json"):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                pid = str(data.get("puzzle_id", "")).strip()
                if pid:
                    self._puzzle_index[pid] = fp
            except Exception:
                continue

    def _get_vision(self) -> VisionModels:
        if self._vision is None:
            self._vision = VisionModels(
                device=self.requested_device,
                clip_lora_path=self.clip_lora_path,
                local_files_only=self.local_files_only,
                low_memory=self.low_memory,
            )
            self.device_label = str(self._vision.device)
        return self._vision

    def health_info(self) -> dict[str, Any]:
        lora_rel: str | None = None
        lora_name = "零样本 Base"
        if self.clip_lora_path is not None:
            try:
                lora_rel = str(self.clip_lora_path.relative_to(ROOT_DIR))
            except ValueError:
                lora_rel = str(self.clip_lora_path)
            lora_name = self.clip_lora_path.parent.name

        genres_present = sorted({str(e.get("genre")) for e in self.kb_entries if e.get("genre")})
        genres = [{"id": "all", "label": "全部典籍（智能匹配）"}] + [
            {"id": g, "label": GENRE_LABELS.get(g, g)} for g in genres_present
        ]
        loaded = list(self._vision.loaded_models) if self._vision is not None else []
        return {
            "status": "ok",
            "device": self.device_label.upper(),
            "device_raw": self.device_label,
            "low_memory": self.low_memory,
            "geometry_only": self.geometry_only,
            "clip_lora_enabled": self.clip_lora_path is not None,
            "clip_lora_path": lora_rel,
            "clip_lora_name": lora_name,
            "kb_count": len(self.kb_entries),
            "cipher_count": len(ALL_REGISTERED_CIPHERS),
            "genres": genres,
            "loaded_models": loaded,
            "analysis_cache_entries": len(self._analysis_cache),
            "analysis_cache_hits": self._analysis_cache_hits,
            "storage_limits": {
                "max_stored_uploads": self.max_stored_uploads,
                "max_stored_puzzles": self.max_stored_puzzles,
            },
        }

    def list_ciphers_info(self) -> dict[str, Any]:
        items = [
            {
                "name": c.name,
                "mode": c.mode,
                "mode_title": MODE_TITLES.get(c.mode, c.mode),
                "display_name": c.display_name,
                "badge_en": c.badge_en,
                "description": c.description,
            }
            for c in ALL_REGISTERED_CIPHERS
        ]
        ph_items = [item for item in items if item["mode"] == "puzzle_hunt"]
        gs_items = [item for item in items if item["mode"] == "grand_synthesis"]
        pn_items = [item for item in items if item["mode"] == "photo_native"]
        return {
            "total": len(items),
            "puzzle_hunt_total": len(ph_items),
            "puzzle_hunt_ciphers": ph_items,
            "grand_synthesis_total": len(gs_items),
            "grand_synthesis_ciphers": gs_items,
            "photo_native_total": len(pn_items),
            "photo_native_ciphers": pn_items,
            "modes": [
                {"id": m, "title": MODE_TITLES[m]}
                for m in ("puzzle_hunt", "grand_synthesis", "photo_native", "dual_geo", "grid", "circle", "symmetry", "perspective", "glyph", "mastermind")
            ],
            "ciphers": items,
        }

    def list_samples(self) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
        for category, cat_label, quota in SAMPLE_CATEGORY_QUOTA:
            cat_dir = self.data_images_dir / category
            if not cat_dir.is_dir():
                continue
            picked = 0
            for fp in sorted(cat_dir.iterdir()):
                if not fp.is_file() or fp.suffix.lower() not in valid_exts:
                    continue
                try:
                    with Image.open(fp) as im:
                        w, h = im.size
                    if min(w, h) < 64:
                        continue
                except Exception:
                    continue
                rel_path = f"data/images/{category}/{fp.name}"
                samples.append(
                    {
                        "id": f"{category}_{fp.stem}",
                        "category": category,
                        "category_label": cat_label,
                        "filename": fp.name,
                        "sample_path": rel_path,
                        "url": f"/data/images/{category}/{fp.name}",
                        "width": w,
                        "height": h,
                    }
                )
                picked += 1
                if picked >= quota:
                    break
        return samples

    def save_uploaded_image(self, filename: str | None, content: bytes) -> tuple[Path, str]:
        if not content:
            raise HTTPException(status_code=400, detail="上传的图片文件为空。")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"图片过大（超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 限制），请压缩后重试。",
            )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(content)) as img:
                    if img.width * img.height > MAX_IMAGE_PIXELS:
                        raise HTTPException(status_code=400, detail="图片像素超过 3600 万上限。")
                    if min(img.width, img.height) < 8:
                        raise HTTPException(status_code=400, detail="图片分辨率过小（至少 8×8 像素）。")
                    corrected = ImageOps.exif_transpose(img).convert("RGB")
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise HTTPException(status_code=400, detail=f"无法解析上传的图片格式：{exc}") from exc

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:8]
        out_name = f"upload_{stamp}_{uid}.jpg"
        out_path = self.uploads_dir / out_name
        buf = io.BytesIO()
        corrected.save(buf, format="JPEG", quality=92, optimize=True)
        atomic_write(out_path, buf.getvalue())
        self._prune_uploads(keep_path=out_path)
        return out_path, f"outputs/web_uploads/{out_name}"

    def _prune_uploads(self, keep_path: Path | None = None) -> int:
        """Keep at most max_stored_uploads newest files in uploads_dir (0 disables pruning)."""
        limit = self.max_stored_uploads
        if limit <= 0 or not self.uploads_dir.exists():
            return 0
        files = [
            p for p in self.uploads_dir.iterdir()
            if p.is_file() and not p.name.startswith(".")
        ]
        if len(files) <= limit:
            return 0
        keep_resolved = keep_path.resolve() if keep_path is not None else None
        files.sort(key=lambda p: (p.stat().st_mtime, p.name))
        excess = len(files) - limit
        removed = 0
        for candidate in files:
            if removed >= excess:
                break
            if keep_resolved is not None and candidate.resolve() == keep_resolved:
                continue
            try:
                candidate.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
        return removed

    def _prune_puzzles(self, keep_run_id: str | None = None) -> int:
        """Keep at most max_stored_puzzles newest puzzle bundles in puzzles_dir (0 disables pruning)."""
        limit = self.max_stored_puzzles
        if limit <= 0 or not self.puzzles_dir.exists():
            return 0
        puzzle_files = [
            p for p in self.puzzles_dir.glob("*_puzzle.json")
            if p.is_file() and not p.name.startswith(".")
        ]
        if len(puzzle_files) <= limit:
            return 0
        puzzle_files.sort(key=lambda p: (p.stat().st_mtime, p.name))
        excess = len(puzzle_files) - limit
        removed = 0
        for puzzle_json in puzzle_files:
            if removed >= excess:
                break
            run_id = puzzle_json.name[:-len("_puzzle.json")]
            if keep_run_id and run_id == keep_run_id:
                continue
            try:
                puzzle_json.unlink(missing_ok=True)
            except OSError:
                pass
            for pattern in (
                f"{run_id}_puzzle_card*.html",
                f"{run_id}_diagnostic.png",
                f"{run_id}_glyph_overlay.png",
            ):
                for artifact in self.puzzles_dir.glob(pattern):
                    try:
                        artifact.unlink(missing_ok=True)
                    except OSError:
                        pass
            stale_ids = [pid for pid, path in self._puzzle_index.items() if path == puzzle_json]
            for pid in stale_ids:
                self._puzzle_index.pop(pid, None)
            removed += 1
        return removed

    def resolve_sample_or_upload_path(self, sample_path: str) -> tuple[Path, str]:
        cleaned = str(sample_path).strip().lstrip("/")
        if not cleaned or ".." in Path(cleaned).parts:
            raise HTTPException(status_code=400, detail="非法的图片路径参数。")

        # Support both `data/images/...` and `outputs/web_uploads/...` (for re-rolling uploaded photos).
        if cleaned.startswith("data/images/"):
            rel_sub = cleaned[len("data/images/") :]
            candidate = (self.data_images_dir / rel_sub).resolve()
            if not candidate.is_relative_to(self.data_images_dir) or not candidate.is_file():
                raise HTTPException(status_code=404, detail=f"未找到样例图片：{sample_path}")
            return candidate, f"data/images/{candidate.relative_to(self.data_images_dir).as_posix()}"

        if cleaned.startswith("outputs/web_uploads/"):
            rel_sub = cleaned[len("outputs/web_uploads/") :]
            candidate = (self.uploads_dir / rel_sub).resolve()
            if not candidate.is_relative_to(self.uploads_dir) or not candidate.is_file():
                raise HTTPException(status_code=404, detail=f"未找到已上传图片：{sample_path}")
            return candidate, f"outputs/web_uploads/{candidate.relative_to(self.uploads_dir).as_posix()}"

        raise HTTPException(status_code=400, detail="sample_path 必须位于 data/images/ 或 outputs/web_uploads/ 下。")

    def _choose_next_cipher(
        self,
        analysis: dict[str, Any],
        exclude_cipher: str | None,
        *,
        puzzle_hunt_only: bool = False,
        grand_synthesis_only: bool = False,
        photo_native_only: bool = False,
    ) -> str:
        if not exclude_cipher:
            if puzzle_hunt_only:
                return "puzzle_hunt"
            if grand_synthesis_only:
                return "grand_synthesis"
            return "photo_native" if photo_native_only else "auto"
        if puzzle_hunt_only or exclude_cipher in PUZZLE_HUNT_REGISTRY:
            ph_pool = [c.name for c in PUZZLE_HUNT_REGISTRY.values() if c.name != exclude_cipher]
            if ph_pool:
                return ph_pool[uuid.uuid4().int % len(ph_pool)]
            return "puzzle_hunt"
        if grand_synthesis_only or exclude_cipher in GRAND_SYNTHESIS_REGISTRY:
            gs_pool = [c.name for c in GRAND_SYNTHESIS_REGISTRY.values() if c.name != exclude_cipher]
            if gs_pool:
                return gs_pool[uuid.uuid4().int % len(gs_pool)]
            return "grand_synthesis"
        if photo_native_only or exclude_cipher in PHOTO_NATIVE_REGISTRY:
            pn_pool = [c.name for c in PHOTO_NATIVE_REGISTRY.values() if c.name != exclude_cipher]
            if pn_pool:
                return pn_pool[uuid.uuid4().int % len(pn_pool)]
            return "photo_native"
        mode = str(analysis.get("mode", "grid"))
        eligible = [
            c.name
            for c in ALL_REGISTERED_CIPHERS
            if (c.mode == mode or c.mode == "mastermind") and c.name != exclude_cipher and c.can_handle(analysis)
        ]
        if eligible:
            idx = uuid.uuid4().int % len(eligible)
            return eligible[idx]
        # Fallback: pick any other cipher in the same mode
        same_mode = [
            c.name
            for c in ALL_REGISTERED_CIPHERS
            if (c.mode == mode or c.mode == "mastermind") and c.name != exclude_cipher
        ]
        if same_mode:
            return same_mode[uuid.uuid4().int % len(same_mode)]
        return "auto"

    def _should_run_heavy_diagnostic(
        self,
        *,
        cipher: str,
        difficulty: str,
        requested_full_diagnostic: bool,
    ) -> bool:
        """Lazy Pipeline: skip heavy Depth/DINOv2 full-diagnostic overhead when not needed."""
        if not requested_full_diagnostic:
            return False
        if difficulty == "mastermind":
            return True
        if self.low_memory:
            return False
        c = str(cipher or "auto").strip().lower()
        if c in ("depth_strata", "dual_geo_chain"):
            return True
        if (
            c in ("puzzle_hunt", "grand_synthesis")
            or c in PUZZLE_HUNT_REGISTRY
            or c in GRAND_SYNTHESIS_REGISTRY
            or c in ("tracing_overlay", "witness_trace", "gorogoa_slices")
        ):
            return False
        return True

    def _run_analysis(
        self,
        image_bgr,
        image_path: Path,
        *,
        effective_mode: str,
        full_diagnostic: bool,
        run_id: str,
        cipher: str = "auto",
        difficulty: str = "normal",
    ) -> tuple[dict[str, Any], Path | None, list, list[dict[str, Any]], VisionModels | None]:
        h, w = image_bgr.shape[:2]
        warnings_out: list[str] = []
        scores = None
        arbitration = None
        depth_map = None
        symmetry = None
        lines = []
        line_backend = "not_requested"
        availability = {
            "depth_anything_v2": "disabled" if self.geometry_only else "not_requested",
            "dinov2": "disabled" if self.geometry_only else "not_requested",
            "chinese_clip": "not_requested",
        }

        if effective_mode == "glyph":
            vision = None
            if self.geometry_only:
                lines, line_backend = detect_opencv_lines(image_bgr), "opencv_lsd"
            else:
                try:
                    vision = self._get_vision()
                    with contextlib.redirect_stdout(sys.stderr):
                        lines, line_backend = vision.detect_lines(image_bgr)
                except Exception as exc:
                    warnings_out.append(f"线框模型回退 OpenCV LSD: {exc}")
                    lines, line_backend = detect_opencv_lines(image_bgr), "opencv_lsd"
            glyph_match = match_chinese_glyph(lines, (h, w), mode=None, top_k=3)
            analysis = {
                "schema_version": 1,
                "mode": "glyph",
                "requested_mode": "glyph",
                "status": "ok" if glyph_match else "no_glyph_match",
                "reliable": bool(glyph_match and glyph_match[0]["score"] >= 0.30),
                "image": {"filename": image_path.name, "width": w, "height": h},
                "models": {"wireframe": line_backend},
                "metrics": {"glyph_match": glyph_match, "line_count": len(lines)},
                "warnings": warnings_out,
                "outputs": {},
            }
            return analysis, None, lines, glyph_match, vision

        vision: VisionModels | None = None if self.geometry_only else self._get_vision()
        is_ml, ml_margin = (False, 0.24) if self.geometry_only else _load_lora_multilabel_meta(self.clip_lora_path)
        heavy_diag = self._should_run_heavy_diagnostic(
            cipher=cipher,
            difficulty=difficulty,
            requested_full_diagnostic=full_diagnostic,
        )
        outcome = run_geometry_pipeline(
            image_bgr,
            config=AnalysisConfig(
                mode=effective_mode,
                geometry_only=self.geometry_only,
                low_memory=self.low_memory,
                full_diagnostic=full_diagnostic,
                heavy_diagnostic=heavy_diag,
                need_depth_override=(cipher == "depth_strata"),
                auto_fallback_to_grid_on_geometry_only=True,
                multilabel=is_ml,
                multilabel_margin=ml_margin,
                release_vision_on_finish=False,
            ),
            vision=vision,
            symmetry_fallback_fn=_analyze_symmetry_opencv_fallback,
        )
        mode = outcome["mode"]
        lines = outcome["lines"]
        warnings_out.extend(outcome["warnings"])

        diag_path = self.puzzles_dir / f"{run_id}_diagnostic.png"
        ok, png = cv2.imencode(".png", outcome["panel"])
        if not ok:
            raise RuntimeError("无法编码 2×2 诊断图 PNG")
        atomic_write(diag_path, png.tobytes())

        glyph_lines = lines if lines else detect_opencv_lines(image_bgr)
        glyph_match = match_chinese_glyph(glyph_lines, (h, w), mode=mode, top_k=3)

        analysis = {
            "schema_version": 1,
            "mode": mode,
            "requested_mode": effective_mode,
            "status": outcome["status"],
            "reliable": outcome["reliable"],
            "image": {
                "filename": image_path.name,
                "width": w,
                "height": h,
                "coordinate_frame": "EXIF-oriented image; top-left origin, x right, y down",
            },
            "device": outcome["device"],
            "models": outcome["availability"] | {"wireframe": outcome["line_backend"]},
            "classification": build_classification_payload(
                outcome["scores"],
                outcome["arbitration"],
                lora=self.clip_lora_path is not None,
                include_multilabel_fields=True,
            ),
            "metrics": outcome["metrics"],
            "warnings": warnings_out,
            "outputs": {"diagnostic": str(diag_path)},
        }
        return analysis, diag_path, glyph_lines, glyph_match, vision

    def generate_puzzle(
        self,
        *,
        image_path: Path,
        source_rel_path: str,
        mode: str = "auto",
        cipher: str = "grand_synthesis",
        genre: str = "all",
        difficulty: str = "normal",
        secret: str | None = None,
        full_diagnostic: bool = True,
        exclude_cipher: str | None = None,
        strip_solution: bool = False,
    ) -> dict[str, Any]:
        mode = str(mode or "auto").strip().lower()
        cipher = str(cipher or "grand_synthesis").strip().lower()
        difficulty = str(difficulty or "normal").strip().lower()
        secret_clean = str(secret).strip() if secret and str(secret).strip() else None

        if mode not in ALLOWED_MODES:
            raise HTTPException(status_code=400, detail=f"不支持的几何模式：{mode}")
        if cipher not in ("auto", "puzzle_hunt", "grand_synthesis", "photo_native") and cipher not in FULL_CIPHER_REGISTRY:
            raise HTTPException(status_code=400, detail=f"不支持的解密玩法：{cipher}")
        if difficulty not in ("normal", "hard", "mastermind"):
            raise HTTPException(status_code=400, detail=f"不支持的难度等级：{difficulty}")

        resolved_genre = resolve_genre(genre)
        effective_mode = mode
        if cipher not in ("auto", "puzzle_hunt", "grand_synthesis", "photo_native", "dual_geo_chain") and effective_mode == "auto":
            plugin_mode = get_cipher(cipher).mode
            if plugin_mode in ALLOWED_MODES:
                effective_mode = plugin_mode

        t0 = time.perf_counter()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{stamp}_{uuid.uuid4().hex[:6]}"

        with self._lock:
            image_bgr = load_photo(image_path)
            vision_ref: VisionModels | None = None
            img_sha256 = _file_sha256(image_path)
            effective_heavy_diag = self._should_run_heavy_diagnostic(
                cipher=cipher,
                difficulty=difficulty,
                requested_full_diagnostic=full_diagnostic,
            )
            cache_key = (img_sha256, effective_mode, bool(effective_heavy_diag))
            try:
                cached = self._analysis_cache.get(cache_key)
                cache_valid = False
                if cached is not None:
                    c_diag = cached.get("diag_path")
                    c_glyph = cached.get("glyph_overlay_path")
                    if (c_diag is None or Path(c_diag).is_file()) and (c_glyph is None or Path(c_glyph).is_file()):
                        cache_valid = True
                    else:
                        self._analysis_cache.pop(cache_key, None)

                if cache_valid and cached is not None:
                    self._analysis_cache.move_to_end(cache_key)
                    self._analysis_cache_hits += 1
                    analysis = copy.deepcopy(cached["analysis"])
                    diag_path = cached["diag_path"]
                    wireframe_lines = list(cached["wireframe_lines"])
                    glyph_match = copy.deepcopy(cached["glyph_match"])
                    glyph_overlay_path = cached["glyph_overlay_path"]
                else:
                    analysis, diag_path, wireframe_lines, glyph_match, vision_ref = self._run_analysis(
                        image_bgr,
                        image_path,
                        effective_mode=effective_mode,
                        full_diagnostic=full_diagnostic,
                        run_id=run_id,
                        cipher=cipher,
                        difficulty=difficulty,
                    )

                    glyph_overlay_path = None
                    if glyph_match:
                        top1 = glyph_match[0]
                        overlay_bgr = render_glyph_overlay(
                            image_bgr,
                            wireframe_lines or [],
                            top1["char"],
                            score=top1["score"],
                        )
                        ok, png = cv2.imencode(".png", overlay_bgr)
                        if ok:
                            glyph_overlay_path = self.puzzles_dir / f"{run_id}_glyph_overlay.png"
                            atomic_write(glyph_overlay_path, png.tobytes())

                    self._analysis_cache[cache_key] = {
                        "analysis": copy.deepcopy(analysis),
                        "diag_path": diag_path,
                        "wireframe_lines": list(wireframe_lines or []),
                        "glyph_match": copy.deepcopy(glyph_match),
                        "glyph_overlay_path": glyph_overlay_path,
                    }
                    self._analysis_cache.move_to_end(cache_key)
                    while len(self._analysis_cache) > self._analysis_cache_max:
                        self._analysis_cache.popitem(last=False)

                final_mode = str(analysis["mode"])
                metrics_dict = analysis.setdefault("metrics", {})
                if (cipher == "depth_strata" or difficulty == "mastermind") and "depth_strata" not in metrics_dict:
                    metrics_dict["depth_strata"] = compute_depth_strata_features(image_bgr, depth_map=None)
                if (cipher == "mirror_xor_reveal" or difficulty == "mastermind" or final_mode == "symmetry") and "symmetry_axis_x" not in metrics_dict:
                    metrics_dict["symmetry_axis_x"] = estimate_symmetry_axis_x(image_bgr)
                if cipher == "dual_geo_chain":
                    dual_metrics: dict[str, dict[str, Any]] = {final_mode: dict(metrics_dict)}
                    cls_info = analysis.get("classification") or {}
                    sec_pool = list(cls_info.get("active_modes") or []) + [
                        str(c.get("mode")) for c in (cls_info.get("candidates") or [])
                    ]
                    secondary_mode = next(
                        (m for m in sec_pool if m in ("grid", "symmetry", "circle", "perspective") and m != final_mode),
                        "symmetry" if final_mode != "symmetry" else "grid",
                    )
                    lines_for_dual = wireframe_lines or detect_opencv_lines(image_bgr)
                    if secondary_mode == "grid":
                        dual_metrics["grid"] = analyze_grid(image_bgr, None, lines_for_dual)["metrics"]
                    elif secondary_mode == "circle":
                        dual_metrics["circle"] = analyze_circle_angle(image_bgr, lines_for_dual)["metrics"]
                    elif secondary_mode == "perspective":
                        dual_metrics["perspective"] = analyze_perspective(image_bgr, lines_for_dual)["metrics"]
                    else:
                        dual_metrics["symmetry"] = _analyze_symmetry_opencv_fallback(image_bgr)["metrics"]
                    analysis["dual_geo_metrics"] = dual_metrics
                if not self.geometry_only:
                    try:
                        vision_ref = vision_ref or self._get_vision()
                        with contextlib.redirect_stdout(sys.stderr):
                            literature = match_literature(
                                image_bgr,
                                final_mode,
                                self.kb_entries,
                                vision=vision_ref,
                                use_lora=self.clip_lora_path is not None,
                                genre=resolved_genre,
                            )
                    except Exception:
                        literature = match_literature(
                            image_bgr,
                            final_mode,
                            self.kb_entries,
                            vision=None,
                            use_lora=False,
                            genre=resolved_genre,
                        )
                else:
                    literature = match_literature(
                        image_bgr,
                        final_mode,
                        self.kb_entries,
                        vision=None,
                        use_lora=False,
                        genre=resolved_genre,
                    )
            finally:
                if self.low_memory and vision_ref is not None:
                    vision_ref.release()

            selected_cipher = cipher
            if selected_cipher in ("auto", "puzzle_hunt", "grand_synthesis", "photo_native") and exclude_cipher:
                selected_cipher = self._choose_next_cipher(
                    analysis,
                    exclude_cipher,
                    puzzle_hunt_only=(selected_cipher == "puzzle_hunt"),
                    grand_synthesis_only=(selected_cipher == "grand_synthesis"),
                    photo_native_only=(selected_cipher == "photo_native"),
                )

            puzzle = build_puzzle_from_analysis(
                analysis,
                literature,
                secret=secret_clean,
                diagnostic_image=str(diag_path) if diag_path and diag_path.is_file() else None,
                source_image=str(image_path),
                glyph_match=glyph_match,
                glyph_overlay_image=str(glyph_overlay_path) if glyph_overlay_path else None,
                cipher=selected_cipher,
                difficulty=difficulty,
                riddle_seed=run_id,
                image_bgr=image_bgr,
                wireframe_lines=wireframe_lines,
                slices_dir=self.puzzles_dir / "slices",
            )
            if literature.get("genre"):
                puzzle["literature"]["genre"] = literature.get("genre")

            card_html_path = self.puzzles_dir / f"{run_id}_puzzle_card.html"
            puzzle_json_path = self.puzzles_dir / f"{run_id}_puzzle.json"

            html_doc = render_puzzle_card_html(
                puzzle,
                source_image_path=image_path,
                diagnostic_image_path=diag_path if diag_path and diag_path.is_file() else None,
                glyph_overlay_path=glyph_overlay_path,
                strip_solution=strip_solution,
            )
            atomic_write(card_html_path, html_doc.encode("utf-8"))

            role_a_card_path: Path | None = None
            role_b_card_path: Path | None = None
            if (puzzle.get("cipher_payload") or {}).get("subtype") == "asymmetric_coop":
                role_a_card_path = self.puzzles_dir / f"{run_id}_puzzle_card_role_a.html"
                role_b_card_path = self.puzzles_dir / f"{run_id}_puzzle_card_role_b.html"
                html_a = render_puzzle_card_html(
                    puzzle,
                    source_image_path=image_path,
                    diagnostic_image_path=diag_path if diag_path and diag_path.is_file() else None,
                    glyph_overlay_path=glyph_overlay_path,
                    coop_role="a",
                    strip_solution=strip_solution,
                )
                html_b = render_puzzle_card_html(
                    puzzle,
                    source_image_path=None,
                    diagnostic_image_path=None,
                    glyph_overlay_path=None,
                    coop_role="b",
                    strip_solution=strip_solution,
                )
                atomic_write(role_a_card_path, html_a.encode("utf-8"))
                atomic_write(role_b_card_path, html_b.encode("utf-8"))

            elapsed_sec = round(time.perf_counter() - t0, 2)
            created_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

            source_url = (
                f"/{source_rel_path}"
                if source_rel_path.startswith(("data/images/", "outputs/"))
                else _rel_url(image_path, self.outputs_dir, "/outputs")
            )
            record = {
                **puzzle,
                "classification": analysis.get("classification"),
                "run_id": run_id,
                "created_at": created_at,
                "elapsed_sec": elapsed_sec,
                "source_rel_path": source_rel_path,
                "source_url": source_url,
                "card_url": _rel_url(card_html_path, self.outputs_dir, "/outputs"),
                "role_a_card_url": _rel_url(role_a_card_path, self.outputs_dir, "/outputs"),
                "role_b_card_url": _rel_url(role_b_card_path, self.outputs_dir, "/outputs"),
                "diagnostic_url": _rel_url(diag_path, self.outputs_dir, "/outputs"),
                "glyph_overlay_url": _rel_url(glyph_overlay_path, self.outputs_dir, "/outputs"),
            }
            atomic_write(
                puzzle_json_path,
                (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"),
            )
            self._puzzle_index[str(record["puzzle_id"])] = puzzle_json_path
            self._prune_puzzles(keep_run_id=run_id)

        return _sanitize_public_puzzle(record)

    def _load_puzzle_by_id(self, puzzle_id: str) -> dict[str, Any] | None:
        pid = str(puzzle_id).strip()
        if not pid:
            return None
        fp = self._puzzle_index.get(pid)
        if fp is None or not fp.is_file():
            self._refresh_puzzle_index()
            fp = self._puzzle_index.get(pid)
        if fp is None or not fp.is_file():
            return None
        return json.loads(fp.read_text(encoding="utf-8"))

    def verify_answer(self, puzzle_id: str, answer: Any) -> dict[str, Any]:
        record = self._load_puzzle_by_id(puzzle_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"未找到编号为 {puzzle_id} 的谜题记录。")
        verdict = verify_puzzle_answer(record, answer)
        if verdict["passed"]:
            verdict["diagnostic_url"] = record.get("diagnostic_url")
            verdict["glyph_overlay_url"] = record.get("glyph_overlay_url")
            verdict["solution_steps"] = record.get("solution_steps") or []
            verdict["literature"] = record.get("literature")
        return verdict

    def verify_checkin_geometry(
        self,
        *,
        image_path: Path,
        expected_mode: str,
        clip_threshold: float = 0.38,
    ) -> dict[str, Any]:
        """Run visual anti-cheat check for orienteering check-in using Chinese-CLIP LoRA + geometric analyzer."""
        expected = str(expected_mode or "grid").strip().lower()
        effective_clip_threshold = max(float(clip_threshold or 0.38), 0.35)
        with self._lock:
            image_bgr = load_photo(image_path)
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            raw_std = float(np.std(gray))
            if raw_std < 6.0:
                return {
                    "expected_mode": expected,
                    "clip_used": False,
                    "clip_predicted_mode": None,
                    "clip_scores": None,
                    "expected_clip_score": None,
                    "clip_threshold": effective_clip_threshold,
                    "clip_matched": False,
                    "geometry_status": "blank_image",
                    "geometry_reliable": False,
                    "strict_passed": False,
                }
            # Reject i.i.d. random noise / unstructured static images before geometry matching
            blur_std = float(np.std(cv2.GaussianBlur(gray, (5, 5), 0)))
            if raw_std > 12.0 and (blur_std / (raw_std + 1e-6)) < 0.35:
                return {
                    "expected_mode": expected,
                    "clip_used": False,
                    "clip_predicted_mode": None,
                    "clip_scores": None,
                    "expected_clip_score": None,
                    "clip_threshold": effective_clip_threshold,
                    "clip_matched": False,
                    "geometry_status": "noise_or_unstructured",
                    "geometry_reliable": False,
                    "strict_passed": False,
                }

            clip_used = False
            clip_predicted_mode: str | None = None
            clip_scores: dict[str, float] | None = None
            expected_clip_score: float | None = None
            clip_matched = False

            vision_ref: VisionModels | None = None
            lines: list = []
            geometry_status = "unknown"
            geometry_reliable = False

            try:
                if not self.geometry_only:
                    try:
                        vision_ref = self._get_vision()
                        with contextlib.redirect_stdout(sys.stderr):
                            pred, raw_scores = vision_ref.classify(image_bgr, CHECKIN_PROMPTS)
                        clip_used = True
                        clip_predicted_mode = str(pred)
                        clip_scores = {str(k): round(float(v), 4) for k, v in (raw_scores or {}).items()}
                        expected_clip_score = float(clip_scores.get(expected, 0.0))
                        non_arch_score = float(clip_scores.get("non_architecture", 0.0))
                        if clip_predicted_mode == "non_architecture" or non_arch_score >= 0.40:
                            clip_matched = False
                            geometry_status = "non_architecture"
                        else:
                            clip_matched = (clip_predicted_mode == expected) or (
                                expected_clip_score >= effective_clip_threshold
                            )
                    except Exception as exc:
                        logger.warning("CLIP check-in classification unavailable, falling back to geometry: %s", exc)
                    finally:
                        if self.low_memory and vision_ref is not None:
                            vision_ref.release_model("chinese_clip")

                if expected == "symmetry":
                    if not self.geometry_only and vision_ref is not None:
                        try:
                            with contextlib.redirect_stdout(sys.stderr):
                                feats = vision_ref.dinov2_patch_grid(image_bgr)
                            res = analyze_symmetry(image_bgr, feats, depth_map=None)
                        except Exception:
                            res = _analyze_symmetry_opencv_fallback(image_bgr)
                        finally:
                            if self.low_memory and vision_ref is not None:
                                vision_ref.release_model("dinov2")
                    else:
                        res = _analyze_symmetry_opencv_fallback(image_bgr)
                    metrics = res["metrics"]
                    geometry_status = str(metrics.get("status", "unknown"))
                    geometry_reliable = bool(metrics.get("reliable", geometry_status == "ok"))
                elif expected == "glyph":
                    lines = detect_opencv_lines(image_bgr)
                    gm = match_chinese_glyph(lines, image_bgr.shape[:2], mode=None, top_k=3)
                    geometry_status = "ok" if gm else "no_glyph_match"
                    geometry_reliable = bool(gm and gm[0]["score"] >= 0.30)
                else:
                    lines = detect_opencv_lines(image_bgr)
                    if expected == "grid":
                        res = analyze_grid(image_bgr, None, lines)
                    elif expected == "circle":
                        res = analyze_circle_angle(image_bgr, lines)
                    else:
                        res = analyze_perspective(image_bgr, lines)
                    metrics = res["metrics"]
                    geometry_status = str(metrics.get("status", "unknown"))
                    geometry_reliable = bool(metrics.get("reliable", geometry_status == "ok"))
            finally:
                if self.low_memory and vision_ref is not None:
                    vision_ref.release()

            if clip_used:
                # CLIP is the primary discriminator when available; geometry alone must not override CLIP mismatch.
                strict_passed = bool(clip_matched)
            else:
                strict_passed = bool(geometry_reliable)

            return {
                "expected_mode": expected,
                "clip_used": clip_used,
                "clip_predicted_mode": clip_predicted_mode,
                "clip_scores": clip_scores,
                "expected_clip_score": expected_clip_score,
                "clip_threshold": effective_clip_threshold,
                "clip_matched": clip_matched,
                "geometry_status": geometry_status,
                "geometry_reliable": geometry_reliable,
                "strict_passed": strict_passed,
            }

    def list_history(self, limit: int = 30, puzzle_ids: set[str] | None = None) -> list[dict[str, Any]]:
        if not self.puzzles_dir.is_dir():
            return []
        files = sorted(
            self.puzzles_dir.glob("*_puzzle.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        cap = max(1, min(limit, 100))
        items: list[dict[str, Any]] = []
        for fp in files:
            if len(items) >= cap:
                break
            try:
                record = json.loads(fp.read_text(encoding="utf-8"))
                if puzzle_ids is not None and str(record.get("puzzle_id", "")) not in puzzle_ids:
                    continue
                items.append(_sanitize_public_puzzle(record))
            except Exception:
                continue
        return items


def create_app(
    *,
    device: str = "auto",
    clip_lora: Path | None = None,
    auto_detect_lora: bool = True,
    low_memory: bool = False,
    local_files_only: bool = False,
    geometry_only: bool = False,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    data_images_dir: Path = DATA_IMAGES_DIR,
    kb_path: Path | None = None,
    campaigns_dir: Path = DEFAULT_CAMPAIGNS_DIR,
    on_campaign_complete_cb: Callable[[dict[str, Any]], None] | None = None,
) -> FastAPI:
    """Create and wire the FastAPI application."""
    service = PuzzleWebService(
        device=device,
        clip_lora=clip_lora,
        auto_detect_lora=auto_detect_lora,
        low_memory=low_memory,
        local_files_only=local_files_only,
        geometry_only=geometry_only,
        outputs_dir=outputs_dir,
        data_images_dir=data_images_dir,
        kb_path=kb_path,
    )
    campaigns = CampaignManager(
        campaigns_dir=campaigns_dir,
        outputs_dir=service.outputs_dir,
        on_complete_callback=on_campaign_complete_cb,
    )

    app = FastAPI(
        title="城隅几何眼 · 城市定向闯关与实景出题工坊",
        description="城市/校园几何定向越野闯关系统与实景解谜本地 Web 工作台",
        version="2.0.0",
    )
    limiter = InferenceLimiter.from_env()
    endpoint_limiter = EndpointRateLimiter.from_env()
    app.state.service = service
    app.state.campaigns = campaigns
    app.state.inference_limiter = limiter
    app.state.endpoint_rate_limiter = endpoint_limiter
    app.state.admin_token = secrets.token_urlsafe(24)

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        if not WEB_INDEX_PATH.is_file():
            raise HTTPException(status_code=500, detail="前端页面文件 src/web/index.html 缺失。")
        return HTMLResponse(content=WEB_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/manifest.webmanifest")
    def pwa_manifest() -> Response:
        if not WEB_MANIFEST_PATH.is_file():
            raise HTTPException(status_code=404, detail="manifest.webmanifest 缺失。")
        return Response(
            content=WEB_MANIFEST_PATH.read_text(encoding="utf-8"),
            media_type="application/manifest+json",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/sw.js")
    def pwa_service_worker() -> Response:
        if not WEB_SW_PATH.is_file():
            raise HTTPException(status_code=404, detail="sw.js 缺失。")
        return Response(
            content=WEB_SW_PATH.read_text(encoding="utf-8"),
            media_type="application/javascript; charset=utf-8",
            headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
        )

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        info = service.health_info()
        info["inference_limiter"] = limiter.snapshot()
        info["admin_token_configured"] = _admin_token_configured()
        return info

    @app.get("/api/ciphers")
    def api_ciphers() -> dict[str, Any]:
        return service.list_ciphers_info()

    @app.get("/api/samples")
    def api_samples() -> dict[str, Any]:
        items = service.list_samples()
        return {"total": len(items), "samples": items}

    @app.post("/api/generate")
    def api_generate(
        file: UploadFile | None = File(default=None),
        sample_path: str | None = Form(default=None),
        mode: str = Form(default="auto"),
        cipher: str = Form(default="grand_synthesis"),
        genre: str = Form(default="all"),
        difficulty: str = Form(default="normal"),
        secret: str | None = Form(default=None),
        full_diagnostic: bool = Form(default=True),
        exclude_cipher: str | None = Form(default=None),
    ) -> dict[str, Any]:
        if file is not None and file.filename:
            raw = file.file.read(MAX_UPLOAD_BYTES + 1)
            image_path, source_rel_path = service.save_uploaded_image(file.filename, raw)
        elif sample_path and sample_path.strip():
            image_path, source_rel_path = service.resolve_sample_or_upload_path(sample_path)
        else:
            raise HTTPException(status_code=400, detail="请先上传一张建筑实景照片，或选择一张样例图。")

        try:
            with limiter.acquire_slot():
                return service.generate_puzzle(
                    image_path=image_path,
                    source_rel_path=source_rel_path,
                    mode=mode,
                    cipher=cipher,
                    genre=genre,
                    difficulty=difficulty,
                    secret=secret,
                    full_diagnostic=full_diagnostic,
                    exclude_cipher=exclude_cipher,
                )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Puzzle generation failed")
            raise HTTPException(status_code=500, detail=f"出题失败：{exc}") from exc

    @app.post("/api/verify")
    def api_verify(request: Request, req: VerifyRequest) -> dict[str, Any]:
        client_key = _client_ip_key(request)
        endpoint_limiter.check("verify", f"{client_key}:{req.puzzle_id}")
        if isinstance(req.answer, str) and len(req.answer) > MAX_VERIFY_ANSWER_CHARS:
            raise HTTPException(status_code=400, detail=f"答案长度超过上限（最多 {MAX_VERIFY_ANSWER_CHARS} 字符）。")
        if req.payload is not None:
            try:
                payload_size = len(json.dumps(req.payload, ensure_ascii=False).encode("utf-8"))
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail="交互式解谜数据格式无效。") from exc
            if payload_size > MAX_VERIFY_PAYLOAD_BYTES:
                raise HTTPException(status_code=400, detail=f"交互式解谜数据体积超过上限（最多 {MAX_VERIFY_PAYLOAD_BYTES} 字节）。")
        submitted = req.payload if req.payload is not None else req.answer
        if submitted is None or (isinstance(submitted, str) and not submitted.strip()):
            raise HTTPException(status_code=400, detail="请提供答案或交互式解谜数据。")
        result = service.verify_answer(req.puzzle_id, submitted)
        if result.get("passed"):
            endpoint_limiter.record_success("verify", f"{client_key}:{req.puzzle_id}")
        else:
            endpoint_limiter.record_failure("verify", f"{client_key}:{req.puzzle_id}")
        return result

    @app.get("/api/history")
    def api_history(request: Request, limit: int = 30, puzzle_ids: str | None = None) -> dict[str, Any]:
        if puzzle_ids is not None and puzzle_ids.strip():
            allowed_ids = {pid.strip() for pid in puzzle_ids.split(",") if pid.strip()}
            items = service.list_history(limit=limit, puzzle_ids=allowed_ids)
            return {"total": len(items), "items": items}
        _require_admin_access(request)
        items = service.list_history(limit=limit)
        return {"total": len(items), "items": items}

    @app.get("/api/puzzles/{puzzle_id}/coop-links")
    def api_puzzle_coop_links(puzzle_id: str) -> dict[str, Any]:
        record = service._load_puzzle_by_id(puzzle_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"未找到谜题记录：{puzzle_id}")
        links = _build_coop_links(record)
        return {
            "puzzle_id": record.get("puzzle_id"),
            "is_coop": bool(links),
            "card_url": record.get("card_url"),
            "role_a_card_url": record.get("role_a_card_url"),
            "role_b_card_url": record.get("role_b_card_url"),
            "coop_links": links,
        }

    # -------------------- City / Campus Orienteering Campaign APIs --------------------

    @app.get("/api/campaigns")
    def api_list_campaigns() -> dict[str, Any]:
        items = campaigns.list_campaigns()
        return {"total": len(items), "campaigns": items}

    @app.get("/api/campaigns/{campaign_id}/definition", dependencies=[Depends(_require_admin_access)])
    def api_get_campaign_definition(campaign_id: str) -> dict[str, Any]:
        return campaigns.get_campaign_definition(campaign_id)

    @app.post("/api/campaigns/custom", dependencies=[Depends(_require_admin_access)])
    def api_save_custom_campaign(payload: dict[str, Any]) -> dict[str, Any]:
        return campaigns.save_custom_campaign(payload)

    @app.delete("/api/campaigns/custom/{campaign_id}", dependencies=[Depends(_require_admin_access)])
    def api_delete_custom_campaign(campaign_id: str) -> dict[str, Any]:
        return campaigns.delete_custom_campaign(campaign_id)

    @app.post("/api/campaigns/{campaign_id}/start")
    def api_start_campaign(campaign_id: str, req: CampaignStartRequest) -> dict[str, Any]:
        return campaigns.start_session(
            campaign_id,
            req.team_name,
            member_name=req.member_name,
            session_mode=req.session_mode,
        )

    @app.post("/api/campaigns/join")
    def api_join_campaign(request: Request, req: CampaignJoinRequest) -> dict[str, Any]:
        client_key = _client_ip_key(request)
        endpoint_limiter.check("campaign_join", client_key)
        try:
            result = campaigns.join_session(req.join_code, member_name=req.member_name)
        except HTTPException:
            endpoint_limiter.record_failure("campaign_join", client_key)
            raise
        endpoint_limiter.record_success("campaign_join", client_key)
        return result

    @app.get("/api/campaigns/session/{session_id}")
    def api_get_campaign_session(session_id: str) -> dict[str, Any]:
        return campaigns.get_session(session_id)

    @app.get("/api/campaigns/session/{session_id}/events")
    async def api_campaign_session_events(session_id: str) -> StreamingResponse:
        sub_q, initial_session = campaigns.subscribe_session(session_id)

        async def event_stream():
            try:
                init_payload = json.dumps({"session": initial_session}, ensure_ascii=False)
                yield f"event: connected\ndata: {init_payload}\n\n"
                while True:
                    try:
                        msg = await asyncio.to_thread(sub_q.get, True, 15.0)
                    except queue.Empty:
                        yield ": keepalive\n\n"
                        continue
                    evt_name = str(msg.get("event") or "message")
                    data_json = json.dumps(msg.get("data") or {}, ensure_ascii=False)
                    yield f"event: {evt_name}\ndata: {data_json}\n\n"
            finally:
                campaigns.unsubscribe_session(session_id, sub_q)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/campaigns/session/{session_id}/broadcast", dependencies=[Depends(_require_admin_access)])
    def api_campaign_broadcast(session_id: str, req: CampaignBroadcastRequest) -> dict[str, Any]:
        return campaigns.broadcast_message(session_id, sender=req.sender, message=req.message)

    @app.post("/api/campaigns/session/{session_id}/skip-stage", dependencies=[Depends(_require_admin_access)])
    def api_campaign_skip_stage(session_id: str, req: CampaignSkipRequest) -> dict[str, Any]:
        return campaigns.skip_stage(session_id, reason=req.reason)

    @app.get("/api/campaigns/session/{session_id}/replay")
    def api_campaign_session_replay(session_id: str) -> dict[str, Any]:
        return campaigns.get_session_replay(session_id)

    @app.post("/api/campaigns/session/{session_id}/checkin")
    def api_campaign_checkin(
        session_id: str,
        file: UploadFile | None = File(default=None),
        sample_path: str | None = Form(default=None),
        lenient: bool = Form(default=False),
        cipher: str | None = Form(default=None),
        user_lat: float | None = Form(default=None),
        user_lng: float | None = Form(default=None),
        gps_accuracy_m: float | None = Form(default=None),
    ) -> dict[str, Any]:
        used_sample = False
        if file is not None and file.filename:
            raw = file.file.read(MAX_UPLOAD_BYTES + 1)
            image_path, source_rel_path = service.save_uploaded_image(file.filename, raw)
        elif sample_path and sample_path.strip():
            used_sample = True
            image_path, source_rel_path = service.resolve_sample_or_upload_path(sample_path)
        else:
            raise HTTPException(status_code=400, detail="请先现场拍摄/上传照片，或选择内置实景测试图进行打卡。")

        try:
            with limiter.acquire_slot():
                return campaigns.checkin_stage(
                    session_id,
                    puzzle_service=service,
                    image_path=image_path,
                    source_rel_path=source_rel_path,
                    lenient=lenient,
                    cipher_override=cipher,
                    user_lat=user_lat,
                    user_lng=user_lng,
                    gps_accuracy_m=gps_accuracy_m,
                    is_sample=used_sample,
                )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Campaign check-in failed")
            raise HTTPException(status_code=500, detail=f"视觉打卡处理失败：{exc}") from exc

    @app.post("/api/campaigns/session/{session_id}/hint")
    def api_campaign_hint(request: Request, session_id: str, req: CampaignHintRequest) -> dict[str, Any]:
        client_key = _client_ip_key(request)
        endpoint_limiter.check("campaign_hint", f"{client_key}:{session_id}")
        return campaigns.request_hint(
            session_id,
            stage=req.stage,
            count=req.count,
        )

    @app.post("/api/campaigns/session/{session_id}/solve")
    def api_campaign_solve(request: Request, session_id: str, req: CampaignSolveRequest) -> dict[str, Any]:
        client_key = _client_ip_key(request)
        bucket_key = f"{client_key}:{session_id}"
        endpoint_limiter.check("campaign_solve", bucket_key)
        result = campaigns.solve_stage(
            session_id,
            puzzle_service=service,
            answer=req.answer,
            hints_used=req.hints_used,
            stage=req.stage,
        )
        if result.get("passed"):
            endpoint_limiter.record_success("campaign_solve", bucket_key)
        else:
            endpoint_limiter.record_failure("campaign_solve", bucket_key)
        return result

    @app.get("/api/campaigns/{campaign_id}/leaderboard")
    def api_campaign_leaderboard(campaign_id: str, mode: str = "all") -> dict[str, Any]:
        return campaigns.get_leaderboard(campaign_id, session_mode=mode)

    @app.get("/api/campaigns/{campaign_id}/sessions", dependencies=[Depends(_require_admin_access)])
    def api_campaign_sessions_overview(campaign_id: str) -> dict[str, Any]:
        return campaigns.list_sessions_overview(campaign_id)

    # -------------------- OpenClaw & Edge Hardware Bridge APIs --------------------

    @app.get("/api/agent/last-event")
    def api_agent_last_event() -> dict[str, Any]:
        completion_event = None
        if campaigns.last_event_path.is_file():
            try:
                completion_event = json.loads(campaigns.last_event_path.read_text(encoding="utf-8"))
            except Exception:
                completion_event = None
        last_trigger = None
        trigger_path = campaigns.state_dir / "last_device_trigger.json"
        if trigger_path.is_file():
            try:
                last_trigger = json.loads(trigger_path.read_text(encoding="utf-8"))
            except Exception:
                last_trigger = None
        return {
            "has_completion_event": completion_event is not None,
            "last_completion_event": completion_event,
            "last_device_trigger": last_trigger,
        }

    @app.post("/api/device/trigger", dependencies=[Depends(_require_admin_access)])
    def api_device_trigger(req: DeviceTriggerRequest) -> dict[str, Any]:
        from src.hardware_bridge import dispatch_device_trigger, dispatch_device_trigger_async

        payload: dict[str, Any] = {
            "event": req.event,
            "team_name": req.team_name,
            "message": req.message,
            "fragments": list(req.fragments),
        }
        if req.score is not None:
            payload["score"] = req.score
        if req.rank is not None:
            payload["rank"] = req.rank
        if req.async_mode:
            return dispatch_device_trigger_async(
                payload,
                modes=req.mode,
                state_dir=campaigns.state_dir,
            )
        return dispatch_device_trigger(
            payload,
            modes=req.mode,
            state_dir=campaigns.state_dir,
        )

    # Mount read-only static directories for seamless card/image preview (JSON/JSONL blocked with 403).
    if WEB_STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_STATIC_DIR)), name="web_static")
    app.mount("/outputs", SafeOutputsStaticFiles(directory=str(service.outputs_dir)), name="outputs")
    if service.data_images_dir.is_dir():
        app.mount("/data/images", StaticFiles(directory=str(service.data_images_dir)), name="data_images")

    return app


def cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="城隅几何眼 · 本地实景出题 Web 工作台")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="监听地址（默认 0.0.0.0，支持局域网访问）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    parser.add_argument(
        "--clip-lora",
        type=str,
        default=None,
        help="Chinese-CLIP LoRA 权重目录；留空自动探测 checkpoints/cn_clip_geo_lora/run-*/adapter 最新权重；传 none 禁用",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="推理设备")
    parser.add_argument(
        "--low-memory",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="每次推理后释放显存/内存（16GB Mac 默认关闭以秒级响应；8GB Orin 建议开启）",
    )
    parser.add_argument("--local-files-only", action="store_true", help="仅使用本地缓存权重，不联网下载")
    parser.add_argument("--geometry-only", action="store_true", help="纯 OpenCV 离线几何模式（跳过深度/CLIP/DINO）")
    parser.add_argument(
        "--https",
        action="store_true",
        help="启用局域网 HTTPS（未指定证书时自动生成自签名证书，解锁手机端 GPS 定位、PWA 与剪贴板）",
    )
    parser.add_argument("--ssl-certfile", type=str, default=None, help="自定义 HTTPS 证书路径 (.pem/.crt)")
    parser.add_argument("--ssl-keyfile", type=str, default=None, help="自定义 HTTPS 私钥路径 (.pem/.key)")
    return parser


def _detect_lan_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return str(sock.getsockname()[0])
    except Exception:
        return "127.0.0.1"
    finally:
        sock.close()


def _ensure_self_signed_lan_cert(certs_dir: Path) -> tuple[Path, Path]:
    """Generate or reuse a local self-signed TLS certificate for LAN HTTPS (GPS/PWA support)."""
    certs_dir.mkdir(parents=True, exist_ok=True)
    cert_path = certs_dir / "lan_cert.pem"
    key_path = certs_dir / "lan_key.pem"
    if cert_path.is_file() and key_path.is_file() and cert_path.stat().st_size > 0 and key_path.stat().st_size > 0:
        return cert_path, key_path
    lan_ip = _detect_lan_ip()
    san = f"DNS:localhost,IP:127.0.0.1,IP:{lan_ip}"
    cmd = [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-sha256",
        "-days",
        "365",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-subj",
        "/CN=CityGeoPuzzleLAN",
        "-addext",
        f"subjectAltName={san}",
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except Exception as exc:
        raise RuntimeError(
            f"自动生成局域网 HTTPS 自签名证书失败（请确认已安装 openssl 或手动指定 --ssl-certfile/--ssl-keyfile）：{exc}"
        ) from exc
    return cert_path, key_path


def main() -> int:
    import uvicorn

    args = cli_parser().parse_args()
    clip_lora_path: Path | None = None
    auto_detect_lora = True
    if args.clip_lora is not None:
        if args.clip_lora.strip().lower() in ("none", "off", "false", ""):
            auto_detect_lora = False
        else:
            clip_lora_path = Path(args.clip_lora)
            auto_detect_lora = False

    application = create_app(
        device=args.device,
        clip_lora=clip_lora_path,
        auto_detect_lora=auto_detect_lora,
        low_memory=args.low_memory,
        local_files_only=args.local_files_only,
        geometry_only=args.geometry_only,
    )
    info = application.state.service.health_info()
    ssl_kwargs: dict[str, str] = {}
    if args.ssl_certfile or args.ssl_keyfile:
        if not (args.ssl_certfile and args.ssl_keyfile):
            raise SystemExit("错误：--ssl-certfile 与 --ssl-keyfile 必须同时指定。")
        ssl_kwargs["ssl_certfile"] = str(Path(args.ssl_certfile).expanduser().resolve())
        ssl_kwargs["ssl_keyfile"] = str(Path(args.ssl_keyfile).expanduser().resolve())
    elif args.https:
        private_certs_dir = ROOT_DIR / ".private" / "certs"
        cert_p, key_p = _ensure_self_signed_lan_cert(private_certs_dir)
        ssl_kwargs["ssl_certfile"] = str(cert_p)
        ssl_kwargs["ssl_keyfile"] = str(key_p)
        print(f"[城隅几何眼] 已启用局域网 HTTPS 自签名证书（私有目录）：{cert_p}")

    if not _admin_token_configured():
        print(
            f"[城隅几何眼] 未配置 CITY_GEO_ADMIN_TOKEN，本次启动临时管理令牌："
            f"{application.state.admin_token}（请通过 X-Admin-Token 或 Authorization: Bearer 传入）"
        )
    print(
        f"[城隅几何眼] 设备={info['device']} | LoRA={info['clip_lora_name']} | "
        f"低显存卸载={'开启' if info['low_memory'] else '关闭(常驻加速)'} | "
        f"典籍={info['kb_count']}条 | 玩法={info['cipher_count']}种"
    )
    uvicorn.run(application, host=args.host, port=args.port, log_level="info", **ssl_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
