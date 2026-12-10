"""Shared visual geometry orchestration pipeline, prompts, and atomic I/O utilities."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.geometry_analyzers import (
    analyze_circle_angle,
    analyze_grid,
    analyze_perspective,
    analyze_symmetry,
)
from src.mode_arbitrator import arbitrate_geometry_mode
from src.vision_models import VisionModels, detect_opencv_lines
from src.visualizer import make_diagnostic

PROMPTS: dict[str, list[str]] = {
    "grid": [
        "整面墙布满密集重复方形窗户的现代高楼幕墙或居民楼网格立面",
        "横平竖直整齐排列的矩形窗格阵列、混凝土格子墙面与方格书架",
        "中式园林雕花木窗格、漏窗花格与日系障子纸门组成的方形网格",
        "校园教学楼外墙规则重复的多层方形窗户矩阵与规整格子立面",
    ],
    "symmetry": [
        "严格居中正拍、左右两翼完全镜像一致的牌坊、校门或纪念大门正面",
        "沿垂直中轴线左右完全对称的宫殿大殿、礼堂或历史建筑正立面全景",
        "古典亭台楼阁或建筑倒映在平静水面形成的上下完美镜像倒影",
        "左右廊柱、山墙与门窗严格镜像对映的中轴对称四合院与殿堂正面",
    ],
    "circle": [
        "仰拍圆形穹顶天花板、中式圆形藻井与放射状玫瑰花窗的同心圆结构",
        "复古钟楼或建筑外墙上的圆形大钟表盘与清晰指针刻度特写",
        "中式园林白墙上的圆形月洞门、圆窗框景与福建圆形土楼环形建筑",
        "俯拍或仰拍螺旋旋转楼梯、圆形过街天桥与环形中庭天窗的圆弧曲线",
    ],
    "perspective": [
        "居中拍摄向远方正中消失点强烈收束的笔直建筑长廊、回廊与拱廊",
        "两侧平行墙面与顶部灯带直指远端焦点的地铁通道、地下隧道与教学楼室内走廊",
        "两侧红墙、胡同灰墙或连续鸟居门框向画面深处延伸的狭长纵深通道",
        "笔直延伸向地平线中心消失点的校园林荫大道与对称行道树长道",
    ],
}
NEGATIVE_PROMPTS: list[str] = [
    "非建筑场景：人物自拍、人像特写、宠物或室内桌面杂物",
    "纯空白天空、地面特写、草坪树叶或无明显建筑结构的模糊画面",
    "电脑显示器、手机屏幕翻拍或纸张文字文档照片",
]
CHECKIN_PROMPTS: dict[str, list[str]] = {
    **PROMPTS,
    "non_architecture": NEGATIVE_PROMPTS,
}
MODES = ("auto", *PROMPTS)
MAX_IMAGE_PIXELS = 36_000_000


def compute_image_dhash(image_or_path: str | Path | np.ndarray, *, hash_size: int = 8) -> str | None:
    """Compute a 64-bit perceptual difference hash (16 hex chars) resilient to recompression/screenshots."""
    try:
        if isinstance(image_or_path, np.ndarray):
            img = image_or_path
        else:
            img = load_photo(image_or_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
        diff = resized[:, 1:] > resized[:, :-1]
        bits = 0
        for val in diff.flatten():
            bits = (bits << 1) | int(bool(val))
        return f"{bits:0{(hash_size * hash_size) // 4}x}"
    except Exception:
        return None


def dhash_hamming_distance(hash_a: str, hash_b: str) -> int:
    """Return Hamming distance between two hex dHash strings."""
    a = int(str(hash_a).strip(), 16)
    b = int(str(hash_b).strip(), 16)
    return (a ^ b).bit_count()


def compute_manifest_fingerprint(jsonl_path: str | Path) -> dict[str, Any]:
    """Compute SHA-256 provenance fingerprint and normalized image list for a dataset JSONL manifest."""
    import hashlib
    import json

    p = Path(jsonl_path)
    raw = p.read_bytes()
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    images: list[str] = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        img_rel = str(row.get("image") or "").strip().replace("\\", "/")
        if img_rel:
            images.append(img_rel)
    unique_sorted = sorted(set(images))
    images_sha256 = hashlib.sha256("\n".join(unique_sorted).encode("utf-8")).hexdigest()
    return {
        "path": str(p),
        "count": len(images),
        "unique_images": len(unique_sorted),
        "manifest_sha256": manifest_sha256,
        "images_sha256": images_sha256,
        "images": unique_sorted,
    }


def wilson_ci(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% (default z=1.96) Wilson score confidence interval (low, high) in [0, 1]."""
    import math

    n = int(total)
    if n <= 0:
        return (0.0, 0.0)
    k = max(0, min(n, int(successes)))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def load_photo(path: str | Path) -> np.ndarray:
    """Load an image with decompression-bomb guard, 36 MP cap, and EXIF orientation normalization."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as original:
            if original.width * original.height > MAX_IMAGE_PIXELS:
                raise ValueError("Photo exceeds 36 megapixels; resize a copy before running")
            corrected = ImageOps.exif_transpose(original).convert("RGB")
            rgb = np.asarray(corrected)
    if min(rgb.shape[:2]) < 8:
        raise ValueError("Photo must be at least 8 x 8 pixels")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def atomic_write(path: str | Path, data: bytes) -> None:
    """Atomically write bytes to disk via sibling temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", delete=False
        ) as f:
            tmp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class AnalysisConfig:
    """Configuration for a single visual-geometry analysis run."""

    mode: str = "auto"
    geometry_only: bool = False
    low_memory: bool = True
    full_diagnostic: bool = False
    heavy_diagnostic: bool | None = None
    need_depth_override: bool = False
    auto_fallback_to_grid_on_geometry_only: bool = False
    multilabel: bool = False
    multilabel_margin: float = 0.24
    release_vision_on_finish: bool = False


def build_classification_payload(
    scores: dict[str, float] | None,
    arbitration: dict[str, Any] | None,
    *,
    lora: bool,
    include_multilabel_fields: bool = False,
) -> dict[str, Any] | None:
    """Build the standardized `classification` JSON block for CLI and Web outputs."""
    if scores is None:
        return None
    payload: dict[str, Any] = {
        "scores": scores,
        "lora": bool(lora),
    }
    if arbitration is not None:
        payload.update(
            {
                "clip_top1": arbitration["clip_top1"],
                "arbitrated": arbitration["arbitrated"],
                "arbitration_reason": arbitration["arbitration_reason"],
                "is_composite": arbitration["is_composite"],
                "fused_scores": arbitration["fused_scores"],
                "candidates": arbitration["candidates"],
            }
        )
        if include_multilabel_fields:
            payload.update(
                {
                    "multilabel": arbitration.get("multilabel", False),
                    "active_modes": arbitration.get("active_modes", []),
                    "dual_geo_ready": arbitration.get("dual_geo_ready", False),
                }
            )
    return payload


def run_geometry_pipeline(
    image_bgr: np.ndarray,
    *,
    config: AnalysisConfig,
    vision: VisionModels | None = None,
    symmetry_fallback_fn: Callable[[np.ndarray], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the unified vision + geometry analysis pipeline for CLI and Web."""
    requested_mode = config.mode
    mode = requested_mode
    warnings_out: list[str] = []
    scores: dict[str, float] | None = None
    arbitration: dict[str, Any] | None = None
    depth_map = None
    symmetry: dict[str, Any] | None = None
    lines: list = []
    line_backend = "not_requested"
    availability = {
        "depth_anything_v2": "disabled" if config.geometry_only else "not_requested",
        "dinov2": "disabled" if config.geometry_only else "not_requested",
        "chinese_clip": "not_requested",
    }

    if config.geometry_only:
        if mode == "auto":
            if config.auto_fallback_to_grid_on_geometry_only:
                warnings_out.append("当前为纯几何离线模式，已将 auto 回退为 grid 模式。")
                mode = "grid"
            else:
                raise ValueError("--geometry-only requires --mode grid, circle or perspective")
        lines, line_backend = detect_opencv_lines(image_bgr), "opencv_lsd"
        if mode == "symmetry":
            if symmetry_fallback_fn is not None:
                symmetry = symmetry_fallback_fn(image_bgr)
                availability["dinov2"] = "opencv_fallback"
            else:
                raise ValueError("--geometry-only requires --mode grid, circle or perspective")
        device = "cpu"
    else:
        if vision is None:
            raise ValueError("vision instance is required when geometry_only is False")
        device = str(vision.device)
        with contextlib.redirect_stdout(sys.stderr):
            if mode == "auto":
                try:
                    sig_scores = None
                    if config.multilabel:
                        mode, scores, sig_scores, _ = vision.classify_multilabel(
                            image_bgr, PROMPTS, margin=config.multilabel_margin
                        )
                    else:
                        mode, scores = vision.classify(image_bgr, PROMPTS)
                    availability["chinese_clip"] = "ready"
                    if scores:
                        if sig_scores is not None:
                            arbitration = arbitrate_geometry_mode(
                                image_bgr, scores, sigmoid_scores=sig_scores
                            )
                        else:
                            arbitration = arbitrate_geometry_mode(image_bgr, scores)
                        mode = arbitration["selected_mode"]
                        if max(scores.values()) < 0.35:
                            warnings_out.append(
                                f"Low auto-classification confidence ({max(scores.values()):.2f}); verify mode."
                            )
                except Exception as exc:
                    raise RuntimeError(
                        f"Chinese-CLIP auto mode failed: {exc}. Try an explicit --mode."
                    ) from exc
                finally:
                    if config.low_memory:
                        vision.release_model("chinese_clip")

            heavy_diag = (
                config.full_diagnostic
                if config.heavy_diagnostic is None
                else bool(config.heavy_diagnostic)
            )
            need_lines = mode in ("grid", "circle", "perspective") or config.full_diagnostic
            need_depth = mode == "grid" or config.need_depth_override or heavy_diag
            need_dino = mode == "symmetry" or heavy_diag

            if need_lines:
                lines, line_backend = vision.detect_lines(image_bgr)
                if config.low_memory:
                    vision.release_model("mlsd")
                if line_backend != "mlsd":
                    warnings_out.append("MLSD unavailable; using OpenCV LSD.")

            if need_depth:
                try:
                    depth_map = vision.estimate_depth(image_bgr)
                    availability["depth_anything_v2"] = "ready"
                except (RuntimeError, OSError, ValueError, ImportError) as exc:
                    availability["depth_anything_v2"] = "unavailable"
                    warnings_out.append(f"Depth unavailable: {exc}")
                finally:
                    if config.low_memory:
                        vision.release_model("depth_anything_v2")

            if need_dino:
                try:
                    features = vision.dinov2_patch_grid(image_bgr)
                    symmetry = analyze_symmetry(image_bgr, features, depth_map=depth_map)
                    availability["dinov2"] = "ready"
                except (RuntimeError, OSError, ValueError, ImportError) as exc:
                    availability["dinov2"] = "unavailable"
                    if mode == "symmetry":
                        raise RuntimeError(f"Symmetry mode requires DINOv2 patches: {exc}") from exc
                    warnings_out.append(f"Symmetry heatmap unavailable: {exc}")
                finally:
                    if config.low_memory:
                        vision.release_model("dinov2")

            if config.low_memory and config.release_vision_on_finish:
                vision.release()

    if mode == "grid" and (config.geometry_only or depth_map is None):
        warnings_out.append("Grid anomalies use relative brightness only; depth was not used.")

    if mode == "grid":
        result = analyze_grid(image_bgr, depth_map, lines)
    elif mode == "symmetry":
        if symmetry is None:
            raise RuntimeError("Symmetry analysis produced no result.")
        result = symmetry
    elif mode == "circle":
        result = analyze_circle_angle(image_bgr, lines)
    else:
        result = analyze_perspective(image_bgr, lines)

    metrics = result["metrics"]
    status = str(metrics.get("status", "unknown"))
    reliable = bool(metrics.get("reliable", status == "ok"))
    if not reliable:
        warnings_out.append(f"Geometry result marked unreliable (status={status}).")

    panel = make_diagnostic(
        image_bgr,
        result["overlay"],
        lines,
        depth_map,
        None if symmetry is None else symmetry["heatmap"],
        mode=mode,
        line_backend=line_backend,
        reliable=reliable,
    )

    return {
        "mode": mode,
        "requested_mode": requested_mode,
        "status": status,
        "reliable": reliable,
        "device": device,
        "scores": scores,
        "arbitration": arbitration,
        "lines": lines,
        "line_backend": line_backend,
        "depth_map": depth_map,
        "symmetry": symmetry,
        "result": result,
        "metrics": metrics,
        "availability": availability,
        "warnings": warnings_out,
        "panel": panel,
    }
