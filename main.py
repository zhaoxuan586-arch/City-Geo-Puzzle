"""Command-line entry for a single photo; stdout is one JSON document."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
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
from src.visualizer import make_diagnostic
from src.vision_models import VisionModels, detect_opencv_lines

PROMPTS = {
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
MODES = ("auto", *PROMPTS)
MAX_IMAGE_PIXELS = 36_000_000


def cli_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="auto")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--clip-lora", type=Path, help="Local PEFT adapter directory, auto mode only")
    parser.add_argument("--local-files-only", action="store_true", help="Never download weights")
    parser.add_argument("--geometry-only", action="store_true", help="Offline OpenCV baseline (grid/circle/perspective)")
    parser.add_argument(
        "--low-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Release each sub-model and clear device cache immediately after inference (recommended for 8GB Orin)",
    )
    parser.add_argument(
        "--full-diagnostic",
        action="store_true",
        help="Also run auxiliary depth/symmetry models for the 2x2 panel even when the active mode does not require them",
    )
    return parser


def load_photo(path):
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


def _atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as f:
            tmp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def run(args):
    if args.geometry_only and args.mode in ("auto", "symmetry"):
        raise ValueError("--geometry-only requires --mode grid, circle or perspective")
    if args.clip_lora is not None and args.mode != "auto":
        raise ValueError("--clip-lora applies only to --mode auto")
    if args.clip_lora is not None and not (args.clip_lora / "adapter_config.json").is_file():
        raise ValueError("--clip-lora requires a local PEFT adapter directory")

    low_memory = getattr(args, "low_memory", True)
    full_diagnostic = getattr(args, "full_diagnostic", False)
    image = load_photo(args.image)
    mode = args.mode
    warnings_out: list[str] = []
    scores = None
    arbitration = None
    depth_map = None
    symmetry = None
    lines = []
    line_backend = "not_requested"
    availability = {
        "depth_anything_v2": "disabled" if args.geometry_only else "not_requested",
        "dinov2": "disabled" if args.geometry_only else "not_requested",
        "chinese_clip": "not_requested",
    }

    if args.geometry_only:
        lines, line_backend = detect_opencv_lines(image), "opencv_lsd"
        device = "cpu"
    else:
        vision = VisionModels(
            device=args.device,
            clip_lora_path=args.clip_lora,
            local_files_only=args.local_files_only,
            low_memory=low_memory,
        )
        device = str(vision.device)
        with contextlib.redirect_stdout(sys.stderr):
            if mode == "auto":
                try:
                    mode, scores = vision.classify(image, PROMPTS)
                    availability["chinese_clip"] = "ready"
                    if scores:
                        arbitration = arbitrate_geometry_mode(image, scores)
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
                    if low_memory:
                        vision.release_model("chinese_clip")

            need_lines = mode in ("grid", "circle", "perspective") or full_diagnostic
            need_depth = mode == "grid" or full_diagnostic
            need_dino = mode == "symmetry" or full_diagnostic

            if need_lines:
                lines, line_backend = vision.detect_lines(image)
                if low_memory:
                    vision.release_model("mlsd")
                if line_backend != "mlsd":
                    warnings_out.append("MLSD unavailable; using OpenCV LSD.")

            if need_depth:
                try:
                    depth_map = vision.estimate_depth(image)
                    availability["depth_anything_v2"] = "ready"
                except (RuntimeError, OSError, ValueError, ImportError) as exc:
                    availability["depth_anything_v2"] = "unavailable"
                    warnings_out.append(f"Depth unavailable: {exc}")
                finally:
                    if low_memory:
                        vision.release_model("depth_anything_v2")

            if need_dino:
                try:
                    features = vision.dinov2_patch_grid(image)
                    symmetry = analyze_symmetry(image, features, depth_map=depth_map)
                    availability["dinov2"] = "ready"
                except (RuntimeError, OSError, ValueError, ImportError) as exc:
                    availability["dinov2"] = "unavailable"
                    if mode == "symmetry":
                        raise RuntimeError(f"Symmetry mode requires DINOv2 patches: {exc}") from exc
                    warnings_out.append(f"Symmetry heatmap unavailable: {exc}")
                finally:
                    if low_memory:
                        vision.release_model("dinov2")

            if low_memory:
                vision.release()

    if mode == "grid" and (args.geometry_only or depth_map is None):
        warnings_out.append("Grid anomalies use relative brightness only; depth was not used.")

    if mode == "grid":
        result = analyze_grid(image, depth_map, lines)
    elif mode == "symmetry":
        result = symmetry
    elif mode == "circle":
        result = analyze_circle_angle(image, lines)
    else:
        result = analyze_perspective(image, lines)

    metrics = result["metrics"]
    status = str(metrics.get("status", "unknown"))
    reliable = bool(metrics.get("reliable", status == "ok"))
    if not reliable:
        warnings_out.append(f"Geometry result marked unreliable (status={status}).")

    panel = make_diagnostic(
        image,
        result["overlay"],
        lines,
        depth_map,
        None if symmetry is None else symmetry["heatmap"],
        mode=mode,
        line_backend=line_backend,
        reliable=reliable,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    raster = args.out / f"{args.image.stem}_diagnostic.png"
    report = args.out / f"{args.image.stem}_analysis.json"
    height, width = image.shape[:2]
    payload = {
        "schema_version": 1,
        "mode": mode,
        "requested_mode": args.mode,
        "status": status,
        "reliable": reliable,
        "image": {
            "filename": args.image.name,
            "width": width,
            "height": height,
            "coordinate_frame": "EXIF-oriented image; top-left origin, x right, y down",
        },
        "device": device,
        "models": availability | {"wireframe": line_backend},
        "classification": None
        if scores is None
        else {
            "scores": scores,
            "lora": args.clip_lora is not None,
            **(
                {
                    "clip_top1": arbitration["clip_top1"],
                    "arbitrated": arbitration["arbitrated"],
                    "arbitration_reason": arbitration["arbitration_reason"],
                    "is_composite": arbitration["is_composite"],
                    "fused_scores": arbitration["fused_scores"],
                    "candidates": arbitration["candidates"],
                }
                if arbitration is not None
                else {}
            ),
        },
        "metrics": metrics,
        "warnings": warnings_out,
        "outputs": {"diagnostic": str(raster), "json": str(report)},
    }
    document = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ok, png = cv2.imencode(".png", panel)
    if not ok:
        raise RuntimeError("Could not encode diagnostic PNG")
    _atomic_write(raster, png.tobytes())
    _atomic_write(report, document.encode("utf-8"))
    return document


def main():
    parser = cli_parser()
    args = parser.parse_args()
    try:
        document = run(args)
    except (
        OSError,
        RuntimeError,
        ValueError,
        ImportError,
        cv2.error,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        print(f"city_geo_puzzle: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(document)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
