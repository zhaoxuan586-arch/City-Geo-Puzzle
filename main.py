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

from src.geometry_analyzers import analyze_circle_angle, analyze_grid, analyze_perspective, analyze_symmetry
from src.visualizer import make_diagnostic
from src.vision_models import VisionModels, detect_opencv_lines

PROMPTS = {
    "grid": ["规则排列的楼房外立面，重复的矩形窗格与水平垂直网格", "多行多列的门窗，建筑立面格子结构"],
    "symmetry": ["正面拍摄的左右对称建筑，中轴两侧有相似的门廊、窗户或装饰", "建筑正面左右近似镜像，有局部不对称"],
    "circle": ["钟表圆盘或圆形刻度盘，圆心有明显指针", "圆形轮盘，从中心伸出一根径向指针"],
    "perspective": ["城市街道、走廊或隧道，斜线向远方一个消失点汇聚", "具有强烈纵深的街景，建筑边缘沿透视方向收敛"],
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
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                         delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        os.replace(tmp, path)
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
    image = load_photo(args.image)
    mode = args.mode
    warnings_out = []
    scores = None
    depth_map = None
    symmetry = None
    vision = None
    availability = {"depth_anything_v2": "disabled", "dinov2": "disabled", "chinese_clip": "not_requested"}
    if args.geometry_only:
        lines, line_backend = detect_opencv_lines(image), "opencv_lsd"
        device = "cpu"
    else:
        vision = VisionModels(device=args.device, clip_lora_path=args.clip_lora,
                              local_files_only=args.local_files_only)
        device = str(vision.device)
        with contextlib.redirect_stdout(sys.stderr):
            if mode == "auto":
                try:
                    mode, scores = vision.classify(image, PROMPTS)
                    availability["chinese_clip"] = "ready"
                except Exception as exc:
                    raise RuntimeError(f"Chinese-CLIP auto mode failed: {exc}. Try an explicit --mode.") from exc
                finally:
                    vision.release()

            lines, line_backend = vision.detect_lines(image)
            vision.release()
            if line_backend != "mlsd":
                warnings_out.append("MLSD unavailable; using OpenCV LSD.")
            try:
                depth_map = vision.estimate_depth(image)
                availability["depth_anything_v2"] = "ready"
            except (RuntimeError, OSError, ValueError, ImportError) as exc:
                availability["depth_anything_v2"] = "unavailable"
                warnings_out.append(f"Depth unavailable: {exc}")
            finally:
                vision.release()

            try:
                features = vision.dinov2_patch_grid(image)
                symmetry = analyze_symmetry(image, features)
                availability["dinov2"] = "ready"
            except (RuntimeError, OSError, ValueError, ImportError) as exc:
                availability["dinov2"] = "unavailable"
                if mode == "symmetry":
                    raise RuntimeError(f"Symmetry mode requires DINOv2 patches: {exc}") from exc
                warnings_out.append(f"Symmetry heatmap unavailable: {exc}")
            finally:
                vision.release()

    if args.geometry_only or depth_map is None:
        if mode == "grid":
            warnings_out.append("Grid anomalies use relative brightness only; depth was not used.")
    if mode == "grid":
        result = analyze_grid(image, depth_map, lines)
    elif mode == "symmetry":
        result = symmetry
    elif mode == "circle":
        result = analyze_circle_angle(image, lines)
    else:
        result = analyze_perspective(image, lines)
    panel = make_diagnostic(image, result["overlay"], lines, depth_map,
                            None if symmetry is None else symmetry["heatmap"],
                            mode=mode, line_backend=line_backend)
    args.out.mkdir(parents=True, exist_ok=True)
    raster = args.out / f"{args.image.stem}_diagnostic.png"
    report = args.out / f"{args.image.stem}_analysis.json"
    height, width = image.shape[:2]
    payload = {
        "schema_version": 1,
        "mode": mode,
        "requested_mode": args.mode,
        "image": {"filename": args.image.name, "width": width, "height": height,
                  "coordinate_frame": "EXIF-oriented image; top-left origin, x right, y down"},
        "device": device,
        "models": availability | {"wireframe": line_backend},
        "classification": None if scores is None else {"scores": scores, "lora": args.clip_lora is not None},
        "metrics": result["metrics"],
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
    except (OSError, RuntimeError, ValueError, ImportError, cv2.error, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        print(f"city_geo_puzzle: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(document)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
