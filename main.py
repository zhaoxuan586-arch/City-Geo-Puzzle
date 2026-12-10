"""Command-line entry for a single photo; stdout is one JSON document."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
from PIL import Image

from src.pipeline import (
    AnalysisConfig,
    MAX_IMAGE_PIXELS,
    MODES,
    PROMPTS,
    atomic_write,
    build_classification_payload,
    load_photo,
    run_geometry_pipeline,
)
from src.vision_models import VisionModels

# Backward-compatible alias for scripts/tests importing main._atomic_write.
_atomic_write = atomic_write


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

    vision = None
    if not args.geometry_only:
        vision = VisionModels(
            device=args.device,
            clip_lora_path=args.clip_lora,
            local_files_only=args.local_files_only,
            low_memory=low_memory,
        )

    outcome = run_geometry_pipeline(
        image,
        config=AnalysisConfig(
            mode=args.mode,
            geometry_only=bool(args.geometry_only),
            low_memory=bool(low_memory),
            full_diagnostic=bool(full_diagnostic),
            release_vision_on_finish=bool(low_memory),
        ),
        vision=vision,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    raster = args.out / f"{args.image.stem}_diagnostic.png"
    report = args.out / f"{args.image.stem}_analysis.json"
    height, width = image.shape[:2]
    payload = {
        "schema_version": 1,
        "mode": outcome["mode"],
        "requested_mode": args.mode,
        "status": outcome["status"],
        "reliable": outcome["reliable"],
        "image": {
            "filename": args.image.name,
            "width": width,
            "height": height,
            "coordinate_frame": "EXIF-oriented image; top-left origin, x right, y down",
        },
        "device": outcome["device"],
        "models": outcome["availability"] | {"wireframe": outcome["line_backend"]},
        "classification": build_classification_payload(
            outcome["scores"],
            outcome["arbitration"],
            lora=args.clip_lora is not None,
            include_multilabel_fields=False,
        ),
        "metrics": outcome["metrics"],
        "warnings": outcome["warnings"],
        "outputs": {"diagnostic": str(raster), "json": str(report)},
    }
    document = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ok, png = cv2.imencode(".png", outcome["panel"])
    if not ok:
        raise RuntimeError("Could not encode diagnostic PNG")
    atomic_write(raster, png.tobytes())
    atomic_write(report, document.encode("utf-8"))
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
