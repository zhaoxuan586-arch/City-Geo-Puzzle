"""Auto-generate clean multi-label geometry manifests using primary labels + CLIP/OpenCV dual-gating.

Usage:
    python -m src.build_multilabel_dataset \
      --clip-lora checkpoints/cn_clip_geo_lora/run-v2-cls/adapter \
      --device mps --local-files-only
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import main as analyzer_main
from src.mode_arbitrator import CATEGORIES, probe_opencv_geometry

DEFAULT_TRAIN_IN = Path("data/train_pairs.jsonl")
DEFAULT_VAL_IN = Path("data/val_pairs.jsonl")
DEFAULT_TRAIN_OUT = Path("data/train_multilabel.jsonl")
DEFAULT_VAL_OUT = Path("data/val_multilabel.jsonl")


def _resolve_image(raw_path: str, manifest_path: Path) -> Path:
    p = Path(raw_path).expanduser()
    if p.is_file():
        return p.resolve()
    rel = (manifest_path.parent / p).resolve()
    if rel.is_file():
        return rel
    raise FileNotFoundError(f"Image not found: {raw_path}")


def enrich_manifest(
    in_path: Path,
    out_path: Path,
    *,
    vision=None,
    clip_secondary_threshold: float = 0.12,
    sym_threshold: float = 0.76,
    grid_threshold: float = 0.85,
    circle_threshold: float = 0.85,
    persp_threshold: float = 0.84,
    allow_opencv_circle: bool = False,
    max_labels: int = 2,
) -> dict[str, int]:
    """Keep primary `category` and append high-confidence secondary labels via CLIP + OpenCV dual-gating."""
    thresholds = {
        "symmetry": sym_threshold,
        "grid": grid_threshold,
        "circle": circle_threshold,
        "perspective": persp_threshold,
    }
    rows_out: list[dict] = []
    pair_counts: Counter[str] = Counter()
    multi_count = 0

    with in_path.open(encoding="utf-8-sig") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    for ln in lines:
        row = json.loads(ln)
        primary = str(row.get("category", "")).strip()
        if primary not in CATEGORIES:
            rows_out.append(row)
            continue

        img_path = _resolve_image(row["image"], in_path)
        image_bgr = analyzer_main.load_photo(img_path)

        clip_scores: dict[str, float] | None = None
        if vision is not None:
            _, clip_scores = vision.classify(image_bgr, analyzer_main.PROMPTS)

        other_modes = [c for c in CATEGORIES if c != primary]
        if clip_scores is not None:
            # Dual-gate: only probe modes that also have genuine visual-semantic support from CLIP.
            candidate_modes = [
                m for m in other_modes if float(clip_scores.get(m, 0.0)) >= clip_secondary_threshold
            ]
        else:
            # Pure OpenCV fallback: skip loose HoughCircles unless explicitly requested.
            candidate_modes = [
                m for m in other_modes if (m != "circle" or allow_opencv_circle)
            ]

        probes = probe_opencv_geometry(image_bgr, candidate_modes) if candidate_modes else {}

        scored_secondaries: list[tuple[str, float]] = []
        for m, info in probes.items():
            if info.get("reliable") and float(info["score"]) >= thresholds[m]:
                rank_score = (
                    float(clip_scores.get(m, 0.0)) * 0.6 + float(info["score"]) * 0.4
                    if clip_scores is not None
                    else float(info["score"])
                )
                scored_secondaries.append((m, rank_score))
        scored_secondaries.sort(key=lambda item: item[1], reverse=True)

        cats = [primary]
        for m, _ in scored_secondaries[: max(0, max_labels - 1)]:
            cats.append(m)

        if len(cats) >= 2:
            multi_count += 1
            key = "+".join(sorted(cats))
            pair_counts[key] += 1
        else:
            pair_counts[primary] += 1

        enriched = dict(row)
        enriched["categories"] = cats
        rows_out.append(enriched)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "total": len(rows_out),
        "multilabel": multi_count,
        "single_label": len(rows_out) - multi_count,
        "breakdown": dict(pair_counts.most_common()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-in", type=Path, default=DEFAULT_TRAIN_IN)
    p.add_argument("--val-in", type=Path, default=DEFAULT_VAL_IN)
    p.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    p.add_argument("--val-out", type=Path, default=DEFAULT_VAL_OUT)
    p.add_argument("--clip-lora", type=Path, default=None, help="Optional trained LoRA adapter for semantic dual-gating.")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--clip-secondary-threshold", type=float, default=0.12)
    p.add_argument("--sym-threshold", type=float, default=0.76)
    p.add_argument("--grid-threshold", type=float, default=0.85)
    p.add_argument("--circle-threshold", type=float, default=0.85)
    p.add_argument("--persp-threshold", type=float, default=0.84)
    p.add_argument("--allow-opencv-circle", action="store_true")
    p.add_argument("--max-labels", type=int, default=2)
    args = p.parse_args(argv)

    vision = None
    if args.clip_lora is not None:
        from src.vision_models import VisionModels

        vision = VisionModels(
            device=args.device,
            clip_lora_path=args.clip_lora,
            local_files_only=args.local_files_only,
        )

    for label, inp, outp in (
        ("Train", args.train_in, args.train_out),
        ("Val", args.val_in, args.val_out),
    ):
        if not inp.is_file():
            print(f"[{label}] Skipped (not found): {inp}")
            continue
        stats = enrich_manifest(
            inp,
            outp,
            vision=vision,
            clip_secondary_threshold=args.clip_secondary_threshold,
            sym_threshold=args.sym_threshold,
            grid_threshold=args.grid_threshold,
            circle_threshold=args.circle_threshold,
            persp_threshold=args.persp_threshold,
            allow_opencv_circle=args.allow_opencv_circle,
            max_labels=args.max_labels,
        )
        print(
            f"[{label}] Saved {outp} | total={stats['total']}, "
            f"multi-label={stats['multilabel']} ({stats['multilabel'] / max(1, stats['total']) * 100:.1f}%), "
            f"single={stats['single_label']}"
        )
        print(f"  Distribution: {stats['breakdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
