"""Evaluate Zero-shot Chinese-CLIP vs LoRA adapter on val_pairs.jsonl."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import PROMPTS, compute_manifest_fingerprint, load_photo, wilson_ci
from src.vision_models import (
    VisionModels,
    extract_clip_image_features,
    extract_clip_text_features,
)

CATEGORIES = ("grid", "symmetry", "circle", "perspective")


def check_checkpoint_leakage(lora_dir: Path, eval_rows: list[dict[str, Any]]) -> list[str]:
    """Return sorted overlapping image paths if checkpoint training_metadata.json overlaps eval_rows."""
    candidates = [lora_dir / "training_metadata.json", lora_dir.parent / "training_metadata.json"]
    meta_path = next((p for p in candidates if p.is_file()), None)
    if meta_path is None:
        return []
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    train_manifest = meta.get("train_manifest") or {}
    train_images = {
        str(item).strip().replace("\\", "/")
        for item in (train_manifest.get("images") or [])
        if str(item).strip()
    }
    if not train_images:
        return []
    eval_images = {
        str(r.get("image") or "").strip().replace("\\", "/")
        for r in eval_rows
        if str(r.get("image") or "").strip()
    }
    return sorted(train_images & eval_images)


def load_val_pairs(jsonl_path: Path) -> list[dict[str, Any]]:
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No validation pairs found in {jsonl_path}")
    return rows


def compute_retrieval_metrics(sim_matrix: np.ndarray, categories: list[str]) -> dict[str, float]:
    """Compute image-to-text Top-1, Top-3, and Top-1 category accuracy from an (N, N) similarity matrix."""
    n = int(sim_matrix.shape[0])
    if n == 0:
        return {"i2t_top1": 0.0, "i2t_top3": 0.0, "i2t_category_top1": 0.0}
    order = np.argsort(-sim_matrix, axis=1)
    top1_hits = sum(int(order[i, 0] == i) for i in range(n))
    k = min(3, sim_matrix.shape[1])
    top3_hits = sum(int(i in order[i, :k]) for i in range(n))
    cat_hits = sum(int(categories[order[i, 0]] == categories[i]) for i in range(n))
    return {
        "i2t_top1": round(top1_hits / n, 4),
        "i2t_top3": round(top3_hits / n, 4),
        "i2t_category_top1": round(cat_hits / n, 4),
    }


def _evaluate_model(
    rows: list[dict[str, Any]],
    *,
    root_dir: Path,
    device: str,
    clip_lora: Path | None,
    local_files_only: bool,
    tta: bool = True,
    use_tip_cache: bool = True,
) -> dict[str, Any]:
    import torch
    from PIL import Image

    vision = VisionModels(
        device=device,
        clip_lora_path=clip_lora,
        local_files_only=local_files_only,
        low_memory=False,
    )
    try:
        from src.device_utils import autocast_context

        model, processor = vision.load_clip()
        correct_total = 0
        per_class_correct = {c: 0 for c in CATEGORIES}
        per_class_total = {c: 0 for c in CATEGORIES}
        confusion_matrix = {gt: {pred: 0 for pred in CATEGORIES} for gt in CATEGORIES}
        misclassified_samples: list[dict[str, Any]] = []

        image_embeds = []
        texts = [str(r["text"]) for r in rows]
        categories = [str(r["category"]) for r in rows]

        for row in rows:
            img_path = Path(row["image"])
            if not img_path.is_absolute():
                img_path = root_dir / img_path
            bgr = load_photo(img_path)
            pred_mode, raw_scores = vision.classify(
                bgr, PROMPTS, tta=tta, use_tip_cache=use_tip_cache
            )
            gt_cat = str(row["category"])
            per_class_total[gt_cat] = per_class_total.get(gt_cat, 0) + 1
            if gt_cat in confusion_matrix and pred_mode in confusion_matrix[gt_cat]:
                confusion_matrix[gt_cat][pred_mode] += 1
            if pred_mode == gt_cat:
                correct_total += 1
                per_class_correct[gt_cat] = per_class_correct.get(gt_cat, 0) + 1
            else:
                clean_scores = {
                    str(k): round(float(v), 4) for k, v in (raw_scores or {}).items()
                }
                pred_score = float(clean_scores.get(pred_mode, 0.0))
                gt_score = float(clean_scores.get(gt_cat, 0.0))
                misclassified_samples.append(
                    {
                        "image": str(row["image"]),
                        "gt": gt_cat,
                        "pred": str(pred_mode),
                        "margin": round(pred_score - gt_score, 4),
                        "scores": clean_scores,
                    }
                )

            pil_img = Image.fromarray(bgr[:, :, ::-1])
            inputs = processor(images=pil_img, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=vision.device, dtype=vision.dtype)
            with torch.inference_mode(), autocast_context(vision.device, vision.dtype):
                feat = extract_clip_image_features(model, pixel_values=pixel_values).float()
                feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            image_embeds.append(feat.detach().cpu().numpy()[0])

        text_inputs = processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=52,
        )
        text_inputs = {k: v.to(vision.device) for k, v in text_inputs.items()}
        with torch.inference_mode(), autocast_context(vision.device, vision.dtype):
            text_feats = extract_clip_text_features(model, **text_inputs).float()
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        text_np = text_feats.detach().cpu().numpy()
        img_np = np.stack(image_embeds, axis=0)
        sim_matrix = img_np @ text_np.T

        retrieval = compute_retrieval_metrics(sim_matrix, categories)
        per_class_acc = {
            c: round(per_class_correct[c] / max(1, per_class_total[c]), 4)
            for c in CATEGORIES
        }
        per_class_ci95 = {
            c: list(wilson_ci(per_class_correct[c], per_class_total[c]))
            for c in CATEGORIES
        }
        cls_ci95 = list(wilson_ci(correct_total, len(rows)))
        i2t_cat_hits = round(float(retrieval.get("i2t_category_top1", 0.0)) * len(rows))
        i2t_cat_ci95 = list(wilson_ci(i2t_cat_hits, len(rows)))
        misclassified_samples.sort(key=lambda item: (-item["margin"], item["gt"], item["image"]))
        return {
            "num_samples": len(rows),
            "cls_accuracy": round(correct_total / max(1, len(rows)), 4),
            "cls_accuracy_ci95": cls_ci95,
            "per_class_accuracy": per_class_acc,
            "per_class_accuracy_ci95": per_class_ci95,
            "per_class_counts": per_class_total,
            "i2t_category_top1_ci95": i2t_cat_ci95,
            "confusion_matrix": confusion_matrix,
            "misclassified_count": len(misclassified_samples),
            "misclassified_samples": misclassified_samples,
            **retrieval,
        }
    finally:
        vision.release()


def _format_pct(v: float) -> str:
    return f"{v * 100:6.2f}%"


def _format_delta(a: float, b: float) -> str:
    d = (b - a) * 100.0
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:5.2f}%"


def print_comparison_table(zero_shot: dict[str, Any], lora: dict[str, Any] | None) -> None:
    print("\n" + "=" * 72)
    print(f"Chinese-CLIP 验证集评估结果（N = {zero_shot['num_samples']}）")
    print("=" * 72)
    header = f"{'指标 (Metric)':<28} | {'Zero-shot':>10}"
    if lora is not None:
        header += f" | {'LoRA':>10} | {'Delta':>10}"
    print(header)
    print("-" * len(header))

    rows = [
        ("4-Class 总体准确率", zero_shot["cls_accuracy"], None if not lora else lora["cls_accuracy"]),
        ("  - grid 准确率", zero_shot["per_class_accuracy"]["grid"], None if not lora else lora["per_class_accuracy"]["grid"]),
        ("  - symmetry 准确率", zero_shot["per_class_accuracy"]["symmetry"], None if not lora else lora["per_class_accuracy"]["symmetry"]),
        ("  - circle 准确率", zero_shot["per_class_accuracy"]["circle"], None if not lora else lora["per_class_accuracy"]["circle"]),
        ("  - perspective 准确率", zero_shot["per_class_accuracy"]["perspective"], None if not lora else lora["per_class_accuracy"]["perspective"]),
        ("图文检索 i2t Top-1", zero_shot["i2t_top1"], None if not lora else lora["i2t_top1"]),
        ("图文检索 i2t Top-3", zero_shot["i2t_top3"], None if not lora else lora["i2t_top3"]),
        ("图文检索类别 Top-1", zero_shot["i2t_category_top1"], None if not lora else lora["i2t_category_top1"]),
    ]
    for label, z_val, l_val in rows:
        line = f"{label:<26} | {_format_pct(z_val):>10}"
        if l_val is not None:
            line += f" | {_format_pct(l_val):>10} | {_format_delta(z_val, l_val):>10}"
        print(line)
    print("=" * 72)

    target = lora if lora is not None else zero_shot
    target_name = "LoRA" if lora is not None else "Zero-shot"
    cm = target.get("confusion_matrix")
    if cm:
        print(f"\n[{target_name}] 4×4 混淆矩阵 (行=真实标签 GT, 列=预测标签 Pred):")
        corner = "GT / Pred"
        cm_header = f"{corner:<14} | " + " | ".join(f"{c:>11}" for c in CATEGORIES)
        print(cm_header)
        print("-" * len(cm_header))
        for gt in CATEGORIES:
            counts_str = " | ".join(f"{cm.get(gt, {}).get(pred, 0):>11d}" for pred in CATEGORIES)
            print(f"{gt:<14} | {counts_str}")
    misses = target.get("misclassified_samples") or []
    if misses:
        print(f"\n[{target_name}] 错分样本明细 (共 {len(misses)} 条，按错分置信度差值降序):")
        for item in misses[:15]:
            print(
                f"  - {item['image']} | GT={item['gt']} -> Pred={item['pred']} "
                f"(margin=+{item['margin']:.4f})"
            )
        if len(misses) > 15:
            print(f"  ... 其余 {len(misses) - 15} 条详见输出 JSON 报告")
    print()


def cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-jsonl", type=Path, default=ROOT / "data" / "val_pairs.jsonl")
    parser.add_argument("--clip-lora", type=Path, default=None, help="Path to local PEFT LoRA adapter directory")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True, help="Enable horizontal-flip TTA during evaluation")
    parser.add_argument("--tip-cache", action=argparse.BooleanOptionalAction, default=True, help="Enable Tip-Adapter cache fusion if tip_cache.npz exists")
    parser.add_argument("--allow-leakage", action="store_true", help="Bypass checkpoint train/val overlap guard (debug only)")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_lora_report.json")
    return parser


def main() -> int:
    args = cli_parser().parse_args()
    rows = load_val_pairs(args.val_jsonl)
    val_fingerprint = compute_manifest_fingerprint(args.val_jsonl)

    lora_dir = args.clip_lora
    if lora_dir is not None:
        if not (lora_dir / "adapter_config.json").is_file() and (lora_dir / "adapter" / "adapter_config.json").is_file():
            lora_dir = lora_dir / "adapter"
        if not (lora_dir / "adapter_config.json").is_file():
            raise ValueError(f"--clip-lora directory missing adapter_config.json: {lora_dir}")
        overlap = check_checkpoint_leakage(lora_dir, rows)
        if overlap and not args.allow_leakage:
            raise ValueError(
                f"Data leakage detected: {len(overlap)} evaluation images appear in checkpoint train_manifest "
                f"(first 3: {overlap[:3]}). Re-train on the current split or pass --allow-leakage to override."
            )

    zero_shot = _evaluate_model(
        rows,
        root_dir=ROOT,
        device=args.device,
        clip_lora=None,
        local_files_only=args.local_files_only,
        tta=args.tta,
        use_tip_cache=False,
    )
    lora_res = None
    if lora_dir is not None:
        lora_res = _evaluate_model(
            rows,
            root_dir=ROOT,
            device=args.device,
            clip_lora=lora_dir,
            local_files_only=args.local_files_only,
            tta=args.tta,
            use_tip_cache=args.tip_cache,
        )

    print_comparison_table(zero_shot, lora_res)
    report = {
        "val_jsonl": str(args.val_jsonl),
        "val_manifest": {k: v for k, v in val_fingerprint.items() if k != "images"},
        "clip_lora": str(lora_dir) if lora_dir else None,
        "zero_shot": zero_shot,
        "lora": lora_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"评估报告已保存至: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
