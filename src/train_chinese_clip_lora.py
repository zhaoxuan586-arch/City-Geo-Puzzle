"""Train a portable, attention-only ChineseCLIP LoRA adapter with anti-collapse loss and validation."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    import torch

BASE_MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
CHINESE_CLIP_MAX_TEXT_LENGTH = 52
QKV_PROJECTION_NAMES = {"query", "key", "value", "q_proj", "k_proj", "v_proj"}
QKVO_PROJECTION_NAMES = QKV_PROJECTION_NAMES | {"out_proj", "dense"}
MLP_PROJECTION_NAMES = {"fc1", "fc2", "intermediate", "dense"}
PROJECTION_NAMES = QKV_PROJECTION_NAMES  # backward-compatible alias
LORA_SCOPES = ("qkv", "qkvo", "qkvo_mlp")
CATEGORIES = ("grid", "symmetry", "circle", "perspective")
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}
DEFAULT_PAIRS = Path("data/train_pairs.jsonl")
DEFAULT_VAL_PAIRS = Path("data/val_pairs.jsonl")
DEFAULT_OUTPUT = Path("checkpoints/cn_clip_geo_lora")


@dataclass(frozen=True)
class Pair:
    image: Path
    text: str
    category: str | None = None
    categories: tuple[str, ...] = ()


def read_pairs(path: Path, image_root: Path | None = None) -> list[Pair]:
    """Resolve relative image paths against the manifest directory by default."""
    root = path.parent if image_root is None else image_root
    pairs = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            context = f"{path}, line {line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{context}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict) or any(
                not isinstance(row.get(field), str) or not row[field].strip()
                for field in ("image", "text")
            ):
                raise ValueError(f"{context}: expected non-empty image and text strings")
            raw_image = Path(row["image"]).expanduser()
            image = (root / raw_image).resolve()
            if not image.is_file() and image_root is None and not raw_image.is_absolute():
                cwd_candidate = raw_image.resolve()
                if cwd_candidate.is_file():
                    image = cwd_candidate
            if not image.is_file():
                raise ValueError(f"{context}: image does not exist: {image}")
            cat = row.get("category")
            category = cat.strip() if isinstance(cat, str) and cat.strip() else None
            raw_cats = row.get("categories")
            cats_list: list[str] = []
            if isinstance(raw_cats, list):
                for c in raw_cats:
                    if isinstance(c, str) and c.strip() in CAT_TO_IDX and c.strip() not in cats_list:
                        cats_list.append(c.strip())
            if category in CAT_TO_IDX and category not in cats_list:
                cats_list.insert(0, category)
            if category is None and cats_list:
                category = cats_list[0]
            pairs.append(Pair(image, row["text"].strip(), category, tuple(cats_list)))
    if len(pairs) < 2 or len({p.image for p in pairs}) < 2 or len({p.text for p in pairs}) < 2:
        raise ValueError("At least two distinct images and descriptions are required for negatives.")
    return pairs


def open_rgb(path: Path):
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot decode image {path}: {exc}") from exc


def augment_geometry_image(image, rng: random.Random):
    """Geometry-preserving augmentation for architectural photos (flip, conservative crop, color jitter).

    Inspired by OFA-Sys/Chinese-CLIP and CLIP-LoRA: preserves vertical symmetry axes,
    grid orientation, vanishing points, and circular structures while preventing small-set overfitting.
    """
    from PIL import Image, ImageEnhance, ImageOps

    img = image
    # 1. Horizontal flip (invariant for grid, symmetry, circle, perspective).
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)

    # 2. Conservative random crop (82%..100% area, keeping global architectural framing intact).
    w, h = img.size
    if min(w, h) >= 32 and rng.random() < 0.8:
        scale = rng.uniform(0.82, 1.0)
        aspect_jitter = rng.uniform(0.90, 1.11)
        crop_w = max(16, min(w, int(round(w * math.sqrt(scale * aspect_jitter)))))
        crop_h = max(16, min(h, int(round(h * math.sqrt(scale / aspect_jitter)))))
        if crop_w < w or crop_h < h:
            left = rng.randint(0, w - crop_w)
            top = rng.randint(0, h - crop_h)
            img = img.crop((left, top, left + crop_w, top + crop_h)).resize(
                (w, h), Image.Resampling.BICUBIC
            )

    # 3. Mild photometric jitter (day/night, weather, exposure variation).
    if rng.random() < 0.75:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.82, 1.18))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.82, 1.18))
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.85, 1.15))

    # 4. Occasional grayscale (improves structural focus over color bias).
    if rng.random() < 0.08:
        img = ImageOps.grayscale(img).convert("RGB")

    return img


def pair_batches(
    indices: list[int],
    batch_size: int,
    texts: list[str] | None = None,
) -> list[list[int]]:
    """Build contrastive batches (>=2 items) while minimizing duplicate texts per batch."""
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2 for contrastive negatives")
    if not indices:
        return []

    if texts is None:
        batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
    else:
        num_batches = max(1, math.ceil(len(indices) / batch_size))
        batches = [[] for _ in range(num_batches)]
        batch_texts: list[set[str]] = [set() for _ in range(num_batches)]
        for idx in indices:
            txt = texts[idx]
            # Prefer a non-full batch that does not already contain this text (and is least filled).
            candidates = [b for b in range(num_batches) if len(batches[b]) < batch_size]
            no_dup = [b for b in candidates if txt not in batch_texts[b]]
            pool = no_dup if no_dup else candidates
            target = min(pool, key=lambda b: len(batches[b]))
            batches[target].append(idx)
            batch_texts[target].add(txt)
        batches = [b for b in batches if b]

    # Rebalance any singleton tail batch without exceeding batch_size.
    batches.sort(key=len, reverse=True)
    while batches and len(batches[-1]) == 1:
        tail = batches.pop()
        if batches and len(batches[0]) > 2:
            batches.append([batches[0].pop(), *tail])
            batches.sort(key=len, reverse=True)
        # With batch_size == 2 and odd dataset size, omit one shuffled item.
    return batches


def find_attention_projections(
    model: torch.nn.Module,
    *,
    scope: str = "qkv",
) -> list[str]:
    """Match exact Linear paths in attention (and optional MLP) blocks, not embedding heads.

    Scopes:
      - 'qkv': Q/K/V attention projections (classic minimal LoRA).
      - 'qkvo': Q/K/V + attention output projection (CLIP-LoRA CVPRW 2024 default).
      - 'qkvo_mlp': Q/K/V/O + Transformer FFN/MLP linear layers.
    """
    from torch import nn

    if scope not in LORA_SCOPES:
        raise ValueError(f"Unsupported lora scope {scope!r}; expected one of {LORA_SCOPES}")

    modules = dict(model.named_modules())
    targets = []
    for name, module in modules.items():
        parent_name, _, leaf = name.rpartition(".")
        if not isinstance(module, nn.Linear):
            continue
        owner_type = type(modules[parent_name]).__name__.lower()
        parts = set(parent_name.split("."))
        in_attention = "attention" in owner_type or bool(parts & {"attention", "attn", "self_attn"})

        if in_attention:
            if scope == "qkv" and leaf in QKV_PROJECTION_NAMES:
                targets.append(name)
            elif scope in ("qkvo", "qkvo_mlp") and leaf in QKVO_PROJECTION_NAMES:
                targets.append(name)
        elif scope == "qkvo_mlp":
            # Include Transformer FFN/MLP projections (vision mlp.fc1/fc2, BERT intermediate/output.dense),
            # while excluding pooler, visual_projection, and text_projection heads.
            in_mlp = bool(parts & {"mlp", "intermediate"}) or (
                leaf == "dense" and "output" in parts and "attention" not in parts and "pooler" not in parts
            )
            if in_mlp and leaf in MLP_PROJECTION_NAMES:
                targets.append(name)

    if not targets:
        raise RuntimeError(f"No supported ChineseCLIP projections found for scope={scope!r}.")
    return sorted(targets)


class PairCollator:
    def __init__(
        self,
        processor,
        max_text_length: int,
        *,
        multilabel: bool = False,
        augment: bool = False,
        seed: int = 42,
    ):
        self.processor = processor
        self.max_text_length = min(int(max_text_length), CHINESE_CLIP_MAX_TEXT_LENGTH)
        self.multilabel = bool(multilabel)
        self.augment = bool(augment)
        self.rng = random.Random(seed)

    def __call__(self, pairs: list[Pair]):
        images = [
            augment_geometry_image(open_rgb(item.image), self.rng)
            if self.augment
            else open_rgb(item.image)
            for item in pairs
        ]
        output = self.processor(
            images=images,
            text=[item.text for item in pairs],
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )
        # Same image, identical text, or (in single-label mode) same geometry category are co-positives.
        positives = [
            [
                a.image == b.image
                or a.text == b.text
                or (not self.multilabel and a.category is not None and a.category == b.category)
                for b in pairs
            ]
            for a in pairs
        ]
        cat_ids = [CAT_TO_IDX.get(item.category or "", -1) for item in pairs]
        if not self.multilabel:
            return dict(output), positives, cat_ids
        ml_targets = []
        for item in pairs:
            vec = [0.0] * len(CATEGORIES)
            active = item.categories if item.categories else ((item.category,) if item.category in CAT_TO_IDX else ())
            for c in active:
                if c in CAT_TO_IDX:
                    vec[CAT_TO_IDX[c]] = 1.0
            ml_targets.append(vec)
        return dict(output), positives, cat_ids, ml_targets


def symmetric_clip_loss(logits: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
    """Multi-positive soft-target symmetric InfoNCE; reduces to standard CLIP CE when diagonal."""
    import torch
    import torch.nn.functional as F

    scores = logits.float()
    pos_mask = positives.to(dtype=torch.float32)
    row_targets = pos_mask / pos_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    col_targets = pos_mask / pos_mask.sum(dim=0, keepdim=True).clamp_min(1.0)
    row_loss = -(row_targets * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
    col_loss = -(col_targets * F.log_softmax(scores, dim=0)).sum(dim=0).mean()
    return 0.5 * (row_loss + col_loss)


def _encode_prompt_prototypes(model, processor, device, max_length: int):
    """Encode the 4-class inference prompts in main.PROMPTS into normalized class prototypes."""
    import torch
    import torch.nn.functional as F
    import main as analyzer_main
    from src.vision_models import extract_clip_text_features

    texts: list[str] = []
    slices: list[slice] = []
    for cat in CATEGORIES:
        prompts = analyzer_main.PROMPTS[cat]
        slices.append(slice(len(texts), len(texts) + len(prompts)))
        texts.extend(prompts)

    text_inputs = processor(
        text=texts,
        padding=True,
        truncation=True,
        max_length=min(max_length, CHINESE_CLIP_MAX_TEXT_LENGTH),
        return_tensors="pt",
    )
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    text_feats = F.normalize(extract_clip_text_features(model, **text_inputs).float(), dim=-1)
    return torch.stack([F.normalize(text_feats[s].mean(dim=0), dim=-1) for s in slices], dim=0)


def compute_prompt_cls_loss(
    model,
    processor,
    pixel_values: torch.Tensor,
    cat_ids: torch.Tensor,
    device,
    max_length: int,
) -> torch.Tensor:
    """Supervised 4-class cross-entropy directly aligned with main.PROMPTS prototypes."""
    import torch.nn.functional as F
    from src.vision_models import _unwrap_clip_model, extract_clip_image_features

    valid_mask = cat_ids >= 0
    if not valid_mask.any():
        return pixel_values.new_tensor(0.0)

    class_protos = _encode_prompt_prototypes(model, processor, device, max_length)
    img_feats = F.normalize(
        extract_clip_image_features(model, pixel_values=pixel_values[valid_mask]).float(),
        dim=-1,
    )
    base = _unwrap_clip_model(model)
    scale = base.logit_scale.exp().clamp(max=100.0).float()
    cls_logits = scale * (img_feats @ class_protos.T)
    return F.cross_entropy(cls_logits, cat_ids[valid_mask], label_smoothing=0.05)


def compute_prompt_multilabel_loss(
    model,
    processor,
    pixel_values: torch.Tensor,
    ml_targets: torch.Tensor,
    device,
    max_length: int,
    *,
    margin: float = 0.24,
) -> torch.Tensor:
    """Multi-label BCEWithLogitsLoss aligned with main.PROMPTS prototypes."""
    import torch.nn.functional as F
    from src.vision_models import _unwrap_clip_model, extract_clip_image_features

    valid_mask = ml_targets.sum(dim=1) > 0
    if not valid_mask.any():
        return pixel_values.new_tensor(0.0)

    class_protos = _encode_prompt_prototypes(model, processor, device, max_length)
    img_feats = F.normalize(
        extract_clip_image_features(model, pixel_values=pixel_values[valid_mask]).float(),
        dim=-1,
    )
    base = _unwrap_clip_model(model)
    scale = base.logit_scale.exp().clamp(max=40.0).float()
    logits = scale * (img_feats @ class_protos.T - float(margin))
    return F.binary_cross_entropy_with_logits(logits, ml_targets[valid_mask].float())


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float = 0.1
):
    """Linear warmup followed by cosine decay down to 10% of peak LR."""
    import torch

    total = max(1, int(total_steps))
    warmup = min(total, max(1, int(round(total * warmup_ratio)))) if total > 2 else 0

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total - warmup))
        progress = min(1.0, max(0.0, progress))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch(
    model,
    batches: Iterable,
    optimizer,
    device,
    *,
    accumulation_steps: int,
    max_grad_norm: float,
    scheduler=None,
    processor=None,
    max_length: int = CHINESE_CLIP_MAX_TEXT_LENGTH,
    cls_loss_weight: float = 0.65,
    multilabel: bool = False,
    multilabel_margin: float = 0.24,
    ema_state: dict[str, torch.Tensor] | None = None,
    ema_decay: float = 0.0,
) -> tuple[float, int, int]:
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    examples = steps = skipped = pending_batches = pending_examples = 0

    @torch.no_grad()
    def step(count: int):
        for param in params:
            if param.grad is not None:
                param.grad.div_(count)
        torch.nn.utils.clip_grad_norm_(
            params, max_grad_norm, error_if_nonfinite=True, foreach=False
        )
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if ema_state is not None and 0.0 < ema_decay < 1.0:
            for name, param in named_trainable:
                if name in ema_state:
                    ema_state[name].mul_(ema_decay).add_(param.detach().cpu(), alpha=1.0 - ema_decay)
                else:
                    ema_state[name] = param.detach().cpu().clone()

    for item in batches:
        raw_ml_targets = None
        if len(item) == 4:
            inputs, groups, raw_cat_ids, raw_ml_targets = item
        elif len(item) == 3:
            inputs, groups, raw_cat_ids = item
        else:
            inputs, groups = item
            raw_cat_ids = [-1] * len(groups)

        has_negatives = len(groups) >= 2 and not all(all(row) for row in groups)
        has_valid_cats = (
            processor is not None
            and cls_loss_weight > 0.0
            and (
                (multilabel and raw_ml_targets is not None and any(sum(row) > 0 for row in raw_ml_targets))
                or (not multilabel and any(c >= 0 for c in raw_cat_ids))
            )
        )
        if not has_negatives and not has_valid_cats:
            skipped += 1
            continue

        batch = {key: value.to(device) for key, value in inputs.items()}
        positives = torch.tensor(groups, dtype=torch.bool, device=device)

        clip_loss = None
        if has_negatives:
            output = model(**batch, return_loss=False, return_dict=True)
            clip_loss = symmetric_clip_loss(output.logits_per_image, positives)

        cls_loss = None
        if has_valid_cats:
            if multilabel and raw_ml_targets is not None:
                ml_tensor = torch.tensor(raw_ml_targets, dtype=torch.float32, device=device)
                cls_loss = compute_prompt_multilabel_loss(
                    model,
                    processor,
                    batch["pixel_values"],
                    ml_tensor,
                    device,
                    max_length,
                    margin=multilabel_margin,
                )
            else:
                cat_tensor = torch.tensor(raw_cat_ids, dtype=torch.long, device=device)
                cls_loss = compute_prompt_cls_loss(
                    model, processor, batch["pixel_values"], cat_tensor, device, max_length
                )

        if clip_loss is not None and cls_loss is not None:
            loss = (1.0 - cls_loss_weight) * clip_loss + cls_loss_weight * cls_loss
        elif cls_loss is not None:
            loss = cls_loss
        else:
            loss = clip_loss

        amount = len(groups)
        detached_loss = loss.detach().item()
        if not math.isfinite(detached_loss):
            raise RuntimeError("Non-finite contrastive loss. Check training images and learning rate.")
        (loss * amount).backward()
        loss_sum += detached_loss * amount
        examples += amount
        pending_examples += amount
        pending_batches += 1
        if pending_batches == accumulation_steps:
            step(pending_examples)
            steps += 1
            pending_batches = pending_examples = 0
    if pending_batches:
        step(pending_examples)
        steps += 1
    return (loss_sum / examples if examples else 0.0), steps, skipped


def evaluate_validation(
    model,
    processor,
    val_pairs: list[Pair],
    device,
    *,
    max_length: int,
    batch_size: int,
    multilabel: bool = False,
    multilabel_margin: float = 0.24,
) -> dict[str, float]:
    """Compute validation contrastive loss, retrieval Top-1, 4-class prompt accuracy, and optional multi-label F1."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from src.vision_models import _unwrap_clip_model, extract_clip_image_features, extract_clip_text_features

    model.eval()
    collate = PairCollator(processor, max_length, multilabel=multilabel)
    indices = list(range(len(val_pairs)))
    batches = pair_batches(indices, max(2, batch_size), [p.text for p in val_pairs])
    loader = DataLoader(val_pairs, batch_sampler=batches, collate_fn=collate, num_workers=0)

    val_loss_sum = 0.0
    val_examples = 0
    with torch.no_grad():
        for item in loader:
            inputs, groups = item[0], item[1]
            if len(groups) < 2 or all(all(row) for row in groups):
                continue
            batch = {key: value.to(device) for key, value in inputs.items()}
            positives = torch.tensor(groups, dtype=torch.bool, device=device)
            output = model(**batch, return_loss=False, return_dict=True)
            loss = symmetric_clip_loss(output.logits_per_image, positives)
            n = len(groups)
            val_loss_sum += loss.detach().item() * n
            val_examples += n

        # Full-catalog image-to-text retrieval across all unique validation captions.
        unique_texts: list[str] = []
        text_to_idx: dict[str, int] = {}
        text_to_cat: dict[str, str | None] = {}
        for pair in val_pairs:
            if pair.text not in text_to_idx:
                text_to_idx[pair.text] = len(unique_texts)
                unique_texts.append(pair.text)
                text_to_cat[pair.text] = pair.category

        text_inputs = processor(
            text=unique_texts,
            padding=True,
            truncation=True,
            max_length=min(max_length, CHINESE_CLIP_MAX_TEXT_LENGTH),
            return_tensors="pt",
        )
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        text_feats = F.normalize(extract_clip_text_features(model, **text_inputs).float(), dim=-1)

        img_feats_list = []
        for start in range(0, len(val_pairs), max(2, batch_size)):
            chunk = val_pairs[start:start + max(2, batch_size)]
            img_inputs = processor(
                images=[open_rgb(item.image) for item in chunk],
                return_tensors="pt",
            )
            img_inputs = {k: v.to(device) for k, v in img_inputs.items()}
            feats = F.normalize(extract_clip_image_features(model, **img_inputs).float(), dim=-1)
            img_feats_list.append(feats)
        img_feats = torch.cat(img_feats_list, dim=0)

        sim = img_feats @ text_feats.T
        preds = sim.argmax(dim=1).cpu().tolist()
        exact_hits = sum(
            unique_texts[pred] == pair.text for pred, pair in zip(preds, val_pairs)
        )
        i2t_top1 = exact_hits / len(val_pairs)

        metrics = {
            "val_loss": val_loss_sum / val_examples if val_examples else 0.0,
            "val_i2t_top1": i2t_top1,
        }
        if all(pair.category is not None for pair in val_pairs):
            cat_hits = sum(
                text_to_cat[unique_texts[pred]] == pair.category
                for pred, pair in zip(preds, val_pairs)
            )
            metrics["val_cat_top1"] = cat_hits / len(val_pairs)

        if all(pair.category in CAT_TO_IDX for pair in val_pairs):
            class_protos = _encode_prompt_prototypes(model, processor, device, max_length)
            proto_sim = img_feats @ class_protos.T
            cls_preds = proto_sim.argmax(dim=1).cpu().tolist()
            cls_hits = sum(
                CATEGORIES[p] == pair.category for p, pair in zip(cls_preds, val_pairs)
            )
            metrics["val_cls_acc"] = cls_hits / len(val_pairs)
            if multilabel:
                base = _unwrap_clip_model(model)
                scale = base.logit_scale.exp().clamp(max=40.0).float()
                sig_probs = torch.sigmoid(scale * (proto_sim - float(multilabel_margin))).cpu()
                pred_bin = sig_probs >= 0.5
                tp = fp = fn = 0
                for idx, pair in enumerate(val_pairs):
                    gt_set = set(pair.categories) if pair.categories else {pair.category}
                    for c_idx, c_name in enumerate(CATEGORIES):
                        p_val = bool(pred_bin[idx, c_idx].item())
                        g_val = c_name in gt_set
                        if p_val and g_val:
                            tp += 1
                        elif p_val and not g_val:
                            fp += 1
                        elif not p_val and g_val:
                            fn += 1
                denom = 2 * tp + fp + fn
                metrics["val_ml_f1"] = (2.0 * tp / denom) if denom > 0 else 0.0
    return metrics


def save_training_curves(history: list[dict[str, float]], out_path: Path) -> bool:
    """Save a PPT-ready training curve plot (Train/Val Loss & Val Top-1 Accuracy)."""
    if not history:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    epochs = [int(item["epoch"]) for item in history]
    train_losses = [float(item["train_loss"]) for item in history]
    has_val = all("val_loss" in item for item in history)

    fig, axes = plt.subplots(1, 2 if has_val else 1, figsize=(11, 4.4) if has_val else (6, 4.4), dpi=180)
    if not has_val:
        axes = [axes]

    ax_loss = axes[0]
    ax_loss.plot(epochs, train_losses, marker="o", linewidth=2.2, color="#2563EB", label="Train Loss")
    if has_val:
        val_losses = [float(item["val_loss"]) for item in history]
        ax_loss.plot(epochs, val_losses, marker="s", linewidth=2.2, color="#DC2626", label="Val Loss")
    ax_loss.set_title("Chinese-CLIP LoRA Joint Loss", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_xticks(epochs)
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_loss.legend(frameon=False)

    if has_val:
        ax_acc = axes[1]
        if all("val_cls_acc" in item for item in history):
            cls_acc = [float(item["val_cls_acc"]) * 100.0 for item in history]
            ax_acc.plot(epochs, cls_acc, marker="D", linewidth=2.4, color="#7C3AED", label="Val 4-Class Acc (%)")
        if all("val_cat_top1" in item for item in history):
            cat_acc = [float(item["val_cat_top1"]) * 100.0 for item in history]
            ax_acc.plot(epochs, cat_acc, marker="^", linewidth=2.0, color="#D97706", label="Val Category Top-1 (%)")
        i2t_acc = [float(item["val_i2t_top1"]) * 100.0 for item in history]
        ax_acc.plot(epochs, i2t_acc, marker="o", linewidth=1.8, color="#059669", label="Val Exact Caption Top-1 (%)")
        ax_acc.set_title("Validation Classification & Retrieval Accuracy", fontsize=12, fontweight="bold")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.set_ylim(0, 105)
        ax_acc.set_xticks(epochs)
        ax_acc.grid(True, linestyle="--", alpha=0.35)
        ax_acc.legend(frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def scale_lora_state_dict(
    lora_state: dict[str, torch.Tensor], alpha: float
) -> dict[str, torch.Tensor]:
    """WiSE-FT weight-space ensembling for LoRA: W_0 + alpha * (B @ A) by scaling lora_B."""
    scaled: dict[str, torch.Tensor] = {}
    for key, tensor in lora_state.items():
        if ".lora_B." in key:
            scaled[key] = tensor.clone().mul_(float(alpha))
        else:
            scaled[key] = tensor.clone()
    return scaled


def sweep_wise_ft_alpha(
    model,
    processor,
    val_pairs: list[Pair],
    base_lora_state: dict[str, torch.Tensor],
    device,
    *,
    max_length: int,
    batch_size: int,
    multilabel: bool = False,
    multilabel_margin: float = 0.24,
    alphas: tuple[float, ...] = (0.60, 0.75, 0.85, 0.95, 1.00),
) -> tuple[float, dict[str, float]]:
    """Find the optimal WiSE-FT interpolation factor alpha in (0, 1] on the validation set."""
    best_alpha = 1.0
    best_metrics: dict[str, float] = {}
    best_key: tuple[float, float, float] = (-1.0, -1.0, float("-inf"))
    for alpha in alphas:
        model.load_state_dict(scale_lora_state_dict(base_lora_state, alpha), strict=False)
        metrics = evaluate_validation(
            model,
            processor,
            val_pairs,
            device,
            max_length=max_length,
            batch_size=batch_size,
            multilabel=multilabel,
            multilabel_margin=multilabel_margin,
        )
        cls_acc = float(metrics.get("val_cls_acc", -1.0))
        ml_f1 = float(metrics.get("val_ml_f1", -1.0))
        i2t = float(metrics.get("val_i2t_top1", 0.0))
        # Primary: classification/F1; tie-breaker: zero-shot retrieval preservation (val_i2t_top1).
        score = (ml_f1, cls_acc, i2t) if multilabel else (cls_acc, i2t, -float(metrics["val_loss"]))
        if score > best_key:
            best_key = score
            best_alpha = float(alpha)
            best_metrics = metrics
    model.load_state_dict(scale_lora_state_dict(base_lora_state, best_alpha), strict=False)
    return best_alpha, best_metrics


def build_tip_adapter_cache(
    model,
    processor,
    train_pairs: list[Pair],
    val_pairs: list[Pair] | None,
    device,
    *,
    max_length: int,
    batch_size: int,
    out_path: Path,
) -> dict[str, float] | None:
    """Build a training-free Tip-Adapter visual prototype cache (tip_cache.npz).

    Inspired by gaopengcuhk/Tip-Adapter (ECCV 2022): caches L2-normalized training image
    embeddings and one-hot class labels, then tunes (alpha, beta) on val_pairs with zero gradients.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from src.vision_models import _unwrap_clip_model, extract_clip_image_features

    labeled_train = [p for p in train_pairs if p.category in CAT_TO_IDX]
    if len(labeled_train) < len(CATEGORIES):
        return None

    model.eval()
    keys_list = []
    labels = np.zeros((len(labeled_train), len(CATEGORIES)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(labeled_train), max(2, batch_size)):
            chunk = labeled_train[start:start + max(2, batch_size)]
            img_inputs = processor(
                images=[open_rgb(item.image) for item in chunk],
                return_tensors="pt",
            )
            img_inputs = {k: v.to(device) for k, v in img_inputs.items()}
            feats = F.normalize(extract_clip_image_features(model, **img_inputs).float(), dim=-1)
            keys_list.append(feats.cpu().numpy().astype(np.float32))
            for offset, item in enumerate(chunk):
                labels[start + offset, CAT_TO_IDX[item.category]] = 1.0

        keys = np.concatenate(keys_list, axis=0)  # (N_train, D)

        best_alpha = 1.0
        best_beta = 5.5
        best_val_acc = -1.0
        base_val_acc = -1.0

        if val_pairs is not None and all(p.category in CAT_TO_IDX for p in val_pairs):
            val_feats_list = []
            for start in range(0, len(val_pairs), max(2, batch_size)):
                chunk = val_pairs[start:start + max(2, batch_size)]
                img_inputs = processor(
                    images=[open_rgb(item.image) for item in chunk],
                    return_tensors="pt",
                )
                img_inputs = {k: v.to(device) for k, v in img_inputs.items()}
                feats = F.normalize(extract_clip_image_features(model, **img_inputs).float(), dim=-1)
                val_feats_list.append(feats.cpu().numpy().astype(np.float32))
            val_feats = np.concatenate(val_feats_list, axis=0)  # (N_val, D)

            class_protos = _encode_prompt_prototypes(model, processor, device, max_length).cpu().numpy()
            base = _unwrap_clip_model(model)
            scale = float(base.logit_scale.exp().clamp(max=100.0).float().item())
            clip_logits = scale * (val_feats @ class_protos.T)  # (N_val, C)
            gt = np.array([CAT_TO_IDX[p.category] for p in val_pairs], dtype=np.int64)
            base_val_acc = float((clip_logits.argmax(axis=1) == gt).mean())
            best_val_acc = base_val_acc

            affinity = val_feats @ keys.T  # (N_val, N_train) in [-1, 1]
            # Normalize per-class count so imbalanced caches stay fair.
            class_counts = np.maximum(labels.sum(axis=0, keepdims=True), 1.0)
            norm_labels = labels / class_counts * (len(labeled_train) / float(len(CATEGORIES)))

            for beta in (2.0, 4.0, 5.5, 8.0, 12.0):
                cache_logits = np.exp(-beta * (1.0 - affinity)) @ norm_labels
                cache_norm = cache_logits / np.maximum(cache_logits.sum(axis=1, keepdims=True), 1e-6)
                for alpha in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0):
                    fused = clip_logits + alpha * cache_norm
                    acc = float((fused.argmax(axis=1) == gt).mean())
                    if acc > best_val_acc + 1e-9:
                        best_val_acc = acc
                        best_alpha = float(alpha)
                        best_beta = float(beta)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        keys=keys,
        labels=labels,
        categories=np.array(CATEGORIES),
        alpha=np.array([best_alpha], dtype=np.float32),
        beta=np.array([best_beta], dtype=np.float32),
    )
    return {
        "tip_alpha": round(best_alpha, 4),
        "tip_beta": round(best_beta, 4),
        "tip_cache_size": int(len(labeled_train)),
        "val_cls_acc_before_tip": None if base_val_acc < 0 else round(base_val_acc, 6),
        "val_cls_acc_after_tip": None if best_val_acc < 0 else round(best_val_acc, 6),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--val-pairs", type=Path, default=None, help="Optional validation JSONL manifest.")
    p.add_argument("--image-root", type=Path, help="Base path for relative image paths in the JSONL.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gradient-accumulation-steps", type=int, default=1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.10)
    p.add_argument("--cls-loss-weight", type=float, default=0.65, help="Weight for supervised 4-class prompt CE/BCE loss [0, 1].")
    p.add_argument("--multilabel", action="store_true", help="Train native multi-label classifier using BCEWithLogitsLoss on categories lists.")
    p.add_argument("--multilabel-margin", type=float, default=0.24, help="Cosine similarity margin for multi-label sigmoid logits.")
    p.add_argument("--lora-scope", choices=LORA_SCOPES, default="qkv", help="Which Linear layers to adapt: qkv, qkvo (CLIP-LoRA), or qkvo_mlp.")
    p.add_argument("--use-rslora", action="store_true", help="Enable Rank-Stabilized LoRA scaling (alpha / sqrt(r)).")
    p.add_argument("--use-dora", action="store_true", help="Enable Weight-Decomposed Low-Rank Adaptation (DoRA).")
    p.add_argument("--augment", action="store_true", help="Enable geometry-preserving image augmentation during training.")
    p.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA decay for LoRA weights (e.g., 0.99); 0 disables.")
    p.add_argument("--wise-ft", action="store_true", help="Run WiSE-FT LoRA weight interpolation sweep on validation set after training.")
    p.add_argument("--build-tip-cache", action="store_true", help="Build training-free Tip-Adapter visual prototype cache (tip_cache.npz).")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--max-text-length", type=int, default=CHINESE_CLIP_MAX_TEXT_LENGTH)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Allow writing into a non-empty --output-dir.")
    p.add_argument("--check-data", action="store_true", help="Validate and decode input only; no models.")
    return p


def run(args: argparse.Namespace) -> None:
    cls_loss_weight = float(getattr(args, "cls_loss_weight", 0.65))
    multilabel = bool(getattr(args, "multilabel", False))
    multilabel_margin = float(getattr(args, "multilabel_margin", 0.24))
    lora_scope = str(getattr(args, "lora_scope", "qkv"))
    use_rslora = bool(getattr(args, "use_rslora", False))
    use_dora = bool(getattr(args, "use_dora", False))
    augment = bool(getattr(args, "augment", False))
    ema_decay = float(getattr(args, "ema_decay", 0.0))
    wise_ft = bool(getattr(args, "wise_ft", False))
    build_tip_cache = bool(getattr(args, "build_tip_cache", False))
    if (
        min(args.epochs, args.gradient_accumulation_steps, args.rank, args.alpha) < 1
        or min(args.batch_size, args.max_text_length) < 2
        or not 0 <= args.dropout < 1
        or not 0 <= args.weight_decay < 1
        or not 0 <= args.warmup_ratio <= 0.5
        or not 0.0 <= cls_loss_weight <= 1.0
        or not 0.0 <= ema_decay < 1.0
        or not all(math.isfinite(v) and v > 0 for v in (args.learning_rate, args.max_grad_norm))
    ):
        raise ValueError(
            "Invalid training limits: batch/text >= 2, positive steps/rank/rates, dropout/weight_decay/ema_decay in [0, 1), cls_loss_weight in [0, 1]."
        )
    pairs = read_pairs(args.pairs, args.image_root)
    val_path = args.val_pairs
    if val_path is None and args.pairs == DEFAULT_PAIRS and DEFAULT_VAL_PAIRS.is_file():
        val_path = DEFAULT_VAL_PAIRS
    val_pairs = read_pairs(val_path, args.image_root) if val_path is not None else None

    if args.check_data:
        for image in {pair.image for pair in pairs}:
            open_rgb(image)
        if val_pairs is not None:
            for image in {pair.image for pair in val_pairs}:
                open_rgb(image)
            print(f"Validated {len(pairs)} train pairs and {len(val_pairs)} val pairs.")
        else:
            print(f"Validated {len(pairs)} pairs in {args.pairs}")
        return
    if (
        not getattr(args, "overwrite", False)
        and args.output_dir.exists()
        and (not args.output_dir.is_dir() or any(args.output_dir.iterdir()))
    ):
        raise ValueError(f"Output directory is not empty: {args.output_dir}. Choose a new --output-dir or pass --overwrite.")

    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader

    from src.device_utils import choose_device
    from src.vision_models import load_chinese_clip

    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    base, processor = load_chinese_clip(local_files_only=args.local_files_only)
    targets = find_attention_projections(base, scope=lora_scope)
    max_length = min(
        args.max_text_length,
        CHINESE_CLIP_MAX_TEXT_LENGTH,
        int(base.config.text_config.max_position_embeddings),
    )
    lora_kwargs = {
        "task_type": None,
        "r": args.rank,
        "lora_alpha": args.alpha,
        "lora_dropout": args.dropout,
        "target_modules": targets,
        "bias": "none",
    }
    if use_rslora:
        lora_kwargs["use_rslora"] = True
    if use_dora:
        lora_kwargs["use_dora"] = True
    model = get_peft_model(base, LoraConfig(**lora_kwargs)).to(device=device, dtype=torch.float32)
    if args.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any((".lora_" not in name and ".lora_magnitude_vector" not in name) for name, _ in trainable):
        raise RuntimeError("Expected only LoRA parameter tensors to be trainable.")

    optimizer = torch.optim.AdamW(
        [param for _, param in trainable],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        foreach=False,
    )
    est_batches_per_epoch = max(1, len(pair_batches(list(range(len(pairs))), args.batch_size)))
    est_steps_per_epoch = max(1, math.ceil(est_batches_per_epoch / args.gradient_accumulation_steps))
    scheduler = build_cosine_warmup_scheduler(
        optimizer, total_steps=est_steps_per_epoch * args.epochs, warmup_ratio=args.warmup_ratio
    )

    print(
        f"Training FP32 on {device}; scope={lora_scope} ({len(targets)} projections), "
        f"{sum(p.numel() for _, p in trainable):,} trainable params, "
        f"r={args.rank}, alpha={args.alpha}, rslora={use_rslora}, dora={use_dora}, "
        f"augment={augment}, ema={ema_decay}, wise_ft={wise_ft}, tip_cache={build_tip_cache}, "
        f"dropout={args.dropout}, cls_loss_weight={cls_loss_weight}, multilabel={multilabel}, "
        f"margin={multilabel_margin}, max_len={max_length}."
    )
    collate = PairCollator(
        processor, max_length, multilabel=multilabel, augment=augment, seed=args.seed
    )
    texts = [p.text for p in pairs]
    updates = 0
    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_val_cls_acc = -1.0
    best_val_ml_f1 = -1.0
    best_score: tuple[float, float, float] = (-1.0, -1.0, float("-inf"))
    best_epoch = args.epochs
    best_lora_state: dict[str, torch.Tensor] | None = None
    ema_state: dict[str, torch.Tensor] | None = {} if ema_decay > 0.0 else None

    for epoch in range(args.epochs):
        order = list(range(len(pairs)))
        random.Random(args.seed + epoch).shuffle(order)
        batches = pair_batches(order, args.batch_size, texts=texts)
        omitted = len(order) - sum(map(len, batches))
        loader = DataLoader(pairs, batch_sampler=batches, collate_fn=collate, num_workers=0)
        loss, steps, skipped = train_epoch(
            model,
            loader,
            optimizer,
            device,
            accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            scheduler=scheduler,
            processor=processor,
            max_length=max_length,
            cls_loss_weight=cls_loss_weight,
            multilabel=multilabel,
            multilabel_margin=multilabel_margin,
            ema_state=ema_state,
            ema_decay=ema_decay,
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        record: dict[str, float] = {
            "epoch": epoch + 1,
            "train_loss": round(loss, 6),
            "lr": current_lr,
        }
        if not steps:
            print(f"Epoch {epoch + 1}/{args.epochs}: no batch with a negative pair.", file=sys.stderr)
        else:
            msg = (
                f"Epoch {epoch + 1}/{args.epochs}: train_loss={loss:.5f}, lr={current_lr:.2e}, "
                f"steps={steps}, skipped={skipped}, omitted={omitted}"
            )
            if val_pairs is not None:
                live_backup = None
                if ema_state:
                    live_backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in ema_state}
                    model.load_state_dict(ema_state, strict=False)

                val_metrics = evaluate_validation(
                    model,
                    processor,
                    val_pairs,
                    device,
                    max_length=max_length,
                    batch_size=args.batch_size,
                    multilabel=multilabel,
                    multilabel_margin=multilabel_margin,
                )
                record.update({k: round(v, 6) for k, v in val_metrics.items()})
                msg += f", val_loss={val_metrics['val_loss']:.5f}, val_i2t_top1={val_metrics['val_i2t_top1']:.4f}"
                if "val_cat_top1" in val_metrics:
                    msg += f", val_cat_top1={val_metrics['val_cat_top1']:.4f}"
                if "val_cls_acc" in val_metrics:
                    msg += f", val_cls_acc={val_metrics['val_cls_acc']:.4f}"
                if "val_ml_f1" in val_metrics:
                    msg += f", val_ml_f1={val_metrics['val_ml_f1']:.4f}"

                cur_cls = float(val_metrics.get("val_cls_acc", -1.0))
                cur_ml = float(val_metrics.get("val_ml_f1", -1.0))
                cur_score = (
                    (cur_ml, cur_cls, -float(val_metrics["val_loss"]))
                    if multilabel
                    else (-1.0, cur_cls, -float(val_metrics["val_loss"]))
                )
                if cur_score > best_score:
                    best_score = cur_score
                    best_val_loss = float(val_metrics["val_loss"])
                    best_val_cls_acc = cur_cls
                    best_val_ml_f1 = cur_ml
                    best_epoch = epoch + 1
                    best_lora_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                        if ".lora_" in k
                    }
                if live_backup is not None:
                    model.load_state_dict(live_backup, strict=False)
            print(msg)
        history.append(record)
        updates += steps

    if not updates:
        raise RuntimeError("No optimizer steps; supply more distinct image/text pairs or a larger batch.")

    if best_lora_state is not None:
        model.load_state_dict(best_lora_state, strict=False)
        if multilabel and best_val_ml_f1 >= 0.0:
            print(
                f"Restored best validation checkpoint from epoch {best_epoch} "
                f"(val_ml_f1={best_val_ml_f1:.4f}, val_cls_acc={best_val_cls_acc:.4f}, val_loss={best_val_loss:.5f})."
            )
        elif best_val_cls_acc >= 0.0:
            print(
                f"Restored best validation checkpoint from epoch {best_epoch} "
                f"(val_cls_acc={best_val_cls_acc:.4f}, val_loss={best_val_loss:.5f})."
            )
        else:
            print(f"Restored best validation checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.5f}).")
    elif ema_state:
        model.load_state_dict(ema_state, strict=False)

    wise_ft_alpha = None
    if wise_ft and val_pairs is not None:
        current_lora = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if ".lora_" in k
        }
        wise_ft_alpha, wise_metrics = sweep_wise_ft_alpha(
            model,
            processor,
            val_pairs,
            current_lora,
            device,
            max_length=max_length,
            batch_size=args.batch_size,
            multilabel=multilabel,
            multilabel_margin=multilabel_margin,
        )
        best_val_loss = float(wise_metrics.get("val_loss", best_val_loss))
        best_val_cls_acc = float(wise_metrics.get("val_cls_acc", best_val_cls_acc))
        best_val_ml_f1 = float(wise_metrics.get("val_ml_f1", best_val_ml_f1))
        print(
            f"WiSE-FT selected alpha={wise_ft_alpha:.2f} "
            f"(val_cls_acc={best_val_cls_acc:.4f}, val_i2t_top1={wise_metrics.get('val_i2t_top1', 0.0):.4f}, "
            f"val_loss={best_val_loss:.5f})."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True, save_embedding_layers=False)

    tip_info = None
    if build_tip_cache:
        tip_info = build_tip_adapter_cache(
            model,
            processor,
            pairs,
            val_pairs,
            device,
            max_length=max_length,
            batch_size=args.batch_size,
            out_path=args.output_dir / "tip_cache.npz",
        )
        if tip_info is not None:
            print(
                f"Saved Tip-Adapter cache ({tip_info['tip_cache_size']} keys, "
                f"alpha={tip_info['tip_alpha']}, beta={tip_info['tip_beta']}, "
                f"val_cls_acc: {tip_info['val_cls_acc_before_tip']} -> {tip_info['val_cls_acc_after_tip']})."
            )

    curves_saved = save_training_curves(history, args.output_dir / "training_curves.png")
    (args.output_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    from src.pipeline import compute_manifest_fingerprint

    train_fp = (
        compute_manifest_fingerprint(args.pairs)
        if getattr(args, "pairs", None) and Path(args.pairs).is_file()
        else None
    )
    val_fp = (
        compute_manifest_fingerprint(args.val_pairs)
        if getattr(args, "val_pairs", None) and Path(args.val_pairs).is_file()
        else None
    )
    (args.output_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "base_model": BASE_MODEL,
                "pairs": len(pairs),
                "val_pairs": 0 if val_pairs is None else len(val_pairs),
                "train_manifest": train_fp,
                "val_manifest": (
                    None
                    if val_fp is None
                    else {k: v for k, v in val_fp.items() if k != "images"}
                ),
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "best_val_loss": None if val_pairs is None else round(best_val_loss, 6),
                "best_val_cls_acc": None if best_val_cls_acc < 0.0 else round(best_val_cls_acc, 6),
                "best_val_ml_f1": None if best_val_ml_f1 < 0.0 else round(best_val_ml_f1, 6),
                "lora_scope": lora_scope,
                "use_rslora": use_rslora,
                "use_dora": use_dora,
                "augment": augment,
                "ema_decay": ema_decay,
                "wise_ft_alpha": wise_ft_alpha,
                "tip_adapter": tip_info,
                "multilabel": multilabel,
                "multilabel_margin": multilabel_margin,
                "cls_loss_weight": cls_loss_weight,
                "optimizer_steps": updates,
                "seed": args.seed,
                "batch_size": args.batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "warmup_ratio": args.warmup_ratio,
                "rank": args.rank,
                "alpha": args.alpha,
                "dropout": args.dropout,
                "max_text_length": max_length,
                "curves_plot": "training_curves.png" if curves_saved else None,
                "dtype": "float32",
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Saved PEFT adapter to {args.output_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"Training error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
