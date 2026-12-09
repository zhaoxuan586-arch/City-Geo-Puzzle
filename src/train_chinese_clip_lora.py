"""Train a portable, attention-only ChineseCLIP LoRA adapter."""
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
PROJECTION_NAMES = {"query", "key", "value", "q_proj", "k_proj", "v_proj"}
DEFAULT_PAIRS = Path("data/train_pairs.jsonl")
DEFAULT_OUTPUT = Path("checkpoints/cn_clip_geo_lora")


@dataclass(frozen=True)
class Pair:
    image: Path
    text: str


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
            image = (root / Path(row["image"]).expanduser()).resolve()
            if not image.is_file():
                raise ValueError(f"{context}: image does not exist: {image}")
            pairs.append(Pair(image, row["text"].strip()))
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


def pair_batches(indices: list[int], batch_size: int) -> list[list[int]]:
    """Avoid singleton contrastive batches without exceeding the memory limit."""
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2 for contrastive negatives")
    batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
    if batches and len(batches[-1]) == 1:
        tail = batches.pop()
        if batches and len(batches[-1]) > 2:
            batches.append([batches[-1].pop(), *tail])
        # With a cap of 2, an odd-sized epoch must omit one shuffled item.
    return batches


def find_attention_projections(model: torch.nn.Module) -> list[str]:
    """Match exact Linear paths in attention blocks, not the embedding heads."""
    from torch import nn

    modules = dict(model.named_modules())
    targets = []
    for name, module in modules.items():
        parent_name, _, leaf = name.rpartition(".")
        if not isinstance(module, nn.Linear) or leaf not in PROJECTION_NAMES:
            continue
        owner_type = type(modules[parent_name]).__name__.lower()
        if "attention" in owner_type or any(
            part in {"attention", "attn", "self_attn"} for part in parent_name.split(".")
        ):
            targets.append(name)
    if not targets:
        raise RuntimeError("No supported ChineseCLIP Q/K/V attention projections found.")
    return sorted(targets)


class PairCollator:
    def __init__(self, processor, max_text_length: int):
        self.processor = processor
        self.max_text_length = max_text_length

    def __call__(self, pairs: list[Pair]):
        output = self.processor(
            images=[open_rgb(item.image) for item in pairs],
            text=[item.text for item in pairs],
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )
        # Known matches must not become false negatives if IDs or captions repeat.
        positives = [
            [a.image == b.image or a.text == b.text for b in pairs] for a in pairs
        ]
        return dict(output), positives


def symmetric_clip_loss(logits: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
    """Image-to-text and text-to-image InfoNCE; diagonal-only equals CLIP CE."""
    scores = logits.float()
    matched = scores.masked_fill(~positives, float("-inf"))
    row = scores.logsumexp(dim=1) - matched.logsumexp(dim=1)
    col = scores.logsumexp(dim=0) - matched.logsumexp(dim=0)
    return (row.mean() + col.mean()) * 0.5


def train_epoch(
    model, batches: Iterable, optimizer, device, *, accumulation_steps: int, max_grad_norm: float
) -> tuple[float, int, int]:
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    examples = steps = skipped = pending_batches = pending_examples = 0

    @torch.no_grad()
    def step(count: int):
        # Weight by actual pair count, including the last partial accumulation.
        for param in params:
            if param.grad is not None:
                param.grad.div_(count)
        torch.nn.utils.clip_grad_norm_(
            params, max_grad_norm, error_if_nonfinite=True, foreach=False
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    for inputs, groups in batches:
        if len(groups) < 2 or all(all(row) for row in groups):
            skipped += 1
            continue
        batch = {key: value.to(device) for key, value in inputs.items()}
        positives = torch.tensor(groups, dtype=torch.bool, device=device)
        output = model(**batch, return_loss=False, return_dict=True)
        loss = symmetric_clip_loss(output.logits_per_image, positives)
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--image-root", type=Path, help="Base path for relative image paths in the JSONL.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gradient-accumulation-steps", type=int, default=1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max-text-length", type=int, default=64)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--check-data", action="store_true", help="Validate and decode input only; no models.")
    return p


def run(args: argparse.Namespace) -> None:
    if (
        min(args.epochs, args.gradient_accumulation_steps, args.rank, args.alpha) < 1
        or min(args.batch_size, args.max_text_length) < 2
        or not 0 <= args.dropout < 1
        or not all(math.isfinite(v) and v > 0 for v in (args.learning_rate, args.max_grad_norm))
    ):
        raise ValueError("Invalid training limits: batch/text >= 2, positive steps/rank/rates, dropout in [0, 1).")
    pairs = read_pairs(args.pairs, args.image_root)
    if args.check_data:
        for image in {pair.image for pair in pairs}:
            open_rgb(image)
        print(f"Validated {len(pairs)} pairs in {args.pairs}")
        return
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        raise ValueError(f"Output directory is not empty: {args.output_dir}. Choose a new --output-dir.")

    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader

    from src.device_utils import choose_device
    from src.vision_models import load_chinese_clip

    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    base, processor = load_chinese_clip(local_files_only=args.local_files_only)
    targets = find_attention_projections(base)
    max_length = min(args.max_text_length, int(base.config.text_config.max_position_embeddings))
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=None,
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            target_modules=targets,
            bias="none",
        ),
    ).to(device=device, dtype=torch.float32)
    if args.gradient_checkpointing:
        # Enable after wrapping: PEFT's reentrant embedding hook is not defined
        # for this dual encoder, and non-reentrant checkpointing does not need it.
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any(".lora_" not in name for name, _ in trainable):
        raise RuntimeError("Expected only LoRA parameter tensors to be trainable.")
    optimizer = torch.optim.AdamW(
        [param for _, param in trainable], lr=args.learning_rate, foreach=False
    )
    print(
        f"Training FP32 on {device}; {len(targets)} Q/K/V projections, "
        f"{sum(p.numel() for _, p in trainable):,} trainable parameters."
    )
    collate = PairCollator(processor, max_length)
    updates = 0
    for epoch in range(args.epochs):
        order = list(range(len(pairs)))
        random.Random(args.seed + epoch).shuffle(order)
        batches = pair_batches(order, args.batch_size)
        omitted = len(order) - sum(map(len, batches))
        loader = DataLoader(pairs, batch_sampler=batches, collate_fn=collate, num_workers=0)
        loss, steps, skipped = train_epoch(
            model,
            loader,
            optimizer,
            device,
            accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
        )
        if not steps:
            print(f"Epoch {epoch + 1}/{args.epochs}: no batch with a negative pair.", file=sys.stderr)
        else:
            print(f"Epoch {epoch + 1}/{args.epochs}: loss={loss:.5f}, optimizer steps={steps}, "
                  f"all-positive batches skipped={skipped}, singleton pairs omitted={omitted}")
        updates += steps
    if not updates:
        raise RuntimeError("No optimizer steps; supply more distinct image/text pairs or a larger batch.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True, save_embedding_layers=False)
    (args.output_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "base_model": BASE_MODEL,
                "pairs": len(pairs),
                "epochs": args.epochs,
                "optimizer_steps": updates,
                "seed": args.seed,
                "batch_size": args.batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "max_text_length": max_length,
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
