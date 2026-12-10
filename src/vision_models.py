"""Lazy adapters for Depth Anything V2, MLSD, DINOv2 and ChineseCLIP."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .device_utils import (
    autocast_context,
    choose_device,
    inference_dtype,
    release_device_memory,
)

if TYPE_CHECKING:
    from PIL.Image import Image

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DINO_MODEL_ID = "facebook/dinov2-small"
MLSD_MODEL_ID = "lllyasviel/Annotators"
CHINESE_CLIP_ID = "OFA-Sys/chinese-clip-vit-base-patch16"
CHINESE_CLIP_MAX_TEXT_LENGTH = 52
DEPTH_MAX_SIDE = 960
DINO_MAX_SIDE = 420
MLSD_MAX_SIDE = 512
MLSD_SCORE_THRESHOLD = 0.10
MLSD_LENGTH_THRESHOLD = 8.0

Line = tuple[float, float, float, float]
logger = logging.getLogger(__name__)


def _check_image(image_bgr: np.ndarray) -> tuple[int, int]:
    if (
        image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or min(image_bgr.shape[:2]) < 2
        or image_bgr.dtype != np.uint8
    ):
        raise ValueError("Expected a uint8 BGR image of shape HxWx3 with H and W >= 2")
    return image_bgr.shape[:2]


def _rgb_pil(image_bgr: np.ndarray) -> Image:
    from PIL import Image

    _check_image(image_bgr)
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def _bounded_hw(h: int, w: int, limit: int, multiple: int = 1) -> tuple[int, int]:
    # Round to whole patches/bottleneck strides, without cropping image content.
    scale = min(1.0, limit / max(h, w))
    min_side = 2 * multiple
    return (
        max(min_side, round(h * scale / multiple) * multiple),
        max(min_side, round(w * scale / multiple) * multiple),
    )


def _normalize_depth(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    if not np.isfinite(depth).all():
        raise RuntimeError("Depth estimator returned non-finite values")
    low, high = float(depth.min()), float(depth.max())
    if high - low <= 1e-7:
        return np.zeros_like(depth)
    return np.clip((depth - low) / (high - low), 0.0, 1.0)


def _segments(lines: np.ndarray | None, h: int, w: int) -> list[Line]:
    if lines is None:
        return []
    result: list[Line] = []
    for values in np.asarray(lines).reshape(-1, 4):
        if not np.isfinite(values).all():
            continue
        x1, y1, x2, y2 = map(float, values)
        if not (0 <= x1 < w and 0 <= x2 < w and 0 <= y1 < h and 0 <= y2 < h):
            inside, p, q = cv2.clipLine(
                (0, 0, w, h), (round(x1), round(y1)), (round(x2), round(y2))
            )
            if not inside:
                continue
            x1, y1, x2, y2 = map(float, (*p, *q))
        if (x1, y1) != (x2, y2):
            result.append((x1, y1, x2, y2))
    return result


def detect_opencv_lines(image_bgr: np.ndarray, *, max_side: int = 640) -> list[Line]:
    """Return OpenCV LSD endpoints in original-image pixels (canonicalized for scale stability)."""
    h, w = _check_image(image_bgr)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    long_side = max(h, w)
    scale = 1.0
    if max_side > 0 and long_side > max_side:
        scale = max_side / float(long_side)
        work = cv2.resize(
            gray,
            (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = gray
    detected = cv2.createLineSegmentDetector(0).detect(work)[0]
    if detected is not None and scale != 1.0:
        detected = detected / scale
    return _segments(detected, h, w)


def _unwrap_clip_model(model: Any) -> Any:
    """Return the underlying ChineseCLIPModel while preserving in-place PEFT LoRA layers."""
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        return get_base()
    return model


def _extract_pooled_output(outputs: Any) -> Any:
    """Extract pooled CLS representation from HF model outputs with None-safe fallback."""
    import torch

    if isinstance(outputs, torch.Tensor):
        return outputs[:, 0, :] if outputs.ndim == 3 else outputs
    if isinstance(outputs, tuple):
        pooled = outputs[1] if len(outputs) > 1 else None
        if pooled is not None:
            return pooled
        hidden = outputs[0]
        return hidden[:, 0, :] if isinstance(hidden, torch.Tensor) and hidden.ndim == 3 else hidden
    pooled = getattr(outputs, "pooler_output", None)
    if pooled is not None:
        return pooled
    hidden = getattr(outputs, "last_hidden_state", None)
    if hidden is not None:
        return hidden[:, 0, :] if hidden.ndim == 3 else hidden
    raise RuntimeError(f"Unable to extract pooled representation from {type(outputs).__name__}")


def extract_clip_text_features(model: Any, **text_inputs: Any) -> Any:
    """Safely extract Chinese-CLIP text features for both native and PEFT LoRA models."""
    base = _unwrap_clip_model(model)
    outputs = base.text_model(**text_inputs)
    pooled = _extract_pooled_output(outputs)
    return base.text_projection(pooled)


def extract_clip_image_features(model: Any, **image_inputs: Any) -> Any:
    """Safely extract Chinese-CLIP image features for both native and PEFT LoRA models."""
    base = _unwrap_clip_model(model)
    outputs = base.vision_model(**image_inputs)
    pooled = _extract_pooled_output(outputs)
    return base.visual_projection(pooled)


def load_chinese_clip(
    lora_path: str | Path | None = None, local_files_only: bool = False
) -> tuple[Any, Any]:
    """Load ChineseCLIP + processor on CPU, optionally applying a local PEFT adapter."""
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    adapter = None if lora_path is None else Path(lora_path).expanduser()
    if adapter is not None and not (adapter / "adapter_config.json").is_file():
        raise ValueError(f"LoRA adapter_config.json is missing in {adapter}")
    processor = ChineseCLIPProcessor.from_pretrained(
        CHINESE_CLIP_ID, use_fast=False, local_files_only=local_files_only
    )
    model = ChineseCLIPModel.from_pretrained(
        CHINESE_CLIP_ID, dtype=torch.float32, local_files_only=local_files_only
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True)
    return model, processor


class VisionModels:
    """Strictly lazy model container with explicit and automatic low-memory cleanup."""

    def __init__(
        self,
        device: str = "auto",
        clip_lora_path: str | Path | None = None,
        local_files_only: bool = False,
        low_memory: bool = False,
    ) -> None:
        self.device = choose_device(device)
        self.dtype = inference_dtype(self.device)
        self.clip_lora_path = clip_lora_path
        self.local_files_only = local_files_only
        self.low_memory = bool(low_memory)
        self.last_line_error: str | None = None
        self._depth: Any = None
        self._dino: Any = None
        self._clip: Any = None
        self._mlsd: Any = None
        self._prompt_proto_cache: dict[tuple[tuple[str, tuple[str, ...]], ...], Any] = {}
        self._tip_cache: dict[str, Any] | None = None
        self._tip_cache_checked: bool = False

    @property
    def loaded_models(self) -> tuple[str, ...]:
        """Return names of currently resident sub-models."""
        slots = (
            ("depth_anything_v2", self._depth),
            ("dinov2", self._dino),
            ("chinese_clip", self._clip),
            ("mlsd", self._mlsd),
        )
        return tuple(name for name, handle in slots if handle is not None)

    def release_model(self, name: str) -> None:
        """Drop a single sub-model reference and reclaim device memory."""
        attr_map = {
            "depth_anything_v2": "_depth",
            "depth": "_depth",
            "dinov2": "_dino",
            "dino": "_dino",
            "chinese_clip": "_clip",
            "clip": "_clip",
            "mlsd": "_mlsd",
        }
        attr = attr_map.get(name)
        if attr is None:
            raise ValueError(f"Unknown sub-model name: {name!r}")
        if getattr(self, attr) is None:
            return
        setattr(self, attr, None)
        if attr == "_clip":
            self._prompt_proto_cache.clear()
        release_device_memory(self.device)

    def release(self) -> None:
        """Drop all model references and release cached CUDA/MPS allocations."""
        active = any(model is not None for model in (self._depth, self._dino, self._clip, self._mlsd))
        self._depth = self._dino = self._clip = self._mlsd = None
        self._prompt_proto_cache.clear()
        if not active:
            return
        release_device_memory(self.device)

    release_all = release

    def release_clip(self) -> None:
        """Drop only ChineseCLIP (e.g. after zero-shot routing)."""
        self.release_model("chinese_clip")

    def estimate_depth(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return relative depth normalized to [0,1], in original image coordinates."""
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline

        h, w = _check_image(image_bgr)
        try:
            if self._depth is None:
                ip = AutoImageProcessor.from_pretrained(
                    DEPTH_MODEL_ID, use_fast=False, local_files_only=self.local_files_only
                )
                # Keep model weights in FP32 on MPS/CPU; CUDA runs under FP16 autocast.
                model = AutoModelForDepthEstimation.from_pretrained(
                    DEPTH_MODEL_ID,
                    dtype=torch.float32,
                    use_safetensors=True,
                    local_files_only=self.local_files_only,
                )
                self._depth = pipeline(
                    "depth-estimation", model=model, image_processor=ip, device=self.device
                )
            rgb = _rgb_pil(image_bgr)
            input_h, input_w = _bounded_hw(h, w, DEPTH_MAX_SIDE)
            if (input_h, input_w) != (h, w):
                rgb = rgb.resize((input_w, input_h), Image.Resampling.BILINEAR)
            with torch.no_grad(), autocast_context(self.device, self.dtype):
                output = self._depth(rgb)
            raw = output["predicted_depth"].detach().float().cpu().numpy()
            if raw.ndim == 3 and raw.shape[0] == 1:
                raw = raw[0]
            if raw.ndim != 2 or not raw.size:
                raise RuntimeError(f"Unexpected depth tensor shape: {raw.shape}")
            if raw.shape != (h, w):
                raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
            return _normalize_depth(raw)
        finally:
            if self.low_memory:
                self.release_model("depth_anything_v2")

    def detect_lines(self, image_bgr: np.ndarray) -> tuple[list[Line], str]:
        """Use MLSD segment coordinates directly; silently fall back to OpenCV LSD on failure."""
        h, w = _check_image(image_bgr)
        self.last_line_error = None
        try:
            import torch
            from controlnet_aux import MLSDdetector
            from controlnet_aux.mlsd.utils import pred_lines

            if self._mlsd is None:
                self._mlsd = MLSDdetector.from_pretrained(
                    MLSD_MODEL_ID, local_files_only=self.local_files_only
                ).to(self.device)
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            limit = min(MLSD_MAX_SIDE, max(256, max(h, w)))
            input_h, input_w = _bounded_hw(h, w, limit, 64)
            with torch.no_grad(), autocast_context(self.device, self.dtype):
                decoded = pred_lines(
                    rgb,
                    self._mlsd.model,
                    [input_h, input_w],
                    MLSD_SCORE_THRESHOLD,
                    MLSD_LENGTH_THRESHOLD,
                )
            lines = _segments(decoded, h, w)
            if lines:
                return lines, "mlsd"
            self.last_line_error = "MLSD returned no valid segments"
        except Exception as exc:
            self._mlsd = None
            self.last_line_error = f"{type(exc).__name__}: {exc}"
        finally:
            if self.low_memory:
                self.release_model("mlsd")
        logger.debug("Using OpenCV LSD fallback: %s", self.last_line_error)
        return detect_opencv_lines(image_bgr), "opencv_lsd"

    def dinov2_patch_grid(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return aligned DINOv2 patch embeddings (H_p, W_p, C) as float32."""
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel

        h, w = _check_image(image_bgr)
        try:
            if self._dino is None:
                ip = AutoImageProcessor.from_pretrained(
                    DINO_MODEL_ID, use_fast=False, local_files_only=self.local_files_only
                )
                model = AutoModel.from_pretrained(
                    DINO_MODEL_ID,
                    dtype=self.dtype,
                    use_safetensors=True,
                    attn_implementation="eager",
                    local_files_only=self.local_files_only,
                ).to(self.device).eval()
                self._dino = model, ip
            model, ip = self._dino
            patch = int(model.config.patch_size)
            target_h, target_w = _bounded_hw(h, w, DINO_MAX_SIDE, patch)
            rgb = _rgb_pil(image_bgr).resize((target_w, target_h), Image.Resampling.BICUBIC)
            pixels = ip(images=rgb, do_resize=False, do_center_crop=False, return_tensors="pt")[
                "pixel_values"
            ].to(device=self.device, dtype=self.dtype)
            hp, wp = pixels.shape[-2] // patch, pixels.shape[-1] // patch
            with torch.no_grad(), autocast_context(self.device, self.dtype):
                tokens = model(pixel_values=pixels).last_hidden_state[:, 1:, :]
            if tokens.shape[0] != 1 or tokens.shape[1] != hp * wp:
                raise RuntimeError(f"DINOv2 returned {tokens.shape[1]} patches for grid {hp}x{wp}")
            return tokens[0].reshape(hp, wp, -1).detach().float().cpu().numpy()
        finally:
            if self.low_memory:
                self.release_model("dinov2")

    def load_clip(self) -> tuple[Any, Any]:
        """Lazily load and return (model, processor) on self.device in self.dtype."""
        if self._clip is None:
            model, processor = load_chinese_clip(self.clip_lora_path, self.local_files_only)
            self._clip = model.to(device=self.device, dtype=self.dtype).eval(), processor
        return self._clip

    def encode_image(self, image_bgr: np.ndarray, *, release: bool | None = None) -> np.ndarray:
        """Encode a single BGR image into a unit-normalized float32 Chinese-CLIP embedding."""
        import torch

        _check_image(image_bgr)
        rgb = _rgb_pil(image_bgr)
        should_release = self.low_memory if release is None else bool(release)
        try:
            model, processor = self.load_clip()
            batch = processor(images=rgb, return_tensors="pt")
            pixel_values = batch["pixel_values"].to(device=self.device, dtype=self.dtype)
            with torch.no_grad(), autocast_context(self.device, self.dtype):
                feats = extract_clip_image_features(model, pixel_values=pixel_values).float()
                if feats.ndim == 2:
                    feats = feats[0]
                norm = feats.norm(p=2).clamp_min(1e-8)
                emb = (feats / norm).cpu().numpy().astype(np.float32)
            return emb
        finally:
            if should_release:
                self.release_model("chinese_clip")

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        release: bool | None = None,
    ) -> np.ndarray:
        """Encode texts in memory-safe mini-batches into unit-normalized float32 embeddings (N, D)."""
        import torch

        text_list = [str(t) for t in texts]
        if not text_list:
            raise ValueError("encode_texts requires at least one non-empty string")
        should_release = self.low_memory if release is None else bool(release)
        step = max(1, int(batch_size))
        chunks: list[np.ndarray] = []
        try:
            model, processor = self.load_clip()
            max_len = min(
                CHINESE_CLIP_MAX_TEXT_LENGTH,
                int(model.config.text_config.max_position_embeddings),
            )
            for start in range(0, len(text_list), step):
                sub = text_list[start : start + step]
                batch = processor(
                    text=sub,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                inputs = {
                    key: value.to(device=self.device, dtype=self.dtype)
                    if value.is_floating_point()
                    else value.to(self.device)
                    for key, value in batch.items()
                }
                with torch.no_grad(), autocast_context(self.device, self.dtype):
                    feats = extract_clip_text_features(model, **inputs).float()
                    norms = feats.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
                    chunks.append((feats / norms).cpu().numpy().astype(np.float32))
            return np.concatenate(chunks, axis=0)
        finally:
            if should_release:
                self.release_model("chinese_clip")

    def _load_tip_cache(self) -> dict[str, Any] | None:
        """Lazily load optional Tip-Adapter visual prototype cache (tip_cache.npz) next to LoRA adapter."""
        if self._tip_cache_checked:
            return self._tip_cache
        self._tip_cache_checked = True
        if self.clip_lora_path is None:
            return None
        base_dir = Path(self.clip_lora_path).expanduser()
        candidates = [base_dir / "tip_cache.npz", base_dir / "adapter" / "tip_cache.npz"]
        cache_path = next((p for p in candidates if p.is_file()), None)
        if cache_path is None:
            return None
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                keys = np.asarray(data["keys"], dtype=np.float32)
                labels = np.asarray(data["labels"], dtype=np.float32)
                categories = [str(c) for c in data["categories"].tolist()]
                alpha = float(np.asarray(data["alpha"]).reshape(-1)[0])
                beta = float(np.asarray(data["beta"]).reshape(-1)[0])
            if keys.ndim == 2 and labels.ndim == 2 and keys.shape[0] == labels.shape[0] and len(categories) == labels.shape[1]:
                class_counts = np.maximum(labels.sum(axis=0, keepdims=True), 1.0)
                norm_labels = (labels / class_counts * (keys.shape[0] / float(len(categories)))).astype(np.float32)
                self._tip_cache = {
                    "keys": keys,
                    "norm_labels": norm_labels,
                    "categories": categories,
                    "alpha": alpha,
                    "beta": beta,
                }
        except Exception as exc:
            logger.warning("Failed to load Tip-Adapter cache %s: %s", cache_path, exc)
        return self._tip_cache

    def _get_prompt_prototypes(
        self, model: Any, processor: Any, prompts: Mapping[str, str | Sequence[str]]
    ) -> tuple[list[str], Any]:
        """Encode and cache L2-normalized class prototypes aligned with CLIP-LoRA / FLYP training."""
        import torch
        import torch.nn.functional as F

        names, texts, groups = [], [], []
        cache_key_parts: list[tuple[str, tuple[str, ...]]] = []
        for name, examples in prompts.items():
            values = [examples] if isinstance(examples, str) else list(examples)
            if not values or any(not isinstance(t, str) or not t.strip() for t in values):
                raise ValueError(f"Class {name!r} needs nonempty text prompts")
            names.append(name)
            groups.append(slice(len(texts), len(texts) + len(values)))
            texts.extend(values)
            cache_key_parts.append((name, tuple(values)))
        if not names:
            raise ValueError("At least one class prompt is required")

        cache_key = tuple(cache_key_parts)
        cached = self._prompt_proto_cache.get(cache_key)
        if cached is not None:
            return names, cached

        max_len = min(
            CHINESE_CLIP_MAX_TEXT_LENGTH,
            int(model.config.text_config.max_position_embeddings),
        )
        txt_batch = processor(
            text=texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        txt_inputs = {
            key: value.to(device=self.device, dtype=self.dtype)
            if value.is_floating_point()
            else value.to(self.device)
            for key, value in txt_batch.items()
        }
        with torch.no_grad(), autocast_context(self.device, self.dtype):
            txt_feats = F.normalize(
                extract_clip_text_features(model, **txt_inputs).float(),
                dim=-1,
            )
            class_protos = torch.stack(
                [F.normalize(txt_feats[g].mean(dim=0), dim=-1) for g in groups], dim=0
            )
        self._prompt_proto_cache[cache_key] = class_protos
        return names, class_protos

    def _encode_image_tta(self, model: Any, processor: Any, rgb: Image, *, tta: bool) -> Any:
        """Encode a PIL RGB image (with optional horizontal-flip TTA) into a unit vector."""
        import torch
        import torch.nn.functional as F
        from PIL import ImageOps

        images = [rgb, ImageOps.mirror(rgb)] if tta else [rgb]
        img_batch = processor(images=images, return_tensors="pt")
        pixel_values = img_batch["pixel_values"].to(device=self.device, dtype=self.dtype)
        with torch.no_grad(), autocast_context(self.device, self.dtype):
            feats = F.normalize(
                extract_clip_image_features(model, pixel_values=pixel_values).float(),
                dim=-1,
            )
            img_feat = F.normalize(feats.mean(dim=0), dim=-1)
        return img_feat

    def classify(
        self,
        image_bgr: np.ndarray,
        prompts: Mapping[str, str | Sequence[str]],
        *,
        tta: bool = True,
        use_tip_cache: bool = True,
    ) -> tuple[str, dict[str, float]]:
        """Route an image via L2-normalized class prototypes, optional H-flip TTA, and Tip-Adapter cache."""
        import torch

        rgb = _rgb_pil(image_bgr)
        try:
            model, processor = self.load_clip()
            names, class_protos = self._get_prompt_prototypes(model, processor, prompts)
            img_feat = self._encode_image_tta(model, processor, rgb, tta=tta)
            with torch.no_grad():
                base = _unwrap_clip_model(model)
                scale = base.logit_scale.exp().clamp(max=100.0).float()
                class_logits = scale * (img_feat @ class_protos.T)
                if use_tip_cache:
                    tip = self._load_tip_cache()
                    if tip is not None and tip["alpha"] > 0.0 and set(names) == set(tip["categories"]):
                        feat_np = img_feat.detach().cpu().numpy().astype(np.float32)
                        affinity = feat_np @ tip["keys"].T
                        cache_raw = np.exp(-tip["beta"] * (1.0 - affinity)) @ tip["norm_labels"]
                        cache_norm = cache_raw / max(float(cache_raw.sum()), 1e-6)
                        cat_order = [tip["categories"].index(n) for n in names]
                        tip_bonus = torch.tensor(
                            tip["alpha"] * cache_norm[cat_order],
                            device=class_logits.device,
                            dtype=class_logits.dtype,
                        )
                        class_logits = class_logits + tip_bonus
                if not torch.isfinite(class_logits).all().item():
                    raise RuntimeError("ChineseCLIP produced non-finite class scores")
                probabilities = class_logits.softmax(dim=0).cpu().tolist()
            scores = dict(zip(names, probabilities))
            return max(scores, key=scores.__getitem__), scores
        finally:
            if self.low_memory:
                self.release_model("chinese_clip")

    def classify_multilabel(
        self,
        image_bgr: np.ndarray,
        prompts: Mapping[str, str | Sequence[str]],
        *,
        margin: float = 0.24,
        threshold: float = 0.50,
        tta: bool = True,
    ) -> tuple[str, dict[str, float], dict[str, float], list[str]]:
        """Multi-label Chinese-CLIP classification via class-prototype cosine similarity + sigmoid."""
        import torch

        rgb = _rgb_pil(image_bgr)
        try:
            model, processor = self.load_clip()
            names, class_protos = self._get_prompt_prototypes(model, processor, prompts)
            img_feat = self._encode_image_tta(model, processor, rgb, tta=tta)
            with torch.no_grad():
                cos_sim = img_feat @ class_protos.T
                base = _unwrap_clip_model(model)
                scale = base.logit_scale.exp().clamp(max=40.0).float()
                sigmoid_probs = torch.sigmoid(scale * (cos_sim - float(margin))).cpu().tolist()
                softmax_probs = (scale * cos_sim).softmax(dim=0).cpu().tolist()
            softmax_scores = dict(zip(names, softmax_probs))
            sigmoid_scores = dict(zip(names, sigmoid_probs))
            primary = max(sigmoid_scores, key=sigmoid_scores.__getitem__)
            active_modes = [
                c
                for c in sorted(names, key=lambda k: sigmoid_scores[k], reverse=True)
                if sigmoid_scores[c] >= float(threshold)
            ]
            if not active_modes:
                active_modes = [primary]
            return primary, softmax_scores, sigmoid_scores, active_modes
        finally:
            if self.low_memory:
                self.release_model("chinese_clip")
