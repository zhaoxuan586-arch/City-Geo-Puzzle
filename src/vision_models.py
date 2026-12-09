"""Lazy adapters for Depth Anything V2, MLSD, DINOv2 and ChineseCLIP."""

from __future__ import annotations

import gc
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .device_utils import choose_device, inference_dtype

if TYPE_CHECKING:
    from PIL.Image import Image

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DINO_MODEL_ID = "facebook/dinov2-small"
MLSD_MODEL_ID = "lllyasviel/Annotators"
CHINESE_CLIP_ID = "OFA-Sys/chinese-clip-vit-base-patch16"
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


def detect_opencv_lines(image_bgr: np.ndarray) -> list[Line]:
    """Return OpenCV LSD endpoints in original-image pixels (no torch required)."""
    h, w = _check_image(image_bgr)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detected = cv2.createLineSegmentDetector(0).detect(gray)[0]
    return _segments(detected, h, w)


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
    """Cache only requested models; call release() between stages on low-memory systems."""

    def __init__(
        self,
        device: str = "auto",
        clip_lora_path: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.device = choose_device(device)
        self.dtype = inference_dtype(self.device)
        self.clip_lora_path = clip_lora_path
        self.local_files_only = local_files_only
        self.last_line_error: str | None = None
        self._depth: Any = None
        self._dino: Any = None
        self._clip: Any = None
        self._mlsd: Any = None

    def release(self) -> None:
        """Drop model references and release cached CUDA/MPS allocations."""
        import torch

        active = any(model is not None for model in (self._depth, self._dino, self._clip, self._mlsd))
        self._depth = self._dino = self._clip = self._mlsd = None
        if not active:
            return
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    release_all = release

    def release_clip(self) -> None:
        """Drop only ChineseCLIP (e.g. after zero-shot routing)."""
        import torch

        if self._clip is None:
            return
        self._clip = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def estimate_depth(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return relative depth normalized to [0,1], in original image coordinates."""
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline

        h, w = _check_image(image_bgr)
        if self._depth is None:
            ip = AutoImageProcessor.from_pretrained(
                DEPTH_MODEL_ID, use_fast=False, local_files_only=self.local_files_only
            )
            # Pipeline postprocessing interpolates on CPU; FP32 stays portable here.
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
        with torch.inference_mode():
            output = self._depth(rgb)
        raw = output["predicted_depth"].detach().float().cpu().numpy()
        # Pipeline versions differ in whether a leading singleton batch remains.
        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.ndim != 2 or not raw.size:
            raise RuntimeError(f"Unexpected depth tensor shape: {raw.shape}")
        if raw.shape != (h, w):
            raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
        return _normalize_depth(raw)

    def detect_lines(self, image_bgr: np.ndarray) -> tuple[list[Line], str]:
        """Use MLSD segment coordinates directly; fall back to OpenCV LSD on failure."""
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
            # The decoder returns endpoints scaled back to the supplied image.
            input_h, input_w = _bounded_hw(h, w, limit, 64)
            with torch.inference_mode():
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
        logger.debug("Using OpenCV LSD: %s", self.last_line_error)
        return detect_opencv_lines(image_bgr), "opencv_lsd"

    def dinov2_patch_grid(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return aligned DINOv2 patch embeddings (H_p, W_p, C) as float32."""
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel

        h, w = _check_image(image_bgr)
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
        # Bypass the checkpoint's center crop to retain the full field of view.
        pixels = ip(images=rgb, do_resize=False, do_center_crop=False, return_tensors="pt")[
            "pixel_values"
        ].to(device=self.device, dtype=self.dtype)
        hp, wp = pixels.shape[-2] // patch, pixels.shape[-1] // patch
        with torch.inference_mode():
            tokens = model(pixel_values=pixels).last_hidden_state[:, 1:, :]
        if tokens.shape[0] != 1 or tokens.shape[1] != hp * wp:
            raise RuntimeError(f"DINOv2 returned {tokens.shape[1]} patches for grid {hp}x{wp}")
        return tokens[0].reshape(hp, wp, -1).detach().float().cpu().numpy()

    def classify(
        self, image_bgr: np.ndarray, prompts: Mapping[str, str | Sequence[str]]
    ) -> tuple[str, dict[str, float]]:
        """Route an image by mean per-class ChineseCLIP logit, then class softmax."""
        import torch

        names, texts, groups = [], [], []
        for name, examples in prompts.items():
            values = [examples] if isinstance(examples, str) else list(examples)
            if not values or any(not isinstance(t, str) or not t.strip() for t in values):
                raise ValueError(f"Class {name!r} needs nonempty text prompts")
            names.append(name)
            groups.append(slice(len(texts), len(texts) + len(values)))
            texts.extend(values)
        if not names:
            raise ValueError("At least one class prompt is required")
        rgb = _rgb_pil(image_bgr)
        if self._clip is None:
            model, processor = load_chinese_clip(self.clip_lora_path, self.local_files_only)
            self._clip = model.to(device=self.device, dtype=self.dtype).eval(), processor
        model, processor = self._clip
        batch = processor(
            images=rgb,
            text=texts,
            padding=True,
            truncation=True,
            max_length=model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        )
        inputs = {
            key: value.to(device=self.device, dtype=self.dtype)
            if value.is_floating_point()
            else value.to(self.device)
            for key, value in batch.items()
        }
        with torch.inference_mode():
            logits = model(**inputs, return_loss=False).logits_per_image[0].float()
            class_logits = torch.stack([logits[group].mean() for group in groups])
            if not torch.isfinite(class_logits).all().item():
                raise RuntimeError("ChineseCLIP produced non-finite class scores")
            probabilities = class_logits.softmax(dim=0).cpu().tolist()
        scores = dict(zip(names, probabilities))
        return max(scores, key=scores.__getitem__), scores
