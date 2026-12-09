"""Portable, explicit PyTorch device and dtype selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def choose_device(requested: str = "auto") -> torch.device:
    """Select CUDA, then MPS, then CPU. Reject unavailable explicit devices."""
    import torch

    cuda = torch.cuda.is_available
    mps = getattr(torch.backends, "mps", None)
    name = str(requested).strip().lower()
    if name == "auto":
        if cuda():
            return torch.device("cuda")
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        device = torch.device(name)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Unsupported device: {requested!r}; use auto, cuda[:N], mps or cpu") from exc
    if device.type not in {"cuda", "mps", "cpu"} or (
        device.type != "cuda" and device.index is not None
    ):
        raise ValueError(f"Unsupported device: {requested!r}; use auto, cuda[:N], mps or cpu")
    if device.type == "cuda" and (
        not cuda() or (device.index is not None and not 0 <= device.index < torch.cuda.device_count())
    ):
        raise ValueError(f"Requested CUDA device is not available: {device}")
    if device.type == "mps" and not (mps is not None and mps.is_available()):
        raise ValueError("Requested MPS device is not available")
    return device


def inference_dtype(device: str | torch.device) -> torch.dtype:
    """Keep MPS and CPU in FP32; CUDA can use FP16 to limit inference memory."""
    import torch

    return torch.float16 if torch.device(device).type == "cuda" else torch.float32


select_device = choose_device
