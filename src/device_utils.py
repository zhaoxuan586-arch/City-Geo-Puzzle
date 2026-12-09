"""Portable, explicit PyTorch device, dtype, and memory-management utilities."""

from __future__ import annotations

import contextlib
import gc
from typing import TYPE_CHECKING, ContextManager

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
    """Keep MPS and CPU in FP32 to avoid op issues; CUDA uses FP16 to save memory."""
    import torch

    return torch.float16 if torch.device(device).type == "cuda" else torch.float32


def autocast_context(device: str | torch.device, dtype: torch.dtype | None = None) -> ContextManager[None]:
    """Enable FP16 autocast on CUDA only; keep MPS and CPU strictly in FP32."""
    import torch

    dev = torch.device(device)
    target_dtype = inference_dtype(dev) if dtype is None else dtype
    if dev.type == "cuda" and target_dtype == torch.float16:
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def release_device_memory(device: str | torch.device) -> None:
    """Run Python GC and reclaim CUDA/MPS allocator caches (critical for 8GB Orin Nano)."""
    import torch

    gc.collect()
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
    elif dev.type == "mps":
        mps_mod = getattr(torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
            mps_mod.empty_cache()


select_device = choose_device
