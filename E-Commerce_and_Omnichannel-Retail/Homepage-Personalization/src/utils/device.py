"""CUDA detection, mixed-precision helpers and deterministic seeding."""
from __future__ import annotations

import contextlib
import logging
import random
from typing import Iterator

import numpy as np
import torch

log = logging.getLogger("omni.device")


def get_device() -> torch.device:
    """Return CUDA if available (logging name and VRAM), else CPU."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        log.info("Using GPU: %s | VRAM %.1f GB | CUDA %s", props.name,
                 props.total_memory / 1e9, torch.version.cuda)
        return torch.device("cuda")
    log.warning("CUDA not available; falling back to CPU")
    return torch.device("cpu")


def vram_summary() -> str:
    """Human-readable current VRAM usage."""
    if not torch.cuda.is_available():
        return "cpu"
    return "alloc %.0f MB / reserved %.0f MB" % (
        torch.cuda.memory_allocated() / 1e6, torch.cuda.memory_reserved() / 1e6)


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def autocast(device: torch.device, enabled: bool = True) -> Iterator[None]:
    """Mixed precision context (``torch.amp.autocast('cuda')`` on GPU, no-op on CPU)."""
    if device.type == "cuda" and enabled:
        with torch.amp.autocast("cuda"):
            yield
    else:
        yield


def make_scaler(device: torch.device) -> torch.amp.GradScaler:
    """GradScaler that is active only on CUDA."""
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
