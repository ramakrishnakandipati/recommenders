"""CUDA detection, AMP context, torch.compile guard, GPU memory logging and stage timers."""
from __future__ import annotations

import contextlib
import logging
import sys
import time
from typing import Any, Dict, Iterator

import torch

log = logging.getLogger("device")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def amp_ctx(device: torch.device | None = None, enabled: bool = True):
    """Autocast context: bf16/fp16 on CUDA, no-op on CPU."""
    device = device or get_device()
    if device.type != "cuda" or not enabled:
        return contextlib.nullcontext()
    return torch.amp.autocast("cuda", dtype=amp_dtype())


def make_scaler(device: torch.device | None = None) -> torch.amp.GradScaler:
    device = device or get_device()
    use = device.type == "cuda" and amp_dtype() == torch.float16
    return torch.amp.GradScaler("cuda", enabled=use)


def maybe_compile(model: torch.nn.Module) -> torch.nn.Module:
    """torch.compile when Triton is usable (Linux); eager otherwise."""
    if not torch.cuda.is_available() or sys.platform == "win32":
        return model
    try:
        import triton  # noqa: F401
        return torch.compile(model)  # type: ignore[return-value]
    except Exception as e:  # pragma: no cover
        log.warning("torch.compile unavailable (%s); running eager", e)
        return model


def gpu_mem_snapshot() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda": False, "device": "cpu"}
    free, total = torch.cuda.mem_get_info()
    return {
        "cuda": True,
        "device": torch.cuda.get_device_name(0),
        "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
        "used_mb": round((total - free) / 2**20, 1),
        "total_mb": round(total / 2**20, 1),
    }


def log_gpu(tag: str = "") -> None:
    log.info("GPU[%s] %s", tag, gpu_mem_snapshot())


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StageTimer:
    """Accumulates per-stage wall-clock ms with CUDA synchronisation."""

    def __init__(self) -> None:
        self.ms: Dict[str, float] = {}

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        sync()
        t = time.perf_counter()
        try:
            yield
        finally:
            sync()
            self.ms[name] = self.ms.get(name, 0.0) + (time.perf_counter() - t) * 1000.0


def seed_all(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(name: str = "app", level: int = logging.INFO) -> None:
    from src.config import out_dir

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir("logs") / f"{name}.log", encoding="utf-8")],
        force=True,
    )
