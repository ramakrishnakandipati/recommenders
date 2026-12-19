"""CUDA detection, mixed precision helpers, seeding, GPU telemetry and structured logging."""
from __future__ import annotations

import contextlib
import logging
import random
import subprocess
import sys
from typing import Any, Iterator

import numpy as np
import torch

log = logging.getLogger("omni.device")


def get_logger(name: str = "omni", level: int = logging.INFO) -> logging.Logger:
    """Return a logger with a compact structured console format (configured once)."""
    root = logging.getLogger("omni")
    if not root.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
        root.addHandler(h)
        root.setLevel(level)
        root.propagate = False
    return logging.getLogger(name if name.startswith("omni") else f"omni.{name}")


def get_device() -> torch.device:
    """Return ``cuda`` when available (logging GPU name and VRAM) else ``cpu``."""
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        log.info("Using GPU: %s | VRAM %.1f GB | CUDA %s", p.name, p.total_memory / 1e9, torch.version.cuda)
        return torch.device("cuda")
    log.warning("CUDA not available; falling back to CPU")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def autocast(device: torch.device, enabled: bool = True) -> Iterator[None]:
    """Mixed-precision context (``torch.amp.autocast('cuda')`` on GPU, no-op on CPU)."""
    if device.type == "cuda" and enabled:
        with torch.amp.autocast("cuda"):
            yield
    else:
        yield


def make_scaler(device: torch.device) -> "torch.amp.GradScaler":
    """GradScaler active only on CUDA."""
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda")


def gpu_info() -> dict[str, Any]:
    """Static GPU status for ``/health``."""
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device_name": "cpu", "vram_gb": 0.0}
    p = torch.cuda.get_device_properties(0)
    return {"cuda_available": True, "device_name": p.name, "vram_gb": round(p.total_memory / 1e9, 1),
            "cuda_version": torch.version.cuda, "torch_version": torch.__version__}


def gpu_telemetry() -> dict[str, Any]:
    """Live GPU memory / utilisation (nvidia-smi when present, torch counters otherwise)."""
    out: dict[str, Any] = dict(gpu_info())
    if torch.cuda.is_available():
        out["torch_allocated_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1)
        out["torch_reserved_mb"] = round(torch.cuda.memory_reserved() / 1e6, 1)
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
        if r.returncode == 0 and r.stdout.strip():
            u, mu, mt, t, pw = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            out.update(util_pct=float(u), mem_used_mb=float(mu), mem_total_mb=float(mt),
                       temp_c=float(t), power_w=float(pw) if pw.replace(".", "").isdigit() else None)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return out
