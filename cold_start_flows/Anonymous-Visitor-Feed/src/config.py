"""Config loader + GPU device manager."""
from __future__ import annotations
import contextlib, logging, sys
from pathlib import Path
from typing import Any, Dict
import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    seed: int = 42
    device: Dict[str, Any] = {}
    paths: Dict[str, Any] = {}
    llm: Dict[str, Any] = {}
    data: Dict[str, Any] = {}
    sasrec: Dict[str, Any] = {}
    bandit: Dict[str, Any] = {}
    reward: Dict[str, Any] = {}
    retrieval: Dict[str, Any] = {}
    api: Dict[str, Any] = {}
    ui: Dict[str, Any] = {}

    @property
    def out(self) -> Path:
        return ROOT / self.paths.get("outputs", "outputs")

    def sub(self, name: str) -> Path:
        p = self.out / name
        p.mkdir(parents=True, exist_ok=True)
        return p


_cfg = None


def get_config(path: str = None) -> Settings:
    global _cfg
    if _cfg is None or path:
        with open(path or ROOT / "config.yaml", "r", encoding="utf-8") as f:
            _cfg = Settings(**yaml.safe_load(f))
        for d in ["data", "models", "indices", "visualizations", "metrics", "logs", "screenshots"]:
            _cfg.sub(d)
    return _cfg


try:
    from loguru import logger
    _LOG_READY = False
except ImportError:  # pragma: no cover
    logger = logging.getLogger("avf")
    _LOG_READY = True


def setup_logging(name: str = "training.log"):
    global _LOG_READY
    if _LOG_READY:
        return logger
    _LOG_READY = True
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
    logger.add(get_config().sub("logs") / name, level="INFO", serialize=False, rotation="20 MB")
    return logger


class DeviceManager:
    def __init__(self, cfg: Settings = None):
        import torch
        cfg = cfg or get_config()
        d = cfg.device
        self.cuda = bool(d.get("prefer_cuda", True)) and torch.cuda.is_available()
        self.device = torch.device("cuda:%d" % d.get("gpu_id", 0)) if self.cuda else torch.device("cpu")
        self.bf16 = bool(d.get("bf16", True)) and self.cuda
        if not self.cuda:
            logger.warning("CUDA not available -> CPU fallback")

    def autocast(self):
        import torch
        if self.bf16:
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def sync(self):
        import torch
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def info(self) -> Dict[str, Any]:
        import torch
        if not self.cuda:
            return {"cuda": False, "device": "cpu"}
        p = torch.cuda.get_device_properties(self.device)
        return {"cuda": True, "device": str(self.device), "name": p.name,
                "total_mem_mb": p.total_memory // 2**20,
                "allocated_mb": round(torch.cuda.memory_allocated(self.device) / 2**20, 1),
                "reserved_mb": round(torch.cuda.memory_reserved(self.device) / 2**20, 1),
                "torch": torch.__version__}
