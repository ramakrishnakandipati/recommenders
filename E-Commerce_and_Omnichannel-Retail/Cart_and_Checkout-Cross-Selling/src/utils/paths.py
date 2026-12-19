"""Project paths, YAML config and .env loading."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch + faiss OpenMP coexistence on Windows

ROOT: Path = Path(__file__).resolve().parents[2]
OUT: Path = ROOT / "outputs"
DATA_DIR: Path = OUT / "data"
IMG_DIR: Path = OUT / "catalog_images"
MODEL_DIR: Path = OUT / "models"
FAISS_DIR: Path = OUT / "faiss"
PLOT_DIR: Path = OUT / "plots"
METRIC_DIR: Path = OUT / "metrics"
LOG_DIR: Path = OUT / "logs"
CACHE_DIR: Path = OUT / "cache"


def ensure_dirs() -> None:
    """Create every output directory."""
    for d in (DATA_DIR, IMG_DIR, MODEL_DIR, FAISS_DIR, PLOT_DIR, METRIC_DIR, LOG_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_env(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from ``.env`` into ``os.environ`` (existing variables win)."""
    env_path = path or ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load ``configs/config.yaml`` (and the .env file)."""
    load_env()
    with open(path or ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
