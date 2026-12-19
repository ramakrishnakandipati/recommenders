"""Centralized path management for configuration and the ``outputs/`` tree."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
SUBDIRS = ("models", "plots", "feature_visualizations", "screenshots", "metrics", "logs")


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the YAML configuration (defaults to ``configs/config.yaml``)."""
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class PathManager:
    """Creates and resolves every artifact location under ``outputs/``."""

    def __init__(self, cfg: Dict[str, Any], outputs_dir: Optional[Path] = None) -> None:
        out = Path(outputs_dir) if outputs_dir else Path(cfg["paths"]["outputs_dir"])
        self.root = out if out.is_absolute() else ROOT / out
        for sub in SUBDIRS:
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.data_cache = self.root / "models"

    def _p(self, sub: str, name: str) -> Path:
        return self.root / sub / name

    def model(self, name: str) -> Path:
        return self._p("models", name)

    def plot(self, name: str) -> Path:
        return self._p("plots", name)

    def feature_viz(self, name: str) -> Path:
        return self._p("feature_visualizations", name)

    def screenshot(self, name: str) -> Path:
        return self._p("screenshots", name)

    def metric(self, name: str) -> Path:
        return self._p("metrics", name)

    def log(self, name: str) -> Path:
        return self._p("logs", name)
