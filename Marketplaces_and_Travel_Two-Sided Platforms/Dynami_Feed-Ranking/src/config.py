"""Typed settings loader (YAML + environment overrides)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


class Settings(dict):
    """Dict with attribute access, recursively."""

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return v


def _wrap(o: Any) -> Any:
    if isinstance(o, dict):
        return Settings({k: _wrap(v) for k, v in o.items()})
    return o


@lru_cache(maxsize=1)
def load_settings(path: str | None = None) -> Settings:
    p = Path(path) if path else ROOT / "config" / "settings.yaml"
    with open(p, "r", encoding="utf-8") as f:
        s = _wrap(yaml.safe_load(f))
    s["llm"]["base_url"] = os.getenv("LOCAL_LLM_BASE_URL", s["llm"]["base_url"])
    s["llm"]["model"] = os.getenv("LOCAL_LLM_MODEL", s["llm"]["model"])
    s["api"]["port"] = int(os.getenv("API_PORT", s["api"]["port"]))
    s["ui"]["port"] = int(os.getenv("UI_PORT", s["ui"]["port"]))
    out = Path(os.getenv("OUTPUTS_DIR", ROOT / s["paths"]["outputs"]))
    s["paths"]["out"] = out
    for sub in ("data/images", "models", "plots", "reports", "screenshots", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    return s


def out_dir(sub: str = "") -> Path:
    return load_settings()["paths"]["out"] / sub
