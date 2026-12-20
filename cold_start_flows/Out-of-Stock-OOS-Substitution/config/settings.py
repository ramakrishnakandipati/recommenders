"""Central settings. Importing this module auto-creates the full outputs/ hierarchy."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from pydantic_settings import BaseSettings, SettingsConfigDict

# keep transformers/tensorflow out of import paths (open_clip/xgboost don't need them)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parents[1]

NODES: List[str] = ["STORE_FL_01", "STORE_FL_02", "STORE_FL_03", "WH_SE_REGION", "WH_NAT_01"]
FEATURE_COLS: List[str] = [
    "s_graph", "s_visual", "s_text", "s_hybrid", "alpha_weight", "price_ratio",
    "unit_price_ratio", "margin_delta", "brand_match", "rating_delta", "stock_depth",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore")

    # --- local VLM (OpenAI-compatible server: LM Studio / vLLM / SGLang / Ollama) ---
    local_llm_base_url: str = "http://127.0.0.1:1234/v1"
    local_llm_model: str = "qwen3-vl-30b-a3b-instruct"
    local_llm_api_key: str = "lm-studio"
    local_llm_timeout_s: float = 60.0
    use_vlm: bool = True  # set USE_VLM=0 to force the deterministic fallback (CI)

    # --- device ---
    force_cpu: bool = False

    # --- retrieval / guardrails ---
    tau: float = 15.0
    safety_stock_min: int = 2
    max_price_increase_pct: float = 60.0
    decay_lambda: float = 0.0023  # per second; half-life ~ 5 minutes
    candidate_pool: int = 300
    top_k: int = 5

    # --- data ---
    n_skus: int = 1500
    n_events: int = 50000
    cold_fraction: float = 0.20
    seed: int = 42

    # --- serving ---
    api_host: str = "127.0.0.1"
    api_port: int = 5000
    ui_port: int = 8501

    # ---- derived paths -------------------------------------------------------
    @property
    def root(self) -> Path:
        return ROOT

    @property
    def outputs(self) -> Path:
        return ROOT / "outputs"

    @property
    def dirs(self) -> Dict[str, Path]:
        o = self.outputs
        return {
            "data": o / "data", "images": o / "data" / "images", "models": o / "models",
            "viz": o / "feature_visualizations", "plots": o / "plots", "metrics": o / "metrics",
            "screenshots": o / "screenshots", "logs": o / "logs", "ingested": o / "data" / "ingested",
        }

    def ensure_dirs(self) -> None:
        for p in self.dirs.values():
            p.mkdir(parents=True, exist_ok=True)

    @property
    def device(self) -> str:
        if self.force_cpu:
            return "cpu"
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover
            return "cpu"

    # convenient artifact paths
    def p(self, key: str, name: str) -> Path:
        return self.dirs[key] / name


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s


settings = get_settings()
