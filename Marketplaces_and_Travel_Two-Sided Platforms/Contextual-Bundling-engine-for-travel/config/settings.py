"""Central configuration: paths, constants, device resolution, hyper-parameters."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]

ARMS = ["UNBUNDLED_CONTROL", "ALL_INCLUSIVE_CONVENIENCE", "BUDGET_SAVER_OPAQUE", "FEATURE_ADOPTION_NUDGE"]
# Nominal opaque bundle discount per arm (before margin-floor clamp / CATE suppression)
ARM_DISCOUNT = {0: 0.0, 1: 0.08, 2: 0.15, 3: 0.10}
HUBS: Dict[str, Tuple[float, float]] = {
    "NYC": (40.71, -74.01), "LON": (51.51, -0.13), "SFO": (37.77, -122.42), "SIN": (1.35, 103.82),
    "DXB": (25.20, 55.27), "PAR": (48.86, 2.35), "TYO": (35.68, 139.69), "CHI": (41.88, -87.63),
}
HUB_LIST = list(HUBS.keys())
SIZES = ["SMB", "Mid-Market", "Enterprise"]
POLICIES = ["Strict", "Standard", "Flex"]
INDUSTRIES = ["Technology", "Consulting", "Finance", "Healthcare", "Manufacturing", "Media"]
FEATURES = ["expense_sync", "mobile_checkin", "multi_leg", "auto_approval"]
VERTICALS = ["hotel", "flight", "activity"]
MARGIN_FLOOR = 0.12
DISC_MIN, DISC_MAX = 0.08, 0.15
TOP_M = {"hotel": 12, "flight": 10, "activity": 10}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore", protected_namespaces=())

    device: str = "cuda"
    flask_host: str = "0.0.0.0"
    flask_port: int = 5000
    streamlit_port: int = 8501
    api_url: str = "http://localhost:5000"

    llm_base_url: str = "http://localhost:8000/v1"
    llm_model: str = "qwen3-vl-30b-a3b-instruct"
    llm_api_key: str = "EMPTY"
    llm_health_timeout: float = 2.0
    llm_request_timeout: float = 60.0

    bandit_policy: str = "neural_ts"      # "linucb" | "neural_ts"
    bandit_alpha: float = 1.0
    bandit_lambda: float = 1.0
    ts_scale: float = 0.5
    w_margin: float = 1.0                 # per $100 net margin
    w_adopt: float = 1.5                  # per newly adopted feature event
    w_ndr: float = 20.0                   # per unit (fraction) of 90d NDR lift

    seed: int = 42
    n_accounts: int = 2500
    n_items: int = 500
    n_logs: int = 60000
    n_sessions: int = 100000

    data_dir: Path = ROOT / "data"
    out_dir: Path = ROOT / "outputs"

    @property
    def model_dir(self) -> Path:
        return self.out_dir / "models"

    @property
    def chart_dir(self) -> Path:
        return self.out_dir / "charts"

    @property
    def shot_dir(self) -> Path:
        return self.out_dir / "screenshots"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.model_dir, self.chart_dir, self.shot_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s


def resolve_device(pref: str | None = None) -> str:
    import torch
    pref = (pref or get_settings().device).lower()
    if pref.startswith("cuda") and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def xgb_params(device: str | None = None) -> dict:
    """Version-aware GPU params for XGBoost (>=2: device=cuda; 1.x: gpu_hist)."""
    import xgboost as xgb
    device = device or resolve_device()
    major = int(xgb.__version__.split(".")[0])
    if device == "cuda":
        return {"tree_method": "hist", "device": "cuda"} if major >= 2 else {"tree_method": "gpu_hist"}
    return {"tree_method": "hist"}
