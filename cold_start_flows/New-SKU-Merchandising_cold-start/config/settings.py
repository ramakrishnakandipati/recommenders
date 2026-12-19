"""Centralised settings: paths, seeds, model dimensions, VLM endpoint.

Importing this module creates every ``outputs/`` subdirectory.
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional

# transformers probes TensorFlow/Flax if present; a broken TF install would crash imports.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
OUTPUT_DIR: Path = Path(os.environ.get("OUTPUT_DIR", ROOT_DIR / "outputs"))

DATA_DIR = OUTPUT_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
MODELS_DIR = OUTPUT_DIR / "models"
INDICES_DIR = OUTPUT_DIR / "indices"
PLOTS_DIR = OUTPUT_DIR / "plots"
FEATURE_VIZ_DIR = OUTPUT_DIR / "feature_visualizations"
METRICS_DIR = OUTPUT_DIR / "metrics"
SCREENSHOTS_DIR = OUTPUT_DIR / "screenshots"
LOGS_DIR = OUTPUT_DIR / "logs"

ALL_DIRS = [DATA_DIR, IMAGES_DIR, MODELS_DIR, INDICES_DIR, PLOTS_DIR,
            FEATURE_VIZ_DIR, METRICS_DIR, SCREENSHOTS_DIR, LOGS_DIR]
for _d in ALL_DIRS:
    _d.mkdir(parents=True, exist_ok=True)

# ---- determinism ----
SEED: int = 42

# ---- catalog sizes ----
N_USERS = 2000
N_WARM_SKUS = 1200
N_COLD_SKUS = 300
STYLES = ["Minimalist", "Streetwear", "Outdoor/Techwear", "Classic Formal", "Athleisure"]
CATEGORIES = ["Tops", "Bottoms", "Outerwear", "Footwear", "Accessories", "Bags"]
HISTORY_LEN = 10  # last-N purchased items fed to the user tower

# ---- model dims ----
EMBED_DIM = 128
VISUAL_DIM = 512   # open_clip ViT-B-32
TEXT_DIM = 384     # bge-small-en-v1.5
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
TEXT_MODEL = "BAAI/bge-small-en-v1.5"

# ---- VLM (OpenAI-compatible local server) ----
VLM_BASE_URL: str = os.environ.get("VLM_BASE_URL", "http://127.0.0.1:1234")
VLM_MODEL: str = os.environ.get("VLM_MODEL", "qwen3-vl-30b-a3b-instruct")
VLM_TIMEOUT_S: float = float(os.environ.get("VLM_TIMEOUT_S", "60"))

# ---- services ----
API_HOST = os.environ.get("API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("API_PORT", "5000"))
UI_PORT = int(os.environ.get("UI_PORT", "8501"))

# ---- artifact file names ----
F_CATALOG = DATA_DIR / "catalog.parquet"
F_USERS = DATA_DIR / "users.parquet"
F_INTERACTIONS = DATA_DIR / "interactions.parquet"
F_GROUND_TRUTH = DATA_DIR / "cold_start_ground_truth.parquet"
F_FEATURES = DATA_DIR / "multimodal_features.pt"
F_SCALERS = MODELS_DIR / "feature_scalers.pkl"
F_TWO_TOWER = MODELS_DIR / "two_tower_best.pt"
F_RANKER = MODELS_DIR / "mmoe_ranker_best.pt"
F_MODEL_CONFIG = MODELS_DIR / "model_config.json"
F_WARM_INDEX = INDICES_DIR / "warm_catalog.index"
F_COLD_INDEX = INDICES_DIR / "cold_start.index"
F_SKU_MAP = INDICES_DIR / "sku_id_map.json"
F_OFFLINE_METRICS = METRICS_DIR / "offline_metrics.json"
F_RECALL_BREAKDOWN = METRICS_DIR / "cold_start_recall_breakdown.csv"
F_BANDIT_METRICS = METRICS_DIR / "bandit_simulation_metrics.csv"
F_LATENCY = METRICS_DIR / "latency_benchmarks.json"
F_PIPELINE_LOG = LOGS_DIR / "pipeline.log"
F_TRAIN_LOG = LOGS_DIR / "training_history.jsonl"
F_VLM_LOG = LOGS_DIR / "vlm_enrichment.jsonl"
F_API_LOG = LOGS_DIR / "api_requests.jsonl"


def seed_everything(seed: int = SEED) -> None:
    """Seed python, numpy and torch (if importable) for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def get_device(prefer: Optional[str] = None) -> str:
    """Return 'cuda' when available (enforced), else 'cpu'."""
    import torch
    if prefer:
        return prefer
    return "cuda" if torch.cuda.is_available() else "cpu"
