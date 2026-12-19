"""Shared fixtures: a tiny end-to-end environment trained once per test session."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def tiny_env(tmp_path_factory):
    """Generate data, train both models, build the index and an Engine in a temp outputs dir."""
    import run_pipeline as rp
    from src.engine import Engine
    from src.utils.device import get_device, seed_everything
    from src.utils.logger import setup_logging
    from src.utils.paths import PathManager, load_config

    cfg = load_config()
    cfg["data"].update(n_users=400, n_items=700, n_stores=6, n_events=9000)
    cfg["two_tower"].update(epochs=3, batch_size=256)
    cfg["mmoe"].update(epochs=2, batch_size=512)
    pm = PathManager(cfg, tmp_path_factory.mktemp("outputs"))
    setup_logging(pm.log("pipeline.log"))
    seed_everything(cfg["seed"])
    dev = get_device()
    rp.stage_data(cfg, pm)
    rp.stage_train(cfg, pm, dev)
    rp.stage_index(cfg, pm, dev)
    return cfg, pm, Engine(cfg, pm, dev)
