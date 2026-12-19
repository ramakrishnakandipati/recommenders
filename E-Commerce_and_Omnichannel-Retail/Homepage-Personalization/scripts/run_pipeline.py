"""End-to-end orchestrator: data -> train -> index -> evaluate -> plots, all saved under outputs/.

Usage:  python scripts/run_pipeline.py [--stage data --stage train ...] [--outputs DIR] [--config PATH]
"""
from __future__ import annotations

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.dataset import EventDataset, FeatureStore, compute_log_q  # noqa: E402
from src.data.synthetic_generator import generate_dataset, load_dataset, save_dataset  # noqa: E402
from src.models.mmoe import CROSS_DIM, MMoE, build_rank_matrix, train_mmoe  # noqa: E402
from src.models.two_tower import TwoTower, train_two_tower  # noqa: E402
from src.retrieval.faiss_index import ItemIndex  # noqa: E402
from src.utils.device import get_device, seed_everything, vram_summary  # noqa: E402
from src.utils.logger import JsonlLogger, setup_logging  # noqa: E402
from src.utils.paths import PathManager, load_config  # noqa: E402

STAGES = ["data", "train", "index", "eval", "flows", "viz"]
log = logging.getLogger("omni.pipeline")


def stage_data(cfg, pm):
    """Generate the synthetic dataset and persist it with encoder metadata."""
    data = generate_dataset(cfg)
    save_dataset(data, pm.model("synthetic_dataset.pkl"))
    enc = {"dims": data["cfg_dims"], "category_names": data["category_names"],
           "segment_names": data["segment_names"]}
    with open(pm.model("encoders.pkl"), "wb") as f:
        pickle.dump(enc, f)
    log.info("Data saved (%d users, %d items, %d events)", data["cfg_dims"]["n_users"],
             data["cfg_dims"]["n_items"], len(data["events"]["user"]))


def stage_train(cfg, pm, device):
    """Train Two-Tower, then MMoE on its frozen embeddings."""
    data = load_dataset(pm.model("synthetic_dataset.pkl"))
    fs = FeatureStore(data, device)
    audit = JsonlLogger(pm.log("training_audit.jsonl"))
    tt = TwoTower(data["cfg_dims"], fs.user_cont_dim, fs.item_cont_dim, cfg["two_tower"]).to(device)
    log.info("Two-Tower params: %.2fM | %s", sum(p.numel() for p in tt.parameters()) / 1e6, vram_summary())
    log_q = compute_log_q(data, data["cfg_dims"]["n_items"])
    train_two_tower(tt, fs, data, log_q, device, pm.model("two_tower_best.pt"),
                    pm.metric("two_tower_history.csv"), audit, cfg["two_tower"])
    X, Y = {}, {}
    for name, sp in (("train", 0), ("val", 1)):
        X[name], Y[name], _ = build_rank_matrix(tt, fs, EventDataset(data, sp), device)
    mm = MMoE(X["train"].shape[1], cfg["mmoe"]).to(device)
    log.info("MMoE params: %.2fM | input dim %d (cross %d)", sum(p.numel() for p in mm.parameters()) / 1e6,
             X["train"].shape[1], CROSS_DIM)
    train_mmoe(mm, X, Y, device, pm.model("mmoe_best.pt"), pm.metric("mmoe_history.csv"), audit, cfg["mmoe"])


def stage_index(cfg, pm, device):
    """Embed the catalog and build/persist the ANN index."""
    data = load_dataset(pm.model("synthetic_dataset.pkl"))
    fs = FeatureStore(data, device)
    tt = TwoTower(data["cfg_dims"], fs.user_cont_dim, fs.item_cont_dim, cfg["two_tower"]).to(device)
    tt.load_state_dict(torch.load(pm.model("two_tower_best.pt"), map_location=device))
    tt.eval()
    with torch.no_grad():
        emb = tt.encode_items(fs).cpu().numpy()
    idx = ItemIndex(device, cfg["retrieval"]["use_gpu_faiss"]).build(emb)
    idx.save(pm.model("catalog_gpu.index"), pm.model("item_embeddings.npy"))
    log.info("Index saved (%d vectors, backend=%s)", idx.size, idx.backend)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="append", choices=STAGES, help="stage(s) to run (default: all)")
    ap.add_argument("--outputs", default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    pm = PathManager(cfg, a.outputs)
    setup_logging(pm.log("pipeline.log"))
    seed_everything(cfg["seed"])
    device = get_device()
    stages = a.stage or STAGES
    t0 = time.time()
    for s in STAGES:
        if s not in stages:
            continue
        ts = time.time()
        log.info("=== stage: %s ===", s)
        if s == "data":
            stage_data(cfg, pm)
        elif s == "train":
            stage_train(cfg, pm, device)
        elif s == "index":
            stage_index(cfg, pm, device)
        elif s == "eval":
            from src.engine import Engine
            from src.evaluation.metrics import run_offline_eval
            run_offline_eval(Engine(cfg, pm, device), pm, cfg)
        elif s == "flows":
            from src.engine import Engine
            from src.flows import run_flows
            run_flows(Engine(cfg, pm, device), pm)
        elif s == "viz":
            from src.engine import Engine
            from src.evaluation.visualizer import render_all
            render_all(Engine(cfg, pm, device), pm, cfg)
        log.info("stage %s done in %.1fs", s, time.time() - ts)
    log.info("Pipeline finished in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
