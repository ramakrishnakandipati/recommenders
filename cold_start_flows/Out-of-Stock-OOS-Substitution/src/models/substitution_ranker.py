"""GPU XGBoost substitution re-ranker: pairwise acceptance model, learning curves, SHAP, calibration."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from config.settings import FEATURE_COLS, settings
from src.models.hybrid_retriever import HybridRetriever
from src.utils import plot_style as ps
from src.utils.io_utils import update_json_section
from src.utils.logging_utils import get_logger, jlog

log = get_logger("training")
import matplotlib.pyplot as plt  # noqa: E402  (after plot_style forces Agg)

# XGBoost's CUDA predictor is not safe off the main thread (a predict() on a worker thread - e.g. a Flask request -
# kills the process or poisons its exit code). So: training and large batches (offline eval) run on the GPU from the
# main thread; small online batches (~100 candidates per request, where GPU launch overhead > CPU time) use a
# lock-guarded CPU copy of the very same model.
GPU_BATCH_MIN = 2000
MODEL_PATH_NAME = "substitution_ranker_xgb.json"
PARAMS: Dict[str, Any] = {
    "objective": "binary:logistic", "eval_metric": ["logloss", "aucpr"], "tree_method": "hist",
    "max_depth": 5, "eta": 0.06, "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 5,
    "reg_lambda": 2.0, "seed": settings.seed,
}


class SubstitutionRanker:
    def __init__(self, booster: Optional[xgb.Booster] = None, device: Optional[str] = None) -> None:
        self.device = device or settings.device
        self.booster = booster
        if booster is not None:
            booster.set_param({"device": self.device})
        self._cpu: Optional[xgb.Booster] = None
        self._lock = threading.Lock()
        self.last_backend = "none"

    def _cpu_booster(self) -> xgb.Booster:
        if self._cpu is None:
            cpu = xgb.Booster()
            cpu.load_model(bytearray(self.booster.save_raw("json")))
            cpu.set_param({"device": "cpu"})
            self._cpu = cpu
        return self._cpu

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.booster is not None, "ranker not trained"
        X = np.ascontiguousarray(X, dtype=np.float32)
        d = xgb.DMatrix(X, feature_names=FEATURE_COLS)
        if self.device == "cuda" and len(X) >= GPU_BATCH_MIN and threading.current_thread() is threading.main_thread():
            self.last_backend = "cuda"
            return np.asarray(self.booster.predict(d), dtype=np.float64)
        with self._lock:
            self.last_backend = "cpu"
            return np.asarray(self._cpu_booster().predict(d), dtype=np.float64)

    def save(self, path: Path, extra: Dict[str, Any]) -> None:
        assert self.booster is not None
        for k, v in extra.items():
            self.booster.set_attr(**{k: str(v)})
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path, device: Optional[str] = None) -> "SubstitutionRanker":
        b = xgb.Booster()
        b.load_model(str(path))
        return cls(b, device)

    def metadata(self) -> Dict[str, Any]:
        return dict(self.booster.attributes()) if self.booster is not None else {}


# ------------------------------------------------------------------ training frames
def build_frame(rt: HybridRetriever, events: pd.DataFrame, split: str) -> Dict[str, np.ndarray]:
    """One row per (event, eligible candidate). label = candidate is the SKU the shopper switched to AND recovered the cart."""
    ev = events[events["split"] == split]
    Xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    gid: List[np.ndarray] = []
    cold: List[np.ndarray] = []
    cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in ev.itertuples(index=False):
        key = (r.oos_sku, r.node)
        if key not in cache:
            cache[key] = rt.candidates(*key)
        c = cache[key]
        if len(c["surv"]) == 0:
            continue
        skus = np.array([rt.store.sku_ids[j] for j in c["surv"]])
        hit = skus == r.switched_sku
        if not hit.any():  # target removed by guardrails / outside the pool: no usable supervision
            continue
        Xs.append(c["X"])
        ys.append((hit & bool(r.cart_recovered)).astype(np.float32))
        gid.append(np.full(len(skus), r.event_id))
        cold.append(np.full(len(skus), bool(r.source_is_cold)))
    return {"X": np.vstack(Xs), "y": np.concatenate(ys), "gid": np.concatenate(gid), "cold": np.concatenate(cold)}


def _calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> Dict[str, Any]:
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    q[-1] += 1e-9
    ix = np.clip(np.digitize(p, np.unique(q)[1:-1]), 0, None)
    rows = []
    for b in np.unique(ix):
        m = ix == b
        rows.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    ece = sum(n * abs(a - o) for a, o, n in rows) / len(y)
    return {"bins": rows, "ece": float(ece), "brier": float(np.mean((p - y) ** 2))}


def _plot_learning(hist: Dict[str, Dict[str, List[float]]], best: int) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, m, title in zip(axs, ("logloss", "aucpr"), ("LogLoss (lower is better)", "AUCPR (higher is better)")):
        ax.plot(hist["train"][m], color=ps.BLUE, label="train")
        ax.plot(hist["val"][m], color=ps.ORANGE, label="validation")
        ax.axvline(best, color=ps.INK2, lw=1, ls="--")
        ax.text(best, ax.get_ylim()[1], " best round %d" % best, color=ps.INK2, va="top", fontsize=9)
        ax.set_title(title); ax.set_xlabel("boosting round"); ps.style_ax(ax); ax.legend(loc="center right")
    fig.suptitle("XGBoost (device=cuda, tree_method=hist) learning curves", x=0.01, ha="left", fontweight="bold")
    ps.save_fig(fig, settings.p("plots", "xgb_training_learning_curve.png"))


def _plot_shap(booster: xgb.Booster, X: np.ndarray) -> Dict[str, float]:
    cpu = xgb.Booster(model_file=None)
    cpu.load_model(bytearray(booster.save_raw("json")))
    cpu.set_param({"device": "cpu"})
    cpu.feature_names = FEATURE_COLS
    sub = X[np.random.default_rng(0).choice(len(X), size=min(4000, len(X)), replace=False)]
    # exact TreeSHAP values computed natively by XGBoost (last column is the bias term)
    sv = cpu.predict(xgb.DMatrix(sub, feature_names=FEATURE_COLS), pred_contribs=True)[:, :-1]
    mean_abs = np.abs(sv).mean(0)
    order = np.argsort(mean_abs)
    gain = booster.get_score(importance_type="gain")
    g = np.array([gain.get(f, gain.get("f%d" % i, 0.0)) for i, f in enumerate(FEATURE_COLS)])
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axs[0]
    ax.barh([FEATURE_COLS[i] for i in order], g[order] / max(g.sum(), 1e-12), color=ps.BLUE, height=0.6)
    ax.set_title("Gain importance (share)"); ps.style_ax(ax, "x"); ax.grid(False, axis="y")
    ax = axs[1]
    rng = np.random.default_rng(1)
    for row, i in enumerate(order):
        v = sub[:, i]
        z = (v - v.min()) / (np.ptp(v) + 1e-12)
        ax.scatter(sv[:, i], row + rng.uniform(-0.28, 0.28, len(v)), c=z, cmap=ps.SEQ, s=5, alpha=0.65, linewidths=0)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([FEATURE_COLS[i] for i in order])
    ax.axvline(0, color=ps.AXIS, lw=1); ax.set_xlabel("SHAP value (impact on log-odds of acceptance)")
    ax.set_title("SHAP summary (colour: low→high feature value)"); ps.style_ax(ax, "x"); ax.grid(False, axis="y")
    ps.save_fig(fig, settings.p("plots", "shap_feature_importance.png"))
    return {FEATURE_COLS[i]: float(mean_abs[i]) for i in range(len(FEATURE_COLS))}


def _plot_calibration(cal: Dict[str, Any]) -> None:
    pts = np.array(cal["bins"])
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    hi = max(pts[:, 0].max(), pts[:, 1].max()) * 1.1
    ax.plot([0, hi], [0, hi], color=ps.AXIS, lw=1.5, ls="--", label="perfect calibration")
    ax.plot(pts[:, 0], pts[:, 1], color=ps.BLUE, marker="o", label="held-out test (quantile bins)")
    ax.set_xlabel("mean predicted P(accept)"); ax.set_ylabel("observed acceptance rate")
    ax.set_title("Calibration reliability curve"); ps.style_ax(ax, "both"); ax.legend(loc="upper left")
    ax.text(0.98, 0.04, "ECE %.4f   Brier %.4f" % (cal["ece"], cal["brier"]), transform=ax.transAxes, ha="right", color=ps.INK2)
    ps.save_fig(fig, settings.p("plots", "calibration_reliability_curve.png"))


def train_ranker(rt: HybridRetriever, events: Optional[pd.DataFrame] = None, rounds: int = 600) -> SubstitutionRanker:
    t0 = time.time()
    if events is None:
        events = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    dev = settings.device
    tr, va, te = (build_frame(rt, events, s) for s in ("rank_train", "rank_val", "test"))
    log.info("frames: train %s pos=%d | val %s pos=%d | test %s pos=%d", tr["X"].shape, tr["y"].sum(), va["X"].shape,
             va["y"].sum(), te["X"].shape, te["y"].sum())
    params = {**PARAMS, "device": dev}
    dtr = xgb.DMatrix(tr["X"], label=tr["y"], feature_names=FEATURE_COLS)
    dva = xgb.DMatrix(va["X"], label=va["y"], feature_names=FEATURE_COLS)
    hist: Dict[str, Dict[str, List[float]]] = {}
    booster = xgb.train(params, dtr, rounds, evals=[(dtr, "train"), (dva, "val")], evals_result=hist,
                        early_stopping_rounds=40, verbose_eval=False)
    best = int(booster.best_iteration)
    SubstitutionRanker(booster, dev).save(settings.p("models", MODEL_PATH_NAME), {
        "feature_cols": ",".join(FEATURE_COLS), "best_round": best, "device": dev, "trained_with": "xgboost %s" % xgb.__version__})
    ranker = SubstitutionRanker.load(settings.p("models", MODEL_PATH_NAME), dev)  # fresh booster, no training-thread state
    p_te = ranker.predict(te["X"])
    ll = float(-np.mean(te["y"] * np.log(np.clip(p_te, 1e-9, 1)) + (1 - te["y"]) * np.log(np.clip(1 - p_te, 1e-9, 1))))
    from sklearn.metrics import average_precision_score, roc_auc_score
    cal = _calibration(te["y"], p_te)
    summary = {"device": dev, "tree_method": "hist", "params": {k: v for k, v in params.items() if k != "eval_metric"},
               "best_round": best, "rounds_trained": len(hist["train"]["logloss"]),
               "rows": {"train": int(len(tr["y"])), "val": int(len(va["y"])), "test": int(len(te["y"]))},
               "positives": {"train": int(tr["y"].sum()), "val": int(va["y"].sum()), "test": int(te["y"].sum())},
               "val_best": {m: hist["val"][m][best] for m in ("logloss", "aucpr")},
               "test": {"logloss": ll, "aucpr": float(average_precision_score(te["y"], p_te)),
                        "auc": float(roc_auc_score(te["y"], p_te)), "ece": cal["ece"], "brier": cal["brier"],
                        "base_rate": float(te["y"].mean())},
               "seconds": round(time.time() - t0, 1)}
    try:
        import torch
        if dev == "cuda":
            summary["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    _plot_learning(hist, best)
    summary["shap_mean_abs"] = _plot_shap(booster, te["X"])
    _plot_calibration(cal)
    update_json_section(settings.p("metrics", "training_history.json"), "xgboost", {
        "summary": summary, "history": {"train": hist["train"], "val": hist["val"]}})
    jlog(log, "ranker_trained", **{k: v for k, v in summary.items() if k not in ("params", "shap_mean_abs")})
    return ranker
