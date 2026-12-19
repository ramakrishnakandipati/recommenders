"""GPU XGBoost attach-rate ranker with isotonic calibration and the margin-weighted final score."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from src.data.dataset import CatalogIndex, Corpus
from src.models.retrieval import Candidates, HybridRetriever
from src.models.sasrec import encode_carts
from src.utils.device import get_logger

log = get_logger("ranker")

FEATURES = ["pmi_score", "swing_score", "sasrec_cosine_sim", "visual_compat_score", "cart_total",
            "distance_to_free_shipping", "fills_free_shipping_gap", "price_ratio_to_cart", "same_style_tag",
            "category_pair_prior", "item_pop_log", "cart_size", "n_sources",
            "rank_pmi", "rank_swing", "rank_sasrec", "rank_visual", "gap_pmi", "gap_swing", "gap_sasrec", "gap_visual"]
# features 11-13 are supplementary context; the last 8 are within-cart relative rank / gap-to-best of each retriever signal


def build_features(cat: CatalogIndex, cart: list[int], cand: Candidates, threshold: float, prior: np.ndarray) -> np.ndarray:
    """Feature matrix ``(n_candidates, len(FEATURES))`` for one cart."""
    ids = cand.ids
    total = float(cat.price[cart].sum())
    dist = max(0.0, threshold - total)
    price = cat.price[ids]
    styles = cat.style[cart]
    major = np.bincount(styles).argmax()
    X = np.empty((len(ids), len(FEATURES)), np.float32)
    X[:, 0], X[:, 1] = cand.signals["pmi"], cand.signals["swing"]
    X[:, 2], X[:, 3] = cand.signals["sasrec"], cand.signals["visual"]
    X[:, 4], X[:, 5] = total, dist
    X[:, 6] = ((dist > 0) & (price >= dist)).astype(np.float32)
    X[:, 7] = price / max(total, 1.0)
    X[:, 8] = (cat.style[ids] == major).astype(np.float32)
    X[:, 9] = prior[np.ix_(cat.l3[cart], cat.l3[ids])].mean(0)
    X[:, 10] = np.log1p(cat.pop[ids])
    X[:, 11] = len(cart)
    X[:, 12] = [len(s) for s in cand.sources]
    for j, name in enumerate(("pmi", "swing", "sasrec", "visual")):
        v = cand.signals[name]
        X[:, 13 + j] = np.argsort(np.argsort(-v)) / max(len(v) - 1, 1)
        X[:, 17 + j] = v.max() - v
    return X


def bridges_free_shipping(price: np.ndarray, cart_total: float, threshold: float) -> np.ndarray:
    """True where adding the item moves the cart from below the threshold to at/above it."""
    gap = threshold - cart_total
    return (gap > 0) & (price >= gap)


def final_score(prob: np.ndarray, price: np.ndarray, margin: np.ndarray, bridge: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """``P(attach) * (price * margin)^alpha * (1 + beta * bridges_free_shipping)``."""
    return prob * np.power(np.maximum(price * margin, 1e-3), alpha) * (1.0 + beta * bridge.astype(np.float32))


def build_ranker_dataset(corpus: Corpus, retriever: HybridRetriever, split: str, prior: np.ndarray,
                         max_baskets: int | None = None, label_mode: str = "next") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Attach samples: every basket prefix is a cart; ``next`` labels the item added next, ``basket`` any later item."""
    idx = corpus.splits[split][:max_baskets]
    carts, meta = [], []
    for bi in idx:
        b = corpus.baskets[bi]
        for k in range(1, len(b)):
            carts.append(b[:k]); meta.append((bi, k))
    uvecs = encode_carts(retriever.sasrec, carts, retriever.device)
    Xs, ys, gs = [], [], []
    for g, (cart, (bi, k), u) in enumerate(zip(carts, meta, uvecs)):
        cand = retriever.retrieve(cart, u)
        Xs.append(build_features(corpus.cat, cart, cand, float(corpus.thresholds[bi]), prior))
        rest = {corpus.baskets[bi][k]} if label_mode == "next" else set(corpus.baskets[bi][k:])
        ys.append(np.array([int(i) in rest for i in cand.ids], np.float32))
        gs.append(np.full(len(cand.ids), g, np.int32))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)


class AttachRanker:
    """XGBoost (CUDA ``hist``) binary classifier predicting P(attach | candidate, cart), isotonic-calibrated."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg["ranker"]
        self.model: xgb.XGBClassifier | None = None
        self.iso: IsotonicRegression | None = None
        self.device_used = "cpu"

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
        """Fit on 80% of carts, early-stop/calibrate on the remaining 20%."""
        c = self.cfg
        ug = np.unique(groups)
        rng = np.random.default_rng(0)
        val_g = set(rng.choice(ug, int(0.2 * len(ug)), replace=False).tolist())
        vm = np.array([g in val_g for g in groups])
        params = dict(n_estimators=c["n_estimators"], max_depth=c["max_depth"], learning_rate=c["learning_rate"],
                      subsample=c["subsample"], colsample_bytree=c["colsample_bytree"], tree_method="hist",
                      eval_metric="logloss", early_stopping_rounds=c["early_stopping_rounds"])
        for dev in ("cuda", "cpu"):
            try:
                self.model = xgb.XGBClassifier(device=dev, **params)
                self.model.fit(X[~vm], y[~vm], eval_set=[(X[vm], y[vm])], verbose=False)
                self.device_used = dev
                break
            except Exception as exc:  # CUDA build missing -> CPU fallback
                log.warning("XGBoost device=%s failed (%s)", dev, exc)
        self.model.get_booster().set_param({"device": "cpu"})  # tiny batches are faster on CPU at serve time
        raw = self.model.predict_proba(X[vm])[:, 1]
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, y[vm])
        from sklearn.metrics import log_loss, roc_auc_score
        cal = self.iso.predict(raw)
        res = {"device": self.device_used, "best_iteration": int(self.model.best_iteration), "val_auc": float(roc_auc_score(y[vm], raw)),
               "val_logloss_raw": float(log_loss(y[vm], np.clip(raw, 1e-6, 1 - 1e-6))),
               "val_logloss_calibrated": float(log_loss(y[vm], np.clip(cal, 1e-6, 1 - 1e-6))),
               "positive_rate": float(y.mean()), "n_rows": int(len(y)),
               "evals": {k: [float(x) for x in v] for k, v in self.model.evals_result()["validation_0"].items()},
               "val_raw": raw[::20].tolist(), "val_y": y[vm][::20].tolist()}
        return res

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Calibrated attach probabilities."""
        return self.iso.predict(self.model.predict_proba(X)[:, 1]).astype(np.float32)

    def feature_importance(self) -> dict[str, float]:
        return {f: float(v) for f, v in zip(FEATURES, self.model.feature_importances_)}

    def save(self, path: Path) -> None:
        self.model.save_model(str(path.with_suffix(".json")))
        with open(path.with_suffix(".iso.pkl"), "wb") as fh:
            pickle.dump(self.iso, fh)

    @classmethod
    def load(cls, path: Path, cfg: dict[str, Any]) -> "AttachRanker":
        r = cls(cfg)
        r.model = xgb.XGBClassifier()
        r.model.load_model(str(path.with_suffix(".json")))
        r.model.get_booster().set_param({"device": "cpu"})
        with open(path.with_suffix(".iso.pkl"), "rb") as fh:
            r.iso = pickle.load(fh)
        return r
