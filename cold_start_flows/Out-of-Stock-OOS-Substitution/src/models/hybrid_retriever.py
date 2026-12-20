"""Dynamic weighted hybrid retrieval: alpha(N_i) fusion of graph + multimodal content, with guardrails."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from config.settings import FEATURE_COLS, settings
from src.data.feature_store import FeatureStore, facets_compatible
from src.models.covisitation_graph import CovisGraph
from src.models.multimodal_encoder import VectorIndex


class Ranker(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


def alpha_of(n_events: float, tau: float) -> float:
    """alpha(N) = N / (N + tau): 0 for cold-start SKUs, -> 1 as behavioural evidence accumulates."""
    return float(n_events) / (float(n_events) + float(tau)) if tau > 0 or n_events > 0 else 0.0


class HybridRetriever:
    def __init__(self, store: FeatureStore, graph: CovisGraph, index: VectorIndex, joint: np.ndarray,
                 image: np.ndarray, text: np.ndarray, ranker: Optional[Ranker] = None) -> None:
        self.store, self.graph, self.index = store, graph, index
        self.joint, self.image, self.text = joint, image, text
        self.ranker = ranker

    # ----------------------------------------------------------- live ingestion
    def add_sku(self, record: Dict[str, Any], joint: np.ndarray, image: np.ndarray, text: np.ndarray,
                stock_by_node: Optional[Dict[str, int]] = None) -> int:
        i = self.store.add_sku(record, stock_by_node)
        self.joint = np.vstack([self.joint, joint.reshape(1, -1)])
        self.image = np.vstack([self.image, image.reshape(1, -1)])
        self.text = np.vstack([self.text, text.reshape(1, -1)])
        self.index.add(joint.reshape(1, -1))
        return i

    def n_events(self, sku: str) -> int:
        return self.graph.n_events(sku)

    def _graph_row(self, sku: str) -> np.ndarray:
        row = self.graph.row(sku)
        if len(row) < len(self.store):
            row = np.concatenate([row, np.zeros(len(self.store) - len(row), dtype=row.dtype)])
        return row

    # ----------------------------------------------------------- core scoring
    def candidates(self, src: str, node: str, tau: Optional[float] = None, alpha_override: Optional[float] = None,
                   safety_stock_min: Optional[int] = None, max_price_increase_pct: Optional[float] = None,
                   apply_facets: bool = True, apply_price: bool = True, pool_n: Optional[int] = None) -> Dict[str, Any]:
        st = self.store
        tau = settings.tau if tau is None else tau
        safety = settings.safety_stock_min if safety_stock_min is None else safety_stock_min
        cap = settings.max_price_increase_pct if max_price_increase_pct is None else max_price_increase_pct
        pool_n = pool_n or settings.candidate_pool
        si = st.idx[src]
        nk = st.nodes.index(node)
        n_i = self.n_events(src)
        alpha = float(alpha_override) if alpha_override is not None else alpha_of(n_i, tau)
        lat: Dict[str, float] = {}

        t = time.perf_counter()
        _, ids = self.index.search(self.joint[si:si + 1], min(pool_n, len(st)))
        lat["faiss_ms"] = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        g_row = self._graph_row(src)
        pool = np.unique(np.concatenate([ids[0], np.nonzero(g_row)[0]]))
        pool = pool[pool != si]
        lat["graph_ms"] = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        s_rec = st.records[si]
        keep: List[int] = []
        rejected: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        qty_all = st.stock[:, nk]
        for j in pool:
            reason = ""
            c_rec = st.records[j]
            if st.leaf[j] != st.leaf[si]:
                reason = "different_leaf_category"
            elif apply_facets and not facets_compatible(s_rec, c_rec)[0]:
                reason = facets_compatible(s_rec, c_rec)[1]
            elif qty_all[j] < safety:
                reason = "insufficient_stock:%d<%d at %s" % (qty_all[j], safety, node)
            elif apply_price and st.price[j] / st.price[si] - 1.0 > cap / 100.0:
                reason = "price_increase_exceeds_cap:+%.0f%%>%.0f%%" % (100 * (st.price[j] / st.price[si] - 1.0), cap)
            if reason:
                key = reason.split(":")[0]
                counts[key] = counts.get(key, 0) + 1
                if key != "different_leaf_category":
                    rejected.append({"sku_id": c_rec["sku_id"], "title": c_rec["title"], "reason": reason,
                                     "price": c_rec["price"], "stock_qty": int(qty_all[j])})
            else:
                keep.append(int(j))
        surv = np.array(keep, dtype=np.int64)
        lat["filter_ms"] = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        out: Dict[str, Any] = {"src": src, "src_idx": si, "node": node, "N": n_i, "alpha": alpha, "tau": tau,
                               "surv": surv, "pool": pool, "rejected": rejected, "rejection_counts": counts, "pool_size": int(len(pool)),
                               "latency": lat, "cold_start": n_i == 0}
        if len(surv) == 0:
            out.update(X=np.zeros((0, len(FEATURE_COLS))), hybrid=np.zeros(0), graph=np.zeros(0), content=np.zeros(0))
            lat["features_ms"] = (time.perf_counter() - t) * 1e3
            return out
        cos = self.joint[surv] @ self.joint[si]
        vis = self.image[surv] @ self.image[si]
        txt = self.text[surv] @ self.text[si]
        lo, hi = float(cos.min()), float(cos.max())
        content = (cos - lo) / (hi - lo) if hi - lo > 1e-9 else np.ones_like(cos)
        g = g_row[surv].astype(np.float64)
        hybrid = alpha * g + (1.0 - alpha) * content
        price_ratio = st.price[surv] / st.price[si]
        X = np.column_stack([
            g, vis, txt, hybrid, np.full(len(surv), alpha), price_ratio, st.unit_price_arr[surv] / st.unit_price_arr[si],
            st.margin_arr[surv] - st.margin_arr[si], (st.brand_arr[surv] == st.brand_arr[si]).astype(float),
            st.rating_arr[surv] - st.rating_arr[si], np.log1p(qty_all[surv]),
        ]).astype(np.float32)
        out.update(X=X, hybrid=hybrid, graph=g, content=content, cos=cos, vis=vis, txt=txt)
        lat["features_ms"] = (time.perf_counter() - t) * 1e3
        return out

    # ----------------------------------------------------------- public API
    def retrieve(self, src: str, node: str, k: int = 5, use_ranker: bool = True, **kw: Any) -> Dict[str, Any]:
        t_all = time.perf_counter()
        c = self.candidates(src, node, **kw)
        surv, X = c["surv"], c["X"]
        lat = c["latency"]
        p_accept = None
        t = time.perf_counter()
        if use_ranker and self.ranker is not None and len(surv):
            p_accept = np.asarray(self.ranker.predict(X), dtype=np.float64)
            order = np.argsort(-p_accept, kind="stable")
        else:
            order = np.argsort(-c["hybrid"], kind="stable") if len(surv) else np.array([], dtype=int)
        lat["xgb_ms"] = (time.perf_counter() - t) * 1e3 if p_accept is not None else 0.0
        top = order[:k]
        t = time.perf_counter()
        items = []
        for r, o in enumerate(top, 1):
            j = int(surv[o])
            rec = self.store.records[j]
            items.append({
                "rank": r, "sku_id": rec["sku_id"], "title": rec["title"], "brand": rec["brand"], "leaf": rec["leaf"],
                "price": rec["price"], "unit_price": rec["unit_price"], "image_path": rec["image_path"],
                "stock_qty": int(self.store.stock[j, self.store.nodes.index(node)]),
                "scores": {"s_hybrid": round(float(c["hybrid"][o]), 4), "s_graph": round(float(c["graph"][o]), 4),
                           "s_content": round(float(c["content"][o]), 4), "s_visual": round(float(c["vis"][o]), 4),
                           "s_text": round(float(c["txt"][o]), 4),
                           "p_accept": None if p_accept is None else round(float(p_accept[o]), 4)},
                "features": {n: round(float(v), 4) for n, v in zip(FEATURE_COLS, X[o])},
                "badges": self.store.badges(src, rec["sku_id"], node),
                "diff": self.store.attribute_diff(src, rec["sku_id"], node),
            })
        lat["badges_ms"] = (time.perf_counter() - t) * 1e3
        lat["total_ms"] = (time.perf_counter() - t_all) * 1e3
        return {"source": src, "node": node, "N_i": c["N"], "alpha": round(c["alpha"], 4), "tau": c["tau"],
                "cold_start": c["cold_start"], "ranker": "xgboost" if p_accept is not None else "hybrid_score",
                "pool_size": c["pool_size"], "n_eligible": int(len(surv)), "candidates": items,
                "rejected": c["rejected"], "rejection_counts": c["rejection_counts"],
                "latency_ms": {k_: round(v, 3) for k_, v in lat.items()}}
