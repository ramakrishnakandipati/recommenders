"""Hybrid multi-source candidate generation (PMI/Swing, SASRec, Visual compatibility) fused with RRF."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from src.data.dataset import CatalogIndex
from src.models.co_visitation import CoVisitationGraph
from src.models.sasrec import SASRec, encode_carts, item_embeddings
from src.models.visual_compat import VisualCompat, make_faiss_index

SOURCE_LABELS = {"pmi": "PMI/Swing", "swing": "PMI/Swing", "sasrec": "SASRec", "visual": "VisualCompat"}


@dataclass
class Candidates:
    """Candidate set for one cart with per-signal scores and source attribution."""
    ids: np.ndarray
    signals: dict[str, np.ndarray]
    sources: list[list[str]]
    rrf: np.ndarray
    dense: dict[str, np.ndarray] = field(repr=False, default_factory=dict)


class HybridRetriever:
    """Combines the three retrievers; SASRec and visual neighbours come from FAISS inner-product indices."""

    def __init__(self, cat: CatalogIndex, graph: CoVisitationGraph, sasrec: SASRec, visual: VisualCompat,
                 cfg: dict[str, Any], device: torch.device) -> None:
        self.cat, self.graph, self.sasrec, self.visual, self.cfg, self.device = cat, graph, sasrec, visual, cfg, device
        self.sas_emb = item_embeddings(sasrec)
        self.sas_index = make_faiss_index(self.sas_emb)
        self.vis_index = make_faiss_index(visual.emb_b)

    def user_vec(self, cart: list[int]) -> np.ndarray:
        """SASRec vector of one cart (order preserved)."""
        return encode_carts(self.sasrec, [cart], self.device)[0]

    def dense_signals(self, cart: list[int], user_vec: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Score of every catalog item under each retriever (cart items included)."""
        u = self.user_vec(cart) if user_vec is None else user_vec
        q = self.visual.emb_a[cart].mean(0)
        q = q / (np.linalg.norm(q) + 1e-9)
        return {"pmi": self.graph.pmi[cart].mean(0), "swing": self.graph.swing[cart].mean(0),
                "sasrec": self.sas_emb @ u, "visual": self.visual.emb_b @ q}

    def retrieve(self, cart: list[int], user_vec: np.ndarray | None = None) -> Candidates:
        """Top ``per_source`` items from each source, fused by reciprocal rank into ``n_candidates``."""
        rc = self.cfg["retrieval"]
        per, n_cand, rk = rc["per_source"], rc["n_candidates"], rc["rrf_k"]
        u = self.user_vec(cart) if user_vec is None else user_vec
        dense = self.dense_signals(cart, u)
        in_cart = set(cart)
        lists: dict[str, list[int]] = {}
        for name in ("pmi", "swing"):
            d = dense[name].copy()
            d[cart] = -np.inf
            top = np.argpartition(-d, per)[:per]
            lists[name] = [int(i) for i in top[np.argsort(-d[top])] if d[i] > 0]
        q = self.visual.emb_a[cart].mean(0)
        q = (q / (np.linalg.norm(q) + 1e-9)).astype(np.float32)
        k = per + len(cart)
        for name, index, vec in (("sasrec", self.sas_index, u), ("visual", self.vis_index, q)):
            _, idx = index.search(vec[None].astype(np.float32), k)
            lists[name] = [int(i) for i in idx[0] if i >= 0 and int(i) not in in_cart][:per]
        rrf: dict[int, float] = {}
        src: dict[int, set[str]] = {}
        for name, lst in lists.items():
            for r, i in enumerate(lst):
                rrf[i] = rrf.get(i, 0.0) + 1.0 / (rk + r + 1)
                src.setdefault(i, set()).add(SOURCE_LABELS[name])
        order = sorted(rrf, key=lambda i: -rrf[i])[:n_cand]
        ids = np.array(order, np.int64)
        return Candidates(ids=ids, signals={n: dense[n][ids] for n in dense},
                          sources=[sorted(src[i]) for i in order], rrf=np.array([rrf[i] for i in order]), dense=dense)
