"""Directed substitution co-visitation graph: time-decayed pair mining, transition probs and PPMI on GPU."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from config.settings import settings
from src.utils.io_utils import update_json_section
from src.utils.logging_utils import get_logger, jlog

log = get_logger("training")
MAX_WINDOW_S = 1800.0


def mine_pairs(events: pd.DataFrame, lam: float) -> pd.DataFrame:
    """Mine (oos_sku_i -> switched_sku_j) inside the same session AND leaf category.

    A pair is formed between OOS event a and switch event b of one session when b's switch happens at/after
    a's OOS moment (within MAX_WINDOW_S). Weight = exp(-lambda * dt)."""
    a = events[["session_id", "leaf", "oos_sku", "ts_oos"]].rename(columns={"ts_oos": "t_a"})
    b = events[["session_id", "leaf", "switched_sku", "ts_switch"]].rename(columns={"ts_switch": "t_b"})
    m = a.merge(b, on=["session_id", "leaf"])
    m["dt"] = m["t_b"] - m["t_a"]
    m = m[(m["dt"] >= 0) & (m["dt"] <= MAX_WINDOW_S) & (m["oos_sku"] != m["switched_sku"])].copy()
    m["w"] = np.exp(-lam * m["dt"].values)
    return m


class CovisGraph:
    """Holds dense GPU score matrices (1500x1500 floats = ~9MB each) derived from the sparse tensors."""

    def __init__(self, sku_ids: List[str], n_events: np.ndarray, trans: torch.Tensor, ppmi: torch.Tensor,
                 meta: Dict[str, Any], device: Optional[str] = None) -> None:
        self.device = device or settings.device
        self.sku_ids = list(sku_ids)
        self.idx = {s: i for i, s in enumerate(self.sku_ids)}
        self.n = len(self.sku_ids)
        self.N = np.asarray(n_events, dtype=np.int64)
        self.meta = meta
        self.trans = trans.to(self.device)
        self.ppmi = ppmi.to(self.device)

        def rownorm(x: torch.Tensor) -> torch.Tensor:
            return x / x.max(dim=1, keepdim=True).values.clamp_min(1e-12)

        self.score = 0.5 * rownorm(self.trans) + 0.5 * rownorm(self.ppmi)  # in [0,1], per source row
        self._score_np = self.score.cpu().numpy()
        self._trans_np = self.trans.cpu().numpy()
        self._ppmi_np = self.ppmi.cpu().numpy()

    def n_events(self, sku: str) -> int:
        i = self.idx.get(sku)
        return int(self.N[i]) if i is not None else 0

    def row(self, sku: str) -> np.ndarray:
        """Normalised graph score of every known SKU as a substitute for `sku` (zeros if unknown/cold)."""
        i = self.idx.get(sku)
        return self._score_np[i] if i is not None else np.zeros(self.n, dtype=np.float32)

    def raw(self, sku: str) -> Dict[str, np.ndarray]:
        i = self.idx.get(sku)
        z = np.zeros(self.n, dtype=np.float32)
        return {"trans": self._trans_np[i] if i is not None else z, "ppmi": self._ppmi_np[i] if i is not None else z}

    def save(self, path: Path) -> None:
        torch.save({"sku_ids": self.sku_ids, "n_events": torch.from_numpy(self.N),
                    "transition": self.trans.cpu().to_sparse(), "ppmi": self.ppmi.cpu().to_sparse(), "meta": self.meta}, path)

    @classmethod
    def load(cls, path: Path, device: Optional[str] = None) -> "CovisGraph":
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(d["sku_ids"], d["n_events"].numpy(), d["transition"].to_dense(), d["ppmi"].to_dense(), d["meta"], device)


def build_graph(events: Optional[pd.DataFrame] = None, sku_ids: Optional[List[str]] = None,
                lam: Optional[float] = None, device: Optional[str] = None, save: bool = True) -> CovisGraph:
    t0 = time.time()
    dev = device or settings.device
    lam = settings.decay_lambda if lam is None else lam
    if events is None:
        events = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    if sku_ids is None:
        sku_ids = pd.read_parquet(settings.p("data", "catalog.parquet"), columns=["sku_id"])["sku_id"].tolist()
    ix = {s: i for i, s in enumerate(sku_ids)}
    n = len(sku_ids)
    train = events[events["split"] == "graph"]  # graph is built from its own session split only (no leakage)
    pairs = mine_pairs(train, lam)
    src = torch.tensor([ix[s] for s in pairs["oos_sku"]], dtype=torch.long, device=dev)
    dst = torch.tensor([ix[s] for s in pairs["switched_sku"]], dtype=torch.long, device=dev)
    w = torch.tensor(pairs["w"].values, dtype=torch.float32, device=dev)
    coo = torch.sparse_coo_tensor(torch.stack([src, dst]), w, (n, n)).coalesce()
    ci, cv = coo.indices(), coo.values()
    row_sum = torch.zeros(n, device=dev).index_add_(0, ci[0], cv)
    col_sum = torch.zeros(n, device=dev).index_add_(0, ci[1], cv)
    total = cv.sum()
    p_ij = cv / total
    p_i = row_sum[ci[0]] / total
    cs = col_sum.pow(0.75)  # context-distribution smoothing
    p_j = cs[ci[1]] / cs.sum()
    ppmi_v = torch.log(p_ij / (p_i * p_j)).clamp_min(0.0)
    trans_v = cv / row_sum[ci[0]]
    ppmi = torch.sparse_coo_tensor(ci, ppmi_v, (n, n)).coalesce().to_dense()
    trans = torch.sparse_coo_tensor(ci, trans_v, (n, n)).coalesce().to_dense()
    n_ev = np.zeros(n, dtype=np.int64)
    for s, c in train.groupby("oos_sku").size().items():
        n_ev[ix[s]] = int(c)
    meta = {"lambda": lam, "max_window_s": MAX_WINDOW_S, "n_graph_events": int(len(train)), "n_pairs": int(len(pairs)),
            "nnz": int(cv.numel()), "device": dev}
    g = CovisGraph(sku_ids, n_ev, trans, ppmi, meta, dev)
    if save:
        g.save(settings.p("models", "covisitation_graph.pt"))
    warm = n_ev[n_ev > 0]
    hist = {**meta, "density": round(cv.numel() / (n * n), 5), "skus_with_history": int((n_ev > 0).sum()),
            "skus_zero_history": int((n_ev == 0).sum()), "N_median_warm": float(np.median(warm)),
            "N_p90": float(np.percentile(n_ev, 90)), "N_max": int(n_ev.max()),
            "ppmi_positive_frac": round(float((ppmi_v > 0).float().mean()), 4), "seconds": round(time.time() - t0, 2)}
    if save:
        update_json_section(settings.p("metrics", "training_history.json"), "covisitation_graph", hist)
        jlog(log, "graph_built", **hist)
    return g


if __name__ == "__main__":
    build_graph()
