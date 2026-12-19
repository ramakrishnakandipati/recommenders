"""Time-decayed co-visitation graph with PMI and Swing similarity (hub-penalised)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp


class CoVisitationGraph:
    """Item-item graph built from baskets.

    * ``cooc``  - sparse time-decayed co-occurrence counts (basket weight ``0.5 ** (age / half_life)``)
    * ``pmi``   - dense shrunken positive PMI: ``max(0, log(C_ij * W / (n_i n_j))) * C_ij / (C_ij + shrink)``
    * ``swing`` - dense Swing similarity ``sum_{u,v in U_i & U_j} w_u w_v / (alpha + |I_u & I_v|)``
                  divided by ``deg_j ** hub_penalty`` so popular hub items do not dominate.
    """

    def __init__(self, n_items: int, cfg: dict[str, Any]) -> None:
        self.n = n_items
        self.cfg = cfg
        self.cooc: sp.csr_matrix | None = None
        self.pmi = np.zeros((n_items, n_items), np.float32)
        self.swing = np.zeros((n_items, n_items), np.float32)
        self.degree = np.zeros(n_items, np.float32)

    def fit(self, baskets: list[list[int]], days: np.ndarray) -> "CoVisitationGraph":
        """Build co-occurrence, PMI and Swing from training baskets and their timestamps (days)."""
        c, n = self.cfg, self.n
        w = 0.5 ** ((days.max() - days) / c["half_life_days"])
        rows, cols, vals, raw = [], [], [], []
        mass = np.zeros(n, np.float64)
        for b, wb in zip(baskets, w):
            for i in b:
                mass[i] += wb
            for x in range(len(b)):
                for y in range(len(b)):
                    if x != y:
                        rows.append(b[x]); cols.append(b[y]); vals.append(wb); raw.append(1.0)
        cooc = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        cnt = sp.coo_matrix((raw, (rows, cols)), shape=(n, n)).tocsr()
        self.cooc = cooc
        self.degree = np.asarray((cnt > 0).sum(1)).ravel().astype(np.float32)
        total = float(w.sum())
        coo = cooc.tocoo()
        keep = cnt[coo.row, coo.col].A1 >= c["min_pair_count"]
        r, cc, v = coo.row[keep], coo.col[keep], coo.data[keep]
        pmi = np.log(np.maximum(v * total / (mass[r] * mass[cc] + 1e-9), 1e-9))
        pmi = np.maximum(pmi, 0.0) * v / (v + c["pmi_shrink"])
        self.pmi[r, cc] = pmi.astype(np.float32)
        self._fit_swing(baskets, w, cnt)
        return self

    def _fit_swing(self, baskets: list[list[int]], w: np.ndarray, cnt: sp.csr_matrix) -> None:
        """Compute Swing row by row on the most recent ``swing_max_baskets`` baskets of each item."""
        n, c = self.n, self.cfg
        bi = sp.lil_matrix((len(baskets), n), dtype=np.float32)
        for r, b in enumerate(baskets):
            bi[r, b] = 1.0
        bi = bi.tocsr()
        bcsc = bi.tocsc()
        size = np.asarray(bi.sum(1)).ravel()
        act = 1.0 / np.sqrt(np.maximum(size, 1.0)) * w  # user (basket) weight with activity + time decay
        swing = self.swing
        for i in range(n):
            ub = bcsc.indices[bcsc.indptr[i]:bcsc.indptr[i + 1]]
            if len(ub) < 2:
                continue
            ub = ub[-c["swing_max_baskets"]:]
            m = bi[ub].toarray()
            cols = np.where(m.any(0))[0]
            m = m[:, cols]
            overlap = m @ m.T
            wm = np.outer(act[ub], act[ub]) / (c["swing_alpha"] + overlap)
            np.fill_diagonal(wm, 0.0)
            s = 0.5 * ((wm @ m) * m).sum(0)
            swing[i, cols] = s
        swing[np.arange(n), np.arange(n)] = 0.0
        swing /= np.power(np.maximum(self.degree, 1.0), c["hub_penalty"])[None, :]
        swing /= max(float(np.percentile(swing[swing > 0], 99.5)) if (swing > 0).any() else 1.0, 1e-9)
        self.swing = swing.astype(np.float32)

    def scores(self, cart: list[int], kind: str = "pmi") -> np.ndarray:
        """Mean neighbour score of every item for a cart (``kind`` in {'pmi','swing'})."""
        mat = self.pmi if kind == "pmi" else self.swing
        return mat[cart].mean(0)

    def neighbors(self, item: int, kind: str = "pmi", k: int = 10) -> list[tuple[int, float]]:
        """Top-k neighbours of one item."""
        row = (self.pmi if kind == "pmi" else self.swing)[item]
        idx = np.argsort(-row)[:k]
        return [(int(j), float(row[j])) for j in idx if row[j] > 0]

    def save(self, path: Path) -> None:
        np.savez_compressed(path, pmi=self.pmi, swing=self.swing, degree=self.degree)

    @classmethod
    def load(cls, path: Path, cfg: dict[str, Any]) -> "CoVisitationGraph":
        z = np.load(path)
        g = cls(z["pmi"].shape[0], cfg)
        g.pmi, g.swing, g.degree = z["pmi"], z["swing"], z["degree"]
        return g
