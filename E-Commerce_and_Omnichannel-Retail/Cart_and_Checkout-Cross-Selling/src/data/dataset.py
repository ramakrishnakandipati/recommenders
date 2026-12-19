"""Corpus loading, time-ordered splits, SASRec sequence dataset and category-pair priors."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils.paths import DATA_DIR


@dataclass
class CatalogIndex:
    """Dense, index-aligned catalog arrays (item id = row position, 0-based)."""
    df: pd.DataFrame
    sku2id: dict[str, int]
    price: np.ndarray
    margin: np.ndarray
    l1: np.ndarray
    l2: np.ndarray
    l3: np.ndarray
    style: np.ndarray
    multi_buy: np.ndarray
    pop: np.ndarray
    l3_names: list[str]
    l2_names: list[str]

    @property
    def n(self) -> int:
        return len(self.df)

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> "CatalogIndex":
        df = df.reset_index(drop=True)
        l3n, l2n = sorted(df["category_l3"].unique()), sorted(df["category_l2"].unique())
        sty = {s: i for i, s in enumerate(sorted(df["style_tag"].unique()))}
        return cls(df=df, sku2id={s: i for i, s in enumerate(df["sku_id"])},
                   price=df["price"].to_numpy(np.float32), margin=df["margin_pct"].to_numpy(np.float32),
                   l1=df["category_l1"].astype("category").cat.codes.to_numpy(),
                   l2=df["category_l2"].map({c: i for i, c in enumerate(l2n)}).to_numpy(),
                   l3=df["category_l3"].map({c: i for i, c in enumerate(l3n)}).to_numpy(),
                   style=df["style_tag"].map(sty).to_numpy(),
                   multi_buy=df["is_multi_buy"].to_numpy(bool), pop=df["popularity"].to_numpy(np.float32),
                   l3_names=l3n, l2_names=l2n)


@dataclass
class Corpus:
    """Catalog + baskets (as item-id lists) + time-ordered split indices."""
    cat: CatalogIndex
    inventory: pd.DataFrame
    sessions: pd.DataFrame
    baskets: list[list[int]]
    days: np.ndarray
    thresholds: np.ndarray
    splits: dict[str, np.ndarray] = field(default_factory=dict)

    def split_baskets(self, name: str) -> list[list[int]]:
        return [self.baskets[i] for i in self.splits[name]]


def load_corpus(cfg: dict[str, Any]) -> Corpus:
    """Load parquet files and build time-ordered splits: retrieval (A) / ranker (B) / test."""
    cat = CatalogIndex.from_df(pd.read_parquet(DATA_DIR / "catalog.parquet"))
    inv = pd.read_parquet(DATA_DIR / "inventory.parquet")
    ses = pd.read_parquet(DATA_DIR / "sessions.parquet").sort_values("ts").reset_index(drop=True)
    baskets = [[cat.sku2id[s] for s in items] for items in ses["items"]]
    days = (ses["ts"] - ses["ts"].min()).dt.total_seconds().to_numpy() / 86400.0
    n = len(ses)
    a_end = int(n * cfg["split"]["retrieval_frac"])
    b_end = a_end + int(n * cfg["split"]["ranker_frac"])
    idx = np.arange(n)
    val_start = int(a_end * (1 - cfg["sasrec"]["val_frac"]))
    splits = {"retrieval": idx[:a_end], "retrieval_fit": idx[:val_start], "retrieval_val": idx[val_start:a_end],
              "ranker": idx[a_end:b_end], "test": idx[b_end:]}
    return Corpus(cat, inv, ses, baskets, days, ses["free_ship_threshold"].to_numpy(np.float32), splits)


def category_pair_stats(baskets: list[list[int]], l3: np.ndarray, n_l3: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (prior, lift) matrices over ``category_l3``.

    ``prior[a, c]`` = P(basket contains category c | basket contains category a) (smoothed),
    ``lift[a, c]`` = prior[a, c] / P(c).
    """
    co = np.zeros((n_l3, n_l3), np.float64)
    occ = np.zeros(n_l3, np.float64)
    for b in baskets:
        cats = sorted({int(l3[i]) for i in b})
        for a in cats:
            occ[a] += 1
            for c in cats:
                if a != c:
                    co[a, c] += 1
    prior = (co + 0.1) / (occ[:, None] + 1.0)
    pc = (occ + 1) / (len(baskets) + 1)
    lift = prior / pc[None, :]
    np.fill_diagonal(lift, 0.0)
    return prior.astype(np.float32), lift.astype(np.float32)


class SASRecDataset(Dataset):
    """Right-padded (input, target) next-item sequences; item tokens are ``item_id + 1`` (0 = pad)."""

    def __init__(self, baskets: list[list[int]], max_len: int) -> None:
        self.x = np.zeros((len(baskets), max_len), np.int64)
        self.y = np.zeros((len(baskets), max_len), np.int64)
        keep = []
        for b in baskets:
            if len(b) < 2:
                continue
            seq = (np.array(b[-(max_len + 1):]) + 1)
            keep.append(seq)
        self.x = np.zeros((len(keep), max_len), np.int64)
        self.y = np.zeros((len(keep), max_len), np.int64)
        for r, seq in enumerate(keep):
            self.x[r, :len(seq) - 1] = seq[:-1]
            self.y[r, :len(seq) - 1] = seq[1:]

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.x[i]), torch.from_numpy(self.y[i])


def build_stock(corpus: Corpus, cfg: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Dense stock matrix ``(N, n_locations)`` (stores first, warehouse last) and the location names."""
    locs = list(cfg["data"]["stores"]) + [cfg["data"]["warehouse"]]
    piv = corpus.inventory.pivot(index="sku_id", columns="location_id", values="stock").reindex(corpus.cat.df["sku_id"])
    return piv[locs].fillna(0).to_numpy(np.int32), locs
