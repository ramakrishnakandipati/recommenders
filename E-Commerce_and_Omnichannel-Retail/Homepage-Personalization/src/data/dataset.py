"""Feature store, PyTorch Datasets and DataLoaders (padded sessions, LogQ probabilities)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


class FeatureStore:
    """Holds user/item feature tensors on a device; shared by training and serving."""

    def __init__(self, data: Dict[str, Any], device: torch.device) -> None:
        self.dims = data["cfg_dims"]
        self.device = device
        u, it = data["user"], data["item"]
        t = lambda a, dt=None: torch.as_tensor(np.asarray(a), dtype=dt).to(device)  # noqa: E731
        self.user_cont = t(np.concatenate([
            u["aff"] * self.dims["n_cat"], u["brand_aff"] * self.dims["n_brand"] / 4,
            u["online_ratio"][:, None], u["return_rate"][:, None] * 4,
            (u["price_tier"][:, None] / 2.0)], axis=1), torch.float32)
        self.user_seg = t(u["seg"], torch.long)
        self.user_local = t(u["has_local_store"], torch.long)
        self.user_store = t(u["store"], torch.long)
        self.user_tier = t(u["price_tier"], torch.long)
        self.user_aff = t(u["aff"], torch.float32)
        lp = np.log1p(it["price"])
        lp = (lp - lp.mean()) / lp.std()
        self.item_cat = t(it["cat"], torch.long)
        self.item_sub = t(it["sub"], torch.long)
        self.item_brand = t(it["brand"], torch.long)
        self.item_tier = t(it["tier"], torch.long)
        self.item_cont = t(np.stack([lp, it["discount"] * 3, it["margin"] * 3, it["return_risk"] * 3],
                                    axis=1), torch.float32)
        self.item_mm = t(it["mm"], torch.float32)
        self.item_margin = t(it["margin"], torch.float32)
        self.item_price = t(it["price"], torch.float32)
        self.item_return_risk = t(it["return_risk"], torch.float32)
        self.item_discount = t(it["discount"], torch.float32)
        self.item_is_new = t(it["is_new"], torch.bool)
        self.store_stock = t(it["store_stock"], torch.int16)
        self.wh_stock = t(it["wh_stock"], torch.int32)
        self.ship_ok = t(it["ship_ok"], torch.bool)
        self.item_durable = t(it["durable"], torch.bool)
        self.user_region = t(u["region"], torch.long)
        self.user_cont_dim = self.user_cont.shape[1]
        self.item_cont_dim = self.item_cont.shape[1]


class EventDataset(Dataset):
    """Row-indexable dataset of funnel events; accepts index lists for fast batched access."""

    def __init__(self, data: Dict[str, Any], split: int, positives_only: bool = False) -> None:
        ev = data["events"]
        m = data["split"] == split
        if positives_only:
            m &= ev["click"] > 0
        self.rows = np.where(m)[0]
        g = lambda k: torch.as_tensor(ev[k][self.rows])  # noqa: E731
        self.user, self.item, self.hist = g("user").long(), g("item").long(), g("hist").long()
        self.device_, self.tod, self.chan = g("device").long(), g("tod").long(), g("chan").long()
        self.labels = torch.stack([g("click"), g("atc"), g("purchase"), g("ret"), g("repeat7")],
                                  dim=1).float()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: Sequence[int]) -> Dict[str, torch.Tensor]:
        i = torch.as_tensor(idx)
        return dict(user=self.user[i], item=self.item[i], hist=self.hist[i], dev=self.device_[i],
                    tod=self.tod[i], chan=self.chan[i], labels=self.labels[i], row=i)


def make_loader(ds: EventDataset, batch_size: int, shuffle: bool, drop_last: bool = False) -> DataLoader:
    """DataLoader that yields pre-batched dicts via a BatchSampler."""
    base = RandomSampler(ds) if shuffle else SequentialSampler(ds)
    return DataLoader(ds, sampler=BatchSampler(base, batch_size, drop_last), batch_size=None)


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    """Move a batch dict to ``device``."""
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def compute_log_q(data: Dict[str, Any], n_items: int) -> torch.Tensor:
    """log sampling probability of each item as an in-batch negative (smoothed train click frequency)."""
    ev, sp = data["events"], data["split"]
    m = (sp == 0) & (ev["click"] > 0)
    cnt = np.bincount(ev["item"][m], minlength=n_items).astype(np.float64) + 1.0
    return torch.as_tensor(np.log(cnt / cnt.sum()), dtype=torch.float32)
