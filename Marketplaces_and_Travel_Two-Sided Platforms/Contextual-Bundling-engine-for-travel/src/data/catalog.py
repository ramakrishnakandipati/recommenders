"""GPU-resident catalog: item tensors for hotels / flights / activities."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch

from config.settings import HUB_LIST, VERTICALS, get_settings

HUB_IDX = {h: i for i, h in enumerate(HUB_LIST)}
ELIG = ["elig_strict", "elig_standard", "elig_flex"]


class Catalog:
    def __init__(self, device: str = "cpu", data_dir: Path | None = None):
        s = get_settings()
        d = Path(data_dir or s.data_dir)
        self.device = device
        self.df: Dict[str, pd.DataFrame] = {
            "hotel": pd.read_parquet(d / "hotels.parquet"),
            "flight": pd.read_parquet(d / "flights.parquet"),
            "activity": pd.read_parquet(d / "activities.parquet"),
        }
        self.id2idx = {v: {k: i for i, k in enumerate(df.item_id)} for v, df in self.df.items()}
        T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
        self.t: Dict[str, Dict[str, torch.Tensor]] = {}
        for v, df in self.df.items():
            t = {
                "city": T(df.city.map(HUB_IDX).values, torch.long),
                "price": T(df.base_price.values), "net": T(df.supplier_net_rate.values),
                "margin": T(df.margin_pct.values), "elig": T(df[ELIG].values, torch.long),
                "peak": T(df.peak_month.values), "sdi": T(df.seasonal_demand_index.values),
                "preferred": T(df.preferred.astype(float).values),
                "vec": T(np.stack(df.vec.values)),
            }
            if v == "hotel":
                t.update(occ=T(df.occupancy_per_room.values), cap=T(df.rooms_available.values),
                         min_days=T(df.min_stay_nights.values), star=T(df.star.values), rating=T(df.rating.values))
            elif v == "flight":
                t.update(origin=T(df.origin.map(HUB_IDX).values, torch.long), cap=T(df.seats_available.values),
                         cabin=T(df.cabin.values), stops=T(df.stops.values), dur=T(df.duration_hr.values),
                         hour=T(df.depart_hour.values))
            else:
                t.update(cap=T(df.group_capacity.values), min_days=T(df.min_trip_days.values),
                         team=T(df.team_friendly.values), dur=T(df.duration_hr.values),
                         cat=T(df.category.values, torch.long))
            self.t[v] = t

    def __len__(self):
        return sum(len(d) for d in self.df.values())

    def season_now(self, v: str, idx: torch.Tensor, month: torch.Tensor) -> torch.Tensor:
        t = self.t[v]
        return t["sdi"][idx] * (1.0 + 0.3 * torch.cos(2 * math.pi * (month - t["peak"][idx]) / 12.0))

    def item_feats(self, v: str, idx: torch.Tensor, month: torch.Tensor) -> torch.Tensor:
        """Numeric item features [N, w_v] (month may be scalar tensor or [N])."""
        t = self.t[v]
        month = month.to(torch.float32).expand_as(idx.to(torch.float32)) if month.dim() == 0 else month.to(torch.float32)
        season = self.season_now(v, idx, month)
        if v == "hotel":
            cols = [t["price"][idx] / 200, t["star"][idx], t["rating"][idx], t["margin"][idx], t["occ"][idx],
                    t["preferred"][idx], t["min_days"][idx], season]
        elif v == "flight":
            cols = [t["price"][idx] / 1000, t["cabin"][idx], t["stops"][idx], t["dur"][idx], t["hour"][idx] / 24,
                    t["margin"][idx], t["preferred"][idx], season]
        else:
            cols = [t["price"][idx] / 100, t["dur"][idx], t["team"][idx], t["margin"][idx], t["preferred"][idx],
                    t["min_days"][idx]] + [(t["cat"][idx] == c).float() for c in range(6)] + [season]
        return torch.stack([c.float() for c in cols], 1)

    @staticmethod
    def feat_width(v: str) -> int:
        return {"hotel": 8, "flight": 8, "activity": 13}[v]
