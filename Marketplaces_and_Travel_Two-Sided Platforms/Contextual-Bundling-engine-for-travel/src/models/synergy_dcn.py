"""Stage 2: Cross-vertical synergy scoring with a Deep & Cross Network v2 (PyTorch, CUDA AMP) + opaque pricing."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_
from sklearn.metrics import roc_auc_score

from config.settings import DISC_MAX, DISC_MIN, MARGIN_FLOOR, get_settings, resolve_device
from src.data.catalog import Catalog
from src.data.pricing_rules import bundle_totals, margin_after_discount, max_discount


# ------------------------------------------------------------------------------------ features
def bundle_features(cat: Catalog, ctx: torch.Tensor, qvec: torch.Tensor, h, f, a, month, duration, party, remaining,
                    discount) -> torch.Tensor:
    """Concatenate context, per-vertical item features, cross-vertical cosines and bundle economics."""
    T = cat.t
    fh, ff, fa = cat.item_feats("hotel", h, month), cat.item_feats("flight", f, month), cat.item_feats("activity", a, month)
    vh, vf, va = T["hotel"]["vec"][h], T["flight"]["vec"][f], T["activity"]["vec"][a]
    cos = torch.stack([(vh * vf).sum(1), (vh * va).sum(1), (vf * va).sum(1),
                       (vh * qvec).sum(1), (vf * qvec).sum(1), (va * qvec).sum(1)], 1)
    retail, supplier = bundle_totals(T["hotel"]["price"][h], T["hotel"]["net"][h], T["hotel"]["occ"][h],
                                     T["flight"]["price"][f], T["flight"]["net"][f],
                                     T["activity"]["price"][a], T["activity"]["net"][a], duration, party)
    econ = torch.stack([discount, 1.0 - supplier / retail, retail / (remaining + 1.0), retail / 1e4,
                        retail / party / 1e3], 1)
    return torch.cat([ctx, fh, ff, fa, cos, econ], 1).float()


# ------------------------------------------------------------------------------------ DCNv2
class CrossLayerV2(nn.Module):
    """x_{l+1} = x_0 * (W x_l + b) + x_l   (optionally low-rank W = U V)."""

    def __init__(self, dim: int, rank: Optional[int] = None):
        super().__init__()
        if rank:
            self.proj = nn.Sequential(nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim))
        else:
            self.proj = nn.Linear(dim, dim)

    def forward(self, x0, x):
        return x0 * self.proj(x) + x


class DCNv2(nn.Module):
    """Parallel DCN-v2: cross tower + deep tower -> two heads (P(book), net margin %)."""

    def __init__(self, in_dim: int, n_cross: int = 3, rank: Optional[int] = 48, deep=(256, 128, 64), dropout: float = 0.1):
        super().__init__()
        self.cross = nn.ModuleList([CrossLayerV2(in_dim, rank) for _ in range(n_cross)])
        layers, d = [], in_dim
        for h in deep:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.deep = nn.Sequential(*layers)
        out = in_dim + deep[-1]
        self.head_book = nn.Linear(out, 1)
        self.head_margin = nn.Sequential(nn.Linear(out, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        # Deep tower runs under AMP (fp16); the multiplicative cross tower and heads stay fp32 to avoid overflow.
        deep = self.deep(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x32 = x.float()
            xc = x32
            for layer in self.cross:
                xc = layer(x32, xc)
            z = torch.cat([xc, deep.float()], 1)
            return self.head_book(z).squeeze(1), torch.sigmoid(self.head_margin(z).squeeze(1)) * 0.6


class SynergyScorer:
    """Trainable wrapper: standardisation + DCNv2 + AMP training + batched inference."""

    def __init__(self, in_dim: int, device: Optional[str] = None):
        self.device = device or resolve_device()
        self.in_dim = in_dim
        self.net = DCNv2(in_dim).to(self.device)
        self.mean = torch.zeros(in_dim, device=self.device)
        self.std = torch.ones(in_dim, device=self.device)
        self.amp = self.device == "cuda"

    def _prep(self, X):
        return (X.to(self.device) - self.mean) / self.std

    def fit(self, X: torch.Tensor, y: torch.Tensor, margin: torch.Tensor, epochs: int = 12, bs: int = 2048,
            lr: float = 2e-3, seed: int = 0) -> Dict[str, float]:
        torch.manual_seed(seed)
        n = X.shape[0]
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        nv = int(0.2 * n)
        va, tr = perm[:nv], perm[nv:]
        X, y, margin = X.to(self.device), y.float().to(self.device), margin.float().to(self.device)
        self.mean, self.std = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xs = (X - self.mean) / self.std
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(tr) + bs - 1) // bs))
        scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        hist = []
        for ep in range(epochs):
            self.net.train()
            order = tr[torch.randperm(len(tr))]
            tot = 0.0
            for i in range(0, len(order), bs):
                b = order[i:i + bs].to(self.device)
                with torch.autocast(device_type="cuda" if self.amp else "cpu", dtype=torch.float16, enabled=self.amp):
                    logit, mp = self.net(Xs[b])
                loss_b = F_.binary_cross_entropy_with_logits(logit.float(), y[b])
                booked = y[b] > 0
                loss_m = F_.mse_loss(mp.float()[booked], margin[b][booked]) if bool(booked.any()) else 0.0
                loss = loss_b + 50.0 * loss_m
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += float(loss) * len(b)
            hist.append(tot / len(order))
        p, mp = self.predict_scaled(Xs[va.to(self.device)])
        yv = y[va.to(self.device)].cpu().numpy()
        bk = yv > 0
        auc = float(roc_auc_score(yv, p.cpu().numpy()))
        mae = float((mp.cpu().numpy()[bk] - margin[va.to(self.device)].cpu().numpy()[bk]).__abs__().mean())
        ll = float(F_.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), torch.as_tensor(yv, device=self.device).float()))
        return {"val_auc": auc, "val_logloss": ll, "val_margin_mae": mae, "train_loss_last": hist[-1],
                "train_loss_first": hist[0], "amp": self.amp, "device": self.device}

    @torch.no_grad()
    def predict_scaled(self, Xs: torch.Tensor, bs: int = 8192) -> Tuple[torch.Tensor, torch.Tensor]:
        self.net.eval()
        ps, ms = [], []
        for i in range(0, Xs.shape[0], bs):
            with torch.autocast(device_type="cuda" if self.amp else "cpu", dtype=torch.float16, enabled=self.amp):
                logit, mp = self.net(Xs[i:i + bs])
            ps.append(torch.sigmoid(logit.float()))
            ms.append(mp.float())
        return torch.cat(ps), torch.cat(ms)

    def predict(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.predict_scaled(self._prep(X))

    def save(self, path: Path) -> None:
        torch.save({"state": self.net.state_dict(), "mean": self.mean.cpu(), "std": self.std.cpu(), "in_dim": self.in_dim}, path)

    @classmethod
    def load(cls, path: Path, device: Optional[str] = None) -> "SynergyScorer":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sc = cls(ck["in_dim"], device)
        sc.net.load_state_dict(ck["state"])
        sc.mean, sc.std = ck["mean"].to(sc.device), ck["std"].to(sc.device)
        return sc


# ------------------------------------------------------------------------------------ opaque pricing
def dynamic_discount(base: float, pcvr: torch.Tensor) -> torch.Tensor:
    """Dynamic 8-15% discount: bigger incentive when the bundle's attach probability is low."""
    if base <= 0:
        return torch.zeros_like(pcvr)
    return (base + 0.04 * (0.25 - pcvr).clamp(-1, 1)).clamp(DISC_MIN, DISC_MAX)


def opaque_pricing(retail: torch.Tensor, supplier: torch.Tensor, target_discount: torch.Tensor,
                   floor: float = MARGIN_FLOOR) -> Dict[str, torch.Tensor]:
    """Hide the discount inside one package total. Never breaches the net-margin floor.

    * discount is clamped by the floor-implied cap  d_cap = 1 - supplier / ((1-floor) * retail)
    * if the cap leaves less than the minimum 8%, no discount is applied (retail parity bundle)
    """
    cap = max_discount(retail, supplier, floor)
    d = torch.minimum(torch.minimum(target_discount, torch.full_like(cap, DISC_MAX)), cap)
    applied = (target_discount > 0) & (d >= DISC_MIN)
    d = torch.where(applied, d, torch.zeros_like(d))
    package = retail * (1.0 - d)
    margin_usd = package - supplier
    return {"discount": d, "applied": applied, "package_total": package, "net_margin_usd": margin_usd,
            "net_margin_pct": margin_usd / package, "savings_usd": retail - package, "discount_cap": cap}
