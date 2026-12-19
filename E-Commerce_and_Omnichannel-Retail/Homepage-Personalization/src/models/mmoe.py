"""Multi-gate Mixture-of-Experts ranker predicting pCTR, pATC, pCVR, pReturn, pRetention_7d."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.data.dataset import FeatureStore
from src.utils.device import autocast, make_scaler
from src.utils.logger import JsonlLogger

log = logging.getLogger("omni.mmoe")
TASKS = ["pCTR", "pATC", "pCVR", "pReturn", "pRetention"]
CROSS_DIM = 11


def cross_features(fs: FeatureStore, user: torch.Tensor, item: torch.Tensor,
                   hist: torch.Tensor) -> torch.Tensor:
    """Hand-crafted user-item-session cross features ``[B, CROSS_DIM]``."""
    nC = fs.dims["n_cat"]
    mask = (hist > 0).float()
    hcat = fs.item_cat[(hist - 1).clamp(min=0)]
    same = (hcat == fs.item_cat[item].unsqueeze(1)).float() * mask
    same_frac = same.sum(1) / mask.sum(1).clamp(min=1.0)
    last_same = same[:, -1]
    aff = fs.user_aff[user, fs.item_cat[item]] * nC
    tier = (fs.user_tier[user] - fs.item_tier[item]).abs().float() / 2.0
    stock_local = (fs.store_stock[fs.user_store[user], item] > 0).float()
    online = fs.user_cont[user][:, -3]
    hlen = mask.sum(1) / hist.shape[1]
    return torch.cat([same_frac[:, None], last_same[:, None], aff[:, None], tier[:, None],
                      fs.item_cont[item], stock_local[:, None], online[:, None], hlen[:, None]], dim=1)


def rank_inputs(u: torch.Tensor, v: torch.Tensor, cross: torch.Tensor) -> torch.Tensor:
    """Concatenate user emb, item emb, their cosine and cross features."""
    cos = (u * v).sum(-1, keepdim=True)
    return torch.cat([u, v, cos, cross], dim=-1)


class MMoE(nn.Module):
    """E shared experts, T softmax gates, T task towers."""

    def __init__(self, in_dim: int, cfg: Dict[str, Any]) -> None:
        super().__init__()
        E, T, D = cfg["n_experts"], cfg["n_tasks"], cfg["expert_dim"]
        self.n_experts, self.n_tasks = E, T
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(in_dim, D), nn.LayerNorm(D), nn.SiLU(),
                                                    nn.Dropout(cfg["dropout"])) for _ in range(E)])
        self.gates = nn.ModuleList([nn.Linear(in_dim, E) for _ in range(T)])
        self.towers = nn.ModuleList([nn.Sequential(nn.Linear(D, cfg["tower_dim"]), nn.SiLU(),
                                                   nn.Linear(cfg["tower_dim"], 1)) for _ in range(T)])

    def forward(self, x: torch.Tensor, return_gates: bool = False):
        """Return task logits ``[B, T]`` (and gate weights ``[B, T, E]`` if requested)."""
        ex = torch.stack([e(x) for e in self.experts], dim=1)  # [B,E,D]
        gw = torch.stack([F.softmax(g(x), dim=-1) for g in self.gates], dim=1)  # [B,T,E]
        mixed = torch.einsum("bte,bed->btd", gw, ex)
        logits = torch.cat([self.towers[t](mixed[:, t]) for t in range(self.n_tasks)], dim=1)
        return (logits, gw) if return_gates else logits


def masked_bce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
               w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-task masked BCE. Returns (weighted total, per-task losses)."""
    per = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
    task = (per * mask).sum(0) / mask.sum(0).clamp(min=1.0)
    return (task * w).sum(), task.detach()


def task_targets(labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Labels ``[N,5]`` = click, atc, purchase, return, repeat7; pReturn trains on purchases only."""
    mask = torch.ones_like(labels)
    mask[:, 3] = labels[:, 2]
    return labels, mask


def eval_auc(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> List[float]:
    """Per-task ROC-AUC on masked rows."""
    lg, yy, mm = logits.float().cpu().numpy(), y.cpu().numpy(), mask.cpu().numpy() > 0
    out = []
    for t in range(lg.shape[1]):
        yt, st = yy[mm[:, t], t], lg[mm[:, t], t]
        out.append(float(roc_auc_score(yt, st)) if 0 < yt.sum() < len(yt) else float("nan"))
    return out


def train_mmoe(model: MMoE, X: Dict[str, torch.Tensor], Y: Dict[str, torch.Tensor],
               device: torch.device, ckpt: Path, history_csv: Path, audit: JsonlLogger,
               cfg: Dict[str, Any]) -> pd.DataFrame:
    """Train on precomputed features. ``X``/``Y`` have 'train' and 'val' entries (on device)."""
    w = torch.tensor(cfg["task_weights"], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = make_scaler(device)
    yt, mt = task_targets(Y["train"])
    yv, mv = task_targets(Y["val"])
    n = len(X["train"])
    rows, best = [], -1.0
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=device)
        tot, per_sum, nb = 0.0, torch.zeros(len(TASKS), device=device), 0
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            with autocast(device):
                lg = model(X["train"][idx])
            loss, per = masked_bce(lg, yt[idx], mt[idx], w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            per_sum += per
            nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = torch.cat([model(X["val"][i:i + 8192]) for i in range(0, len(X["val"]), 8192)])
            vloss, vper = masked_bce(vl, yv, mv, w)
        aucs = eval_auc(vl, yv, mv)
        rec: Dict[str, float] = dict(epoch=ep, train_loss=tot / nb, val_loss=vloss.item(),
                                     mean_val_auc=float(np.nanmean(aucs)), seconds=time.time() - t0)
        for k, name in enumerate(TASKS):
            rec[f"train_bce_{name}"] = (per_sum[k] / nb).item()
            rec[f"val_bce_{name}"] = vper[k].item()
            rec[f"val_auc_{name}"] = aucs[k]
        rows.append(rec)
        audit.write({"stage": "mmoe", **rec})
        log.info("MMoE ep %02d loss %.4f val %.4f AUC %s", ep, rec["train_loss"], rec["val_loss"],
                 " ".join(f"{a:.3f}" for a in aucs))
        if rec["mean_val_auc"] > best:
            best = rec["mean_val_auc"]
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    df = pd.DataFrame(rows)
    df.to_csv(history_csv, index=False)
    return df


@torch.no_grad()
def build_rank_matrix(tt: Any, fs: FeatureStore, ds: Any, device: torch.device,
                      bs: int = 8192) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute MMoE inputs ``X`` ([N, in_dim]), labels ``Y`` ([N,5]) and user ids for an EventDataset."""
    from src.data.dataset import make_loader, to_device  # local import avoids a cycle at module load

    tt.eval()
    v_all = tt.encode_items(fs)
    xs, ys, us = [], [], []
    for b in make_loader(ds, bs, False):
        b = to_device(b, device)
        u = tt.encode_users(fs, b["user"], b["hist"], b["dev"], b["tod"], b["chan"])
        xs.append(rank_inputs(u, v_all[b["item"]], cross_features(fs, b["user"], b["item"], b["hist"])))
        ys.append(b["labels"])
        us.append(b["user"])
    return torch.cat(xs), torch.cat(ys), torch.cat(us)
