"""Two-Tower retrieval model with a GRU + self-attention session encoder and LogQ InfoNCE."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.dataset import EventDataset, FeatureStore, make_loader, to_device
from src.utils.device import autocast, make_scaler
from src.utils.logger import JsonlLogger

log = logging.getLogger("omni.two_tower")


def _mlp(i: int, h: int, o: int, drop: float = 0.1) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(drop), nn.Linear(h, o))


class ItemTower(nn.Module):
    """Encodes catalog metadata, pricing/margin features and frozen multimodal embeddings."""

    def __init__(self, dims: Dict[str, int], cont_dim: int, mm_dim: int, cat_emb: int,
                 hidden: int, out_dim: int) -> None:
        super().__init__()
        self.cat = nn.Embedding(dims["n_cat"], cat_emb)
        self.sub = nn.Embedding(dims["n_sub"], cat_emb)
        self.brand = nn.Embedding(dims["n_brand"], cat_emb)
        self.mm_proj = nn.Linear(mm_dim, hidden // 2)
        self.mlp = _mlp(3 * cat_emb + cont_dim + hidden // 2, hidden, out_dim)

    def forward(self, cat: torch.Tensor, sub: torch.Tensor, brand: torch.Tensor,
                cont: torch.Tensor, mm: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized item embeddings ``[B, out_dim]`` (``mm`` is frozen input)."""
        x = torch.cat([self.cat(cat), self.sub(sub), self.brand(brand), cont,
                       F.silu(self.mm_proj(mm.detach()))], dim=-1)
        return F.normalize(self.mlp(x), dim=-1)


class SessionEncoder(nn.Module):
    """GRU followed by multi-head self-attention over the last K session items."""

    def __init__(self, dims: Dict[str, int], mm_dim: int, cat_emb: int, hidden: int, heads: int) -> None:
        super().__init__()
        self.cat = nn.Embedding(dims["n_cat"], cat_emb)
        self.brand = nn.Embedding(dims["n_brand"], cat_emb)
        self.inp = nn.Linear(2 * cat_emb + mm_dim + 1, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, cat: torch.Tensor, brand: torch.Tensor, mm: torch.Tensor,
                price: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``mask`` is True for real items. Returns ``[B, hidden]``."""
        m = mask.unsqueeze(-1).float()
        x = torch.cat([self.cat(cat), self.brand(brand), mm, price.unsqueeze(-1)], dim=-1)
        x = F.silu(self.inp(x)) * m
        h, _ = self.gru(x)
        kpm = ~mask
        kpm[:, -1] = False  # avoid all-masked rows (empty session)
        a, _ = self.attn(h, h, h, key_padding_mask=kpm, need_weights=False)
        h = self.norm(h + a) * m
        denom = m.sum(1).clamp(min=1.0)
        return torch.cat([h.sum(1) / denom], dim=-1) * (m.sum(1) > 0).float()


class UserTower(nn.Module):
    """Fuses long-term affinity, context and the real-time session into a normalized vector."""

    def __init__(self, dims: Dict[str, int], cont_dim: int, cfg: Dict[str, Any]) -> None:
        super().__init__()
        h, ce = cfg["hidden_dim"], cfg["cat_emb_dim"]
        self.seg = nn.Embedding(4, 16)
        self.local = nn.Embedding(2, 8)
        self.dev = nn.Embedding(3, 8)
        self.tod = nn.Embedding(4, 8)
        self.chan = nn.Embedding(3, 8)
        self.session = SessionEncoder(dims, dims["mm_dim"], ce, h, cfg["n_heads"])
        self.mlp = _mlp(cont_dim + 16 + 8 * 4 + h, h * 2, cfg["emb_dim"])

    def forward(self, cont: torch.Tensor, seg: torch.Tensor, local: torch.Tensor, dev: torch.Tensor,
                tod: torch.Tensor, chan: torch.Tensor, s_cat: torch.Tensor, s_brand: torch.Tensor,
                s_mm: torch.Tensor, s_price: torch.Tensor, s_mask: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized user/session embeddings ``[B, emb_dim]``."""
        sess = self.session(s_cat, s_brand, s_mm, s_price, s_mask)
        x = torch.cat([cont, self.seg(seg), self.local(local), self.dev(dev), self.tod(tod),
                       self.chan(chan), sess], dim=-1)
        return F.normalize(self.mlp(x), dim=-1)


class TwoTower(nn.Module):
    """User tower + item tower sharing an embedding space."""

    def __init__(self, dims: Dict[str, int], user_cont_dim: int, item_cont_dim: int,
                 cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        self.user_tower = UserTower(dims, user_cont_dim, cfg)
        self.item_tower = ItemTower(dims, item_cont_dim, dims["mm_dim"], cfg["cat_emb_dim"],
                                    cfg["hidden_dim"], cfg["emb_dim"])

    def encode_items(self, fs: FeatureStore, idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Embed items by index (default: whole catalog)."""
        if idx is None:
            return self.item_tower(fs.item_cat, fs.item_sub, fs.item_brand, fs.item_cont, fs.item_mm)
        return self.item_tower(fs.item_cat[idx], fs.item_sub[idx], fs.item_brand[idx],
                               fs.item_cont[idx], fs.item_mm[idx])

    def encode_users(self, fs: FeatureStore, user: torch.Tensor, hist: torch.Tensor, dev: torch.Tensor,
                     tod: torch.Tensor, chan: torch.Tensor) -> torch.Tensor:
        """Embed (user, session history, context) tuples. ``hist`` holds item_id+1 with 0 = pad."""
        mask = hist > 0
        hi = (hist - 1).clamp(min=0)
        return self.user_tower(fs.user_cont[user], fs.user_seg[user], fs.user_local[user], dev, tod, chan,
                               fs.item_cat[hi], fs.item_brand[hi], fs.item_mm[hi],
                               fs.item_cont[hi][..., 0], mask)


def logq_infonce(u: torch.Tensor, v: torch.Tensor, item_ids: torch.Tensor, log_q: torch.Tensor,
                 temperature: float) -> torch.Tensor:
    """In-batch InfoNCE with LogQ correction: ``logits_ij = u_i.v_j / tau - log Q(j)``.

    Other in-batch rows holding the same item as the positive are masked out.
    """
    logits = (u.float() @ v.float().T) / temperature - log_q[item_ids].unsqueeze(0)
    same = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    eye = torch.eye(len(u), dtype=torch.bool, device=u.device)
    logits = logits.masked_fill(same & ~eye, float("-inf"))
    return F.cross_entropy(logits, torch.arange(len(u), device=u.device))


@torch.no_grad()
def recall_at_k(model: TwoTower, fs: FeatureStore, ds: EventDataset, k: int, device: torch.device,
                bs: int = 4096) -> float:
    """Full-catalog Recall@k of the clicked item for ``ds`` rows."""
    model.eval()
    v = model.encode_items(fs)
    hits, n = 0, 0
    for b in make_loader(ds, bs, False):
        b = to_device(b, device)
        u = model.encode_users(fs, b["user"], b["hist"], b["dev"], b["tod"], b["chan"])
        top = (u @ v.T).topk(k, dim=1).indices
        hits += (top == b["item"].unsqueeze(1)).any(1).sum().item()
        n += len(u)
    return hits / max(n, 1)


def train_two_tower(model: TwoTower, fs: FeatureStore, data: Dict[str, Any], log_q: torch.Tensor,
                    device: torch.device, ckpt: Path, history_csv: Path, audit: JsonlLogger,
                    cfg: Dict[str, Any]) -> pd.DataFrame:
    """Train with AMP, validate each epoch, keep the best-Recall@50 checkpoint."""
    tr = EventDataset(data, 0, positives_only=True)
    va = EventDataset(data, 1, positives_only=True)
    log_q = log_q.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = make_scaler(device)
    rows: List[Dict[str, float]] = []
    best, bad = -1.0, 0
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for b in make_loader(tr, cfg["batch_size"], True, drop_last=True):
            b = to_device(b, device)
            with autocast(device):
                u = model.encode_users(fs, b["user"], b["hist"], b["dev"], b["tod"], b["chan"])
                v = model.encode_items(fs, b["item"])
                loss = logq_infonce(u, v, b["item"], log_q, cfg["temperature"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            vl, vn = 0.0, 0
            for b in make_loader(va, cfg["batch_size"], False, drop_last=True):
                b = to_device(b, device)
                u = model.encode_users(fs, b["user"], b["hist"], b["dev"], b["tod"], b["chan"])
                v = model.encode_items(fs, b["item"])
                vl += logq_infonce(u, v, b["item"], log_q, cfg["temperature"]).item()
                vn += 1
        r50 = recall_at_k(model, fs, va, 50, device)
        rec = dict(epoch=ep, train_loss=tot / max(nb, 1), val_loss=vl / max(vn, 1), val_recall50=r50,
                   lr=sched.get_last_lr()[0], seconds=time.time() - t0)
        rows.append(rec)
        audit.write({"stage": "two_tower", **rec})
        log.info("TT ep %02d train %.4f val %.4f R@50 %.4f (%.1fs)", ep, rec["train_loss"],
                 rec["val_loss"], r50, rec["seconds"])
        if r50 > best:
            best, bad = r50, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= cfg["patience"]:
                log.info("Early stopping at epoch %d", ep)
                break
    model.load_state_dict(torch.load(ckpt, map_location=device))
    df = pd.DataFrame(rows)
    df.to_csv(history_csv, index=False)
    return df
