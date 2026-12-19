"""SASRec: causal self-attentive sequential recommender trained with AMP and sampled softmax."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import SASRecDataset
from src.utils.device import autocast, get_logger, make_scaler

log = get_logger("sasrec")


class SASRec(nn.Module):
    """Transformer encoder with learnable positions and a causal mask (right-padded sequences, token 0 = pad)."""

    def __init__(self, n_items: int, d: int = 64, n_layers: int = 2, n_heads: int = 2,
                 max_len: int = 10, dropout: float = 0.2) -> None:
        super().__init__()
        self.n_items, self.d, self.max_len = n_items, d, max_len
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1), persistent=False)
        nn.init.normal_(self.item_emb.weight, std=0.05)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """Hidden states ``(B, L, d)`` for token ids ``(B, L)``; position t only sees tokens <= t."""
        L = seq.size(1)
        x = self.item_emb(seq) * math.sqrt(self.d) + self.pos_emb(torch.arange(L, device=seq.device))[None]
        x = self.drop(x)
        return self.encoder(x, mask=self.causal[:L, :L])

    def user_repr(self, seq: torch.Tensor) -> torch.Tensor:
        """Hidden state at the last real (non-pad) position: ``(B, d)``."""
        h = self.forward(seq)
        last = (seq > 0).sum(1).clamp(min=1) - 1
        return h[torch.arange(seq.size(0), device=seq.device), last]


def sampled_softmax_loss(h: torch.Tensor, y: torch.Tensor, emb: torch.Tensor, n_neg: int) -> torch.Tensor:
    """Cross-entropy of the positive vs ``n_neg`` shared uniform negatives (full softmax when ``n_neg <= 0``)."""
    mask = y > 0
    hv, tv = h[mask].float(), y[mask]
    if n_neg <= 0:
        return F.cross_entropy(hv @ emb[1:].float().T, tv - 1)
    neg = torch.randint(1, emb.size(0), (n_neg,), device=h.device)
    pos_logit = (hv * emb[tv].float()).sum(-1, keepdim=True)
    neg_logit = hv @ emb[neg].float().T
    neg_logit = neg_logit.masked_fill(neg[None, :] == tv[:, None], float("-inf"))
    return F.cross_entropy(torch.cat([pos_logit, neg_logit], 1), torch.zeros_like(tv))


@torch.no_grad()
def evaluate_hitrate(model: SASRec, baskets: list[list[int]], device: torch.device, k: int = 10) -> float:
    """Leave-last-out HitRate@K over baskets (prefix items excluded from ranking)."""
    model.eval()
    hits, n = 0, 0
    for b in baskets:
        if len(b) < 2:
            continue
        seq = torch.tensor([[i + 1 for i in b[:-1]][-model.max_len:]], device=device)
        u = model.user_repr(seq)[0]
        sc = model.item_emb.weight[1:] @ u
        sc[torch.tensor(b[:-1], device=device)] = -1e9
        hits += int(b[-1] in sc.topk(k).indices.tolist())
        n += 1
    return hits / max(n, 1)


def train_sasrec(train_baskets: list[list[int]], val_baskets: list[list[int]], n_items: int, cfg: dict[str, Any],
                 device: torch.device, ckpt: Path, history_path: Path) -> SASRec:
    """Train with AMP + GradScaler, early stopping on val HitRate@10; saves the best checkpoint and loss curve."""
    c = cfg["sasrec"]
    model = SASRec(n_items, c["embed_dim"], c["n_layers"], c["n_heads"], c["max_len"], c["dropout"]).to(device)
    ds = SASRecDataset(train_baskets, c["max_len"])
    dl = DataLoader(ds, batch_size=c["batch_size"], shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=1e-4)
    scaler = make_scaler(device)
    hist: dict[str, list[float]] = {"loss": [], "val_hr10": []}
    best, bad = -1.0, 0
    t0 = time.time()
    for ep in range(c["epochs"]):
        model.train()
        tot, nb = 0.0, 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with autocast(device):
                h = model(x)
            loss = sampled_softmax_loss(h, y, model.item_emb.weight, c["n_negatives"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item(); nb += 1
        hr = evaluate_hitrate(model, val_baskets, device)
        hist["loss"].append(tot / nb); hist["val_hr10"].append(hr)
        log.info("epoch %02d loss %.4f val HR@10 %.4f", ep + 1, tot / nb, hr)
        if hr > best:
            best, bad = hr, 0
            torch.save({"state": model.state_dict(), "n_items": n_items, "cfg": c}, ckpt)
        else:
            bad += 1
            if bad >= c["patience"]:
                log.info("early stop at epoch %d", ep + 1)
                break
    hist["best_val_hr10"] = [best]; hist["train_seconds"] = [time.time() - t0]
    history_path.write_text(json.dumps(hist))
    return load_sasrec(ckpt, device)


def load_sasrec(path: Path, device: torch.device) -> SASRec:
    """Load a checkpoint written by :func:`train_sasrec` in eval mode."""
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["cfg"]
    m = SASRec(ck["n_items"], c["embed_dim"], c["n_layers"], c["n_heads"], c["max_len"], c["dropout"]).to(device)
    m.load_state_dict(ck["state"])
    return m.eval()


@torch.no_grad()
def encode_carts(model: SASRec, carts: list[list[int]], device: torch.device, batch: int = 512) -> np.ndarray:
    """L2-normalised user vectors for many carts (item-id lists, order preserved)."""
    out = []
    for s in range(0, len(carts), batch):
        chunk = carts[s:s + batch]
        seq = np.zeros((len(chunk), model.max_len), np.int64)
        for r, c in enumerate(chunk):
            t = [i + 1 for i in c][-model.max_len:]
            seq[r, :len(t)] = t
        u = model.user_repr(torch.from_numpy(seq).to(device))
        out.append(F.normalize(u.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.d), np.float32)


@torch.no_grad()
def item_embeddings(model: SASRec) -> np.ndarray:
    """L2-normalised item embedding table ``(N, d)`` (pad row dropped)."""
    return F.normalize(model.item_emb.weight[1:].float(), dim=-1).cpu().numpy()
