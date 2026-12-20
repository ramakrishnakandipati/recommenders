"""GPU SASRec: causal self-attention over last L session events with content, action and time-delta embeddings."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoid(x: torch.Tensor, dim: int) -> torch.Tensor:
    """x [...]: float positions/time deltas -> [..., dim] sinusoidal encoding."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device) / half)
    ang = x.unsqueeze(-1).float() * freqs
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class Block(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d), nn.Dropout(p))
        self.drop = nn.Dropout(p)

    def forward(self, x, mask, kpm, need=False):
        h = self.ln1(x)
        a, w = self.attn(h, h, h, attn_mask=mask, key_padding_mask=kpm, need_weights=need, average_attn_weights=True)
        x = x + self.drop(a)
        return x + self.ff(self.ln2(x)), w


class SASRec(nn.Module):
    def __init__(self, item_content: np.ndarray, dim=64, heads=2, layers=2, max_len=20, dropout=0.1, n_actions=5):
        super().__init__()
        n_items, cd = item_content.shape  # content rows for item ids 1..n; id 0 = padding
        self.dim, self.L, self.n_items, self.heads = dim, max_len, n_items, heads
        content = torch.cat([torch.zeros(1, cd), torch.as_tensor(item_content, dtype=torch.float32)], 0)
        self.register_buffer("content", content)
        self.content_proj = nn.Linear(cd, dim)
        self.id_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.act_emb = nn.Embedding(n_actions, dim, padding_idx=0)
        self.time_proj = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(dim); self.drop = nn.Dropout(dropout)
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1), persistent=False)

    def item_table(self) -> torch.Tensor:
        """Output item embedding table [n+1, d] (shared with input)."""
        return self.content_proj(self.content) + self.id_emb.weight

    def encode(self, items, acts, dts, return_attn=False):
        """items/acts [B,L] (0 = left padding), dts [B,L] seconds since previous event -> hidden [B,L,d]."""
        B, L = items.shape
        pos = torch.arange(L, device=items.device).unsqueeze(0).expand(B, -1)
        x = self.item_table()[items] * math.sqrt(self.dim) + self.act_emb(acts)
        x = x + sinusoid(pos, self.dim) + self.time_proj(sinusoid(torch.log1p(dts.clamp_min(0)), self.dim))
        pad = items == 0
        x = self.drop(x) * (~pad).unsqueeze(-1)
        # causal + padding mask; the diagonal is always visible so padded query rows never become fully masked (no NaN)
        eye = torch.eye(L, dtype=torch.bool, device=items.device)
        blocked = self.causal[:L, :L].unsqueeze(0) | (pad.unsqueeze(1) & ~eye.unsqueeze(0))        # [B,L,L], True = blocked
        mask = blocked.repeat_interleave(self.heads, dim=0); kpm = None
        attns = []
        for blk in self.blocks:
            x, w = blk(x, mask, kpm, need=return_attn)
            if return_attn: attns.append(w)
            x = x * (~pad).unsqueeze(-1)
        x = self.ln(x)
        return (x, attns) if return_attn else x

    def user_vector(self, items, acts, dts, return_attn=False):
        out = self.encode(items, acts, dts, return_attn)
        if return_attn:
            h, a = out; return h[:, -1], a
        return out[:, -1]

    def forward(self, items, acts, dts, pos, neg):
        """Sampled BCE loss. pos [B,L] next items, neg [B,L,n_neg]."""
        h = self.encode(items, acts, dts)
        tab = self.item_table()
        pe, ne = tab[pos], tab[neg]
        ps = (h * pe).sum(-1); ns = (h.unsqueeze(2) * ne).sum(-1)
        m = (pos != 0).float()
        loss = -(F.logsigmoid(ps) * m).sum() / m.sum().clamp_min(1) - (F.logsigmoid(-ns).mean(-1) * m).sum() / m.sum().clamp_min(1)
        return loss

    @torch.no_grad()
    def score_all(self, u):
        """u [B,d] -> [B,n_items] scores for item ids 1..n."""
        return u @ self.item_table()[1:].t()
