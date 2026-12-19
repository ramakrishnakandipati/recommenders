"""Content-aligned Two-Tower model.

The item tower is content-only (no item_id embedding), so warm SKUs and brand-new zero-click
SKUs go through exactly the same projection geometry. Cold-start robustness is trained with
*modality dropout* (the content analogue of ID-dropout): whole modalities are randomly
dropped per sample so the fused vector never depends on a single input channel.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import settings

MODALITIES = ("visual", "text", "tabular")


def _proj(d_in: int, d_out: int, p: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(p))


class GatedResidualFusion(nn.Module):
    """Per-modality sigmoid gates (conditioned on all modalities) + residual MLP."""

    def __init__(self, hidden: int, n_mod: int, p: float) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden * n_mod, hidden * n_mod)
        self.n_mod, self.hidden = n_mod, hidden
        self.norm = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Dropout(p), nn.Linear(hidden * 2, hidden))

    def forward(self, parts: Sequence[torch.Tensor]) -> torch.Tensor:
        cat = torch.cat(parts, dim=-1)
        g = torch.sigmoid(self.gate(cat)).view(-1, self.n_mod, self.hidden)
        stacked = torch.stack(parts, dim=1)                    # (B, M, H)
        fused = (g * stacked).sum(1) / self.n_mod * 2.0        # gated mix
        return fused + self.mlp(self.norm(fused))              # residual refinement


class ItemTower(nn.Module):
    """visual_emb + text_emb + tabular_feats -> 128-d L2-normalised vector."""

    def __init__(self, visual_dim: int = settings.VISUAL_DIM, text_dim: int = settings.TEXT_DIM,
                 tab_dim: int = 12, hidden: int = 256, out_dim: int = settings.EMBED_DIM,
                 dropout: float = 0.2, modality_dropout: float = 0.15,
                 modalities: Sequence[str] = MODALITIES) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        dims = {"visual": visual_dim, "text": text_dim, "tabular": tab_dim}
        self.proj = nn.ModuleDict({m: _proj(dims[m], hidden, dropout) for m in self.modalities})
        self.fusion = GatedResidualFusion(hidden, len(self.modalities), dropout)
        self.head = nn.Linear(hidden, out_dim)
        self.modality_dropout = modality_dropout
        self.out_dim = out_dim

    def forward(self, visual: torch.Tensor, text: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        inputs: Dict[str, torch.Tensor] = {"visual": visual, "text": text, "tabular": tabular}
        parts = []
        for m in self.modalities:
            h = self.proj[m](inputs[m])
            if self.training and self.modality_dropout > 0 and len(self.modalities) > 1:
                keep = (torch.rand(h.shape[0], 1, device=h.device) > self.modality_dropout).to(h.dtype)
                h = h * keep
            parts.append(h)
        z = self.fusion(parts) if len(parts) > 1 else parts[0]
        return F.normalize(self.head(z).float(), dim=-1)


class UserTower(nn.Module):
    """Profile features + attention-pooled embeddings of last-N purchased items."""

    def __init__(self, user_dim: int, item_dim: int = settings.EMBED_DIM, hidden: int = 256,
                 out_dim: int = settings.EMBED_DIM, dropout: float = 0.2) -> None:
        super().__init__()
        self.profile = _proj(user_dim, hidden, dropout)
        self.q = nn.Linear(hidden, item_dim)
        self.hist_proj = nn.Linear(item_dim, hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, out_dim))
        self.scale = 1.0 / math.sqrt(item_dim)

    def forward(self, user_feats: torch.Tensor, hist_emb: torch.Tensor, hist_mask: torch.Tensor) -> torch.Tensor:
        """hist_emb (B,N,D) item-tower vectors; hist_mask (B,N) True where a real item."""
        p = self.profile(user_feats)
        att = torch.einsum("bd,bnd->bn", self.q(p).float(), hist_emb.float()) * self.scale
        att = att.masked_fill(~hist_mask, -1e4)
        w = torch.softmax(att, dim=-1) * hist_mask.float()          # all-masked rows -> zeros
        pooled = self.hist_proj(torch.einsum("bn,bnd->bd", w.to(hist_emb.dtype), hist_emb))
        return F.normalize(self.mlp(torch.cat([p, pooled], dim=-1)).float(), dim=-1)


class TwoTower(nn.Module):
    """Container with a learnable InfoNCE temperature."""

    def __init__(self, user_dim: int, tab_dim: int = 12, hidden: int = 256, dropout: float = 0.2,
                 modality_dropout: float = 0.15, modalities: Sequence[str] = MODALITIES) -> None:
        super().__init__()
        self.item_tower = ItemTower(tab_dim=tab_dim, hidden=hidden, dropout=dropout,
                                    modality_dropout=modality_dropout, modalities=modalities)
        self.user_tower = UserTower(user_dim, hidden=hidden, dropout=dropout)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.config = {"user_dim": user_dim, "tab_dim": tab_dim, "hidden": hidden, "dropout": dropout,
                       "modality_dropout": modality_dropout, "modalities": list(modalities)}

    def encode_items(self, visual: torch.Tensor, text: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        return self.item_tower(visual, text, tabular)

    def encode_users(self, user_feats: torch.Tensor, hist_idx: torch.Tensor, item_matrix: torch.Tensor) -> torch.Tensor:
        """hist_idx (B,N) row indices into item_matrix (-1 = padding)."""
        mask = hist_idx >= 0
        hist = item_matrix[hist_idx.clamp(min=0)]
        return self.user_tower(user_feats, hist, mask)

    @staticmethod
    def symmetric_infonce(u: torch.Tensor, v_pos: torch.Tensor, v_hard: torch.Tensor, pos_ids: torch.Tensor,
                          hard_ids: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
        """u (B,D); v_pos (B,D) positives (in-batch negatives); v_hard (B,K,D) category-matched negatives.

        user->item: softmax over [in-batch positives ; own hard negatives];
        item->user: softmax over users of the batch. Duplicate-item false negatives are masked.
        """
        scale = logit_scale.exp().clamp(max=100.0)
        B = u.shape[0]
        in_batch = u @ v_pos.T * scale                                        # (B,B)
        dup = pos_ids[:, None] == pos_ids[None, :]
        in_batch = in_batch.masked_fill(dup & ~torch.eye(B, dtype=torch.bool, device=u.device), -1e4)
        hard = torch.einsum("bd,bkd->bk", u, v_hard) * scale                  # (B,K)
        hard = hard.masked_fill(hard_ids == pos_ids[:, None], -1e4)
        logits_u = torch.cat([in_batch, hard], dim=1)
        target = torch.arange(B, device=u.device)
        loss_u = F.cross_entropy(logits_u, target)
        loss_i = F.cross_entropy(in_batch.T.masked_fill(dup & ~torch.eye(B, dtype=torch.bool, device=u.device), -1e4), target)
        return 0.5 * (loss_u + loss_i)
