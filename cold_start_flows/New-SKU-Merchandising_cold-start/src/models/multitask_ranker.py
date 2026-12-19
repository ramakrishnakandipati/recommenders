"""MMoE multi-task ranker (pCTR, pCVR) and the UCB exploration scorer.

ESMM-style factorisation: pCTR is trained on all impressions; the conditional pCVR tower is
trained through pCTCVR = pCTR * pCVR against the purchase label, so pCVR is unbiased on
clicked traffic. Input features are content/user only (no item popularity counters) so cold SKUs
are scored with the same function as warm ones; exploration is handled by the UCB term.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from config import settings


class MMoERanker(nn.Module):
    def __init__(self, in_dim: int, n_experts: int = 4, expert_dim: int = 128, tower_dim: int = 64,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, expert_dim), nn.LayerNorm(expert_dim), nn.GELU(), nn.Dropout(dropout))
            for _ in range(n_experts)])
        self.gates = nn.ModuleList([nn.Linear(in_dim, n_experts) for _ in range(2)])  # ctr, cvr
        self.towers = nn.ModuleList([
            nn.Sequential(nn.Linear(expert_dim, tower_dim), nn.GELU(), nn.Linear(tower_dim, 1)) for _ in range(2)])
        self.config = {"in_dim": in_dim, "n_experts": n_experts, "expert_dim": expert_dim, "tower_dim": tower_dim}

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns logits (ctr_logit, cvr_logit), each (B,)."""
        ex = torch.stack([e(x) for e in self.experts], dim=1)             # (B,E,D)
        outs = []
        for gate, tower in zip(self.gates, self.towers):
            w = torch.softmax(gate(x), dim=-1).unsqueeze(-1)              # (B,E,1)
            outs.append(tower((w * ex).sum(1)).squeeze(-1))
        return outs[0], outs[1]

    @staticmethod
    def build_input(u: torch.Tensor, v: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        return torch.cat([u, v, u * v, (u * v).sum(-1, keepdim=True), tab], dim=-1)

    @staticmethod
    def input_dim(embed_dim: int = settings.EMBED_DIM, tab_dim: int = 12) -> int:
        return embed_dim * 3 + 1 + tab_dim

    @torch.no_grad()
    def predict(self, u: torch.Tensor, v: torch.Tensor, tab: torch.Tensor) -> Dict[str, torch.Tensor]:
        ctr, cvr = self(self.build_input(u, v, tab))
        pctr, pcvr = torch.sigmoid(ctr.float()), torch.sigmoid(cvr.float())
        return {"pctr": pctr, "pcvr": pcvr, "p_buy": pctr * pcvr}


def esmm_loss(ctr_logit: torch.Tensor, cvr_logit: torch.Tensor, click: torch.Tensor,
              purchase: torch.Tensor) -> torch.Tensor:
    """BCE(pCTR, click) + BCE(pCTR * pCVR, purchase)."""
    bce = nn.functional.binary_cross_entropy
    pctr = torch.sigmoid(ctr_logit.float())
    pctcvr = (pctr * torch.sigmoid(cvr_logit.float())).clamp(1e-6, 1 - 1e-6)
    return bce(pctr.clamp(1e-6, 1 - 1e-6), click) + bce(pctcvr, purchase)


class UCBScorer:
    """Score(u,i) = p_hat * margin + alpha * sqrt(ln(T) / (N_i + 1)).

    p_hat is the predicted purchase probability per impression (pCTR * pCVR); T is total
    impressions served so far and N_i the impressions of item i.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha

    def bonus(self, total_impressions: Union[int, float], n_i: Union[np.ndarray, torch.Tensor]):
        t = max(float(total_impressions), 2.0)
        if isinstance(n_i, torch.Tensor):
            return self.alpha * torch.sqrt(torch.log(torch.tensor(t, device=n_i.device)) / (n_i.float() + 1.0))
        return self.alpha * np.sqrt(math.log(t) / (np.asarray(n_i, dtype=np.float64) + 1.0))

    def score(self, p_cvr, margin, total_impressions, n_i):
        return p_cvr * margin + self.bonus(total_impressions, n_i)
