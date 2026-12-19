"""Explore-exploit re-ranker: UCB boost, guardrails, cold-slot quota and MMR visual diversity.

Score(u,i) = p_buy(u,i) * margin_i + alpha * sqrt(ln(T) / (N_i + 1)),  p_buy = pCTR * pCVR
Guardrails: stock >= min_stock, margin >= margin_floor (hard filters before selection).
Slate: `cold_slots` cold SKUs are chosen first (MMR among cold candidates), the remaining slots
are filled from all candidates (MMR); selection is batched over sessions on the GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import torch

from src.models.multitask_ranker import UCBScorer


@dataclass
class RerankConfig:
    alpha: float = 0.05
    k: int = 10
    cold_slots: int = 3
    mmr_lambda: float = 0.7
    min_stock: int = 3
    margin_floor: float = 0.30

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_scores(p_buy: torch.Tensor, margin: torch.Tensor, n_imp: torch.Tensor, total_impressions: float,
                   alpha: float) -> Dict[str, torch.Tensor]:
    """p_buy, margin, n_imp: (B,C). Returns exploit, ucb_bonus and final score."""
    exploit = p_buy * margin
    bonus = UCBScorer(alpha).bonus(total_impressions, n_imp).to(exploit.dtype)
    return {"exploit": exploit, "ucb_bonus": bonus, "score": exploit + bonus}


def _minmax(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    big = torch.finfo(x.dtype).max
    lo = x.masked_fill(~valid, big).min(1, keepdim=True).values
    hi = x.masked_fill(~valid, -big).max(1, keepdim=True).values
    return (x - lo) / (hi - lo).clamp(min=1e-9)


@torch.no_grad()
def select_slate(score: torch.Tensor, emb: torch.Tensor, valid: torch.Tensor, is_cold: torch.Tensor,
                 k: int, cold_slots: int, mmr_lambda: float) -> torch.Tensor:
    """Batched greedy MMR with a cold-slot quota.

    score (B,C); emb (B,C,D) L2-normalised visual-ish vectors; valid (B,C) bool after guardrails;
    is_cold (B,C) bool. Returns indices (B,k) into C (-1 where fewer than k valid candidates),
    ordered by descending score.
    """
    B, C = score.shape
    k = min(k, C)
    rel = _minmax(score, valid)
    sim = torch.bmm(emb, emb.transpose(1, 2))                          # (B,C,C)
    chosen = torch.zeros(B, C, dtype=torch.bool, device=score.device)
    max_sim = torch.zeros(B, C, device=score.device)
    picks = []
    neg = torch.finfo(score.dtype).min
    for step in range(k):
        allowed = valid & ~chosen
        n_cold_chosen = (chosen & is_cold).sum(1)
        # quota guarantee: once the remaining slots equal the unmet quota, only cold SKUs may be picked;
        # before that, cold and warm SKUs compete freely on MMR (strong cold SKUs surface earlier).
        need_cold = ((cold_slots - n_cold_chosen) >= (k - step)) & (is_cold & allowed).any(1)
        restrict = need_cold[:, None] & ~is_cold
        mmr = mmr_lambda * rel - (1 - mmr_lambda) * max_sim
        mmr = mmr.masked_fill(~allowed | restrict, neg)
        pick = mmr.argmax(1)
        ok = allowed.gather(1, pick[:, None]).squeeze(1)
        pick = torch.where(ok, pick, torch.full_like(pick, -1))
        picks.append(pick)
        safe = pick.clamp(min=0)
        upd = torch.zeros_like(chosen)
        upd[torch.arange(B), safe] = ok
        chosen |= upd
        max_sim = torch.maximum(max_sim, sim[torch.arange(B), safe])
    out = torch.stack(picks, dim=1)                                    # selection order
    # display order: by descending score (invalid last)
    sc = score.gather(1, out.clamp(min=0)).masked_fill(out < 0, neg)
    order = sc.argsort(dim=1, descending=True)
    return out.gather(1, order)


def guardrail_mask(stock: torch.Tensor, margin: torch.Tensor, cfg: RerankConfig) -> torch.Tensor:
    return (stock >= cfg.min_stock) & (margin >= cfg.margin_floor)
