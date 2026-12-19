"""Stage 4: GPU constrained two-sided re-ranker.

Lagrangian seller-exposure pacing + cold-start boost, distressed-inventory liquidity,
fast-greedy DPP diversity (MMR variant), and GSP sponsored-slot blending with a quality guardrail.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.data.generate_marketplace_data import exam_prob


# ---------------------------------------------------------------------------
# 1. Lagrangian fairness pacing
# ---------------------------------------------------------------------------
class DualState:
    """Dual multipliers mu_s >= 0 for the constraints  trailing_share_s >= target_share_s  (exposure floors).

        mu_s <- clip(mu_s + eta * (target_s - trailing_s) / target_s, 0, mu_cap)

    Under-exposed sellers' multipliers grow (bonus up); sellers meeting their floor decay to 0.
    """

    def __init__(self, target: np.ndarray, init_share: np.ndarray, cold: np.ndarray, device: torch.device, eta: float = 0.5, mu_cap: float = 3.0, decay: float = 0.98) -> None:
        self.device, self.eta, self.mu_cap, self.decay = device, eta, mu_cap, decay
        self.target = torch.as_tensor(target, dtype=torch.float32, device=device)
        self.init_share = torch.as_tensor(init_share, dtype=torch.float32, device=device)
        self.trailing = self.init_share.clone()
        self.mu = torch.zeros_like(self.target)
        self.cold = torch.as_tensor(cold, dtype=torch.bool, device=device)
        self.history: List[Dict[str, float]] = []
        self.steps = 0

    def clone(self) -> "DualState":
        d = DualState.__new__(DualState)
        d.__dict__.update({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in self.__dict__.items()})
        d.history = []
        return d

    def reset(self) -> None:
        self.trailing, self.mu, self.steps, self.history = self.init_share.clone(), torch.zeros_like(self.target), 0, []

    def update(self, listing_ids: torch.Tensor, exposure: torch.Tensor) -> None:
        """exposure: position-weighted impression mass of the feed just served (per displayed listing)."""
        share = torch.zeros_like(self.target)
        share.index_add_(0, listing_ids, exposure / exposure.sum().clamp_min(1e-9))
        self.trailing = self.decay * self.trailing + (1 - self.decay) * share
        gap = ((self.target - self.trailing) / self.target.clamp_min(1e-6)).clamp(-1.0, 1.0)
        self.mu = (self.mu + self.eta * gap).clamp(0.0, self.mu_cap)
        self.steps += 1
        if self.steps % 5 == 0:
            self.history.append(self.snapshot())

    def snapshot(self) -> Dict[str, float]:
        mu, tr, tg = self.mu, self.trailing, self.target
        return {"step": self.steps, "mu_cold": float(mu[self.cold].mean()), "mu_established": float(mu[~self.cold].mean()), "mu_max": float(mu.max()),
                "share_cold": float(tr[self.cold].sum()), "target_cold": float(tg[self.cold].sum()),
                "mean_abs_gap": float(((tg - tr).abs() / tg.clamp_min(1e-6)).mean())}


def fairness_bonus(dual: DualState, ids: torch.Tensor, strength: float, bonus_scale: float, cold_boost: float) -> torch.Tensor:
    """strength * (scale * mu_s + cold-start prior boost). Zero strength disables the constraint entirely."""
    return strength * (bonus_scale * dual.mu[ids] + cold_boost * dual.cold[ids].float())


# ---------------------------------------------------------------------------
# 2. Liquidity & perishability
# ---------------------------------------------------------------------------
def liquidity_terms(hours: torch.Tensor, inventory: torch.Tensor, trailing: torch.Tensor, target: torch.Tensor, boost: float, cfg) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (liquidity_bonus, scarcity_penalty, distressed_mask)."""
    distressed = (hours < cfg.liquidity.distress_hours) & (inventory > 0)
    urgency = 0.5 + 0.5 * (1.0 - hours / cfg.liquidity.distress_hours).clamp(0, 1)  # closer to expiry -> bigger
    bonus = boost * cfg.liquidity.bonus_scale * urgency * distressed.float()
    overloaded = trailing > cfg.liquidity.overload_ratio * target
    scarce = (inventory <= 1) & (inventory > 0) & overloaded
    pen = cfg.liquidity.scarcity_penalty * (0.5 + boost) * scarce.float()
    return bonus, pen, distressed


# ---------------------------------------------------------------------------
# 3. Diversity: similarity on GPU + fast greedy DPP / MMR
# ---------------------------------------------------------------------------
def similarity_matrix(cat: torch.Tensor, ptier: torch.Tensor, subzone: torch.Tensor, w: Tuple[float, float, float]) -> torch.Tensor:
    """PSD item similarity S = sum_f w_f * 1[same f] / sum w  (category, price tier, H3 sub-zone), values in [0,1]."""
    wc, wp, ws = w
    same = lambda a: (a[:, None] == a[None, :]).float()
    return (wc * same(cat) + wp * same(ptier) + ws * same(subzone)) / (wc + wp + ws)


def dpp_greedy(score: torch.Tensor, S: torch.Tensor, k: int, lam: float, gamma: float = 1.0, forced_first: Optional[int] = None) -> List[int]:
    """Fast greedy MAP inference for a DPP (Chen et al., 2018) with kernel L = diag(q) S_lam diag(q),
    q = exp(gamma * z(score)), S_lam = (1-lam) I + lam S.  lam=0 reduces exactly to score ordering."""
    n = score.shape[0]
    k = min(k, n)
    z = (score - score.mean()) / score.std().clamp_min(1e-6) if n > 1 else score * 0
    q = torch.exp(gamma * z)
    eye = torch.eye(n, device=score.device)
    L = q[:, None] * ((1 - lam) * eye + lam * S) * q[None, :]
    c = torch.zeros(k, n, device=score.device)
    d2 = torch.diagonal(L).clone()
    chosen: List[int] = []
    mask = torch.zeros(n, dtype=torch.bool, device=score.device)
    for t in range(k):
        masked = d2.masked_fill(mask, -1e30)
        j = int(torch.argmax(masked))
        chosen.append(j); mask[j] = True
        dj = d2[j].clamp_min(1e-12).sqrt()
        if t + 1 < k:
            e = (L[j] - (c[:t, j:j + 1] * c[:t]).sum(0)) / dj if t > 0 else L[j] / dj
            c[t] = e
            d2 = d2 - e ** 2
    return chosen


def mmr_greedy(score: torch.Tensor, S: torch.Tensor, k: int, lam: float) -> List[int]:
    """Maximal Marginal Relevance: argmax (1-lam)*score_norm - lam * max_sim_to_selected."""
    n = score.shape[0]; k = min(k, n)
    r = (score - score.min()) / (score.max() - score.min()).clamp_min(1e-9)
    chosen: List[int] = []
    max_sim = torch.zeros(n, device=score.device)
    mask = torch.zeros(n, dtype=torch.bool, device=score.device)
    for _ in range(k):
        m = ((1 - lam) * r - lam * max_sim).masked_fill(mask, -1e30)
        j = int(torch.argmax(m)); chosen.append(j); mask[j] = True
        max_sim = torch.maximum(max_sim, S[j])
    return chosen


def intra_list_diversity(S: torch.Tensor, idx: Sequence[int]) -> float:
    """1 - mean pairwise similarity of the selected items (higher = more diverse)."""
    ix = torch.as_tensor(list(idx), device=S.device)
    sub = S[ix][:, ix]
    n = len(ix)
    return float(1.0 - (sub.sum() - n) / max(1, n * (n - 1)))


# ---------------------------------------------------------------------------
# 4. Sponsored listings: GSP auction with quality / conversion guardrail
# ---------------------------------------------------------------------------
@dataclass
class AdResult:
    winners: List[int]          # candidate indices, in ad-slot order
    prices: List[float]         # GSP CPC charged per click
    eligible: int
    rejected_by_guardrail: int


def gsp_auction(bid: torch.Tensor, p_ctr: torch.Tensor, p_cvr: torch.Tensor, quality: torch.Tensor, n_slots: int, min_pcvr: float, min_quality: float, reserve_cpc: float = 0.10) -> AdResult:
    """Rank sponsored candidates by eCPM-style score bid*pCTR; winner k pays the minimum CPC to hold its rank:
    price_k = score_{k+1} / pCTR_k (>= reserve).  Guardrail: pCVR >= min_pcvr AND quality percentile >= min_quality."""
    sponsored = bid > 0
    ok = sponsored & (p_cvr >= min_pcvr) & (quality >= min_quality)
    idx = torch.nonzero(ok).squeeze(-1)
    out = AdResult([], [], int(ok.sum()), int((sponsored & ~ok).sum()))
    if idx.numel() == 0:
        return out
    score = bid[idx] * p_ctr[idx]
    order = torch.argsort(score, descending=True)
    idx, score = idx[order], score[order]
    for r in range(min(n_slots, idx.numel())):
        nxt = score[r + 1] if r + 1 < idx.numel() else torch.tensor(0.0, device=bid.device)
        price = max(float(nxt / p_ctr[idx[r]].clamp_min(1e-6)), reserve_cpc)
        out.winners.append(int(idx[r])); out.prices.append(min(price, float(bid[idx[r]])))
    return out


def blend_ads(organic: List[int], ads: List[int], ad_positions: Sequence[int], n_slots: int) -> List[Tuple[int, bool]]:
    """Insert ads at 1-based feed positions (only as many as won); returns [(candidate_idx, is_ad)]."""
    feed: List[Tuple[int, bool]] = [(i, False) for i in organic[: n_slots - len(ads)]]
    for pos, a in sorted(zip(ad_positions[: len(ads)], ads)):
        feed.insert(min(pos - 1, len(feed)), (a, True))
    return feed[:n_slots]


def exposure_weights(n: int, alpha: float) -> torch.Tensor:
    return torch.as_tensor(exam_prob(np.arange(1, n + 1), alpha), dtype=torch.float32)
