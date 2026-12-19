"""Unified business scorer, GPU MMR diversity, Thompson Sampling and multi-carousel assembly."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.data.dataset import FeatureStore


@dataclass
class Objective:
    """Tunable business objective weights."""
    w_ctr: float = 1.0
    alpha: float = 1.0
    w_cvr: float = 3.0
    beta: float = 1.0
    w_ret: float = 0.3
    w_rtn: float = 1.5
    return_cost_scale: float = 0.5
    mmr_lambda: float = 0.7
    explore: float = 0.5  # 0..1 Thompson exploration strength for cold-start items
    carousel_size: int = 10

    @classmethod
    def from_cfg(cls, cfg: Dict[str, Any]) -> "Objective":
        b = cfg["business"]
        return cls(b["w_ctr"], b["alpha"], b["w_cvr"], b["beta"], b["w_ret"], b["w_rtn"],
                   b["return_cost_scale"], b["mmr_lambda"], 0.5, b["carousel_size"])

    def update(self, d: Dict[str, Any]) -> "Objective":
        """Return a copy with any recognised keys overridden."""
        vals = {k: float(d[k]) for k in self.__dataclass_fields__ if k in d and d[k] is not None}
        out = Objective(**{**self.__dict__, **vals})
        out.carousel_size = int(out.carousel_size)
        return out


def business_score(probs: torch.Tensor, margin: torch.Tensor, price: torch.Tensor,
                   obj: Objective, ref_price: float) -> torch.Tensor:
    """Score = w_ctr*pCTR^a + w_cvr*pCVR^b*Margin + w_ret*pRet - w_rtn*pReturn*ReturnCost."""
    pctr, pcvr, prtn, pretn = probs[:, 0], probs[:, 2], probs[:, 3], probs[:, 4]
    margin_val = margin * (price / ref_price).clamp(max=6.0)
    rtn_cost = obj.return_cost_scale * (price / ref_price).clamp(max=6.0)
    return (obj.w_ctr * pctr.clamp(min=1e-6) ** obj.alpha
            + obj.w_cvr * pcvr.clamp(min=1e-6) ** obj.beta * margin_val
            + obj.w_ret * pretn - obj.w_rtn * prtn * rtn_cost * pcvr)


def _mmr_core(rel: torch.Tensor, sim: torch.Tensor, lam: torch.Tensor, allowed: torch.Tensor,
              k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sync-free greedy MMR over ``k`` steps. Returns (positions, values); exhausted slots have -inf value."""
    inf = float("inf")
    lo = rel.masked_fill(~allowed, inf).min()
    hi = rel.masked_fill(~allowed, -inf).max()
    rn = torch.nan_to_num((rel - lo) / (hi - lo + 1e-9), nan=0.0, posinf=0.0, neginf=0.0)
    base = (lam * rn).masked_fill(~allowed, -inf)
    max_sim = torch.zeros_like(rel)
    picks: List[torch.Tensor] = []
    vals: List[torch.Tensor] = []
    for _ in range(k):
        v, j = (base - (1.0 - lam) * max_sim).max(0)
        picks.append(j)
        vals.append(v)
        base = base.index_fill(0, j.view(1), -inf)
        max_sim = torch.maximum(max_sim, sim.index_select(0, j.view(1))[0])
    return torch.stack(picks), torch.stack(vals)


class GraphMMR:
    """CUDA-graph captured MMR (padded static buffers) removing per-kernel launch overhead."""

    def __init__(self, device: torch.device, cap: int = 1024, k_max: int = 24) -> None:
        self.cap, self.k_max = cap, k_max
        self.rel = torch.zeros(cap, device=device)
        self.sim = torch.zeros(cap, cap, device=device)
        self.allowed = torch.zeros(cap, dtype=torch.bool, device=device)
        self.lam = torch.zeros((), device=device)
        self.allowed[:8] = True
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                _mmr_core(self.rel, self.sim, self.lam, self.allowed, k_max)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out_idx, self.out_val = _mmr_core(self.rel, self.sim, self.lam, self.allowed, k_max)

    def run(self, rel: torch.Tensor, sim: torch.Tensor, lam: float, allowed: torch.Tensor, k: int) -> torch.Tensor:
        """Select up to ``k`` positions (requires ``len(rel) <= cap`` and ``k <= k_max``)."""
        n = len(rel)
        self.rel[:n].copy_(rel)
        self.sim[:n, :n].copy_(sim)
        self.allowed.zero_()
        self.allowed[:n].copy_(allowed)
        self.lam.fill_(lam)
        self.graph.replay()
        idx, val = self.out_idx[:k], self.out_val[:k]
        return idx[val > -float("inf")]


_GRAPHS: Dict[str, Optional[GraphMMR]] = {}


def _graph_for(device: torch.device) -> Optional[GraphMMR]:
    key = str(device)
    if key not in _GRAPHS:
        try:
            _GRAPHS[key] = GraphMMR(device) if device.type == "cuda" else None
        except Exception:  # capture unsupported -> eager fallback
            _GRAPHS[key] = None
    return _GRAPHS[key]


def mmr_select(rel: torch.Tensor, sim: torch.Tensor, k: int, lam: float,
               allowed: torch.Tensor) -> torch.Tensor:
    """Greedy GPU Maximal Marginal Relevance; returns selected candidate positions (<= k).

    Uses a captured CUDA graph when shapes fit, otherwise the eager implementation.
    """
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=rel.device)
    gm = _graph_for(rel.device)
    if gm is not None and len(rel) <= gm.cap and k <= gm.k_max:
        return gm.run(rel, sim, lam, allowed, k)
    idx, val = _mmr_core(rel, sim, torch.as_tensor(lam, device=rel.device), allowed, k)
    return idx[val > -float("inf")]


def thompson_scores(pctr: torch.Tensor, strength: float, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Sample CTR from Beta(1 + k p, 1 + k (1-p)); low pseudo-count k (high exploration) = wide posterior."""
    k = 4.0 + 196.0 * (1.0 - strength)
    a, b = 1.0 + k * pctr, 1.0 + k * (1.0 - pctr)
    ga = torch._standard_gamma(a)
    gb = torch._standard_gamma(b)
    return ga / (ga + gb)


@dataclass
class CandidateSet:
    """Post-filter, scored candidates (all tensors aligned on dim 0)."""
    ids: torch.Tensor
    emb: torch.Tensor
    probs: torch.Tensor
    score: torch.Tensor
    store_ok: torch.Tensor
    online_ok: torch.Tensor
    is_new: torch.Tensor
    pop: torch.Tensor
    session_pos: List[int] = field(default_factory=list)  # candidate positions of session items, newest first
    session_sim: Optional[torch.Tensor] = None


def assemble_carousels(cs: CandidateSet, obj: Objective, carousel_cfg: List[Dict[str, str]],
                       mmr: bool = True) -> Dict[str, List[int]]:
    """Fill the 4 carousels with strict cross-carousel dedup. Returns ``{carousel_id: [cand positions]}``."""
    n = len(cs.ids)
    dev = cs.ids.device
    k = obj.carousel_size
    lam = obj.mmr_lambda if mmr else 1.0
    sim = cs.emb @ cs.emb.T
    taken = torch.zeros(n, dtype=torch.bool, device=dev)
    out: Dict[str, List[int]] = {}

    def pick(rel: torch.Tensor, allowed: torch.Tensor, kk: int) -> List[int]:
        sel = mmr_select(rel, sim, kk, lam, allowed & ~taken)
        if len(sel):
            taken[sel] = True
        return sel.tolist()

    for c in carousel_cfg:
        cid = c["id"]
        if cid == "continue":
            head = list(dict.fromkeys(cs.session_pos))[: max(1, k // 2)]
            if head:
                taken[torch.as_tensor(head, device=dev)] = True
            rel = cs.score.clone()
            if cs.session_sim is not None:
                rel = rel / rel.abs().max().clamp(min=1e-6) + 1.5 * cs.session_sim
            out[cid] = head + pick(rel, torch.ones(n, dtype=torch.bool, device=dev), k - len(head))
        elif cid == "top_picks":
            out[cid] = pick(cs.score, torch.ones(n, dtype=torch.bool, device=dev), k)
        elif cid == "bopis":
            out[cid] = pick(cs.score, cs.store_ok, k)
        elif cid == "discovery":
            theta = thompson_scores(cs.probs[:, 0].clamp(1e-4, 1 - 1e-4), obj.explore)
            bonus = obj.explore * (theta - cs.probs[:, 0])
            n_new = max(1, int(round(0.6 * k)))
            new_rel = cs.score + bonus * 4.0
            new_sel = pick(new_rel, cs.is_new, n_new)
            trend_rel = cs.score * (0.5 + cs.pop / cs.pop.max().clamp(min=1e-9))
            out[cid] = new_sel + pick(trend_rel, ~cs.is_new, k - len(new_sel))
        else:
            out[cid] = pick(cs.score, torch.ones(n, dtype=torch.bool, device=dev), k)
    return out
