"""Online traffic simulator for cold-start discovery (14-day catalog-drop benchmark).

Three serving policies are compared on identical simulated shoppers:
  exploit_popularity : observed-purchase-rate x margin x user-category share (no content, no exploration)
  content_exploit    : Two-Tower retrieval + MMoE p_buy x margin, alpha = 0, no quota, no diversity
  content_ucb        : Two-Tower retrieval + MMoE + UCB bonus + cold-slot quota + MMR + guardrails
Click / purchase outcomes are drawn from the hidden latent affinity (never seen by the models).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from config import settings
from src.models.multitask_ranker import MMoERanker
from src.retrieval.dual_faiss_index import DualFaissIndex
from src.retrieval.reranker import RerankConfig, compute_scores, guardrail_mask, select_slate

POLICIES = ("exploit_popularity", "content_exploit", "content_ucb")
GRADUATION_CLICKS = 25  # clicks after which a cold SKU has enough signal to be treated as warm


@dataclass
class SimAssets:
    user_emb: torch.Tensor
    item_emb: torch.Tensor
    visual: torch.Tensor
    tab: torch.Tensor
    margin: torch.Tensor
    price: torch.Tensor
    stock0: torch.Tensor
    is_cold: torch.Tensor
    hist_views: torch.Tensor
    hist_clicks: torch.Tensor
    hist_purch: torch.Tensor
    cat_idx: torch.Tensor
    user_cat_share: torch.Tensor
    Z: torch.Tensor                 # (U, n_items) standardised hidden affinity
    ranker: MMoERanker
    index: DualFaissIndex


def build_sim_assets(ctx: Any, tower: Any, ranker: MMoERanker, index: DualFaissIndex) -> SimAssets:
    from src.data.synthetic_catalog import _true_affinity
    from src.models.trainer import embed_all
    dev = ctx.device
    cat = ctx.catalog
    E, U = embed_all(tower, ctx)
    warm = cat[~cat["is_cold_start"]]
    aff_w = _true_affinity(ctx.users, warm)
    Z = np.hstack([aff_w, ctx.cold_aff.cpu().numpy()])
    Z = (Z - aff_w.mean()) / aff_w.std()
    cidx = ctx.item_cat.cpu().numpy()
    clicks = ctx.inter[ctx.inter["click"] == 1]
    share = np.zeros((len(ctx.users), len(settings.CATEGORIES)))
    np.add.at(share, (clicks["user_id"].to_numpy(), cidx[clicks["sku_id"].to_numpy()]), 1)
    share /= np.maximum(share.sum(1, keepdims=True), 1)
    t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
    return SimAssets(
        user_emb=U, item_emb=E, visual=torch.nn.functional.normalize(ctx_visual(ctx), dim=-1), tab=ctx.feats["tabular"],
        margin=t(cat["margin_pct"]), price=t(cat["price"]), stock0=t(cat["inventory"]),
        is_cold=torch.as_tensor(cat["is_cold_start"].to_numpy(), device=dev),
        hist_views=t(cat["views"]), hist_clicks=t(cat["clicks"]), hist_purch=t(cat["purchases"]),
        cat_idx=ctx.item_cat, user_cat_share=t(share), Z=t(Z), ranker=ranker, index=index)


def ctx_visual(ctx: Any) -> torch.Tensor:
    return ctx.feats["visual"]


class BanditSimulator:
    """Stateful simulator: step(n_sessions) advances the clock and updates SKU counters."""

    def __init__(self, a: SimAssets, policy: str = "content_ucb", cfg: Optional[RerankConfig] = None,
                 sessions_per_day: int = 2000, batch: int = 250, seed: int = settings.SEED,
                 n_warm_cand: int = 60, n_cold_cand: int = 40) -> None:
        assert policy in POLICIES, policy
        self.a, self.policy = a, policy
        cfg = cfg or RerankConfig()
        if policy == "content_exploit":
            cfg = RerankConfig(**{**cfg.as_dict(), "alpha": 0.0, "cold_slots": 0, "mmr_lambda": 1.0})
        self.cfg = cfg
        self.spd, self.batch = sessions_per_day, batch
        self.nw, self.nc = n_warm_cand, n_cold_cand
        self.gen = torch.Generator(device=a.item_emb.device).manual_seed(seed)
        n = a.item_emb.shape[0]
        dev = a.item_emb.device
        cold = a.is_cold
        self.imp = torch.where(cold, torch.zeros_like(a.hist_views), a.hist_views).clone()
        self.clicks = a.hist_clicks.clone()
        self.purch = a.hist_purch.clone()
        self.stock = a.stock0.clone()
        self.first_sale = torch.full((n,), float("nan"), device=dev)
        self.cold_imp_total = 0.0
        self.new_imp_total = 0.0
        self.sim_clicks = 0.0
        self.sim_purch = 0.0
        self.revenue = 0.0
        self.z_shown_sum = 0.0
        self.t_days = 0.0
        self.total_imp = float(self.imp.sum())

    # ---- candidate generation ----
    def _candidates(self, users: torch.Tensor) -> torch.Tensor:
        a = self.a
        q = a.user_emb[users]
        _, wi = a.index.search_warm(q, self.nw)
        _, ci = a.index.search_cold(q, self.nc)
        return torch.from_numpy(np.concatenate([wi, ci], axis=1)).to(q.device)

    def _slate(self, users: torch.Tensor) -> torch.Tensor:
        a, cfg = self.a, self.cfg
        k = cfg.k
        if self.policy == "exploit_popularity":
            est = (self.purch + 0.1) / (self.imp + 10.0)
            sc = est[None, :] * a.margin[None, :] * (0.2 + a.user_cat_share[users][:, a.cat_idx])
            sc = sc.masked_fill(~guardrail_mask(self.stock, a.margin, cfg)[None, :], -1.0)
            return sc.topk(k, dim=1).indices
        ids = self._candidates(users)                                      # (B,C)
        B, C = ids.shape
        u = a.user_emb[users][:, None, :].expand(B, C, -1).reshape(B * C, -1)
        flat = ids.reshape(-1)
        pred = a.ranker.predict(u, a.item_emb[flat], a.tab[flat])
        p_buy = pred["p_buy"].view(B, C)
        s = compute_scores(p_buy, a.margin[ids], self.imp[ids], self.total_imp, cfg.alpha)
        valid = guardrail_mask(self.stock[ids], a.margin[ids], cfg)
        pick = select_slate(s["score"], a.visual[ids], valid, a.is_cold[ids], k, cfg.cold_slots, cfg.mmr_lambda)
        return ids.gather(1, pick.clamp(min=0)).masked_fill(pick < 0, -1)

    # ---- one batch of sessions ----
    @torch.no_grad()
    def _run_batch(self, bsz: int) -> None:
        a = self.a
        dev = a.item_emb.device
        users = torch.randint(0, a.user_emb.shape[0], (bsz,), device=dev, generator=self.gen)
        slate = self._slate(users)                                         # (B,k), -1 = empty
        ok = slate >= 0
        safe = slate.clamp(min=0)
        z = a.Z[users[:, None], safe]
        pos = torch.arange(slate.shape[1], device=dev)[None, :].float()
        exam = 1.0 / (1.0 + 0.15 * pos)
        click = (torch.rand(slate.shape, device=dev, generator=self.gen) < exam * torch.sigmoid(1.2 * z - 1.8)) & ok
        buy = click & (torch.rand(slate.shape, device=dev, generator=self.gen) < torch.sigmoid(z - 0.8))
        flat, okf = safe.reshape(-1), ok.reshape(-1).float()
        self.imp.index_add_(0, flat, okf)
        self.clicks.index_add_(0, flat, click.reshape(-1).float())
        bf = buy.reshape(-1).float()
        self.purch.index_add_(0, flat, bf)
        self.stock.index_add_(0, flat, -bf)
        self.total_imp += float(okf.sum())
        cold_slot = a.is_cold[safe] & ok
        self.cold_imp_total += float(cold_slot.sum())
        self.new_imp_total += float(okf.sum())
        self.sim_clicks += float(click.sum())
        self.sim_purch += float(buy.sum())
        self.revenue += float((buy.float() * (a.price[safe] * a.margin[safe])).sum())
        self.z_shown_sum += float((z * ok).sum())
        sold_now = torch.zeros_like(self.first_sale, dtype=torch.bool)
        sold_now[flat[buy.reshape(-1)]] = True
        newly = sold_now & torch.isnan(self.first_sale)
        self.first_sale[newly] = self.t_days + bsz / self.spd

    def step(self, n_sessions: int) -> Dict[str, Any]:
        left = n_sessions
        while left > 0:
            b = min(self.batch, left)
            self._run_batch(b)
            self.t_days += b / self.spd
            left -= b
        return self.metrics()

    def metrics(self) -> Dict[str, Any]:
        cold = self.a.is_cold
        c_clicks = (self.clicks - self.a.hist_clicks)[cold]
        c_imp = self.imp[cold]
        fs = self.first_sale[cold]
        sold = ~torch.isnan(fs)
        n_cold = int(cold.sum())
        return {
            "policy": self.policy, "day": round(self.t_days, 3),
            "impression_coverage": float((c_imp > 0).float().mean()),
            "discovery_rate": float((c_clicks > 0).float().mean()),
            "graduation_rate": float((c_clicks >= GRADUATION_CLICKS).float().mean()),
            "sold_rate": float(sold.float().mean()),
            "median_ttfs_days": float(fs[sold].median()) if bool(sold.any()) else None,
            "cold_impression_share": self.cold_imp_total / max(self.new_imp_total, 1.0),
            "ctr": self.sim_clicks / max(self.new_imp_total, 1.0),
            "conversions": self.sim_purch, "margin_revenue": self.revenue,
            "mean_true_affinity_shown": self.z_shown_sum / max(self.new_imp_total, 1.0),
            "n_cold": n_cold, "total_impressions": self.total_imp,
        }

    def cold_table(self, top: int = 20) -> pd.DataFrame:
        cold = torch.nonzero(self.a.is_cold).squeeze(1)
        return pd.DataFrame({
            "sku_id": cold.cpu().numpy(), "impressions": self.imp[cold].cpu().numpy(),
            "clicks": (self.clicks - self.a.hist_clicks)[cold].cpu().numpy(),
            "purchases": (self.purch - self.a.hist_purch)[cold].cpu().numpy(),
            "first_sale_day": self.first_sale[cold].cpu().numpy()}).sort_values("impressions", ascending=False).head(top)


def run_experiment(a: SimAssets, days: int = 14, sessions_per_day: int = 2000, cfg: Optional[RerankConfig] = None,
                   policies: Sequence[str] = POLICIES) -> pd.DataFrame:
    """Run each policy for `days` days; one metrics row per (policy, day)."""
    rows: List[Dict[str, Any]] = []
    for p in policies:
        sim = BanditSimulator(a, p, cfg, sessions_per_day=sessions_per_day)
        for d in range(1, days + 1):
            m = sim.step(sessions_per_day)
            m["day"] = d
            rows.append(m)
    return pd.DataFrame(rows)
