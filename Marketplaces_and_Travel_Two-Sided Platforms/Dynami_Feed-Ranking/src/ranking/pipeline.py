"""Full 4-stage online inference orchestrator: geo+FAISS retrieval -> PLE -> utility -> constrained re-rank."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import torch

from src.config import load_settings, out_dir
from src.data.feature_store import METRO_NAMES, FeatureStore, SupplyState, compute_pair_raw
from src.data.generate_marketplace_data import exam_prob, true_funnel
from src.models.ple_ranker import PLERanker
from src.models.two_tower import GeoFilter, TwoTower, VectorIndex, embed_users
from src.models.calibration import PlattCalibrator  # noqa: F401  (needed to unpickle calibrators)
from src.ranking import constrained_reranker as cr
from src.ranking.utility import DEFAULT_WEIGHTS, compute_utility
from src.utils.device import StageTimer, amp_ctx, get_device, gpu_mem_snapshot
from src.utils.h3_geo import friction_penalty

log = logging.getLogger("pipeline")
POLICIES = ("pure_relevance", "margin_only", "balanced")
WEIGHT_KEYS = list(DEFAULT_WEIGHTS)


@dataclass
class RankRequest:
    user_id: int
    metro: Optional[str] = None
    h3_cell: Optional[str] = None
    hour: float = 19.0
    lead_days: float = 3.0
    weekend: bool = False
    weights: Dict[str, float] = field(default_factory=dict)
    policy: str = "balanced"
    n_slots: int = 20
    top_k: int = 200
    k_ring: Optional[int] = None
    update_duals: bool = False
    detail: bool = False  # attach per-stage metrics (used by the flow views; off in simulation for speed)


class FeedPipeline:
    def __init__(self, fs: FeatureStore, two_tower: TwoTower, index: VectorIndex, ranker: PLERanker, calibrators: dict, device: torch.device, cfg) -> None:
        self.fs, self.tt, self.index, self.ranker, self.cal, self.device, self.cfg = fs, two_tower, index, ranker, calibrators, device, cfg
        self.geo = GeoFilter(fs, device)
        L = fs.L
        t = lambda c, dt=torch.float32: torch.as_tensor(L[c].to_numpy().copy(), dtype=dt, device=device)
        self.t_take, self.t_sub, self.t_ful = t("take_rate"), t("subsidy"), t("fulfillment_cost")
        self.t_bid, self.t_cold = t("bid"), torch.as_tensor(L["is_cold"].to_numpy().copy(), device=device)
        self.t_cat, self.t_ptier = t("cat_idx", torch.long), t("price_tier", torch.long)
        sub_codes = {c: i for i, c in enumerate(sorted(L["h3_sub"].unique()))}
        self.t_sub_zone = torch.as_tensor(L["h3_sub"].map(sub_codes).to_numpy().copy(), dtype=torch.long, device=device)
        self.supply = fs.supply0.copy()
        self.dual = cr.DualState(L["target_quota"].to_numpy(), fs.supply0.trailing_share, L["is_cold"].to_numpy(), device,
                                 cfg.fairness.eta, cfg.fairness.mu_cap, cfg.fairness.trailing_decay)
        self.dual0 = self.dual.clone()
        self.model_versions: Dict[str, str] = {}

    # ---- loading --------------------------------------------------------
    @classmethod
    def load(cls, device: Optional[torch.device] = None) -> "FeedPipeline":
        cfg, device = load_settings(), device or get_device()
        m = out_dir("models")
        fs = FeatureStore.load()
        ck = torch.load(m / "two_tower.pt", map_location=device)
        tt = TwoTower(ck["n_users"], ck["n_listings"], ck["n_user_num"], ck["n_list_num"], ck["dim"]).to(device)
        tt.load_state_dict(ck["state"]); tt.eval()
        rk = torch.load(m / "ple.pt", map_location=device)
        ple = PLERanker(rk["n_num"], rk["cat_card"], rk["cfg"]["expert_dim"], rk["cfg"]["n_shared"], rk["cfg"]["n_task"], rk["cfg"]["n_layers"]).to(device)
        ple.load_state_dict(rk["state"]); ple.eval()
        index = VectorIndex.load(m / "faiss.index")
        pipe = cls(fs, tt, index, ple, joblib.load(m / "calibrators.pkl"), device, cfg)
        pipe.model_versions = {f: time.strftime("%Y-%m-%d %H:%M", time.localtime((m / f).stat().st_mtime)) for f in ("two_tower.pt", "ple.pt", "faiss.emb.npy")}
        return pipe

    def health(self) -> Dict[str, Any]:
        return {"gpu": gpu_mem_snapshot(), "vector_backend": self.index.backend, "faiss_gpu": self.index.backend == "faiss-gpu",
                "models": self.model_versions, "n_listings": len(self.fs.L), "n_users": len(self.fs.U)}

    def reset_state(self) -> None:
        self.supply, self.dual = self.fs.supply0.copy(), self.dual0.clone()

    # ---- the four stages --------------------------------------------------
    def rank(self, req: RankRequest, supply: Optional[SupplyState] = None, dual: Optional[cr.DualState] = None) -> Dict[str, Any]:
        cfg, dev = self.cfg, self.device
        supply, dual = supply or self.supply, dual or self.dual
        w = {**DEFAULT_WEIGHTS, **{k: float(v) for k, v in req.weights.items() if k in WEIGHT_KEYS}}
        u = int(req.user_id)
        user = self.fs.U.iloc[u]
        metro_idx = METRO_NAMES.index(req.metro) if req.metro else int(user["metro_idx"])
        cell = req.h3_cell or user["h3"]
        T = StageTimer()
        # Stage 1: user tower -> hard geo/availability mask -> ANN top-K
        with T.stage("stage1_geo_faiss"):
            uq = embed_users(self.tt, self.fs, dev, [u], req.hour, req.lead_days, float(req.weekend))
            inv_live = np.ceil(supply.inventory - 1e-9)
            mask, waterfall = self.geo.mask(metro_idx, cell, req.k_ring or cfg.retrieval.geo_k_ring, inv_live)
            ann_sc, ids_np = self.index.search(uq, req.top_k, mask)
            valid = ids_np[0] >= 0
            ann_sc, ids_np = ann_sc[0][valid], ids_np[0][valid]
        waterfall["after_retrieval"] = int(len(ids_np))
        if len(ids_np) == 0:
            return {"items": [], "waterfall": waterfall, "latency_ms": T.ms, "weights": w}
        # Stage 2: PLE multi-objective prediction (position tower disabled)
        with T.stage("stage2_ple_gpu"):
            u_arr = np.full(len(ids_np), u)
            cur = None
            raw = compute_pair_raw(self.fs.U, self.fs.L, u_arr, ids_np, req.hour, req.lead_days, float(req.weekend))
            num, cat = self.fs.ranker_inputs(u_arr, ids_np, raw, SupplyState(inv_live, supply.hours_to_expiry, supply.trailing_share))
            with torch.no_grad(), amp_ctx(dev):
                o = self.ranker.predict(torch.from_numpy(num).to(dev, non_blocking=True), torch.from_numpy(cat).to(dev, non_blocking=True))
            o = {k: v.float().cpu().numpy() for k, v in o.items()}
            p_cvr = self.cal["cvr"].predict(o["pCVR"]); p_cancel = self.cal["cancel"].predict(o["pCancel"]); p_rep = self.cal["repeat"].predict(o["pRepeat"])
        ids = torch.as_tensor(ids_np, device=dev)
        tt_ = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
        # Stage 3: utility
        with T.stage("stage3_utility"):
            fr = tt_(friction_penalty(raw["eta"], raw["surge"], self.fs.L["cancel_rate"].to_numpy()[ids_np]))
            ut = compute_utility(tt_(o["pCTR"]), tt_(p_cvr), tt_(p_cancel), tt_(p_rep), torch.exp(tt_(o["logGMV"])), self.t_take[ids], self.t_sub[ids], self.t_ful[ids], fr, w)
        # Stage 4: constrained re-rank
        pol = req.policy
        with T.stage("stage4_constrained_rerank"):
            n = len(ids_np)
            hours, inv = tt_(supply.hours_to_expiry[ids_np]), tt_(inv_live[ids_np])
            if pol == "pure_relevance":
                score = ut.p_ctr.clone()
                fb = lb = sp = torch.zeros(n, device=dev)
                lam, use_ads = 0.0, False
            elif pol == "margin_only":
                score = ut.margin_term.clone()
                fb = lb = sp = torch.zeros(n, device=dev)
                lam, use_ads = 0.0, False
            else:
                fb = cr.fairness_bonus(dual, ids, w["fairness_strength"], cfg.fairness.bonus_scale, cfg.fairness.cold_start_boost)
                lb, sp, _ = cr.liquidity_terms(hours, inv, dual.trailing[ids], dual.target[ids], w["liquidity_boost"], cfg)
                score = ut.utility + fb + lb - sp
                lam, use_ads = w["diversity_lambda"], True
            n_slots = req.n_slots
            ad_idx: List[int] = []; ad_prices: List[float] = []; ad_info = {"eligible": 0, "rejected": 0}
            if use_ads:
                qpct = torch.argsort(torch.argsort(score)).float() / max(1, n - 1)  # quality = relevance-score percentile within candidates
                ad = cr.gsp_auction(self.t_bid[ids], ut.p_ctr, ut.p_cvr, qpct, len(cfg.ads.slots), cfg.ads.min_pcvr, cfg.ads.min_quality)
                ad_idx, ad_prices, ad_info = ad.winners, ad.prices, {"eligible": ad.eligible, "rejected": ad.rejected_by_guardrail}
            S = cr.similarity_matrix(self.t_cat[ids], self.t_ptier[ids], self.t_sub_zone[ids], (cfg.dpp.w_category, cfg.dpp.w_price_tier, cfg.dpp.w_subzone))
            organic_mask = torch.ones(n, dtype=torch.bool, device=dev)
            for a in ad_idx: organic_mask[a] = False
            pool = torch.nonzero(organic_mask).squeeze(-1)
            sel = cr.dpp_greedy(score[pool], S[pool][:, pool], n_slots - len(ad_idx), lam, cfg.dpp.gamma) if lam > 0 else torch.argsort(score[pool], descending=True)[: n_slots - len(ad_idx)].tolist()
            organic = [int(pool[j]) for j in sel]
            feed = cr.blend_ads(organic, ad_idx, list(cfg.ads.slots), n_slots)
            ad_price_of = dict(zip(ad_idx, ad_prices))
        # assemble response (single host sync)
        with T.stage("assemble"):
            order = [i for i, _ in feed]
            rel_rank = {int(i): r + 1 for r, i in enumerate(torch.argsort(ut.p_ctr, descending=True).tolist())}
            C = {k: v.detach().cpu().numpy() for k, v in dict(p_ctr=ut.p_ctr, p_cvr=ut.p_cvr, p_cancel=ut.p_cancel, p_rep=ut.p_repeat, gmv=ut.e_gmv, nm=ut.net_margin, util=ut.utility, fb=fb, lb=lb, sp=sp, score=score, fr=ut.friction).items()}
            L = self.fs.L
            items = []
            for r, (ci, is_ad) in enumerate(feed):
                lid = int(ids_np[ci])
                hrs, invn = float(supply.hours_to_expiry[lid]), float(inv_live[lid])
                badges = []
                if bool(L["is_cold"].iat[lid]) and C["fb"][ci] > 0.01: badges.append("Cold-Start Boost")
                if hrs < cfg.liquidity.distress_hours and invn > 0: badges.append("Distressed <48h")
                if float(L["take_rate"].iat[lid]) >= 0.22: badges.append("High Take-Rate")
                if is_ad: badges.append("Sponsored")
                items.append({
                    "rank": r + 1, "listing_id": lid, "category": L["category"].iat[lid], "metro": L["metro"].iat[lid], "base_price": round(float(L["base_price"].iat[lid]), 2),
                    "take_rate": round(float(L["take_rate"].iat[lid]), 3), "subsidy": round(float(L["subsidy"].iat[lid]), 2), "fulfillment_cost": round(float(L["fulfillment_cost"].iat[lid]), 2),
                    "pCTR": round(float(C["p_ctr"][ci]), 4), "pCVR": round(float(C["p_cvr"][ci]), 4), "pCancel": round(float(C["p_cancel"][ci]), 4), "pRepeat": round(float(C["p_rep"][ci]), 4),
                    "e_gmv": round(float(C["gmv"][ci]), 2), "net_margin": round(float(C["nm"][ci]), 2), "friction": round(float(C["fr"][ci]), 3),
                    "utility": round(float(C["util"][ci]), 4), "fairness_bonus": round(float(C["fb"][ci]), 4), "liquidity_bonus": round(float(C["lb"][ci]), 4),
                    "scarcity_penalty": round(float(C["sp"][ci]), 4), "final_score": round(float(C["score"][ci]), 4),
                    "inventory": int(invn), "hours_to_expiry": round(hrs, 1), "is_cold": bool(L["is_cold"].iat[lid]), "is_ad": bool(is_ad),
                    "ad_cpc": round(ad_price_of.get(ci, 0.0), 3) if is_ad else None, "unconstrained_rank": rel_rank[int(ci)], "badges": badges, "image_path": L["image_path"].iat[lid],
                })
        if req.update_duals and pol == "balanced":
            lids = torch.as_tensor([it["listing_id"] for it in items], device=dev)
            dual.update(lids, cr.exposure_weights(len(items), cfg.data.exam_alpha).to(dev))
        waterfall["after_ranking"] = len(items)
        T.ms["total"] = sum(v for k, v in T.ms.items())
        res = {"user_id": u, "metro": METRO_NAMES[metro_idx], "policy": pol, "weights": w, "items": items, "waterfall": waterfall,
               "latency_ms": {k: round(v, 3) for k, v in T.ms.items()}, "ads": ad_info}
        if req.detail:
            q = lambda a, p: float(np.percentile(a, p))
            topk_ref = torch.argsort(score, descending=True)[:n_slots].tolist()
            feed_idx = [i for i, _ in feed]
            org = [it for it in items if not it["is_ad"]]
            res["stage_metrics"] = {
                "stage1_geo_ann": {"catalog": waterfall["all"], "after_geo_filter": waterfall["after_geo"], "after_availability": waterfall["after_availability"], "retrieved_top_k": waterfall["after_retrieval"],
                                   "ann_backend": self.index.backend, "ann_score_mean": float(ann_sc.mean()), "ann_score_min": float(ann_sc.min()), "latency_ms": T.ms["stage1_geo_faiss"]},
                "stage2_ple": {"candidates_scored": n, "pCTR_mean": float(C["p_ctr"].mean()), "pCTR_p90": q(C["p_ctr"], 90), "pCVR_mean": float(C["p_cvr"].mean()), "pCancel_mean": float(C["p_cancel"].mean()),
                               "pCancel_p90": q(C["p_cancel"], 90), "pRepeat_mean": float(C["p_rep"].mean()), "e_gmv_mean": float(C["gmv"].mean()), "e_gmv_p90": q(C["gmv"], 90), "latency_ms": T.ms["stage2_ple_gpu"]},
                "stage3_utility": {"utility_mean": float(C["util"].mean()), "utility_max": float(C["util"].max()), "utility_min": float(C["util"].min()), "net_margin_mean": float(C["nm"].mean()),
                                   "negative_margin_share": float((C["nm"] < 0).mean()), "friction_mean": float(C["fr"].mean()), "latency_ms": T.ms["stage3_utility"]},
                "stage4_rerank": {"mean_fairness_bonus_in_feed": float(np.mean([i["fairness_bonus"] for i in items])), "mean_liquidity_bonus_in_feed": float(np.mean([i["liquidity_bonus"] for i in items])),
                                  "max_dual_mu": float(dual.mu.max()), "cold_start_in_feed": sum(i["is_cold"] for i in items), "distressed_in_feed": sum("Distressed <48h" in i["badges"] for i in items),
                                  "ads_eligible": ad_info["eligible"], "ads_rejected_by_guardrail": ad_info["rejected"], "ads_shown": len(ad_idx), "mean_ad_cpc": float(np.mean(ad_prices)) if ad_prices else 0.0,
                                  "top10_overlap_with_relevance": sum(1 for i in items[:10] if i["unconstrained_rank"] <= 10),
                                  "mean_abs_rank_shift": float(np.mean([abs(i["unconstrained_rank"] - i["rank"]) for i in org])) if org else 0.0,
                                  "diversity_feed": cr.intra_list_diversity(S, feed_idx), "diversity_topk_by_score": cr.intra_list_diversity(S, topk_ref), "latency_ms": T.ms["stage4_constrained_rerank"]},
            }
        return res

    def expected_outcomes(self, items: List[Dict[str, Any]], user_id: int, hour: float, lead_days: float, weekend: bool, scale: float = 1000.0) -> Dict[str, float]:
        """Oracle expected funnel outcomes of showing `items` to this user, scaled to `scale` identical sessions."""
        L, U = self.fs.L, self.fs.U
        lids = np.array([it["listing_id"] for it in items]); slots = np.arange(1, len(items) + 1)
        raw = compute_pair_raw(U, L, np.full(len(lids), user_id), lids, hour, lead_days, float(weekend))
        T = true_funnel(raw, L, lids, np.full(len(lids), U["repeat_prop"].iat[user_id]))
        clicks = exam_prob(slots, self.cfg.data.exam_alpha) * T["p_click"] * scale
        books = clicks * T["p_book"]; canc = books * T["p_cancel"]; comp = books - canc
        take, sub, ful = (L[c].to_numpy()[lids] for c in ("take_rate", "subsidy", "fulfillment_cost"))
        dist = L["hours_to_expiry"].to_numpy()[lids] < self.cfg.liquidity.distress_hours
        return {"clicks": float(clicks.sum()), "bookings": float(books.sum()), "cancel_rate": float(canc.sum() / max(1e-9, books.sum())), "gmv": float((comp * T["gmv_mean"]).sum()),
                "net_margin": float((comp * (T["gmv_mean"] * take - sub - ful) - 0.2 * ful * canc).sum()), "ad_revenue": float(sum(it["ad_cpc"] * c for it, c in zip(items, clicks) if it["is_ad"])),
                "distressed_bookings": float(books[dist].sum()), "cold_start_bookings": float(books[L["is_cold"].to_numpy()[lids]].sum())}

    # ---- counterfactual simulation --------------------------------------------
    def simulate(self, policy: str, n_sessions: Optional[int] = None, weights: Optional[Dict[str, float]] = None, seed: int = 7, record_history: bool = True) -> Dict[str, Any]:
        """Replays identical sessions under `policy`. Ranking uses the learned models; outcomes use the data-generating
        funnel (oracle) with position-dependent examination, expected-value accounting and inventory depletion."""
        cfg = self.cfg
        n_sessions = n_sessions or cfg.sim.n_sessions
        scale = float(cfg.sim.traffic_scale)
        rng = np.random.default_rng(seed)
        supply, dual = self.fs.supply0.copy(), self.dual0.clone()
        remaining = supply.inventory.astype(float).copy()
        L, U = self.fs.L, self.fs.U
        nL = len(L)
        sold, exposure = np.zeros(nL), np.zeros(nL)
        tot = dict(clicks=0.0, books=0.0, cancels=0.0, completed=0.0, gmv=0.0, net_margin=0.0, ad_revenue=0.0, imps=0.0)
        lat = []
        for s in range(n_sessions):
            u = int(rng.integers(0, len(U)))
            hour, lead, wk = float(rng.choice([8, 9, 12, 13, 17, 18, 19, 20, 21, 22]) + rng.random()), float(min(30, rng.exponential(7))), bool(rng.random() < 0.3)
            supply.inventory = np.ceil(remaining - 1e-9)
            req = RankRequest(user_id=u, hour=hour, lead_days=lead, weekend=wk, weights=weights or {}, policy=policy, update_duals=True)
            res = self.rank(req, supply, dual)
            lat.append(res["latency_ms"]["total"])
            items = res["items"]
            if not items: continue
            lids = np.array([it["listing_id"] for it in items]); slots = np.arange(1, len(items) + 1)
            raw = compute_pair_raw(U, L, np.full(len(lids), u), lids, hour, lead, float(wk))
            T = true_funnel(raw, L, lids, np.full(len(lids), U["repeat_prop"].iat[u]))
            ex = exam_prob(slots, cfg.data.exam_alpha)
            clicks = ex * T["p_click"] * scale
            books = clicks * T["p_book"]
            cap = np.minimum(1.0, remaining[lids] / np.maximum(books, 1e-9))  # cannot sell more than remaining units
            clicks, books = clicks * cap, books * cap
            canc, comp = books * T["p_cancel"], books * (1 - T["p_cancel"])
            take, sub, ful = (L[c].to_numpy()[lids] for c in ("take_rate", "subsidy", "fulfillment_cost"))
            tot["clicks"] += clicks.sum(); tot["books"] += books.sum(); tot["cancels"] += canc.sum(); tot["completed"] += comp.sum()
            tot["gmv"] += (comp * T["gmv_mean"]).sum(); tot["net_margin"] += (comp * (T["gmv_mean"] * take - sub - ful) - 0.2 * ful * canc).sum()
            tot["ad_revenue"] += sum(it["ad_cpc"] * c for it, c in zip(items, clicks) if it["is_ad"]); tot["imps"] += scale * len(items)
            np.add.at(sold, lids, books); remaining[lids] = np.maximum(0.0, remaining[lids] - books)
            np.add.at(exposure, lids, ex)
        inv0 = self.fs.supply0.inventory
        distressed = self.fs.supply0.hours_to_expiry < cfg.liquidity.distress_hours
        cold = L["is_cold"].to_numpy()
        fill = np.minimum(sold, inv0).sum() / inv0.sum()
        out = {
            "policy": policy, "n_sessions": n_sessions, "traffic_scale": scale, "gmv": tot["gmv"], "net_margin": tot["net_margin"] + 0.0,
            "ad_revenue": tot["ad_revenue"], "cancel_rate": tot["cancels"] / max(1e-9, tot["books"]), "fill_rate": float(fill),
            "distressed_fill_rate": float(np.minimum(sold, inv0)[distressed].sum() / inv0[distressed].sum()),
            "exposure_gini": gini(exposure), "cold_start_exposure_share": float(exposure[cold].sum() / max(1e-9, exposure.sum())),
            "catalog_coverage": float((exposure > 0).mean()), "ctr": tot["clicks"] / max(1e-9, tot["imps"]), "bookings": tot["books"],
            "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95)),
        }
        if record_history:
            out["dual_history"] = dual.history
        out["_exposure"] = exposure
        return out


def gini(x: np.ndarray) -> float:
    """Gini coefficient of a non-negative vector (0 = perfectly equal exposure)."""
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() <= 0: return 0.0
    n = len(x); cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)
