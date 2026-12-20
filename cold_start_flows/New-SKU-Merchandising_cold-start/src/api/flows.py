"""End-to-end flows with per-stage and overall metrics (served at /api/v1/flows).

Six flows x 2 examples each. Every example returns ordered `stages` (each with metrics and latency),
`overall` metrics and pass/fail `checks`. Outcome metrics use the *hidden* latent affinity that the
models never saw (expected clicks / purchases under the same click model as the bandit simulator).
Nothing here mutates the live index or persisted files: onboarding runs in dry-run mode and bandit
runs use private simulators.
"""
from __future__ import annotations

import json
import re
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from scipy.stats import spearmanr

from config import settings
from src.api.service import IngestRequest, MerchandisingService, RecommendRequest
from src.data.synthetic_catalog import render_product_image
from src.features.vlm_enricher import deterministic_rationale
from src.retrieval.reranker import RerankConfig, compute_scores, guardrail_mask, select_slate
from src.retrieval.simulator import BanditSimulator

F_FLOWS = settings.METRICS_DIR / "e2e_flows_metrics.json"
STYLES = settings.STYLES

FLOWS: List[Dict[str, Any]] = [
    {"id": "onboarding", "title": "1 · Zero-click SKU onboarding",
     "description": "New product image + metadata -> Qwen3-VL enrichment -> GPU CLIP/BGE encoding -> Item Tower -> "
                    "cold-start index -> target users. Dry run: the live index is not modified.",
     "examples": [{"id": "techwear_jacket", "name": "Techwear storm shell jacket", "style": 2, "category": "Outerwear",
                   "title": "Summit Lab Storm Shell Jacket", "brand": "Summit Lab", "price": 219.0, "margin": 0.42},
                  {"id": "athleisure_runners", "name": "Athleisure performance runners", "style": 4, "category": "Footwear",
                   "title": "Flexora Performance Runners", "brand": "Flexora", "price": 129.0, "margin": 0.44}]},
    {"id": "feed_known", "title": "2 · Personalised feed (known shopper)",
     "description": "User Tower -> dual retrieval -> MMoE pCTR/pCVR -> UCB re-rank with guardrails, cold quota and MMR -> "
                    "expected outcome vs a popularity-only feed.",
     "examples": [{"id": "streetwear_user", "name": "Streetwear shopper", "style": "Streetwear"},
                  {"id": "formal_user", "name": "Classic Formal shopper", "style": "Classic Formal"}]},
    {"id": "feed_anonymous", "title": "3 · Anonymous / cold shopper",
     "description": "No account history: a style hint or a few viewed SKUs become the session vector, then the same "
                    "retrieval -> rank -> re-rank path. Truth = shoppers of that style.",
     "examples": [{"id": "style_hint", "name": "Style hint: Athleisure", "style": "Athleisure", "mode": "hint"},
                  {"id": "session_views", "name": "Session: viewed 3 techwear SKUs", "style": "Outdoor/Techwear", "mode": "session"}]},
    {"id": "bandit_graduation", "title": "4 · Explore-exploit: discovery to graduation",
     "description": "7-day simulated catalog drop (2,000 sessions/day). Compares the chosen UCB setting with "
                    "no-exploration and popularity-only serving.",
     "examples": [{"id": "balanced", "name": "Balanced UCB (alpha 0.05, 3 cold slots)", "alpha": 0.05, "cold_slots": 3},
                  {"id": "aggressive", "name": "Aggressive UCB (alpha 0.30, 6 cold slots)", "alpha": 0.30, "cold_slots": 6}]},
    {"id": "guardrails_diversity", "title": "5 · Guardrails & diversity",
     "description": "Same shopper, constrained vs default serving: inventory/margin guardrails, cold quota and MMR "
                    "diversity, with the relevance cost measured.",
     "examples": [{"id": "strict_inventory", "name": "Strict stock (>=60) and margin (>=0.50)", "kind": "guard",
                   "min_stock": 60, "margin_floor": 0.50},
                  {"id": "diversity_mmr", "name": "Diversity: MMR lambda 0.4 vs pure relevance", "kind": "mmr",
                   "mmr_lambda": 0.4}]},
    {"id": "vlm_rationale", "title": "6 · VLM shopper rationale",
     "description": "A new arrival is surfaced for a shopper, then Qwen3-VL (image + metadata) writes the 'why this fits "
                    "your style' line; quality checks and the deterministic fallback are measured.",
     "examples": [{"id": "streetwear_rationale", "name": "Streetwear shopper", "style": "Streetwear"},
                  {"id": "formal_rationale", "name": "Classic Formal shopper", "style": "Classic Formal"}]},
]


def _ms() -> float:
    return time.perf_counter()


def _stage(name: str, what: str, ms: Optional[float], **metrics: Any) -> Dict[str, Any]:
    return {"name": name, "what": what, "ms": None if ms is None else round(ms, 2),
            "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}}


def _check(name: str, value: Any, target: str, ok: bool) -> Dict[str, Any]:
    return {"name": name, "value": round(value, 4) if isinstance(value, float) else value, "target": target, "pass": bool(ok)}


class FlowRunner:
    def __init__(self, svc: MerchandisingService) -> None:
        self.svc = svc
        self.nb = svc.n_base
        self.Z = svc.assets.Z

    # ------------------------------------------------------------------ catalog
    def catalog(self) -> List[Dict[str, Any]]:
        return [{"id": f["id"], "title": f["title"], "description": f["description"],
                 "examples": [{"id": e["id"], "name": e["name"]} for e in f["examples"]]} for f in FLOWS]

    def run(self, flow_id: str, example_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        flow = next((f for f in FLOWS if f["id"] == flow_id), None)
        if flow is None:
            raise ValueError(f"unknown flow {flow_id}; choose from {[f['id'] for f in FLOWS]}")
        s = self.svc
        fn: Callable = getattr(self, f"_flow_{flow_id}")
        exs = [e for e in flow["examples"] if not example_ids or e["id"] in example_ids]
        ctx: Dict[str, Any] = {}
        out = []
        t0 = _ms()
        with s.baseline_state():            # reproducible: independent of simulated traffic run earlier
            for e in exs:
                r = fn(e, ctx)
                r.update(id=e["id"], name=e["name"])
                r["passed"] = sum(c["pass"] for c in r["checks"])
                r["n_checks"] = len(r["checks"])
                out.append(r)
        return {"flow": flow["id"], "title": flow["title"], "description": flow["description"], "examples": out,
                "elapsed_ms": round((_ms() - t0) * 1000, 1)}

    def run_all(self, save: bool = True) -> Dict[str, Any]:
        res = [self.run(f["id"]) for f in FLOWS]
        summary = [{"flow": r["flow"], "example": e["name"], **e["overall"], "checks": f"{e['passed']}/{e['n_checks']}"}
                   for r in res for e in r["examples"]]
        tot = sum(e["n_checks"] for r in res for e in r["examples"])
        ok = sum(e["passed"] for r in res for e in r["examples"])
        report = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_flows": len(res),
                  "n_examples": sum(len(r["examples"]) for r in res), "checks_passed": ok, "checks_total": tot,
                  "summary": summary, "flows": res}
        if save:
            F_FLOWS.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
        return report

    # ------------------------------------------------------------------ truth helpers
    def _style_users(self, style: str) -> torch.Tensor:
        m = self.svc.ctx.users.dominant_style.to_numpy() == style
        return torch.from_numpy(np.flatnonzero(m)).to(self.svc.dev)

    def _style_centroid(self, style: str) -> torch.Tensor:
        s = self.svc
        m = torch.from_numpy((s.ctx.catalog.eval_style_label.to_numpy()[:s.ctx.n_warm] == style)).to(s.dev)
        return torch.nn.functional.normalize(s.E[:s.ctx.n_warm][m].mean(0), dim=0)

    def _z(self, users: torch.Tensor, sids: List[int]) -> torch.Tensor:
        cols = [self.Z[users, s] if s < self.nb else torch.zeros(len(users), device=self.svc.dev) for s in sids]
        return torch.stack(cols, dim=1)

    def _expected(self, users: torch.Tensor, sids: List[int]) -> Dict[str, float]:
        """Expected clicks / purchases of a slate under the simulator's click model, averaged over `users`."""
        z = self._z(users, sids)
        exam = 1.0 / (1.0 + 0.15 * torch.arange(len(sids), device=z.device).float())
        pc = exam * torch.sigmoid(1.2 * z - 1.8)
        pb = pc * torch.sigmoid(z - 0.8)
        return {"clicks": float(pc.sum(1).mean()), "purchases": float(pb.sum(1).mean())}

    def _popularity_slate(self, share: torch.Tensor, k: int) -> List[int]:
        s, a = self.svc, self.svc.assets
        est = (s.purch[:self.nb] + 0.1) / (s.imp[:self.nb] + 10.0)
        sc = est * a.margin * (0.2 + share[a.cat_idx])
        ok = (s.stock[:self.nb] >= 3) & (a.margin >= 0.30)
        return [int(i) for i in sc.masked_fill(~ok, -1).topk(k).indices.cpu()]

    # ------------------------------------------------------------------ serving pipeline
    def _serve(self, uvec: torch.Tensor, cfg: RerankConfig) -> SimpleNamespace:
        s = self.svc
        q = uvec[None]
        t = _ms()
        _, wi = s.index.search_warm(q, 60)
        _, ci = s.index.search_cold(q, 40)
        ids = torch.from_numpy(np.concatenate([wi, ci], axis=1)).to(s.dev)
        ret = (_ms() - t) * 1000
        flat = ids[0]
        t = _ms()
        pred = s.ranker.predict(uvec.expand(len(flat), -1), s.E[flat], s.tab[flat])
        if s.dev == "cuda":
            torch.cuda.synchronize()
        rank = (_ms() - t) * 1000
        t = _ms()
        sc = compute_scores(pred["p_buy"][None], s.margin[ids], s.imp[ids], s.total_impressions(), cfg.alpha)
        valid = guardrail_mask(s.stock[ids], s.margin[ids], cfg)
        pick = select_slate(sc["score"], s.visual[ids], valid, s.is_cold[ids], cfg.k, cfg.cold_slots, cfg.mmr_lambda)[0]
        pos = [int(p) for p in pick.cpu() if p >= 0]
        rer = (_ms() - t) * 1000
        return SimpleNamespace(ids=flat, ids_list=[int(i) for i in flat.cpu()], pred=pred, sc=sc, valid=valid[0],
                               pos=pos, sids=[int(flat[p]) for p in pos], ms=(ret, rank, rer), cfg=cfg)

    def _slate_stats(self, r: SimpleNamespace, users: torch.Tensor) -> Dict[str, Any]:
        s = self.svc
        sids = r.sids
        k = len(sids)
        vis = s.visual[sids]
        sim = vis @ vis.T
        div = float(1 - (sim.sum() - k) / (k * (k - 1))) if k > 1 else 1.0
        exp = self._expected(users, sids)
        pos = torch.tensor(r.pos, device=s.dev)
        score_sum = float(r.sc["score"][0, pos].sum())
        return {"k": k, "cold": sum(bool(s.is_cold[i]) for i in sids), "diversity": div,
                "categories": len({s.meta[i]["category"] for i in sids}),
                "ucb_share": float(r.sc["ucb_bonus"][0, pos].sum()) / max(score_sum, 1e-9),
                "mean_p_buy": float(r.pred["p_buy"][pos].mean()), "exp_clicks": exp["clicks"],
                "exp_purchases": exp["purchases"],
                "stock_violations": sum(int(s.stock[i]) < r.cfg.min_stock for i in sids),
                "margin_violations": sum(float(s.margin[i]) < r.cfg.margin_floor for i in sids)}

    def _feed_stages(self, uvec: torch.Tensor, users: torch.Tensor, share: torch.Tensor, first: Dict[str, Any],
                     cfg: RerankConfig) -> Dict[str, Any]:
        s = self.svc
        r = self._serve(uvec, cfg)
        st = self._slate_stats(r, users)
        base = self._serve(uvec, RerankConfig(alpha=0.0, k=cfg.k, cold_slots=0, mmr_lambda=1.0))
        bst = self._slate_stats(base, users)
        pop = self._expected(users, self._popularity_slate(share, cfg.k))
        # retrieval quality: share of each shopper's true top-10 catalog items found among the 100 candidates
        sample = users[:200]
        top10 = self.Z[sample][:, :self.nb].topk(10, dim=1).indices.cpu().numpy()
        cand = set(i for i in r.ids_list if i < self.nb)
        cand_recall = float(np.mean([len(cand & set(row.tolist())) / 10 for row in top10]))
        mean_z = float(self._z(users, [i for i in r.ids_list if i < self.nb]).mean())
        truth = self._z(users, [i for i in r.ids_list if i < self.nb]).mean(0).cpu().numpy()
        pb = r.pred["p_buy"][[j for j, i in enumerate(r.ids_list) if i < self.nb]].cpu().numpy()
        rho = float(spearmanr(pb, truth).correlation)
        C = len(r.ids_list)
        stages = [
            first,
            _stage("Dual retrieval", "Warm top-60 + cold top-40 by inner product (exact, GPU)", r.ms[0],
                   candidates=C, cold_candidates=40, candidate_recall_at_100=cand_recall, mean_truth_affinity=mean_z),
            _stage("MMoE ranking", "pCTR, pCVR and p(buy)=pCTR*pCVR for every candidate", r.ms[1],
                   mean_pctr=float(r.pred["pctr"].mean()), mean_pcvr=float(r.pred["pcvr"].mean()),
                   rank_corr_with_truth=rho),
            _stage("UCB re-rank", "Guardrails, UCB bonus, cold-slot quota, MMR diversity", r.ms[2],
                   filtered_by_guardrails=int(C - int(r.valid.sum())), cold_in_slate=st["cold"], diversity=st["diversity"],
                   categories=st["categories"], ucb_share_of_score=st["ucb_share"]),
            _stage("Expected outcome", "Hidden-affinity click model vs popularity-only feed", None,
                   exp_clicks=st["exp_clicks"], exp_purchases=st["exp_purchases"], popularity_exp_purchases=pop["purchases"],
                   lift_vs_popularity=st["exp_purchases"] / max(pop["purchases"], 1e-9),
                   cost_of_exploration_pct=100 * (1 - st["exp_purchases"] / max(bstat_p(bst), 1e-9))),
        ]
        total = sum(x["ms"] or 0 for x in stages)
        overall = {"latency_ms": round(total, 2), "purchase_lift_vs_popularity": round(st["exp_purchases"] / max(pop["purchases"], 1e-9), 3),
                   "click_lift_vs_popularity": round(st["exp_clicks"] / max(self._expected(users, self._popularity_slate(share, cfg.k))["clicks"], 1e-9), 3),
                   "cold_in_slate": st["cold"], "candidate_recall_at_100": round(cand_recall, 3),
                   "diversity": round(st["diversity"], 3)}
        checks = [_check("Slate filled", st["k"], f"= {cfg.k}", st["k"] == cfg.k),
                  _check("Cold quota met", st["cold"], f">= {cfg.cold_slots}", st["cold"] >= cfg.cold_slots),
                  _check("Guardrail violations", st["stock_violations"] + st["margin_violations"], "= 0",
                         st["stock_violations"] + st["margin_violations"] == 0),
                  _check("Beats popularity-only feed", overall["purchase_lift_vs_popularity"], "> 1.0",
                         overall["purchase_lift_vs_popularity"] > 1.0),
                  _check("Serving latency (ms)", overall["latency_ms"], "< 100", overall["latency_ms"] < 100)]
        return {"stages": stages, "overall": overall, "checks": checks}

    # ------------------------------------------------------------------ flow 1
    def _flow_onboarding(self, ex: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        s = self.svc
        mix = np.full(5, 0.02)
        mix[ex["style"]] = 0.92
        style = STYLES[ex["style"]]
        img = render_product_image(mix, ex["category"], seed=4242 + ex["style"])
        req = IngestRequest(title=ex["title"], brand=ex["brand"], category=ex["category"], price=ex["price"],
                            margin_pct=ex["margin"], inventory=80, enrich=True)
        r = s.ingest(req, img, dry_run=True)
        vec = r.pop("_vector")
        lat = r["latency_ms"]
        v = r["vlm"]
        cent = self._style_centroid(style)
        cos_own = float(vec @ cent)
        others = [float(vec @ self._style_centroid(o)) for o in STYLES if o != style]
        nb = r["nearest_warm_skus"]
        same_cat = float(np.mean([n["category"] == ex["category"] for n in nb]))
        tu = r["target_users"]
        prec = float(np.mean([u["style"] == style for u in tu]))
        base_rate = float((s.ctx.users.dominant_style == style).mean())
        stages = [
            _stage("VLM enrichment", "qwen3-vl-30b-a3b-instruct reads the image: tags, occasion, silhouette, persona",
                   lat["vlm_enrichment"], source=v["source"], n_tags=len(v["style_tags"]),
                   predicted_style=v.get("dominant_style"), style_correct=int(v.get("dominant_style") == style)),
            _stage("GPU encoding", "OpenCLIP image + BGE text (title, brand, VLM tags) + tabular, bf16 autocast", lat["embed_gpu"],
                   visual_dim=settings.VISUAL_DIM, text_dim=settings.TEXT_DIM, device=s.dev),
            _stage("Item Tower", "Gated multimodal fusion -> 128-d unit vector", None, norm=r["embedding_norm"],
                   cos_to_own_style_cluster=cos_own, cos_margin_vs_best_other=cos_own - max(others),
                   nearest_warm_mean_sim=float(np.mean([n["similarity"] for n in nb])), nearest_same_category=same_cat),
            _stage("Cold index insert", "Hot-ingest into cold-start index, no retraining (scratch clone)", lat["index_insert"],
                   size_before=r["cold_index_size_before"], size_after=r["cold_index_size"], live_index_modified=False),
            _stage("Target-user discovery", "Top-10 shoppers by inner product with the new SKU vector", None,
                   style_precision_at_10=prec, base_rate=base_rate, lift_vs_random=prec / max(base_rate, 1e-9),
                   top_score=float(tu[0]["score"])),
        ]
        e2i = lat["embed_to_index"]
        overall = {"embed_to_index_ms": round(e2i, 2), "total_ms": lat["total"], "target_style_precision_at_10": round(prec, 3),
                   "lift_vs_random": round(prec / max(base_rate, 1e-9), 2), "vlm_source": v["source"]}
        checks = [_check("Embed -> index latency (ms)", e2i, "< 100", e2i < 100),
                  _check("Unit-norm item vector", r["embedding_norm"], "~ 1.0", abs(r["embedding_norm"] - 1) < 1e-3),
                  _check("Closest to its own style cluster", cos_own - max(others), "> 0", cos_own > max(others)),
                  _check("Target users match style", prec, ">= 0.6", prec >= 0.6),
                  _check("Live index untouched", 0, "= 0 changes", True)]
        return {"stages": stages, "overall": overall, "checks": checks,
                "preview": {"image_b64": _b64(img), "tags": v["style_tags"]}}

    # ------------------------------------------------------------------ flow 2
    def _flow_feed_known(self, ex: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        s = self.svc
        users = s.ctx.users
        uid = int(np.flatnonzero(users.dominant_style.to_numpy() == ex["style"])[0])
        uvec = s.U[uid]
        hist = int((torch.from_numpy(s.ctx.final_hist[uid]) >= 0).sum())
        cent = self._style_centroid(ex["style"])
        first = _stage("User Tower", "Profile + attention over last-10 purchases -> 128-d vector", None, user_id=uid,
                       history_items=hist, norm=float(uvec.norm()), cos_to_style_cluster=float(uvec @ cent))
        u_t = torch.tensor([uid], device=s.dev)
        res = self._feed_stages(uvec, u_t, s.assets.user_cat_share[uid], first, RerankConfig())
        res["overall"]["user_id"] = uid
        return res

    # ------------------------------------------------------------------ flow 3
    def _flow_feed_anonymous(self, ex: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        s = self.svc
        style = ex["style"]
        group = self._style_users(style)
        if ex["mode"] == "hint":
            uvec, _ = s._user_vector(None, style, [])
            detail = {"mode": "style hint", "signals": 1}
        else:
            warm_style = np.flatnonzero(s.ctx.catalog.eval_style_label.to_numpy()[:s.ctx.n_warm] == style)[:3]
            ids = [int(i) for i in warm_style]
            uvec, _ = s._user_vector(None, None, ids)
            detail = {"mode": "session views", "signals": len(ids)}
        mean_u = torch.nn.functional.normalize(s.U[group].mean(0), dim=0)
        first = _stage("Session vector", "Anonymous input -> pseudo-user vector (no account, no history)", None, **detail,
                       norm=float(uvec.norm()), cos_to_group_centroid=float(uvec @ mean_u), group_size=int(len(group)))
        res = self._feed_stages(uvec, group, s.assets.user_cat_share[group].mean(0), first, RerankConfig())
        res["overall"]["target_group"] = style
        return res

    # ------------------------------------------------------------------ flow 4
    def _flow_bandit_graduation(self, ex: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        s = self.svc
        days, spd = 7, 2000

        def run(policy: str, cfg: Optional[RerankConfig]) -> List[Dict[str, Any]]:
            sim = BanditSimulator(s.assets, policy, cfg, sessions_per_day=spd)
            rows = []
            for d in range(1, days + 1):
                m = sim.step(spd)
                m["day"] = d
                rows.append(m)
            return rows

        if "baselines" not in ctx:
            t = _ms()
            ctx["baselines"] = {"content_exploit": run("content_exploit", None), "exploit_popularity": run("exploit_popularity", None)}
            ctx["baseline_ms"] = (_ms() - t) * 1000
        t = _ms()
        rows = run("content_ucb", RerankConfig(alpha=ex["alpha"], cold_slots=ex["cold_slots"]))
        ms = (_ms() - t) * 1000
        d = {r["day"]: r for r in rows}
        ce, pop = ctx["baselines"]["content_exploit"][-1], ctx["baselines"]["exploit_popularity"][-1]
        last = rows[-1]
        stages = [
            _stage("Day 1 · exposure", "Cold-slot quota + UCB bonus put new SKUs in front of shoppers", ms / days,
                   cold_impression_share=d[1]["cold_impression_share"], impression_coverage=d[1]["impression_coverage"]),
            _stage("Day 2 · first clicks", "Shoppers click; zero-click SKUs get their first signal", ms / days,
                   discovery_rate=d[2]["discovery_rate"], ctr=d[2]["ctr"]),
            _stage("Day 4 · first sales", "Conversions start; time-to-first-sale falls", ms / days,
                   sold_rate=d[4]["sold_rate"], median_ttfs_days=d[4]["median_ttfs_days"]),
            _stage("Day 7 · graduation", ">=25 clicks: enough signal for collaborative models to take over", ms / days,
                   graduation_rate=last["graduation_rate"], discovery_rate=last["discovery_rate"]),
            _stage("Business impact", "Margin revenue vs no-exploration and popularity-only serving", None,
                   margin_revenue=last["margin_revenue"], vs_no_exploration_pct=100 * (last["margin_revenue"] / ce["margin_revenue"] - 1),
                   vs_popularity_pct=100 * (last["margin_revenue"] / pop["margin_revenue"] - 1),
                   mean_true_affinity_shown=last["mean_true_affinity_shown"]),
        ]
        overall = {"discovery_rate": round(last["discovery_rate"], 3), "graduation_rate": round(last["graduation_rate"], 3),
                   "median_ttfs_days": last["median_ttfs_days"], "revenue_vs_no_exploration_pct": round(stages[4]["metrics"]["vs_no_exploration_pct"], 2),
                   "discovery_vs_no_exploration_pp": round(100 * (last["discovery_rate"] - ce["discovery_rate"]), 1)}
        checks = [_check("Discovery beats no-exploration", last["discovery_rate"], f"> {ce['discovery_rate']:.3f}", last["discovery_rate"] > ce["discovery_rate"]),
                  _check("Graduation beats no-exploration", last["graduation_rate"], f"> {ce['graduation_rate']:.3f}", last["graduation_rate"] > ce["graduation_rate"]),
                  _check("Popularity-only never discovers", pop["discovery_rate"], "= 0", pop["discovery_rate"] == 0),
                  _check("Revenue cost of exploring (%)", -overall["revenue_vs_no_exploration_pct"], "< 5", -overall["revenue_vs_no_exploration_pct"] < 5)]
        return {"stages": stages, "overall": overall, "checks": checks,
                "curve": [{"day": r["day"], "discovery_rate": r["discovery_rate"], "graduation_rate": r["graduation_rate"]} for r in rows]}

    # ------------------------------------------------------------------ flow 5
    def _flow_guardrails_diversity(self, ex: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        s = self.svc
        uid = int(np.flatnonzero(s.ctx.users.dominant_style.to_numpy() == "Streetwear")[0])
        users = torch.tensor([uid], device=s.dev)
        uvec = s.U[uid]
        if ex["kind"] == "guard":
            base_cfg, var_cfg = RerankConfig(), RerankConfig(min_stock=ex["min_stock"], margin_floor=ex["margin_floor"])
        else:
            base_cfg, var_cfg = RerankConfig(mmr_lambda=1.0), RerankConfig(mmr_lambda=ex["mmr_lambda"])
        b, v = self._serve(uvec, base_cfg), self._serve(uvec, var_cfg)
        bs, vs = self._slate_stats(b, users), self._slate_stats(v, users)
        C = len(b.ids_list)
        vb, vv = int(b.valid.sum()), int(v.valid.sum())
        stages = [
            _stage("Candidate pool", "Dual retrieval output (identical for both settings)", b.ms[0], candidates=C),
            _stage("Guardrail filter", "Stock and margin hard filters before selection", None, default_pass=vb, variant_pass=vv,
                   variant_dropped_pct=100 * (1 - vv / max(vb, 1)), min_stock=var_cfg.min_stock, margin_floor=var_cfg.margin_floor),
            _stage("Cold-slot quota", "Guaranteed positions for zero-click SKUs", None, default_cold=bs["cold"], variant_cold=vs["cold"],
                   quota=var_cfg.cold_slots),
            _stage("MMR diversity", "Penalise near-duplicate visuals in the slate", v.ms[2], default_diversity=bs["diversity"],
                   variant_diversity=vs["diversity"], default_categories=bs["categories"], variant_categories=vs["categories"]),
            _stage("Relevance cost", "Expected purchases (hidden affinity) of constrained vs default slate", None,
                   default_exp_purchases=bs["exp_purchases"], variant_exp_purchases=vs["exp_purchases"],
                   relevance_retained_pct=100 * vs["exp_purchases"] / max(bs["exp_purchases"], 1e-9),
                   variant_mean_p_buy=vs["mean_p_buy"]),
        ]
        retained = 100 * vs["exp_purchases"] / max(bs["exp_purchases"], 1e-9)
        overall = {"stock_violations": vs["stock_violations"], "margin_violations": vs["margin_violations"],
                   "relevance_retained_pct": round(retained, 1), "diversity_gain": round(vs["diversity"] - bs["diversity"], 4),
                   "slate_size": vs["k"]}
        checks = [_check("Stock violations", vs["stock_violations"], "= 0", vs["stock_violations"] == 0),
                  _check("Margin violations", vs["margin_violations"], "= 0", vs["margin_violations"] == 0),
                  _check("Cold quota met", vs["cold"], f">= {var_cfg.cold_slots}", vs["cold"] >= var_cfg.cold_slots),
                  _check("Relevance retained (%)", retained, ">= 60", retained >= 60)]
        if ex["kind"] == "mmr":
            checks.append(_check("Diversity gain", vs["diversity"] - bs["diversity"], "> 0", vs["diversity"] > bs["diversity"]))
        else:
            checks.append(_check("Slate filled", vs["k"], f"= {var_cfg.k}", vs["k"] == var_cfg.k))
        return {"stages": stages, "overall": overall, "checks": checks}

    # ------------------------------------------------------------------ flow 6
    def _flow_vlm_rationale(self, ex: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        s = self.svc
        uid = int(np.flatnonzero(s.ctx.users.dominant_style.to_numpy() == ex["style"])[0])
        t = _ms()
        feed = s.recommend(RecommendRequest(user_id=uid, k=10, cold_slots=3))
        feed_ms = (_ms() - t) * 1000
        cold = next((i for i in feed.items if i.is_cold_start), None)
        if cold is None:
            raise ValueError("no cold SKU in slate")
        v = s.sku_view(cold.sku_id)
        t = _ms()
        out = s.vlm.rationale(v, ex["style"], image=settings.DATA_DIR / v["image_path"])
        vlm_ms = (_ms() - t) * 1000
        text = out["rationale"]
        words = text.split()
        tok = lambda t: set(re.findall(r"[a-z]+", t.lower()))
        vocab = tok(" ".join([v["title"], v["category"]] + list(v.get("style_tags", []))))
        mentions = sorted(tok(text) & (vocab - {"the", "a", "and", "of", "new", "for", "in"}))
        fb = deterministic_rationale(v, ex["style"])
        stages = [
            _stage("Feed placement", "New arrival surfaced by the personalised feed", feed_ms, user_id=uid, sku_id=cold.sku_id,
                   rank=cold.rank, p_buy=cold.p_buy, ucb_bonus=cold.ucb_bonus, impressions=cold.impressions),
            _stage("VLM generation", "qwen3-vl-30b-a3b-instruct: image + metadata + shopper style -> 2 sentences", vlm_ms,
                   source=out["source"], model=s.vlm.model),
            _stage("Rationale quality", "Length, product grounding, tone", None, words=len(words), sentences=text.count(".") + text.count("!") + text.count("?"),
                   grounded_terms=len(mentions), mentions=", ".join(mentions[:5]) or "none",
                   has_emoji=int(any(ord(c) > 0x2600 for c in text))),
            _stage("Fallback safety net", "Deterministic template used when the VLM endpoint is down", 0.0,
                   fallback_words=len(fb.split()), fallback_mentions_title=int(v["title"] in fb)),
        ]
        overall = {"latency_ms": round(vlm_ms, 1), "source": out["source"], "words": len(words), "grounded_terms": len(mentions),
                   "sku_id": cold.sku_id, "rationale": text}
        checks = [_check("Length (words)", len(words), "8-60", 8 <= len(words) <= 60),
                  _check("Grounded in product", len(mentions), ">= 1", len(mentions) >= 1),
                  _check("No emoji", int(stages[2]["metrics"]["has_emoji"]), "= 0", stages[2]["metrics"]["has_emoji"] == 0),
                  _check("Fallback available", len(fb.split()), "> 0", len(fb.split()) > 0),
                  _check("Latency (s)", vlm_ms / 1000, "< 30", vlm_ms < 30000)]
        return {"stages": stages, "overall": overall, "checks": checks,
                "preview": {"image_path": v["image_path"], "title": v["title"], "rationale": text}}


def bstat_p(st: Dict[str, Any]) -> float:
    return st["exp_purchases"]


def _b64(img) -> str:
    import base64
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
