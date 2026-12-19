"""Unified real-time cart cross-sell orchestrator: retrieval -> ranking -> rules -> optional VLM stylist."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.dataset import Corpus, build_stock, load_corpus
from src.engine.rules_engine import BOPIS, SHIP, RuleParams, RulesEngine
from src.engine.vlm_stylist import VLMStylist
from src.models.co_visitation import CoVisitationGraph
from src.models.ranker import AttachRanker, bridges_free_shipping, build_features, final_score
from src.models.retrieval import HybridRetriever
from src.models.sasrec import load_sasrec
from src.models.visual_compat import VisualCompat
from src.utils.device import get_device, get_logger
from src.utils.paths import METRIC_DIR, MODEL_DIR, load_config

log = get_logger("engine")


class RequestError(ValueError):
    """Invalid request payload (maps to HTTP 400)."""


def artifacts_ready() -> bool:
    """True when every trained artifact needed for inference exists."""
    need = ["co_visitation.npz", "category_prior.npz", "visual_compat.pt", "sasrec.pt", "ranker.json", "ranker.iso.pkl"]
    return all((MODEL_DIR / n).exists() for n in need)


class CartCrossSellPipeline:
    """Loads all artifacts once and serves cart recommendations."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.device = get_device()
        self.corpus: Corpus = load_corpus(self.cfg)
        self.cat = self.corpus.cat
        z = np.load(MODEL_DIR / "category_prior.npz")
        self.prior, self.lift = z["prior"], z["lift"]
        graph = CoVisitationGraph.load(MODEL_DIR / "co_visitation.npz", self.cfg["co_visitation"])
        sasrec = load_sasrec(MODEL_DIR / "sasrec.pt", self.device)
        visual = VisualCompat.load(MODEL_DIR / "visual_compat.pt", self.device)
        self.retriever = HybridRetriever(self.cat, graph, sasrec, visual, self.cfg, self.device)
        self.ranker = AttachRanker.load(MODEL_DIR / "ranker", self.cfg)
        stock, self.locations = build_stock(self.corpus, self.cfg)
        self.stock = stock
        self.rules = RulesEngine(self.cat, stock, self.locations)
        self.stylist = VLMStylist(self.cfg, self.cat.df)
        self.stores = list(self.cfg["data"]["stores"])
        self.load_report = {"co_visitation": True, "sasrec": True, "visual_compat": True, "ranker": self.ranker.model is not None,
                            "faiss_indices": 2, "faiss_vectors": {"sasrec": int(self.retriever.sas_index.ntotal),
                                                                 "visual": int(self.retriever.vis_index.ntotal)}}
        self.recommend(["SKU_0000"], SHIP, None, 75.0, 3, False)  # warm-up (CUDA kernels, FAISS)

    # ------------------------------------------------------------------ helpers
    def _ids(self, skus: list[str]) -> list[int]:
        if not skus:
            raise RequestError("cart_skus must be a non-empty list")
        bad = [s for s in skus if s not in self.cat.sku2id]
        if bad:
            raise RequestError(f"unknown SKU(s): {bad[:5]}")
        return [self.cat.sku2id[s] for s in dict.fromkeys(skus)]

    def rule_defaults(self) -> RuleParams:
        r = self.cfg["rules"]
        return RuleParams(max_price_ratio=r["max_price_ratio"], max_per_l2=r["max_per_l2"])

    # ------------------------------------------------------------------ main entry
    def recommend(self, cart_skus: list[str], fulfillment_mode: str = SHIP, store_id: str | None = None,
                  free_shipping_threshold: float | None = None, top_k: int | None = None, use_vlm_stylist: bool = False,
                  rule_overrides: dict[str, Any] | None = None, debug: bool = False,
                  trace: bool = False) -> dict[str, Any]:
        """Real-time cross-sell for a cart. Raises :class:`RequestError` on invalid input."""
        t_start = time.perf_counter()
        cat, rc = self.cat, self.cfg
        cart = self._ids(cart_skus)
        mode = (fulfillment_mode or SHIP).upper()
        if mode not in (SHIP, BOPIS):
            raise RequestError("fulfillment_mode must be SHIP_TO_HOME or BOPIS")
        if mode == BOPIS and store_id not in self.stores:
            raise RequestError(f"store_id must be one of {self.stores} for BOPIS")
        thr = float(free_shipping_threshold if free_shipping_threshold is not None else rc["rules"]["default_threshold"])
        k = int(top_k or rc["rules"]["top_k"])
        if not 1 <= k <= 20 or thr < 0:
            raise RequestError("top_k must be in [1, 20] and free_shipping_threshold >= 0")
        params = self.rule_defaults()
        for key, val in (rule_overrides or {}).items():
            if hasattr(params, key):
                setattr(params, key, val)
        total = float(cat.price[cart].sum())

        t0 = time.perf_counter()
        cand = self.retriever.retrieve(cart)
        X = build_features(cat, cart, cand, thr, self.prior)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        prob = self.ranker.predict(X)
        price, margin = cat.price[cand.ids], cat.margin[cand.ids]
        bridge = bridges_free_shipping(price, total, thr)
        score = final_score(prob, price, margin, bridge, rc["ranker"]["alpha"], rc["ranker"]["beta"])
        order = np.argsort(-score)[: rc["retrieval"]["n_ranked"]]
        ranking_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        ranked_ids = [int(cand.ids[j]) for j in order]
        res = self.rules.apply(ranked_ids, [float(score[j]) for j in order], cart, mode, store_id, thr, k, params,
                               n_retrieved=len(cand.ids))
        rules_ms = (time.perf_counter() - t0) * 1000

        pos = {int(i): j for j, i in enumerate(cand.ids)}
        items = []
        for i in res.final:
            j = pos[i]
            row = cat.df.iloc[i]
            items.append({
                "sku_id": row["sku_id"], "title": row["title"], "brand": row["brand"], "category_l2": row["category_l2"],
                "category_l3": row["category_l3"], "color": row["color"], "style_tag": row["style_tag"],
                "price": float(price[j]), "margin_pct": float(margin[j]), "image_path": row["image_path"],
                "attach_prob": round(float(prob[j]), 5), "score": round(float(score[j]), 5),
                "expected_aov_lift": round(float(prob[j] * price[j]), 4),
                "expected_margin_lift": round(float(prob[j] * price[j] * margin[j]), 4),
                "bridges_free_shipping": bool(bridge[j]), "retrieval_sources": cand.sources[j],
                "store_stock": self.rules.store_stock(i, store_id) if mode == BOPIS else None,
                "vlm_styling_rationale": None})
        probs = np.array([it["attach_prob"] for it in items])
        exp_aov = float(sum(it["expected_aov_lift"] for it in items))
        kpis = {"cart_total": round(total, 2), "distance_to_free_shipping": round(max(0.0, thr - total), 2),
                "projected_new_aov": round(total + exp_aov, 2), "expected_aov_lift": round(exp_aov, 2),
                "expected_attach_rate": round(float(1 - np.prod(1 - probs)) if len(probs) else 0.0, 4),
                "expected_margin_lift": round(float(sum(it["expected_margin_lift"] for it in items)), 2)}

        t0 = time.perf_counter()
        styling = None
        if use_vlm_stylist and items:
            styling = self.stylist.style([cat.df.at[i, "sku_id"] for i in cart], [it["sku_id"] for it in items])
            for it in items:
                it["vlm_styling_rationale"] = styling["item_explanations"].get(it["sku_id"])
        vlm_ms = (time.perf_counter() - t0) * 1000

        out: dict[str, Any] = {
            "cart_skus": [cat.df.at[i, "sku_id"] for i in cart], "fulfillment_mode": mode, "store_id": store_id,
            "free_shipping_threshold": thr, "top_k": k, "recommendations": items, "kpis": kpis, "funnel": res.funnel,
            "audit_log": res.audit, "styling": {k2: v for k2, v in (styling or {}).items() if k2 != "item_explanations"} or None,
            "latency_ms": {"retrieval_ms": round(retrieval_ms, 2), "ranking_ms": round(ranking_ms, 2),
                           "rules_ms": round(rules_ms, 2), "vlm_ms": round(vlm_ms, 2),
                           "total_ms": round((time.perf_counter() - t_start) * 1000, 2)}}
        if trace:  # full stage trace used by src/flows.py
            out["trace"] = {
                "candidate_skus": [cat.df.at[int(i), "sku_id"] for i in cand.ids], "candidate_sources": cand.sources,
                "ranked_skus": [cat.df.at[i, "sku_id"] for i in ranked_ids], "ranked_probs": [float(prob[j]) for j in order],
                "ranked_bridges": [bool(bridge[j]) for j in order],
                "source_counts": {n: int(sum(n in s_ for s_ in cand.sources)) for n in ("PMI/Swing", "SASRec", "VisualCompat")},
                "multi_source": int(sum(len(s_) > 1 for s_ in cand.sources))}
        if debug:
            out["ranked_top"] = [{"sku_id": cat.df.at[i, "sku_id"], "title": cat.df.at[i, "title"], "score": float(score[j]),
                                  "attach_prob": float(prob[j]), "price": float(price[j])} for i, j in
                                 ((int(cand.ids[j]), j) for j in order[:25])]
        return out

    # ------------------------------------------------------------------ VLM explain / catalog / graph explorer
    def explain(self, cart_skus: list[str], candidate_sku: str) -> dict[str, Any]:
        """Multimodal compatibility audit for one cart + candidate pair (VLM when reachable, else fallback)."""
        cart = self._ids(cart_skus)
        self._ids([candidate_sku])
        res = self.stylist.style([self.cat.df.at[i, "sku_id"] for i in cart], [candidate_sku])
        return {"cart_skus": cart_skus, "candidate_sku": candidate_sku,
                "headline": res["headline"], "explanation": res["item_explanations"].get(candidate_sku),
                "visual_harmony_score": res["visual_harmony_score"], "source": res["source"],
                "latency_ms": round(res["latency_ms"], 1)}

    def catalog_search(self, q: str = "", l1: str | None = None, l3: str | None = None, style: str | None = None,
                       max_price: float | None = None, store_id: str | None = None, limit: int = 50,
                       include_inventory: bool = False) -> list[dict[str, Any]]:
        """Filter the catalog; optionally attach per-location stock."""
        df = self.cat.df
        m = np.ones(len(df), bool)
        if q:
            m &= df["title"].str.contains(q, case=False, regex=False) | df["sku_id"].str.contains(q, case=False, regex=False)
        if l1:
            m &= (df["category_l1"] == l1).to_numpy()
        if l3:
            m &= (df["category_l3"] == l3).to_numpy()
        if style:
            m &= (df["style_tag"] == style).to_numpy()
        if max_price is not None:
            m &= (df["price"] <= max_price).to_numpy()
        if store_id:
            if store_id not in self.locations:
                raise RequestError(f"unknown store_id {store_id}")
            m &= self.stock[:, self.locations.index(store_id)] > 0
        cols = ["sku_id", "title", "brand", "category_l1", "category_l2", "category_l3", "color", "style_tag", "price", "margin_pct", "size_options", "image_path"]
        rows = []
        for i in np.where(m)[0][:limit]:
            r = {c: (df.at[i, c].item() if hasattr(df.at[i, c], "item") else df.at[i, c]) for c in cols}
            if include_inventory or store_id:
                r["inventory"] = {l: int(self.stock[i, j]) for j, l in enumerate(self.locations)}
            rows.append(r)
        return rows

    def neighbors(self, anchor_sku: str, k: int = 8) -> dict[str, list[dict[str, Any]]]:
        """Neighbours of one SKU under SASRec, PMI, Swing and Visual compatibility embeddings."""
        a = self._ids([anchor_sku])[0]
        d = self.retriever.dense_signals([a])
        out = {}
        for name, key in (("SASRec", "sasrec"), ("PMI", "pmi"), ("Swing", "swing"), ("VisualCompat", "visual")):
            s = d[key].astype(np.float64).copy()
            s[a] = -np.inf
            top = np.argsort(-s)[:k]
            out[name] = [{"sku_id": self.cat.df.at[i, "sku_id"], "title": self.cat.df.at[i, "title"],
                          "category_l3": self.cat.df.at[i, "category_l3"], "score": float(s[i]),
                          "image_path": self.cat.df.at[i, "image_path"]} for i in top if s[i] > 0 or key in ("sasrec", "visual")]
        return out

    def metrics(self) -> dict[str, Any]:
        p = METRIC_DIR / "eval_metrics.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def health(self) -> dict[str, Any]:
        from src.utils.device import gpu_info
        return {**gpu_info(), "models_loaded": self.load_report, "faiss_index_count": self.load_report["faiss_indices"],
                "vlm": self.stylist.status(), "catalog_size": self.cat.n}


def build_scenarios(cat_df: Any) -> list[dict[str, Any]]:
    """One-click demo carts derived from the live catalog (prices drive the labels)."""
    def pick(l3: str, style: str | None, target: float) -> str:
        d = cat_df[cat_df["category_l3"] == l3]
        if style:
            d = d[d["style_tag"] == style] if (d["style_tag"] == style).any() else d
        return str(d.iloc[(d["price"] - target).abs().argsort().iloc[0]]["sku_id"])
    price = dict(zip(cat_df["sku_id"], cat_df["price"]))
    out = []
    s1 = [pick("Blazer", "Smart Casual", 62)]
    t1 = sum(price[s] for s in s1)
    out.append({"name": f"Smart Casual Blazer Cart - ${t1:.0f} (${max(0, 75 - t1):.0f} away from Free Shipping)",
                "cart_skus": s1, "mode": SHIP, "store": None, "threshold": 75.0})
    s2 = [pick("Wireless Mouse", "Tech", 30), pick("Laptop Sleeve", "Tech", 30)]
    out.append({"name": f"BOPIS Store #102 Tech Setup - ${sum(price[s] for s in s2):.0f}", "cart_skus": s2, "mode": BOPIS,
                "store": "STORE_102", "threshold": 75.0})
    s3 = [pick("Maxi Dress", "Boho", 70), pick("Sandals", "Boho", 40)]
    out.append({"name": f"Boho Weekend Outfit - ${sum(price[s] for s in s3):.0f}", "cart_skus": s3, "mode": SHIP,
                "store": None, "threshold": 150.0})
    s4 = [pick("Espresso Machine", "Minimalist", 150)]
    out.append({"name": f"Espresso Morning Ritual - ${sum(price[s] for s in s4):.0f}", "cart_skus": s4, "mode": SHIP,
                "store": None, "threshold": 200.0})
    return out
