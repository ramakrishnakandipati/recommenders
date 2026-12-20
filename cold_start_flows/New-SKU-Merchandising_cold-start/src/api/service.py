"""Serving layer shared by the Flask API: models, dual indices, live counters, hot ingestion."""
from __future__ import annotations

import base64
import io
import contextlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pydantic import BaseModel, Field

from config import settings
from src.features.multimodal_encoder import MultimodalEncoder
from src.features.vlm_enricher import VLMEnricher
from src.models import trainer as T
from src.models.multitask_ranker import MMoERanker
from src.retrieval.dual_faiss_index import DualFaissIndex
from src.retrieval.reranker import RerankConfig, compute_scores, guardrail_mask, select_slate
from src.retrieval.simulator import POLICIES, BanditSimulator, SimAssets, build_sim_assets
from src.utils.logger import get_logger

log = get_logger("service")
INGEST_FILE = settings.DATA_DIR / "ingested_skus.json"


# --------------------------------------------------------------------------- schemas
class RecommendRequest(BaseModel):
    user_id: Optional[int] = Field(None, ge=0, description="Known user; omit for an anonymous session")
    style: Optional[str] = Field(None, description="Anonymous style hint (one of the 5 styles)")
    session_sku_ids: List[int] = Field(default_factory=list, description="SKUs viewed in the anonymous session")
    k: int = Field(10, ge=1, le=50)
    alpha: float = Field(0.05, ge=0.0, le=5.0, description="UCB exploration weight")
    cold_slots: int = Field(3, ge=0, le=50)
    mmr_lambda: float = Field(0.7, ge=0.0, le=1.0)
    min_stock: int = Field(3, ge=0)
    margin_floor: float = Field(0.30, ge=0.0, le=1.0)
    include_rationale: bool = False
    rationale_limit: int = Field(3, ge=0, le=10)
    log_impressions: bool = Field(False, description="Count this slate as served impressions")


class RecommendItem(BaseModel):
    rank: int
    sku_id: int
    title: str
    brand: str
    category: str
    price: float
    margin_pct: float
    stock: int
    image_path: str
    is_cold_start: bool
    zero_click: bool
    impressions: int
    clicks: int
    purchases: int
    pctr: float
    pcvr: float
    p_buy: float
    exploit_score: float
    ucb_bonus: float
    score: float
    style_tags: List[str] = []
    rationale: Optional[str] = None
    rationale_source: Optional[str] = None


class RecommendResponse(BaseModel):
    user_id: Optional[int]
    user_style: Optional[str]
    anonymous: bool
    total_impressions: float
    config: Dict[str, Any]
    cold_in_slate: int
    items: List[RecommendItem]
    latency_ms: float


class IngestRequest(BaseModel):
    title: str = Field(..., min_length=2)
    brand: str = "New Label"
    category: str
    description: str = ""
    price: float = Field(..., gt=0)
    margin_pct: float = Field(0.4, ge=0, le=1)
    inventory: int = Field(50, ge=0)
    image_base64: Optional[str] = None
    enrich: bool = Field(True, description="Run VLM visual-attribute enrichment first")
    style_tags: List[str] = Field(default_factory=list, description="Used when enrich=false")


class SimulateRequest(BaseModel):
    steps: int = Field(2000, ge=1, le=200000, description="Number of shopper sessions to simulate")
    policy: str = "content_ucb"
    alpha: float = Field(0.05, ge=0.0, le=5.0)
    cold_slots: int = Field(3, ge=0, le=50)
    mmr_lambda: float = Field(0.7, ge=0.0, le=1.0)
    reset: bool = False


class RationaleRequest(BaseModel):
    sku_id: int
    user_id: Optional[int] = None
    style: Optional[str] = None


def decode_image(b64: str) -> Image.Image:
    if "," in b64[:64]:
        b64 = b64.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


class NotFound(Exception):
    pass


# --------------------------------------------------------------------------- service
class MerchandisingService:
    def __init__(self, persist: bool = True, load_encoder: bool = True) -> None:
        t0 = time.time()
        self.persist = persist
        self.dev = settings.get_device()
        self.lock = threading.RLock()
        self.ctx = T.load_context(self.dev)
        self.tower = T.load_two_tower(None, self.dev)
        self.ranker = T.load_ranker(self.dev)
        self.E, self.U = T.embed_all(self.tower, self.ctx)
        cat = self.ctx.catalog
        self.n_base = len(cat)
        self.index = DualFaissIndex.load(device=self.dev)
        self.vlm = VLMEnricher()
        self.encoder: Optional[MultimodalEncoder] = None
        if load_encoder:
            self.encoder = MultimodalEncoder(self.dev)
            from src.features.multimodal_encoder import load_tabular
            self.encoder.tabular = load_tabular()

        enrich = {}
        ef = settings.DATA_DIR / "enrichment.json"
        if ef.exists():
            enrich = json.loads(ef.read_text(encoding="utf-8"))
        self.meta: Dict[int, Dict[str, Any]] = {}
        for r in cat.to_dict("records"):
            sid = int(r["sku_id"])
            en = enrich.get(str(sid), {})
            self.meta[sid] = {k: r[k] for k in ("title", "brand", "category", "price", "margin_pct", "image_path",
                                                 "is_cold_start", "description")}
            self.meta[sid].update(style_tags=list(en.get("style_tags", [])), occasion=en.get("occasion", ""),
                                  enrichment_source=en.get("source", "none"))
        d = self.dev
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=d)
        self.visual = torch.nn.functional.normalize(self.ctx.feats["visual"], dim=-1)
        self.tab = self.ctx.feats["tabular"]
        self.margin = f(cat["margin_pct"])
        self.stock = f(cat["inventory"])
        self.is_cold = torch.as_tensor(cat["is_cold_start"].to_numpy(), device=d)
        self.imp = f(np.where(cat["is_cold_start"], 0, cat["views"]))
        self.clicks = f(cat["clicks"])
        self.purch = f(cat["purchases"])

        # simulator works on the base catalog with its own in-memory index (never touches persisted files)
        self._sim_index = DualFaissIndex(device=d, indices_dir=settings.INDICES_DIR)
        nw = self.ctx.n_warm
        self._sim_index.build(self.E[:nw], np.arange(nw), self.E[nw:], np.arange(nw, self.n_base))
        self.assets: SimAssets = build_sim_assets(self.ctx, self.tower, self.ranker, self._sim_index)
        self.sims: Dict[str, BanditSimulator] = {}
        self._load_ingested()
        self._baseline = tuple(x.clone() for x in (self.imp, self.clicks, self.purch, self.stock))
        self._warmup()
        log.info("MerchandisingService ready in %.1fs (device %s, index %s, %d SKUs)", time.time() - t0, d,
                 self.index.backend, self.n_total)

    @torch.no_grad()
    def _warmup(self) -> None:
        """Pay CUDA kernel / cuDNN start-up costs once, so the first real request is not an outlier."""
        try:
            if self.encoder is not None:
                img = Image.new("RGB", (256, 256), (200, 200, 200))
                row = {"title": "warmup", "brand": "x", "category": "Tops", "description": "", "price": 50.0,
                       "margin_pct": 0.4, "inventory": 10, "publish_month": 1}
                f = self.encoder.encode_single(img, row, ["warmup"])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev == "cuda"):
                    self.tower.encode_items(*(f[k].to(self.dev) for k in ("visual", "text", "tabular")))
            self.recommend(RecommendRequest(user_id=0, k=5))
        except Exception as e:  # warm-up is best effort
            log.warning("warm-up skipped: %s", e)

    @property
    def n_total(self) -> int:
        return int(self.E.shape[0])

    @contextlib.contextmanager
    def baseline_state(self):
        """Temporarily restore start-up impression/click/purchase/stock counters (live ones are put back on exit).

        Simulated traffic drains stock and inflates impressions, which would make the end-to-end flows depend on what ran
        before them. Flows run inside this context so their numbers are reproducible.
        """
        with self.lock:
            tgt = (self.imp, self.clicks, self.purch, self.stock)
            n = len(self._baseline[0])
            live = [t[:n].clone() for t in tgt]
            for t, b in zip(tgt, self._baseline):
                t[:n] = b
            try:
                yield
            finally:
                for t, l in zip(tgt, live):
                    t[:n] = l

    def total_impressions(self) -> float:
        return float(self.imp.sum())

    # ---- ingested SKU persistence ----
    def _append_item(self, sku_id: int, vec: torch.Tensor, visual: torch.Tensor, tab: torch.Tensor,
                     meta: Dict[str, Any]) -> None:
        assert sku_id == self.n_total
        d = self.dev
        self.E = torch.cat([self.E, vec.to(d).float().reshape(1, -1)])
        self.visual = torch.cat([self.visual, torch.nn.functional.normalize(visual.to(d).float().reshape(1, -1), dim=-1)])
        self.tab = torch.cat([self.tab, tab.to(d).float().reshape(1, -1)])
        self.margin = torch.cat([self.margin, torch.tensor([meta["margin_pct"]], device=d)])
        self.stock = torch.cat([self.stock, torch.tensor([float(meta["inventory"])], device=d)])
        self.is_cold = torch.cat([self.is_cold, torch.tensor([True], device=d)])
        z = torch.zeros(1, device=d)
        self.imp, self.clicks, self.purch = (torch.cat([x, z]) for x in (self.imp, self.clicks, self.purch))
        self.meta[sku_id] = meta

    def _load_ingested(self) -> None:
        if not INGEST_FILE.exists():
            return
        for rec in json.loads(INGEST_FILE.read_text(encoding="utf-8")):
            sid = int(rec["sku_id"])
            if sid != self.n_total:
                continue
            vec = torch.tensor(rec["embedding"])
            self._append_item(sid, vec, torch.tensor(rec["visual"]), torch.tensor(rec["tabular"]), rec["meta"])
            if sid not in self.index.cold.ids:
                self.index.hot_ingest(vec, sid, persist=False)
        log.info("Restored %d ingested SKUs", self.n_total - self.n_base)

    def _persist_ingested(self, rec: Dict[str, Any]) -> None:
        recs = json.loads(INGEST_FILE.read_text(encoding="utf-8")) if INGEST_FILE.exists() else []
        recs.append(rec)
        INGEST_FILE.write_text(json.dumps(recs), encoding="utf-8")

    # ---- helpers ----
    def _user_vector(self, user_id: Optional[int], style: Optional[str], session: List[int]) -> Tuple[torch.Tensor, Optional[str]]:
        if user_id is not None:
            if not 0 <= user_id < self.U.shape[0]:
                raise NotFound(f"user_id {user_id} not found")
            return self.U[user_id], str(self.ctx.users.dominant_style.iloc[user_id])
        if session:
            bad = [s for s in session if not 0 <= s < self.n_total]
            if bad:
                raise NotFound(f"unknown session SKUs {bad}")
            v = self.E[torch.tensor(session, device=self.dev)].mean(0)
            return torch.nn.functional.normalize(v, dim=0), style
        if style:
            m = torch.from_numpy((self.ctx.users.dominant_style.to_numpy() == style)).to(self.dev)
            if not bool(m.any()):
                raise NotFound(f"unknown style {style}")
            return torch.nn.functional.normalize(self.U[m].mean(0), dim=0), style
        return torch.nn.functional.normalize(self.U.mean(0), dim=0), None   # fully cold anonymous user

    def sku_view(self, sid: int) -> Dict[str, Any]:
        if sid not in self.meta:
            raise NotFound(f"sku_id {sid} not found")
        m = self.meta[sid]
        return {**m, "sku_id": sid, "stock": int(self.stock[sid]), "impressions": int(self.imp[sid]),
                "clicks": int(self.clicks[sid]), "purchases": int(self.purch[sid])}

    # ---- recommend ----
    @torch.no_grad()
    def recommend(self, req: RecommendRequest) -> RecommendResponse:
        t0 = time.perf_counter()
        with self.lock:
            uvec, ustyle = self._user_vector(req.user_id, req.style, req.session_sku_ids)
            q = uvec[None]
            _, wi = self.index.search_warm(q, 60)
            _, ci = self.index.search_cold(q, 40)
            ids = torch.from_numpy(np.concatenate([wi, ci], axis=1)).to(self.dev)
            C = ids.shape[1]
            flat = ids[0]
            pred = self.ranker.predict(uvec.expand(C, -1), self.E[flat], self.tab[flat])
            cfg = RerankConfig(alpha=req.alpha, k=req.k, cold_slots=req.cold_slots, mmr_lambda=req.mmr_lambda,
                               min_stock=req.min_stock, margin_floor=req.margin_floor)
            s = compute_scores(pred["p_buy"][None], self.margin[ids], self.imp[ids], self.total_impressions(), cfg.alpha)
            valid = guardrail_mask(self.stock[ids], self.margin[ids], cfg)
            pick = select_slate(s["score"], self.visual[ids], valid, self.is_cold[ids], cfg.k, cfg.cold_slots,
                                cfg.mmr_lambda)[0].cpu().numpy()
            items: List[RecommendItem] = []
            for rank, pos in enumerate([p for p in pick if p >= 0]):
                sid = int(ids[0, pos])
                v = self.sku_view(sid)
                items.append(RecommendItem(
                    rank=rank + 1, sku_id=sid, title=v["title"], brand=v["brand"], category=v["category"],
                    price=float(v["price"]), margin_pct=float(v["margin_pct"]), stock=v["stock"],
                    image_path=v["image_path"], is_cold_start=bool(v["is_cold_start"]),
                    zero_click=v["clicks"] == 0, impressions=v["impressions"], clicks=v["clicks"],
                    purchases=v["purchases"], pctr=float(pred["pctr"][pos]), pcvr=float(pred["pcvr"][pos]),
                    p_buy=float(pred["p_buy"][pos]), exploit_score=float(s["exploit"][0, pos]),
                    ucb_bonus=float(s["ucb_bonus"][0, pos]), score=float(s["score"][0, pos]),
                    style_tags=v.get("style_tags", [])))
            if req.log_impressions and items:
                self.imp.index_add_(0, torch.tensor([i.sku_id for i in items], device=self.dev), torch.ones(len(items), device=self.dev))
        if req.include_rationale:
            shown = 0
            for it in sorted(items, key=lambda i: (not i.is_cold_start, i.rank)):
                if shown >= req.rationale_limit:
                    break
                r = self._rationale(it.sku_id, ustyle)
                it.rationale, it.rationale_source = r["rationale"], r["source"]
                shown += 1
        return RecommendResponse(
            user_id=req.user_id, user_style=ustyle, anonymous=req.user_id is None,
            total_impressions=self.total_impressions(), config=cfg.as_dict(),
            cold_in_slate=sum(i.is_cold_start for i in items), items=items,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2))

    def _rationale(self, sku_id: int, style: Optional[str]) -> Dict[str, str]:
        v = self.sku_view(sku_id)
        return self.vlm.rationale(v, style, image=settings.DATA_DIR / v["image_path"])

    def rationale(self, req: RationaleRequest) -> Dict[str, Any]:
        style = req.style
        if req.user_id is not None:
            if not 0 <= req.user_id < len(self.ctx.users):
                raise NotFound(f"user_id {req.user_id} not found")
            style = str(self.ctx.users.dominant_style.iloc[req.user_id])
        t0 = time.perf_counter()
        out = self._rationale(req.sku_id, style)
        return {"sku_id": req.sku_id, "user_style": style, **out, "model": self.vlm.model,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

    # ---- hot ingestion ----
    @torch.no_grad()
    def ingest(self, req: IngestRequest, image: Image.Image, dry_run: bool = False) -> Dict[str, Any]:
        """dry_run=True runs every stage (incl. a timed insert into a scratch clone) but leaves the live index untouched."""
        if self.encoder is None:
            raise RuntimeError("encoder not loaded")
        if req.category not in settings.CATEGORIES:
            raise ValueError(f"category must be one of {settings.CATEGORIES}")
        t_all = time.perf_counter()
        with self.lock:
            sku_id = self.n_total
            row = {"title": req.title, "brand": req.brand, "category": req.category, "description": req.description,
                   "price": req.price, "margin_pct": req.margin_pct, "inventory": req.inventory,
                   "publish_month": time.localtime().tm_mon}
            t = time.perf_counter()
            if req.enrich:
                en = self.vlm.enrich(image, row, sku_id=sku_id)
            else:
                en = {"style_tags": req.style_tags, "occasion": "", "silhouette": "", "persona": "",
                      "dominant_style": None, "source": "provided"}
            vlm_ms = (time.perf_counter() - t) * 1000

            t = time.perf_counter()
            feats = self.encoder.encode_single(image, row, en["style_tags"], en.get("occasion", ""))
            dev_feats = {k: v.to(self.dev) for k, v in feats.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev == "cuda"):
                vec = self.tower.encode_items(dev_feats["visual"], dev_feats["text"], dev_feats["tabular"]).float()
            if self.dev == "cuda":
                torch.cuda.synchronize()
            embed_ms = (time.perf_counter() - t) * 1000

            size_before = self.index.sizes()["cold_start"]
            target = self.index
            if dry_run:
                target = DualFaissIndex(device=self.dev, indices_dir=settings.INDICES_DIR)
                target.build(self.index.warm.vectors(), self.index.warm.ids, self.index.cold.vectors(), self.index.cold.ids)
            t = time.perf_counter()
            target.hot_ingest(vec[0], sku_id, persist=self.persist and not dry_run)
            index_ms = (time.perf_counter() - t) * 1000
            size_after = target.sizes()["cold_start"]

            img_rel = f"images/sku_{sku_id}.png"
            if not dry_run:
                image.resize((256, 256)).save(settings.DATA_DIR / img_rel)
            meta = {**{k: row[k] for k in ("title", "brand", "category", "price", "margin_pct", "description")},
                    "inventory": req.inventory, "image_path": img_rel, "is_cold_start": True,
                    "style_tags": en["style_tags"], "occasion": en.get("occasion", ""),
                    "enrichment_source": en["source"]}
            if not dry_run:
                self._append_item(sku_id, vec[0], dev_feats["visual"][0], dev_feats["tabular"][0], meta)
            if self.persist and not dry_run:
                self._persist_ingested({"sku_id": sku_id, "embedding": vec[0].cpu().tolist(),
                                        "visual": feats["visual"][0].tolist(), "tabular": feats["tabular"][0].tolist(),
                                        "meta": meta})
            # who will discover it + nearest warm neighbours
            sims = self.U @ vec[0]
            top = sims.topk(10)
            users = [{"user_id": int(i), "score": float(s), "style": str(self.ctx.users.dominant_style.iloc[int(i)])}
                     for s, i in zip(top.values.cpu(), top.indices.cpu())]
            ws, wi = self.index.search_warm(vec, 5)
            neighbors = [{"sku_id": int(i), "similarity": float(s), "title": self.meta[int(i)]["title"],
                          "category": self.meta[int(i)]["category"], "image_path": self.meta[int(i)]["image_path"]}
                         for s, i in zip(ws[0], wi[0])]
        total = (time.perf_counter() - t_all) * 1000
        return {"sku_id": sku_id, "is_cold_start": True, "vlm": {**en, "model": self.vlm.model},
                "latency_ms": {"vlm_enrichment": round(vlm_ms, 2), "embed_gpu": round(embed_ms, 2),
                               "index_insert": round(index_ms, 2),
                               "embed_to_index": round(embed_ms + index_ms, 2), "total": round(total, 2)},
                "cold_index_size": size_after, "cold_index_size_before": size_before,
                "persisted": self.persist and not dry_run, "dry_run": dry_run,
                "embedding_norm": float(vec[0].norm()), "_vector": vec[0].detach(),
                "image_path": img_rel, "target_users": users, "nearest_warm_skus": neighbors}

    # ---- bandit traffic ----
    def simulate(self, req: SimulateRequest) -> Dict[str, Any]:
        if req.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        with self.lock:
            cfg = RerankConfig(alpha=req.alpha, cold_slots=req.cold_slots, mmr_lambda=req.mmr_lambda)
            if req.reset or req.policy not in self.sims:
                self.sims[req.policy] = BanditSimulator(self.assets, req.policy, cfg)
            sim = self.sims[req.policy]
            if req.policy == "content_ucb":                       # allow live re-tuning of the exploration knobs
                sim.cfg = cfg
            t0 = time.perf_counter()
            m = sim.step(req.steps)
            n = self.n_base
            self.imp[:n], self.clicks[:n], self.purch[:n] = sim.imp, sim.clicks, sim.purch   # live counters follow sim
            self.stock[:n] = sim.stock
            m["sessions_simulated"] = req.steps
            m["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            m["top_cold_skus"] = sim.cold_table(10).to_dict("records")
            return m

    def health(self) -> Dict[str, Any]:
        cuda = torch.cuda.is_available()
        ckpts = {p.name: {"exists": p.exists(), "size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else 0}
                 for p in (settings.F_TWO_TOWER, settings.F_RANKER, settings.F_MODEL_CONFIG, settings.F_SCALERS)}
        up = self.vlm.available(force=True)
        return {
            "status": "ok", "gpu": {"cuda": cuda, "device": torch.cuda.get_device_name(0) if cuda else "cpu",
                                    "memory_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1) if cuda else 0,
                                    "memory_reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1) if cuda else 0},
            "models": ckpts, "indices": {**self.index.sizes(), "backend": self.index.backend,
                                         "files": {p.name: p.exists() for p in (settings.F_WARM_INDEX, settings.F_COLD_INDEX, settings.F_SKU_MAP)}},
            "vlm": {"model": self.vlm.model, "base_url": self.vlm.base_url, "reachable": up,
                    "mode": "qwen3-vl" if up else "deterministic-fallback"},
            "catalog": {"skus": self.n_total, "ingested": self.n_total - self.n_base, "users": int(self.U.shape[0])},
        }
