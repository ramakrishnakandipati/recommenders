"""Business logic behind the REST API (also importable directly by tests and the UI)."""
from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from config.settings import NODES, settings
from src.data.feature_store import facets_json, LEAF_VERTICAL
from src.data.synthetic_catalog import MODE, unit_qty
from src.llm.qwen_vl_client import QwenVLClient
from src.models.multimodal_encoder import MultimodalEncoder
from src.models.runtime import load_retriever
from src.utils.logging_utils import get_logger

log = get_logger("api", console=False)
EXPECTED_MODELS = ["covisitation_graph.pt", "multimodal_embeddings.npy", "faiss_multimodal.index", "substitution_ranker_xgb.json"]
FEEDBACK_ACTIONS = {"impression", "click", "cart_recovery"}


class ApiError(ValueError):
    """Raised for client errors -> HTTP 400."""


def _num(payload: Dict[str, Any], key: str, lo: float, hi: float, default: Optional[float]) -> Optional[float]:
    v = payload.get(key, default)
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ApiError("'%s' must be a number" % key)
    if not lo <= f <= hi:
        raise ApiError("'%s' must be between %s and %s" % (key, lo, hi))
    return f


class Service:
    def __init__(self, with_vlm: Optional[bool] = None, feedback_path: Optional[Path] = None) -> None:
        self.t_start = time.time()
        self.rt = load_retriever(with_ranker=True)
        self.vlm = QwenVLClient(enabled=with_vlm)
        self._enc: Optional[MultimodalEncoder] = None
        self.lock = threading.RLock()
        self.feedback_path = feedback_path or settings.p("metrics", "feedback_events.jsonl")
        self.kpi = {"impressions": 0, "clicks": 0, "cart_recoveries": 0}
        self._load_kpis()
        self._n_ingested = 0

    # ------------------------------------------------------------ helpers
    @property
    def encoder(self) -> MultimodalEncoder:
        if self._enc is None:
            self._enc = MultimodalEncoder()
        return self._enc

    def _load_kpis(self) -> None:
        if not self.feedback_path.exists():
            return
        for line in self.feedback_path.read_text(encoding="utf-8").splitlines():
            try:
                a = json.loads(line).get("action")
            except ValueError:
                continue
            key = {"impression": "impressions", "click": "clicks", "cart_recovery": "cart_recoveries"}.get(a)
            if key:
                self.kpi[key] += 1

    def kpis(self) -> Dict[str, Any]:
        i, c, r = self.kpi["impressions"], self.kpi["clicks"], self.kpi["cart_recoveries"]
        return {**self.kpi, "substitution_ctr": round(c / i, 4) if i else 0.0, "cart_recovery_rate": round(r / i, 4) if i else 0.0}

    def _check_node(self, node: Any) -> str:
        if node not in NODES:
            raise ApiError("'node' must be one of %s" % NODES)
        return str(node)

    # ------------------------------------------------------------ endpoints
    def health(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"status": "ok", "uptime_s": round(time.time() - self.t_start, 1)}
        try:
            import torch
            cuda = torch.cuda.is_available()
            info["cuda"] = {"available": cuda, "device_in_use": settings.device, "torch": torch.__version__}
            if cuda:
                free, total = torch.cuda.mem_get_info()
                info["cuda"].update(device_name=torch.cuda.get_device_name(0), vram_total_mb=round(total / 2 ** 20),
                                    vram_used_mb=round((total - free) / 2 ** 20),
                                    vram_this_process_mb=round(torch.cuda.memory_allocated() / 2 ** 20, 1))
        except Exception as e:  # pragma: no cover
            info["cuda"] = {"available": False, "error": str(e)[:80]}
        m = settings.dirs["models"]
        info["artifacts"] = {n: {"loaded": (m / n).exists(), "bytes": (m / n).stat().st_size if (m / n).exists() else 0}
                             for n in EXPECTED_MODELS}
        info["index"] = {"backend": self.rt.index.backend, "n_vectors": self.rt.index.ntotal,
                         "encoder_backend": self._enc.backend if self._enc else "lazy (loaded on first cold-start request)"}
        info["catalog_skus"] = len(self.rt.store)
        info["ranker"] = {"loaded": self.rt.ranker is not None, "trained_on": self.rt.ranker.device if self.rt.ranker else None,
                          "online_inference": "cpu (thread-safe, <1 ms for ~100 candidates)", "batch_inference": "cuda (>= 2000 rows, main thread)"}
        info["vlm"] = self.vlm.health()
        info["kpis"] = self.kpis()
        return info

    def substitute(self, p: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        sku = p.get("sku_id")
        if not isinstance(sku, str) or not self.rt.store.has(sku):
            raise ApiError("'sku_id' is required and must exist in the catalog")
        node = self._check_node(p.get("node", "STORE_FL_01"))
        k = int(_num(p, "k", 1, 20, settings.top_k))
        kw: Dict[str, Any] = {
            "tau": _num(p, "tau", 0, 1000, None), "alpha_override": _num(p, "alpha_override", 0, 1, None),
            "safety_stock_min": None if p.get("safety_stock_min") is None else int(_num(p, "safety_stock_min", 0, 1000, None)),
            "max_price_increase_pct": _num(p, "max_price_increase_pct", 0, 1000, None)}
        with self.lock:
            res = self.rt.retrieve(sku, node, k=k, use_ranker=bool(p.get("use_ranker", True)), **kw)
            if p.get("rationale"):
                t = time.perf_counter()
                st = self.rt.store
                items = [{"rec": st.row(c["sku_id"]), "diff": c["diff"], "badges": c["badges"]} for c in res["candidates"]]
                for c, r in zip(res["candidates"], self.vlm.rationales(st.row(sku), items)):
                    c["rationale"] = r
                res["latency_ms"]["vlm_ms"] = round((time.perf_counter() - t) * 1e3, 2)
        res["source_title"] = self.rt.store.row(sku)["title"]
        res["source_stock"] = self.rt.store.stock_row(sku)
        res["latency_ms"]["request_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        if not p.get("include_rejected", True):
            res["rejected"] = []
        return res

    def _save_image(self, p: Dict[str, Any]) -> Path:
        if p.get("image_b64"):
            try:
                raw = base64.b64decode(p["image_b64"].split(",")[-1], validate=False)
            except Exception:
                raise ApiError("'image_b64' is not valid base64")
            path = settings.p("ingested", "upload_%s.png" % uuid.uuid4().hex[:8])
            path.write_bytes(raw)
        elif p.get("image_path"):
            path = Path(str(p["image_path"]))
            if not path.is_absolute():
                path = (settings.root / path)
            path = path.resolve()
            if settings.root.resolve() not in path.parents or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                raise ApiError("'image_path' must be an image inside the project directory")
            if not path.exists():
                raise ApiError("image not found: %s" % p["image_path"])
        else:
            raise ApiError("provide 'image_path' or 'image_b64'")
        try:
            from PIL import Image
            Image.open(path).verify()
        except Exception:
            raise ApiError("file is not a readable image")
        return path

    def enrich(self, p: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        title = str(p.get("title", "")).strip()
        if len(title) < 3:
            raise ApiError("'title' is required")
        node = self._check_node(p.get("node", "STORE_FL_01"))
        k = int(_num(p, "k", 1, 20, settings.top_k))
        specs = str(p.get("specs", ""))
        img = self._save_image(p)
        ext = self.vlm.extract_facets(img, title, specs)
        leaf = p.get("category") or ext["leaf"]
        if leaf not in LEAF_VERTICAL:
            raise ApiError("could not determine category; pass 'category' as one of %s" % list(LEAF_VERTICAL))
        facets = {k_: v for k_, v in ext["facets"].items() if k_ in MODE[leaf]}  # keep only this category's hard facets
        defaulted = [k_ for k_ in MODE[leaf] if k_ not in facets]
        for k_ in defaulted:
            facets[k_] = MODE[leaf][k_]
        st = self.rt.store
        same = np.where(st.leaf == leaf)[0]
        price = _num(p, "price", 0.01, 100000, float(np.median(st.price[same])))
        uq = unit_qty(leaf, facets)
        sku_id = "new_%04d" % (self._n_ingested + 1)
        rec: Dict[str, Any] = {
            "sku_id": sku_id, "title": title, "vertical": LEAF_VERTICAL[leaf], "leaf": leaf,
            "brand": str(p.get("brand", "NewBrand")), "brand_tier": "mid", "style": "Classic", "color": ext.get("color") or "n/a",
            "price": round(float(price), 2), "unit_qty": uq, "unit_price": round(float(price) / uq, 4),
            "margin": float(np.median(st.margin_arr[same])), "rating": 4.0, "popularity": 0.0, "is_cold": True,
            "specs_text": title + " | " + (specs or "; ".join("%s %s" % (a, b) for a, b in facets.items())),
            "image_path": "ingested/" + img.name if img.parent == settings.dirs["ingested"] else str(img.relative_to(settings.root)),
            "brand_rgb": "[120, 120, 130]", **facets}
        rec["facets_json"] = facets_json(rec)
        with self.lock:
            t = time.perf_counter()
            emb = self.encoder.encode([img], [rec["specs_text"]])
            embed_ms = (time.perf_counter() - t) * 1e3
            t = time.perf_counter()
            self.rt.add_sku(rec, emb["joint"][0], emb["image"][0], emb["text"][0])
            index_ms = (time.perf_counter() - t) * 1e3
            self._n_ingested += 1
            res = self.rt.retrieve(sku_id, node, k=k)
        res["latency_ms"].update(vlm_extract_ms=ext["latency_ms"], clip_embed_ms=round(embed_ms, 2), index_add_ms=round(index_ms, 2),
                                 request_ms=round((time.perf_counter() - t0) * 1e3, 2))
        return {"sku_id": sku_id, "image": str(img.name), "extraction": {k_: v for k_, v in ext.items() if k_ != "raw"},
                "facets_used": facets, "facets_defaulted": defaulted, "encoder_backend": self.encoder.backend,
                "index_size": self.rt.index.ntotal, "substitutes": res}

    def feedback(self, p: Dict[str, Any]) -> Dict[str, Any]:
        action = p.get("action")
        if action not in FEEDBACK_ACTIONS:
            raise ApiError("'action' must be one of %s" % sorted(FEEDBACK_ACTIONS))
        sku = p.get("sku_id")
        if not isinstance(sku, str) or not (self.rt.store.has(sku)):
            raise ApiError("'sku_id' (the OOS source SKU) is required and must exist")
        sub = p.get("substitute_id")
        if action != "impression" and not (isinstance(sub, str) and self.rt.store.has(sub)):
            raise ApiError("'substitute_id' is required and must exist for click / cart_recovery")
        ev = {"ts": time.time(), "event_id": uuid.uuid4().hex[:12], "action": action, "sku_id": sku, "substitute_id": sub,
              "node": self._check_node(p.get("node", "STORE_FL_01")), "session_id": str(p.get("session_id", "anon")),
              "rank": p.get("rank"), "simulated": bool(p.get("simulated", False))}
        with self.lock:
            with open(self.feedback_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev) + "\n")
            self.kpi[{"impression": "impressions", "click": "clicks", "cart_recovery": "cart_recoveries"}[action]] += 1
        return {"recorded": ev["event_id"], "kpis": self.kpis()}
