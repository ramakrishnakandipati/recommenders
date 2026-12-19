"""End-to-end inference engine: retrieval -> hard filters -> MMoE -> MMR / carousel assembly."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from src.data.dataset import FeatureStore
from src.data.synthetic_generator import CATEGORY_NAMES, load_dataset
from src.models.mmoe import CROSS_DIM, MMoE, TASKS, cross_features, rank_inputs
from src.models.two_tower import TwoTower
from src.ranking.business_rules import BusinessRules, fulfillment_badge
from src.ranking.reranker import CandidateSet, Objective, assemble_carousels, business_score
from src.retrieval.faiss_index import ItemIndex
from src.utils.device import get_device
from src.utils.paths import PathManager

log = logging.getLogger("omni.engine")


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()


class Engine:
    """Loads all artifacts from ``outputs/models`` and serves personalised homepages."""

    def __init__(self, cfg: Dict[str, Any], pm: PathManager, device: Optional[torch.device] = None) -> None:
        self.cfg, self.pm = cfg, pm
        self.device = device or get_device()
        self.data = load_dataset(pm.model("synthetic_dataset.pkl"))
        self.fs = FeatureStore(self.data, self.device)
        dims = self.data["cfg_dims"]
        self.dims = dims
        self.tt = TwoTower(dims, self.fs.user_cont_dim, self.fs.item_cont_dim, cfg["two_tower"]).to(self.device)
        self.tt.load_state_dict(torch.load(pm.model("two_tower_best.pt"), map_location=self.device))
        self.tt.eval()
        in_dim = 2 * cfg["two_tower"]["emb_dim"] + 1 + CROSS_DIM
        self.mmoe = MMoE(in_dim, cfg["mmoe"]).to(self.device)
        self.mmoe.load_state_dict(torch.load(pm.model("mmoe_best.pt"), map_location=self.device))
        self.mmoe.eval()
        with torch.no_grad():
            self.item_emb = self.tt.encode_items(self.fs)
        self.index = ItemIndex.load(pm.model("catalog_gpu.index"), self.device, cfg["retrieval"]["use_gpu_faiss"])
        self.rules = BusinessRules(self.fs, self.data, cfg["business"]["durable_suppress_days"])
        self.new_ids = torch.where(self.fs.item_is_new)[0]
        self.ref_price = float(self.fs.item_price.median())
        self.pop = torch.as_tensor(self.data["item"]["pop"], dtype=torch.float32, device=self.device)
        self.objective = Objective.from_cfg(cfg)
        self.brand_names = [f"Brand-{b:02d}" for b in range(dims["n_brand"])]
        self.presets = self._build_presets()
        self.warmup()

    # ------------------------------------------------------------------ helpers
    def item_info(self, i: int) -> Dict[str, Any]:
        """Static catalogue attributes for one SKU."""
        it = self.data["item"]
        c = int(it["cat"][i])
        return {"item_id": int(i), "name": f"{self.brand_names[int(it['brand'][i])]} {CATEGORY_NAMES[c]} #{i}",
                "category": CATEGORY_NAMES[c], "category_id": c, "brand": self.brand_names[int(it["brand"][i])],
                "price": float(it["price"][i]), "discount": float(it["discount"][i]),
                "margin": float(it["margin"][i]), "is_new_arrival": bool(it["is_new"][i])}

    def _build_presets(self) -> List[Dict[str, Any]]:
        d, ev, u = self.data, self.data["events"], self.data["user"]
        seg, aff = u["seg"], u["aff_true"]
        last_ev: Dict[int, int] = {}
        for r in range(len(ev["user"])):
            if ev["hist_len"][r] >= 5:
                last_ev[int(ev["user"][r])] = r

        def pick(cond: np.ndarray, score: np.ndarray, want_shift: bool = False) -> int:
            for uu in np.argsort(-score):
                if cond[uu] and (int(uu) in last_ev or seg[uu] == 3):
                    r = last_ev.get(int(uu))
                    if want_shift and (r is None or ev["intent_cat"][r] == aff[uu].argmax()):
                        continue
                    return int(uu)
            return int(np.where(cond)[0][0])

        def hist_of(uu: int) -> List[int]:
            r = last_ev.get(uu)
            return [] if r is None else [int(h) - 1 for h in ev["hist"][r] if h > 0]

        loyal = pick(seg == 0, aff.max(1))
        shifter = pick(seg != 3, aff.max(1), want_shift=True)
        bopis = pick((seg == 2) & (u["has_local_store"] == 1), aff.max(1))
        cold = int(np.where(seg == 3)[0][0])
        specs = [
            ("loyalist", "Long-Term Loyalist", loyal, False, "Strong, stable category affinity; session matches long-term taste."),
            ("shifter", "Real-Time Session Shifter", shifter, False, "Browsing session drifted away from long-term favourite category."),
            ("bopis", "Omnichannel BOPIS Shopper", bopis, True, "Prefers same-day store pickup at the local store."),
            ("cold", "Anonymous Cold-Start Visitor", cold, False, "No history and no session; relies on content and exploration."),
        ]
        out = []
        for pid, name, uu, bop, desc in specs:
            h = [] if pid == "cold" else hist_of(uu)
            out.append({"preset_id": pid, "name": name, "description": desc, "user_id": uu,
                        "segment": d["segment_names"][int(seg[uu])], "store_id": int(u["store"][uu]),
                        "bopis_only": bop,
                        "top_categories": [CATEGORY_NAMES[c] for c in np.argsort(-aff[uu])[:3]] if pid != "cold" else [],
                        "initial_session": h, "initial_session_items": [self.item_info(i) for i in h]})
        return out

    def warmup(self) -> None:
        """Run a few requests so CUDA kernels/caches are hot before latency is measured."""
        p = self.presets[0]
        for _ in range(3):
            self.recommend(p["user_id"], p["store_id"], False, p["initial_session"])

    # ------------------------------------------------------------------ main entry
    @torch.no_grad()
    def recommend(self, user: int, store: int, bopis_only: bool, session: Sequence[int],
                  objective: Optional[Objective] = None, mmr: bool = True,
                  context: Optional[Dict[str, int]] = None, purchased: Optional[Sequence[int]] = None,
                  with_gates: bool = True) -> Dict[str, Any]:
        """Run all stages and return carousels, funnel counts, probabilities and per-stage latencies (ms)."""
        dev, fs, K = self.device, self.fs, self.dims["K"]
        obj = objective or self.objective
        ctx = {"device": int(self.data["user"]["device"][user]), "tod": 1, "channel": 0, **(context or {})}
        lat: Dict[str, float] = {}
        t0 = time.perf_counter()
        sess = [int(i) for i in session][-K:]
        hist = torch.zeros(1, K, dtype=torch.long, device=dev)
        if sess:
            hist[0, K - len(sess):] = torch.as_tensor(sess, device=dev) + 1
        uid = torch.tensor([user], device=dev)
        mk = lambda v: torch.tensor([v], device=dev)  # noqa: E731
        _sync(dev)
        t1 = time.perf_counter()
        u = self.tt.encode_users(fs, uid, hist, mk(ctx["device"]), mk(ctx["tod"]), mk(ctx["channel"]))
        _sync(dev)
        t2 = time.perf_counter()
        lat["user_encoding"] = (t2 - t1) * 1e3

        _, ids = self.index.search(u, self.cfg["retrieval"]["top_k"])
        cold_s = (u @ self.item_emb[self.new_ids].T).topk(min(60, len(self.new_ids)), dim=1).indices
        parts = [ids[0], self.new_ids[cold_s[0]]]
        if sess:
            parts.append(torch.as_tensor(sess, device=dev))
        cand = torch.unique(torch.cat(parts))
        _sync(dev)
        t3 = time.perf_counter()
        lat["retrieval"] = (t3 - t2) * 1e3

        r = self.rules.apply(user, cand, store, bopis_only, list(purchased or []))
        keep = r["keep"]
        cand, store_ok, online_ok = cand[keep], r["store_ok"][keep], r["online_ok"][keep]
        _sync(dev)
        t4 = time.perf_counter()
        lat["business_rules"] = (t4 - t3) * 1e3
        n = len(cand)
        if n == 0:
            return {"carousels": [], "funnel": {**r["funnel"], "scored": 0, "displayed": 0}, "latency_ms": lat}

        v = self.item_emb[cand]
        ur, hr, usr = u.expand(n, -1), hist.expand(n, -1), uid.expand(n)
        x = rank_inputs(ur, v, cross_features(fs, usr, cand, hr))
        logits, gates = self.mmoe(x, return_gates=True)
        probs = torch.sigmoid(logits.float())
        _sync(dev)
        t5 = time.perf_counter()
        lat["mmoe_scoring"] = (t5 - t4) * 1e3

        score = business_score(probs, fs.item_margin[cand], fs.item_price[cand], obj, self.ref_price)
        cpos = {int(c): p for p, c in enumerate(cand.tolist())}
        session_pos = [cpos[i] for i in reversed(sess) if i in cpos]
        sess_sim = None
        if sess:
            sv = torch.nn.functional.normalize(self.item_emb[torch.as_tensor(sess[-3:], device=dev)].mean(0), dim=0)
            sess_sim = v @ sv
        cs = CandidateSet(cand, v, probs, score, store_ok, online_ok, fs.item_is_new[cand], self.pop[cand],
                          session_pos, sess_sim)
        sel = assemble_carousels(cs, obj, self.cfg["carousels"], mmr=mmr)
        _sync(dev)
        t6 = time.perf_counter()
        lat["rerank_assembly"] = (t6 - t5) * 1e3

        pr, sc = probs.cpu().numpy(), score.cpu().numpy()
        so, oo, cl = store_ok.cpu().numpy(), online_ok.cpu().numpy(), cand.cpu().tolist()
        gt = gates.mean(0).cpu().numpy() if with_gates else None
        carousels, shown = [], 0
        for c in self.cfg["carousels"]:
            items = []
            for p in sel[c["id"]]:
                info = self.item_info(cl[p])
                info.update(probs={t: float(pr[p, k]) for k, t in enumerate(TASKS)}, score=float(sc[p]),
                            badge=fulfillment_badge(bool(oo[p]), bool(so[p]), store),
                            store_pickup=bool(so[p]), ships_online=bool(oo[p]))
                items.append(info)
            shown += len(items)
            carousels.append({"id": c["id"], "title": c["title"], "items": items})
        lat["response_build"] = (time.perf_counter() - t6) * 1e3
        lat["total"] = (time.perf_counter() - t0) * 1e3
        funnel = {**r["funnel"], "scored": n, "displayed": shown}
        out = {"user_id": user, "store_id": store, "bopis_only": bopis_only, "carousels": carousels,
               "funnel": funnel, "latency_ms": lat, "retrieval_backend": self.index.backend}
        if with_gates:
            out["expert_gates"] = {t: gt[k].tolist() for k, t in enumerate(TASKS)}
        return out
