"""Unified real-time inference + online feedback orchestrator."""
from __future__ import annotations
import hashlib, json, time, threading
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch
from .config import get_config, DeviceManager, logger
from .data_generator import encode_context, ACTION_ID, CTX_DIM
from .models.sasrec import SASRec
from .models.contextual_bandit import GPUContextualBandit
from .retrieval.faiss_index import ItemIndex
from .retrieval.reranker import HybridReranker
from .session_store import SessionStore
from .llm_enricher import LLMEnricher

ACTION_REWARD_KEY = {"bounce": "bounce", "click": "engaged_click", "engaged_click": "engaged_click", "view": "engaged_click",
                     "dwell_10s": "engaged_click", "filter_click": "engaged_click", "add_to_cart": "add_to_cart", "quick_add": "add_to_cart",
                     "purchase": "purchase", "first_session_purchase": "purchase"}


class Pipeline:
    def __init__(self, cfg=None, load: bool = True):
        self.cfg = cfg or get_config(); self.dm = DeviceManager(self.cfg); self.dev = self.dm.device
        d = self.cfg.sub("data")
        self.catalog = pd.read_parquet(d / "catalog.parquet").reset_index(drop=True)
        self.content = np.load(d / "item_embeddings.npy")
        self.store = SessionStore(); self.llm = LLMEnricher(self.cfg); self.reranker = HybridReranker(self.cfg)
        self.lock = threading.RLock(); self.telemetry: List[Dict] = []; self.cold: Dict[int, int] = {}  # cold-start item_id -> impressions
        sc = self.cfg.sasrec
        self.model = SASRec(self.content, sc["dim"], sc["heads"], sc["layers"], sc["max_len"], sc["dropout"]).to(self.dev)
        b = self.cfg.bandit
        self.bandit = GPUContextualBandit(int(self.catalog.arm.max()) + 1, CTX_DIM, b["alpha0"], b["ridge"], b["ts_scale"], self.dev)
        self.trained = False
        m = self.cfg.sub("models")
        if load and (m / "sasrec.pt").exists():
            self.model.load_state_dict(torch.load(m / "sasrec.pt", map_location=self.dev)); self.trained = True
            if (m / "bandit_state.pt").exists(): self.bandit.load(m / "bandit_state.pt")
        self.model.eval()
        self._rebuild_meta(); self._build_index()
        self._warmup()

    def _warmup(self, n: int = 8):
        ctx = dict(utm_source="direct", device_os="ios", geo_region="us-west", hour_of_day=12)
        ev = [dict(item_id=int(self.ids[i]), action="view", ts=i * 5.0) for i in range(4)]
        for _ in range(n):
            self.recommend("__warmup__", ctx, [], 10, record=False); self.recommend("__warmup__", ctx, ev, 10, record=False)
        self.store.delete("__warmup__")

    # ---- catalog / index -------------------------------------------------------
    def _rebuild_meta(self):
        c = self.catalog
        self.ids = c.item_id.values; self.row_of = {int(i): r for r, i in enumerate(self.ids)}
        self.arms = c.arm.values.astype(int); self.margin = c.margin.values
        subs = {s: i for i, s in enumerate(sorted(c.sub_category.unique()))}
        self.subcats = np.array([subs[s] for s in c.sub_category])
        self.content_all = self.content
        self.pop = c.popularity.values

    @torch.no_grad()
    def _index_vectors(self) -> np.ndarray:
        return self.model.item_table()[1:1 + len(self.ids)].float().cpu().numpy()

    def _build_index(self):
        self.index = ItemIndex(self.cfg.sasrec["dim"], self.dev)
        self.index.add(self.ids, self._index_vectors())

    # ---- helpers ---------------------------------------------------------------
    def _session(self, sid: str, ctx: Optional[Dict] = None) -> Dict:
        s = self.store.get_or_create(sid, lambda: {"events": [], "context": ctx or {}, "shown": [], "t": 0, "arm_pulls": []})
        if ctx: s["context"] = ctx
        return s

    def _seq_tensors(self, events: List[Dict]):
        L = self.cfg.sasrec["max_len"]; ev = events[-L:]
        items = np.zeros(L, np.int64); acts = np.zeros(L, np.int64); dts = np.zeros(L, np.float32)
        prev = None
        for j, e in enumerate(ev):
            p = L - len(ev) + j
            items[p] = int(e["item_id"]); acts[p] = ACTION_ID.get(e.get("action", "view"), 1)
            ts = float(e.get("ts", j * 10.0)); dts[p] = 0.0 if prev is None else max(0.0, ts - prev); prev = ts
        t = lambda a: torch.as_tensor(a, device=self.dev).unsqueeze(0)
        return t(items), t(acts), t(dts)

    @torch.no_grad()
    def user_vector(self, events, attn=False):
        it, ac, dt = self._seq_tensors(events)
        with self.dm.autocast():
            out = self.model.user_vector(it, ac, dt, return_attn=attn)
        if attn:
            u, a = out; return u.float(), [x.float().cpu().numpy()[0] for x in a]
        return out.float()

    # ---- main API --------------------------------------------------------------
    @torch.no_grad()
    def recommend(self, session_id: str, context: Dict, events: Optional[List[Dict]] = None, top_k: int = 10,
                  overrides: Optional[Dict] = None, explore: str = "ucb", record: bool = True, policy: str = "hybrid") -> Dict:
        """policy: hybrid (default, production) | bandit_only | thompson | sasrec_only | popularity | random (comparison baselines)."""
        ov = overrides or {}; lat: Dict[str, float] = {}; T0 = time.perf_counter()
        sess = self._session(session_id, context)
        if events is not None:
            sess["events"] = list(events); sess["t"] = len(events)
        evs = sess["events"]; t = len(evs); rc = self.cfg.retrieval; self.dm.sync()
        if policy in ("random", "popularity", "sasrec_only"):
            return self._plain_policy(session_id, sess, policy, top_k, T0, record)
        if policy == "thompson": explore = "thompson"
        t1 = time.perf_counter(); x = torch.as_tensor(encode_context(context), device=self.dev); lat["context_encode"] = (time.perf_counter() - t1) * 1e3
        alpha0 = ov.get("alpha0"); decay_k = t  # exploration decays with in-session step
        alpha = (alpha0 if alpha0 is not None else self.bandit.alpha0) / np.sqrt(decay_k + 1)
        t1 = time.perf_counter(); mu, var = self.bandit.mean_and_var(x)
        if explore == "thompson":
            mu = self.bandit.thompson(x).clamp(-3, 3)
        mu_a = mu[0].cpu().numpy(); var_a = var[0].cpu().numpy(); self.dm.sync(); lat["bandit"] = (time.perf_counter() - t1) * 1e3
        seen = {int(e["item_id"]) for e in evs}
        sas = None; attn = None
        if t == 0 or not self.trained or policy in ("bandit_only", "thompson"):
            stage = "zero_click_bandit"
            t1 = time.perf_counter()
            score_arm = mu_a + alpha * np.sqrt(var_a)
            top_arms = np.argsort(-score_arm)[:6]
            cand = np.array([r for r in range(len(self.ids)) if self.arms[r] in set(top_arms.tolist())
                             and self.ids[r] not in seen])
            cand = cand[np.argsort(-self.pop[cand])][:max(rc["candidates"], 4 * top_k)]
            lat["sasrec"] = 0.0; lat["retrieve"] = (time.perf_counter() - t1) * 1e3
        else:
            stage = "hybrid_sasrec_bandit"
            t1 = time.perf_counter(); u, attn = self.user_vector(evs, attn=False), None; self.dm.sync(); lat["sasrec"] = (time.perf_counter() - t1) * 1e3
            t1 = time.perf_counter()
            sc, ids = self.index.search(u, rc["candidates"] + len(seen)); self.dm.sync()
            keep = [(s, int(i)) for s, i in zip(sc[0], ids[0]) if int(i) not in seen][:rc["candidates"]]
            cand = np.array([self.row_of[i] for _, i in keep]); sas = np.array([s for s, _ in keep], dtype=np.float64)
            lat["retrieve"] = (time.perf_counter() - t1) * 1e3
        t1 = time.perf_counter()
        extra = None; cold_match: List[int] = []
        if self.cold and policy == "hybrid":   # zero-history SKUs: inject if they match the live intent and give them a decaying exposure bonus
            recent = {self.subcats[self.row_of[int(e["item_id"])]] for e in evs[-3:] if int(e["item_id"]) in self.row_of}
            top_arm_set = set(np.argsort(-(mu_a + alpha * np.sqrt(var_a)))[:6].tolist())
            for cid in self.cold:
                r_ = self.row_of[cid]
                match = (self.subcats[r_] in recent) if t > 0 else (self.arms[r_] in top_arm_set)
                if match: cold_match.append(r_)
                if match and r_ not in set(cand.tolist()):
                    cand = np.append(cand, r_)
                    if sas is not None:   # no history -> SASRec affinity is meaningless; use a neutral prior (median of retrieved candidates)
                        sas = np.append(sas, float(np.median(sas)))
            boost = rc.get("cold_boost", 1.2)
            extra = np.array([boost / np.sqrt(self.cold[int(self.ids[r_])] + 1) if int(self.ids[r_]) in self.cold else 0.0 for r_ in cand])
        cm = mu_a[self.arms[cand]]; cv = var_a[self.arms[cand]]
        res = self.reranker.slate(cand, sas, cm, cv, float(alpha / self.cfg.bandit['alpha0']), self.content, self.subcats, self.margin, top_k,
                                  lam=ov.get("mmr_lambda"), bonus_weight=ov.get("bonus_weight"), temperature=ov.get("temperature"), extra=extra)
        # exposure floor: a matching zero-history SKU below its impression cap is guaranteed the last slot (rank = top_k)
        cap = rc.get("cold_exposure_cap", 30)
        eligible = [] if policy != "hybrid" else [r_ for r_ in cold_match if self.cold.get(int(self.ids[r_]), cap) < cap and r_ not in {o["row"] for o in res["items"]}]
        if eligible and len(res["items"]) > rc["above_fold"]:
            r_ = min(eligible, key=lambda q: self.cold[int(self.ids[q])]); last = res["items"][-1]
            res["items"][-1] = dict(row=int(r_), rank=last["rank"], score=last["score"], exploit_score=last["exploit_score"], ucb_bonus=float(rc.get("cold_boost", 1.2)),
                                    propensity=min(o["propensity"] for o in res["items"]), mode="explore")
            res["n_explore"] = sum(o["mode"] == "explore" for o in res["items"]); res["n_exploit"] = len(res["items"]) - res["n_explore"]
        lat["rerank"] = (time.perf_counter() - t1) * 1e3
        items = []
        for o in res["items"]:
            r = o["row"]; row = self.catalog.iloc[r]
            items.append(dict(item_id=int(row.item_id), name=row["name"], category=row.category, collection=row.collection,
                              sub_category=row.sub_category, arm=int(row.arm), price=float(row.price), margin=float(row.margin),
                              rank=o["rank"], score=round(o["score"], 4), propensity=round(o["propensity"], 5),
                              mode=o["mode"], ucb_bonus=round(o["ucb_bonus"], 4)))
        sess["shown"] = [i["item_id"] for i in items]
        if record:
            for i in items:
                if i["item_id"] in self.cold: self.cold[i["item_id"]] += 1
        lat["total"] = (time.perf_counter() - T0) * 1e3
        if record:
            self.telemetry.append({"ts": time.time(), "stage": stage, **{k: round(v, 3) for k, v in lat.items()}})
            self.telemetry = self.telemetry[-2000:]
        return dict(session_id=session_id, stage=stage, t=t, top_k=top_k, alpha=float(alpha), items=items[:top_k],
                    exploration={"explore": res["n_explore"], "exploit": res["n_exploit"]},
                    subcats_above_fold=res["n_subcats_above_fold"], latency_ms={k: round(v, 3) for k, v in lat.items()})

    @torch.no_grad()
    def _plain_policy(self, session_id: str, sess: Dict, policy: str, top_k: int, T0: float, record: bool) -> Dict:
        """Comparison baselines that use none of the hybrid machinery (no MMR, no guardrail, no bandit)."""
        evs = sess["events"]; t = len(evs); seen = {int(e["item_id"]) for e in evs}; lat: Dict[str, float] = {"context_encode": 0.0, "bandit": 0.0, "sasrec": 0.0, "rerank": 0.0}
        t1 = time.perf_counter(); avail = np.array([r for r in range(len(self.ids)) if int(self.ids[r]) not in seen])
        if policy == "random":
            rows = np.random.default_rng(int(hashlib.md5((session_id + str(t)).encode()).hexdigest()[:8], 16)).choice(avail, top_k, replace=False)
        elif policy == "popularity" or t == 0:        # SASRec has nothing to encode at t=0 -> falls back to popularity
            rows = avail[np.argsort(-self.pop[avail])][:top_k]
        else:
            t2 = time.perf_counter(); u = self.user_vector(evs); self.dm.sync(); lat["sasrec"] = (time.perf_counter() - t2) * 1e3
            sc, ids = self.index.search(u, top_k + len(seen)); rows = np.array([self.row_of[int(i)] for i in ids[0] if int(i) not in seen][:top_k])
        lat["retrieve"] = (time.perf_counter() - t1) * 1e3 - lat["sasrec"]
        items = []
        for rank, r in enumerate(rows, 1):
            row = self.catalog.iloc[r]
            items.append(dict(item_id=int(row.item_id), name=row["name"], category=row.category, collection=row.collection, sub_category=row.sub_category,
                              arm=int(row.arm), price=float(row.price), margin=float(row.margin), rank=rank, score=0.0, propensity=round(1.0 / top_k, 5),
                              mode="explore" if policy == "random" else "exploit", ucb_bonus=0.0))
        fold = self.cfg.retrieval["above_fold"]; lat["total"] = (time.perf_counter() - T0) * 1e3
        if record: self.telemetry.append({"ts": time.time(), "stage": policy, **{k: round(v, 3) for k, v in lat.items()}})
        n_ex = sum(i["mode"] == "explore" for i in items)
        return dict(session_id=session_id, stage=policy, t=t, top_k=top_k, alpha=0.0, items=items, exploration={"explore": n_ex, "exploit": len(items) - n_ex},
                    subcats_above_fold=len({i["sub_category"] for i in items[:fold]}), latency_ms={k: round(v, 3) for k, v in lat.items()})

    def attention(self, session_id: str):
        sess = self.store.get(session_id) or {"events": []}
        if not sess["events"]: return None
        _, a = self.user_vector(sess["events"], attn=True); return a

    def feedback(self, session_id: str, item_id: int, action: str, margin: Optional[float] = None, arm: Optional[int] = None) -> Dict:
        if int(item_id) not in self.row_of: raise KeyError("unknown item_id %s" % item_id)
        rw = self.cfg.reward; key = ACTION_REWARD_KEY.get(action)
        if key is None: raise ValueError("unknown action %s" % action)
        row = self.catalog.iloc[self.row_of[int(item_id)]]
        m = float(margin if margin is not None else row.margin)
        reward = {"bounce": rw["bounce"], "engaged_click": rw["engaged_click"], "add_to_cart": rw["add_to_cart"],
                  "purchase": rw["purchase_margin_mult"] * m}[key]
        sess = self._session(session_id)
        with self.lock:
            if action != "bounce":
                ev_action = {"click": "view", "engaged_click": "view", "purchase": "quick_add", "first_session_purchase": "quick_add",
                             "add_to_cart": "quick_add"}.get(action, action)
                self.store.append_event(session_id, {"item_id": int(item_id), "action": ev_action, "ts": float(len(sess["events"]) * 10)})
            x = encode_context(sess.get("context") or {})
            a = int(row.arm) if arm is None else int(arm)
            self.bandit.update(x, a, reward)
        logger.info("bandit_update session=%s item=%s arm=%d action=%s reward=%.3f" % (session_id, item_id, a, action, reward))
        return dict(session_id=session_id, item_id=int(item_id), action=action, reward=round(float(reward), 4), arm=a,
                    bandit_updates=int(self.bandit.k), events_in_session=len(sess["events"]), next_alpha=float(self.bandit.alpha0 / np.sqrt(len(sess["events"]) + 1)))

    # ---- cold start ------------------------------------------------------------
    @torch.no_grad()
    def add_cold_start_item(self, name: str, description: str, category: str, sub_category: Optional[str], price: float, margin: float) -> Dict:
        enr = self.llm.enrich_item(name, description, category, price)
        used_llm = self.llm.last_used_llm
        cat = category if category in set(self.catalog.category) else enr.get("category_guess", category)
        sub = sub_category if sub_category in set(self.catalog.sub_category) else None
        text = " ".join([name, description, " ".join(enr.get("intent_tags", [])), " ".join(enr.get("occasions", []))])
        # content embedding: project text embedding into catalog content space via nearest-neighbour blend of same-category centroid
        e = self._text_vec(text)
        pool = self.catalog[self.catalog.sub_category == sub] if sub else self.catalog[self.catalog.category == cat]
        if pool.empty: pool = self.catalog
        cen = self.content[pool.index.values].mean(0)
        vec = cen / np.linalg.norm(cen) * 0.9 + 0.1 * e
        vec = (vec / np.linalg.norm(vec)).astype(np.float32)
        proto = pool.iloc[0]
        new_id = int(self.ids.max()) + 1
        row = dict(item_id=new_id, name=name, category=proto.category, collection=proto.collection, sub_category=proto.sub_category,
                   arm=int(proto.arm), price=price, margin=margin, attributes=json.dumps({"tier": "new"}),
                   popularity=float(self.pop.mean() * 2), tags=json.dumps(enr))
        with self.lock:
            self.catalog = pd.concat([self.catalog, pd.DataFrame([row])], ignore_index=True)
            self.content = np.vstack([self.content, vec])
            # grow model tables. Table row = mean of same-sub-category rows (scaled to their typical norm) blended with the content projection;
            # id_emb is solved so that content_proj(content) + id_emb == that target (no interaction history needed).
            idx = pool.index.values + 1
            tab = self.model.item_table().detach()
            tgt = 0.8 * tab[idx].mean(0, keepdim=True) + 0.2 * self.model.content_proj(torch.as_tensor(vec, device=self.dev).unsqueeze(0)).detach()
            tgt = tgt / tgt.norm() * tab[idx].norm(dim=1).mean()
            new_id_emb = tgt - self.model.content_proj(torch.as_tensor(vec, device=self.dev).unsqueeze(0)).detach()
            w = torch.cat([self.model.id_emb.weight.data, new_id_emb], 0)
            self.model.id_emb = torch.nn.Embedding.from_pretrained(w, freeze=False, padding_idx=0)
            self.model.content = torch.cat([self.model.content, torch.as_tensor(vec, device=self.dev).unsqueeze(0)], 0)
            self.model.n_items += 1
            self._rebuild_meta()
            self.index.add([new_id], self.model.item_table()[-1:].float().cpu().numpy()); self.cold[new_id] = 0
        return dict(item_id=new_id, enrichment=enr, llm_used=used_llm, sub_category=proto.sub_category, category=proto.category,
                    arm=int(proto.arm), faiss_total=self.index.ntotal, index_backend=self.index.backend)

    _st = None
    def _text_vec(self, text: str) -> np.ndarray:
        """Hash-seeded text vector (deterministic, no model download); dim = content dim."""
        rng = np.random.default_rng(int(hashlib.md5(" ".join(sorted(set(text.lower().split()))).encode()).hexdigest()[:8], 16))
        v = rng.normal(size=self.content.shape[1]); return v / np.linalg.norm(v)

    def health(self) -> Dict:
        return {"status": "ok", "gpu": self.dm.info(), "faiss_index_count": self.index.ntotal, "index_backend": self.index.backend,
                "model_trained": self.trained, "llm_online": self.llm.is_online(), "llm_model": self.llm.model,
                "active_sessions": len(self.store), "bandit_updates": int(self.bandit.k)}
