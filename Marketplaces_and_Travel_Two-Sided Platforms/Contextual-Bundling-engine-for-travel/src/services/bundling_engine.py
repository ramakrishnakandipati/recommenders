"""Orchestrates Stage 1 -> Stage 2 -> Stage 3 (uplift + bandit) -> opaque pricing -> LLM pitch."""
from __future__ import annotations

import datetime as dt
import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from config.settings import (ARM_DISCOUNT, ARMS, FEATURES, HUB_LIST, INDUSTRIES, MARGIN_FLOOR, POLICIES, SIZES,
                             get_settings, resolve_device)
from src.data.catalog import Catalog
from src.data.feature_store import HUB_PEAK, FeatureStore, query_from_frame
from src.models.candidate_gen import CandidateGenerator
from src.models.contextual_bandit import NBABandit
from src.models.synergy_dcn import SynergyScorer, bundle_features, dynamic_discount, opaque_pricing
from src.models.uplift_cate import UpliftModel
from src.services.flows import FlowRunner
from src.services.qwen_client import QwenClient

BRANDS = ["Meridian", "Atlas", "Harbor", "Summit", "Crescent", "Northgate", "Vista", "Pioneer", "Aurora", "Sterling"]
CABINS = ["Economy", "Premium Economy", "Business"]
ARM_ACTION = {
    0: "Show items unbundled at retail (control): no bundle incentive.",
    1: "Offer an all-inclusive convenience package with a single invoice and one approval.",
    2: "Offer a budget-saver opaque package with the deepest hidden discount the margin floor allows.",
    3: "Offer the package plus a trial of a feature the account has not adopted yet.",
}
MONTHS = ["", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


class ValidationError(ValueError):
    pass


class BundlingEngine:
    def __init__(self, device: Optional[str] = None, qwen: Optional[QwenClient] = None):
        s = get_settings()
        self.s = s
        self.device = resolve_device(device)
        self.started = time.time()
        self.accounts = pd.read_parquet(s.data_dir / "accounts.parquet")
        self.acc_by_id = self.accounts.set_index("account_id", drop=False)
        md = s.model_dir
        self.store = FeatureStore.load(md / "feature_store.json")
        self.cat = Catalog(self.device)
        self.cg = CandidateGenerator(self.cat, self.store, self.device).load(md)
        self.scorer = SynergyScorer.load(md / "dcn.pt", self.device)
        self.uplift = UpliftModel.load(md / "uplift.joblib", self.device)
        self.bandit = NBABandit.load(md / "bandit.pt", self.device)
        self.qwen = qwen or QwenClient()
        self.qwen.start_monitor()
        self.lock = threading.RLock()
        self._last: Dict[str, dict] = {}
        self.latencies: deque = deque(maxlen=500)
        self.margin_audit: deque = deque(maxlen=300)
        self._chart_cache: Dict[tuple, dict] = {}
        self.flows = FlowRunner(self)
        (s.out_dir / "logs").mkdir(exist_ok=True)

    # ------------------------------------------------------------------ helpers
    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    @staticmethod
    def _name(prefix: str, item_id: str, city: str) -> str:
        return f"{BRANDS[int(item_id[1:]) % len(BRANDS)]} {prefix} {city}"

    def get_account(self, account_id: str, overrides: Optional[dict] = None) -> dict:
        if account_id not in self.acc_by_id.index:
            raise KeyError(f"unknown account_id '{account_id}'")
        a = self.acc_by_id.loc[account_id].to_dict()
        for k, allowed in (("policy_tier", POLICIES), ("company_size", SIZES)):
            if overrides and overrides.get(k):
                if overrides[k] not in allowed:
                    raise ValidationError(f"{k} must be one of {allowed}")
                a[k] = overrides[k]
        a["ind_idx"] = INDUSTRIES.index(a["industry"])
        return a

    def parse_trip(self, req: dict) -> dict:
        try:
            origin, dest = str(req["origin"]).upper(), str(req["destination"]).upper()
            dur, party = int(req["trip_duration_days"]), int(req["party_size"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValidationError(f"missing or invalid field: {e}")
        if origin not in HUB_LIST or dest not in HUB_LIST:
            raise ValidationError(f"origin/destination must be one of {HUB_LIST}")
        if origin == dest:
            raise ValidationError("origin and destination must differ")
        if not 1 <= dur <= 30:
            raise ValidationError("trip_duration_days must be between 1 and 30")
        if not 1 <= party <= 20:
            raise ValidationError("party_size must be between 1 and 20")
        try:
            d = dt.date.fromisoformat(str(req.get("departure_date") or (dt.date.today() + dt.timedelta(days=21)).isoformat())[:10])
        except ValueError:
            raise ValidationError("departure_date must be ISO format YYYY-MM-DD")
        lead = int(np.clip((d - dt.date.today()).days, 1, 90))
        return {"origin": origin, "destination": dest, "duration": dur, "party": party, "month": d.month,
                "dow": d.weekday(), "lead_days": lead, "departure_date": d.isoformat()}

    def _context(self, acct: dict, trip: dict):
        row = {k: v for k, v in acct.items() if k != "adopted_features"}
        df = pd.DataFrame([{**row, **trip}])
        return self.store.context_frame(df).to_numpy(np.float32), self.store.context(df), df

    # ------------------------------------------------------------------ main flow
    def recommend(self, req: dict, record: bool = True) -> dict:
        t_start = time.perf_counter()
        if "account_id" not in req:
            raise ValidationError("account_id is required")
        acct = self.get_account(str(req["account_id"]), {"policy_tier": req.get("policy_tier"), "company_size": req.get("company_size")})
        trip = self.parse_trip(req)
        ctx_raw, ctx, df = self._context(acct, trip)
        dev = self.device
        lat: Dict[str, float] = {}
        with self.lock:
            # ---------------- Stage 1
            self._sync(); t = time.perf_counter()
            cands = self.cg.generate(ctx[0], trip, acct)
            self._sync(); lat["stage1_gpu_ms"] = (time.perf_counter() - t) * 1e3
            # ---------------- Stage 2
            t = time.perf_counter()
            N = len(cands)
            F = lambda v: torch.full((N,), float(v), device=dev)
            ctx_t = torch.as_tensor(ctx, device=dev).expand(N, -1)
            q_t = torch.as_tensor(query_from_frame(df)[0], device=dev, dtype=torch.float32).expand(N, -1)
            common = dict(month=F(trip["month"]), duration=F(trip["duration"]), party=F(trip["party"]),
                          remaining=F(acct["remaining_budget_usd"]))
            feats0 = bundle_features(self.cat, ctx_t, q_t, cands.h, cands.f, cands.a, discount=F(0.0), **common)
            p0, _ = self.scorer.predict(feats0)
            self._sync(); lat["stage2_dcn_ms"] = (time.perf_counter() - t) * 1e3
            # ---------------- Stage 3: causal uplift + bandit
            t = time.perf_counter()
            tau = self.uplift.predict(ctx_raw, interval=True)
            value = float(tau["value"][0])
            suppress = value <= 0
            segment = str(self.uplift.segment(tau["value"])[0])
            allowed = np.array([True, True, not suppress, True])
            policy = self.s.bandit_policy
            sel = self.bandit.select(ctx, policy, allowed)
            arm = int(sel["arm"][0])
            self._sync(); lat["stage3_bandit_ms"] = (time.perf_counter() - t) * 1e3
            # ---------------- Opaque pricing + re-score at the actual discount
            t = time.perf_counter()
            base = 0.0 if suppress else ARM_DISCOUNT[arm]
            price = opaque_pricing(cands.retail, cands.supplier, dynamic_discount(base, p0))
            feats1 = bundle_features(self.cat, ctx_t, q_t, cands.h, cands.f, cands.a, discount=price["discount"], **common)
            p1, _ = self.scorer.predict(feats1)
            exp_value = p1 * price["net_margin_usd"]
            order = torch.argsort(exp_value, descending=True).cpu().numpy()
            picks, seen = [], set()
            h_cpu = cands.h.cpu().numpy()
            for i in order:                                     # prefer distinct hotels in the top-3
                if h_cpu[i] not in seen:
                    picks.append(int(i)); seen.add(h_cpu[i])
                if len(picks) == 3:
                    break
            for i in order:
                if len(picks) == 3:
                    break
                if int(i) not in picks:
                    picks.append(int(i))
            self._sync(); lat["pricing_ms"] = (time.perf_counter() - t) * 1e3
            cpu = lambda x: x.detach().cpu().numpy()
            P = {k: cpu(v) for k, v in price.items()}
            pc0, pc1, ev, aff = cpu(p0), cpu(p1), cpu(exp_value), cpu(cands.affinity)
            hi, fi, ai = cpu(cands.h), cpu(cands.f), cpu(cands.a)
            retail, supplier = cpu(cands.retail), cpu(cands.supplier)
            pol_ok, bud_ok = cpu(cands.policy_ok), cpu(cands.budget_ok)

        bundles = [self._bundle_json(r + 1, i, trip, acct, hi, fi, ai, retail, supplier, P, pc0, pc1, ev, aff, pol_ok, bud_ok, suppress)
                   for r, i in enumerate(picks[:3])]
        miss = [f for f in FEATURES if f not in acct["adopted_features"]]
        sidx = float(1.0 + 0.3 * np.cos(2 * np.pi * (trip["month"] - HUB_PEAK[trip["destination"]]) / 12))
        season_note = (f"{trip['destination']} is in peak season for {MONTHS[trip['month']]} (demand index {sidx:.2f}); an early package lock-in protects rates."
                       if sidx > 1.15 else f"{MONTHS[trip['month']]} is a shoulder/low-demand period for {trip['destination']} (index {sidx:.2f}), so rates are favourable.")
        nudge = f"Includes a complimentary trial of the {miss[0].replace('_', ' ')} feature." if arm == 3 and miss else None
        # ---------------- LLM pitch
        t = time.perf_counter()
        pitch_ctx = {"account": {k: acct[k] for k in ("company_size", "industry", "policy_tier")}, "trip": trip,
                     "bundle": bundles[0], "season_note": season_note, "nudge": nudge, "nba_action": ARM_ACTION[arm]}
        pitch = self.qwen.generate_pitch(pitch_ctx) if req.get("use_llm_pitch", True) else \
            {"text": self.qwen.template_pitch(pitch_ctx), "source": "template", "model": "deterministic-template"}
        lat["llm_ms"] = (time.perf_counter() - t) * 1e3
        lat["total_ms"] = (time.perf_counter() - t_start) * 1e3
        lat = {k: round(v, 2) for k, v in lat.items()}

        mean, std, lcb, ucb, probs = (sel[k][0] for k in ("mean", "std", "lcb", "ucb", "probs"))
        greedy = int(np.argmax(np.where(allowed, mean, -1e9)))
        result = {
            "account": {"account_id": acct["account_id"], "company_size": acct["company_size"], "policy_tier": acct["policy_tier"],
                        "industry": acct["industry"], "remaining_budget_usd": float(acct["remaining_budget_usd"]),
                        "telemetry_sparsity_score": float(acct["telemetry_sparsity_score"]), "adopted_features": list(acct["adopted_features"])},
            "trip": trip,
            "bandit": {"policy": policy, "arm": ARMS[arm], "arm_index": arm, "action": ARM_ACTION[arm], "alpha": self.bandit.alpha,
                       "explored": arm != greedy,
                       "arms": [{"arm": ARMS[k], "mean": float(mean[k]), "std": float(std[k]), "lcb": float(lcb[k]), "ucb": float(ucb[k]),
                                 "selection_prob": float(probs[k]), "allowed": bool(allowed[k])} for k in range(4)],
                       "n_online_updates": self.bandit.n_updates},
            "uplift": {"tau_ndr_90d": float(tau["tau_ndr"][0]), "tau_ndr_ci90": [float(tau["tau_ndr_lo"][0]), float(tau["tau_ndr_hi"][0])],
                       "tau_feature_adoption": float(tau["tau_adopt"][0]), "composite_value": value, "segment": segment,
                       "discount_suppressed": bool(suppress),
                       "note": "Sure Thing: discount suppressed (tau <= 0)" if suppress else "Discount permitted"},
            "bundles": bundles, "pitch": pitch,
            "candidate_stats": {k: v for k, v in cands.stats.items()} | {"n_scored": int(N)},
            "stage_stats": {"p_book_retail_mean": float(pc0.mean()), "p_book_retail_max": float(pc0.max()),
                            "p_book_final_mean": float(pc1.mean()), "p_book_final_max": float(pc1.max()),
                            "discount_mean_pct": float(P["discount"].mean() * 100), "n_discounted": int(P["applied"].sum()),
                            "exp_value_best": float(ev.max()), "exp_value_median": float(np.median(ev)),
                            "affinity_top3_mean": float(np.mean([aff[i].mean() for i in picks[:3]]))},
            "latency_ms": lat, "device": self.device,
        }
        if record:
            self._last[acct["account_id"]] = {"ctx": ctx, "ctx_raw": ctx_raw, "arm": arm}
            self.latencies.append(lat)
            entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "account_id": acct["account_id"], "arm": ARMS[arm],
                     "n_bundles": len(bundles), "min_margin_pct": min(b["pricing"]["net_margin_pct"] for b in bundles),
                     "max_discount_pct": max(b["pricing"]["discount_applied_pct"] for b in bundles), "floor": MARGIN_FLOOR,
                     "floor_ok": all(b["pricing"]["net_margin_pct"] >= MARGIN_FLOOR - 1e-6 for b in bundles),
                     "discount_suppressed": bool(suppress)}
            self.margin_audit.append(entry)
            with open(self.s.out_dir / "logs" / "margin_audit.jsonl", "a") as fh:
                fh.write(json.dumps(entry) + "\n")
        return result

    def _bundle_json(self, rank, i, trip, acct, hi, fi, ai, retail, supplier, P, pc0, pc1, ev, aff, pol_ok, bud_ok, suppress) -> dict:
        h = self.cat.df["hotel"].iloc[int(hi[i])]
        f = self.cat.df["flight"].iloc[int(fi[i])]
        a = self.cat.df["activity"].iloc[int(ai[i])]
        rooms = int(np.ceil(trip["party"] / h.occupancy_per_room))
        ref = {"hotel": float(h.base_price * trip["duration"] * rooms), "flight": float(f.base_price * trip["party"]),
               "activity": float(a.base_price * trip["party"])}
        applied = bool(P["applied"][i])
        pricing = {
            "package_total": round(float(P["package_total"][i]), 2), "unbundled_retail_total": round(float(retail[i]), 2),
            "savings_usd": round(float(P["savings_usd"][i]), 2), "savings_pct": round(float(P["savings_usd"][i] / retail[i] * 100), 2),
            "discount_applied_pct": round(float(P["discount"][i] * 100), 2), "opaque": True, "components_hidden": True,
            "net_margin_usd": round(float(P["net_margin_usd"][i]), 2), "net_margin_pct": round(float(P["net_margin_pct"][i]), 4),
            "supplier_cost": round(float(supplier[i]), 2), "margin_floor": MARGIN_FLOOR, "floor_ok": bool(P["net_margin_pct"][i] >= MARGIN_FLOOR - 1e-6),
            "discount_cap_pct": round(float(P["discount_cap"][i] * 100), 2), "reference_retail_components": {k: round(v, 2) for k, v in ref.items()},
        }
        return {
            "rank": rank, "bundle_id": f"{h.item_id}-{f.item_id}-{a.item_id}",
            "hotel": {"id": h.item_id, "name": self._name("Hotel", h.item_id, h.city), "city": h.city, "star": int(h.star),
                      "rating": float(h.rating), "rooms": rooms, "nights": trip["duration"], "preferred": bool(h.preferred)},
            "flight": {"id": f.item_id, "route": f"{f.origin}->{f.city}", "cabin": int(f.cabin), "cabin_name": CABINS[int(f.cabin)],
                       "stops": int(f.stops), "duration_hr": float(f.duration_hr), "depart_hour": int(f.depart_hour), "preferred": bool(f.preferred)},
            "activity": {"id": a.item_id, "city": a.city, "category": int(a.category), "category_name": a.category_name,
                         "duration_hr": float(a.duration_hr), "team_friendly": bool(a.team_friendly)},
            "pricing": pricing,
            "scores": {"p_book_at_retail": round(float(pc0[i]), 4), "p_book": round(float(pc1[i]), 4), "expected_margin_value": round(float(ev[i]), 2),
                       "affinity": {"hotel": round(float(aff[i][0]), 4), "flight": round(float(aff[i][1]), 4), "activity": round(float(aff[i][2]), 4)}},
            "badges": {"policy_compliant": bool(pol_ok[i]), "within_budget": bool(bud_ok[i]), "margin_floor_ok": pricing["floor_ok"],
                       "capacity_ok": True, "opaque_discount": applied, "discount_suppressed": bool(suppress),
                       "preferred_supplier": bool(h.preferred or f.preferred)},
        }

    # ------------------------------------------------------------------ feedback
    def feedback(self, fb: dict) -> dict:
        for k in ("account_id", "arm_chosen", "converted", "net_margin", "feature_adopted"):
            if k not in fb:
                raise ValidationError(f"missing field '{k}'")
        acct = self.get_account(str(fb["account_id"]))
        arm = fb["arm_chosen"]
        if isinstance(arm, str):
            if arm not in ARMS:
                raise ValidationError(f"arm_chosen must be one of {ARMS}")
            arm = ARMS.index(arm)
        arm = int(arm)
        if not 0 <= arm < len(ARMS):
            raise ValidationError("arm_chosen index out of range")
        converted = bool(fb["converted"])
        margin = float(fb["net_margin"]) if converted else 0.0
        adopted = 1.0 if bool(fb["feature_adopted"]) and converted else 0.0
        last = self._last.get(acct["account_id"])
        if last is None:                                             # no live context: neutral 3-night, 2-traveller trip
            trip = {"origin": "NYC", "destination": "LON", "duration": 3, "party": 2, "month": dt.date.today().month,
                    "dow": 1, "lead_days": 21}
            ctx_raw, ctx, _ = self._context(acct, trip)
            last = {"ctx": ctx, "ctx_raw": ctx_raw}
        pred_lift = 0.0
        if arm > 0:
            pred_lift = float(np.clip(self.uplift.predict(last["ctx_raw"])["tau_ndr"][0], -0.1, 0.2))
        s = self.s
        reward = s.w_margin * margin / 100.0 + s.w_adopt * adopted + s.w_ndr * pred_lift
        pol = s.bandit_policy
        m0, sd0 = self.bandit.score(last["ctx"], pol)
        _, sd_lin0 = self.bandit.score(last["ctx"], "linucb")
        self.bandit.update(last["ctx"], np.array([arm]), np.array([reward], np.float32))
        m1, sd1 = self.bandit.score(last["ctx"], pol)
        _, sd_lin1 = self.bandit.score(last["ctx"], "linucb")
        event = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "account_id": acct["account_id"], "arm": ARMS[arm], "converted": converted,
                 "net_margin": margin, "feature_adopted": bool(adopted), "predicted_ndr_lift": pred_lift, "reward": reward}
        with self.lock:
            with open(s.data_dir / "feedback_events.jsonl", "a") as fh:
                fh.write(json.dumps(event) + "\n")
        return {"status": "updated", "event": event, "arm": ARMS[arm], "reward": reward,
                "reward_components": {"margin_term": s.w_margin * margin / 100.0, "adoption_term": s.w_adopt * adopted,
                                      "ndr_lift_term": s.w_ndr * pred_lift},
                "posterior": {"policy": pol, "mean_before": float(m0[0][arm]), "mean_after": float(m1[0][arm]),
                              "std_before": float(sd0[0][arm]), "std_after": float(sd1[0][arm]),
                              "linucb_std_before": float(sd_lin0[0][arm]), "linucb_std_after": float(sd_lin1[0][arm])},
                "n_online_updates": self.bandit.n_updates}

    def reset_bandit(self) -> dict:
        self.bandit = NBABandit.load(self.s.model_dir / "bandit.pt", self.device)
        return {"status": "reset", "n_online_updates": 0}

    # ------------------------------------------------------------------ read APIs
    def accounts_list(self, limit: int = 50, offset: int = 0, size: Optional[str] = None, policy: Optional[str] = None,
                      sparse: Optional[bool] = None) -> dict:
        df = self.accounts
        if size:
            df = df[df.company_size == size]
        if policy:
            df = df[df.policy_tier == policy]
        if sparse is not None:
            df = df[(df.telemetry_sparsity_score >= 0.5) == sparse]
        total = len(df)
        page = df.iloc[offset: offset + limit]
        recs = []
        for r in page.itertuples():
            recs.append({"account_id": r.account_id, "company_size": r.company_size, "industry": r.industry, "policy_tier": r.policy_tier,
                         "quarterly_budget_usd": r.quarterly_budget_usd, "remaining_budget_usd": r.remaining_budget_usd,
                         "historical_ndr": r.historical_ndr, "adopted_features": list(r.adopted_features),
                         "telemetry": {"sessions": int(r.telemetry_sessions), "sparsity_score": r.telemetry_sparsity_score,
                                       "observed_attach_rate": r.observed_attach_rate, "observed_conv_rate": r.observed_conv_rate,
                                       "sparse": bool(r.telemetry_sparsity_score >= 0.5)}})
        return {"total": total, "offset": offset, "limit": limit, "accounts": recs}

    def gpu_status(self) -> dict:
        if not torch.cuda.is_available():
            return {"cuda_available": False, "device": "cpu", "torch": torch.__version__}
        free, total = torch.cuda.mem_get_info()
        out = {"cuda_available": True, "device": self.device, "name": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "cuda_version": torch.version.cuda, "vram_total_mb": round(total / 2**20), "vram_used_mb": round((total - free) / 2**20),
               "vram_process_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
               "vram_process_reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1)}
        try:
            out["utilization_pct"] = torch.cuda.utilization()
        except Exception:
            out["utilization_pct"] = None
        return out

    def health(self) -> dict:
        return {"status": "ok", "device": self.device, "gpu": self.gpu_status(), "uptime_s": round(time.time() - self.started, 1),
                "models": {"stage1_xgb": len(self.cg.models) == 3, "stage2_dcnv2": True, "uplift_cate": self.uplift.backend,
                           "bandit": True, "bandit_online_updates": self.bandit.n_updates, "catalog_items": len(self.cat)},
                "llm": self.qwen.health()}

    def metrics(self) -> dict:
        p = self.s.out_dir / "metrics.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def live_latency(self) -> dict:
        if not self.latencies:
            return {}
        keys = list(self.latencies[0].keys())
        return {k: {"mean": float(np.mean([l[k] for l in self.latencies])), "p95": float(np.percentile([l[k] for l in self.latencies], 95)),
                    "n": len(self.latencies)} for k in keys}

    def chart_audit(self, only: Optional[str] = None) -> dict:
        m = self.metrics()
        charts = sorted(self.s.chart_dir.glob("*.png"))
        if only:
            charts = [c for c in charts if c.name == only]
        items = []
        for c in charts:
            key = (c.name, c.stat().st_mtime, self.qwen.health()["reachable"])
            if key not in self._chart_cache:
                self._chart_cache[key] = self.qwen.audit_chart(c, m)
            items.append(self._chart_cache[key])
        ope = {r["policy"]: r for r in m.get("ope", {}).get("table", [])}
        head = ""
        if ope:
            head = (f"Contextual bandit DR value: Neural-TS {ope['Neural-TS']['dr']:.2f}, LinUCB {ope['LinUCB (greedy)']['dr']:.2f} vs logging "
                    f"{ope['Logging policy']['dr']:.2f} (oracle {ope['Oracle best arm']['true_value']:.2f}). ")
        live = any(i["source"] == "qwen-vl" for i in items)
        return {"executive_summary": head + f"{len(items)} chart(s) audited by " + ("qwen3-vl-30b-a3b-instruct." if live else "the offline heuristic auditor (VLM unreachable)."),
                "charts": items, "llm": self.qwen.health()}
