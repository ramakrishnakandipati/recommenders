"""Production Flask REST API with Flasgger Swagger UI (/apidocs), CORS and structured request logging."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from flasgger import Swagger
from flask import Flask, g, jsonify, request, send_file
from flask_cors import CORS
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.config import load_settings, out_dir
from src.data.feature_store import METRO_NAMES
from src.ranking.flows import FLOWS, resolve_user, run_example
from src.ranking.pipeline import POLICIES, FeedPipeline, RankRequest
from src.ranking.utility import DEFAULT_WEIGHTS
from src.utils.device import setup_logging
from src.utils.llm_client import LLMClient, clamp_weights

log = logging.getLogger("api")


class Weights(BaseModel):
    w_ctr: Optional[float] = Field(None, ge=0, le=1)
    w_margin: Optional[float] = Field(None, ge=0, le=1)
    w_gmv: Optional[float] = Field(None, ge=0, le=1)
    w_repeat: Optional[float] = Field(None, ge=0, le=1)
    lambda_eta: Optional[float] = Field(None, ge=0, le=1)
    fairness_strength: Optional[float] = Field(None, ge=0, le=1)
    liquidity_boost: Optional[float] = Field(None, ge=0, le=1)
    diversity_lambda: Optional[float] = Field(None, ge=0, le=1)

    def as_dict(self) -> Dict[str, float]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class RankBody(BaseModel):
    user_id: int = Field(ge=0)
    metro: Optional[str] = None
    h3_cell: Optional[str] = None
    hour: float = Field(19.0, ge=0, lt=24)
    lead_days: float = Field(3.0, ge=0, le=60)
    weekend: bool = False
    weights: Weights = Weights()
    policy: Literal["pure_relevance", "margin_only", "balanced"] = "balanced"
    n_slots: int = Field(20, ge=1, le=50)
    compare_unconstrained: bool = True
    update_duals: bool = False

    @field_validator("metro")
    @classmethod
    def _metro(cls, v):
        if v is not None and v not in METRO_NAMES:
            raise ValueError(f"metro must be one of {METRO_NAMES}")
        return v


class SimBody(BaseModel):
    n_sessions: int = Field(500, ge=10, le=2000)
    weights: Weights = Weights()
    refresh: bool = False


class FlowBody(BaseModel):
    flow_id: Optional[str] = None
    example_index: int = Field(0, ge=0, le=9)
    user_id: Optional[int] = Field(None, ge=0)          # custom example
    metro: Optional[str] = None
    hour: float = Field(19.0, ge=0, lt=24)
    lead_days: float = Field(2.0, ge=0, le=60)
    weekend: bool = False
    weights: Weights = Weights()


class AuditBody(BaseModel):
    mode: Literal["explain", "listing_vlm", "policy_from_text"] = "explain"
    user_id: Optional[int] = Field(None, ge=0)
    listing_id: Optional[int] = Field(None, ge=0)
    use_image: bool = True
    weights: Weights = Weights()
    goal: Optional[str] = Field(None, max_length=1000)
    dry_run: bool = False
    hour: float = 19.0
    lead_days: float = 3.0


def create_app(pipeline: Optional[FeedPipeline] = None, llm: Optional[LLMClient] = None) -> Flask:
    cfg = load_settings()
    app = Flask(__name__)
    CORS(app)
    app.config["SWAGGER"] = {"title": "Marketplace Dynamic Feed Ranking API", "uiversion": 3, "version": "1.0.0"}
    Swagger(app, template={"info": {"title": "Marketplace Dynamic Feed Ranking API", "version": "1.0.0",
                                    "description": "4-stage GPU feed ranking (geo+FAISS -> PLE -> utility -> constrained re-rank) with a Qwen3-VL merchandising co-pilot."}})
    state: Dict[str, Any] = {"pipe": pipeline, "llm": llm or LLMClient(), "lock": threading.RLock()}

    def pipe() -> FeedPipeline:
        with state["lock"]:
            if state["pipe"] is None:
                state["pipe"] = FeedPipeline.load()
            return state["pipe"]

    @app.before_request
    def _start() -> None:
        g.t0, g.rid = time.perf_counter(), uuid.uuid4().hex[:8]

    @app.after_request
    def _log(resp):
        ms = (time.perf_counter() - g.get("t0", time.perf_counter())) * 1000
        if not request.path.startswith(("/flasgger", "/apidocs", "/apispec", "/static")):
            log.info(json.dumps({"rid": g.get("rid"), "method": request.method, "path": request.path, "status": resp.status_code, "ms": round(ms, 2)}))
        resp.headers["X-Request-ID"] = g.get("rid", "")
        return resp

    def bad(msg: Any, code: int = 400):
        return jsonify({"error": msg}), code

    def body(model):
        try:
            return model.model_validate(request.get_json(silent=True) or {}), None
        except ValidationError as e:
            return None, bad(json.loads(e.json()))

    def report(name: str) -> Optional[dict]:
        p = out_dir("reports") / name
        return json.loads(p.read_text()) if p.exists() else None

    # ------------------------------------------------------------------ health
    @app.get("/health")
    def health():
        """Service health: CUDA device, VRAM, model versions, vector-index backend and local LLM connectivity.
        ---
        tags: [system]
        responses:
          200: {description: Health report}
        """
        try:
            h = pipe().health()
            h["status"] = "ok"
        except Exception as e:
            h = {"status": "degraded", "error": str(e)}
        h["llm"] = state["llm"].status()
        from src.utils.device import gpu_mem_snapshot
        h["gpu"] = gpu_mem_snapshot()
        return jsonify(h)

    # -------------------------------------------------------------------- rank
    @app.post("/api/v1/rank")
    def rank():
        """Run the full 4-stage ranking pipeline for a user/session.
        ---
        tags: [ranking]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [user_id]
              properties:
                user_id: {type: integer, example: 5}
                metro: {type: string, example: Miami}
                h3_cell: {type: string}
                hour: {type: number, example: 19}
                lead_days: {type: number, example: 2}
                weekend: {type: boolean}
                policy: {type: string, enum: [pure_relevance, margin_only, balanced]}
                n_slots: {type: integer, example: 20}
                compare_unconstrained: {type: boolean}
                update_duals: {type: boolean}
                weights:
                  type: object
                  properties:
                    w_margin: {type: number}
                    w_gmv: {type: number}
                    fairness_strength: {type: number}
                    liquidity_boost: {type: number}
                    diversity_lambda: {type: number}
        responses:
          200: {description: Ranked feed with waterfall counts, decomposed scores and per-stage latency (ms)}
          400: {description: Invalid request}
        """
        b, err = body(RankBody)
        if err: return err
        p = pipe()
        if b.user_id >= len(p.fs.U): return bad(f"user_id must be < {len(p.fs.U)}")
        req = RankRequest(user_id=b.user_id, metro=b.metro, h3_cell=b.h3_cell, hour=b.hour, lead_days=b.lead_days, weekend=b.weekend,
                          weights=b.weights.as_dict(), policy=b.policy, n_slots=b.n_slots, update_duals=b.update_duals)
        try:
            with state["lock"]:
                res = p.rank(req)
                if b.compare_unconstrained and b.policy != "pure_relevance":
                    base = RankRequest(**{**req.__dict__, "policy": "pure_relevance", "update_duals": False})
                    res["unconstrained"] = {"items": p.rank(base)["items"]}
        except Exception as e:  # invalid h3 cell etc.
            log.exception("rank failed")
            return bad(str(e), 400 if "cell" in str(e).lower() else 500)
        return jsonify(res)

    # ---------------------------------------------------------------- simulate
    @app.post("/api/v1/simulate_policy")
    def simulate_policy():
        """Counterfactual batch simulation (Pure Relevance vs Margin-Only vs Balanced Two-Sided).
        ---
        tags: [ranking]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                n_sessions: {type: integer, example: 500}
                refresh: {type: boolean}
                weights: {type: object}
        responses:
          200: {description: GMV, net margin, cancellation rate, fill rate and seller exposure Gini per policy}
        """
        b, err = body(SimBody)
        if err: return err
        w = b.weights.as_dict()
        cached = report("policy_sim.json")
        if cached and not b.refresh and not w and b.n_sessions == cached["n_sessions"]:
            return jsonify({**cached, "cached": True})
        p = pipe(); out: Dict[str, Any] = {}
        with state["lock"]:
            for pol in POLICIES:
                r = p.simulate(pol, n_sessions=b.n_sessions, weights=w if pol == "balanced" else None, record_history=False); r.pop("_exposure")
                out[pol] = {k: (float(v) if isinstance(v, (int, float)) or hasattr(v, "item") else v) for k, v in r.items()}
        res = {"n_sessions": b.n_sessions, "policies": out, "cached": False, "weights": w}
        if not w and b.n_sessions == 500:
            (out_dir("reports") / "policy_sim.json").write_text(json.dumps({"n_sessions": 500, "policies": out}, indent=2))
        return jsonify(res)

    # -------------------------------------------------------------------- flows
    @app.get("/api/v1/flows")
    def flows():
        """Catalogue of worked end-to-end flows (each has >= 2 concrete examples).
        ---
        tags: [flows]
        responses:
          200: {description: Flow definitions with resolved user ids}
        """
        p = pipe()
        out = []
        for f in FLOWS:
            out.append({k: f[k] for k in ("id", "title", "lever", "story")} | {"examples": [{"name": e["name"], "user_id": resolve_user(p, e), "metro": e["metro"], "hour": e["hour"], "lead_days": e["lead_days"], "weights": e["weights"]} for e in f["examples"]]})
        return jsonify({"flows": out})

    @app.post("/api/v1/flow")
    def flow():
        """Run one example through all 4 stages under three policies, returning per-stage metrics and oracle expected outcomes (per 1,000 sessions).
        ---
        tags: [flows]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                flow_id: {type: string, example: distressed_stay}
                example_index: {type: integer, example: 0}
                user_id: {type: integer, description: "custom example (omit flow_id)"}
                metro: {type: string}
                hour: {type: number}
                lead_days: {type: number}
                weekend: {type: boolean}
                weights: {type: object}
        responses:
          200: {description: Stage metrics + outcomes per policy}
          400: {description: Invalid request}
        """
        b, err = body(FlowBody)
        if err: return err
        p = pipe()
        if b.flow_id:
            f = next((f for f in FLOWS if f["id"] == b.flow_id), None)
            if not f or b.example_index >= len(f["examples"]): return bad("unknown flow_id / example_index")
            ex, uid = f["examples"][b.example_index], None
        else:
            if b.user_id is None or b.user_id >= len(p.fs.U): return bad("user_id required (or give flow_id)")
            ex, uid = {"name": "custom", "metro": b.metro or p.fs.U["metro"].iat[b.user_id], "hour": b.hour, "lead_days": b.lead_days, "weekend": b.weekend, "weights": b.weights.as_dict()}, b.user_id
        with state["lock"]:
            res = run_example(p, ex, uid)
        for pol in res["policies"].values(): pol.pop("items", None)
        return jsonify(res)

    # --------------------------------------------------------------------- LLM
    @app.post("/api/v1/llm/audit_feed")
    def audit_feed():
        """Qwen3-VL ranking auditor & merchandising co-pilot (falls back to deterministic mock if the endpoint is unreachable).
        ---
        tags: [llm]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                mode: {type: string, enum: [explain, listing_vlm, policy_from_text]}
                user_id: {type: integer, example: 5}
                listing_id: {type: integer}
                use_image: {type: boolean}
                goal: {type: string, example: Maximize weekend hotel fill rate in Miami without hurting cancellation rate}
                dry_run: {type: boolean}
                weights: {type: object}
        responses:
          200: {description: Explanation / listing analysis / tuned weights}
          400: {description: Invalid request}
        """
        b, err = body(AuditBody)
        if err: return err
        p, llm = pipe(), state["llm"]
        if b.mode == "listing_vlm":
            if b.listing_id is None or b.listing_id >= len(p.fs.L): return bad("listing_id required and must be valid")
            row = p.fs.L.iloc[b.listing_id].to_dict()
            res = llm.analyze_listing(row, row["image_path"] if b.use_image else None)
            return jsonify({"mode": "listing_vlm", "listing_id": b.listing_id, "analysis": res, "llm": res.get("mode")})
        if b.mode == "policy_from_text":
            if not b.goal: return bad("goal is required")
            cur = {**DEFAULT_WEIGHTS, **b.weights.as_dict()}
            res = llm.policy_from_text(b.goal, cur)
            res["weights"] = {**cur, **clamp_weights(res["weights"])}
            llm_mode = res.pop("mode", "mock")
            out = {**res, "mode": "policy_from_text", "goal": b.goal, "llm": llm_mode}
            if b.dry_run:
                with state["lock"]:
                    base = p.simulate("balanced", n_sessions=100, weights=cur, record_history=False); new = p.simulate("balanced", n_sessions=100, weights=res["weights"], record_history=False)
                keys = ("gmv", "net_margin", "cancel_rate", "fill_rate", "distressed_fill_rate", "exposure_gini")
                out["dry_run"] = {"baseline": {k: float(base[k]) for k in keys}, "proposed": {k: float(new[k]) for k in keys}, "delta": {k: float(new[k] - base[k]) for k in keys}}
            return jsonify(out)
        # explain
        if b.user_id is None or b.user_id >= len(p.fs.U): return bad("user_id required and must be valid")
        with state["lock"]:
            r = p.rank(RankRequest(user_id=b.user_id, hour=b.hour, lead_days=b.lead_days, weights=b.weights.as_dict()))
        items = r["items"]
        if b.listing_id is not None:
            items = [it for it in items if it["listing_id"] == b.listing_id]
            if not items: return jsonify({"mode": "explain", "explanations": [], "note": f"listing {b.listing_id} is not in this user's top-{len(r['items'])} feed"})
        else:
            items = items[:5]
        ex = [{"listing_id": it["listing_id"], "rank": it["rank"], **llm.audit_item(it)} for it in items]
        return jsonify({"mode": "explain", "explanations": ex, "llm": ex[0]["mode"] if ex else llm.status()["mode"]})

    # ------------------------------------------------------- UI support routes
    @app.get("/api/v1/meta")
    def meta():
        """Metros, user personas and a catalog summary for UI pickers.
        ---
        tags: [system]
        responses:
          200: {description: Metadata}
        """
        p = pipe()
        U = p.fs.U
        personas = U.groupby(["metro", "tier_name"]).head(2)[["user_id", "metro", "tier_name", "pref1", "repeat_prop"]].to_dict("records")
        from src.data.feature_store import CATEGORIES
        for r in personas: r["pref_category"] = CATEGORIES[int(r.pop("pref1"))]
        return jsonify({"metros": METRO_NAMES, "personas": personas, "n_users": len(U), "n_listings": len(p.fs.L), "default_weights": DEFAULT_WEIGHTS, "policies": list(POLICIES)})

    @app.get("/api/v1/reports/<name>")
    def get_report(name: str):
        """Return a saved JSON report (pareto, fairness, latency, policy_sim, ple_history, metrics).
        ---
        tags: [system]
        parameters:
          - {in: path, name: name, type: string, required: true}
        responses:
          200: {description: Report JSON}
          404: {description: Unknown report}
        """
        files = {"metrics": out_dir("models") / "metrics.json", "data_meta": out_dir("data") / "data_meta.json"}
        for n in ("pareto", "fairness", "latency", "policy_sim", "ple_history", "two_tower_history", "flows"):
            files[n] = out_dir("reports") / f"{n}.json"
        f = files.get(name)
        if not f or not f.exists(): return bad("unknown or missing report", 404)
        return jsonify(json.loads(f.read_text()))

    @app.get("/api/v1/listing/<int:lid>")
    def listing(lid: int):
        """Listing unit economics and live supply state.
        ---
        tags: [system]
        parameters:
          - {in: path, name: lid, type: integer, required: true}
        responses:
          200: {description: Listing}
          404: {description: Not found}
        """
        p = pipe()
        if lid >= len(p.fs.L): return bad("not found", 404)
        r = p.fs.L.iloc[lid]
        keys = ["listing_id", "category", "metro", "base_price", "take_rate", "subsidy", "fulfillment_cost", "inventory", "hours_to_expiry", "accept_rate", "cancel_rate", "target_quota", "is_cold", "hist_impressions", "bid", "description"]
        d = {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in keys}
        d["mu"] = float(p.dual.mu[lid]); d["image_url"] = f"/api/v1/listing/{lid}/image"
        return jsonify(d)

    @app.get("/api/v1/listing/<int:lid>/image")
    def listing_image(lid: int):
        """Generated listing card image (PNG).
        ---
        tags: [system]
        parameters:
          - {in: path, name: lid, type: integer, required: true}
        responses:
          200: {description: PNG}
          404: {description: Not found}
        """
        f = out_dir("data/images") / f"{lid}.png"
        return send_file(f, mimetype="image/png") if f.exists() else bad("not found", 404)

    @app.errorhandler(404)
    def _404(e):
        return jsonify({"error": "not found"}), 404

    @app.errorhandler(500)
    def _500(e):
        log.exception("unhandled")
        return jsonify({"error": "internal error"}), 500

    return app


def main() -> None:
    setup_logging("api")
    cfg = load_settings()
    app = create_app(pipeline=FeedPipeline.load())  # warm-load models before serving
    from werkzeug.serving import run_simple
    run_simple(cfg.api.host, cfg.api.port, app, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
