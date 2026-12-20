"""Production Flask REST API (Swagger UI at /apidocs)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
from typing import Dict, List, Optional
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flask import Flask, jsonify, request, g
from flask_cors import CORS
from flasgger import Swagger
from pydantic import BaseModel, Field, ValidationError
from src.config import get_config, setup_logging, logger
from src.pipeline import Pipeline


class Ctx(BaseModel):
    utm_source: str = "direct"; utm_campaign: str = "organic"; referrer: str = "none"; device: str = "ios"; geo: str = "us-west"; hour: int = 12


class Event(BaseModel):
    item_id: int; action: str = "view"; ts: Optional[float] = None


class RecReq(BaseModel):
    session_id: str; context: Ctx = Ctx(); events: List[Event] = []; top_k: int = Field(10, ge=1, le=50)
    explore: str = "ucb"; alpha0: Optional[float] = None; mmr_lambda: Optional[float] = None


class FbReq(BaseModel):
    session_id: str; item_id: int; action: str; margin: Optional[float] = None


class ColdReq(BaseModel):
    name: str; description: str = ""; category: str = ""; sub_category: Optional[str] = None; price: float = 49.0; margin: float = 0.3


class ExplainReq(BaseModel):
    session_id: str


def _ctx(c: Ctx) -> Dict:
    return dict(utm_source=c.utm_source, utm_campaign=c.utm_campaign, referrer=c.referrer, device_os=c.device, geo_region=c.geo, hour_of_day=c.hour)


def create_app(pipeline: Optional[Pipeline] = None) -> Flask:
    cfg = get_config(); setup_logging("api_server.log")
    app = Flask(__name__); CORS(app)
    app.config["SWAGGER"] = {"title": "Anonymous Visitor Feed API", "uiversion": 3}
    Swagger(app, template={"info": {"title": "Anonymous Visitor Feed API", "version": "1.0", "description": "Cold-start feed: SASRec + contextual bandit + FAISS"}})
    pipe = pipeline or Pipeline(cfg)
    app.pipe = pipe
    serve_stats: List[float] = []

    @app.before_request
    def _t0(): g.t0 = time.perf_counter()

    @app.after_request
    def _t1(resp):
        ms = (time.perf_counter() - g.t0) * 1e3 if hasattr(g, "t0") else 0
        resp.headers["X-Response-Time-ms"] = "%.2f" % ms
        if request.path.startswith("/api/v1/feed/recommend"): serve_stats.append(ms); del serve_stats[:-2000]
        return resp

    def bad(e):
        return jsonify({"error": "validation_error", "detail": json.loads(e.json())}), 400

    @app.get("/health")
    def health():
        """Service health: GPU, FAISS, LLM.
        ---
        responses: {200: {description: GPU status, CUDA device info, FAISS index count, LLM connectivity}}
        """
        return jsonify(pipe.health())

    @app.post("/api/v1/feed/recommend")
    def recommend():
        """Rank a feed for an anonymous session.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [session_id]
              properties:
                session_id: {type: string, example: s1}
                context: {type: object, example: {utm_source: tiktok, referrer: tiktok.com, device: ios, geo: us-west, hour: 21}}
                events: {type: array, items: {type: object}, example: [{item_id: 12, action: view}]}
                top_k: {type: integer, example: 10}
        responses:
          200: {description: Ranked items, propensities, explore/exploit breakdown, stage and latency}
          400: {description: validation error}
        """
        try: r = RecReq(**(request.get_json(silent=True) or {}))
        except ValidationError as e: return bad(e)
        ov = {k: v for k, v in dict(alpha0=r.alpha0, mmr_lambda=r.mmr_lambda).items() if v is not None}
        events = [e.model_dump() for e in r.events] if r.events else None
        for i, e in enumerate(events or []):
            if e["ts"] is None: e["ts"] = i * 10.0
        out = pipe.recommend(r.session_id, _ctx(r.context), events if events is not None else None, r.top_k, ov, r.explore)
        return jsonify(out)

    @app.post("/api/v1/feed/feedback")
    def feedback():
        """Record a visitor action; online GPU bandit update with shaped reward.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [session_id, item_id, action]
              properties:
                session_id: {type: string}
                item_id: {type: integer}
                action: {type: string, enum: [bounce, click, dwell_10s, add_to_cart, purchase]}
                margin: {type: number}
        responses: {200: {description: reward applied}, 400: {description: invalid}, 404: {description: unknown item}}
        """
        try: r = FbReq(**(request.get_json(silent=True) or {}))
        except ValidationError as e: return bad(e)
        try: return jsonify(pipe.feedback(r.session_id, r.item_id, r.action, r.margin))
        except KeyError as e: return jsonify({"error": "not_found", "detail": str(e)}), 404
        except ValueError as e: return jsonify({"error": "bad_action", "detail": str(e)}), 400

    @app.post("/api/v1/catalog/cold-start")
    def cold_start():
        """Add a brand-new SKU: LLM-enrich, embed, hot-add to the vector index.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [name]
              properties:
                name: {type: string, example: Trail Runner Pro}
                description: {type: string}
                category: {type: string, example: Footwear}
                sub_category: {type: string, example: Trail Shoes}
                price: {type: number}
                margin: {type: number}
        responses: {200: {description: item added}, 400: {description: invalid}}
        """
        try: r = ColdReq(**(request.get_json(silent=True) or {}))
        except ValidationError as e: return bad(e)
        return jsonify(pipe.add_cold_start_item(r.name, r.description, r.category, r.sub_category, r.price, r.margin))

    @app.post("/api/v1/session/explain")
    def explain():
        """Explain the live session intent shift via the local LLM.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema: {type: object, required: [session_id], properties: {session_id: {type: string}}}
        responses: {200: {description: explanation}, 404: {description: unknown session}}
        """
        try: r = ExplainReq(**(request.get_json(silent=True) or {}))
        except ValidationError as e: return bad(e)
        s = pipe.store.get(r.session_id)
        if s is None: return jsonify({"error": "not_found", "detail": "unknown or expired session"}), 404
        rec = pipe.recommend(r.session_id, s["context"], None, 10, record=False)
        cat = pipe.catalog.set_index("item_id")
        payload = dict(stage=rec["stage"], context=s["context"], alpha=rec["alpha"], n_explore=rec["exploration"]["explore"], n_exploit=rec["exploration"]["exploit"],
                       events=[dict(name=cat.loc[e["item_id"], "name"], sub_category=cat.loc[e["item_id"], "sub_category"], action=e["action"]) for e in s["events"][-8:] if e["item_id"] in cat.index],
                       slate=[dict(name=i["name"], sub_category=i["sub_category"], mode=i["mode"]) for i in rec["items"][:6]])
        out = pipe.llm.explain(payload); out.update(stage=rec["stage"], llm_used=pipe.llm.last_used_llm)
        return jsonify(out)

    @app.get("/api/v1/metrics")
    def metrics():
        """Saved evaluation/OPE metrics plus live serving telemetry.
        ---
        responses: {200: {description: metrics JSON}}
        """
        m = cfg.sub("metrics"); out = {}
        for n in ("evaluation", "ope", "training_summary"):
            p = m / (n + ".json")
            if p.exists(): out[n] = json.loads(p.read_text())
        import numpy as np
        t = [x["total"] for x in pipe.telemetry]
        out["live_serving"] = {"n_requests": len(t), **({"p50": float(np.percentile(t, 50)), "p95": float(np.percentile(t, 95)), "p99": float(np.percentile(t, 99))} if t else {})}
        return jsonify(out)

    return app


if __name__ == "__main__":
    c = get_config(); create_app().run(c.api["host"], c.api["port"], threaded=True)
