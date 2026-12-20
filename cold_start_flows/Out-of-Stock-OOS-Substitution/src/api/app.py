"""Production Flask REST API with Flasgger Swagger UI at /apidocs and structured request logging."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Optional

from flasgger import Swagger
from flask import Flask, g, jsonify, request

from config.settings import settings
from src.api.service import ApiError, Service
from src.utils.logging_utils import get_logger

log = get_logger("api", console=True)

SWAGGER_TEMPLATE = {
    "info": {"title": "OOS Substitution Engine API", "version": "1.0.0",
             "description": "Weighted hybrid (co-visitation graph + multimodal) out-of-stock substitution with GPU XGBoost "
                            "re-ranking and local qwen3-vl-30b-a3b-instruct enrichment."},
    "tags": [{"name": "system"}, {"name": "substitution"}, {"name": "feedback"}],
}


def create_app(service: Optional[Service] = None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    Swagger(app, template=SWAGGER_TEMPLATE, config={
        "headers": [], "specs": [{"endpoint": "apispec", "route": "/apispec.json", "rule_filter": lambda r: True,
                                  "model_filter": lambda t: True}],
        "static_url_path": "/flasgger_static", "swagger_ui": True, "specs_route": "/apidocs/"})
    svc = service or Service()
    app.extensions["oos_service"] = svc

    @app.before_request
    def _start() -> None:
        g.t0 = time.perf_counter()
        g.rid = uuid.uuid4().hex[:8]

    @app.after_request
    def _log(resp: Any) -> Any:
        if request.path.startswith(("/flasgger_static", "/apispec", "/apidocs")) and resp.status_code < 400:
            return resp
        ms = (time.perf_counter() - g.get("t0", time.perf_counter())) * 1e3
        log.info(json.dumps({"rid": g.get("rid"), "method": request.method, "path": request.path, "status": resp.status_code,
                             "latency_ms": round(ms, 2), "remote": request.remote_addr, "bytes": resp.calculate_content_length()}))
        resp.headers["X-Request-Id"] = g.get("rid", "")
        return resp

    @app.errorhandler(ApiError)
    def _bad(e: ApiError) -> Any:
        return jsonify({"error": str(e), "request_id": g.get("rid")}), 400

    @app.errorhandler(404)
    def _nf(e: Any) -> Any:
        return jsonify({"error": "not found"}), 404

    @app.errorhandler(Exception)
    def _err(e: Exception) -> Any:
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return jsonify({"error": e.description}), e.code
        log.exception("unhandled error")
        return jsonify({"error": "internal error", "detail": str(e)[:200], "request_id": g.get("rid")}), 500

    def body() -> dict:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ApiError("request body must be a JSON object")
        return data

    @app.get("/")
    def root() -> Any:
        return jsonify({"service": "oos-substitution-engine", "docs": "/apidocs/", "health": "/health"})

    @app.get("/health")
    def health() -> Any:
        """System health: CUDA, VRAM, loaded model artifacts and local VLM status.
        ---
        tags: [system]
        responses:
          200:
            description: Health report
        """
        return jsonify(svc.health())

    @app.post("/api/v1/substitute")
    def substitute() -> Any:
        """Rank in-stock substitutes for an out-of-stock SKU at a fulfillment node.
        ---
        tags: [substitution]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [sku_id]
              properties:
                sku_id: {type: string, example: sku_0005}
                node: {type: string, example: STORE_FL_01, enum: [STORE_FL_01, STORE_FL_02, STORE_FL_03, WH_SE_REGION, WH_NAT_01]}
                k: {type: integer, example: 5}
                tau: {type: number, example: 15, description: "alpha(N)=N/(N+tau)"}
                alpha_override: {type: number, example: 0.3, description: "manual alpha in [0,1]"}
                safety_stock_min: {type: integer, example: 2}
                max_price_increase_pct: {type: number, example: 60}
                use_ranker: {type: boolean, example: true}
                rationale: {type: boolean, example: false, description: "add qwen3-vl shopper rationales (falls back to templates)"}
                include_rejected: {type: boolean, example: true}
        responses:
          200: {description: "Ranked substitutes, score breakdown, attribute diffs, stage latencies"}
          400: {description: Validation error}
        """
        return jsonify(svc.substitute(body()))

    @app.post("/api/v1/cold-start/enrich")
    def enrich() -> Any:
        """Onboard a brand-new zero-history SKU: VLM facet extraction, GPU CLIP embedding, live index update, substitutes.
        ---
        tags: [substitution]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [title]
              properties:
                title: {type: string, example: "Aero Cook Teal Insulated Tumbler 30 oz stainless"}
                image_path: {type: string, example: "outputs/data/images/sku_0001.png"}
                image_b64: {type: string, description: "base64 PNG/JPG (alternative to image_path)"}
                specs: {type: string, example: "capacity 30 oz; stainless steel; leak-proof lid"}
                category: {type: string, description: "optional override of the detected leaf category"}
                price: {type: number, example: 29.99}
                brand: {type: string, example: "Aero Cook"}
                node: {type: string, example: STORE_FL_01}
                k: {type: integer, example: 5}
        responses:
          200: {description: "Extracted facets, embedding/index stats and cold-start (alpha=0) substitutes"}
          400: {description: Validation error}
        """
        return jsonify(svc.enrich(body()))

    @app.post("/api/v1/feedback")
    def feedback() -> Any:
        """Record impression / click / cart-recovery events and update live KPIs.
        ---
        tags: [feedback]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [action, sku_id]
              properties:
                action: {type: string, enum: [impression, click, cart_recovery]}
                sku_id: {type: string, example: sku_0005, description: "the OOS source SKU"}
                substitute_id: {type: string, example: sku_0070}
                node: {type: string, example: STORE_FL_01}
                session_id: {type: string}
                rank: {type: integer}
                simulated: {type: boolean}
        responses:
          200: {description: "Event id and updated KPI counters"}
          400: {description: Validation error}
        """
        return jsonify(svc.feedback(body()))

    @app.get("/api/v1/kpis")
    def kpis() -> Any:
        """Live Substitution CTR and Cart Recovery Rate counters.
        ---
        tags: [feedback]
        responses:
          200: {description: KPI counters}
        """
        return jsonify(svc.kpis())

    return app


def main() -> None:
    app = create_app()
    app.run(host=settings.api_host, port=settings.api_port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
