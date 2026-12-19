"""Flask REST API (Swagger UI at /apidocs, CORS enabled) for omnichannel cart cross-sell."""
from __future__ import annotations

import os
from typing import Any

from flasgger import Swagger
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from src.engine.pipeline import CartCrossSellPipeline, RequestError, artifacts_ready
from src.utils.paths import PLOT_DIR, load_env

_PIPE: CartCrossSellPipeline | None = None


def get_pipeline() -> CartCrossSellPipeline:
    """Lazily construct the shared inference pipeline."""
    global _PIPE
    if _PIPE is None:
        if not artifacts_ready():
            raise RuntimeError("model artifacts missing - run `python run_pipeline.py` first")
        _PIPE = CartCrossSellPipeline()
    return _PIPE


def create_app(pipeline: CartCrossSellPipeline | None = None) -> Flask:
    """Application factory."""
    load_env()
    global _PIPE
    if pipeline is not None:
        _PIPE = pipeline
    app = Flask(__name__)
    CORS(app)
    app.config["SWAGGER"] = {"title": "Omnichannel Cart Cross-Sell API", "uiversion": 3}
    Swagger(app, template={"info": {"title": "Omnichannel Cart Cross-Sell API", "version": "1.0",
                                    "description": "Complete the Look / Frequently Bought Together with BOPIS-aware guardrails."}})

    @app.errorhandler(RequestError)
    def _bad(e: RequestError) -> Any:
        return jsonify({"error": str(e)}), 400

    @app.errorhandler(RuntimeError)
    def _unavailable(e: RuntimeError) -> Any:
        return jsonify({"error": str(e)}), 503

    @app.get("/health")
    def health() -> Any:
        """Service health: GPU, loaded models, FAISS and local VLM connectivity.
        ---
        responses:
          200:
            description: health report
        """
        if not artifacts_ready():
            return jsonify({"status": "degraded", "reason": "artifacts missing"}), 503
        return jsonify({"status": "ok", **get_pipeline().health()})

    @app.get("/api/v1/catalog")
    def catalog() -> Any:
        """Search / filter catalog SKUs and inspect store inventory.
        ---
        parameters:
          - {name: q, in: query, type: string}
          - {name: category_l1, in: query, type: string}
          - {name: category_l3, in: query, type: string}
          - {name: style_tag, in: query, type: string}
          - {name: max_price, in: query, type: number}
          - {name: store_id, in: query, type: string, description: only SKUs in stock at this location}
          - {name: include_inventory, in: query, type: boolean}
          - {name: limit, in: query, type: integer}
        responses:
          200: {description: matching SKUs}
        """
        a = request.args
        try:
            mp = float(a["max_price"]) if "max_price" in a else None
            limit = min(int(a.get("limit", 50)), 500)
        except ValueError as exc:
            raise RequestError("max_price/limit must be numeric") from exc
        rows = get_pipeline().catalog_search(a.get("q", ""), a.get("category_l1"), a.get("category_l3"), a.get("style_tag"), mp,
                                             a.get("store_id"), limit, a.get("include_inventory", "").lower() in ("1", "true"))
        return jsonify({"count": len(rows), "items": rows})

    @app.post("/api/v1/recommend/cart")
    def recommend_cart() -> Any:
        """Real-time cart cross-sell with omnichannel guardrails.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [cart_skus]
              properties:
                cart_skus: {type: array, items: {type: string}, example: ["SKU_0012", "SKU_0045"]}
                fulfillment_mode: {type: string, enum: [SHIP_TO_HOME, BOPIS], example: BOPIS}
                store_id: {type: string, example: STORE_102}
                free_shipping_threshold: {type: number, example: 75.0}
                top_k: {type: integer, example: 6}
                use_vlm_stylist: {type: boolean, example: false}
        responses:
          200: {description: ranked cross-sells, KPIs, latency breakdown and rule audit log}
          400: {description: invalid payload}
        """
        b = request.get_json(silent=True)
        if not isinstance(b, dict) or not isinstance(b.get("cart_skus"), list):
            raise RequestError("JSON body with a 'cart_skus' list is required")
        return jsonify(get_pipeline().recommend(
            b["cart_skus"], b.get("fulfillment_mode", "SHIP_TO_HOME"), b.get("store_id"), b.get("free_shipping_threshold"),
            b.get("top_k"), bool(b.get("use_vlm_stylist", False)), b.get("rule_overrides"), bool(b.get("debug", False))))

    @app.post("/api/v1/recommend/explain-vlm")
    def explain_vlm() -> Any:
        """Multimodal styling/compatibility audit for a cart + candidate pair.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [cart_skus, candidate_sku]
              properties:
                cart_skus: {type: array, items: {type: string}}
                candidate_sku: {type: string}
        responses:
          200: {description: headline, explanation, visual_harmony_score and source (vlm|fallback|cache)}
        """
        b = request.get_json(silent=True)
        if not isinstance(b, dict) or not isinstance(b.get("cart_skus"), list) or not isinstance(b.get("candidate_sku"), str):
            raise RequestError("body needs 'cart_skus' (list) and 'candidate_sku' (string)")
        return jsonify(get_pipeline().explain(b["cart_skus"], b["candidate_sku"]))

    @app.get("/api/v1/metrics")
    def metrics() -> Any:
        """Offline evaluation metrics and links to saved plots.
        ---
        responses:
          200: {description: metrics JSON}
        """
        m = get_pipeline().metrics()
        full = m.get("metrics", {}).get("models", {}).get("Full Hybrid + Multi-Objective Ranker", {})
        plots = sorted(p.name for p in PLOT_DIR.glob("*.png"))
        return jsonify({"headline_full_hybrid": full, "metrics": m.get("metrics"), "ranker": m.get("ranker"),
                        "feature_importance": m.get("feature_importance"),
                        "plots": {p: f"/api/v1/plots/{p}" for p in plots}})

    @app.get("/api/v1/plots/<path:name>")
    def plots(name: str) -> Any:
        """Serve a saved plot (calibration, feature importance, curves).
        ---
        parameters:
          - {name: name, in: path, type: string, required: true}
        responses:
          200: {description: PNG image}
        """
        return send_from_directory(PLOT_DIR, name)

    return app


if __name__ == "__main__":
    load_env()
    create_app().run(host=os.getenv("API_HOST", "127.0.0.1"), port=int(os.getenv("API_PORT", "5055")), threaded=True)
