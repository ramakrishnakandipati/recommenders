"""Production Flask REST API (Flasgger docs at /apidocs, CORS, JSONL request telemetry)."""
from __future__ import annotations

import csv
import io
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from flasgger import Swagger
from flask import Flask, g, jsonify, request, send_file
from flask_cors import CORS
from pydantic import ValidationError

from config import settings
from src.utils.logger import get_logger, log_api, tail

log = get_logger("api")

SWAGGER_TEMPLATE = {
    "info": {"title": "New SKU Merchandising & Cold-Start API", "version": "1.0.0",
             "description": "Two-Tower + MMoE + UCB bandit serving with hot SKU ingestion and Qwen3-VL enrichment."},
    "tags": [{"name": "system"}, {"name": "merchandising"}, {"name": "artifacts"}, {"name": "flows"}],
}


def _err(msg: str, status: int, **extra: Any):
    return jsonify({"error": msg, "status": status, **extra}), status


def create_app(service: Optional[Any] = None, persist: bool = True, load_encoder: bool = True) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    CORS(app)
    Swagger(app, template=SWAGGER_TEMPLATE, config={
        "headers": [], "specs": [{"endpoint": "apispec", "route": "/apispec.json", "rule_filter": lambda r: True,
                                  "model_filter": lambda t: True}],
        "static_url_path": "/flasgger_static", "swagger_ui": True, "specs_route": "/apidocs/"})

    holder: Dict[str, Any] = {"svc": service}

    def svc():
        if holder["svc"] is None:
            from src.api.service import MerchandisingService
            holder["svc"] = MerchandisingService(persist=persist, load_encoder=load_encoder)
        return holder["svc"]

    app.svc = svc  # type: ignore[attr-defined]

    @app.before_request
    def _start() -> None:
        g.t0 = time.perf_counter()
        g.rid = uuid.uuid4().hex[:8]

    @app.after_request
    def _log(resp):
        if request.path.startswith(("/flasgger_static", "/apidocs", "/apispec")) and resp.status_code < 400:
            return resp
        ms = (time.perf_counter() - g.t0) * 1000
        log_api({"request_id": g.rid, "method": request.method, "path": request.path, "status": resp.status_code,
                 "latency_ms": round(ms, 2), "bytes": resp.calculate_content_length(),
                 "remote": request.remote_addr})
        resp.headers["X-Request-Id"] = g.rid
        return resp

    @app.errorhandler(404)
    def _nf(e):
        return _err("not found", 404)

    @app.errorhandler(Exception)
    def _ex(e):
        from werkzeug.exceptions import HTTPException
        from src.api.service import NotFound
        if isinstance(e, NotFound):
            return _err(str(e), 404)
        if isinstance(e, HTTPException):
            return _err(e.description or e.name, e.code or 500)
        if isinstance(e, ValueError):
            return _err(str(e), 400)
        log.exception("unhandled error")
        return _err(f"{type(e).__name__}: {e}", 500)

    def body(model):
        try:
            return model.model_validate(request.get_json(force=True, silent=True) or {})
        except ValidationError as e:
            raise _Invalid(e.errors(include_url=False, include_context=False))

    class _Invalid(Exception):
        def __init__(self, details):
            self.details = details

    @app.errorhandler(_Invalid)
    def _inv(e):
        return _err("validation error", 422, details=json.loads(json.dumps(e.details, default=str)))

    # ------------------------------------------------------------------ routes
    @app.get("/health")
    def health():
        """System health: GPU, checkpoints, FAISS indices, VLM connectivity.
        ---
        tags: [system]
        responses:
          200:
            description: Health report
        """
        return jsonify(svc().health())

    @app.post("/api/v1/recommend")
    def recommend():
        """Personalised merchandising feed (warm + cold-start SKUs, UCB re-ranked).
        ---
        tags: [merchandising]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                user_id: {type: integer, example: 12}
                style: {type: string, example: Streetwear}
                session_sku_ids: {type: array, items: {type: integer}}
                k: {type: integer, default: 10}
                alpha: {type: number, default: 0.05}
                cold_slots: {type: integer, default: 3}
                mmr_lambda: {type: number, default: 0.7}
                min_stock: {type: integer, default: 3}
                margin_floor: {type: number, default: 0.3}
                include_rationale: {type: boolean, default: false}
                rationale_limit: {type: integer, default: 3}
        responses:
          200: {description: Ranked slate with pCTR, pCVR, ucb_bonus, is_cold_start, impressions}
          404: {description: Unknown user or SKU}
          422: {description: Validation error}
        """
        from src.api.service import RecommendRequest
        return jsonify(svc().recommend(body(RecommendRequest)).model_dump())

    @app.post("/api/v1/rationale")
    def rationale():
        """Shopper-facing 'why this new arrival fits your style' (Qwen3-VL, deterministic fallback).
        ---
        tags: [merchandising]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              required: [sku_id]
              properties:
                sku_id: {type: integer, example: 1203}
                user_id: {type: integer, example: 5}
                style: {type: string}
        responses:
          200: {description: Rationale text and source (vlm or fallback)}
        """
        from src.api.service import RationaleRequest
        return jsonify(svc().rationale(body(RationaleRequest)))

    @app.post("/api/v1/ingest-sku")
    def ingest_sku():
        """Live zero-click SKU onboarding: VLM enrichment -> GPU embeddings -> Item Tower -> cold index.
        Accepts JSON (image_base64) or multipart/form-data (image file + metadata fields).
        ---
        tags: [merchandising]
        consumes: [application/json, multipart/form-data]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              required: [title, category, price]
              properties:
                title: {type: string, example: Summit Lab Storm Shell Jacket}
                brand: {type: string}
                category: {type: string, example: Outerwear}
                description: {type: string}
                price: {type: number, example: 189}
                margin_pct: {type: number, example: 0.45}
                inventory: {type: integer, example: 80}
                image_base64: {type: string}
                enrich: {type: boolean, default: true}
        responses:
          200: {description: New SKU placement, latency breakdown, target users, nearest warm SKUs}
          400: {description: Bad image or category}
        """
        from src.api.service import IngestRequest, decode_image
        from PIL import Image
        if request.content_type and request.content_type.startswith("multipart/"):
            data = {k: v for k, v in request.form.items()}
            for k in ("price", "margin_pct"):
                if k in data:
                    data[k] = float(data[k])
            if "inventory" in data:
                data["inventory"] = int(data["inventory"])
            if "enrich" in data:
                data["enrich"] = data["enrich"].lower() != "false"
            try:
                req = IngestRequest.model_validate(data)
            except ValidationError as e:
                raise _Invalid(e.errors(include_url=False, include_context=False))
            f = request.files.get("image")
            if f is None:
                return _err("multipart upload needs an 'image' file", 400)
            img = Image.open(f.stream).convert("RGB")
        else:
            req = body(IngestRequest)
            if not req.image_base64:
                return _err("image_base64 is required", 400)
            try:
                img = decode_image(req.image_base64)
            except Exception:
                return _err("image_base64 is not a valid image", 400)
        out = svc().ingest(req, img)
        out.pop("_vector", None)
        return jsonify(out)

    @app.post("/api/v1/simulate-traffic")
    def simulate_traffic():
        """Run N sessions of online bandit traffic; updates SKU impression/click/sale counters.
        ---
        tags: [merchandising]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                steps: {type: integer, default: 2000, description: shopper sessions}
                policy: {type: string, enum: [exploit_popularity, content_exploit, content_ucb]}
                alpha: {type: number, default: 0.05}
                cold_slots: {type: integer, default: 3}
                mmr_lambda: {type: number, default: 0.7}
                reset: {type: boolean, default: false}
        responses:
          200: {description: Discovery rate, median TTFS, graduation and revenue metrics}
        """
        from src.api.service import SimulateRequest
        return jsonify(svc().simulate(body(SimulateRequest)))

    def flows_runner():
        if "flows" not in holder:
            from src.api.flows import FlowRunner
            holder["flows"] = FlowRunner(svc())
        return holder["flows"]

    @app.get("/api/v1/flows")
    def flows_list():
        """List the end-to-end flows (6 flows x 2 examples).
        ---
        tags: [flows]
        responses:
          200: {description: Flow catalog}
        """
        return jsonify(flows_runner().catalog())

    @app.post("/api/v1/flows/<flow_id>/run")
    def flows_run(flow_id: str):
        """Run one flow (all examples, or a subset) with per-stage and overall metrics.
        ---
        tags: [flows]
        parameters:
          - {in: path, name: flow_id, type: string, required: true,
             enum: [onboarding, feed_known, feed_anonymous, bandit_graduation, guardrails_diversity, vlm_rationale]}
          - in: body
            name: body
            schema:
              type: object
              properties:
                example_ids: {type: array, items: {type: string}}
        responses:
          200: {description: Stages, overall metrics and checks per example}
          400: {description: Unknown flow}
        """
        data = request.get_json(force=True, silent=True) or {}
        with svc().lock:
            return jsonify(flows_runner().run(flow_id, data.get("example_ids")))

    @app.post("/api/v1/flows/run-all")
    def flows_run_all():
        """Run every flow and save outputs/metrics/e2e_flows_metrics.json.
        ---
        tags: [flows]
        responses:
          200: {description: Summary table, per-flow results and check totals}
        """
        with svc().lock:
            return jsonify(flows_runner().run_all(save=True))

    @app.get("/api/v1/sku/<int:sku_id>")
    def sku(sku_id: int):
        """SKU details and live counters.
        ---
        tags: [merchandising]
        parameters:
          - {in: path, name: sku_id, type: integer, required: true}
        responses:
          200: {description: SKU record}
          404: {description: Unknown SKU}
        """
        return jsonify(svc().sku_view(sku_id))

    @app.get("/api/v1/users")
    def users():
        """List sample users with dominant style (for persona pickers).
        ---
        tags: [merchandising]
        parameters:
          - {in: query, name: limit, type: integer, default: 50}
        responses:
          200: {description: Users}
        """
        u = svc().ctx.users
        lim = min(int(request.args.get("limit", 50)), 500)
        return jsonify([{"user_id": int(r.user_id), "dominant_style": r.dominant_style,
                         "price_sensitivity": round(float(r.price_sensitivity), 3)} for r in u.head(lim).itertuples()])

    @app.get("/api/v1/metrics")
    def metrics():
        """Saved metrics (JSON/CSV) and the list of generated plots / feature visualisations.
        ---
        tags: [artifacts]
        parameters:
          - {in: query, name: file, type: string, description: "return only this metrics file"}
        responses:
          200: {description: Metrics and artifact listing}
        """
        out: Dict[str, Any] = {}
        want = request.args.get("file")
        for p in sorted(settings.METRICS_DIR.glob("*")):
            if want and p.name != want:
                continue
            if p.suffix == ".json":
                out[p.name] = json.loads(p.read_text(encoding="utf-8"))
            elif p.suffix == ".csv":
                out[p.name] = list(csv.DictReader(io.StringIO(p.read_text(encoding="utf-8"))))
        if want and not out:
            return _err(f"metrics file {want} not found", 404)

        def listing(d: Path, sub: str):
            return [{"name": p.name, "size_kb": round(p.stat().st_size / 1024, 1),
                     "url": f"/api/v1/artifacts/{sub}/{p.name}"} for p in sorted(d.glob("*.png"))]

        return jsonify({"metrics": out, "plots": listing(settings.PLOTS_DIR, "plots"),
                        "feature_visualizations": listing(settings.FEATURE_VIZ_DIR, "feature_visualizations")})

    @app.get("/api/v1/artifacts/<folder>/<name>")
    def artifact(folder: str, name: str):
        """Download a generated plot or feature visualisation.
        ---
        tags: [artifacts]
        parameters:
          - {in: path, name: folder, type: string, enum: [plots, feature_visualizations, screenshots]}
          - {in: path, name: name, type: string}
        responses:
          200: {description: PNG file}
        """
        base = {"plots": settings.PLOTS_DIR, "feature_visualizations": settings.FEATURE_VIZ_DIR,
                "screenshots": settings.SCREENSHOTS_DIR}.get(folder)
        if base is None or "/" in name or "\\" in name or not (base / name).exists():
            return _err("artifact not found", 404)
        return send_file(base / name)

    @app.get("/api/v1/logs")
    def logs():
        """Tail of the pipeline log and API request log.
        ---
        tags: [system]
        parameters:
          - {in: query, name: n, type: integer, default: 40}
        responses:
          200: {description: Log tails}
        """
        n = min(int(request.args.get("n", 40)), 500)
        return jsonify({"pipeline_log": tail(settings.F_PIPELINE_LOG, n), "api_requests": tail(settings.F_API_LOG, n)})

    return app


if __name__ == "__main__":
    application = create_app()
    application.svc()                       # load models before serving
    application.run(host=settings.API_HOST, port=settings.API_PORT, threaded=True)
