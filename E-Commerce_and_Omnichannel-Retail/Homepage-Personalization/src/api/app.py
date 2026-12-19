"""Production Flask REST API (Swagger UI at /apidocs) for homepage personalization."""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional

import torch
from flasgger import Swagger
from flask import Flask, g, jsonify, request

from src.engine import Engine
from src.ranking.reranker import Objective
from src.utils.device import get_device
from src.utils.logger import JsonlLogger, setup_logging
from src.utils.paths import PathManager, load_config

log = logging.getLogger("omni.api")
EVENT_TYPES = ("view", "click", "add_to_cart", "purchase")

SWAGGER_TEMPLATE = {
    "info": {"title": "Omnichannel Homepage Personalization API", "version": "1.0.0",
             "description": "Two-Tower retrieval -> omnichannel filters -> MMoE -> MMR carousel assembly."},
    "tags": [{"name": "system"}, {"name": "session"}, {"name": "recommendation"}],
}


def create_app(cfg: Optional[Dict[str, Any]] = None, pm: Optional[PathManager] = None,
               engine: Optional[Engine] = None) -> Flask:
    """Application factory (models are loaded once; pass ``engine`` to reuse one in tests)."""
    cfg = cfg or load_config()
    pm = pm or PathManager(cfg)
    setup_logging(pm.log("pipeline.log"))
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    Swagger(app, template=SWAGGER_TEMPLATE)
    eng = engine or Engine(cfg, pm, get_device())
    telemetry = JsonlLogger(pm.log("flask_api_telemetry.jsonl"))
    lock = threading.Lock()
    sessions: Dict[str, Dict[str, List[int]]] = {}
    started = time.time()
    presets = {p["preset_id"]: p for p in eng.presets}

    def _sess(sid: str, preset_id: Optional[str] = None) -> Dict[str, List[int]]:
        if sid not in sessions:
            init = list(presets[preset_id]["initial_session"]) if preset_id in presets else []
            sessions[sid] = {"items": init, "purchased": [], "events": []}
        return sessions[sid]

    @app.before_request
    def _start() -> None:
        g.t0 = time.perf_counter()
        g.extra = {}

    @app.after_request
    def _log(resp):  # type: ignore[no-untyped-def]
        telemetry.write({"method": request.method, "path": request.path, "status": resp.status_code,
                         "latency_ms": (time.perf_counter() - g.t0) * 1e3, **g.extra})
        return resp

    def _err(msg: str, code: int = 400):  # type: ignore[no-untyped-def]
        return jsonify({"error": msg}), code

    @app.get("/health")
    def health():  # type: ignore[no-untyped-def]
        """Service health, GPU status, loaded models and index size.
        ---
        tags: [system]
        responses:
          200:
            description: Service is healthy
        """
        gpu = torch.cuda.is_available()
        return jsonify({
            "status": "ok", "uptime_s": round(time.time() - started, 1),
            "gpu": {"available": gpu, "name": torch.cuda.get_device_name(0) if gpu else None,
                    "vram_allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1) if gpu else 0},
            "device": str(eng.device),
            "models": {"two_tower": str(pm.model("two_tower_best.pt")), "mmoe": str(pm.model("mmoe_best.pt"))},
            "faiss_index": {"path": str(pm.model("catalog_gpu.index")), "size": eng.index.size,
                            "backend": eng.index.backend},
            "active_sessions": len(sessions)})

    @app.get("/api/v1/users/presets")
    def get_presets():  # type: ignore[no-untyped-def]
        """Sample user personas.
        ---
        tags: [session]
        responses:
          200:
            description: List of four personas with their starting sessions
        """
        return jsonify({"presets": eng.presets, "n_stores": eng.dims["n_store"],
                        "carousels": cfg["carousels"]})

    @app.post("/api/v1/session/event")
    def session_event():  # type: ignore[no-untyped-def]
        """Ingest a real-time click / cart / purchase event.
        ---
        tags: [session]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [session_id, item_id, event_type]
              properties:
                session_id: {type: string, example: demo-1}
                preset_id: {type: string, example: loyalist}
                item_id: {type: integer, example: 42}
                event_type: {type: string, enum: [view, click, add_to_cart, purchase]}
        responses:
          200:
            description: Updated live session sequence
          400:
            description: Invalid payload
        """
        b = request.get_json(silent=True) or {}
        try:
            sid, item, et = str(b["session_id"]), int(b["item_id"]), str(b["event_type"])
        except (KeyError, TypeError, ValueError):
            return _err("session_id, item_id and event_type are required")
        if et not in EVENT_TYPES:
            return _err(f"event_type must be one of {EVENT_TYPES}")
        if not 0 <= item < eng.dims["n_items"]:
            return _err("item_id out of range")
        with lock:
            s = _sess(sid, b.get("preset_id"))
            s["items"].append(item)
            s["items"] = s["items"][-eng.dims["K"]:]
            s["events"].append({"item_id": item, "event_type": et, "ts": time.time()})
            if et == "purchase":
                s["purchased"].append(item)
        g.extra = {"session_id": sid, "event_type": et}
        return jsonify({"session_id": sid, "session_items": s["items"], "n_events": len(s["events"]),
                        "purchased": s["purchased"]})

    @app.delete("/api/v1/session/<sid>")
    def reset_session(sid: str):  # type: ignore[no-untyped-def]
        """Reset (delete) a live session.
        ---
        tags: [session]
        parameters:
          - {in: path, name: sid, type: string, required: true}
        responses:
          200:
            description: Session removed
        """
        with lock:
            sessions.pop(sid, None)
        return jsonify({"session_id": sid, "reset": True})

    @app.post("/api/v1/homepage/recommend")
    def recommend():  # type: ignore[no-untyped-def]
        """Full pipeline: retrieval -> filters -> MMoE -> MMR carousels.
        ---
        tags: [recommendation]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                preset_id: {type: string, example: bopis}
                user_id: {type: integer, example: 12}
                store_id: {type: integer, example: 3}
                bopis_only: {type: boolean, example: false}
                session_id: {type: string, example: demo-1}
                session_items: {type: array, items: {type: integer}}
                mmr: {type: boolean, example: true}
                context: {type: object, example: {device: 0, tod: 1, channel: 0}}
                objective:
                  type: object
                  example: {w_ctr: 1.0, w_cvr: 3.0, w_rtn: 1.5, mmr_lambda: 0.7, explore: 0.5}
        responses:
          200:
            description: Assembled carousels, fulfillment badges, MMoE probabilities, funnel and latencies
          400:
            description: Invalid payload
        """
        b = request.get_json(silent=True) or {}
        preset = presets.get(b.get("preset_id")) if b.get("preset_id") else None
        if b.get("preset_id") and preset is None:
            return _err("unknown preset_id")
        try:
            user = int(b["user_id"]) if "user_id" in b else (preset["user_id"] if preset else None)
            if user is None:
                return _err("user_id or preset_id is required")
            if not 0 <= user < eng.dims["n_users"]:
                return _err("user_id out of range")
            store = int(b.get("store_id", preset["store_id"] if preset else int(eng.data["user"]["store"][user])))
            if not 0 <= store < eng.dims["n_store"]:
                return _err("store_id out of range")
            obj = eng.objective.update(b.get("objective") or {})
        except (TypeError, ValueError):
            return _err("invalid field types")
        bopis = bool(b.get("bopis_only", preset["bopis_only"] if preset else False))
        sid = b.get("session_id")
        with lock:
            if b.get("session_items") is not None:
                items = [int(i) for i in b["session_items"]]
                purchased: List[int] = []
            elif sid:
                s = _sess(str(sid), b.get("preset_id"))
                items, purchased = list(s["items"]), list(s["purchased"])
            else:
                items, purchased = (list(preset["initial_session"]) if preset else []), []
            if any(not 0 <= i < eng.dims["n_items"] for i in items):
                return _err("session item out of range")
            out = eng.recommend(user, store, bopis, items, obj, bool(b.get("mmr", True)),
                                b.get("context"), purchased)
        out["session_items"] = items
        out["objective"] = obj.__dict__
        g.extra = {"user_id": user, "preset_id": b.get("preset_id"), "pipeline_ms": out["latency_ms"]["total"],
                   "funnel": out["funnel"]}
        return jsonify(out)

    @app.get("/api/v1/metrics")
    def metrics():  # type: ignore[no-untyped-def]
        """Saved offline evaluation metrics.
        ---
        tags: [system]
        responses:
          200:
            description: Contents of outputs/metrics/*.json
        """
        out: Dict[str, Any] = {}
        for name in ("offline_eval_summary", "latency_benchmarks", "session_drift", "cold_alignment"):
            p = pm.metric(f"{name}.json")
            if p.exists():
                out[name] = json.loads(p.read_text())
        if not out:
            return _err("no metrics found; run scripts/run_pipeline.py", 404)
        return jsonify(out)

    app.engine = eng  # type: ignore[attr-defined]
    return app


def main() -> None:
    """Run the development server using host/port from the config."""
    cfg = load_config()
    app = create_app(cfg)
    app.run(host=cfg["api"]["host"], port=cfg["api"]["port"], threaded=True, debug=False)


if __name__ == "__main__":
    main()
