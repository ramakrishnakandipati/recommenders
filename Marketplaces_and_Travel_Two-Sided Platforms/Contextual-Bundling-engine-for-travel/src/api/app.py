"""Production Flask app: Flasgger Swagger UI (/apidocs), CORS, structured JSON logging."""
from __future__ import annotations

import json
import logging
import sys
import time
import uuid

import numpy as np
from flasgger import Swagger
from flask import Flask, g, jsonify, request
from flask.json import JSONEncoder
from flask_cors import CORS

from config.settings import get_settings


class NpEncoder(JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


class JsonFormatter(logging.Formatter):
    def format(self, record):
        d = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)), "level": record.levelname,
             "logger": record.name, "msg": record.getMessage()}
        d.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d)


def setup_logging() -> logging.Logger:
    log = logging.getLogger("api")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


SWAGGER_TEMPLATE = {
    "info": {"title": "B2B Travel Contextual Bundling & NBA Engine", "version": "1.0.0",
             "description": "GPU bundle assembly (Lodging x Flights x Activities), causal uplift, contextual bandit and OPE."},
    "tags": [{"name": "system"}, {"name": "bundling"}, {"name": "analytics"}],
}


def create_app(engine=None) -> Flask:
    from src.api.routes import bp
    from src.services.bundling_engine import BundlingEngine
    log = setup_logging()
    app = Flask(__name__)
    app.json_encoder = NpEncoder
    app.config["JSON_SORT_KEYS"] = False
    CORS(app)
    Swagger(app, template=SWAGGER_TEMPLATE, config={
        "headers": [], "specs": [{"endpoint": "apispec", "route": "/apispec.json", "rule_filter": lambda r: True,
                                  "model_filter": lambda t: True}],
        "static_url_path": "/flasgger_static", "swagger_ui": True, "specs_route": "/apidocs/"})
    app.extensions["engine"] = engine or BundlingEngine()
    app.register_blueprint(bp)

    @app.before_request
    def _start():
        g.t0, g.rid = time.perf_counter(), uuid.uuid4().hex[:8]

    @app.after_request
    def _log(resp):
        if not request.path.startswith(("/flasgger_static", "/apispec")):
            log.info("request", extra={"extra_fields": {"rid": g.get("rid"), "method": request.method, "path": request.path,
                                                        "status": resp.status_code,
                                                        "ms": round((time.perf_counter() - g.t0) * 1e3, 2)}})
        return resp

    @app.errorhandler(Exception)
    def _err(e):
        from src.services.bundling_engine import ValidationError
        from werkzeug.exceptions import HTTPException
        if isinstance(e, ValidationError):
            return jsonify({"error": "validation_error", "message": str(e)}), 400
        if isinstance(e, KeyError):
            return jsonify({"error": "not_found", "message": str(e.args[0]) if e.args else "not found"}), 404
        if isinstance(e, HTTPException):
            return jsonify({"error": e.name.lower().replace(" ", "_"), "message": e.description}), e.code
        log.exception("unhandled error", extra={"extra_fields": {"rid": g.get("rid")}})
        return jsonify({"error": "internal_error", "message": str(e)}), 500

    return app


def main():
    s = get_settings()
    app = create_app()
    app.run(host=s.flask_host, port=s.flask_port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
