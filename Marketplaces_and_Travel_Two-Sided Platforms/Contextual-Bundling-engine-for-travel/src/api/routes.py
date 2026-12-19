"""REST endpoints (documented for Flasgger)."""
from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request, send_from_directory

from config.settings import ARMS, HUB_LIST, POLICIES, SIZES, get_settings

bp = Blueprint("api", __name__)
eng = lambda: current_app.extensions["engine"]


@bp.route("/health", methods=["GET"])
def health():
    """System health: GPU device status, model load state and local VLM connectivity.
    ---
    tags: [system]
    responses:
      200:
        description: Service status
    """
    return jsonify(eng().health())


@bp.route("/api/v1/config", methods=["GET"])
def config():
    """UI configuration: hubs, segments, arms and reward weights.
    ---
    tags: [system]
    responses:
      200:
        description: Static configuration
    """
    s = get_settings()
    return jsonify({"hubs": HUB_LIST, "sizes": SIZES, "policies": POLICIES, "arms": ARMS, "bandit_policy": s.bandit_policy,
                    "reward_weights": {"w_margin": s.w_margin, "w_adopt": s.w_adopt, "w_ndr": s.w_ndr}})


@bp.route("/api/v1/accounts", methods=["GET"])
def accounts():
    """List sample B2B accounts with sparse telemetry profiles and NDR.
    ---
    tags: [bundling]
    parameters:
      - {name: limit, in: query, type: integer, default: 50}
      - {name: offset, in: query, type: integer, default: 0}
      - {name: size, in: query, type: string, enum: [SMB, Mid-Market, Enterprise]}
      - {name: policy, in: query, type: string, enum: [Strict, Standard, Flex]}
      - {name: sparse, in: query, type: boolean, description: "Only sparse-telemetry (true) or dense (false) accounts"}
    responses:
      200:
        description: Accounts page
    """
    a = request.args
    sparse = None if a.get("sparse") is None else a.get("sparse").lower() in ("1", "true", "yes")
    return jsonify(eng().accounts_list(min(int(a.get("limit", 50)), 500), int(a.get("offset", 0)), a.get("size"), a.get("policy"), sparse))


@bp.route("/api/v1/recommend_bundle", methods=["POST"])
def recommend_bundle():
    """Assemble contextual Lodging x Flight x Activity bundles with NBA arm, CATE uplift and opaque pricing.
    ---
    tags: [bundling]
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [account_id, origin, destination, trip_duration_days, party_size]
          properties:
            account_id: {type: string, example: ACC00010}
            origin: {type: string, example: NYC}
            destination: {type: string, example: LON}
            trip_duration_days: {type: integer, example: 4}
            party_size: {type: integer, example: 3}
            departure_date: {type: string, example: "2027-01-20"}
            use_llm_pitch: {type: boolean, example: true}
            policy_tier: {type: string, description: "Optional override: Strict|Standard|Flex"}
            company_size: {type: string, description: "Optional override: SMB|Mid-Market|Enterprise"}
    responses:
      200:
        description: Selected arm + uncertainty bounds, CATE uplift, top-3 bundles, pitch and latency breakdown
      400:
        description: Validation error
      404:
        description: Unknown account
    """
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "validation_error", "message": "JSON body required"}), 400
    return jsonify(eng().recommend(body))


@bp.route("/api/v1/feedback", methods=["POST"])
def feedback():
    """Online feedback: updates the GPU bandit posterior and persists the event.
    ---
    tags: [bundling]
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [account_id, arm_chosen, converted, net_margin, feature_adopted]
          properties:
            account_id: {type: string, example: ACC00010}
            arm_chosen: {type: string, example: ALL_INCLUSIVE_CONVENIENCE}
            converted: {type: boolean, example: true}
            net_margin: {type: number, example: 640.0}
            feature_adopted: {type: boolean, example: false}
    responses:
      200:
        description: Reward, posterior before/after and update count
      400:
        description: Validation error
    """
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "validation_error", "message": "JSON body required"}), 400
    return jsonify(eng().feedback(body))


@bp.route("/api/v1/bandit/reset", methods=["POST"])
def reset():
    """Reset the online bandit state to the offline-trained posterior.
    ---
    tags: [system]
    responses:
      200:
        description: Reset confirmation
    """
    return jsonify(eng().reset_bandit())


@bp.route("/api/v1/ope_metrics", methods=["GET"])
def ope_metrics():
    """Off-policy value estimates (IPS, SNIPS, Doubly Robust), Qini AUC and per-arm reward distributions.
    ---
    tags: [analytics]
    responses:
      200:
        description: OPE results and margin guardrail audit
    """
    m = eng().metrics()
    up = m.get("uplift", {})
    return jsonify({"ope": m.get("ope", {}), "qini": {"ndr": up.get("qini_ndr"), "adoption": up.get("qini_adopt")},
                    "margin_audit": m.get("margin_audit", {}), "engine_margin_audit": m.get("telemetry", {}).get("engine_margin_audit"),
                    "recent_margin_audit": list(eng().margin_audit)[-25:]})


@bp.route("/api/v1/analytics", methods=["GET"])
def analytics():
    """Uplift (CATE, Qini curves, segments, suppression thresholds) and bandit (regret, UCB widths) analytics.
    ---
    tags: [analytics]
    responses:
      200:
        description: Analytics payload
    """
    m = eng().metrics()
    return jsonify({"uplift": m.get("uplift", {}), "bandit": m.get("bandit", {}), "stage1": m.get("stage1_xgb"),
                    "stage2": m.get("stage2_dcn"), "data": m.get("data")})


@bp.route("/api/v1/flows", methods=["GET"])
def flows():
    """End-to-end flows: five scenarios x two real-account examples with per-stage and overall metrics.
    ---
    tags: [analytics]
    parameters:
      - {name: refresh, in: query, type: boolean, default: false, description: "Recompute instead of serving the cache"}
    responses:
      200:
        description: Flows, per-example stage metrics, checks and system-level scorecard
    """
    refresh = request.args.get("refresh", "").lower() in ("1", "true", "yes")
    return jsonify(eng().flows.run(refresh))


@bp.route("/api/v1/telemetry", methods=["GET"])
def telemetry():
    """GPU hardware metrics and API latency benchmarks.
    ---
    tags: [analytics]
    responses:
      200:
        description: Telemetry
    """
    m = eng().metrics()
    return jsonify({"gpu": eng().gpu_status(), "live_latency_ms": eng().live_latency(),
                    "benchmark": m.get("telemetry", {}).get("latency"), "device": eng().device, "llm": eng().qwen.health(),
                    "bandit_online_updates": eng().bandit.n_updates, "training": {"total_seconds": m.get("train_total_seconds"),
                                                                                     "generated_at": m.get("generated_at")}})


@bp.route("/api/v1/chart_audit", methods=["GET"])
def chart_audit():
    """Multimodal chart audit (qwen3-vl-30b-a3b-instruct, heuristic fallback when offline).
    ---
    tags: [analytics]
    parameters:
      - {name: chart, in: query, type: string, description: "Single chart file name (optional)"}
    responses:
      200:
        description: Executive diagnostic summary and per-chart notes
    """
    return jsonify(eng().chart_audit(request.args.get("chart")))


@bp.route("/api/v1/charts", methods=["GET"])
def charts():
    """List generated chart PNGs.
    ---
    tags: [analytics]
    responses:
      200:
        description: Chart file names
    """
    return jsonify({"charts": sorted(p.name for p in get_settings().chart_dir.glob("*.png"))})


@bp.route("/api/v1/charts/<name>", methods=["GET"])
def chart_file(name):
    """Serve a generated chart PNG.
    ---
    tags: [analytics]
    parameters:
      - {name: name, in: path, type: string, required: true}
    responses:
      200:
        description: PNG image
    """
    return send_from_directory(get_settings().chart_dir, name, mimetype="image/png")
