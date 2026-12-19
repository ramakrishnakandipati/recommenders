"""Marketplace Control Tower: 5-tab Streamlit UI on top of the Flask ranking API."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:5000")
OUT = Path(os.getenv("OUTPUTS_DIR", Path(__file__).resolve().parents[2] / "outputs"))
PAL = {"pure_relevance": "#6c7a89", "margin_only": "#e08a1e", "balanced": "#1b9e77"}
WKEYS = {"w_margin": "Net Margin weight", "w_gmv": "GMV weight", "fairness_strength": "Seller Fairness (mu strength)", "liquidity_boost": "Distressed Liquidity boost", "diversity_lambda": "DPP Diversity (lambda)"}
DEFAULTS = {"w_margin": 0.4, "w_gmv": 0.3, "fairness_strength": 0.5, "liquidity_boost": 0.4, "diversity_lambda": 0.3}

st.set_page_config(page_title="Marketplace Control Tower", page_icon="🧭", layout="wide")
st.markdown("""<style>
.card{border:1px solid #e3e6ea;border-radius:10px;padding:8px 10px;margin-bottom:8px;display:flex;gap:10px;background:#fff}
.card img{width:74px;height:74px;border-radius:8px;object-fit:cover}
.card .t{font-weight:600;font-size:0.95rem}.card .s{font-size:0.78rem;color:#555}
.badge{display:inline-block;border-radius:10px;padding:1px 8px;margin:2px 3px 0 0;font-size:0.7rem;color:#fff}
.b-cold{background:#1b9e77}.b-dist{background:#d1495b}.b-take{background:#6a4c93}.b-ad{background:#e08a1e}
.rk{font-size:1.3rem;font-weight:700;color:#334;min-width:30px}
</style>""", unsafe_allow_html=True)


def api(method: str, path: str, payload: Optional[dict] = None, timeout: int = 120) -> Optional[Any]:
    """Call the Flask API; on failure show an error banner and return None (never crashes a tab)."""
    try:
        r = requests.request(method, API + path, json=payload, timeout=timeout)
        if r.status_code >= 400:
            st.error(f"API {path} -> {r.status_code}: {r.text[:300]}")
            return None
        return r.json()
    except Exception as e:
        st.error(f"API unreachable at {API}: {e}")
        return None


@st.cache_data(ttl=30, show_spinner=False)
def get_report(name: str) -> Optional[dict]:
    try:
        r = requests.get(f"{API}/api/v1/reports/{name}", timeout=20)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def img_b64(lid: int) -> str:
    p = OUT / "data" / "images" / f"{lid}.png"
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


@st.cache_data(ttl=300, show_spinner=False)
def get_meta() -> Optional[dict]:
    try:
        return requests.get(f"{API}/api/v1/meta", timeout=20).json()
    except Exception:
        return None


def card(it: dict, show_delta: bool = False) -> str:
    cls = {"Cold-Start Boost": "b-cold", "Distressed <48h": "b-dist", "High Take-Rate": "b-take", "Sponsored": "b-ad"}
    badges = "".join(f'<span class="badge {cls[b]}">{b}</span>' for b in it["badges"])
    move = ""
    if show_delta:
        d = it["unconstrained_rank"] - it["rank"]
        move = f' &nbsp; <b style="color:{"#1b9e77" if d > 0 else "#d1495b" if d < 0 else "#888"}">{"▲" if d > 0 else "▼" if d < 0 else "•"}{abs(d) if d else ""}</b> <span class="s">(relevance rank {it["unconstrained_rank"]})</span>'
    return (f'<div class="card"><div class="rk">{it["rank"]}</div><img src="data:image/png;base64,{img_b64(it["listing_id"])}"/>'
            f'<div><div class="t">#{it["listing_id"]} {it["category"].replace("_", " ")} · ${it["base_price"]:.0f}{move}</div>'
            f'<div class="s">pCTR {it["pCTR"]:.2f} · pCVR {it["pCVR"]:.2f} · pCancel {it["pCancel"]:.2f} · E[GMV] ${it["e_gmv"]:.0f} · margin ${it["net_margin"]:.0f}</div>'
            f'<div class="s">fair +{it["fairness_bonus"]:.3f} · liquidity +{it["liquidity_bonus"]:.3f} · inv {it["inventory"]} · {it["hours_to_expiry"]:.0f}h to expiry</div>{badges}</div></div>')


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🧭 Control Tower")
health = None
try:
    health = requests.get(f"{API}/health", timeout=10).json()
except Exception:
    pass
if health:
    g = health.get("gpu", {})
    st.sidebar.success(f"API online · {g.get('device', 'cpu')}")
    st.sidebar.caption(f"Vector index: **{health.get('vector_backend', '?')}** · LLM: **{health.get('llm', {}).get('mode', '?')}**")
else:
    st.sidebar.error(f"API offline ({API})")
meta = get_meta()
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

t1, t2, t3, t4, t5 = st.tabs(["1 · Live Feed Simulator", "2 · Trade-off & Pareto", "3 · Model Diagnostics & GPU", "4 · Liquidity & Fairness", "5 · VLM Co-Pilot"])

# ----------------------------------------------------------------------------- tab 1
with t1:
    st.header("Live Two-Sided Feed Simulator")
    if not meta:
        st.warning("Start the API first (`python -m src.api.app`).")
    else:
        c = st.columns([1, 1, 1, 1])
        metro = c[0].selectbox("Metro / H3 zone", meta["metros"], key="metro")
        personas = [p for p in meta["personas"] if p["metro"] == metro]
        plab = {f'{p["tier_name"]} · likes {p["pref_category"]} · user {p["user_id"]}': p["user_id"] for p in personas}
        user = plab[c[1].selectbox("User persona", list(plab))]
        lead = c[2].slider("Lead time (days) — urgency", 0.0, 30.0, 2.0, 0.5, key="lead")
        hour = c[3].slider("Hour of day", 0.0, 23.0, 19.0, 1.0, key="hour")
        s = st.columns(5)
        for col, (k, lab) in zip(s, WKEYS.items()):
            col.slider(lab, 0.0, 1.0, step=0.05, key=k)
        res = api("POST", "/api/v1/rank", {"user_id": user, "metro": metro, "hour": hour, "lead_days": lead, "weights": {k: st.session_state[k] for k in WKEYS}})
        if res:
            st.session_state["last_rank"] = {"user": user, "items": res["items"]}
            lat, wf = res["latency_ms"], res["waterfall"]
            m = st.columns(6)
            m[0].metric("Catalog", wf["all"]); m[1].metric("After geo", wf["after_geo"]); m[2].metric("In stock", wf["after_availability"]); m[3].metric("Retrieved", wf["after_retrieval"]); m[4].metric("Ranked", wf["after_ranking"]); m[5].metric("Total latency", f'{lat["total"]:.1f} ms')
            A, B = res["unconstrained"]["items"][:10], res["items"][:10]
            ov = len({i["listing_id"] for i in A} & {i["listing_id"] for i in B})
            def avg(L, k): return sum(i[k] for i in L) / max(1, len(L))
            st.caption(f"Top-10 overlap: **{ov}/10** · avg net margin ${avg(B, 'net_margin'):.1f} vs ${avg(A, 'net_margin'):.1f} · avg pCancel {avg(B, 'pCancel'):.3f} vs {avg(A, 'pCancel'):.3f} · cold-start items {sum(i['is_cold'] for i in B)} vs {sum(i['is_cold'] for i in A)}")
            L, R = st.columns(2)
            L.subheader("Unconstrained Relevance Feed"); R.subheader("Constrained Marketplace Feed")
            for it in A: L.markdown(card(it), unsafe_allow_html=True)
            for it in B: R.markdown(card(it, show_delta=True), unsafe_allow_html=True)
            with st.expander("Full decomposed scores (all 20 slots)"):
                st.dataframe(pd.DataFrame(res["items"]).drop(columns=["image_path", "badges"]), use_container_width=True, height=360)
            st.caption(f"Stage latency (ms): " + " · ".join(f"{k.split('_', 1)[-1]} {v:.1f}" for k, v in lat.items() if k != "total"))

# ----------------------------------------------------------------------------- tab 2
with t2:
    st.header("Marketplace Trade-off & Pareto Frontier")
    par, pol = get_report("pareto"), get_report("policy_sim")
    if pol:
        dfp = pd.DataFrame(pol["policies"]).T.drop(columns=["policy"], errors="ignore").reset_index().rename(columns={"index": "policy"})
        st.subheader(f"Policy comparison ({pol['n_sessions']} simulated sessions)")
        cols = st.columns(5)
        for col, (k, t) in zip(cols, [("gmv", "Total GMV ($)"), ("net_margin", "Net margin ($)"), ("cancel_rate", "Cancellation rate"), ("fill_rate", "Inventory fill rate"), ("exposure_gini", "Seller exposure Gini")]):
            f = px.bar(dfp, x="policy", y=k, color="policy", color_discrete_map=PAL, title=t); f.update_layout(showlegend=False, height=300, margin=dict(t=40, b=10), xaxis_title=None, yaxis_title=None); col.plotly_chart(f, use_container_width=True)
    if par:
        d = pd.DataFrame(par["presets"])
        c1, c2 = st.columns(2)
        f = px.scatter(d, x="exposure_gini", y="gmv", size="fill_rate", color="net_margin", text="preset", symbol="pareto_optimal", color_continuous_scale="Viridis", title="GMV vs seller Gini (size = fill rate, colour = net margin)")
        f.update_traces(textposition="top center", marker=dict(line=dict(width=1, color="black"))); f.update_layout(height=520); c1.plotly_chart(f, use_container_width=True)
        f = px.parallel_coordinates(d, dimensions=["gmv", "net_margin", "fill_rate", "exposure_gini", "cancel_rate"], color="gmv", color_continuous_scale="Viridis", title="Preset trade-offs (parallel coordinates)"); f.update_layout(height=520); c2.plotly_chart(f, use_container_width=True)
        st.dataframe(d.drop(columns=["n_sessions", "policy"]).round(3), use_container_width=True)
    st.subheader("Try your own weights")
    if st.button("Simulate 100 sessions with the Tab-1 slider weights (≈15 s)"):
        with st.spinner("Simulating three policies…"):
            r = api("POST", "/api/v1/simulate_policy", {"n_sessions": 100, "weights": {k: st.session_state[k] for k in WKEYS}})
        if r:
            st.dataframe(pd.DataFrame(r["policies"]).T[["gmv", "net_margin", "cancel_rate", "fill_rate", "distressed_fill_rate", "exposure_gini", "cold_start_exposure_share"]].round(3), use_container_width=True)
    p = OUT / "plots" / "pareto_gmv_vs_gini.png"
    if p.exists(): st.image(str(p), caption="Saved Pareto plot (outputs/plots)")

# ----------------------------------------------------------------------------- tab 3
with t3:
    st.header("Multi-Objective Model Diagnostics & GPU Telemetry")
    mt = get_report("metrics")
    if mt:
        c = st.columns(5)
        for col, k, lab in zip(c, ["ctr", "cvr", "cancel", "repeat"], ["pCTR", "pCVR", "pCancel", "pRepeat"]):
            col.metric(f"{lab} AUC", f'{mt[k].get("auc", mt[k].get("auc_observed", 0)):.3f}')
        c[4].metric("GMV R² (log)", f'{mt["gmv"]["r2_log"]:.3f}')
        r = mt["retrieval"]
        st.caption(f"Retrieval: Recall@20 {r['recall_at_20']:.3f} (popularity {r['popularity_recall_at_20']:.3f}) · Recall@200 {r['recall_at_200']:.3f} · index **{r['latency']['backend']}** p50 {r['latency']['p50_ms']:.2f} ms / p95 {r['latency']['p95_ms']:.2f} ms (target <15 ms)")
        d = mt["debiasing"]
        st.caption(f"Position-bias debiasing: Spearman vs true P(click|exam) PAL {d['spearman_true_pclick_PAL']:.3f} vs naive {d['spearman_true_pclick_naive']:.3f}")
    for f, cap in [("training_loss.png", "Training curves"), ("roc_curves.png", "ROC per task"), ("calibration_curves.png", "Calibration per task"), ("position_bias_debiasing.png", "Position-bias de-biasing")]:
        if (OUT / "plots" / f).exists(): st.image(str(OUT / "plots" / f), caption=cap)
    st.subheader("Live CUDA telemetry & stage latency")
    h = requests.get(f"{API}/health", timeout=10).json() if health else {}
    g = h.get("gpu", {})
    if g.get("cuda"):
        fig = go.Figure(go.Indicator(mode="gauge+number", value=g["used_mb"], number={"suffix": " MB"}, title={"text": f"{g['device']} VRAM used (of {g['total_mb']:.0f} MB)"}, gauge={"axis": {"range": [0, g["total_mb"]]}, "bar": {"color": "#1b9e77"}}))
        fig.update_layout(height=280, margin=dict(t=60, b=10)); st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("CUDA not available in the API process (CPU mode).")
    lat = get_report("latency")
    if st.button("Measure latency now (30 live requests)") and meta:
        import numpy as np
        acc: Dict[str, List[float]] = {}
        for i in range(30):
            r = api("POST", "/api/v1/rank", {"user_id": i * 7 % meta["n_users"], "compare_unconstrained": False})
            for k, v in (r or {}).get("latency_ms", {}).items(): acc.setdefault(k, []).append(v)
        lat = {"backend": h.get("vector_backend"), **{k: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))} for k, v in acc.items()}}
    if lat:
        names = {"stage1_geo_faiss": "Stage 1 Geo+FAISS", "stage2_ple_gpu": "Stage 2 PLE GPU", "stage3_utility": "Stage 3 Utility", "stage4_constrained_rerank": "Stage 4 Constrained Re-Ranker"}
        d = pd.DataFrame([{"stage": names[k], "p50 ms": lat[k]["p50"], "p95 ms": lat[k]["p95"]} for k in names if k in lat])
        st.plotly_chart(px.bar(d.melt("stage"), x="value", y="stage", color="variable", barmode="group", orientation="h", labels={"value": "ms"}, title=f"Stage latency (index backend: {lat.get('backend')})"), use_container_width=True)
        if "total" in lat: st.caption(f"End-to-end p50 {lat['total']['p50']:.1f} ms · p95 {lat['total']['p95']:.1f} ms")

# ----------------------------------------------------------------------------- tab 4
with t4:
    st.header("Supply Liquidity & Seller Fairness Inspector")
    fa = get_report("fairness")
    if fa:
        grp = pd.DataFrame(fa["group_share"]).T.reset_index().melt("index", var_name="seller group", value_name="exposure share").rename(columns={"index": "policy"})
        c1, c2 = st.columns(2)
        f = px.bar(grp, x="seller group", y="exposure share", color="policy", barmode="group", color_discrete_map=PAL, title="Impression share: top sellers vs long-tail vs cold-start")
        for gname, share in fa["group_population_share"].items(): f.add_scatter(x=[gname], y=[share], mode="markers", marker=dict(symbol="line-ew", size=40, color="black", line=dict(width=3, color="black")), name="share of sellers" if gname == "cold-start" else None, showlegend=gname == "cold-start")
        c1.plotly_chart(f, use_container_width=True)
        fl = go.Figure()
        for pn, dd in fa["lorenz"].items(): fl.add_scatter(x=dd["x"], y=dd["y"], name=f"{pn} (Gini {fa['gini'][pn]:.2f})", line=dict(color=PAL[pn], width=3))
        fl.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="equality"); fl.update_layout(title="Exposure Lorenz curves", xaxis_title="cumulative share of sellers", yaxis_title="cumulative exposure")
        c2.plotly_chart(fl, use_container_width=True)
        heat = pd.DataFrame(fa["top20_heat"], index=[f"#{i}" for i in fa["top_seller_ids"]]).T
        st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="Magma", labels=dict(color="exposure share"), title="Exposure share of the 20 largest incumbent sellers, by policy"), use_container_width=True)
        h = pd.DataFrame(fa["mu_history"])
        if not h.empty:
            fm = go.Figure()
            fm.add_scatter(x=h["step"], y=h["mu_cold"], name="mean μ (cold-start)", line=dict(width=3, color="#1b9e77")); fm.add_scatter(x=h["step"], y=h["mu_established"], name="mean μ (established)", line=dict(width=3, color="#6c7a89"))
            fm.add_scatter(x=h["step"], y=h["mu_max"], name="max μ", line=dict(dash="dot", color="#d1495b")); fm.update_layout(title="Lagrangian dual multiplier (μ) convergence during the balanced simulation", xaxis_title="sessions served", yaxis_title="μ", height=420)
            st.plotly_chart(fm, use_container_width=True)
    p = OUT / "plots" / "seller_fairness.png"
    if p.exists(): st.image(str(p), caption="Saved fairness plots (outputs/plots)")
    st.subheader("Distressed inventory in the current feed")
    lr = st.session_state.get("last_rank")
    if lr:
        d = pd.DataFrame(lr["items"])[["rank", "listing_id", "category", "inventory", "hours_to_expiry", "liquidity_bonus", "scarcity_penalty", "fairness_bonus", "is_cold"]]
        st.dataframe(d, use_container_width=True, height=300)
    else:
        st.info("Open Tab 1 to generate a feed.")

# ----------------------------------------------------------------------------- tab 5
with t5:
    st.header("Qwen3-VL Multimodal Merchandising Co-Pilot")
    llm = (health or {}).get("llm", {})
    st.caption(f"LLM endpoint `{llm.get('base_url', '?')}` · model `{llm.get('model', '?')}` · mode **{llm.get('mode', '?')}** (mock = deterministic offline fallback)")
    lr = st.session_state.get("last_rank")
    a, b = st.columns(2)
    with a:
        st.subheader("Listing quality & cold-start tagging")
        if lr:
            opts = {f'rank {i["rank"]} · #{i["listing_id"]} {i["category"]} ${i["base_price"]:.0f}': i for i in lr["items"]}
            it = opts[st.selectbox("Ranked listing", list(opts))]
            ic, tc = st.columns([1, 2])
            ic.image(str(OUT / "data" / "images" / f'{it["listing_id"]}.png'), width=220)
            tc.json({k: it[k] for k in ["base_price", "take_rate", "subsidy", "fulfillment_cost", "net_margin", "pCTR", "pCVR", "pCancel", "inventory", "hours_to_expiry", "is_cold", "badges"]})
            use_img = st.checkbox("Send image to the VLM", True)
            if st.button("Run VLM quality / cold-start extraction"):
                with st.spinner("Calling VLM…"):
                    r = api("POST", "/api/v1/llm/audit_feed", {"mode": "listing_vlm", "listing_id": it["listing_id"], "use_image": use_img}, timeout=180)
                if r: st.success(f"mode: {r['llm']}"); st.json(r["analysis"])
            if st.button("Explain this ranking"):
                with st.spinner("Auditing…"):
                    r = api("POST", "/api/v1/llm/audit_feed", {"mode": "explain", "user_id": lr["user"], "listing_id": it["listing_id"], "weights": {k: st.session_state[k] for k in WKEYS}}, timeout=180)
                if r and r.get("explanations"):
                    e = r["explanations"][0]; st.info(e["explanation"]); st.write("Drivers:", e["drivers"]); st.caption(f"mode: {e['mode']}")
        else:
            st.info("Open Tab 1 first to generate a ranked feed.")
    with b:
        st.subheader("Natural-language objective → utility weights")
        goal = st.text_area("Marketplace objective", "Maximize weekend hotel fill rate in Miami without hurting cancellation rate", height=90)
        dry = st.checkbox("Dry-run in the simulator (≈10 s)", True)
        if st.button("Translate & test"):
            with st.spinner("Translating…"):
                r = api("POST", "/api/v1/llm/audit_feed", {"mode": "policy_from_text", "goal": goal, "dry_run": dry, "weights": {k: st.session_state[k] for k in WKEYS}}, timeout=240)
            st.session_state["policy_res"] = r
        r = st.session_state.get("policy_res")
        if r:
            st.caption(f"LLM mode: {r['llm']}"); st.write(r.get("rationale", ""))
            st.dataframe(pd.DataFrame({"weight": list(r["weights"]), "proposed": list(r["weights"].values())}).set_index("weight").T, use_container_width=True)
            if "dry_run" in r:
                dd = r["dry_run"]; st.dataframe(pd.DataFrame(dd).round(4), use_container_width=True)
            def apply(w=r["weights"]):
                for k in WKEYS:
                    if k in w: st.session_state[k] = float(w[k])
            st.button("Apply weights to Tab-1 sliders", on_click=apply)
