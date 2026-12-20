"""6-tab Streamlit workbench for the OOS Substitution Engine (written for streamlit 1.12-compatible APIs)."""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from config.settings import NODES, settings  # noqa: E402
from src.models.hybrid_retriever import alpha_of  # noqa: E402

API_URL = os.environ.get("API_URL", "http://%s:%d" % (settings.api_host, settings.api_port))
st.set_page_config(page_title="OOS Substitution Engine", page_icon="🛒", layout="wide")
cache = getattr(st, "cache_resource", None) or st.experimental_singleton

st.markdown("""
<style>
.chip{display:inline-block;padding:2px 9px;margin:2px 4px 2px 0;border-radius:11px;font-size:12px;background:#e8f1fc;color:#0e3d7e;border:1px solid #cce3fd}
.chip.stock{background:#e6f7ef;color:#006c10;border-color:#b9e6cc}
.chip.warn{background:#fff3e0;color:#8a4b00;border-color:#ffd9a8}
.tag{display:inline-block;padding:1px 8px;border-radius:4px;font-size:11px;font-weight:600}
.tag.vlm{background:#6a4ce2;color:#fff}.tag.fb{background:#9c9c9c;color:#fff}
.oos{color:#c0272d;font-weight:700}
.card-title{font-weight:600;font-size:14px;min-height:40px}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def api(method: str, path: str, payload: Optional[dict] = None, timeout: float = 120) -> Tuple[bool, Any, float]:
    t = time.perf_counter()
    try:
        r = requests.request(method, API_URL + path, json=payload, timeout=timeout)
        ms = (time.perf_counter() - t) * 1e3
        try:
            data = r.json()
        except ValueError:
            data = {"error": r.text[:200]}
        return r.ok, data, ms
    except Exception as e:
        return False, {"error": "API unreachable at %s (%s)" % (API_URL, str(e)[:80])}, (time.perf_counter() - t) * 1e3


@cache
def get_cpu_retriever():
    from src.models.runtime import load_retriever
    return load_retriever(with_ranker=True, device="cpu")  # tuner runs in-process on CPU: no VRAM contention with the API


def img(rec: Dict[str, Any]) -> str:
    return str(settings.p("data", rec["image_path"]))


@cache
def _load(path: str) -> Any:
    from PIL import Image
    return Image.open(path).convert("RGB")


def show(src: Any, **kw: Any) -> None:
    """st.image with a PIL object (streamlit 1.12 does not reliably serve raw local paths)."""
    st.image(_load(src) if isinstance(src, str) else src, **kw)


def esc(t: str) -> str:
    """Streamlit renders $...$ as LaTeX -> escape dollar signs in prose."""
    return t.replace("$", "\\$")


def chips(badges: List[str]) -> str:
    out = []
    for b in badges:
        cls = "stock" if b.startswith(("In Stock", "Ships from")) else "warn" if "Higher" in b or "(low)" in b else ""
        out.append('<span class="chip %s">%s</span>' % (cls, b))
    return "".join(out)


def tag(source: str) -> str:
    return '<span class="tag vlm">Qwen3-VL</span>' if source == "vlm" else '<span class="tag fb">rule fallback</span>'


def oos_options(rt: Any, node: str, leaf: Optional[str] = None) -> List[str]:
    st_ = rt.store
    ix = np.where(st_.stock[:, st_.nodes.index(node)] == 0)[0]
    return [st_.sku_ids[i] for i in ix if leaf in (None, "all") or st_.leaf[i] == leaf][:600]


def render_cards(res: Dict[str, Any], src_id: str, rt: Any, interactive: bool, key: str) -> None:
    cands = res["candidates"]
    if not cands:
        st.warning("No eligible in-stock substitutes pass the guardrails at this node.")
        return
    cols = st.columns(len(cands))
    for col, c in zip(cols, cands):
        with col:
            rec = rt.store.row(c["sku_id"]) if rt.store.has(c["sku_id"]) else None
            if rec is not None and Path(img(rec)).exists():
                show(img(rec), use_column_width=True)
            st.markdown('<div class="card-title">#%d %s</div>' % (c["rank"], c["title"]), unsafe_allow_html=True)
            st.markdown(esc("**$%.2f** · $%.3f/unit · %d in stock" % (c["price"], c["unit_price"], c["stock_qty"])))
            st.markdown(chips(c["badges"]), unsafe_allow_html=True)
            if c.get("rationale"):
                st.markdown("%s &nbsp;%s" % (tag(c["rationale"]["source"]), esc(c["rationale"]["text"])), unsafe_allow_html=True)
            s = c["scores"]
            st.caption("P(accept) %s · hybrid %.2f · graph %.2f · visual %.2f" % (
                "%.3f" % s["p_accept"] if s["p_accept"] is not None else "n/a", s["s_hybrid"], s["s_graph"], s["s_visual"]))
            if interactive:
                if st.button("Click", key="%s_click_%s" % (key, c["sku_id"])):
                    ok, d, _ = api("POST", "/api/v1/feedback", {"action": "click", "sku_id": src_id, "substitute_id": c["sku_id"],
                                                                 "node": res["node"], "rank": c["rank"], "simulated": True})
                    st.session_state["t1_msg"] = "Click recorded" if ok else str(d)
                if st.button("Replace in Cart", key="%s_cart_%s" % (key, c["sku_id"])):
                    api("POST", "/api/v1/feedback", {"action": "click", "sku_id": src_id, "substitute_id": c["sku_id"],
                                                     "node": res["node"], "rank": c["rank"], "simulated": True})
                    ok, d, _ = api("POST", "/api/v1/feedback", {"action": "cart_recovery", "sku_id": src_id, "substitute_id": c["sku_id"],
                                                                 "node": res["node"], "rank": c["rank"], "simulated": True})
                    st.session_state["t1_msg"] = "Cart recovered with %s" % c["sku_id"] if ok else str(d)


def latency_line(lat: Dict[str, float]) -> str:
    return " · ".join("%s %.1f ms" % (k.replace("_ms", ""), v) for k, v in lat.items())


# ------------------------------------------------------------------ header / sidebar
rt = get_cpu_retriever()
ok_h, health, _ = api("GET", "/health", timeout=10)
ok_k, kp, _ = api("GET", "/api/v1/kpis", timeout=10)
st.title("🛒 OOS Substitution Engine")
st.caption("Weighted hybrid retrieval (directed co-visitation graph + CLIP multimodal) → guardrails → GPU XGBoost re-ranker → "
           "qwen3-vl-30b-a3b-instruct rationales")
with st.sidebar:
    st.subheader("Service")
    st.write("API: `%s`" % API_URL)
    if ok_h:
        st.success("API online · %s" % health["cuda"].get("device_name", "CPU"))
        st.write("VLM: **%s**" % health["vlm"]["status"])
    else:
        st.error(health.get("error", "API offline"))
    st.subheader("Live KPIs")
    if ok_k:
        st.metric("Substitution CTR", "%.1f%%" % (100 * kp["substitution_ctr"]))
        st.metric("Cart Recovery Rate", "%.1f%%" % (100 * kp["cart_recovery_rate"]))
        st.caption("%d impressions · %d clicks · %d recoveries" % (kp["impressions"], kp["clicks"], kp["cart_recoveries"]))

tabs = st.tabs(["1 · Shopper OOS PDP & Cart Recovery", "2 · Hybrid α & Guardrail Tuner", "3 · Cold-Start VLM Inspector",
                "4 · Offline Evaluation & Diagnostics", "5 · Telemetry, Logs & API Explorer", "6 · End-to-End Flows"])

# ================================================================== TAB 1
with tabs[0]:
    st.subheader("Out-of-stock product page")
    c1, c2, c3, c4 = st.columns([1, 1.4, 1.6, 1])
    node1 = c1.selectbox("Fulfillment node", NODES, key="t1_node")
    leaf1 = c2.selectbox("Category", ["all"] + sorted(set(rt.store.leaf.tolist())), key="t1_leaf")
    opts = oos_options(rt, node1, leaf1)
    # default to a warm SKU with history so the demo shows graph + content signals
    default_sku = next((s for s in opts if rt.n_events(s) >= 10), opts[0] if opts else None)
    sku1 = c3.selectbox("OOS target SKU (qty 0 at node)", opts, index=opts.index(default_sku) if default_sku in opts else 0,
                        format_func=lambda s: "%s · %s" % (s, rt.store.row(s)["title"]), key="t1_sku")
    k1 = c4.slider("Top-K", 1, 5, 4, key="t1_k")
    want_rat = st.checkbox("Generate qwen3-vl shopper rationales (falls back to rule templates when the server is offline)", True, key="t1_rat")
    params = (sku1, node1, k1, want_rat)
    if st.button("Find substitutes", key="t1_go") or st.session_state.get("t1_params") != params:
        ok, res, ms = api("POST", "/api/v1/substitute", {"sku_id": sku1, "node": node1, "k": k1, "rationale": want_rat})
        st.session_state["t1_params"] = params
        st.session_state["t1_res"] = res if ok else {"error": res.get("error")}
        if ok and res["candidates"]:
            api("POST", "/api/v1/feedback", {"action": "impression", "sku_id": sku1, "node": node1, "simulated": True,
                                              "substitute_id": res["candidates"][0]["sku_id"]})
    res = st.session_state.get("t1_res")
    if res and "error" in res:
        st.error(res["error"])
    elif res:
        src = rt.store.row(res["source"])
        a, b = st.columns([1, 4])
        with a:
            show(img(src), use_column_width=True)
        with b:
            st.markdown("### %s" % src["title"])
            st.markdown(esc('<span class="oos">OUT OF STOCK</span> at %s · $%.2f · N_i = %d historical switches · α = %.3f%s' % (
                res["node"], src["price"], res["N_i"], res["alpha"], " · **cold-start → pure content**" if res["cold_start"] else "")),
                unsafe_allow_html=True)
            st.write("Eligible after guardrails: **%d** of %d pooled · ranker: `%s`" % (res["n_eligible"], res["pool_size"], res["ranker"]))
            st.caption(latency_line(res["latency_ms"]))
        st.markdown("#### Recommended in-stock replacements")
        render_cards(res, res["source"], rt, True, "t1")
        if st.session_state.get("t1_msg"):
            st.info(st.session_state["t1_msg"])
        ok_k2, kp2, _ = api("GET", "/api/v1/kpis", timeout=10)
        if ok_k2:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Impressions", kp2["impressions"]); m2.metric("Substitution CTR", "%.1f%%" % (100 * kp2["substitution_ctr"]))
            m3.metric("Cart recoveries", kp2["cart_recoveries"]); m4.metric("Cart Recovery Rate", "%.1f%%" % (100 * kp2["cart_recovery_rate"]))

# ================================================================== TAB 2
with tabs[1]:
    st.subheader("Hybrid weighting α(N) and guardrail tuner (in-process, CPU)")
    c1, c2, c3 = st.columns(3)
    node2 = c1.selectbox("Node", NODES, key="t2_node")
    leaf2 = c2.selectbox("Category", ["all"] + sorted(set(rt.store.leaf.tolist())), key="t2_leaf")
    opts2 = oos_options(rt, node2, leaf2)
    d2 = next((s for s in opts2 if rt.n_events(s) >= 10), opts2[0] if opts2 else None)
    sku2 = c3.selectbox("OOS SKU", opts2, index=opts2.index(d2) if d2 in opts2 else 0,
                        format_func=lambda s: "%s · N=%d · %s" % (s, rt.n_events(s), rt.store.row(s)["title"]), key="t2_sku")
    s1, s2, s3, s4 = st.columns(4)
    tau = s1.slider("τ (confidence prior)", 1.0, 200.0, float(settings.tau), 1.0, key="t2_tau")
    manual = s2.checkbox("Manual α override", False, key="t2_man")
    a_over = s2.slider("α", 0.0, 1.0, 0.5, 0.05, key="t2_alpha", disabled=not manual)
    safety = s3.slider("safety_stock_min", 0, 20, settings.safety_stock_min, key="t2_safe")
    cap = s4.slider("max_price_increase_pct", 0, 200, int(settings.max_price_increase_pct), key="t2_cap")
    use_rank = st.checkbox("Re-rank with XGBoost (otherwise sort by hybrid score)", False, key="t2_rank")
    r2 = rt.retrieve(sku2, node2, k=8, use_ranker=use_rank, tau=tau, alpha_override=a_over if manual else None,
                     safety_stock_min=safety, max_price_increase_pct=float(cap))
    m = st.columns(4)
    m[0].metric("N_i (graph switches)", r2["N_i"]); m[1].metric("α used", "%.3f" % r2["alpha"])
    m[2].metric("Eligible", r2["n_eligible"]); m[3].metric("Rejected (excl. other categories)", len(r2["rejected"]))
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("**Top candidates** (score = α·graph + (1−α)·content)")
        rows = [{"rank": c["rank"], "sku": c["sku_id"], "title": c["title"], "price": c["price"], "hybrid": c["scores"]["s_hybrid"],
                 "graph": c["scores"]["s_graph"], "content": c["scores"]["s_content"], "p_accept": c["scores"]["p_accept"]}
                for c in r2["candidates"]]
        st.dataframe(pd.DataFrame(rows))
    with right:
        n_axis = np.arange(0, 201)
        st.markdown("**α(N) at τ = %g** (current N_i = %d → α = %.3f)" % (tau, r2["N_i"], alpha_of(r2["N_i"], tau)))
        st.line_chart(pd.DataFrame({"alpha": [alpha_of(n, tau) for n in n_axis]}, index=n_axis))
    st.markdown("#### Filtered-out candidates audit")
    rej = pd.DataFrame(r2["rejected"])
    if len(rej):
        rej["rule"] = rej["reason"].str.split(":").str[0]
        pick = st.selectbox("Rejection rule", ["all"] + sorted(rej["rule"].unique()), key="t2_rule")
        view = rej if pick == "all" else rej[rej["rule"] == pick]
        st.dataframe(view[["sku_id", "title", "reason", "price", "stock_qty"]])
        st.bar_chart(rej["rule"].value_counts())
    else:
        st.success("No candidates rejected by guardrails with the current settings.")
    st.caption("Cross-category candidates rejected: %d · counts: %s" % (r2["rejection_counts"].get("different_leaf_category", 0),
                                                                     json.dumps(r2["rejection_counts"])))

# ================================================================== TAB 3
with tabs[2]:
    st.subheader("Cold-start SKU onboarding & VLM inspector")
    st.write("A zero-history SKU is inspected by **qwen3-vl-30b-a3b-instruct** (image + title), embedded on GPU with CLIP, "
             "added to the live FAISS index, and immediately served with **α = 0** (100 % content).")
    mode = st.radio("Source", ["Pick a held-out cold-start catalog SKU", "Upload a product image"], key="t3_mode")
    img_payload: Dict[str, Any] = {}
    title3 = ""
    preview: Optional[Any] = None
    if mode.startswith("Pick"):
        cold = rt.store.catalog[rt.store.catalog["is_cold"]]
        pick3 = st.selectbox("Cold-start SKU", cold["sku_id"].tolist(), index=3, key="t3_sku",
                             format_func=lambda s: "%s · %s" % (s, rt.store.row(s)["title"]))
        rec3 = rt.store.row(pick3)
        title3 = st.text_input("Raw title", rec3["title"], key="t3_title")
        specs3 = st.text_input("Raw specs (optional — leave empty to rely on the image)", "", key="t3_specs")
        img_payload = {"image_path": "outputs/data/" + rec3["image_path"]}
        preview = img(rec3)
        price3 = float(rec3["price"])
    else:
        up = st.file_uploader("Product image (PNG/JPG)", type=["png", "jpg", "jpeg"], key="t3_up")
        title3 = st.text_input("Raw title", "Brewhaus Navy Insulated Tumbler", key="t3_title_up")
        specs3 = st.text_input("Raw specs (optional)", "", key="t3_specs_up")
        price3 = st.number_input("Price", 1.0, 500.0, 24.99, key="t3_price")
        if up is not None:
            raw = up.read()
            img_payload = {"image_b64": base64.b64encode(raw).decode()}
            preview = raw
    node3 = st.selectbox("Serve substitutes at node", NODES, key="t3_node")
    if st.button("Inspect with Qwen3-VL → index on GPU → recommend", key="t3_go"):
        if not img_payload:
            st.warning("Select or upload an image first.")
        else:
            with st.spinner("VLM inspection, CLIP embedding and live indexing…"):
                ok, d, ms = api("POST", "/api/v1/cold-start/enrich", {"title": title3, "specs": specs3, "price": price3, "node": node3,
                                                                       "k": 4, **img_payload})
            st.session_state["t3_res"] = (d, preview, ms) if ok else ({"error": d.get("error")}, preview, ms)
    r3 = st.session_state.get("t3_res")
    if r3:
        d, prev, ms = r3
        if "error" in d:
            st.error(d["error"])
        else:
            ex, subs = d["extraction"], d["substitutes"]
            a, b, c = st.columns([1, 1.3, 1.3])
            with a:
                show(prev, use_column_width=True)
                st.markdown("%s &nbsp; `%s`" % (tag(ex["source"]), d["sku_id"]), unsafe_allow_html=True)
            with b:
                st.markdown("**Extracted structure**")
                st.json({"category": ex["leaf"], "color": ex.get("color"), "silhouette": ex.get("silhouette"),
                         "material_texture": ex.get("material_texture"), "facets": d["facets_used"],
                         "facets_defaulted_to_leaf_mode": d["facets_defaulted"]})
            with c:
                lat = subs["latency_ms"]
                st.markdown("**Real-time indexing**")
                st.metric("α routing weight", "%.1f" % subs["alpha"], "cold-start → 100% content" if subs["alpha"] == 0 else "")
                st.write("VLM extract **%.0f ms** · CLIP embed **%.0f ms** · index add **%.1f ms** · retrieval **%.1f ms**" % (
                    lat["vlm_extract_ms"], lat["clip_embed_ms"], lat["index_add_ms"], lat["total_ms"]))
                st.write("Index now holds **%d** vectors · encoder `%s`" % (d["index_size"], d["encoder_backend"]))
            st.success("Immediate cold-start recommendations (N_i = %d, α = %.1f)" % (subs["N_i"], subs["alpha"]))
            render_cards(subs, d["sku_id"], rt, False, "t3")

# ================================================================== TAB 4
with tabs[3]:
    st.subheader("Offline evaluation, feature visualizations and diagnostics")
    summ_path = settings.p("metrics", "offline_eval_summary.json")
    if summ_path.exists():
        summ = json.loads(summ_path.read_text())
        ov = pd.DataFrame(summ["overall"]).T[["recall@1", "recall@3", "recall@5", "recall@10", "ndcg@5", "mrr", "aep@5",
                                               "ctr_replay@3", "cart_recovery_replay@3"]]
        st.markdown("**Overall (held-out sessions, n = %d events, %d positives)**" % (summ["protocol"]["test_events"], summ["protocol"]["positives"]))
        st.dataframe(ov.style.format("{:.3f}"))
        st.caption(summ["protocol"]["note"])
        cw = pd.concat({s: pd.DataFrame(v).T[["recall@5", "ndcg@5", "mrr", "ctr_replay@3", "cart_recovery_replay@3"]]
                        for s, v in summ["cold_vs_warm"].items()})
        st.markdown("**Cold-start vs warm slices**")
        st.dataframe(cw.style.format("{:.3f}"))
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("#### Model plots")
        for p in sorted(settings.dirs["plots"].glob("*.png")):
            show(str(p), caption=p.name, use_column_width=True)
    with g2:
        st.markdown("#### Feature visualizations")
        for p in sorted(settings.dirs["viz"].glob("*.png")):
            show(str(p), caption=p.name, use_column_width=True)
    sl_path = settings.p("metrics", "offline_eval_slices.csv")
    if sl_path.exists():
        sl = pd.read_csv(sl_path)
        st.markdown("#### Slice metrics (offline_eval_slices.csv)")
        f1, f2 = st.columns(2)
        st_pick = f1.selectbox("Slice type", sorted(sl["slice_type"].unique()), key="t4_st")
        pol = f2.selectbox("Policy", ["all"] + sorted(sl["policy"].unique()), index=4, key="t4_pol")
        v = sl[sl["slice_type"] == st_pick]
        v = v if pol == "all" else v[v["policy"] == pol]
        st.dataframe(v[["slice", "policy", "n_events", "n_positive", "recall@1", "recall@5", "ndcg@5", "mrr", "aep@5"]])

# ================================================================== TAB 5
with tabs[4]:
    st.subheader("System telemetry, logs and API explorer")
    if ok_h:
        cu = health["cuda"]
        a, b, c, d_ = st.columns(4)
        a.metric("GPU", cu.get("device_name", "cpu")); b.metric("VRAM used", "%s / %s MB" % (cu.get("vram_used_mb", "-"), cu.get("vram_total_mb", "-")))
        c.metric("Index backend", health["index"]["backend"]); d_.metric("VLM", health["vlm"]["status"])
        if cu.get("vram_total_mb"):
            st.progress(min(1.0, cu["vram_used_mb"] / cu["vram_total_mb"]))
        st.caption("Artifacts: " + ", ".join("%s %s" % (k, "✓" if v["loaded"] else "✗") for k, v in health["artifacts"].items()))
    lp = settings.p("metrics", "latency_benchmark.json")
    if lp.exists():
        lb = json.loads(lp.read_text())
        st.markdown("**Latency percentiles (ms)** — %d requests, device `%s`" % (lb["n_requests"], lb["device"]))
        df = pd.DataFrame(lb["stages_ms"]).T[["p50", "p95", "p99", "mean"]]
        st.dataframe(df)
        st.bar_chart(df[["p50", "p95", "p99"]].drop(index=[i for i in df.index if i.startswith("vlm")], errors="ignore"))
    st.markdown("#### Log tail viewer")
    logs = sorted(settings.dirs["logs"].glob("*.log"))
    lc1, lc2 = st.columns([2, 1])
    lf = lc1.selectbox("Log file", [p.name for p in logs], key="t5_log")
    n_lines = lc2.slider("Lines", 10, 200, 25, key="t5_n")
    txt = (settings.dirs["logs"] / lf).read_text(encoding="utf-8", errors="replace").splitlines()[-n_lines:]
    st.code("\n".join(l[:300] for l in txt) or "(empty)", language="text")
    st.markdown("#### Live API payload tester")
    examples = {
        "GET /health": ("GET", "/health", ""),
        "POST /api/v1/substitute": ("POST", "/api/v1/substitute", json.dumps({"sku_id": st.session_state.get("t1_params", ("sku_0005",))[0],
                                                                              "node": "STORE_FL_01", "k": 3, "rationale": False}, indent=2)),
        "POST /api/v1/cold-start/enrich": ("POST", "/api/v1/cold-start/enrich", json.dumps({
            "title": "Aero Cook Teal Insulated Tumbler 30 oz stainless steel", "specs": "capacity 30 oz; stainless steel",
            "image_path": "outputs/data/images/sku_1200.png", "price": 31.5, "node": "STORE_FL_01", "k": 3}, indent=2)),
        "POST /api/v1/feedback": ("POST", "/api/v1/feedback", json.dumps({"action": "impression", "sku_id": "sku_0005",
                                                                          "node": "STORE_FL_01", "simulated": True}, indent=2)),
    }
    ep = st.selectbox("Endpoint", list(examples), key="t5_ep")
    method, path, body0 = examples[ep]
    body = st.text_area("JSON body", body0, height=170, key="t5_body_" + ep)
    if st.button("Send request", key="t5_send"):
        try:
            payload = json.loads(body) if method == "POST" else None
            ok, data, ms = api(method, path, payload)
            st.session_state["t5_out"] = (ep, ok, data, ms)
        except ValueError as e:
            st.session_state["t5_out"] = (ep, False, {"error": "invalid JSON: %s" % e}, 0.0)
    out = st.session_state.get("t5_out")
    if out:
        st.write("**%s** → %s in %.0f ms" % (out[0], "OK" if out[1] else "ERROR", out[3]))
        data = out[2]
        if isinstance(data, dict) and "candidates" in data:  # compact view: full payloads are huge
            data = {"source": data.get("source"), "node": data.get("node"), "N_i": data.get("N_i"), "alpha": data.get("alpha"),
                    "ranker": data.get("ranker"), "n_eligible": data.get("n_eligible"), "latency_ms": data.get("latency_ms"),
                    "candidates": [{"rank": c["rank"], "sku_id": c["sku_id"], "title": c["title"], "scores": c["scores"],
                                    "badges": c["badges"]} for c in data["candidates"]],
                    "rejection_counts": data.get("rejection_counts")}
        st.json(data)


# ================================================================== TAB 6
POL = ["Graph-only", "Content-only", "Hybrid", "Hybrid+XGBoost"]


def pct(x: Any) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else "%.1f%%" % (100 * x)


def stage_frame(m: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for s in m["stages"]:
        rows.append({"Stage": s["label"], "Median set size": "%.0f" % s["median_size"], "Target retained": pct(s["target_retention"]),
                     "Equivalence precision": pct(s["equivalence_precision"]), "Ranking metrics": "-"})
    for name, pol in (("5 · α-fusion ranking (Hybrid)", "Hybrid"), ("6 · XGBoost re-rank", "Hybrid+XGBoost")):
        q = m["policies"][pol]
        rows.append({"Stage": name, "Median set size": "-", "Target retained": "-", "Equivalence precision": "-",
                     "Ranking metrics": "R@1 %.3f · R@5 %.3f · NDCG@5 %.3f · MRR %.3f" % (q["recall@1"], q["recall@5"], q["ndcg@5"], q["mrr"])})
    q = m["policies"]["Hybrid+XGBoost"]
    rows.append({"Stage": "7 · Presented top-K", "Median set size": "5", "Target retained": "-", "Equivalence precision": pct(q["aep@5"]),
                 "Ranking metrics": "CTR@3 %s · cart-recovery@3 %s" % (pct(q["ctr_replay@3"]), pct(q["cart_recovery_replay@3"]))})
    return pd.DataFrame(rows).set_index("Stage")


def policy_frame(m: Dict[str, Any]) -> pd.DataFrame:
    cols = ["recall@1", "recall@5", "ndcg@5", "mrr", "aep@5", "ctr_replay@3", "cart_recovery_replay@3"]
    return pd.DataFrame({p: {c: m["policies"][p][c] for c in cols} for p in POL}).T


with tabs[5]:
    st.subheader("End-to-end flows: five shopper situations, two worked examples each")
    fr_path = settings.p("metrics", "flow_report.json")
    if not fr_path.exists():
        st.warning("flow_report.json not found - run `python scripts/run_pipeline.py --only flows`.")
    else:
        fr = json.loads(fr_path.read_text(encoding="utf-8"))
        st.caption(fr["protocol"]["note"] + " Stock-pressure threshold: ≥ %.0f%% of facet-compatible alternatives out of stock." %
                   (100 * fr["protocol"]["stock_pressure_threshold"]))
        st.markdown("**Overall Recall@5 per flow and policy (held-out events)**")
        ov_rows, q_rows = [], []
        for fk, fv in fr["flows"].items():
            o = fv["overall"]; x = o["policies"]["Hybrid+XGBoost"]
            best = max(o["policies"]["Graph-only"]["recall@5"], o["policies"]["Content-only"]["recall@5"])
            name = fv["title"].split(" · ")[1]
            ov_rows.append({"Flow": name, "Events": o["n_events"], "Positives": o["n_positive"],
                            "Graph": o["policies"]["Graph-only"]["recall@5"], "Content": o["policies"]["Content-only"]["recall@5"],
                            "Hybrid": o["policies"]["Hybrid"]["recall@5"], "Hybrid+XGB": x["recall@5"],
                            "vs best baseline": "%+.0f%%" % (100 * (x["recall@5"] / best - 1))})
            q_rows.append({"Flow": name, "Recall@1": x["recall@1"], "NDCG@5": x["ndcg@5"], "MRR": x["mrr"], "AEP@5": x["aep@5"],
                           "CTR@3 (replay)": x["ctr_replay@3"], "Cart recovery@3 (replay)": x["cart_recovery_replay@3"]})
        st.dataframe(pd.DataFrame(ov_rows).set_index("Flow").style.format({c: "{:.3f}" for c in ("Graph", "Content", "Hybrid", "Hybrid+XGB")}))
        st.markdown("**Hybrid + XGBoost end-to-end quality per flow**")
        st.dataframe(pd.DataFrame(q_rows).set_index("Flow").style.format("{:.3f}"))
        fp = settings.p("plots", "end_to_end_flow_metrics.png")
        if fp.exists():
            show(str(fp), use_column_width=True)
        flow_key = st.selectbox("Flow", list(fr["flows"]), format_func=lambda k: fr["flows"][k]["title"], key="t6_flow")
        fv = fr["flows"][flow_key]
        st.markdown("### %s" % fv["title"])
        st.info("**Routing rule:** %s  \n%s" % (fv["rule"], fv["what"]))
        st.markdown("**Stage-by-stage metrics, whole flow** (%d events, %d positives)" % (fv["overall"]["n_events"], fv["overall"]["n_positive"]))
        st.table(stage_frame(fv["overall"]))
        st.markdown("**Policy comparison, whole flow**")
        st.dataframe(policy_frame(fv["overall"]).style.format("{:.3f}"))
        for ei, ex in enumerate(fv["examples"], 1):
            t = ex["trace"]
            st.markdown("---")
            st.markdown("#### Example %d · %s" % (ei, esc(t["title"])))
            rec = rt.store.row(t["source"]) if rt.store.has(t["source"]) else None
            h1, h2 = st.columns([1, 3])
            with h1:
                if rec is not None and Path(img(rec)).exists():
                    show(img(rec), use_column_width=True)
                st.markdown('<span class="oos">OUT OF STOCK</span> at %s' % t["node"], unsafe_allow_html=True)
            with h2:
                st.markdown(esc("**%s** (`%s`) · %s · list price **$%.2f**" % (t["title"], t["source"], t["leaf"].replace("_", " "), t["price"])))
                rej = {k: v for k, v in t["rejection_counts"].items()}
                st.markdown("**Guardrail rejections:** " + (", ".join("`%s` ×%d" % (k, v) for k, v in rej.items()) or "none"))
            a, b, c_, d_ = st.columns(4)
            a.metric("History N_i", t["N_i"]); b.metric("α = N/(N+τ)", "%.3f" % t["alpha"])
            c_.metric("Pool → eligible", "%d → %d" % (t["pool_size"], t["n_eligible"])); d_.metric("Retrieval latency", "%.1f ms" % t["latency_ms"]["total_ms"])
            st.caption("Stage metrics for this SKU's %d held-out events (%d recovered):" % (ex["metrics"]["n_events"], ex["metrics"]["n_positive"]))
            st.table(stage_frame(ex["metrics"]))
            st.markdown("**Recommended in-stock replacements** (✅ = the SKU this shopper cohort actually recovered the cart with)")
            fin = t["final_top"]
            cols = st.columns(max(1, len(fin)))
            for col, cnd in zip(cols, fin):
                with col:
                    r2 = rt.store.row(cnd["sku_id"]) if rt.store.has(cnd["sku_id"]) else None
                    if r2 is not None and Path(img(r2)).exists():
                        show(img(r2), use_column_width=True)
                    st.markdown('<div class="card-title">#%d %s%s</div>' % (cnd["rank"], cnd["title"], " ✅" if cnd["is_observed_recovery"] else ""),
                                unsafe_allow_html=True)
                    st.markdown(esc("**$%.2f** · %d in stock" % (cnd["price"], cnd["stock_qty"])))
                    st.markdown(chips(cnd["badges"]), unsafe_allow_html=True)
                    st.caption("P(accept) %.3f · hybrid %.2f · graph %.2f" % (cnd["scores"]["p_accept"] or 0, cnd["scores"]["s_hybrid"], cnd["scores"]["s_graph"]))
            if st.button("Explain with Qwen3-VL", key="t6_qwen_%s_%d" % (flow_key, ei)):
                ok, d, ms = api("POST", "/api/v1/substitute", {"sku_id": t["source"], "node": t["node"], "k": 3, "rationale": True})
                st.session_state["t6_r_%s_%d" % (flow_key, ei)] = (ok, d, ms)
            rr = st.session_state.get("t6_r_%s_%d" % (flow_key, ei))
            if rr:
                if rr[0]:
                    for cnd in rr[1]["candidates"]:
                        ra = cnd.get("rationale") or {}
                        st.markdown("%s &nbsp;**#%d** %s" % (tag(ra.get("source", "fallback")), cnd["rank"], esc(ra.get("text", ""))), unsafe_allow_html=True)
                    st.caption("API round-trip %.0f ms" % rr[2])
                else:
                    st.error(str(rr[1])[:200])
            l1, l2 = st.columns(2)
            with l1:
                st.markdown("**Unguarded content-only top-3** (what shoppers would see without guardrails)")
                st.dataframe(pd.DataFrame([{"SKU": c["sku_id"], "Title": c["title"], "cosine": c["cos"], "equivalent?": "yes" if c["equivalent"] else "NO"}
                                           for c in t["unguarded_content_top3"]]).set_index("SKU"))
            with l2:
                st.markdown("**Observed switches (held-out) and the rank each policy gave them**")
                if t["observed_switches"]:
                    short = {"Graph-only": "Graph", "Content-only": "Content", "Hybrid": "Hybrid", "Hybrid+XGBoost": "XGB"}
                    st.table(pd.DataFrame([{"Switched to": o["switched_sku"], "Recov.": o["cart_recovered"],
                                            **{short[k]: v for k, v in o["rank_by_policy"].items()}} for o in t["observed_switches"]]).set_index("Switched to"))
                st.caption("rank 0 = not retrieved by that policy; lower is better.")
