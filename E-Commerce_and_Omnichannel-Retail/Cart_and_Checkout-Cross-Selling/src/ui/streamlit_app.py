"""Omnichannel Cart Cross-Sell Workbench (4 tabs). Run: ``streamlit run src/ui/streamlit_app.py``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.engine.pipeline import CartCrossSellPipeline, artifacts_ready, build_scenarios
from src.utils.device import gpu_telemetry
from src.utils.paths import METRIC_DIR, MODEL_DIR, PLOT_DIR, load_env

load_env()
st.set_page_config(page_title="Omnichannel Cart Cross-Sell", page_icon="🛒", layout="wide")

st.markdown("""<style>
.card{border:1px solid #e3e6ea;border-radius:10px;padding:8px;background:#fff;height:100%}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;margin:1px 2px;color:#fff}
.b-ship{background:#0a7d3b}.b-src{background:#4a5568}.b-warn{background:#b45309}
.small{font-size:12px;color:#444}
</style>""", unsafe_allow_html=True)

if not artifacts_ready():
    st.error("Model artifacts not found. Run `python run_pipeline.py` first.")
    st.stop()


@st.cache_resource(show_spinner="Loading models onto the GPU...")
def load_pipe() -> CartCrossSellPipeline:
    return CartCrossSellPipeline()


@st.cache_data(show_spinner=False)
def l2_cooccurrence() -> pd.DataFrame:
    p = load_pipe()
    names = p.cat.l2_names
    m = np.zeros((len(names), len(names)))
    for b in p.corpus.split_baskets("retrieval"):
        s = sorted({int(p.cat.l2[i]) for i in b})
        for a in s:
            for c in s:
                if a != c:
                    m[a, c] += 1
    return pd.DataFrame(m, index=names, columns=names)


@st.cache_data(show_spinner=False)
def projections() -> pd.DataFrame:
    p = load_pipe()
    rows = []
    for name, emb in (("Visual compatibility (anchor head)", p.retriever.visual.emb_a), ("SASRec item embeddings", p.retriever.sas_emb)):
        x = emb - emb.mean(0)
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        z = x @ vt[:2].T
        rows.append(pd.DataFrame({"x": z[:, 0], "y": z[:, 1], "space": name, "sku": p.cat.df["sku_id"], "title": p.cat.df["title"],
                                  "category_l1": p.cat.df["category_l1"], "style": p.cat.df["style_tag"]}))
    return pd.concat(rows)


pipe = load_pipe()
cat_df = pipe.cat.df
scenarios = build_scenarios(cat_df)
title_of = dict(zip(cat_df["sku_id"], cat_df["title"]))
price_of = dict(zip(cat_df["sku_id"], cat_df["price"]))
img_of = dict(zip(cat_df["sku_id"], cat_df["image_path"]))

if "cart" not in st.session_state:
    st.session_state.update(cart=list(scenarios[0]["cart_skus"]), mode="SHIP_TO_HOME", store="STORE_101", thr=75.0)

st.title("🛒 Omnichannel Cart Cross-Sell Workbench")
st.caption("Complete the Look / Frequently Bought Together · BOPIS parity · free-shipping bridging · substitute suppression · price anchoring")
t1, t2, t3, t4 = st.tabs(["🧺 Live Cart & Checkout", "🛡️ Rules & Guardrail X-Ray", "🧠 Model & Graph Explorer", "📊 Evaluation & GPU Telemetry"])

# ------------------------------------------------------------------------------------------------ Tab 1
with t1:
    st.subheader("One-click scenarios")
    cols = st.columns(len(scenarios))
    for c, sc in zip(cols, scenarios):
        if c.button(sc["name"], width="stretch"):
            st.session_state.update(cart=list(sc["cart_skus"]), mode=sc["mode"], thr=sc["threshold"])
            if sc["store"]:
                st.session_state["store"] = sc["store"]
            st.rerun()
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Cart builder**")
        l3 = st.selectbox("Category", ["(any)"] + sorted(cat_df["category_l3"].unique()))
        pool = cat_df if l3 == "(any)" else cat_df[cat_df["category_l3"] == l3]
        pick = st.selectbox("Add item", pool["sku_id"].tolist()[:300], format_func=lambda s: f"{title_of[s]} - ${price_of[s]:.0f}")
        if st.button("➕ Add to cart") and pick not in st.session_state.cart:
            st.session_state.cart.append(pick); st.rerun()
        for s in list(st.session_state.cart):
            a, b = st.columns([4, 1])
            a.image(img_of[s], width=56); a.caption(f"{title_of[s]} · ${price_of[s]:.2f}")
            if b.button("✖", key=f"rm{s}"):
                st.session_state.cart.remove(s); st.rerun()
        st.divider()
        st.radio("Fulfillment", ["SHIP_TO_HOME", "BOPIS"], key="mode", horizontal=True)
        if st.session_state.mode == "BOPIS":
            st.selectbox("Pickup store", pipe.stores, key="store")
        st.slider("Free-shipping threshold ($)", 25.0, 300.0, key="thr", step=5.0)
        k = st.slider("Carousel size (top-K)", 3, 12, 6)
        vlm_on = st.toggle("🤖 AI Stylist (qwen3-vl-30b-a3b-instruct)", value=False)
        v = pipe.stylist.status()
        st.caption(f"VLM server: {'🟢 reachable' if v['reachable'] else '🔴 offline → template fallback'} · {v['base_url']}")
    with right:
        if not st.session_state.cart:
            st.info("Add at least one item to the cart.")
        else:
            res = pipe.recommend(st.session_state.cart, st.session_state.mode, st.session_state.store if st.session_state.mode == "BOPIS" else None,
                                 st.session_state.thr, k, vlm_on)
            kp, lat = res["kpis"], res["latency_ms"]
            m = st.columns(5)
            m[0].metric("Cart total", f"${kp['cart_total']:.2f}", f"${kp['distance_to_free_shipping']:.2f} to free shipping" if kp["distance_to_free_shipping"] else "free shipping ✔")
            m[1].metric("Projected AOV", f"${kp['projected_new_aov']:.2f}", f"+${kp['expected_aov_lift']:.2f}")
            m[2].metric("Expected attach rate", f"{100 * kp['expected_attach_rate']:.1f}%")
            m[3].metric("Margin lift", f"+${kp['expected_margin_lift']:.2f}")
            m[4].metric("Inference latency", f"{lat['total_ms']:.0f} ms", f"VLM {lat['vlm_ms']:.0f} ms" if vlm_on else "VLM off")
            if res["styling"]:
                st.success(f"✨ **{res['styling']['headline']}** · visual harmony {res['styling']['visual_harmony_score']}/10 · source: `{res['styling']['source']}`")
            st.caption(f"retrieval {lat['retrieval_ms']} ms · ranking {lat['ranking_ms']} ms · rules {lat['rules_ms']} ms · vlm {lat['vlm_ms']} ms")
            recs = res["recommendations"]
            for row in range(0, len(recs), 3):
                cc = st.columns(3)
                for c, it in zip(cc, recs[row:row + 3]):
                    with c:
                        st.markdown('<div class="card">', unsafe_allow_html=True)
                        st.image(it["image_path"], width="stretch")
                        st.markdown(f"**{it['title']}**  \n${it['price']:.2f} · attach **{100 * it['attach_prob']:.1f}%**")
                        tags = "".join(f'<span class="badge b-src">{s}</span>' for s in it["retrieval_sources"])
                        if it["bridges_free_shipping"]:
                            tags = '<span class="badge b-ship">🚚 Bridges Free Shipping!</span>' + tags
                        if it["store_stock"] is not None:
                            tags += f'<span class="badge b-warn">{it["store_stock"]} in store</span>'
                        st.markdown(tags, unsafe_allow_html=True)
                        st.markdown(f'<div class="small">+${it["expected_aov_lift"]:.2f} AOV · +${it["expected_margin_lift"]:.2f} margin</div>', unsafe_allow_html=True)
                        if it["vlm_styling_rationale"]:
                            st.markdown(f"💬 _{it['vlm_styling_rationale']}_")
                        st.markdown("</div>", unsafe_allow_html=True)
            if not recs:
                st.warning("No recommendations survived the guardrails.")

# ------------------------------------------------------------------------------------------------ Tab 2
with t2:
    st.subheader("Candidate funnel & guardrail audit")
    if not st.session_state.cart:
        st.info("Build a cart in Tab 1 first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        ratio = c1.slider("Price-anchor cap (× cart total)", 0.05, 2.0, 0.45, 0.05)
        per_l2 = c2.slider("Max items per category_l2", 1, 6, 2)
        sub = c3.toggle("Substitute suppression", True)
        cap_on = c4.toggle("Price cap enabled", True)
        bopis_on = st.toggle("Enforce BOPIS stock parity", True)
        res = pipe.recommend(st.session_state.cart, st.session_state.mode, st.session_state.store if st.session_state.mode == "BOPIS" else None,
                             st.session_state.thr, 6, False, {"max_price_ratio": ratio, "max_per_l2": per_l2, "substitute_suppression": sub,
                                                                 "price_cap_enabled": cap_on, "enforce_bopis_stock": bopis_on}, debug=True)
        f = res["funnel"]
        stages = [("Retrieved", f["retrieved"]), ("Ranked", f["ranked"]), ("After cart dedupe", f["after_dedupe"]), ("After BOPIS parity", f["after_bopis"]),
                  ("After substitute rule", f["after_substitute"]), ("After price cap", f["after_price_cap"]), ("Final carousel", f["final"])]
        fig = go.Figure(go.Funnel(y=[s for s, _ in stages], x=[v for _, v in stages], textinfo="value+percent initial"))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        a = pd.DataFrame(res["audit_log"])
        if a.empty:
            st.success("No candidates were blocked under these settings.")
        else:
            by = a.groupby("reason_code").size().reset_index(name="blocked")
            cA, cB = st.columns([1, 2])
            cA.dataframe(by, hide_index=True, width="stretch")
            cB.markdown("**High-scoring candidates that were blocked**")
            cB.dataframe(a.sort_values("score", ascending=False)[["sku_id", "title", "price", "score", "reason_code", "detail"]].head(40),
                         hide_index=True, width="stretch")
        st.markdown("**Surviving carousel**")
        st.dataframe(pd.DataFrame(res["recommendations"])[["sku_id", "title", "price", "attach_prob", "bridges_free_shipping", "store_stock"]],
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------------------ Tab 3
with t3:
    st.subheader("Compare retrievers for an anchor SKU")
    anchor = st.selectbox("Anchor SKU", cat_df["sku_id"].tolist(), index=int(cat_df.index[cat_df["category_l3"] == "Blazer"][0]),
                          format_func=lambda s: f"{s} · {title_of[s]}")
    nb = pipe.neighbors(anchor, 6)
    st.image(img_of[anchor], width=110, caption=f"{title_of[anchor]} · ${price_of[anchor]:.0f}")
    cols = st.columns(4)
    for c, (name, lst) in zip(cols, nb.items()):
        with c:
            st.markdown(f"**{name}**")
            for r in lst:
                a1, a2 = st.columns([1, 2])
                a1.image(r["image_path"], width=60)
                a2.caption(f"{r['title']}  \n{r['category_l3']} · {r['score']:.3f}")
    st.divider()
    g1, g2 = st.columns(2)
    hm = l2_cooccurrence()
    g1.plotly_chart(px.imshow(np.log1p(hm), x=hm.columns, y=hm.index, color_continuous_scale="Viridis", title="category_l2 co-occurrence (log1p baskets)", height=520), width="stretch")
    pr = projections()
    space = g2.radio("Embedding space", pr["space"].unique().tolist(), horizontal=True)
    sel = pr[pr["space"] == space]
    g2.plotly_chart(px.scatter(sel, x="x", y="y", color="category_l1", hover_data=["sku", "title", "style"], title=f"PCA projection - {space}", height=480), width="stretch")

# ------------------------------------------------------------------------------------------------ Tab 4
with t4:
    mj = pipe.metrics()
    if not mj:
        st.warning("No eval_metrics.json yet - run the pipeline.")
    else:
        st.subheader("Offline benchmark (time-held-out test carts)")
        df = pd.DataFrame(mj["metrics"]["models"]).T
        st.dataframe(df.style.format("{:.3f}").highlight_max(axis=0, color="#d6f5d6"), width="stretch")
        st.caption(f"{mj['metrics']['n_test_carts']} test carts · candidate recall@150 = {mj['metrics']['candidate_recall@150']:.3f} · visual backbone: {mj['visual_backbone']}")
        c1, c2 = st.columns(2)
        sh = json.loads((MODEL_DIR / "sasrec_history.json").read_text())
        vh = json.loads((MODEL_DIR / "visual_history.json").read_text())
        f1 = go.Figure(); f1.add_scatter(y=sh["loss"], name="SASRec loss"); f1.add_scatter(y=sh["val_hr10"], name="SASRec val HR@10", yaxis="y2")
        f1.update_layout(title="SASRec training", yaxis2=dict(overlaying="y", side="right"), height=340)
        c1.plotly_chart(f1, width="stretch")
        c2.plotly_chart(px.line(y=vh["loss"], title="Visual compat InfoNCE loss", height=340), width="stretch")
        fi = pd.Series(mj["feature_importance"]).sort_values()
        c3, c4 = st.columns(2)
        c3.plotly_chart(px.bar(fi, orientation="h", title="XGBoost feature importance", height=420), width="stretch")
        if (PLOT_DIR / "calibration.png").exists():
            c4.image(str(PLOT_DIR / "calibration.png"), caption="Calibration (raw vs isotonic)")
    st.subheader("Live GPU telemetry")
    if st.button("🔄 Refresh"):
        pass
    g = gpu_telemetry()
    if g.get("cuda_available"):
        q = st.columns(4)
        q[0].metric("GPU", g["device_name"])
        q[1].metric("Utilisation", f"{g.get('util_pct', 0):.0f}%")
        q[2].metric("VRAM used", f"{g.get('mem_used_mb', 0) / 1024:.1f} / {g.get('mem_total_mb', 0) / 1024:.1f} GB")
        q[3].metric("Torch allocated", f"{g.get('torch_allocated_mb', 0):.0f} MB")
    else:
        st.info("CUDA not available - running on CPU.")
