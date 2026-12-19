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
t1, tF, t2, t3, t4 = st.tabs(["🧺 Live Cart & Checkout", "🧭 End-to-End Flows", "🛡️ Rules & Guardrail X-Ray", "🧠 Model & Graph Explorer",
                              "📊 Evaluation & GPU Telemetry"])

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

# ------------------------------------------------------------------------------------------------ Tab: flows
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _funnel_fig(f: dict) -> go.Figure:
    names = [("Retrieved", "retrieved"), ("Ranked", "ranked"), ("Cart dedupe", "after_dedupe"), ("BOPIS parity", "after_bopis"),
             ("Substitutes", "after_substitute"), ("Price cap", "after_price_cap"), ("Carousel", "final")]
    fig = go.Figure(go.Funnel(y=[n for n, _ in names], x=[f.get(k, 0) for _, k in names], textinfo="value"))
    fig.update_layout(height=300, margin=dict(l=5, r=5, t=5, b=5))
    return fig


def _mini(it: dict, mark: bool = False, extra: str = "", size: int | None = None) -> None:
    st.image(it["image_path"], width=size if size else "stretch")
    st.caption(("⭐ " if mark else "") + f"{it['title']} · ${it['price']:.0f}" + extra)


with tF:
    fpath = METRIC_DIR / "flow_results.json"
    if not fpath.exists():
        st.warning("No flow_results.json yet - run `python run_pipeline.py --flows-only`.")
    else:
        FR = json.loads(fpath.read_text(encoding="utf-8"))
        ov, pop = FR["overall"], FR["overall"]["population"]
        st.subheader("End-to-end flows: every stage, with metrics")
        st.caption(f"4 flows x 2 real held-out test baskets (cart = basket prefix, ⭐ = the item the shopper really added next). "
                   f"Population metrics cover {pop['n_carts']:,} test carts · VLM live during generation: {ov['vlm_live']}")
        st.markdown("**Overall scorecard (all test carts, live pipeline)**")
        a = st.columns(6)
        a[0].metric("① Retrieval: target recall@150", _pct(pop["retrieval"]["target_recall@150"]))
        a[1].metric("② Ranker: target in top-10", _pct(pop["ranking"]["target_hit@10"]), f"top-50 {_pct(pop['ranking']['target_hit@50'])}")
        a[2].metric("③ Guardrails: carousel hit@6", _pct(pop["carousel"]["target_hit@6"]), f"{pop['rules']['mean_funnel']['ranked']:.0f} → {pop['rules']['mean_funnel']['final']:.1f} items")
        a[3].metric("④ Expected attach rate", _pct(pop["carousel"]["mean_expected_attach_rate"]))
        a[4].metric("④ Expected AOV / margin lift", f"+${pop['carousel']['mean_expected_aov_lift_usd']:.2f}", f"margin +${pop['carousel']['mean_expected_margin_lift_usd']:.2f}")
        a[5].metric("Latency p50 / p95", f"{pop['carousel']['p50_total_ms']:.0f} / {pop['carousel']['p95_total_ms']:.0f} ms")
        off = pipe.metrics().get("metrics", {}).get("models", {}).get("Full Hybrid + Multi-Objective Ranker")
        if off:
            st.caption(f"Offline benchmark (relevance only, no guardrails): HitRate@10 {off['HitRate@10']:.3f} · NDCG@10 {off['NDCG@10']:.3f} · "
                       f"Complementarity {off['Complementarity_Score']:.3f} · Simulated AOV lift {off['Simulated_AOV_Lift_%']:.2f}%")
        fl_titles = [f["title"] for f in FR["flows"]]
        sel = st.radio("Flow", fl_titles, horizontal=True, key="flow_sel")
        fl = FR["flows"][fl_titles.index(sel)]
        st.info(fl["description"])
        pp = fl["population"]
        st.markdown(f"**Population for this flow: {pp['n_carts']:,} carts**")
        b = st.columns(6)
        b[0].metric("Retrieved recall", _pct(pp["retrieval"]["target_recall@150"]))
        b[1].metric("Ranker top-10", _pct(pp["ranking"]["target_hit@10"]))
        b[2].metric("Target blocked by rules", _pct(pp["rules"]["target_blocked_rate"]))
        b[3].metric("Carousel hit@6", _pct(pp["carousel"]["target_hit@6"]))
        b[4].metric("Bridging items / carousel", f"{pp['carousel']['mean_bridging_in_carousel']:.2f}")
        b[5].metric("Drops / cart", f"{sum(pp['rules']['drops_per_cart'].values()):.1f}")
        pc1, pc2 = st.columns([1, 1])
        pc1.plotly_chart(_funnel_fig(pp["rules"]["mean_funnel"]), width="stretch", key=f"pf{fl['id']}")
        dr = pd.Series(pp["rules"]["drops_per_cart"], name="drops per cart")
        pc2.plotly_chart(px.bar(dr, orientation="v", title="Average guardrail drops per cart", height=300), width="stretch", key=f"pd{fl['id']}")
        ex_tabs = st.tabs([e["label"] for e in fl["examples"]])
        for et, ex in zip(ex_tabs, fl["examples"]):
            with et:
                S = ex["stages"]
                st.markdown(f"_{ex['why']}_  \nMode **{ex['fulfillment_mode']}**" + (f" at **{ex['store_id']}**" if ex["store_id"] else "") +
                            f" · free-shipping threshold ${ex['free_shipping_threshold']:.0f} · cart ${S['carousel']['kpis']['cart_total']:.2f}")
                cc = st.columns(min(len(ex["cart"]) + 1, 6) + 2)
                for c_, it in zip(cc, ex["cart"] + [ex["target"]]):
                    with c_:
                        _mini(it, it is ex["target"], " (held-out target)" if it is ex["target"] else "", size=120)
                g1, g2, g3, g4 = st.columns(4)
                with g1:
                    st.markdown("**① Retrieval**")
                    st.metric("Candidates", S["retrieval"]["n_candidates"], f"{S['retrieval']['multi_source']} multi-source")
                    sc = S["retrieval"]["source_counts"]
                    st.caption(f"PMI/Swing {sc['PMI/Swing']} · SASRec {sc['SASRec']} · Visual {sc['VisualCompat']}")
                    st.caption(f"Target retrieved: **{S['retrieval']['target_in_candidates']}** (RRF rank {S['retrieval']['target_rrf_rank']}) · {S['retrieval']['ms']} ms")
                with g2:
                    st.markdown("**② Ranking**")
                    st.metric("Top-1 attach prob", _pct(S["ranking"]["top1_attach_prob"]), f"top-10 mean {_pct(S['ranking']['mean_top10_attach_prob'])}")
                    gain = S["ranking"]["rank_gain_vs_rrf"]
                    st.caption(f"Target rank: RRF {S['retrieval']['target_rrf_rank']} → ranker **{S['ranking']['target_ranker_rank']}**" + (f" ({gain:+d})" if gain is not None else ""))
                    st.caption(f"{S['ranking']['bridging_in_ranked']} bridging items in top-50 · {S['ranking']['ms']} ms")
                with g3:
                    st.markdown("**③ Guardrails**")
                    st.metric("Dropped", S["rules"]["n_dropped"], f"{S['rules']['funnel']['ranked']} → {S['rules']['funnel']['final']}")
                    st.caption(", ".join(f"{k.replace('_', ' ').title()}: {v}" for k, v in S["rules"]["drops_by_reason"].items()) or "no drops")
                    st.caption(f"Target blocked by: **{S['rules']['target_blocked_by'] or '-'}** · {S['rules']['ms']} ms")
                with g4:
                    st.markdown("**④ Carousel**")
                    k_ = S["carousel"]["kpis"]
                    st.metric("Projected AOV", f"${k_['projected_new_aov']:.2f}", f"+${k_['expected_aov_lift']:.2f}")
                    st.caption(f"Attach {_pct(k_['expected_attach_rate'])} · margin +${k_['expected_margin_lift']:.2f} · {S['carousel']['bridging_in_carousel']} bridging")
                    st.caption(f"Target in carousel: **{S['carousel']['target_in_carousel']}** (pos {S['carousel']['target_position']}) · total {S['carousel']['total_ms']} ms")
                st.plotly_chart(_funnel_fig(S["rules"]["funnel"]), width="stretch", key=f"ef{fl['id']}{ex['label']}")
                if ex["styling"]:
                    st.success(f"✨ **{ex['styling']['headline']}** · harmony {ex['styling']['visual_harmony_score']}/10 · source `{ex['styling']['source']}` · VLM {ex['latency_ms']['vlm_ms']:.0f} ms")
                st.markdown("**Final carousel**")
                rc = st.columns(6)
                for c_, it in zip(rc, ex["recommendations"]):
                    with c_:
                        _mini(it, it["sku_id"] == ex["target"]["sku_id"], f" · {_pct(it['attach_prob'])}" + (" 🚚" if it["bridges_free_shipping"] else ""))
                        for tag in it["retrieval_sources"]:
                            st.caption(f"`{tag}`")
                        if it["vlm_styling_rationale"]:
                            st.caption(f"💬 {it['vlm_styling_rationale']}")
                if ex["audit_log"]:
                    st.markdown("**Guardrail audit (first 15)**")
                    st.dataframe(pd.DataFrame(ex["audit_log"])[["sku_id", "title", "price", "score", "reason_code", "detail"]], hide_index=True, width="stretch")
        st.markdown("**Flow comparison (populations and examples)**")
        rows = []
        for f_ in FR["flows"]:
            p_ = f_["population"]
            rows.append({"flow": f_["title"], "scope": f"population ({p_['n_carts']:,})", "recall@150": p_["retrieval"]["target_recall@150"],
                         "ranker top-10": p_["ranking"]["target_hit@10"], "carousel hit@6": p_["carousel"]["target_hit@6"],
                         "attach rate": p_["carousel"]["mean_expected_attach_rate"], "AOV lift $": p_["carousel"]["mean_expected_aov_lift_usd"],
                         "latency ms": p_["carousel"]["p50_total_ms"]})
            for e_ in f_["examples"]:
                S_ = e_["stages"]
                rows.append({"flow": f_["title"], "scope": e_["label"].split(":")[0], "recall@150": float(S_["retrieval"]["target_in_candidates"]),
                             "ranker top-10": float((S_["ranking"]["target_ranker_rank"] or 99) <= 10), "carousel hit@6": float(S_["carousel"]["target_in_carousel"]),
                             "attach rate": S_["carousel"]["kpis"]["expected_attach_rate"], "AOV lift $": S_["carousel"]["kpis"]["expected_aov_lift"],
                             "latency ms": S_["carousel"]["total_ms"]})
        st.dataframe(pd.DataFrame(rows).style.format({"recall@150": "{:.3f}", "ranker top-10": "{:.3f}", "carousel hit@6": "{:.3f}", "attach rate": "{:.3f}",
                                                      "AOV lift $": "{:.2f}", "latency ms": "{:.1f}"}), hide_index=True, width="stretch")
        if (PLOT_DIR / "flow_metrics.png").exists():
            st.image(str(PLOT_DIR / "flow_metrics.png"))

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
