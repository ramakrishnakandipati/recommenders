"""Interactive Streamlit workbench for the omnichannel homepage personalization engine."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.engine import Engine  # noqa: E402
from src.flows import run_flows  # noqa: E402
from src.evaluation.metrics import gini_simpson  # noqa: E402
from src.models.mmoe import TASKS  # noqa: E402
from src.ranking.reranker import Objective  # noqa: E402
from src.utils.paths import PathManager, load_config  # noqa: E402

st.set_page_config(page_title="Omnichannel Homepage Personalization", page_icon="🛍️", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.2rem;} .badge{font-size:.72rem;padding:2px 8px;border-radius:10px;background:#e0f2fe;color:#075985}
.badge.store{background:#dcfce7;color:#166534}.badge.new{background:#fef3c7;color:#92400e}
.pname{font-weight:600;font-size:.88rem;line-height:1.1}.pmeta{color:#64748b;font-size:.76rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models, index and catalog...")
def load_engine() -> Dict[str, Any]:
    """Load the engine once per server process (guarded by a lock for GPU buffers)."""
    cfg = load_config()
    pm = PathManager(cfg)
    eng_ = Engine(cfg, pm)
    return {"cfg": cfg, "pm": pm, "eng": eng_, "lock": threading.Lock(), "flows": run_flows(eng_)}


R = load_engine()
cfg, pm, eng = R["cfg"], R["pm"], R["eng"]
presets = {p["name"]: p for p in eng.presets}


def run(user: int, store: int, bopis: bool, session: List[int], obj: Objective, mmr: bool = True,
        purchased: List[int] | None = None) -> Dict[str, Any]:
    """Thread-safe engine call."""
    with R["lock"]:
        return eng.recommend(user, store, bopis, session, obj, mmr, purchased=purchased)


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🛍️ Personalization controls")
pname = st.sidebar.selectbox("User persona", list(presets), key="persona")
P = presets[pname]
if st.session_state.get("_persona") != pname:
    st.session_state._persona = pname
    st.session_state.session = list(P["initial_session"])
    st.session_state.purchased = []
    st.session_state.store = P["store_id"]
    st.session_state.bopis = P["bopis_only"]
store = st.sidebar.slider("Store ID", 0, eng.dims["n_store"] - 1, key="store")
bopis = st.sidebar.checkbox("BOPIS only (in-store pickup today)", key="bopis")
st.sidebar.markdown("**Business objective**")
w_ctr = st.sidebar.slider("CTR weight", 0.0, 3.0, 1.0, 0.1)
w_cvr = st.sidebar.slider("CVR × Margin weight", 0.0, 10.0, 3.0, 0.5)
w_rtn = st.sidebar.slider("Return penalty", 0.0, 5.0, 1.5, 0.1)
mmr_lam = st.sidebar.slider("MMR λ (1 = pure relevance)", 0.0, 1.0, 0.7, 0.05)
explore = st.sidebar.slider("Cold-start exploration", 0.0, 1.0, 0.5, 0.05)
event_type = st.sidebar.radio("Click action", ["Click / view", "Add to cart", "Purchase"])
obj = eng.objective.update(dict(w_ctr=w_ctr, w_cvr=w_cvr, w_rtn=w_rtn, mmr_lambda=mmr_lam, explore=explore))
st.sidebar.caption(f"Persona: {P['segment']} · user #{P['user_id']} · retrieval backend: {eng.index.backend}")


def on_click(item_id: int) -> None:
    """Append a live event to the session; purchases also feed suppression."""
    st.session_state.session = (st.session_state.session + [item_id])[-eng.dims["K"]:]
    if event_type == "Purchase":
        st.session_state.purchased = st.session_state.purchased + [item_id]


def reset_session() -> None:
    st.session_state.session = list(P["initial_session"])
    st.session_state.purchased = []


out = run(P["user_id"], store, bopis, st.session_state.session, obj, True, st.session_state.purchased)
st.session_state.last = out

st.title("Omnichannel Homepage Personalization")
st.caption("Two-Tower GPU retrieval → omnichannel hard filters → MMoE multi-task scoring → MMR carousel assembly")
tab1, tabF, tab2, tab3, tab4 = st.tabs(["🏠 Live Simulator", "🧭 End-to-End Flows", "🔬 Funnel & MMoE Explainability",
                                        "🧪 Cold-Start & Filter-Bubble Lab", "📊 Evaluation Gallery"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    c1, c2 = st.columns([5, 1])
    with c1:
        names = [eng.item_info(i)["name"] for i in st.session_state.session]
        st.markdown("**Live session** (oldest → newest): " + (" → ".join(f"`{n}`" for n in names) if names else "_empty - anonymous visitor_"))
    c2.button("Reset session", on_click=reset_session, width="stretch")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("End-to-end latency", f"{out['latency_ms']['total']:.1f} ms")
    m2.metric("Candidates retrieved", out["funnel"]["retrieved"])
    m3.metric("Passed omnichannel filters", out["funnel"]["after_purchase_suppression"])
    m4.metric("Items displayed", out["funnel"]["displayed"])
    for car in out["carousels"]:
        st.subheader(car["title"])
        items = car["items"]
        for row in range(0, len(items), 5):
            cols = st.columns(5)
            for col, it in zip(cols, items[row:row + 5]):
                with col.container(border=True):
                    tags = f'<span class="badge {"store" if it["store_pickup"] else ""}">{it["badge"]}</span>'
                    if it["is_new_arrival"]:
                        tags += ' <span class="badge new">New</span>'
                    st.markdown(f'<div class="pname">{it["name"]}</div><div class="pmeta">${it["price"]:.2f}'
                                f' · {it["discount"]:.0%} off · pCTR {it["probs"]["pCTR"]:.2f}</div>{tags}',
                                unsafe_allow_html=True)
                    st.button(event_type.split(" /")[0], key=f"{car['id']}-{it['item_id']}",
                              on_click=on_click, args=(it["item_id"],), width="stretch")

# ----------------------------------------------------------------------------- end-to-end flows
PIPELINE_DOT = """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eff6ff", color="#2563eb", fontsize=11];
 U [label="User + live session\\n+ context"]; S1 [label="1. Two-Tower\\nGPU retrieval (Top-500)"]; S2 [label="2. Hard omnichannel rules\\ninventory | BOPIS | geo | purchases"];
 S3 [label="3. MMoE scoring\\npCTR pATC pCVR pReturn pRetention"]; S4 [label="4. Business score + MMR\\n+ Thompson, 4 carousels"]; H [label="Homepage", fillcolor="#dcfce7", color="#16a34a"];
 U -> S1 -> S2 -> S3 -> S4 -> H; }"""


def pct(x: float) -> str:
    return f"{x:.0%}"


def render_step(key: str, step: Dict[str, Any], prev: Dict[str, Any] | None, target: str | None) -> None:
    """Stage-by-stage metrics for one request of a flow."""
    t = step["trace"]
    ret, rl, mm, asm = t["retrieval"], t["rules"], t["mmoe"], t["assembly"]
    st.markdown(f"**Session ({len(step['session_items'])} items):** " + (" → ".join(f"`{n}`" for n in step["session_items"]) or "_none_")
                + (" · **BOPIS only**" if step["bopis_only"] else ""))
    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.markdown("**① Retrieval (Two-Tower + ANN)**")
        st.metric("Unique candidates", ret["unique_candidates"])
        st.caption(f"ANN {ret['ann_candidates']} + cold-start probe {ret['cold_start_probe_added']} + session {ret['session_items_injected']}")
        st.metric("Top-10 mean cosine", f"{ret['top10_mean_cosine']:.3f}")
        st.caption("ANN top categories: " + ", ".join(f"{c['category']} {pct(c['share'])}" for c in ret["top_categories"]))
    with c2.container(border=True):
        st.markdown("**② Omnichannel rules**")
        st.metric("Pass rate", pct(rl["pass_rate"]), None if prev is None else f"{rl['pass_rate'] - prev['trace']['rules']['pass_rate']:+.0%}")
        st.caption(f"dropped: inventory {rl['dropped_inventory']} · geo-fence {rl['dropped_geo_fence']} · recent purchase {rl['dropped_purchase_suppression']}")
        st.plotly_chart(go.Figure(go.Funnel(y=["retrieved", "inventory", "geo", "final"], x=[rl["retrieved"], rl["after_inventory"],
                        rl["after_geo_fence"], rl["after_purchase_suppression"]], textinfo="value")).update_layout(
            height=150, margin=dict(l=0, r=0, t=0, b=0)), width="stretch", key=f"{key}-funnel")
    with c3.container(border=True):
        st.markdown("**③ MMoE scoring**")
        st.plotly_chart(px.bar(x=TASKS, y=[mm["mean_probs"][k] for k in TASKS], labels={"x": "", "y": "mean prob"}).update_layout(
            height=170, margin=dict(l=0, r=0, t=0, b=0)), width="stretch", key=f"{key}-probs")
        st.caption(f"business score mean {mm['score_mean']:.3f} · max {mm['score_max']:.3f}")
    with c4.container(border=True):
        st.markdown("**④ Re-rank & assembly**")
        d = None if prev is None else asm["page_gini_simpson"] - prev["trace"]["assembly"]["page_gini_simpson"]
        st.metric("Page diversity (Gini-Simpson)", f"{asm['page_gini_simpson']:.2f}", None if d is None else f"{d:+.2f}")
        st.metric("New arrivals shown", asm["new_arrivals"], None if prev is None else asm["new_arrivals"] - prev["trace"]["assembly"]["new_arrivals"])
        st.caption(f"{asm['displayed']} items · {asm['duplicates']} duplicates across carousels")
    if target:
        a, b = st.columns(2)
        a.metric(f"'{target}' share of full page", pct(step["target_category_share_page"]),
                 None if prev is None else f"{step['target_category_share_page'] - prev['target_category_share_page']:+.0%}")
        b.metric(f"'{target}' share of Continue carousel", pct(step["target_category_share_continue"]),
                 None if prev is None else f"{step['target_category_share_continue'] - prev['target_category_share_continue']:+.0%}")
    pc = pd.DataFrame([{"carousel": c["title"], "items": v["n_items"], "categories": v["n_categories"], "Gini-Simpson": round(v["gini_simpson"], 2),
                        "new arrivals": v["new_arrivals"], "store pickup": pct(v["store_pickup_share"]), "mean pCTR": round(v["mean_pCTR"], 3),
                        "exp. margin $": round(v["expected_net_margin"], 1),
                        "first 3 items": " | ".join(i["name"] for i in next(x for x in step["carousels"] if x["id"] == cid)["items"][:3])}
                       for (cid, v), c in zip(asm["per_carousel"].items(), step["carousels"])])
    st.dataframe(pc, width="stretch", hide_index=True)
    lat = step["latency_ms"]
    st.caption("Latency (ms): " + " · ".join(f"{k} {v:.1f}" for k, v in lat.items()))


with tabF:
    st.subheader("End-to-end flows: every stage, with metrics")
    sj = pm.root / "metrics" / "offline_eval_summary.json"
    S = json.loads(sj.read_text()) if sj.exists() else None
    if S:
        st.markdown("**Overall system metrics (offline test split)**")
        o = st.columns(8)
        o[0].metric("Recall@50", f"{S['retrieval']['recall@50']:.3f}")
        o[1].metric("Recall@500", f"{S['retrieval']['recall@500']:.3f}")
        o[2].metric("Cold Recall@500", f"{S['retrieval']['cold_start_recall@500']:.3f}")
        o[3].metric("AUC pCTR", f"{S['task_auc']['pCTR']:.3f}")
        o[4].metric("AUC pCVR", f"{S['task_auc']['pCVR']:.3f}")
        o[5].metric("NDCG@10", f"{S['ndcg@10']:.3f}")
        o[6].metric("Catalog coverage", pct(S["homepage"]["catalog_coverage"]))
        o[7].metric("p99 latency", f"{S['latency_ms']['p99']:.1f} ms")
    st.graphviz_chart(PIPELINE_DOT)
    flows = R["flows"]["flows"]
    fl = flows[[f["title"] for f in flows].index(st.radio("Flow", [f["title"] for f in flows], horizontal=True, key="flow_sel"))]
    st.info(fl["description"])
    ag = fl["aggregate"]
    a = st.columns(6)
    a[0].metric("Flow mean latency", f"{ag['latency_ms']:.1f} ms")
    a[1].metric("Rule pass rate", pct(ag["pass_rate"]))
    a[2].metric("Page diversity", f"{ag['page_gini_simpson']:.2f}", f"{ag['page_gini_simpson'] - S['homepage']['gini_diversity']:+.2f} vs offline Top-Picks" if S else None)
    a[3].metric("Mean pCTR shown", f"{ag['mean_pCTR']:.2f}")
    a[4].metric("Exp. page margin", f"${ag['expected_net_margin']:.0f}")
    a[5].metric("Duplicates", int(ag["duplicates"]))
    rows = []
    for ex in fl["examples"]:
        for k, s_ in enumerate(ex["steps"], 1):
            t_ = s_["trace"]
            rows.append({"example": ex["title"].split(":")[0], "step": f"{k}. {s_['label']}", "retrieved": t_["rules"]["retrieved"],
                         "after rules": t_["rules"]["after_purchase_suppression"], "pass rate": pct(t_["rules"]["pass_rate"]),
                         "displayed": t_["assembly"]["displayed"], "diversity": round(t_["assembly"]["page_gini_simpson"], 2),
                         "new arrivals": t_["assembly"]["new_arrivals"], "mean pCTR": round(np.mean([v["mean_pCTR"] for v in t_["assembly"]["per_carousel"].values()]), 3),
                         "exp. margin $": round(sum(v["expected_net_margin"] for v in t_["assembly"]["per_carousel"].values()), 1),
                         "latency ms": round(s_["latency_ms"]["total"], 1)})
    st.markdown("**Flow comparison (all examples and steps)**")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    ex_tabs = st.tabs([ex["title"] for ex in fl["examples"]])
    for ei, (et, ex) in enumerate(zip(ex_tabs, fl["examples"])):
        with et:
            st.caption(f"user #{ex['user_id']} · {ex.get('segment', '')} store #{ex['store_id']}")
            prev = None
            for si, step in enumerate(ex["steps"]):
                with st.expander(f"Step {si + 1}: {step['label']}", expanded=True):
                    render_step(f"{fl['id']}-{ei}-{si}", step, prev, ex.get("target_category"))
                prev = step


# ----------------------------------------------------------------------------- tab 2
with tab2:
    a, b = st.columns(2)
    f = out["funnel"]
    stages = ["Retrieved (Two-Tower ANN + cold-start + session)", "After inventory", "After geo-fence",
              "After purchase suppression", "Displayed on homepage"]
    vals = [f["retrieved"], f["after_inventory"], f["after_geo_fence"], f["after_purchase_suppression"], f["displayed"]]
    a.plotly_chart(go.Figure(go.Funnel(y=stages, x=vals, textinfo="value+percent initial")).update_layout(
        title="Candidate funnel", height=380, margin=dict(l=10, r=10, t=50, b=10)), width="stretch")
    lat = {k: v for k, v in out["latency_ms"].items() if k != "total"}
    b.plotly_chart(px.bar(x=list(lat.values()), y=list(lat), orientation="h", labels={"x": "ms", "y": ""},
                          title=f"Stage latency (total {out['latency_ms']['total']:.1f} ms)").update_layout(
        height=380, margin=dict(l=10, r=10, t=50, b=10)), width="stretch")
    rows = [dict(carousel=c["title"], item=i["name"], category=i["category"], price=i["price"], score=i["score"],
                 badge=i["badge"], **i["probs"]) for c in out["carousels"] for i in c["items"]]
    df = pd.DataFrame(rows)
    st.markdown("**Per-item multi-task probabilities**")
    st.dataframe(df.style.format({"price": "${:.2f}", "score": "{:.3f}", **{t: "{:.3f}" for t in TASKS}})
                 .background_gradient(subset=TASKS, cmap="Blues"), width="stretch", height=360)
    pick = st.selectbox("Probability breakdown for item", df["item"].tolist())
    r = df[df["item"] == pick].iloc[0]
    st.plotly_chart(px.bar(x=TASKS, y=[r[t] for t in TASKS], labels={"x": "task", "y": "probability"},
                           title=pick, color=TASKS).update_layout(height=300, showlegend=False),
                    width="stretch")
    g = np.array([out["expert_gates"][t] for t in TASKS])
    st.plotly_chart(px.imshow(g, x=[f"Expert {i}" for i in range(g.shape[1])], y=TASKS, text_auto=".2f",
                              color_continuous_scale="Viridis", aspect="auto",
                              title="MMoE gate activation for this request (mean over scored candidates)")
                    .update_layout(height=340), width="stretch")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    st.markdown("Compare **pure similarity / relevance** ranking against **MMR diversity re-ranking** for the "
                "*Top Picks* carousel, and see how Thompson Sampling surfaces zero-interaction new arrivals.")
    pure = run(P["user_id"], store, bopis, st.session_state.session, obj, False, st.session_state.purchased)
    div = out

    def top(o: Dict[str, Any]) -> List[Dict[str, Any]]:
        return next(c for c in o["carousels"] if c["id"] == "top_picks")["items"]

    cA, cB = st.columns(2)
    for col, o, title in ((cA, pure, "Pure relevance (λ = 1)"), (cB, div, f"MMR re-ranked (λ = {mmr_lam})")):
        items = top(o)
        gs = gini_simpson([i["category_id"] for i in items])
        col.subheader(title)
        col.metric("Category diversity (Gini-Simpson)", f"{gs:.2f}", help="1 - Σ p_c²; higher = less filter bubble")
        col.caption(f"{len({i['category'] for i in items})} distinct categories in top {len(items)}")
        col.dataframe(pd.DataFrame([dict(item=i["name"], category=i["category"], score=round(i["score"], 3))
                                    for i in items]), width="stretch", hide_index=True)
        cat_counts = pd.Series([i["category"] for i in items]).value_counts()
        col.plotly_chart(px.bar(cat_counts, labels={"value": "items", "index": "category"}).update_layout(
            height=240, showlegend=False, margin=dict(t=10)), width="stretch", key=f"cat_{title}")
    st.divider()
    st.subheader("Cold-start new-arrival surfacing (Thompson Sampling)")
    cold_cmp = {}
    for label, ex in (("No exploration (0.0)", 0.0), (f"Selected exploration ({explore})", explore), ("High exploration (1.0)", 1.0)):
        o = run(P["user_id"], store, bopis, st.session_state.session, obj.update({"explore": ex}), True, st.session_state.purchased)
        disc = next(c for c in o["carousels"] if c["id"] == "discovery")["items"]
        cold_cmp[label] = [i for i in disc if i["is_new_arrival"]]
    cols = st.columns(3)
    for col, (label, items) in zip(cols, cold_cmp.items()):
        col.metric(label, f"{len(items)} new arrivals")
        col.dataframe(pd.DataFrame([dict(item=i["name"], pCTR=round(i["probs"]["pCTR"], 3)) for i in items]),
                      width="stretch", hide_index=True)
    st.caption("Cold-start SKUs have zero training interactions; they are retrieved through multimodal content "
               "embeddings and explored via Beta-posterior sampling whose width grows with the exploration setting.")

# ----------------------------------------------------------------------------- tab 4
with tab4:
    st.markdown("Artifacts generated by `scripts/run_pipeline.py` and stored in `outputs/`.")
    mdir = pm.root / "metrics"
    summ = mdir / "offline_eval_summary.json"
    if summ.exists():
        s = json.loads(summ.read_text())
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Recall@50", f"{s['retrieval']['recall@50']:.3f}")
        k2.metric("Recall@500", f"{s['retrieval']['recall@500']:.3f}")
        k3.metric("Cold-start Recall@200", f"{s['retrieval']['cold_start_recall@200']:.3f}")
        k4.metric("NDCG@10", f"{s['ndcg@10']:.3f}")
        k5.metric("p99 latency", f"{s['latency_ms']['p99']:.1f} ms")
        with st.expander("offline_eval_summary.json", expanded=False):
            st.json(s)
    for name in ("task_metrics.csv", "two_tower_history.csv", "mmoe_history.csv", "mmr_sweep.csv", "expert_gate_matrix.csv"):
        p = mdir / name
        if p.exists():
            with st.expander(name):
                st.dataframe(pd.read_csv(p), width="stretch")
    lb = mdir / "latency_benchmarks.json"
    if lb.exists():
        with st.expander("latency_benchmarks.json"):
            st.json(json.loads(lb.read_text()))
    st.subheader("Training & evaluation plots")
    for p in sorted((pm.root / "plots").glob("*.png")):
        st.image(str(p), caption=p.name, width="stretch")
    st.subheader("Feature & embedding visualizations")
    for p in sorted((pm.root / "feature_visualizations").glob("*.png")):
        st.image(str(p), caption=p.name, width="stretch")
