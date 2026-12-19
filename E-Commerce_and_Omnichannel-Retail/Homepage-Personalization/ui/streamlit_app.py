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
    return {"cfg": cfg, "pm": pm, "eng": Engine(cfg, pm), "lock": threading.Lock()}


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
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Live Simulator", "🔬 Funnel & MMoE Explainability",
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
