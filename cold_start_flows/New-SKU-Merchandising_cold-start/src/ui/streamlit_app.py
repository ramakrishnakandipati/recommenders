"""5-tab Streamlit workbench. Talks to the live Flask API and reads outputs/ artifacts."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from config import settings

API = os.environ.get("API_URL", f"http://{settings.API_HOST}:{settings.API_PORT}")
STYLES = settings.STYLES

st.set_page_config(page_title="New SKU Merchandising", page_icon="🛍️", layout="wide")
st.markdown("""
<style>
.badge-new{background:#d62728;color:#fff;border-radius:4px;padding:2px 8px;font-size:11px;font-weight:700;letter-spacing:.4px}
.badge-warm{background:#e8e8ec;color:#444;border-radius:4px;padding:2px 8px;font-size:11px;font-weight:600}
.card-title{font-weight:600;font-size:14px;margin:4px 0 0 0}
.small{font-size:12px;color:#555}
.pill{display:inline-block;background:#eef2ff;color:#3340a5;border-radius:10px;padding:1px 8px;margin:1px;font-size:11px}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- helpers
def api(method: str, path: str, timeout: float = 120, **kw) -> Optional[Dict[str, Any]]:
    try:
        r = requests.request(method, API + path, timeout=timeout, **kw)
        data = r.json()
        if r.status_code >= 400:
            st.error(f"API {r.status_code}: {data.get('error')} {data.get('details', '')}")
            return None
        return data
    except Exception as e:
        st.error(f"API unreachable at {API}: {e}")
        return None


def img_path(rel: str) -> Image.Image:
    """Product image as a PIL object (Streamlit 1.12 renders path strings unreliably)."""
    return Image.open(settings.DATA_DIR / rel).convert("RGB")


def b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def rerun() -> None:
    (getattr(st, "rerun", None) or st.experimental_rerun)()


@st.cache(ttl=30, show_spinner=False, allow_output_mutation=True)
def get_users() -> List[Dict[str, Any]]:
    try:
        return requests.get(f"{API}/api/v1/users?limit=300", timeout=10).json()
    except Exception:
        return []


health = None
try:
    health = requests.get(f"{API}/health", timeout=15).json()
except Exception:
    pass

with st.sidebar:
    st.title("🛍️ New SKU Merchandising")
    st.caption("Zero-click cold-start discovery")
    if health:
        st.success("API online")
        st.write(f"**GPU:** {health['gpu']['device']}")
        st.write(f"**Index:** {health['indices']['backend']}")
        st.write(f"**VLM:** {health['vlm']['mode']}")
        st.caption(health["vlm"]["model"])
    else:
        st.error(f"API offline ({API}). Start it with `python src/api/app.py`.")
    st.caption("Models: OpenCLIP ViT-B-32 + BGE-small -> Two-Tower -> MMoE -> UCB")

tabs = st.tabs(["1 · Live Feed & Explore-Exploit", "2 · SKU Onboarding Studio", "3 · Discovery Simulator",
                "4 · Visualizations & Metrics", "5 · Architecture, Logs & API",
                "6 · End-to-End Flows"])

# =========================================================================== TAB 1
with tabs[0]:
    st.subheader("Live merchandising feed")
    users = get_users()
    persona_opts = ["Cold anonymous user (no history)"] + [f"Anonymous · {s}" for s in STYLES] + \
                   [f"User #{u['user_id']} · {u['dominant_style']}" for u in users[:60]]
    c1, c2 = st.columns([2, 3])
    with c1:
        persona = st.selectbox("Shopper persona", persona_opts, key="persona")
        k = st.slider("Slate size", 4, 20, 10, key="k")
        alpha = st.slider("UCB exploration weight α", 0.0, 1.0, 0.05, 0.01, key="alpha")
        cold_slots = st.slider("Cold-start slot quota", 0, 10, 3, key="cold_slots")
    with c2:
        mmr = st.slider("MMR diversity λ (1 = pure relevance)", 0.0, 1.0, 0.7, 0.05, key="mmr")
        min_stock = st.slider("Minimum stock guardrail", 0, 50, 3, key="min_stock")
        margin_floor = st.slider("Margin floor", 0.0, 0.6, 0.30, 0.01, key="margin_floor")
    payload: Dict[str, Any] = {"k": k, "alpha": alpha, "cold_slots": cold_slots, "mmr_lambda": mmr,
                               "min_stock": min_stock, "margin_floor": margin_floor}
    if persona.startswith("User #"):
        payload["user_id"] = int(persona.split("#")[1].split(" ")[0])
    elif persona.startswith("Anonymous ·"):
        payload["style"] = persona.split("· ")[1]
    res = api("POST", "/api/v1/recommend", json=payload)
    if res:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cold-start SKUs in slate", res["cold_in_slate"])
        m2.metric("Total impressions (T)", f"{res['total_impressions']:,.0f}")
        m3.metric("Latency", f"{res['latency_ms']:.1f} ms")
        m4.metric("User style", res["user_style"] or "unknown")
        items = res["items"]
        rows = [items[i:i + 5] for i in range(0, len(items), 5)]
        for row in rows:
            cols = st.columns(5)
            for col, it in zip(cols, row):
                with col:
                    st.image(img_path(it["image_path"]), use_column_width=True)
                    badge = ('<span class="badge-new">NEW ARRIVAL (0 CLICKS)</span>' if it["zero_click"] and it["is_cold_start"]
                             else '<span class="badge-new" style="background:#e08a00">NEW · EARLY SIGNAL</span>' if it["is_cold_start"]
                             else '<span class="badge-warm">IN CATALOG</span>')
                    st.markdown(f"{badge}<p class='card-title'>#{it['rank']} {it['title']}</p>"
                                f"<p class='small'>{it['category']} · ${it['price']:.0f} · margin {it['margin_pct']:.0%} · stock {it['stock']}</p>",
                                unsafe_allow_html=True)
                    st.markdown("".join(f"<span class='pill'>{t}</span>" for t in it["style_tags"][:4]), unsafe_allow_html=True)
                    st.markdown(f"<p class='small'>pCTR <b>{it['pctr']:.3f}</b> · pCVR <b>{it['pcvr']:.3f}</b> · p(buy) <b>{it['p_buy']:.4f}</b><br>"
                                f"score {it['score']:.4f} = exploit {it['exploit_score']:.4f} + UCB <b>{it['ucb_bonus']:.4f}</b><br>"
                                f"impressions {it['impressions']:,} · clicks {it['clicks']:,}</p>", unsafe_allow_html=True)
                    key = f"rat_{it['sku_id']}_{persona}"
                    if st.button("Generate VLM Style Rationale (qwen3-vl-30b-a3b-instruct)", key=f"btn_{key}"):
                        with st.spinner("Asking qwen3-vl-30b-a3b-instruct..."):
                            r = api("POST", "/api/v1/rationale", json={"sku_id": it["sku_id"], **(
                                {"user_id": payload["user_id"]} if "user_id" in payload else {"style": payload.get("style")})})
                        if r:
                            st.session_state[key] = r
                    if key in st.session_state:
                        r = st.session_state[key]
                        st.info(f"{r['rationale']}  \n*source: {r['source']} · {r['latency_ms']:.0f} ms*")
        st.markdown("**Score decomposition** (exploitation = p(buy)·margin, vs UCB exploration bonus)")
        df = pd.DataFrame({"exploit": [i["exploit_score"] for i in items], "ucb_bonus": [i["ucb_bonus"] for i in items]},
                          index=[f"#{i['rank']} {'NEW' if i['is_cold_start'] else ''}" for i in items])
        st.bar_chart(df)

# =========================================================================== TAB 2
PRESETS = {
    "Streetwear colour-block hoodie": dict(title="Kickline Colorblock Oversized Hoodie", brand="Kickline", category="Tops",
                                           price=89.0, margin=0.48, mix=[0.02, 0.9, 0.02, 0.02, 0.04]),
    "Techwear storm shell jacket": dict(title="Summit Lab Storm Shell Jacket", brand="Summit Lab", category="Outerwear",
                                        price=219.0, margin=0.42, mix=[0.02, 0.05, 0.88, 0.02, 0.03]),
    "Classic pinstripe blazer": dict(title="Harlow & Pike Pinstripe Blazer", brand="Harlow & Pike", category="Outerwear",
                                     price=249.0, margin=0.5, mix=[0.05, 0.02, 0.03, 0.88, 0.02]),
    "Minimalist neutral tote": dict(title="Nord & Co Essential Tote", brand="Nord & Co", category="Bags",
                                    price=95.0, margin=0.55, mix=[0.9, 0.03, 0.03, 0.02, 0.02]),
    "Athleisure performance runners": dict(title="Flexora Performance Runners", brand="Flexora", category="Footwear",
                                           price=129.0, margin=0.44, mix=[0.03, 0.03, 0.04, 0.02, 0.88]),
}

with tabs[1]:
    st.subheader("Live zero-click SKU onboarding")
    left, right = st.columns([3, 2])
    with left:
        preset = st.selectbox("1-click sample preset", ["(custom)"] + list(PRESETS), key="preset")
        p = PRESETS.get(preset)
        up = st.file_uploader("…or upload a product image", type=["png", "jpg", "jpeg"], key="upload")
        title = st.text_input("Title", p["title"] if p else "", key=f"title_{preset}")
        brand = st.text_input("Brand", p["brand"] if p else "New Label", key=f"brand_{preset}")
        category = st.selectbox("Category", settings.CATEGORIES,
                                index=settings.CATEGORIES.index(p["category"]) if p else 0, key=f"cat_{preset}")
        desc = st.text_area("Description (optional)", "", key=f"desc_{preset}")
        price = st.number_input("Price ($)", 5.0, 1000.0, float(p["price"]) if p else 79.0, key=f"price_{preset}")
        margin = st.slider("Margin", 0.1, 0.8, float(p["margin"]) if p else 0.4, 0.01, key=f"margin_{preset}")
        inv = st.number_input("Inventory", 3, 5000, 80, key=f"inv_{preset}")
        enrich = st.checkbox("Enrich with qwen3-vl-30b-a3b-instruct", True, key="enrich")
    image: Optional[Image.Image] = None
    if up is not None:
        image = Image.open(up).convert("RGB")
    elif p:
        from src.data.synthetic_catalog import render_product_image
        pk = f"preset_img_{preset}"
        if pk not in st.session_state:
            st.session_state[pk] = render_product_image(np.array(p["mix"]), p["category"], seed=int(time.time()) % 100000)
        image = st.session_state[pk]
    with right:
        if image is not None:
            st.image(image.resize((256, 256)), caption="Product image to onboard")
        go = st.button("Onboard & Index SKU", key="onboard")
    if go:
        if image is None or not title:
            st.warning("Provide a title and an image (preset or upload).")
        else:
            with st.spinner("VLM enrichment -> GPU embeddings -> Item Tower -> FAISS cold index"):
                r = api("POST", "/api/v1/ingest-sku", json={
                    "title": title, "brand": brand, "category": category, "description": desc, "price": price,
                    "margin_pct": margin, "inventory": int(inv), "image_base64": b64_png(image), "enrich": enrich})
            if r:
                st.session_state["ingest"] = r
    r = st.session_state.get("ingest")
    st.markdown("---")
    if r:
        st.success(f"SKU #{r['sku_id']} is live in the cold-start index (size {r['cold_index_size']})")
        lat = r["latency_ms"]
        a, b, c, d = st.columns(4)
        a.metric("VLM enrichment", f"{lat['vlm_enrichment']:.0f} ms")
        b.metric("GPU embed", f"{lat['embed_gpu']:.1f} ms")
        c.metric("Index insert", f"{lat['index_insert']:.1f} ms")
        d.metric("Embed → index", f"{lat['embed_to_index']:.1f} ms")
        v = r["vlm"]
        st.markdown(f"**Extracted attributes** (source: `{v['source']}`)")
        st.markdown("".join(f"<span class='pill'>{t}</span>" for t in v["style_tags"]), unsafe_allow_html=True)
        st.write(f"Occasion: **{v.get('occasion')}** · Silhouette: **{v.get('silhouette')}** · "
                 f"Persona: **{v.get('persona')}** · Dominant style: **{v.get('dominant_style')}**")
        st.markdown("**Nearest warm SKUs**")
        cols = st.columns(5)
        for col, n in zip(cols, r["nearest_warm_skus"]):
            col.image(img_path(n["image_path"]), caption=f"{n['title']} ({n['similarity']:.2f})", use_column_width=True)
        st.markdown("**Top-10 target users who will discover it immediately**")
        st.dataframe(pd.DataFrame(r["target_users"]))
    else:
        st.info("Choose a preset (or upload an image), then click **Onboard & Index SKU**.")

# =========================================================================== TAB 3
with tabs[2]:
    st.subheader("Cold-start discovery & bandit graduation simulator")
    st.caption("Each click simulates one catalog-drop day = 2,000 shopper sessions. Outcomes come from hidden latent affinity.")
    c1, c2, c3 = st.columns(3)
    policy = c1.selectbox("Policy", ["content_ucb", "content_exploit", "exploit_popularity"], key="sim_policy")
    s_alpha = c2.slider("α", 0.0, 1.0, 0.05, 0.01, key="s_alpha")
    s_cold = c3.slider("Cold slots", 0, 10, 3, key="s_cold")
    b1, b2, b3 = st.columns(3)
    hist_key = "sim_hist"
    st.session_state.setdefault(hist_key, [])
    if b1.button("Simulate next day (2,000 sessions)", key="sim_step"):
        r = api("POST", "/api/v1/simulate-traffic", json={"steps": 2000, "policy": policy, "alpha": s_alpha,
                                                          "cold_slots": s_cold, "reset": False})
        if r:
            st.session_state[hist_key].append(r)
    if b2.button("Run full 14 days", key="sim_all"):
        api("POST", "/api/v1/simulate-traffic", json={"steps": 1, "policy": policy, "reset": True})
        st.session_state[hist_key] = []
        for _ in range(14):
            r = api("POST", "/api/v1/simulate-traffic", json={"steps": 2000, "policy": policy, "alpha": s_alpha,
                                                              "cold_slots": s_cold})
            if r:
                st.session_state[hist_key].append(r)
    if b3.button("Reset simulator", key="sim_reset"):
        api("POST", "/api/v1/simulate-traffic", json={"steps": 1, "policy": policy, "reset": True})
        st.session_state[hist_key] = []
    h = st.session_state[hist_key]
    if h:
        last = h[-1]
        a, b, c, d = st.columns(4)
        a.metric("Day", f"{last['day']:.0f}")
        b.metric("Discovery rate", f"{last['discovery_rate']:.1%}")
        c.metric("Graduation rate", f"{last['graduation_rate']:.1%}")
        ttfs = last["median_ttfs_days"]
        d.metric("Median TTFS (days)", "n/a" if ttfs is None else f"{ttfs:.2f}")
        df = pd.DataFrame([{k: x[k] for k in ("day", "discovery_rate", "graduation_rate", "sold_rate",
                                              "cold_impression_share")} for x in h]).set_index("day")
        st.line_chart(df)
        st.markdown("**Most-exposed cold SKUs**")
        st.dataframe(pd.DataFrame(last["top_cold_skus"]))
    st.markdown("---")
    st.markdown("**Saved 14-day benchmark** (`outputs/plots/bandit_discovery_and_ttfs.png`, `outputs/metrics/bandit_simulation_metrics.csv`)")
    pth = settings.PLOTS_DIR / "bandit_discovery_and_ttfs.png"
    if pth.exists():
        st.image(Image.open(pth))
    if settings.F_BANDIT_METRICS.exists():
        st.dataframe(pd.read_csv(settings.F_BANDIT_METRICS))

# =========================================================================== TAB 4
with tabs[3]:
    st.subheader("Feature visualizations, embedding alignment & offline metrics")
    if settings.F_OFFLINE_METRICS.exists():
        om = json.loads(settings.F_OFFLINE_METRICS.read_text(encoding="utf-8"))
        t = om["two_tower"]["test"]
        a, b, c, d = st.columns(4)
        a.metric("Cold Recall@10", f"{t['recall@10']:.3f}", f"{om['lift_over_random']['recall@10']:.1f}x random")
        b.metric("Cold Recall@20", f"{t['recall@20']:.3f}")
        c.metric("Cold NDCG@10", f"{t['ndcg@10']:.3f}")
        d.metric("CKA alignment (cold↔latent)", f"{om['cka_alignment_score']:.3f}")
        st.caption(om["protocol"])
        st.markdown("**Methods compared** (test users, 300 cold SKUs)")
        rows = [{"method": "two_tower_full", **{k: t[k] for k in ("recall@10", "recall@20", "ndcg@10")}}]
        rows += [{"method": f"ablation: {k}", **{m: v[m] for m in ("recall@10", "recall@20", "ndcg@10")}}
                 for k, v in om["modality_ablation"].items() if k != "full"]
        rows += [{"method": f"baseline: {k}", **{m: v[m] for m in ("recall@10", "recall@20", "ndcg@10")}}
                 for k, v in om["baselines"].items()]
        st.dataframe(pd.DataFrame(rows))
    for title, folder in (("Feature visualizations", settings.FEATURE_VIZ_DIR), ("Training & evaluation plots", settings.PLOTS_DIR)):
        st.markdown(f"### {title}")
        for p in sorted(folder.glob("*.png")):
            st.image(Image.open(p), caption=p.name)
    st.markdown("### Metric tables")
    for p in sorted(settings.METRICS_DIR.glob("*.csv")):
        st.markdown(f"`{p.name}`")
        st.dataframe(pd.read_csv(p))
    for p in sorted(settings.METRICS_DIR.glob("*.json")):
        with st.expander(p.name):
            st.json(json.loads(p.read_text(encoding="utf-8")))

# =========================================================================== TAB 5
MERMAID = """
flowchart LR
  subgraph Ingest[Zero-click ingestion]
    IMG[Product image] --> VLM[qwen3-vl-30b-a3b-instruct<br/>style / occasion / silhouette / persona]
    META[Title, price, margin] --> TXT
    VLM --> TXT[BGE-small text encoder]
    IMG --> CLIP[OpenCLIP ViT-B-32]
    META --> TAB[Tabular features]
  end
  CLIP --> IT[Item Tower<br/>gated residual fusion, 128-d]
  TXT --> IT
  TAB --> IT
  IT --> CI[(Cold-start FAISS index)]
  IT --> WI[(Warm catalog FAISS index)]
  U[User / session] --> UT[User Tower<br/>profile + attention over history] --> RET{Dual retrieval}
  CI --> RET
  WI --> RET
  RET --> MM[MMoE ranker<br/>pCTR, pCVR]
  MM --> UCB[UCB re-ranker<br/>guardrails, cold quota, MMR]
  UCB --> FEED[Merchandising feed] --> RAT[VLM rationale]
  FEED -. impressions, clicks, sales .-> UCB
"""

with tabs[4]:
    st.subheader("System architecture")
    components.html(f"""
    <div class="mermaid" style="background:white">{MERMAID}</div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{startOnLoad: true, theme: 'neutral'}});
    </script>""", height=520, scrolling=True)
    with st.expander("Mermaid source"):
        st.code(MERMAID, language="text")
    st.subheader("GPU / FAISS telemetry")
    if health:
        a, b, c, d = st.columns(4)
        a.metric("GPU", health["gpu"]["device"])
        b.metric("CUDA mem allocated", f"{health['gpu']['memory_allocated_mb']:.0f} MB")
        c.metric("Warm index", health["indices"]["warm"])
        d.metric("Cold-start index", health["indices"]["cold_start"])
        st.json({"models": health["models"], "indices": health["indices"], "vlm": health["vlm"], "catalog": health["catalog"]})
    st.subheader("Live logs")
    n = st.slider("Lines", 10, 200, 40, key="log_n")
    st.button("Refresh logs", key="refresh_logs")
    logs = api("GET", f"/api/v1/logs?n={n}") or {"pipeline_log": "", "api_requests": ""}
    l1, l2 = st.columns(2)
    l1.markdown("`outputs/logs/pipeline.log`")
    l1.code(logs["pipeline_log"] or "(empty)", language="text")
    l2.markdown("`outputs/logs/api_requests.jsonl`")
    l2.code(logs["api_requests"] or "(empty)", language="json")
    st.subheader("API inspector")
    ep = st.selectbox("Endpoint", ["GET /health", "POST /api/v1/recommend", "POST /api/v1/ingest-sku"], key="ep")
    sample = {"POST /api/v1/recommend": {"user_id": 7, "k": 6, "alpha": 0.05, "cold_slots": 2},
              "POST /api/v1/ingest-sku": {"title": "Demo Trail Runner", "brand": "Demo", "category": "Footwear",
                                          "price": 120, "margin_pct": 0.42, "inventory": 40, "enrich": False,
                                          "style_tags": ["trail", "demo"], "image_base64": "<auto>"}}.get(ep, {})
    body_txt = st.text_area("Request body (JSON)", json.dumps(sample, indent=2), height=200, key=f"body_{ep}")
    if st.button("Send request", key="send"):
        method, path = ep.split(" ")
        kw: Dict[str, Any] = {}
        if method == "POST":
            payload5 = json.loads(body_txt or "{}")
            if payload5.get("image_base64") == "<auto>":
                from src.data.synthetic_catalog import render_product_image
                payload5["image_base64"] = b64_png(render_product_image(np.array([.1, .1, .6, .1, .1]), "Footwear", 7))
            kw["json"] = payload5
        t0 = time.perf_counter()
        try:
            resp = requests.request(method, API + path, timeout=120, **kw)
            st.write(f"**{resp.status_code}** in {(time.perf_counter() - t0) * 1000:.1f} ms")
            st.json(resp.json())
        except Exception as e:
            st.error(str(e))


# =========================================================================== TAB 6
FLOW_TITLES = {"onboarding": "1 · Zero-click SKU onboarding", "feed_known": "2 · Personalised feed (known shopper)",
               "feed_anonymous": "3 · Anonymous / cold shopper", "bandit_graduation": "4 · Explore-exploit: discovery to graduation",
               "guardrails_diversity": "5 · Guardrails & diversity", "vlm_rationale": "6 · VLM shopper rationale"}


def fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:,.4f}" if abs(v) < 100 else f"{v:,.1f}"
    return str(v)


def render_example(ex: Dict[str, Any], flow_id: str) -> None:
    ok = ex["passed"] == ex["n_checks"]
    st.markdown(f"### {ex['name']}  &nbsp; {'✅' if ok else '⚠️'} {ex['passed']}/{ex['n_checks']} checks")
    cols = st.columns(len(ex["stages"]))
    for i, (col, stg) in enumerate(zip(cols, ex["stages"])):
        with col:
            ms = "" if stg["ms"] is None else f" · {stg['ms']:.1f} ms"
            st.markdown(f"**Stage {i + 1}: {stg['name']}**{ms}")
            st.caption(stg["what"])
            st.markdown("".join(f"<div class='small'>{k.replace('_', ' ')}: <b>{fmt(v)}</b></div>"
                                for k, v in stg["metrics"].items()), unsafe_allow_html=True)
    st.markdown("**Overall metrics**")
    ov = {k: v for k, v in ex["overall"].items() if k != "rationale"}
    ocols = st.columns(min(len(ov), 6))
    for col, (k, v) in zip(ocols, list(ov.items())[:6]):
        col.metric(k.replace("_", " "), fmt(v))
    pv = ex.get("preview")
    if pv and "image_b64" in pv:
        st.image(Image.open(io.BytesIO(base64.b64decode(pv["image_b64"]))).resize((200, 200)),
                 caption="Onboarded product (tags: " + ", ".join(pv["tags"]) + ")")
    if pv and "rationale" in pv:
        st.image(img_path(pv["image_path"]), width=200, caption=pv["title"])
        st.info(pv["rationale"])
    if ex.get("curve"):
        st.line_chart(pd.DataFrame(ex["curve"]).set_index("day"))
    st.dataframe(pd.DataFrame([{"check": c["name"], "value": c["value"], "target": c["target"],
                                "result": "PASS" if c["pass"] else "FAIL"} for c in ex["checks"]]))


with tabs[5]:
    st.subheader("End-to-end flows · 6 flows x 2 examples · per-stage and overall metrics")
    st.caption("Outcome metrics use the hidden latent affinity the models never saw. Onboarding runs as a dry run, "
               "so the live index is not modified.")
    flows = api("GET", "/api/v1/flows") or []
    titles = [f["title"] for f in flows] or list(FLOW_TITLES.values())
    pick = st.radio("Flow", titles, key="flow_pick")
    fid = next((f["id"] for f in flows if f["title"] == pick), None)
    c1, c2 = st.columns(2)
    rerun_flow = c1.button("Re-run this flow", key="flow_rerun")
    run_all = c2.button("Run all flows (save scorecard)", key="flow_all")
    st.session_state.setdefault("flow_results", {})
    if run_all:
        with st.spinner("Running all 12 examples (VLM calls included)..."):
            rep = api("POST", "/api/v1/flows/run-all", timeout=600)
        if rep:
            st.session_state["flow_report"] = rep
            for f in rep["flows"]:
                st.session_state["flow_results"][f["flow"]] = f
    rep = st.session_state.get("flow_report")
    if rep:
        st.success(f"Scorecard: {rep['checks_passed']}/{rep['checks_total']} checks passed across "
                   f"{rep['n_examples']} examples in {rep['n_flows']} flows  ·  saved to outputs/metrics/e2e_flows_metrics.json")
        st.dataframe(pd.DataFrame(rep["summary"]).fillna("").astype(str))
    if fid:
        if fid not in st.session_state["flow_results"] or rerun_flow:
            with st.spinner(f"Running {pick}..."):
                res = api("POST", f"/api/v1/flows/{fid}/run", json={}, timeout=300)
            if res:
                st.session_state["flow_results"][fid] = res
        res = st.session_state["flow_results"].get(fid)
        if res:
            st.markdown(f"**{res['title']}** — {res['description']}")
            for ex in res["examples"]:
                st.markdown("---")
                render_example(ex, fid)
            st.markdown("---")
            st.markdown("**Example comparison (overall metrics)**")
            st.dataframe(pd.DataFrame([{"example": e["name"], **{k: v for k, v in e["overall"].items() if k != "rationale"}}
                                       for e in res["examples"]]).astype(str))
