"""5-tab Streamlit workbench (written for streamlit>=1.12: uses experimental_singleton / experimental_rerun)."""
import json, sys, time, uuid
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, torch
import plotly.graph_objects as go
import streamlit as st
from src.config import get_config
from src.data_generator import UTM_SOURCES, UTM_CAMPAIGNS, REFERRERS, DEVICES, GEOS, TAXONOMY, CTX_DIM, encode_context
from src.models.contextual_bandit import GPUContextualBandit
from src.pipeline import Pipeline

st.set_page_config(page_title="Anonymous Visitor Feed", layout="wide")
cfg = get_config()


@st.experimental_singleton
def get_pipe():
    return Pipeline(cfg)


pipe = get_pipe()
S = st.session_state
S.setdefault("sid", "ui-" + uuid.uuid4().hex[:6]); S.setdefault("rec", None); S.setdefault("log", []); S.setdefault("explain", None)
S.setdefault("last_reward", None)

# ---------------- sidebar: arrival context ----------------
with st.sidebar:
    st.header("Arrival context  (x\u2080)")
    utm = st.selectbox("utm_source", UTM_SOURCES, 0, key="utm"); camp = st.selectbox("utm_campaign", UTM_CAMPAIGNS, 2, key="camp")
    ref = st.selectbox("referrer", REFERRERS, 0, key="ref"); dev = st.selectbox("device", DEVICES, 0, key="dev")
    geo = st.selectbox("geo_region", GEOS, 0, key="geo"); hour = st.slider("hour of day", 0, 23, 21, key="hour")
    top_k = st.slider("feed size", 6, 20, 10, key="topk")
    st.caption("Session: `%s`" % S["sid"]); st.caption("GPU: %s" % pipe.dm.info().get("name", "cpu"))
ctx = dict(utm_source=utm, utm_campaign=camp, referrer=ref, device_os=dev, geo_region=geo, hour_of_day=hour)


def refresh():
    S["rec"] = pipe.recommend(S["sid"], ctx, None, top_k)


def new_session():
    S["sid"] = "ui-" + uuid.uuid4().hex[:6]; S["log"] = []; S["explain"] = None; S["last_reward"] = None
    S["rec"] = None; pipe._session(S["sid"], ctx); refresh()


def act(item_id, action):
    r = pipe.feedback(S["sid"], item_id, action); S["log"].append(r); S["last_reward"] = r
    pipe._session(S["sid"], ctx)["context"] = ctx; refresh()


def stack(i):
    return pipe.catalog.iloc[pipe.row_of[i]]


tabs = st.tabs(["1 \u00b7 Live Visitor Simulator", "2 \u00b7 Explore/Exploit & Reward Lab", "3 \u00b7 Cold-Start SKU Ingestion",
                "4 \u00b7 OPE & KPI Analytics", "5 \u00b7 Telemetry & Artifacts", "6 \u00b7 End-to-End Flows"])

# ============ TAB 1 ============
with tabs[0]:
    st.subheader("Live anonymous visitor simulator")
    c1, c2, c3 = st.columns([1, 1, 4])
    c1.button("Load t=0 cold-start feed", on_click=new_session, key="new_session")
    if S["rec"] is None: refresh()
    rec = S["rec"]
    st.markdown("**Stage:** `%s` \u2003 **t =** %d events \u2003 **\u03b1(k)** = %.3f \u2003 **explore/exploit** = %d/%d \u2003 **sub-categories above fold** = %d \u2003 **latency** = %.1f ms" %
                (rec["stage"], rec["t"], rec["alpha"], rec["exploration"]["explore"], rec["exploration"]["exploit"], rec["subcats_above_fold"], rec["latency_ms"]["total"]))
    if S["last_reward"]: st.caption("Last feedback: %s on item %d \u2192 shaped reward %.3f, bandit updates = %d" % (S["last_reward"]["action"], S["last_reward"]["item_id"], S["last_reward"]["reward"], S["last_reward"]["bandit_updates"]))
    cols_n = 5
    for r0 in range(0, len(rec["items"]), cols_n):
        cols = st.columns(cols_n)
        for c, it in zip(cols, rec["items"][r0:r0 + cols_n]):
            with c:
                st.markdown("**#%d %s**" % (it["rank"], it["name"]))
                st.caption("%s \u203a %s \u00b7 $%.0f \u00b7 %s \u00b7 p=%.3f" % (it["category"], it["sub_category"], it["price"], "\U0001F7E0 explore" if it["mode"] == "explore" else "\U0001F7E2 exploit", it["propensity"]))
                for lbl, pre, act_name in (("Click", "c", "click"), ("Dwell", "d", "dwell_10s"), ("Add", "a", "add_to_cart"), ("Buy", "p", "purchase")):
                    st.button(lbl, key="%s%d" % (pre, it["item_id"]), on_click=act, args=(it["item_id"], act_name))
    st.button("Bounce (leave site)", key="bounce", on_click=lambda: act(rec["items"][0]["item_id"], "bounce"))
    left, right = st.columns(2)
    with left:
        st.markdown("##### Session trajectory")
        ev = pipe.store.get(S["sid"])["events"] if pipe.store.get(S["sid"]) else []
        st.dataframe(pd.DataFrame([dict(step=i + 1, action=e["action"], item=stack(e["item_id"])["name"], sub_category=stack(e["item_id"])["sub_category"]) for i, e in enumerate(ev)]) if ev else pd.DataFrame({"info": ["No events yet - the feed is the pure bandit slate (t=0)"]}), height=220)
        if st.button("Explain intent with qwen3-vl-30b-a3b-instruct", key="explain_btn"):
            payload = dict(stage=rec["stage"], context=ctx, alpha=rec["alpha"], n_explore=rec["exploration"]["explore"], n_exploit=rec["exploration"]["exploit"],
                           events=[dict(name=stack(e["item_id"])["name"], sub_category=stack(e["item_id"])["sub_category"], action=e["action"]) for e in ev[-8:]],
                           slate=[dict(name=i["name"], sub_category=i["sub_category"], mode=i["mode"]) for i in rec["items"][:6]])
            with st.spinner("asking local LLM..."):
                S["explain"] = pipe.llm.explain(payload)
        if S["explain"]: st.info("**[%s]** %s" % (S["explain"]["source"], S["explain"]["explanation"]))
    with right:
        st.markdown("##### SASRec causal attention (last layer, over session events)")
        att = pipe.attention(S["sid"]) if ev else None
        if att is None: st.caption("Interact with items to see attention weights.")
        else:
            n = min(len(ev), cfg.sasrec["max_len"]); z = att[-1][-n:, -n:]
            lab = ["%d %s" % (i + 1, stack(e["item_id"])["sub_category"][:10]) for i, e in enumerate(ev[-n:])]
            st.plotly_chart(go.Figure(go.Heatmap(z=z, x=lab, y=lab, colorscale="Viridis")).update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis_autorange="reversed"), use_container_width=True)

# ============ TAB 2 ============
with tabs[1]:
    st.subheader("Explore / Exploit & reward-shaping lab")
    a, b = st.columns(2)
    with a:
        alpha0 = st.slider("\u03b10 (exploration strength)", 0.0, 2.0, float(cfg.bandit["alpha0"]), 0.05, key="a0")
        decay_p = st.slider("decay exponent p  in \u03b1(k)=\u03b10/(k+1)^p  (0.5 = spec)", 0.1, 1.0, 0.5, 0.05, key="dp")
        lam = st.slider("MMR diversity \u03bb (1 = pure relevance)", 0.0, 1.0, float(cfg.retrieval["mmr_lambda"]), 0.05, key="lam")
        k_show = st.slider("session step k for UCB bounds", 0, 30, 0, key="kshow")
    with b:
        rw = {"bounce": st.slider("reward: immediate bounce", -2.0, 0.0, float(cfg.reward["bounce"]), 0.1, key="r1"),
              "click": st.slider("reward: engaged click", 0.0, 1.0, float(cfg.reward["engaged_click"]), 0.05, key="r2"),
              "atc": st.slider("reward: add-to-cart", 0.0, 2.0, float(cfg.reward["add_to_cart"]), 0.05, key="r3"),
              "buy": st.slider("reward: purchase = mult \u00d7 margin", 0.0, 5.0, float(cfg.reward["purchase_margin_mult"]), 0.1, key="r4")}
    alpha_k = alpha0 / (k_show + 1) ** decay_p
    mu, var = pipe.bandit.mean_and_var(encode_context(ctx)); mu, var = mu[0].cpu().numpy(), var[0].cpu().numpy()
    names = ["arm %d \u00b7 %s" % (i, pipe.catalog[pipe.catalog.arm == i].collection.iloc[0]) for i in range(len(mu))]
    order = np.argsort(-(mu + alpha_k * np.sqrt(var)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[names[i] for i in order], y=(mu + alpha_k * np.sqrt(var))[order], mode="markers", name="UCB", marker=dict(symbol="triangle-up", size=9, color="#e07b22"),
                             error_y=dict(type="data", symmetric=False, array=np.zeros(len(mu)), arrayminus=(alpha_k * np.sqrt(var))[order], color="#bbbbbb")))
    fig.add_trace(go.Scatter(x=[names[i] for i in order], y=mu[order], mode="markers", name="mean \u03bc", marker=dict(size=8, color="#2a6fdb")))
    fig.update_layout(title="Arm UCB confidence bounds for the current context  (\u03b1(k)=%.3f)" % alpha_k, height=380, margin=dict(t=40), xaxis_tickangle=-60)
    st.plotly_chart(fig, use_container_width=True)
    ks = np.arange(0, 50)
    st.plotly_chart(go.Figure(go.Scatter(x=ks, y=alpha0 / (ks + 1) ** decay_p, mode="lines")).update_layout(title="Exploration decay schedule", height=240, margin=dict(t=40)), use_container_width=True)
    st.markdown("##### Slate preview with tuned \u03b10 / MMR \u03bb")
    ev0 = pipe.store.get(S["sid"])["events"] if pipe.store.get(S["sid"]) else []
    pv = pipe.recommend("__lab__", ctx, list(ev0), 10, overrides=dict(alpha0=alpha0, mmr_lambda=lam), record=False)
    pipe.store.delete("__lab__")
    E = pipe.content[[pipe.row_of[i["item_id"]] for i in pv["items"]]]; ild = 1 - (E @ E.T).sum() / 1 / 1
    ild = float(1 - ((E @ E.T).sum() - len(E)) / (len(E) * (len(E) - 1)))
    m1, m2, m3 = st.columns(3); m1.metric("sub-categories above fold", pv["subcats_above_fold"]); m2.metric("intra-list diversity", "%.3f" % ild); m3.metric("explore/exploit", "%d / %d" % (pv["exploration"]["explore"], pv["exploration"]["exploit"]))
    st.dataframe(pd.DataFrame(pv["items"])[["rank", "name", "sub_category", "mode", "score", "ucb_bonus", "propensity"]], height=260)
    st.markdown("##### Live online reward-update simulation (fresh bandit, simulator click model)")
    n_sim = st.slider("visitors", 200, 3000, 1000, 100, key="nsim")
    if st.button("Run online simulation", key="runsim"):
        from src.evaluate import click_prob_matrix
        sess = pd.read_parquet(cfg.sub("data") / "sessions.parquet").sample(n_sim, random_state=int(time.time()) % 1000).reset_index(drop=True)
        P = click_prob_matrix(sess, pipe.catalog); rng = np.random.default_rng(0); mg = pipe.catalog.groupby("arm").margin.mean().values
        bd = GPUContextualBandit(24, CTX_DIM, alpha0, cfg.bandit["ridge"], device=pipe.dev); cum = []; tot = 0.0; reg = 0.0; creg = []; ph = st.empty(); bar = st.progress(0)
        for i, r in enumerate(sess.to_dict("records")):
            x = torch.as_tensor(encode_context(r), device=pipe.dev); a_ = int(bd.ucb(x, alpha=alpha0 / (i + 1) ** decay_p)[0].argmax())
            u = rng.random()
            if u > P[i, a_]: rwd = rw["bounce"]
            else:
                rwd = rw["click"]
                if rng.random() < 0.3: rwd = rw["atc"]
                if rng.random() < 0.08: rwd = rw["buy"] * mg[a_]
            bd.update(x, a_, rwd); tot += rwd; cum.append(tot)
            reg += float(P[i].max() - P[i, a_]); creg.append(reg)
            if i % 100 == 0: bar.progress(min(1.0, i / n_sim))
        bar.progress(1.0)
        f = go.Figure(); f.add_scatter(y=cum, name="cumulative shaped reward"); f.add_scatter(y=creg, name="cumulative click-prob regret", yaxis="y2")
        f.update_layout(height=320, yaxis2=dict(overlaying="y", side="right"), margin=dict(t=30)); st.plotly_chart(f, use_container_width=True)

# ============ TAB 3 ============
with tabs[2]:
    st.subheader("Cold-start SKU ingestion  (qwen3-vl-30b-a3b-instruct \u2192 embedding \u2192 hot-add to vector index)")
    st.caption("LLM online: %s \u00b7 index backend: %s \u00b7 items indexed: %d" % (pipe.llm.is_online(), pipe.index.backend, pipe.index.ntotal))
    f1, f2 = st.columns(2)
    nm = f1.text_input("Product name", "AeroGlide Trail Runner X", key="sk_name")
    ds = f1.text_area("Description", "Ultra-light trail running shoe with aggressive grip, rock plate and breathable mesh for mountain races.", key="sk_desc")
    cat = f2.selectbox("Category", list(TAXONOMY), 1, key="sk_cat")
    subs = [s for c in TAXONOMY[cat].values() for s in c]
    sub = f2.selectbox("Sub-category", subs, 1 if len(subs) > 1 else 0, key="sk_sub")
    pr = f2.number_input("Price", 5.0, 999.0, 129.0, key="sk_price"); mgn = f2.slider("Margin", 0.05, 0.6, 0.35, key="sk_margin")
    if st.button("Ingest SKU", key="ingest"):
        with st.spinner("enriching with local LLM and hot-adding..."):
            res = pipe.add_cold_start_item(nm, ds, cat, sub, float(pr), float(mgn)); S["ingested"] = res
    if S.get("ingested"):
        res = S["ingested"]; st.success("Item %d added (LLM used: %s) \u2014 index now holds %d items" % (res["item_id"], res["llm_used"], res["faiss_total"]))
        st.json(res["enrichment"])
        st.markdown("##### Does it surface in matching anonymous feeds?")
        rng = np.random.default_rng(1); pool = pipe.catalog[(pipe.catalog.sub_category == res["sub_category"]) & (pipe.catalog.item_id != res["item_id"])].item_id.values
        rows = []; shown = 0
        for j in range(30):
            evs = [dict(item_id=int(i), action="dwell_10s" if k else "view", ts=k * 12.0) for k, i in enumerate(rng.choice(pool, 3, replace=False))]
            c_ = dict(utm_source=str(rng.choice(UTM_SOURCES)), device_os=str(rng.choice(DEVICES)), geo_region=str(rng.choice(GEOS)), hour_of_day=int(rng.integers(0, 24)))
            r = pipe.recommend("__probe%d" % j, c_, evs, 10, record=False); pipe.store.delete("__probe%d" % j)
            ids = [i["item_id"] for i in r["items"]]; hit = res["item_id"] in ids; shown += hit
            rows.append(dict(probe=j, context=c_["utm_source"] + "/" + c_["device_os"], rank=ids.index(res["item_id"]) + 1 if hit else None))
        st.metric("Probe sessions (3 views in %s) where the new SKU is in the top-10" % res["sub_category"], "%d / 30" % shown)
        st.dataframe(pd.DataFrame(rows), height=240)

# ============ TAB 4 ============
with tabs[3]:
    st.subheader("Off-policy evaluation (IPS / SNIPS / DR) & KPI analytics")
    mp = cfg.sub("metrics") / "ope.json"
    if not mp.exists(): st.warning("Run `python -m src.evaluate` first.")
    else:
        ope = json.loads(mp.read_text()); base = ope["logging_policy"]; ev_ = json.loads((cfg.sub("metrics") / "evaluation.json").read_text())
        k1, k2, k3, k4 = st.columns(4)
        bp = ope["policies"]["LinUCB bandit (t=0)"]
        k1.metric("Bounce rate (logging)", "%.1f%%" % (100 * base["bounce_rate"]))
        k2.metric("Bounce rate (LinUCB, DR)", "%.1f%%" % (100 * bp["bounce_rate"]["DR"]), "%.1f pp" % (100 * (bp["bounce_rate"]["DR"] - base["bounce_rate"])), delta_color="inverse")
        k3.metric("First-session CVR (logging)", "%.2f%%" % (100 * base["cvr"]))
        k4.metric("First-session CVR (LinUCB, DR)", "%.2f%%" % (100 * bp["cvr"]["DR"]), "%.2f pp" % (100 * (bp["cvr"]["DR"] - base["cvr"])))
        rows = []
        for n, r in ope["policies"].items():
            rows.append({"policy": n, **{"bounce %s" % e: round(r["bounce_rate"][e], 4) for e in ("IPS", "SNIPS", "DR")}, "bounce DR 95% CI": "[%.3f, %.3f]" % tuple(r["bounce_rate"]["ci95"]["DR"]),
                         **{"CVR %s" % e: round(r["cvr"][e], 4) for e in ("IPS", "SNIPS", "DR")}, "ESS": round(r["bounce_rate"]["ess"]), "simulated true bounce": round(r["simulated_true_bounce_rate"], 4)})
        st.dataframe(pd.DataFrame(rows))
        st.caption("Logging policy: bounce %.4f, CVR %.4f, simulated-true bounce %.4f. Estimates use weight clipping (20) and a ridge reward model for DR." % (base["bounce_rate"], base["cvr"], base["simulated_true_bounce_rate"]))
        rk = ev_["ranking"]; st.dataframe(pd.DataFrame({"metric": list(rk), "value": [round(float(v), 4) for v in rk.values()]}), height=300)
        st.write("Final cumulative regret (6000 online sessions):", ev_["regret_final"])
    for p in sorted(cfg.sub("visualizations").glob("*.png")): st.image(str(p), caption=p.name, use_column_width=True)

# ============ TAB 5 ============
with tabs[4]:
    st.subheader("System telemetry, GPU profiler & artifacts")
    gi = pipe.dm.info(); g1, g2, g3, g4 = st.columns(4)
    g1.metric("Device", gi.get("name", "cpu")); g2.metric("VRAM allocated (MB)", gi.get("allocated_mb", 0)); g3.metric("VRAM reserved (MB)", gi.get("reserved_mb", 0)); g4.metric("Index backend", pipe.index.backend)
    if st.button("Run latency benchmark (150 requests / stage)", key="bench"):
        from src.evaluate import run_latency
        S["bench"] = run_latency(cfg, pipe, 150)
    lat = S.get("bench") or (json.loads((cfg.sub("metrics") / "evaluation.json").read_text()).get("latency") if (cfg.sub("metrics") / "evaluation.json").exists() else None)
    if lat:
        rows = [dict(stage=s, component=c, **v) for s in ("zero_click_bandit", "hybrid_sasrec_bandit") for c, v in lat[s].items()]
        st.dataframe(pd.DataFrame(rows).round(2), height=300); st.caption("p99 total < 30 ms: %s" % lat.get("meets_30ms_p99"))
    tel = pd.DataFrame(pipe.telemetry)
    if len(tel):
        st.plotly_chart(go.Figure(go.Histogram(x=tel.total, nbinsx=40)).update_layout(title="Live serving latency distribution (ms, n=%d)" % len(tel), height=280, margin=dict(t=40)), use_container_width=True)
        st.write(tel.total.describe(percentiles=[.5, .95, .99]).round(2).to_dict())
    st.markdown("##### Artifacts browser (outputs/)")
    files = sorted(p for p in cfg.out.rglob("*") if p.is_file())
    st.dataframe(pd.DataFrame([dict(file=str(p.relative_to(cfg.out)), kb=round(p.stat().st_size / 1024, 1)) for p in files]), height=260)
    pick = st.selectbox("Inspect file", [str(p.relative_to(cfg.out)) for p in files], key="pickfile")
    pp = cfg.out / pick
    if pp.suffix == ".png": st.image(str(pp))
    elif pp.suffix in (".json", ".csv", ".log", ".txt", ".html") and pp.stat().st_size < 400000: st.code(pp.read_text(errors="replace")[:6000], language="json" if pp.suffix == ".json" else None)
    else: st.caption("binary / large file (%d bytes)" % pp.stat().st_size)


# ============ TAB 6 ============
with tabs[5]:
    from src import flows as F
    st.subheader("End-to-end flows: 5 flows \u00d7 2 examples, metrics at every stage and overall")
    st.caption("A scripted anonymous visitor acts on the live feed (click / dwell / add-to-cart / purchase / bounce). Every action runs the real feedback path "
               "(session state + online GPU bandit update). Flows are what-if runs: the bandit state is restored afterwards.")
    fp = cfg.sub("metrics") / "flows.json"
    if st.button("Run all flows live now", key="runflows"):
        with st.spinner("running 10 visitor journeys (incl. 2 LLM SKU ingestions)..."):
            S["flows"] = F.run_all(pipe)
    res = S.get("flows") or (json.loads(fp.read_text()) if fp.exists() else None)
    if res is None: st.warning("Run `python -m src.flows` or press the button above.")
    else:
        o = res["overall"]; m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Journeys", "%d \u00d7 %d = %d" % (o["n_flows"], o["n_examples"] // o["n_flows"], o["n_examples"])); m2.metric("Mean intent-share lift", "+%.0f pp" % (100 * o["mean_match_lift"]))
        m3.metric("Purchases", o["purchases"]); m4.metric("Mean stage latency", "%.1f ms" % o["mean_latency_ms"]); m5.metric("Min sub-cats above fold", o["min_subcats_above_fold"])
        rows = []
        for f in res["flows"]:
            for e in f["examples"]:
                x = e["overall"]; rows.append({"flow": f["id"], "example": e["example"], "outcome": x["outcome"], "intent share": "%.2f \u2192 %.2f" % (x["match_t0"], x["match_final"]),
                                               "lift": x["match_lift"], "shaped reward": x["total_shaped_reward"], "hand-off": x["handoff_stage"], "1st in fold": x["first_intent_in_fold"],
                                               "feed picks": x["feed_pick_rate"], "explore": "%.1f \u2192 %.1f" % (x["explore_share_t0"], x["explore_share_final"]),
                                               "alpha": "%.2f \u2192 %.2f" % (x["alpha_t0"], x["alpha_final"]), "ms mean/max": "%.1f / %.1f" % (x["latency_mean_ms"], x["latency_max_ms"])})
        st.markdown("##### Overall metrics (all journeys)"); st.dataframe(pd.DataFrame(rows), height=395)
        ip = cfg.sub("visualizations") / "flows_intent_match.png"
        if ip.exists():
            import base64
            st.markdown('<img style="width:100%%" src="data:image/png;base64,%s"/>' % base64.b64encode(ip.read_bytes()).decode(), unsafe_allow_html=True)
        st.markdown("##### Flow detail")
        pick = st.radio("Flow", ["%s \u00b7 %s" % (f["id"], f["title"]) for f in res["flows"]], key="flowpick", horizontal=True)
        fl = next(f for f in res["flows"] if pick.startswith(f["id"]))
        st.info(fl["description"]); st.markdown("**Flow aggregate** (mean of the examples)"); st.dataframe(pd.DataFrame([fl["aggregate"]]), height=75)
        for e in fl["examples"]:
            x = e["overall"]; st.markdown("###### %s \u2014 %s" % (fl["id"], e["example"])); st.caption("context: %s" % json.dumps(e["context"]))
            if e.get("ingest"):
                ig = e["ingest"]
                st.caption(("SKU ingestion: item %d \u00b7 LLM-enriched: %s \u00b7 intent tags: %s \u00b7 index now %d items \u00b7 %.0f ms" % (ig["item_id"], ig["llm_used"], ig["enrichment"].get("intent_tags"), ig["faiss_total"], ig["ingest_ms"]))
                           if not ig.get("reused") else "SKU %d was already ingested earlier in this server session (e.g. tab 3) \u2014 reused, exposure counter reset \u00b7 intent tags: %s \u00b7 index %d items" % (ig["item_id"], ig["enrichment"].get("intent_tags"), ig["faiss_total"]))
            a1, a2, a3, a4, a5 = st.columns(5)
            a1.metric("Outcome", {"engaged_click": "click", "first_session_purchase": "purchase", "add_to_cart": "add to cart", "cart_abandon_bounce": "cart bounce", "immediate_bounce": "bounce"}.get(x["outcome"], x["outcome"])); a2.metric("Intent share", "%.2f \u2192 %.2f" % (x["match_t0"], x["match_final"]), "%+.2f" % x["match_lift"])
            a3.metric("Shaped reward", x["total_shaped_reward"]); a4.metric("Hand-off to SASRec", "stage %s" % x["handoff_stage"]); a5.metric("Mean latency", "%.1f ms" % x["latency_mean_ms"])
            sd = pd.DataFrame(e["stages"]); cols = ["stage", "action", "picked_name", "picked_source", "stage_name", "target", "cat_match", "sub_match", "first_match_rank", "subcats_above_fold",
                                                    "n_explore", "n_exploit", "alpha", "ild", "reward", "lat_total", "lat_bandit", "lat_sasrec", "lat_retrieve", "lat_rerank"]
            if e.get("ingest"): cols.insert(8, "cold_rank")
            st.dataframe(sd[cols], height=min(420, 60 + 36 * len(sd)))
            fig = go.Figure(); fig.add_scatter(x=sd.stage, y=sd.cat_match, name="intent-category share", mode="lines+markers"); fig.add_scatter(x=sd.stage, y=sd.sub_match, name="intent sub-category share", mode="lines+markers")
            fig.add_scatter(x=sd.stage, y=sd.n_explore / 10.0, name="explore share", mode="lines", line=dict(dash="dot")); fig.update_layout(height=230, margin=dict(t=10, b=10), xaxis_title="stage", yaxis_range=[0, 1.05])
            st.plotly_chart(fig, use_container_width=True)
