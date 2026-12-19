"""5-tab Streamlit Command Center. Talks exclusively to the Flask API."""
from __future__ import annotations

import datetime as dt
import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:5000").rstrip("/")
ARMS = ["UNBUNDLED_CONTROL", "ALL_INCLUSIVE_CONVENIENCE", "BUDGET_SAVER_OPAQUE", "FEATURE_ADOPTION_NUDGE"]
ARM_SHORT = ["Control", "All-Inclusive", "Budget Saver", "Adoption Nudge"]
COL = ["#257de0", "#f47230", "#00b894", "#ee7fac"]
ARM_SCALE = alt.Scale(domain=ARMS, range=COL)

st.set_page_config(page_title="B2B Bundling & NBA Command Center", layout="wide", page_icon="🧭")


# ------------------------------------------------------------------ API helpers
def call(method: str, path: str, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=kw.pop("timeout", 60), **kw)
        if r.headers.get("content-type", "").startswith("application/json"):
            data = r.json()
        else:
            data = r.content
        if r.status_code >= 400:
            return None, (data.get("message") if isinstance(data, dict) else str(r.status_code))
        return data, None
    except Exception as e:
        return None, f"API unreachable at {API}: {type(e).__name__}"


@st.experimental_memo(ttl=20, show_spinner=False)
def get(path: str):
    d, err = call("GET", path)
    return d if err is None else {"_error": err}


def show_df(df, **kw):
    """st.dataframe wrapper (Streamlit 1.12 has no use_container_width for dataframes)."""
    kw.pop("use_container_width", None)
    return st.dataframe(df, width=kw.pop("width", 1000), **kw)


def esc(t: str) -> str:
    """Escape $ so Streamlit markdown does not render LaTeX."""
    return t.replace("$", "\\$")


def money(x: float) -> str:
    return f"${x:,.0f}"


def err_box(d) -> bool:
    if isinstance(d, dict) and d.get("_error"):
        st.error(d["_error"])
        return True
    return False


# ------------------------------------------------------------------ header / sidebar
health = get("/health")
cfg = get("/api/v1/config")
st.title("B2B Travel Contextual Bundling & Next-Best-Action Engine")
st.caption("Lodging x Flights x Activities | GPU candidate generation | DCNv2 synergy | causal uplift | contextual bandit | OPE")
with st.sidebar:
    st.header("System")
    if err_box(health) or err_box(cfg):
        st.stop()
    g = health["gpu"]
    st.write(f"**Device:** `{health['device']}`" + (f" ({g.get('name')})" if g.get("cuda_available") else ""))
    llm = health["llm"]
    st.write("**Qwen3-VL endpoint:** " + ("🟢 live" if llm["reachable"] else "🟠 offline, deterministic fallback active"))
    st.write(f"**Uplift model:** {health['models']['uplift_cate']}")
    st.write(f"**Bandit policy:** `{cfg['bandit_policy']}`  |  online updates: **{health['models']['bandit_online_updates']}**")
    st.write(f"**API:** `{API}`")
    if st.button("Refresh data", key="refresh"):
        st.experimental_memo.clear()
    if st.button("Reset bandit to offline posterior", key="reset_bandit"):
        call("POST", "/api/v1/bandit/reset")
        st.experimental_memo.clear()
        st.success("Bandit reset")

tabs = st.tabs(["1 · Live Bundle Concierge", "2 · Causal Uplift & NDR", "3 · Bandit & Sparse Telemetry Lab",
                "4 · OPE & Margin Guardrails", "5 · VLM Diagnostics & Telemetry"])

# ================================================================== TAB 1
with tabs[0]:
    st.subheader("Live B2B Bundle Concierge (end-to-end flow)")
    acc = get("/api/v1/accounts?limit=300")
    if err_box(acc):
        st.stop()
    labels = {a["account_id"]: f"{a['account_id']} · {a['company_size']} · {a['policy_tier']} · "
                               f"{'sparse' if a['telemetry']['sparse'] else 'dense'} telemetry" for a in acc["accounts"]}
    c1, c2, c3 = st.columns([1.3, 1, 1])
    with c1:
        acct_id = st.selectbox("B2B account", list(labels), format_func=lambda k: labels[k], index=10, key="acct")
        pol = st.selectbox("Corporate policy tier", ["(account default)"] + cfg["policies"], key="policy")
        size = st.selectbox("Company size", ["(account default)"] + cfg["sizes"], key="size")
    with c2:
        origin = st.selectbox("Origin", cfg["hubs"], index=0, key="origin")
        dest = st.selectbox("Destination", cfg["hubs"], index=1, key="dest")
        dep = st.date_input("Departure date", dt.date.today() + dt.timedelta(days=30), key="dep")
    with c3:
        dur = st.slider("Trip duration (nights)", 1, 14, 4, key="dur")
        party = st.number_input("Party size", 1, 20, 3, key="party")
        use_llm = st.checkbox("Use qwen3-vl pitch (falls back offline)", True, key="use_llm")
    a_sel = next(a for a in acc["accounts"] if a["account_id"] == acct_id)
    st.caption(esc(f"Budget remaining {money(a_sel['remaining_budget_usd'])} of {money(a_sel['quarterly_budget_usd'])} · "
                   f"historical NDR {a_sel['historical_ndr']:.2f} · adopted: {', '.join(a_sel['adopted_features']) or 'none'} · "
                   f"telemetry sessions {a_sel['telemetry']['sessions']} (sparsity {a_sel['telemetry']['sparsity_score']:.2f})"))

    if st.button("Assemble bundles", key="assemble"):
        body = {"account_id": acct_id, "origin": origin, "destination": dest, "trip_duration_days": int(dur),
                "party_size": int(party), "departure_date": dep.isoformat(), "use_llm_pitch": use_llm}
        if pol != "(account default)":
            body["policy_tier"] = pol
        if size != "(account default)":
            body["company_size"] = size
        t0 = time.perf_counter()
        with st.spinner("Running GPU pipeline..."):
            res, err = call("POST", "/api/v1/recommend_bundle", json=body)
        if err:
            st.error(err)
        else:
            res["_roundtrip_ms"] = (time.perf_counter() - t0) * 1e3
            st.session_state["rec"] = res
            st.session_state.pop("fb", None)

    rec = st.session_state.get("rec")
    if rec:
        b, u = rec["bandit"], rec["uplift"]
        m = st.columns(5)
        m[0].metric("Selected NBA arm", ARM_SHORT[b["arm_index"]])
        sel = next(a for a in b["arms"] if a["arm"] == b["arm"])
        m[1].metric("Arm UCB bound", f"{sel['ucb']:.2f}", f"mean {sel['mean']:.2f} ± {b['alpha'] * sel['std']:.2f}")
        m[2].metric("CATE: 90-day NDR lift", f"{u['tau_ndr_90d'] * 100:+.2f} pts",
                    f"CI90 {u['tau_ndr_ci90'][0] * 100:+.1f} … {u['tau_ndr_ci90'][1] * 100:+.1f}")
        m[3].metric("CATE: feature adoption", f"{u['tau_feature_adoption'] * 100:+.1f} pts", u["segment"])
        m[4].metric("Latency (server / roundtrip)", f"{rec['latency_ms']['total_ms']:.0f} ms", f"{rec['_roundtrip_ms']:.0f} ms")
        (st.warning if u["discount_suppressed"] else st.info)(
            f"{b['action']}  |  Uplift gate: {u['note']}  |  policy `{b['policy']}`  |  {'exploring' if b['explored'] else 'exploiting'}")
        for n in rec["candidate_stats"].get("notes", []):
            st.warning(n)
        st.markdown("#### Top-3 contextual bundles")
        cols = st.columns(3)
        for col, bd in zip(cols, rec["bundles"]):
            p, bg = bd["pricing"], bd["badges"]
            with col:
                st.markdown(f"**#{bd['rank']} · {bd['hotel']['name']}** ({bd['hotel']['star']}★)")
                st.write(f"✈️ {bd['flight']['route']} · {bd['flight']['cabin_name']} · {bd['flight']['stops']} stop(s) · {bd['flight']['duration_hr']}h")
                st.write(f"🎟️ {bd['activity']['category_name'].replace('_', ' ')} ({bd['activity']['duration_hr']:g}h)")
                st.metric("Package total (opaque)", money(p["package_total"]),
                          f"-{money(p['savings_usd'])} ({p['savings_pct']:.1f}%) vs retail" if p["savings_usd"] > 0 else "retail parity",
                          delta_color="inverse")
                st.caption(esc(f"Unbundled retail {money(p['unbundled_retail_total'])} · net margin {money(p['net_margin_usd'])} "
                               f"({p['net_margin_pct'] * 100:.1f}%, floor {p['margin_floor'] * 100:.0f}%) · P(book) {bd['scores']['p_book']:.2f}"))
                badges = ["✅ Policy" if bg["policy_compliant"] else "⚠️ Policy exception",
                          "✅ Budget" if bg["within_budget"] else "⚠️ Over budget",
                          "✅ Margin floor" if bg["margin_floor_ok"] else "❌ Floor"]
                if bg["opaque_discount"]:
                    badges.append("🏷️ Opaque discount")
                if bg["preferred_supplier"]:
                    badges.append("⭐ Preferred")
                st.write(" · ".join(badges))
        sav = pd.DataFrame(
            [{"bundle": f"#{x['rank']}", "kind": "Unbundled retail", "usd": x["pricing"]["unbundled_retail_total"]} for x in rec["bundles"]] +
            [{"bundle": f"#{x['rank']}", "kind": "Opaque package", "usd": x["pricing"]["package_total"]} for x in rec["bundles"]])
        st.markdown("##### Opaque package vs unbundled retail")
        st.altair_chart(alt.Chart(sav).mark_bar().encode(
            x=alt.X("kind:N", title=None, axis=alt.Axis(labels=False)), y=alt.Y("usd:Q", title="USD"),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["Unbundled retail", "Opaque package"], range=["#b5b5b5", COL[0]])),
            column=alt.Column("bundle:N", title=None)).properties(width=150, height=170))
        st.markdown("#### Executive justification")
        st.success(esc(rec["pitch"]["text"]))
        st.caption(f"source: **{rec['pitch']['source']}** · model: {rec['pitch']['model']}")
        left, right = st.columns(2)
        with left:
            st.markdown("##### Bandit arms (mean, UCB interval, selection probability)")
            adf = pd.DataFrame(b["arms"])
            show_df(adf[["arm", "mean", "lcb", "ucb", "selection_prob", "allowed"]].round(3), use_container_width=True)
            base = alt.Chart(adf).encode(y=alt.Y("arm:N", sort=ARMS, title=None), color=alt.Color("arm:N", scale=ARM_SCALE, legend=None))
            st.altair_chart(base.mark_rule(strokeWidth=3).encode(x=alt.X("lcb:Q", title="reward (LCB … UCB)"), x2="ucb:Q") +
                            base.mark_point(size=90, filled=True).encode(x="mean:Q"), use_container_width=True)
        with right:
            st.markdown("##### Latency breakdown (ms)")
            lat = pd.DataFrame([{"stage": k.replace("_ms", ""), "ms": v} for k, v in rec["latency_ms"].items() if k not in ("total_ms", "llm_ms")])
            st.altair_chart(alt.Chart(lat).mark_bar(color=COL[0]).encode(y=alt.Y("stage:N", sort=None, title=None), x="ms:Q"), use_container_width=True)
            st.caption(f"LLM pitch {rec['latency_ms']['llm_ms']:.0f} ms · device `{rec['device']}` · "
                       f"{rec['candidate_stats'].get('n_combos_valid')} valid combos from {rec['candidate_stats'].get('n_combos_raw')} raw")

        st.markdown("#### Simulate booking / adoption feedback (updates the GPU bandit posterior live)")
        top = rec["bundles"][0]["pricing"]
        f1, f2, f3, f4 = st.columns(4)
        conv = f1.checkbox("Converted (booked)", True, key="fb_conv")
        margin = f2.number_input("Net margin (USD)", 0.0, 100000.0, float(round(top["net_margin_usd"], 0)), key="fb_margin")
        adopted = f3.checkbox("New feature adopted", True, key="fb_adopt")
        reps = f4.selectbox("Repeat events", [1, 10, 50], key="fb_reps")
        if st.button("Send feedback to bandit", key="send_feedback"):
            first = out = None
            for i in range(int(reps)):
                out, err = call("POST", "/api/v1/feedback", json={"account_id": rec["account"]["account_id"], "arm_chosen": b["arm"],
                                                                  "converted": conv, "net_margin": margin, "feature_adopted": adopted})
                if err:
                    st.error(err)
                    break
                first = first or out
            if out:
                st.session_state["fb"] = {"first": first, "last": out, "reps": int(reps)}
                st.experimental_memo.clear()
        fb = st.session_state.get("fb")
        if fb:
            po_a, po_b, lt = fb["first"]["posterior"], fb["last"]["posterior"], fb["last"]
            st.success(f"Bandit updated ×{fb['reps']} · reward/event {lt['reward']:.3f} (margin {lt['reward_components']['margin_term']:.2f} + adoption "
                       f"{lt['reward_components']['adoption_term']:.2f} + NDR {lt['reward_components']['ndr_lift_term']:.2f}) · "
                       f"total online updates **{lt['n_online_updates']}**")
            k = st.columns(3)
            k[0].metric(f"Posterior mean · {lt['arm']}", f"{po_b['mean_after']:.4f}", f"{po_b['mean_after'] - po_a['mean_before']:+.4f}")
            k[1].metric("Posterior std (neural)", f"{po_b['std_after']:.5f}", f"{po_b['std_after'] - po_a['std_before']:+.5f}", delta_color="inverse")
            k[2].metric("LinUCB std", f"{po_b['linucb_std_after']:.5f}", f"{po_b['linucb_std_after'] - po_a['linucb_std_before']:+.5f}", delta_color="inverse")

# ================================================================== TAB 2
with tabs[1]:
    st.subheader("Causal Uplift & NDR Optimisation")
    an = get("/api/v1/analytics")
    if not err_box(an):
        up = an["uplift"]
        k = st.columns(5)
        k[0].metric("Uplift backend", up["backend"].split("(")[0])
        k[1].metric("Spearman τ vs truth (NDR)", f"{up['spearman_ndr_vs_oracle']:.3f}")
        k[2].metric("Spearman τ vs truth (adoption)", f"{up['spearman_adopt_vs_oracle']:.3f}")
        k[3].metric("Qini AUC · NDR (AUUC)", f"{up['qini_ndr']['auuc']:.4f}")
        k[4].metric("Qini coeff vs oracle", f"{up['qini_ndr'].get('qini_vs_oracle', 0):.0%}")
        which = st.radio("Outcome", ["90-day NDR lift", "Feature adoption"], horizontal=True, key="qini_which")
        cv = up["curves_ndr"] if which.startswith("90") else up["curves_adopt"]
        qdf = pd.DataFrame({"x": cv["x"], "Causal forest": cv["model"], "Oracle (true CATE)": cv["oracle"],
                            "Random": cv["random"]}).melt("x", var_name="ranking", value_name="gain")
        names_q = ["Causal forest", "Oracle (true CATE)", "Random"]
        st.altair_chart(alt.Chart(qdf).mark_line(strokeWidth=2.2).encode(
            x=alt.X("x:Q", title="Fraction treated (ranked by predicted uplift)"), y=alt.Y("gain:Q", title="Cumulative IPW uplift gain"),
            color=alt.Color("ranking:N", scale=alt.Scale(domain=names_q, range=[COL[0], "#8a8a8a", "#191919"])),
            strokeDash=alt.StrokeDash("ranking:N")).properties(height=300), use_container_width=True)
        l, r = st.columns(2)
        with l:
            st.markdown("##### CATE distribution by segment (composite uplift value)")
            rows = []
            for seg, s in up["segments"].items():
                e = s["edges"]
                rows += [{"segment": seg, "value": (e[i] + e[i + 1]) / 2, "density": s["hist"][i] / max(s["n"], 1)} for i in range(len(s["hist"]))]
            line = alt.Chart(pd.DataFrame(rows)).mark_line(strokeWidth=2.2).encode(
                x=alt.X("value:Q", title="w3·τ_NDR + w2·τ_adopt"), y=alt.Y("density:Q", title="share"),
                color=alt.Color("segment:N", scale=alt.Scale(domain=list(up["segments"]), range=COL[:3]))).properties(height=260)
            zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#ec4647", strokeDash=[4, 3]).encode(x="x:Q")
            st.altair_chart(line + zero, use_container_width=True)
            show_df(pd.DataFrame([{"segment": k_, "accounts": v["n"], "mean value": round(v["mean"], 3),
                                        "Sure-Thing share": f"{v['share_sure_thing']:.0%}"} for k_, v in up["segments"].items()]),
                         use_container_width=True)
        with r:
            st.markdown("##### Persuadables vs Sure Things: discount-suppression threshold")
            ths = up["thresholds"]
            idx = st.slider("Suppression threshold (index)", 0, len(ths) - 1, min(range(len(ths)), key=lambda i: abs(ths[i]["threshold"])), key="thr_idx")
            row = ths[idx]
            st.markdown(f"**Threshold {row['threshold']:.2f}** → suppresses **{row['suppressed_share_pct']:.0f}%** of accounts · "
                        f"keeps **{row['positive_uplift_captured_pct']:.0f}%** of true positive uplift · "
                        f"avoids **{row['harmful_avoided_pct']:.0f}%** of harmful discounts")
            tdf = pd.DataFrame(ths).melt("threshold", ["suppressed_share_pct", "positive_uplift_captured_pct", "harmful_avoided_pct"], "metric", "pct")
            st.altair_chart(alt.Chart(tdf).mark_line(strokeWidth=2).encode(
                x="threshold:Q", y=alt.Y("pct:Q", title="%"), color=alt.Color("metric:N", scale=alt.Scale(range=COL[:3]))).properties(height=230),
                use_container_width=True)
        ps = up["persuadable_summary"]
        st.markdown("##### Persuadables · Lukewarm · Sure Things (held-out accounts)")
        show_df(pd.DataFrame([{"segment": k_, "share": f"{v['share']:.0%}", "mean predicted value": round(v["mean_pred_value"], 3),
                                    "mean TRUE value (oracle)": round(v["mean_true_value"], 3)} for k_, v in ps.items()]), use_container_width=True)
        st.caption("Sure Things (value ≤ 0) are excluded from the BUDGET_SAVER arm and get no hidden discount.")

# ================================================================== TAB 3
with tabs[2]:
    st.subheader("Contextual Bandit & Sparse Telemetry Lab")
    an = get("/api/v1/analytics")
    if not err_box(an):
        bd = an["bandit"]
        names = {"random": "Random", "epsilon_greedy": "Epsilon-greedy", "linucb": "LinUCB", "neural_ts": "Neural-TS"}
        k = st.columns(4)
        for c, key in zip(k, names):
            c.metric(f"{names[key]} cumulative regret", f"{bd['regret'][key]['final_cum_regret']:,.0f}")
        rdf = pd.DataFrame({names[kk]: v["curve"] for kk, v in bd["regret"].items()})
        rdf["round"] = [i * 12000 / (len(rdf) - 1) for i in range(len(rdf))]
        st.altair_chart(alt.Chart(rdf.melt("round", var_name="policy", value_name="regret")).mark_line(strokeWidth=2.2).encode(
            x=alt.X("round:Q", title="Round (cold start)"), y=alt.Y("regret:Q", title="Cumulative regret"),
            color=alt.Color("policy:N", scale=alt.Scale(domain=list(names.values()), range=["#8a8a8a", COL[3], COL[0], COL[1]]))).properties(height=300),
            use_container_width=True)
        l, r = st.columns(2)
        with l:
            st.markdown("##### Arm selection probabilities (Thompson) by segment")
            pdf = pd.DataFrame([{"segment": s_, "arm": ARMS[i], "prob": p} for s_, ps_ in bd["arm_probs_by_segment"].items() for i, p in enumerate(ps_)])
            st.altair_chart(alt.Chart(pdf).mark_bar().encode(
                y=alt.Y("segment:N", title=None), x=alt.X("prob:Q", stack="normalize", title="selection probability"),
                color=alt.Color("arm:N", scale=ARM_SCALE)).properties(height=200), use_container_width=True)
        with r:
            st.markdown("##### Exploration width: sparse vs dense telemetry (LinUCB)")
            rows = []
            for grp, v in bd["ucb_sparse_vs_dense"].items():
                for i, a in enumerate(ARMS):
                    rows.append({"group": grp, "arm": a, "mean": v["mean"][i], "lo": v["mean"][i] - v["alpha"] * v["std"][i],
                                 "hi": v["mean"][i] + v["alpha"] * v["std"][i], "std": v["std"][i]})
            ch = alt.Chart(pd.DataFrame(rows)).encode(x=alt.X("arm:N", sort=ARMS, title=None, axis=alt.Axis(labelAngle=-20)),
                                                       color=alt.Color("group:N", scale=alt.Scale(range=[COL[1], COL[0]])))
            st.altair_chart((ch.mark_rule(strokeWidth=3, opacity=0.8).encode(y=alt.Y("lo:Q", title="mean ± α·sd"), y2="hi:Q") +
                             ch.mark_point(filled=True, size=70).encode(y="mean:Q")).properties(height=230), use_container_width=True)
            ratio = sum(bd["ucb_sparse_vs_dense"]["Sparse telemetry"]["std"]) / max(sum(bd["ucb_sparse_vs_dense"]["Dense telemetry"]["std"]), 1e-9)
            st.caption(f"Sparse-telemetry accounts carry {ratio:.2f}× the posterior width of dense accounts → more exploration.")
        st.markdown("##### Policy quality on held-out contexts (vs oracle)")
        show_df(pd.DataFrame([{"policy": k_, "greedy agrees w/ oracle best arm": f"{v['greedy_oracle_agreement']:.1%}",
                                    "RMSE vs true μ": round(v["rmse_vs_oracle_mu"], 3),
                                    "true value of greedy policy": round(v["mean_true_value_greedy"], 3)} for k_, v in bd["policies"].items()]),
                     use_container_width=True)
        show_df(pd.DataFrame([{"policy": names[k_], "tail regret · sparse accts": round(v["tail_regret_sparse"], 3),
                                    "tail regret · dense accts": round(v["tail_regret_dense"], 3)} for k_, v in bd["regret"].items()]),
                     use_container_width=True)

# ================================================================== TAB 4
with tabs[3]:
    st.subheader("Off-Policy Evaluation & Margin Guardrails")
    om = get("/api/v1/ope_metrics")
    if not err_box(om):
        tab = pd.DataFrame(om["ope"]["table"])
        w = om["ope"]["reward_weights"]
        st.caption(f"Held-out logged events: {om['ope']['n_holdout']:,} · reward R = {w['w_margin']}·margin/\\$100 + {w['w_adopt']}·adopted + {w['w_ndr']}·NDR lift")
        long = []
        for _, r_ in tab.iterrows():
            for key, lab in (("ips", "IPS"), ("snips", "SNIPS"), ("dr", "Doubly Robust")):
                long.append({"policy": r_["policy"], "estimator": lab, "value": r_[key], "lo": r_[key + "_lo"], "hi": r_[key + "_hi"]})
        base = alt.Chart(pd.DataFrame(long)).encode(x=alt.X("policy:N", sort=list(tab.policy), title=None, axis=alt.Axis(labelAngle=-30)),
                                                     color=alt.Color("estimator:N", scale=alt.Scale(range=COL[:3])))
        pts = base.mark_point(filled=True, size=80).encode(y=alt.Y("value:Q", title="policy value (95% bootstrap CI)"))
        rules = base.mark_rule(strokeWidth=2).encode(y="lo:Q", y2="hi:Q")
        truth = alt.Chart(tab).mark_point(shape="diamond", color="#191919", size=110, filled=True).encode(
            x=alt.X("policy:N", sort=list(tab.policy)), y="true_value:Q")
        st.altair_chart((rules + pts + truth).properties(height=330), use_container_width=True)
        st.caption("Diamonds = oracle true value (known because the data is synthetic).")
        show = tab[["policy", "ips", "snips", "dr", "true_value", "ess"]].copy()
        show["DR 95% CI"] = [f"[{a:.2f}, {b_:.2f}]" for a, b_ in zip(tab.dr_lo, tab.dr_hi)]
        show_df(show.round(3), use_container_width=True)
        st.markdown("##### Margin-floor audit")
        ma = om["margin_audit"]
        show_df(pd.DataFrame([{"arm": k_, "bookings": v["n"], "min margin": f"{v['min'] * 100:.1f}%", "mean margin": f"{v['mean'] * 100:.1f}%",
                                    "floor violations": v["violations"]} for k_, v in ma["logged"].items()]), use_container_width=True)
        ea = om.get("engine_margin_audit")
        if ea:
            e = st.columns(4)
            e[0].metric("Engine bundles audited", ea["n_bundles"])
            e[1].metric("Margin-floor violations", ea["margin_floor_violations"])
            e[2].metric("Discount-range violations", ea["discount_range_violations"])
            e[3].metric("Policy-compliant share", f"{ea['policy_compliant_share']:.0%}")
        rec_log = om.get("recent_margin_audit") or []
        st.markdown("##### Live margin audit log (latest recommendations)")
        show_df(pd.DataFrame(rec_log).iloc[::-1] if rec_log else pd.DataFrame({"info": ["No live recommendations yet; run Tab 1."]}),
                     use_container_width=True)
        st.markdown("##### Per-arm reward distributions")
        pa = om["ope"]["per_arm_reward"]
        show_df(pd.DataFrame([{"arm": k_, "n": v["n"], "mean": round(v["mean"], 3), "sd": round(v["std"], 3),
                                    "p05": round(v["quantiles"]["0.05"], 2), "median": round(v["quantiles"]["0.5"], 2),
                                    "p95": round(v["quantiles"]["0.95"], 2), "conversion": f"{v['conversion_rate']:.1%}",
                                    "adoption": f"{v['adoption_rate']:.1%}"} for k_, v in pa.items()]), use_container_width=True)
        hd = []
        for k_, v in pa.items():
            e = v["edges"]
            hd += [{"arm": k_, "reward": (e[i] + e[i + 1]) / 2, "share": v["hist"][i] / v["n"]} for i in range(len(v["hist"]))]
        st.altair_chart(alt.Chart(pd.DataFrame(hd)).mark_line(strokeWidth=2).encode(
            x="reward:Q", y="share:Q", color=alt.Color("arm:N", scale=ARM_SCALE)).properties(height=240), use_container_width=True)

# ================================================================== TAB 5
with tabs[4]:
    st.subheader("VLM Chart Diagnostics & System Telemetry")
    tel = get("/api/v1/telemetry")
    if not err_box(tel):
        g = tel["gpu"]
        k = st.columns(5)
        k[0].metric("Device", tel["device"].upper())
        k[1].metric("GPU", g.get("name", "CPU only")[:22])
        k[2].metric("VRAM used / total", f"{g.get('vram_used_mb', 0):,} / {g.get('vram_total_mb', 0):,} MB")
        k[3].metric("Process VRAM", f"{g.get('vram_process_allocated_mb', 0):.0f} MB")
        k[4].metric("GPU utilisation", "n/a" if g.get("utilization_pct") is None else f"{g['utilization_pct']}%")
        llm = tel["llm"]
        st.write(f"**Qwen3-VL:** {'🟢 reachable' if llm['reachable'] else '🟠 offline → deterministic heuristic auditor / template pitch'} · "
                 f"`{llm['base_url']}` · probe {llm['latency_ms']} ms")
        bm = tel.get("benchmark") or {}
        if bm:
            st.markdown("##### Server-side latency benchmark (60 recommendations, warm)")
            show_df(pd.DataFrame(bm).T.round(1), use_container_width=True)
        if st.button("Run API latency benchmark (10 live calls)", key="run_bench"):
            lat = []
            for i in range(10):
                t0 = time.perf_counter()
                call("POST", "/api/v1/recommend_bundle", json={"account_id": f"ACC{i * 37 % 2500:05d}", "origin": "SFO", "destination": "TYO",
                                                               "trip_duration_days": 3 + i % 4, "party_size": 1 + i % 4, "use_llm_pitch": False})
                lat.append((time.perf_counter() - t0) * 1e3)
            s_ = pd.Series(lat)
            st.session_state["bench"] = {"mean": s_.mean(), "p50": s_.median(), "p95": s_.quantile(0.95), "max": s_.max()}
        if "bench" in st.session_state:
            b_ = st.session_state["bench"]
            for c, kk in zip(st.columns(4), ("mean", "p50", "p95", "max")):
                c.metric(f"Round-trip {kk}", f"{b_[kk]:.0f} ms")
        live = tel.get("live_latency_ms") or {}
        if live:
            st.markdown("##### Live latency since API start")
            show_df(pd.DataFrame(live).T.round(1), use_container_width=True)

    st.markdown("---")
    st.markdown("#### Multimodal chart audit")
    ch = get("/api/v1/charts")
    if not err_box(ch):
        if st.button("Run full chart audit", key="run_audit"):
            with st.spinner("Auditing charts..."):
                res, e_ = call("GET", "/api/v1/chart_audit", timeout=300)
            if e_:
                st.error(e_)
            else:
                st.session_state["audit"] = res
        notes = {}
        if "audit" in st.session_state:
            st.info(st.session_state["audit"]["executive_summary"])
            notes = {c["chart"]: c for c in st.session_state["audit"]["charts"]}
        pick = st.selectbox("Chart", ch["charts"], key="chart_pick")
        img, _e = call("GET", f"/api/v1/charts/{pick}")
        if img:
            st.image(img, use_column_width=True)
        if pick in notes:
            st.write(f"**Audit ({notes[pick]['source']}):** {notes[pick]['summary']}")
