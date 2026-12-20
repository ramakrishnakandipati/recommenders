import json, re
d = json.load(open("presentation/deck_data.json"))
FL = d["flows"]["flows"]
KEYS = ["warm_high", "warm_blend", "cold_start", "stock_pressure", "facet_conflict"]
NAMES = {"warm_high": "1 · Warm, strong", "warm_blend": "2 · Warm, thin", "cold_start": "3 · Cold-start",
         "stock_pressure": "4 · Stock pressure", "facet_conflict": "5 · Not equivalent"}
POL = ["Graph-only", "Content-only", "Hybrid", "Hybrid+XGBoost"]
def P(f, p): return FL[f]["overall"]["policies"][p]
def b(s, on): return "**%s**" % s if on else s

# ---------- per-flow, all-model tables
def flow_tables():
    out = []
    for f in KEYS:
        o = FL[f]["overall"]
        out.append("**%s** — %s events, %s positives\n" % (NAMES[f], format(o["n_events"], ","), format(o["n_positive"], ",")))
        out.append("| Policy | R@1 | R@3 | R@5 | R@10 | NDCG@5 | MRR | AEP@5 | CTR@3 | Cart-rec.@3 |\n|---|---|---|---|---|---|---|---|---|---|")
        cols = ["recall@1", "recall@3", "recall@5", "recall@10", "ndcg@5", "mrr", "aep@5", "ctr_replay@3", "cart_recovery_replay@3"]
        best = {c: max(P(f, p)[c] for p in POL) for c in cols}
        for p in POL:
            out.append("| %s | %s |" % (p, " | ".join(b("%.3f" % P(f, p)[c], abs(P(f, p)[c] - best[c]) < 1e-9) for c in cols)))
        out.append("")
    return "\n".join(out)

def lift_table():
    rows = ["| Flow | Graph-only | Content-only | Hybrid | Hybrid+XGB | Best single signal | Lift of Hybrid+XGB over it | XGB over Hybrid |", "|---|---|---|---|---|---|---|---|"]
    for f in KEYS:
        r = [P(f, p)["recall@5"] for p in POL]
        bs = max(r[0], r[1]); lift = 100 * (r[3] / bs - 1)
        rows.append("| %s | %.3f | %.3f | %.3f | **%.3f** | %.3f (%s) | %+.0f%% (%+.1f pt) | %+.1f pt |" % (
            NAMES[f], *r, bs, "graph" if r[0] >= r[1] else "content", lift, 100 * (r[3] - bs), 100 * (r[3] - r[2])))
    return "\n".join(rows)

def winners():
    mets = [("recall@1", "R@1"), ("recall@5", "R@5"), ("ndcg@5", "NDCG@5"), ("mrr", "MRR"), ("ctr_replay@3", "CTR@3"), ("cart_recovery_replay@3", "Cart-rec.@3")]
    rows = ["| Flow | " + " | ".join(m[1] for m in mets) + " |", "|---|" + "---|" * len(mets)]
    for f in KEYS:
        cells = []
        for m, _ in mets:
            v = [P(f, p)[m] for p in POL]; order = sorted(range(4), key=lambda i: -v[i])
            cells.append("%s (+%.1f pt)" % (POL[order[0]], 100 * (v[order[0]] - v[order[1]])))
        rows.append("| %s | %s |" % (NAMES[f], " | ".join(cells)))
    return "\n".join(rows)

def shap():
    s = sorted(d["xgb"]["shap_mean_abs"].items(), key=lambda kv: -kv[1])
    return "\n".join(["| Rank | Feature | mean abs SHAP |", "|---|---|---|"] + ["| %d | `%s` | %.3f |" % (i + 1, k, v) for i, (k, v) in enumerate(s)])

def sig(s, k):
    return s
exec(open("presentation/_readme_text.py", encoding="utf-8").read())
