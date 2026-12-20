// Sections 4-6: overall metrics, flow-level metrics (model comparison across flows), stage-level metrics.
const L = require("./lib.js");
const { pres, D, C, T, bullets, card, stat, pill, note, pic, table, barChart, lineChart, badge, f2, f3, pc, P, state, ASSET, OUTP, FH, FL, FP, POL_ORDER, POLC, FLOW_KEYS, FLOW_SHORT, heat } = L;
const { divider } = require("./s1_intro.js");

const PCOL = POL_ORDER.map((p) => POLC[p]);
const best = (vals) => vals.indexOf(Math.max(...vals));
const cw = D.summary.cold_vs_warm;
const lift = (f, k = "recall@5") => FP(f, "Hybrid+XGBoost", k) / Math.max(FP(f, "Graph-only", k), FP(f, "Content-only", k)) - 1;

function stageRows(ov) {
  const rows = [["Stage", "Median size", "Target kept", "Equivalent", "Ranking metrics"]];
  ov.stages.forEach((s) => rows.push([s.label.replace(/ \(.*\)/, ""), Math.round(s.median_size), pc(s.target_retention, 1), pc(s.equivalence_precision, 1), "–"]));
  const rk = (p) => "R@1 " + f3(ov.policies[p]["recall@1"]) + " · R@5 " + f3(ov.policies[p]["recall@5"]) + " · NDCG@5 " + f3(ov.policies[p]["ndcg@5"]) + " · MRR " + f3(ov.policies[p].mrr);
  rows.push(["5 · α-fusion ranking", "–", "–", "–", rk("Hybrid")]);
  rows.push(["6 · XGBoost re-rank", "–", "–", "–", rk("Hybrid+XGBoost")]);
  const x = ov.policies["Hybrid+XGBoost"];
  rows.push(["7 · Presented top-5", "5", "–", pc(x["aep@5"], 0), "CTR@3 " + pc(x["ctr_replay@3"], 1) + " · cart-rec@3 " + pc(x["cart_recovery_replay@3"], 1)]);
  return rows;
}

module.exports = async function () {
  // ================================================================= SECTION 4: OVERALL
  divider(4, "Overall metrics", "Held-out sessions: 10,622 events, 4,182 positives (recovered switch targets)", ["Metric definitions", "Policy comparison", "Recall@K", "Cold vs warm", "History tiers", "Categories", "Nodes", "Ranker diagnostics", "Latency"]);

  let s = L.content("How to read the metrics");
  const defs = [["Recall@K", "share of recovered switch targets that appear in the top-K list", "target"], ["NDCG@K", "same hit, but earlier ranks score more (1 / log₂(rank+1))", "sort"],
    ["MRR", "mean of 1 / rank of the recovered target (0 if not retrieved)", "route"], ["AEP@K", "Attribute-Equivalence Precision: share of the top-K that satisfy the source's hard facets", "shield"],
    ["Replay CTR@3", "share of events whose clicked SKU is inside the top-3 list", "eye"], ["Replay cart-recovery@3", "share of events whose recovering SKU is inside the top-3 list", "cart"],
    ["Target retention", "share of recovered targets still in the candidate set after a stage", "filter"], ["Equivalence precision", "share of a candidate set that satisfies the source's hard facets", "check"]];
  defs.forEach((d, i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.4 + Math.floor(i / 2) * 1.25;
    badge(s, d[2], x, y + 0.05, 0.55, i < 6 ? C.BLUE : C.GREEN);
    T(s, d[0], { x: x + 0.7, y, w: 5.2, h: 0.32, fontSize: 14.5, bold: true, color: C.NAVY });
    T(s, d[1], { x: x + 0.7, y: y + 0.34, w: 5.2, h: 0.75, fontSize: 12, color: C.MUTED });
  });
  note(s, "A positive is a held-out event whose switch was accepted and recovered the cart. Self-normalised IPS (SNIPS) with logged propensities is kept in the JSON but masked below 30 supporting events, so the headline uses replay CTR / cart-recovery.", 6.4);

  s = L.content("Overall comparison of the four policies");
  const mk = ["recall@1", "recall@3", "recall@5", "recall@10", "ndcg@5", "mrr", "aep@5", "ctr_replay@3", "cart_recovery_replay@3"];
  const hdr = ["Policy", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "NDCG@5", "MRR", "AEP@5", "CTR@3", "Cart-rec.@3"];
  const rows = [hdr];
  POL_ORDER.forEach((p) => rows.push([{ text: p, options: { color: POLC[p] } }].concat(mk.map((k) => {
    const vals = POL_ORDER.map((q) => P(q, k)), isB = P(p, k) >= Math.max(...vals) - 1e-9;
    return { text: f3(P(p, k)), options: { bold: isB, fill: { color: isB ? "D5F0E4" : C.WHITE } } };
  }))));
  table(s, rows, { x: 0.6, y: 1.45, w: 12.1, colW: [2.3, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1], fs: 13, rowH: 0.62, zebra: false });
  const g = P("Graph-only", "recall@5"), x = P("Hybrid+XGBoost", "recall@5");
  stat(s, 0.6, 4.85, 2.9, 1.5, "+" + (100 * (x / g - 1)).toFixed(0) + "%", "Recall@5, Hybrid+XGB vs Graph-only", C.VIOLET, { valSize: 30, labSize: 11 });
  stat(s, 3.7, 4.85, 2.9, 1.5, "+" + (100 * (P("Hybrid+XGBoost", "ndcg@5") / P("Graph-only", "ndcg@5") - 1)).toFixed(0) + "%", "NDCG@5, Hybrid+XGB vs Graph-only", C.VIOLET, { valSize: 30, labSize: 11 });
  stat(s, 6.8, 4.85, 2.9, 1.5, "×" + (x / P("Content-only", "recall@5")).toFixed(1), "Recall@5, Hybrid+XGB vs Content-only", C.ORANGE, { valSize: 30, labSize: 11 });
  stat(s, 9.9, 4.85, 2.8, 1.5, "+" + (100 * (x - P("Hybrid", "recall@5"))).toFixed(1) + " pt", "XGBoost over the fusion score", C.GREEN, { valSize: 30, labSize: 11 });
  note(s, "Green = best in column. AEP@5 of 1.000 for the hybrids is by construction (guardrails); it measures what the unguarded baselines would show.", 6.55);

  s = L.content("Recall@K and NDCG@K across K = 1, 3, 5, 10");
  const ks = ["1", "3", "5", "10"];
  lineChart(s, POL_ORDER.map((p) => ({ name: p, labels: ks.map((k) => "K=" + k), values: ks.map((k) => P(p, "recall@" + k)) })), { x: 0.6, y: 1.4, w: 6.0, h: 4.9, colors: PCOL, legend: true, title: "Recall@K", max: 1.0, showValue: false, axFmt: "0.0" });
  lineChart(s, POL_ORDER.map((p) => ({ name: p, labels: ks.map((k) => "K=" + k), values: ks.map((k) => P(p, "ndcg@" + k)) })), { x: 6.8, y: 1.4, w: 5.9, h: 4.9, colors: PCOL, legend: true, title: "NDCG@K", max: 1.0, showValue: false, axFmt: "0.0" });
  note(s, "Hybrid+XGBoost leads at every K. By K = 10 it reaches Recall " + f3(P("Hybrid+XGBoost", "recall@10")) + " versus " + f3(P("Graph-only", "recall@10")) + " for graph-only; the gap is widest at K = 3–5, where the shopper actually looks.", 6.45);

  s = L.content("Cold-start versus warm SKUs");
  const segs = ["cold", "warm"];
  barChart(s, POL_ORDER.map((p) => ({ name: p, labels: ["cold-start (N = 0)", "warm (N > 0)"], values: segs.map((g2) => cw[g2][p]["recall@5"]) })), { x: 0.6, y: 1.4, w: 6.0, h: 4.4, colors: PCOL, legend: true, title: "Recall@5", max: 0.9, axFmt: "0.0" });
  barChart(s, POL_ORDER.map((p) => ({ name: p, labels: ["cold-start (N = 0)", "warm (N > 0)"], values: segs.map((g2) => cw[g2][p]["cart_recovery_replay@3"]) })), { x: 6.8, y: 1.4, w: 5.9, h: 4.4, colors: PCOL, legend: true, title: "Cart-recovery@3 (replay)", max: 0.35, axFmt: "0.00" });
  const cl = cw.cold, bl = Math.max(cl["Graph-only"]["recall@5"], cl["Content-only"]["recall@5"]);
  note(s, "Cold-start: " + f3(cl["Hybrid+XGBoost"]["recall@5"]) + " vs best single-signal baseline " + f3(bl) + " (+" + (100 * (cl["Hybrid+XGBoost"]["recall@5"] / bl - 1)).toFixed(0) + "%). Warm: the hybrid is only +" + (100 * (cw.warm["Hybrid+XGBoost"]["recall@5"] - cw.warm["Graph-only"]["recall@5"])).toFixed(1) + " pt over graph-only. Most of the cold-start gain is the hard-facet guardrails, not CLIP alone.", 6.0, C.INK);

  s = L.content("Metrics by amount of behavioural history");
  const tiers = ["cold (N=0)", "low (1-4)", "mid (5-24)", "high (25+)"];
  const sl = D.slices.cold_start_tier;
  const tl = tiers.map((t) => t + "  n=" + sl[t]["Hybrid+XGBoost"].n_positive);
  barChart(s, POL_ORDER.map((p) => ({ name: p, labels: tl, values: tiers.map((t) => sl[t][p]["recall@5"]) })), { x: 0.6, y: 1.4, w: 7.4, h: 4.9, colors: PCOL, legend: true, title: "Recall@5 by N_i tier (n = positives)", max: 0.9, axFmt: "0.0", dlSize: 9, catSize: 10.5 });
  table(s, [["Tier", "α range", "XGB R@5", "XGB NDCG@5", "XGB MRR"]].concat(tiers.map((t, i) => [t, ["0", "0.06–0.25", "0.25–0.62", "≥ 0.62"][i], f3(sl[t]["Hybrid+XGBoost"]["recall@5"]), f3(sl[t]["Hybrid+XGBoost"]["ndcg@5"]), f3(sl[t]["Hybrid+XGBoost"].mrr)])),
    { x: 8.2, y: 1.5, w: 4.5, colW: [1.2, 1.0, 0.75, 0.8, 0.75], fs: 10.5, rowH: 0.45 });
  T(s, "Graph-only improves steadily with history (0.03 → 0.69); Content-only does not. The hybrid is flat across tiers because it adapts α, which is the point of the design.", { x: 8.2, y: 4.05, w: 4.5, h: 1.8, fontSize: 13, color: C.INK });

  s = L.content("Recall@5 by category (leaf)");
  const cats = Object.keys(D.slices.category).sort();
  const crow = [["Category", "Graph", "Content", "Hybrid", "Hybrid+XGB", "XGB NDCG@5", "XGB MRR", "Positives"]];
  cats.forEach((c) => {
    const v = D.slices.category[c];
    crow.push([c.replace(/_/g, " ")].concat(POL_ORDER.map((p) => ({ text: f3(v[p]["recall@5"]), options: { fill: { color: heat(v[p]["recall@5"], 0.1, 0.85, p === "Hybrid+XGBoost" ? "B7A9F4" : "9AD9C0") } } })))
      .concat([f3(v["Hybrid+XGBoost"]["ndcg@5"]), f3(v["Hybrid+XGBoost"].mrr), String(v["Hybrid+XGBoost"].n_positive)]));
  });
  table(s, crow, { x: 0.6, y: 1.4, w: 12.1, colW: [2.6, 1.3, 1.3, 1.3, 1.6, 1.5, 1.2, 1.3], fs: 12.5, rowH: 0.5, zebra: false });
  const winsAll = cats.every((c) => ["Graph-only", "Content-only"].every((b) => D.slices.category[c]["Hybrid+XGBoost"]["recall@5"] > D.slices.category[c][b]["recall@5"]));
  note(s, (winsAll ? "Hybrid+XGBoost beats both single-signal baselines in all " + cats.length + " categories. " : "") + "Positives per leaf range from " + Math.min(...cats.map((c) => D.slices.category[c]["Hybrid+XGBoost"].n_positive)) + " to " + Math.max(...cats.map((c) => D.slices.category[c]["Hybrid+XGBoost"].n_positive)) + ".", 6.55);

  s = L.content("Recall@5 by fulfilment node");
  const nodes = Object.keys(D.slices.fulfillment_node).sort();
  barChart(s, POL_ORDER.map((p) => ({ name: p, labels: nodes, values: nodes.map((n) => D.slices.fulfillment_node[n][p]["recall@5"]) })), { x: 0.6, y: 1.4, w: 7.6, h: 4.9, colors: PCOL, legend: true, title: "Recall@5 per node", max: 0.9, axFmt: "0.0", dlSize: 9, catSize: 10 });
  table(s, [["Node", "Positives", "XGB R@5", "XGB AEP@5", "CTR@3"]].concat(nodes.map((n) => { const v = D.slices.fulfillment_node[n]["Hybrid+XGBoost"]; return [n, String(v.n_positive), f3(v["recall@5"]), f3(v["aep@5"]), f3(v["ctr_replay@3"])]; })),
    { x: 8.4, y: 1.5, w: 4.3, colW: [1.55, 0.75, 0.7, 0.7, 0.6], fs: 10.5, rowH: 0.45 });
  T(s, "Stores and warehouses show the same ordering of policies: stock is evaluated per node, so each node has its own eligible pool, and results stay consistent across all five.", { x: 8.4, y: 4.45, w: 4.3, h: 1.5, fontSize: 12.5, color: C.INK });

  s = L.content("Ranker diagnostics: training curve and calibration");
  pic(s, OUTP("plots", "xgb_training_learning_curve.png"), 0.6, 1.35, 6.0, 3.6, { frame: true });
  pic(s, OUTP("plots", "calibration_reliability_curve.png"), 6.8, 1.35, 5.9, 3.6, { frame: true });
  const xg = D.xgb;
  stat(s, 0.6, 5.2, 2.9, 1.3, String(xg.best_round), "best round (of " + xg.rounds_trained + ")", C.VIOLET, { valSize: 26 }); stat(s, 3.7, 5.2, 2.9, 1.3, f3(xg.test.auc), "test AUC", C.VIOLET, { valSize: 26 });
  stat(s, 6.8, 5.2, 2.9, 1.3, f3(xg.test.aucpr), "test AUCPR vs base " + f3(xg.test.base_rate), C.VIOLET, { valSize: 26, labSize: 10.5 }); stat(s, 9.9, 5.2, 2.8, 1.3, xg.test.ece.toFixed(4) + " / " + xg.test.brier.toFixed(4), "ECE / Brier score", C.GREEN, { valSize: 22, labSize: 10.5 });

  s = L.content("Latency and compute footprint");
  const lt = D.latency.stages_ms, lab = { faiss_ms: "FAISS content search", graph_ms: "graph row lookup", filter_ms: "guardrail filter", features_ms: "feature build", xgb_ms: "XGBoost scoring", badges_ms: "badges", total_ms: "retrieval total", vlm_rationale_ms: "Qwen3-VL rationale batch" };
  table(s, [["Stage", "p50 (ms)", "p95 (ms)", "p99 (ms)", "mean (ms)"]].concat(Object.keys(lab).map((k) => [lab[k], lt[k].p50.toFixed(2), lt[k].p95.toFixed(2), lt[k].p99.toFixed(2), lt[k].mean.toFixed(2)].map((v, i) => (k === "total_ms" && i ? { text: v, options: { bold: true } } : v)))),
    { x: 0.6, y: 1.4, w: 7.2, colW: [2.9, 1.1, 1.1, 1.1, 1.0], fs: 11.5, rowH: 0.45 });
  const ft = [["CLIP encode", D.encoder.seconds.toFixed(1) + " s · " + Math.round(D.encoder.vram_peak_mb) + " MB VRAM"], ["Graph build", D.graph.seconds + " s on CUDA"], ["XGBoost train", xg.seconds.toFixed(1) + " s, device cuda"], ["Full pipeline", Object.values(D.stage_seconds).reduce((a, b) => a + b, 0).toFixed(0) + " s"], ["Hardware", D.env.gpu + " · " + Math.round(D.env.vram_total_mb / 1024) + " GB"]];
  ft.forEach((r, i) => { T(s, r[0], { x: 8.2, y: 1.45 + i * 0.62, w: 1.9, h: 0.5, fontSize: 12.5, bold: true, color: C.NAVY, valign: "middle" }); T(s, r[1], { x: 10.1, y: 1.45 + i * 0.62, w: 2.6, h: 0.5, fontSize: 12, color: C.MUTED, valign: "middle" }); });
  note(s, "Measured on one host with the 30B VLM resident in the same 24 GB GPU; retrieval stays in single-digit milliseconds at p50.", 5.5);

  // ================================================================= SECTION 5: FLOW-LEVEL
  divider(5, "Flow-level metrics", "Five shopper situations, all four models compared in each", ["Flow definitions", "Model comparison across flows", "Full metric tables", "Lift", "One slide per flow", "Who wins where"]);

  s = L.content("Five flows: five ways the system is stressed");
  table(s, [["Flow", "Population rule (held-out events)", "Routing / what it tests", "Events", "Positives"]].concat(FLOW_KEYS.map((f, i) => [(i + 1) + " · " + FL(f).title.split(" · ")[1], FL(f).rule, FL(f).what, FL(f).overall.n_events.toLocaleString("en-US"), FL(f).overall.n_positive.toLocaleString("en-US")])),
    { x: 0.6, y: 1.4, w: 12.1, colW: [2.5, 3.2, 4.4, 1.0, 1.0], fs: 11, align: ["left", "left", "left", "center", "center"], rowH: 0.72 });
  note(s, "Populations overlap by design (for example a cold-start event can also be under stock pressure). Stock-pressure threshold: ≥ " + pc(D.flows.protocol.stock_pressure_threshold, 0) + " of facet-compatible alternatives out of stock at the node.", 6.45);

  s = L.content("Model comparison across flows: Recall@5");
  barChart(s, POL_ORDER.map((p) => ({ name: p, labels: FLOW_KEYS.map((f) => FLOW_SHORT[f]), values: FLOW_KEYS.map((f) => FP(f, p, "recall@5")) })), { x: 0.6, y: 1.4, w: 8.2, h: 5.0, colors: PCOL, legend: true, title: "Recall@5 per flow and policy", max: 0.9, axFmt: "0.0", dlSize: 9, catSize: 11 });
  T(s, "What stands out", { x: 9.1, y: 1.45, w: 3.6, h: 0.4, fontSize: 16, bold: true, color: C.NAVY, fontFace: FH });
  bullets(s, [
    "Graph-only is competitive only where history is deep (flows 1, 4, 5) and collapses at N = 0 (0.030).",
    "Content-only never leads, but is the only baseline that works cold (0.233).",
    "Hybrid+XGBoost is best in every flow; the margin over graph-only grows from +0.6 pt (flow 1) to +63 pt (flow 3).",
  ], { x: 9.1, y: 1.95, w: 3.6, h: 4.2, fontSize: 12.5, gap: 8 });

  // full tables across flows
  const flowTable = (s2, flows, y, rowH) => {
    const H = ["Flow", "Policy", "R@1", "R@3", "R@5", "R@10", "NDCG@5", "MRR", "AEP@5", "CTR@3", "CRR@3"];
    const ks2 = ["recall@1", "recall@3", "recall@5", "recall@10", "ndcg@5", "mrr", "aep@5", "ctr_replay@3", "cart_recovery_replay@3"];
    const rows2 = [H.map((h) => ({ text: h, options: { bold: true, color: C.WHITE, fill: { color: C.NAVY }, align: "center", fontFace: L.FB, fontSize: 11, valign: "middle" } }))];
    flows.forEach((f) => {
      POL_ORDER.forEach((p, pi) => {
        const row = [];
        if (pi === 0) row.push({ text: FL(f).title.replace(/^Flow (\d) · /, "$1 · "), options: { rowspan: 4, bold: true, color: C.NAVY, fill: { color: C.LIGHT }, fontFace: L.FB, fontSize: 11, valign: "middle", align: "left" } });
        row.push({ text: p, options: { color: POLC[p], bold: true, fontFace: L.FB, fontSize: 11, align: "left", valign: "middle", fill: { color: C.WHITE } } });
        ks2.forEach((k) => { const isB = FP(f, p, k) >= Math.max(...POL_ORDER.map((q) => FP(f, q, k))) - 1e-9; row.push({ text: f3(FP(f, p, k)), options: { bold: isB, fontFace: L.FB, fontSize: 11, align: "center", valign: "middle", fill: { color: isB ? "D5F0E4" : C.WHITE } } }); });
        rows2.push(row);
      });
    });
    s2.addTable(rows2, { x: 0.6, y, w: 12.1, colW: [2.5, 1.6, 0.72, 0.72, 0.72, 0.78, 0.85, 0.72, 0.78, 0.72, 0.72], rowH, border: { type: "solid", pt: 0.5, color: "DCE2E9" }, margin: [0.02, 0.06, 0.02, 0.06] });
  };
  s = L.content("All metrics, all models: flows 1–3");
  flowTable(s, FLOW_KEYS.slice(0, 3), 1.35, 0.36);
  note(s, "Green = best policy per metric within a flow. R = Recall, CTR@3 / CRR@3 = replay click-through and cart-recovery at 3.", 6.7);
  s = L.content("All metrics, all models: flows 4–5");
  flowTable(s, FLOW_KEYS.slice(3), 1.35, 0.4);
  T(s, "Stock pressure and facet conflict are where the guardrails do the heavy lifting: in flow 5 the unguarded content-only policy reaches Recall@5 of just " + f3(FP("facet_conflict", "Content-only", "recall@5")) + " with AEP@5 " + f3(FP("facet_conflict", "Content-only", "aep@5")) + ", against " + f3(FP("facet_conflict", "Hybrid+XGBoost", "recall@5")) + " and 1.000 for Hybrid+XGBoost.", { x: 0.6, y: 5.35, w: 12.1, h: 1.0, fontSize: 14, color: C.INK });

  s = L.content("Lift per flow: against the best baseline and from the ranker");
  barChart(s, [{ name: "Recall@5 lift vs best single-signal baseline (%)", labels: FLOW_KEYS.map((f) => FLOW_SHORT[f]), values: FLOW_KEYS.map((f) => 100 * lift(f)) }], { x: 0.6, y: 1.4, w: 6.0, h: 4.6, colors: [C.VIOLET], fmt: "0", title: "Hybrid+XGB vs best of Graph / Content, Recall@5 (%)", axFmt: "0", max: 200 });
  barChart(s, [{ name: "Recall@5", labels: FLOW_KEYS.map((f) => FLOW_SHORT[f]), values: FLOW_KEYS.map((f) => 100 * (FP(f, "Hybrid+XGBoost", "recall@5") - FP(f, "Hybrid", "recall@5"))) },
    { name: "NDCG@5", labels: FLOW_KEYS.map((f) => FLOW_SHORT[f]), values: FLOW_KEYS.map((f) => 100 * (FP(f, "Hybrid+XGBoost", "ndcg@5") - FP(f, "Hybrid", "ndcg@5"))) }], { x: 6.8, y: 1.4, w: 5.9, h: 4.6, colors: [C.VIOLET, C.GRAY], legend: true, fmt: "0.0", title: "XGBoost over the fusion score (points)", axFmt: "0", max: 8 });
  note(s, "Lift over the best single signal is biggest in the cold-start flow (+183%). The ranker's own contribution is 1–7 points of Recall@5, largest where evidence is thin (flows 2 and 3).", 6.2, C.INK);

  FLOW_KEYS.forEach((f, i) => {
    const F = FL(f), ov = F.overall;
    s = L.content("Flow " + (i + 1) + " · " + F.title.split(" · ")[1].replace(", strong behavioural evidence", ", strong evidence").replace(" (blended)", ""));
    table(s, stageRows(ov), { x: 0.6, y: 1.35, w: 7.2, colW: [1.75, 0.8, 0.8, 0.9, 2.95], fs: 10.5, rowH: 0.44, align: ["left", "center", "center", "center", "left"] });
    barChart(s, POL_ORDER.map((p) => ({ name: p, labels: ["Recall@1", "Recall@5", "NDCG@5", "MRR"], values: ["recall@1", "recall@5", "ndcg@5", "mrr"].map((k) => FP(f, p, k)) })), { x: 8.0, y: 1.3, w: 4.7, h: 3.7, colors: PCOL, legend: true, max: 0.95, axFmt: "0.0", dlSize: 8.5, catSize: 10, title: "Four models, this flow", fmt: "0.00" });
    T(s, F.rule, { x: 0.6, y: 5.55, w: 7.2, h: 0.45, fontSize: 13, bold: true, color: C.NAVY });
    T(s, F.what, { x: 0.6, y: 6.0, w: 7.2, h: 0.75, fontSize: 12.5, color: C.MUTED });
    const ex = F.examples.map((e) => e.trace.title + " (α " + e.trace.alpha.toFixed(2) + ", pool " + e.trace.pool_size + " → " + e.trace.n_eligible + ")");
    card(s, 8.0, 5.15, 4.7, 1.55, { title: ov.n_events.toLocaleString("en-US") + " events · " + ov.n_positive.toLocaleString("en-US") + " positives", body: "Examples: " + ex.join(";  "), fill: C.PALEB, bodySize: 10.5, titleSize: 13 });
  });

  s = L.content("Who wins where: the best model per flow and metric");
  const mets = [["recall@1", "Recall@1"], ["recall@5", "Recall@5"], ["ndcg@5", "NDCG@5"], ["mrr", "MRR"], ["ctr_replay@3", "CTR@3"], ["cart_recovery_replay@3", "CRR@3"]];
  const wr = [["Flow"].concat(mets.map((m) => m[1]))];
  FLOW_KEYS.forEach((f, i) => wr.push([(i + 1) + " · " + FLOW_SHORT[f]].concat(mets.map((m) => {
    const v = POL_ORDER.map((p) => FP(f, p, m[0])), b = best(v), srt = v.slice().sort((a, c) => c - a);
    return { text: POL_ORDER[b].replace("Hybrid+XGBoost", "Hybrid+XGB") + "  (+" + (100 * (srt[0] - srt[1])).toFixed(1) + ")", options: { color: POLC[POL_ORDER[b]], bold: true } };
  }))));
  table(s, wr, { x: 0.6, y: 1.45, w: 12.1, colW: [2.2, 1.65, 1.65, 1.65, 1.65, 1.65, 1.65], fs: 11.5, rowH: 0.62 });
  let wins = 0, tot = 0; const exc = [];
  FLOW_KEYS.forEach((f, i2) => mets.forEach((m) => { tot += 1; const v = POL_ORDER.map((p) => FP(f, p, m[0])); const bp = POL_ORDER[best(v)]; if (bp === "Hybrid+XGBoost") wins += 1; else exc.push(m[1] + " in flow " + (i2 + 1) + " (" + bp + ", by " + (100 * (Math.max(...v) - v[3])).toFixed(1) + " pt)"); }));
  card(s, 0.6, 5.3, 12.1, 1.3, { title: "Reading it", body: "Hybrid+XGBoost wins " + wins + " of " + tot + " cells" + (exc.length ? "; the exception" + (exc.length > 1 ? "s are " : " is ") + exc.join(", ") : "") + ". The number in brackets is the margin over the runner-up in points: thin in flow 1, where graph-only is a strong rival, and large in the cold-start and facet-conflict flows.", fill: C.PALEV, bodySize: 12.5 });

  // ================================================================= SECTION 6: STAGE-LEVEL
  divider(6, "Stage-level metrics", "What each pipeline stage does to the candidate set and to ranking quality", ["Set-size funnel", "Retention and equivalence", "Ranking stages", "Worked example", "Reading stage metrics"]);

  s = L.content("Stage funnel: median candidate-set size per flow");
  const stg = ["pool", "facets", "stock", "price"], sl2 = ["1 · pool (FAISS ∪ graph)", "2 · same leaf + hard facets", "3 · node stock ≥ 2", "4 · price cap (eligible)"];
  barChart(s, stg.map((k, j) => ({ name: sl2[j], labels: FLOW_KEYS.map((f) => FLOW_SHORT[f]), values: FLOW_KEYS.map((f) => FL(f).overall.stages[j].median_size) })), { x: 0.6, y: 1.4, w: 8.4, h: 5.0, colors: ["B9D6F7", "6AABF1", "257DE0", "0E3D7E"], legend: true, fmt: "0", title: "Median set size after each stage", axFmt: "0", dlSize: 9, catSize: 11 });
  bullets(s, ["The pool is always ≈ 300 (FAISS top-300 plus graph neighbours).", "Hard facets remove the most: 299 → " + FL("cold_start").overall.stages[1].median_size.toFixed(0) + " in the cold-start flow.", "Stock and price trim a further third; a shopper sees the best 5 of 14–33 eligible items.", "Stock-pressure events keep more facet-compatible items (66) but lose half of them to stock."], { x: 9.3, y: 1.5, w: 3.4, h: 4.8, fontSize: 12.5, gap: 8 });

  s = L.content("Retention and equivalence precision at every stage");
  const rr = [["Flow", "Kept · pool", "facets", "stock", "price", "Equiv. · pool", "facets", "stock", "price"]];
  FLOW_KEYS.forEach((f, i) => { const st2 = FL(f).overall.stages; rr.push([(i + 1) + " · " + FLOW_SHORT[f]].concat(st2.map((x) => ({ text: pc(x.target_retention, 1), options: { fill: { color: heat(x.target_retention, 0.95, 1.0) } } }))).concat(st2.map((x) => ({ text: pc(x.equivalence_precision, 1), options: { fill: { color: heat(x.equivalence_precision, 0, 1, "9DC8F7") } } })))); });
  table(s, rr, { x: 0.6, y: 1.45, w: 12.1, colW: [2.4, 1.2, 1.1, 1.1, 1.1, 1.3, 1.3, 1.3, 1.3], fs: 12.5, rowH: 0.6, zebra: false });
  card(s, 0.6, 5.2, 5.9, 1.4, { title: "Target retention ≈ 98–100%", body: "Switch targets were generated compatible and in stock, so only the price cap loses any (0.8–2.2%).", fill: C.PALEG, bodySize: 12 });
  card(s, 6.8, 5.2, 5.9, 1.4, { title: "Equivalence precision 12–21% → 100%", body: "The raw pool is mostly look-alikes that break a hard attribute; the facet stage fixes that completely.", fill: C.PALEB, bodySize: 12 });

  s = L.content("Ranking stages: what α-fusion and XGBoost each add");
  const rrw = [["Flow", "Fusion R@5", "XGB R@5", "Δ pt", "Fusion NDCG@5", "XGB NDCG@5", "Δ pt", "Fusion MRR", "XGB MRR", "Δ pt"]];
  FLOW_KEYS.forEach((f, i) => { const r = [(i + 1) + " · " + FLOW_SHORT[f]]; ["recall@5", "ndcg@5", "mrr"].forEach((k) => { const a = FP(f, "Hybrid", k), b = FP(f, "Hybrid+XGBoost", k); r.push(f3(a), f3(b), { text: (b - a >= 0 ? "+" : "") + (100 * (b - a)).toFixed(1), options: { bold: true, color: b - a >= 0 ? C.GREEN : C.RED } }); }); rrw.push(r); });
  table(s, rrw, { x: 0.6, y: 1.4, w: 12.1, colW: [2.2, 1.1, 1.0, 0.9, 1.35, 1.25, 0.9, 1.15, 1.05, 0.9], fs: 11.5, rowH: 0.5 });
  barChart(s, ["recall@5", "ndcg@5", "mrr"].map((k, j) => ({ name: ["Recall@5", "NDCG@5", "MRR"][j], labels: FLOW_KEYS.map((f) => FLOW_SHORT[f]), values: FLOW_KEYS.map((f) => 100 * (FP(f, "Hybrid+XGBoost", k) - FP(f, "Hybrid", k))) })), { x: 0.6, y: 4.5, w: 12.1, h: 2.3, colors: [C.VIOLET, C.GRAY, C.AQUA], legend: true, fmt: "0.0", axFmt: "0", dlSize: 9, max: 8, extra: { legendPos: "r" } });

  const e1 = FL("cold_start").examples[0], e2 = FL("cold_start").examples[1];
  s = L.content("Worked example: stage metrics for two cold-start SKUs");
  const wrows = [["Stage", e1.trace.title + "\nsize / kept / equiv", e2.trace.title + "\nsize / kept / equiv"]];
  e1.metrics.stages.forEach((st2, i) => { const o = e2.metrics.stages[i]; wrows.push([st2.label.replace(/ \(.*\)/, ""), Math.round(st2.median_size) + "  /  " + pc(st2.target_retention, 0) + "  /  " + pc(st2.equivalence_precision, 0), Math.round(o.median_size) + "  /  " + pc(o.target_retention, 0) + "  /  " + pc(o.equivalence_precision, 0)]); });
  ["Hybrid", "Hybrid+XGBoost"].forEach((p, i) => wrows.push([["5 · α-fusion ranking", "6 · XGBoost re-rank"][i], "R@5 " + f3(e1.metrics.policies[p]["recall@5"]) + " · NDCG@5 " + f3(e1.metrics.policies[p]["ndcg@5"]) + " · MRR " + f3(e1.metrics.policies[p].mrr), "R@5 " + f3(e2.metrics.policies[p]["recall@5"]) + " · NDCG@5 " + f3(e2.metrics.policies[p]["ndcg@5"]) + " · MRR " + f3(e2.metrics.policies[p].mrr)]));
  table(s, wrows, { x: 0.6, y: 1.4, w: 12.1, colW: [2.9, 4.6, 4.6], fs: 12, rowH: 0.5, align: ["left", "center", "center"] });
  T(s, e1.trace.title + " (" + e1.trace.source + ", " + e1.metrics.n_events + " events, " + e1.metrics.n_positive + " recovered) and " + e2.trace.title + " (" + e2.trace.source + ", " + e2.metrics.n_events + " events, " + e2.metrics.n_positive + " recovered). Both have N = 0, so α = 0 and 299 candidates collapse to 10.", { x: 0.6, y: 5.55, w: 12.1, h: 0.9, fontSize: 12.5, color: C.MUTED });

  s = L.content("Reading stage-level metrics honestly");
  card(s, 0.6, 1.45, 3.9, 2.4, { icon: "filter", color: C.BLUE, title: "Retention is flat by construction", body: "Observed targets were sampled from compatible, in-stock items, so facets and stock cannot lose them. Real logs will include switches the guardrails reject; measure that before trusting 100%." });
  card(s, 4.7, 1.45, 3.9, 2.4, { icon: "shield", color: C.GREEN, title: "Set size and equivalence are the signal", body: "The informative stage metrics are the collapse from ≈ 300 candidates to 14–33 and the jump in equivalence precision to 100%." });
  card(s, 8.8, 1.45, 3.9, 2.4, { icon: "tree", color: C.VIOLET, title: "Rankers add points, not miracles", body: "Fusion does the heavy lifting; XGBoost adds " + Math.min(...FLOW_KEYS.map((f) => 100 * (FP(f, "Hybrid+XGBoost", "recall@5") - FP(f, "Hybrid", "recall@5")))).toFixed(1) + "–" + Math.max(...FLOW_KEYS.map((f) => 100 * (FP(f, "Hybrid+XGBoost", "recall@5") - FP(f, "Hybrid", "recall@5")))).toFixed(1) + " points Recall@5 per flow, most where evidence is thin." });
  card(s, 0.6, 4.05, 6.0, 2.4, { icon: "warn", color: C.RED, title: "Small-sample warning", body: "Per-example numbers rest on 9–16 recovered carts in several cases; use the flow-level tables (566 to 2,636 positives) for conclusions.", fill: C.PALER });
  card(s, 6.8, 4.05, 5.9, 2.4, { icon: "flag", color: C.ORANGE, title: "Overlapping populations", body: "A single event can sit in several flows. Flow tables are not additive; the overall table is the one that counts each event once.", fill: C.PALEO });
};
module.exports.stageRows = stageRows;
