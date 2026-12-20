// Section 2: detailed end-to-end flow, stage by stage.
const L = require("./lib.js");
const { pres, D, C, T, bullets, card, stat, pill, note, pic, table, barChart, chain, badge, f2, f3, pc, P, state, ASSET, OUTP, FH, FL } = L;
const { divider } = require("./s1_intro.js");

function ipo(title, o) {
  const s = L.content(title);
  const bands = [["INPUT", o.input, C.BLUE, "db", 1.1], ["PROCESS", o.process, C.NAVY, "cogs", 1.7], ["OUTPUT", o.output, C.GREEN, "file", 1.2]];
  let y = 1.4;
  bands.forEach((b) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 6.9, h: b[4], rectRadius: 0.08, fill: { color: C.LIGHT }, line: { color: C.LIGHT, width: 0 }, shadow: L.shadow() });
    badge(s, b[3], 0.75, y + 0.12, 0.42, b[2]);
    T(s, b[0], { x: 0.75, y: y + 0.6, w: 1.2, h: 0.3, fontSize: 11.5, bold: true, color: b[2] });
    bullets(s, b[1], { x: 2.0, y: y + 0.1, w: 5.35, h: b[4] - 0.15, fontSize: 11.5, gap: 2 });
    y += b[4] + 0.1;
  });
  pic(s, o.img, 7.75, 1.4, 4.95, 4.2, { frame: true, valign: "top" });
  const n = o.metrics.length, mw = (12.1 - 0.2 * (n - 1)) / n;
  o.metrics.forEach((m, i) => stat(s, 0.6 + i * (mw + 0.2), 5.75, mw, 1.15, m[0], m[1], m[2] || C.NAVY, { valSize: 24, labSize: 10.5 }));
  return s;
}

module.exports = async function () {
  divider(2, "The end-to-end flow, stage by stage", "From generated data to an explained top-K list, with the artifact and the metric at every step",
    ["Offline pipeline", "Data", "Embeddings", "Graph", "α fusion", "Guardrails", "Ranker", "Explanation", "Online request", "Cold-start enrichment", "Serving surface"]);

  // ---- offline pipeline timing
  let s = L.content("Offline pipeline: nine stages, about " + Object.values(D.stage_seconds).reduce((a, b) => a + b, 0).toFixed(0) + " seconds in total");
  const order = ["env", "data", "embeddings", "graph", "viz", "ranker", "eval", "flows", "feedback"];
  const lab = { env: "env check", data: "data generation", embeddings: "CLIP + FAISS", graph: "co-visitation graph", viz: "visualisations", ranker: "XGBoost training", eval: "evaluation + latency", flows: "flow report", feedback: "feedback seed" };
  barChart(s, [{ name: "seconds", labels: order.map((k) => lab[k]), values: order.map((k) => D.stage_seconds[k]) }],
    { x: 0.6, y: 1.4, w: 7.0, h: 5.2, colors: [C.BLUE], dir: "bar", fmt: "0.0", title: "Wall time per stage (s), RTX 3090", axFmt: "0", dlSize: 11, catSize: 11.5 });
  card(s, 7.9, 1.5, 4.8, 1.55, { title: "GPU where it pays", body: "CLIP fp16 encode (~0.6 GB VRAM), torch graph matrices, XGBoost training and large-batch scoring all run on CUDA; everything falls back to CPU.", fill: C.PALEV, icon: "gpu", color: C.VIOLET, bodySize: 11.5 });
  card(s, 7.9, 3.2, 4.8, 1.55, { title: "Deterministic", body: "Seed 42 everywhere: re-running the pipeline reproduces the same data, splits and metrics (the headline numbers matched across two full runs).", fill: C.PALEB, icon: "sync", color: C.BLUE, bodySize: 11.5 });
  card(s, 7.9, 4.9, 4.8, 1.65, { title: "Every stage is auditable", body: "Each stage writes JSON log lines (pipeline_execution.log, training_audit.log) and its artifacts are verified non-empty and loadable by the final audit.", fill: C.PALEG, icon: "check", color: C.GREEN, bodySize: 11.5 });

  // ---- stage 1 data
  ipo("Stage 1 · Data generation", {
    input: ["Seed 42, 9 leaf templates, brand tiers, colour palettes", "Leaf hard-facet rules", "Latent similarity + acceptance model"],
    process: ["Create 1,500 SKUs with facets, price, unit price, margin, rating", "Repair facets so each SKU has ≥ 8 compatible alternatives", "Render 224×224 PNGs; build 5-node inventory", "Sample 50k switches from compatible, in-stock candidates; log propensity"],
    output: ["catalog.parquet · inventory.parquet", "session_switches.parquet (split, propensity, clicked, cart_recovered)", "images/sku_XXXX.png × 1,500", "data_summary.json"],
    metrics: [["1,500", "SKUs"], ["50,000", "events"], ["39.2%", "accept rate", C.GREEN], ["300", "cold SKUs, N = 0", C.RED], [D.stage_seconds.data.toFixed(1) + " s", "stage time"]],
    img: OUTP("feature_visualizations", "category_stockout_heatmap.png"),
  });

  // ---- stage 2 embeddings
  ipo("Stage 2 · Multimodal embeddings and vector index", {
    input: ["Product PNG (224×224)", "Title + specs text", "open_clip ViT-B-32, laion2b_s34b_b79k weights"],
    process: ["Image and text towers encode on CUDA in fp16", "L2-normalise each; joint vector = normalised mean", "Keep image and text vectors separately for ranker features", "Index in FAISS (GPU → CPU → torch fallback chain)"],
    output: ["multimodal_embeddings.npy (1500 × 512)", "image_ / text_embeddings.npy", "faiss_multimodal.index (CPU format)", "encoder_meta.json"],
    metrics: [["512", "dimensions"], [D.encoder.seconds.toFixed(1) + " s", "encode 1,500 SKUs"], [Math.round(D.encoder.vram_peak_mb) + " MB", "peak VRAM"], [D.encoder.index_backend, "index backend", C.ORANGE], ["0.39 ms", "FAISS p50 search", C.GREEN]],
    img: OUTP("feature_visualizations", "embedding_umap_clusters.png"),
  });

  // ---- stage 3 graph
  const g = D.graph;
  ipo("Stage 3 · Directed co-visitation graph", {
    input: ["Graph-split sessions only (23,893 events)", "λ = 0.0023 /s (half-life ≈ 5 min)", "Window ≤ 30 min, same session and leaf"],
    process: ["Pair every OOS SKU with what the shopper switched to, weight exp(−λ·Δt)", "Dense GPU matrices: transition = row-normalised weights", "PPMI = max(0, log p_ij / (p_i · p_j))", "Combined normalised score; N_i = history count"],
    output: ["covisitation_graph.pt", "N_i per SKU (drives α)", "training_history.json (graph section)"],
    metrics: [[g.n_pairs.toLocaleString("en-US"), "decayed pairs"], [g.skus_with_history.toLocaleString("en-US"), "SKUs with history"], [g.skus_zero_history.toLocaleString("en-US"), "SKUs with N = 0", C.RED], [String(g.N_median_warm), "median N (warm)"], [g.seconds.toFixed(1) + " s", "build time", C.GREEN]],
    img: OUTP("feature_visualizations", "covisitation_network_sample.png"),
  });

  // ---- stage 4 alpha
  s = L.content("Stage 4 · Dynamic weighted fusion: α(N) = N / (N + τ)");
  T(s, "score = α · graph + (1 − α) · content,   τ = 15", { x: 0.6, y: 1.4, w: 6.4, h: 0.6, fontSize: 22, bold: true, color: C.NAVY, fontFace: FH });
  bullets(s, [
    { b: "N = 0", t: "α = 0: pure CLIP content; the graph has nothing to say." },
    { b: "N = τ = 15", t: "α = 0.5: graph and content count equally." },
    { b: "N ≫ τ", t: "α → 1: behaviour leads, content only breaks ties." },
    { b: "Tunable", t: "τ and a manual α override are request parameters and Tab 2 sliders." },
    { b: "Normalised", t: "both signals are min-max scaled over the surviving candidates before blending." },
  ], { x: 0.6, y: 2.2, w: 6.4, h: 2.7, fontSize: 14, gap: 7 });
  const ns = [0, 1, 5, 15, 25, 100, 1000, 4137];
  table(s, [["N_i"].concat(ns.map(String)), ["α"].concat(ns.map((n) => (n / (n + 15)).toFixed(3)))], { x: 0.6, y: 5.2, w: 6.4, colW: [0.65].concat(ns.map(() => 0.72)), fs: 11.5, rowH: 0.45 });
  pic(s, OUTP("feature_visualizations", "alpha_decay_routing_curve.png"), 7.3, 1.4, 5.4, 3.3, { frame: true, valign: "top" });
  stat(s, 7.3, 4.95, 1.7, 1.3, "5", "median N (warm SKUs)", C.NAVY, { valSize: 26, labSize: 10.5 }); stat(s, 9.15, 4.95, 1.7, 1.3, String(Math.round(g.N_p90)), "p90 of N", C.NAVY, { valSize: 26, labSize: 10.5 }); stat(s, 11.0, 4.95, 1.7, 1.3, String(g.N_max), "max N", C.NAVY, { valSize: 26, labSize: 10.5 });

  // ---- stage 5 guardrails
  s = L.content("Stage 5 · Guardrails: rules the ranker is never allowed to break");
  const rc = FL("cold_start").examples[0].trace.rejection_counts;
  const gates = [["1  Same leaf category", "cross-category candidates dropped"], ["2  Hard attributes", "diet ⊇, size, gender, waterproof ≥, wattage ≥, connector, capacity ±15%, material, dimensions"],
    ["3  Node stock ≥ 2", "safety stock at the shopper's own node"], ["4  Price cap", "price rise ≤ 60% of the OOS item"]];
  gates.forEach((r, i) => {
    const y = 1.45 + i * 1.12;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 5.4, h: 0.98, rectRadius: 0.08, fill: { color: [C.PALEB, C.PALEO, C.PALEG, C.PALER][i] }, line: { color: C.SOFT, width: 0.5 } });
    T(s, r[0], { x: 0.8, y: y + 0.08, w: 5.0, h: 0.35, fontSize: 14.5, bold: true, color: C.NAVY });
    T(s, r[1], { x: 0.8, y: y + 0.45, w: 5.0, h: 0.5, fontSize: 11.5, color: C.MUTED });
  });
  const rk = Object.keys(rc).sort((a, b) => rc[b] - rc[a]);
  barChart(s, [{ name: "rejected", labels: rk.map((k) => k.replace(/_/g, " ")), values: rk.map((k) => rc[k]) }],
    { x: 6.3, y: 1.4, w: 6.4, h: 3.6, colors: [C.ORANGE], dir: "bar", fmt: "0", title: "Worked example: sku_0550 (trail shoes, cold-start): 299 candidates → 10", axFmt: "0", catSize: 11 });
  T(s, "Each rejected candidate keeps its reason, shown in the Tab 2 audit table. Order matters: a candidate is counted against the first rule it breaks.", { x: 6.3, y: 5.15, w: 6.4, h: 0.7, fontSize: 12.5, color: C.MUTED });
  note(s, "Guardrail retention of true switch targets is ≈ 98–100% because targets were generated compatible and in stock; the price cap alone loses 0.8–2.2% of targets.", 6.1);

  // ---- stage 6 ranker
  const xg = D.xgb;
  s = L.content("Stage 6 · GPU XGBoost re-ranker on eleven pairwise features");
  const sh = Object.entries(xg.shap_mean_abs).sort((a, b) => b[1] - a[1]);
  barChart(s, [{ name: "mean |SHAP|", labels: sh.map((e) => e[0]), values: sh.map((e) => e[1]) }],
    { x: 0.6, y: 1.35, w: 6.2, h: 4.6, colors: [C.VIOLET], dir: "bar", fmt: "0.00", title: "Mean |SHAP| (native pred_contribs) on the test set", axFmt: "0.0", catSize: 10.5, extra: { catAxisOrientation: "maxMin" } });
  bullets(s, [
    { b: "Model:", t: "binary:logistic, hist, device=cuda, depth 5, eta 0.06; early-stopped at round " + xg.best_round + " on validation AUCPR." },
    { b: "Rows:", t: xg.rows.train.toLocaleString("en-US") + " train / " + xg.rows.val.toLocaleString("en-US") + " val / " + xg.rows.test.toLocaleString("en-US") + " test (candidate pairs); positives " + xg.positives.train + " / " + xg.positives.val + " / " + xg.positives.test + "." },
    { b: "Label:", t: "the candidate the shopper switched to and whose cart was recovered." },
    { b: "Inference:", t: "CPU copy for per-request scoring (thread-safe, ≈ 1 ms); CUDA for batches ≥ 2,000 rows." },
  ], { x: 7.1, y: 1.4, w: 5.6, h: 3.3, fontSize: 13, gap: 7 });
  stat(s, 7.1, 4.85, 1.75, 1.4, f3(xg.test.auc), "test AUC", C.VIOLET, { valSize: 26 }); stat(s, 8.95, 4.85, 1.75, 1.4, f3(xg.test.aucpr), "test AUCPR (base " + f3(xg.test.base_rate) + ")", C.VIOLET, { valSize: 26, labSize: 10.5 });
  stat(s, 10.8, 4.85, 1.9, 1.4, xg.test.ece.toFixed(4), "ECE (calibration)", C.GREEN, { valSize: 26 });
  note(s, "Positives are rare by construction (about 1 in 80 eligible candidates), so the score ranks well and is well calibrated but is not a shopper-facing percentage.", 6.35);

  // ---- stage 7 explanation
  s = L.content("Stage 7 · Explanations: computed badges, phrased by Qwen3-VL");
  const ex = FL("cold_start").examples[0].trace.final_top[0];
  card(s, 0.6, 1.45, 5.6, 3.1, { title: "Top-1 for the cold-start trail-shoe example", fill: C.LIGHT });
  ex.badges.forEach((b, i) => pill(s, 0.85 + (i % 2) * 2.6, 2.05 + Math.floor(i / 2) * 0.5, 2.45, 0.38, b, b.startsWith("In Stock") ? C.GREEN : C.BLUE, C.WHITE, 11));
  T(s, "“Same size & fit • $1.50 less • In stock at Store #02”", { x: 0.85, y: 3.35, w: 5.1, h: 0.5, fontSize: 14, italic: true, color: C.NAVY });
  T(s, "P(accept) " + f3(ex.scores.p_accept) + " · hybrid " + f2(ex.scores.s_hybrid) + " · graph " + f2(ex.scores.s_graph) + "  (rationale from the live Qwen3-VL API call in the Streamlit screenshot)", { x: 0.85, y: 3.9, w: 5.1, h: 0.55, fontSize: 11, color: C.MUTED });
  const rules = [["Badges are data, not prose", "size, unit price, brand, stock are computed from the catalog", "tag"], ["Grounded phrasing", "any number not in the supplied facts rejects the VLM output", "lock"],
    ["Always an answer", "30 s circuit breaker, then deterministic templates; tagged 'rule fallback'", "sync"], ["One batched call", "all top-K rationales in a single request, p50 ≈ " + (D.latency.stages_ms.vlm_rationale_ms.p50 / 1000).toFixed(1) + " s", "bolt"]];
  rules.forEach((r, i) => {
    const y = 1.45 + i * 0.85;
    badge(s, r[2], 6.6, y, 0.55, C.GREEN);
    T(s, r[0], { x: 7.3, y, w: 5.3, h: 0.32, fontSize: 14.5, bold: true, color: C.NAVY });
    T(s, r[1], { x: 7.3, y: y + 0.34, w: 5.3, h: 0.6, fontSize: 12, color: C.MUTED });
  });
  note(s, "Every card in the UI is labelled Qwen3-VL or rule fallback, and every call (prompt, latency, fallback) is logged to vlm_inference.log.", 4.75, C.MUTED);
  card(s, 0.6, 5.35, 12.1, 1.3, { title: "Why not let the VLM choose substitutes?", body: "A generative model can invent compatibility. Here it only describes facts the guardrails and feature store already verified; selection stays deterministic and auditable.", fill: C.PALEV });

  // ---- online request lifecycle
  const lat = D.latency.stages_ms;
  s = L.content("Online request: where the " + lat.total_ms.p50.toFixed(1) + " ms goes");
  const st = ["faiss_ms", "graph_ms", "filter_ms", "features_ms", "xgb_ms", "badges_ms"], nm = ["FAISS", "graph row", "guardrails", "features", "XGBoost", "badges"];
  barChart(s, [{ name: "p50", labels: nm, values: st.map((k) => lat[k].p50) }, { name: "p95", labels: nm, values: st.map((k) => lat[k].p95) }],
    { x: 0.6, y: 1.4, w: 7.4, h: 4.7, colors: [C.BLUE, C.ORANGE], legend: true, fmt: "0.00", title: "Per-stage latency (ms), " + D.latency.n_requests + " requests", axFmt: "0", dlSize: 9.5 });
  stat(s, 8.3, 1.45, 2.1, 1.45, lat.total_ms.p50.toFixed(1) + " ms", "retrieval p50", C.GREEN, { valSize: 26 }); stat(s, 10.55, 1.45, 2.15, 1.45, lat.total_ms.p95.toFixed(1) + " ms", "retrieval p95", C.ORANGE, { valSize: 26 });
  stat(s, 8.3, 3.05, 4.4, 1.3, (lat.vlm_rationale_ms.p50 / 1000).toFixed(2) + " s", "optional Qwen3-VL rationale batch, p50 (p95 " + (lat.vlm_rationale_ms.p95 / 1000).toFixed(1) + " s)", C.VIOLET, { valSize: 26, labSize: 11 });
  bullets(s, ["The p95 tail comes from XGBoost scoring on the occasional large candidate pool.", "VLM time is paid only when a rationale is requested; retrieval never waits for it."], { x: 8.3, y: 4.55, w: 4.4, h: 1.6, fontSize: 12.5 });
  note(s, "Device " + D.latency.device + ", index " + D.latency.index_backend + ", VLM status at benchmark time: " + D.latency.vlm_status + ".", 6.3);

  // ---- cold-start enrichment
  s = L.content("Cold-start enrichment: a new SKU, recommended at once");
  const steps = [["Upload or pick a SKU", "image + raw title, no history", "image"], ["Qwen3-VL reads it", "JSON facets; explicit title/specs win over visual guesses", "robot"], ["Rules keep only hard facets", "only the keys the leaf cares about survive", "filter"],
    ["CLIP embeds on GPU", "≈ milliseconds, joint 512-d vector", "gpu"], ["Live FAISS add", "searchable at once; N = 0 so α = 0", "plug"], ["Guardrails + XGBoost", "same path as any other SKU", "shield"]];
  steps.forEach((r, i) => {
    const y = 1.4 + i * 0.9;
    badge(s, r[2], 0.6, y, 0.6, i === 5 ? C.GREEN : C.BLUE);
    T(s, (i + 1) + ".  " + r[0], { x: 1.4, y, w: 5.2, h: 0.32, fontSize: 14.5, bold: true, color: C.NAVY });
    T(s, r[1], { x: 1.4, y: y + 0.34, w: 5.2, h: 0.5, fontSize: 12, color: C.MUTED });
  });
  pic(s, ASSET("s_tab3a.png"), 7.1, 1.35, 5.6, 5.3, { frame: true, align: "right", valign: "top" });
  note(s, "Screenshot: Streamlit Tab 3, real Qwen3-VL extraction of a cold-start milk SKU (colour teal, bottle silhouette, pack count 2 from the “x2” badge).", 6.62);

  // ---- serving surface
  s = L.content("Serving surface: API contract and workbench");
  table(s, [["Endpoint", "What it does", "Key fields"],
    ["GET /health", "CUDA, VRAM, loaded artifacts, index/encoder backend, ranker modes, VLM status, KPIs", "cuda, artifacts, vlm, ranker"],
    ["POST /api/v1/substitute", "ranked in-stock substitutes with score breakdown, badges, optional rationale, stage latencies, rejection audit", "sku_id, node, k, τ, α, safety, price cap"],
    ["POST /api/v1/cold-start/enrich", "VLM facets → GPU CLIP embed → live FAISS add → α = 0 substitutes", "title, specs, image_path | image_b64"],
    ["POST /api/v1/feedback", "append impression / click / cart_recovery events; updates live CTR and cart-recovery", "action, sku_id, substitute_id"],
    ["GET /api/v1/kpis", "live substitution CTR and cart-recovery rate for the UI", "impressions, clicks, recoveries"]],
    { x: 0.6, y: 1.4, w: 12.1, colW: [2.9, 6.0, 3.2], fs: 11.5, align: ["left", "left", "left"], rowH: 0.55 });
  const tabs = ["1 · Shopper PDP & cart recovery", "2 · α & guardrail tuner", "3 · Cold-start VLM inspector", "4 · Offline evaluation", "5 · Telemetry & API explorer", "6 · End-to-end flows"];
  tabs.forEach((t, i) => pill(s, 0.6 + (i % 3) * 4.08, 5.0 + Math.floor(i / 3) * 0.6, 3.9, 0.46, t, [C.NAVY, C.BLUE, C.VIOLET, C.GREEN, C.ORANGE, C.RED][i], C.WHITE, 12));
  note(s, "Validation errors return 400 {error}; image paths are restricted to the project; Swagger try-it-out is live at /apidocs/.", 6.35);
};
