// Title, TOC, executive summary, problem/solution, high-level documentation, data.
const L = require("./lib.js");
const { pres, D, C, T, bullets, card, stat, pill, note, pic, table, barChart, chain, badge, f2, f3, pc, P, state, ASSET, OUTP, FH } = L;

function divider(num, title, sub, items) {
  L.begin(title);
  const s = L.bare("SECTION_DARK");
  state.sections.push({ num, title, n: state.n });
  T(s, String(num).padStart(2, "0"), { x: 0.9, y: 1.5, w: 3, h: 1.4, fontSize: 80, bold: true, color: C.RED, fontFace: FH });
  T(s, title, { x: 0.9, y: 3.0, w: 11.5, h: 1.0, fontSize: 40, bold: true, color: C.WHITE, fontFace: FH, valign: "middle" });
  T(s, sub, { x: 0.9, y: 4.05, w: 10.5, h: 0.8, fontSize: 18, color: "BFD0DE" });
  if (items && items.length) T(s, items.join("   ·   "), { x: 0.9, y: 5.5, w: 11.5, h: 0.9, fontSize: 14, color: C.GRAY });
  return s;
}

module.exports = async function () {
  // ---------------------------------------------------------------- 1 title
  L.begin("Introduction");
  let s = L.bare("TITLE_DARK");
  state.sections.push({ num: 0, title: "Introduction", n: state.n });
  T(s, "Out-of-Stock Substitution Engine", { x: 0.8, y: 1.55, w: 7.2, h: 1.9, fontSize: 44, bold: true, color: C.WHITE, fontFace: FH, valign: "top" });
  T(s, "GPU hybrid retrieval, hard guardrails, XGBoost re-ranking and Qwen3-VL explanations", { x: 0.8, y: 3.55, w: 6.8, h: 1.0, fontSize: 20, color: "BFD0DE" });
  T(s, "End-to-end flow · models · metrics by flow and by stage · scenarios · appendix · glossary", { x: 0.8, y: 4.75, w: 6.8, h: 0.8, fontSize: 14, color: C.GRAY });
  pill(s, 0.8, 5.9, 2.3, 0.4, "SYNTHETIC-DATA EVALUATION", C.RED, C.WHITE, 10.5);
  // visual: the OOS product, an arrow, and the substitute
  const x0 = 8.35;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0 - 0.2, y: 1.15, w: 4.7, h: 5.2, rectRadius: 0.12, fill: { color: "163B52" }, line: { color: "163B52", width: 0 } });
  pic(s, OUTP("data", "images", "sku_0550.png"), x0, 1.45, 2.0, 2.0, { frame: true, alt: "Out of stock product" });
  pill(s, x0, 3.55, 2.0, 0.34, "OUT OF STOCK", C.RED, C.WHITE, 11);
  T(s, "▼", { x: x0 + 0.6, y: 3.98, w: 0.8, h: 0.4, fontSize: 22, color: C.AQUA, align: "center" });
  pic(s, OUTP("data", "images", "sku_0565.png"), x0 + 2.2, 3.9, 2.0, 2.0, { frame: true, alt: "Recommended substitute" });
  pill(s, x0 + 2.2, 2.45, 2.0, 0.34, "SAME FIT · IN STOCK", C.GREEN, C.WHITE, 11);
  T(s, "▲", { x: x0 + 2.8, y: 2.85, w: 0.8, h: 0.4, fontSize: 22, color: C.AQUA, align: "center" });
  T(s, "Real product renders and a real recommendation from this project (STORE_FL_02, cold-start SKU)", { x: x0, y: 5.98, w: 4.3, h: 0.35, fontSize: 10.5, color: "BFD0DE", italic: true });

  // ---------------------------------------------------------------- 2 TOC (filled in build_deck once section slide numbers are known)
  s = L.content("Table of contents");
  state.tocSlide = s;
  state.n += 0;

  // ---------------------------------------------------------------- 3 executive summary
  s = L.content("Executive summary");
  const xg = P("Hybrid+XGBoost", "recall@5"), gr = P("Graph-only", "recall@5");
  const cold = D.summary.cold_vs_warm.cold;
  stat(s, 0.6, 1.5, 2.9, 1.55, f3(xg), "Recall@5, Hybrid + XGBoost\n(Graph-only: " + f3(gr) + ")", C.VIOLET);
  stat(s, 3.7, 1.5, 2.9, 1.55, f3(cold["Hybrid+XGBoost"]["recall@5"]), "Cold-start Recall@5\n(Graph-only: " + f3(cold["Graph-only"]["recall@5"]) + ")", C.GREEN);
  stat(s, 0.6, 3.25, 2.9, 1.55, "100%", "Attribute-equivalence precision@5\n(unguarded content-only: " + pc(P("Content-only", "aep@5"), 1) + ")", C.BLUE);
  stat(s, 3.7, 3.25, 2.9, 1.55, D.latency.stages_ms.total_ms.p50.toFixed(1) + " ms", "Retrieval p50 per request\n(p95 " + D.latency.stages_ms.total_ms.p95.toFixed(1) + " ms)", C.ORANGE);
  bullets(s, [
    { b: "What it does:", t: "when a shopper's item is out of stock at their fulfilment node, it returns in-stock, equivalent, acceptable replacements in about 4 ms, each explained." },
    { b: "How:", t: "a weighted blend of behaviour (co-visitation graph) and content (CLIP image + text), α = N/(N+15), then hard-attribute and stock guardrails, then an XGBoost re-ranker." },
    { b: "Where it matters most:", t: "cold-start SKUs, where graph-only fails (0.030) and the hybrid reaches 0.661; where history is strong the gain is small (flow 1: +0.6 pt)." },
    { b: "Honest caveat:", t: "all data is synthetic, so the numbers validate the pipeline and the relative behaviour of components, not production lift." },
  ], { x: 7.0, y: 1.5, w: 5.7, h: 4.7, fontSize: 14.5, gap: 10 });
  note(s, "Source: outputs/metrics/offline_eval_summary.json, latency_benchmark.json; 10,622 held-out events, 4,182 positives.", 6.55);

  // ---------------------------------------------------------------- section 1: problem & solution
  divider(1, "Problem and solution", "Why substitution matters and the architecture at a glance", ["The problem", "The solution", "High-level documentation", "Data"]);

  s = L.content("The problem: a lost cart at the moment of out-of-stock");
  card(s, 0.6, 1.5, 3.9, 2.3, { icon: "user", color: C.RED, title: "The shopper", body: "Adds an item, reaches checkout or the product page, and finds it unavailable at their node. Without an alternative the cart is at risk." });
  card(s, 4.7, 1.5, 3.9, 2.3, { icon: "store", color: C.ORANGE, title: "The retailer", body: "Loses the sale and the trust. Availability differs by store and warehouse, so 'out of stock' is a per-node fact, not a catalogue fact." });
  card(s, 8.8, 1.5, 3.9, 2.3, { icon: "cogs", color: C.BLUE, title: "The system", body: "Must answer in milliseconds, for 1,500 SKUs today and many more later, including SKUs that have no history yet (cold-start)." });
  T(s, "A good substitute must be…", { x: 0.6, y: 4.1, w: 6, h: 0.4, fontSize: 18, bold: true, color: C.NAVY, fontFace: FH });
  const reqs = [["Equivalent", "same category and every hard attribute that matters (size, diet, wattage…)", "shield"], ["Available", "stock ≥ 2 at the shopper's own fulfilment node", "box"],
    ["Acceptable", "close in price, brand, style and look; learned from past switches", "bulb"], ["Explained", "badges and a short, grounded sentence the shopper can trust", "eye"]];
  reqs.forEach((r, i) => {
    const x = 0.6 + i * 3.08;
    badge(s, r[2], x, 4.65, 0.55, C.GREEN);
    T(s, r[0], { x: x + 0.68, y: 4.65, w: 2.2, h: 0.55, fontSize: 16, bold: true, color: C.NAVY, valign: "middle" });
    T(s, r[1], { x, y: 5.35, w: 2.9, h: 1.2, fontSize: 12.5, color: C.MUTED });
  });

  s = L.content("The solution in one picture");
  chain(s, [
    { t: "OOS SKU + node", s: "Shopper's unavailable item at a fulfilment node", color: C.RED, icon: "warn" },
    { t: "Retrieve", s: "FAISS CLIP neighbours ∪ graph neighbours (pool ≈ 300)", color: C.BLUE, icon: "search" },
    { t: "Fuse by α", s: "α·graph + (1−α)·content, α = N/(N+τ)", color: C.AQUA, icon: "scale" },
    { t: "Guardrails", s: "leaf · hard facets · stock ≥ 2 · price cap", color: C.ORANGE, icon: "shield" },
    { t: "Re-rank", s: "GPU XGBoost P(accept) on 11 features", color: C.VIOLET, icon: "tree" },
    { t: "Explain", s: "attribute-diff badges + Qwen3-VL sentence", color: C.GREEN, icon: "bulb" },
  ], { x: 0.6, y: 1.55, w: 12.1, h: 2.35, fs: 13, sfs: 11 });
  card(s, 0.6, 4.25, 3.9, 2.3, { title: "Behaviour when it exists", body: "A directed, time-decayed co-visitation graph with PPMI captures what real shoppers switched to. Strong for SKUs with history.", fill: C.PALEB, icon: "graph", color: C.BLUE });
  card(s, 4.7, 4.25, 3.9, 2.3, { title: "Content when it does not", body: "CLIP image + text embeddings find look-alikes for new SKUs (α = 0). The graph weight grows only as evidence accumulates.", fill: C.PALEO, icon: "image", color: C.ORANGE });
  card(s, 8.8, 4.25, 3.9, 2.3, { title: "Rules always", body: "Hard attributes and per-node stock are enforced before ranking. A substitute that breaks a hard rule is never shown.", fill: C.PALEG, icon: "shield", color: C.GREEN });

  // ---------------------------------------------------------------- high-level documentation
  s = L.content("High-level documentation: the end-to-end flow at a glance");
  const sec = D.stage_seconds, tot = Object.values(sec).reduce((a, b) => a + b, 0);
  T(s, "OFFLINE  ·  batch pipeline, " + tot.toFixed(0) + " s end to end on one RTX 3090", { x: 0.6, y: 1.35, w: 8, h: 0.35, fontSize: 14, bold: true, color: C.BLUE });
  chain(s, [
    { t: "1 Data", s: "1,500 SKUs, images, 5 nodes, 50k events", color: C.NAVY },
    { t: "2 Embed", s: "CLIP fp16 → 512-d + FAISS index", color: C.NAVY },
    { t: "3 Graph", s: "decayed pairs, transition, PPMI, N_i", color: C.NAVY },
    { t: "4 Visualise", s: "5 diagnostic charts", color: C.NAVY },
    { t: "5 Train", s: "GPU XGBoost ranker + SHAP", color: C.NAVY },
    { t: "6 Evaluate", s: "4 policies, slices, latency", color: C.NAVY },
    { t: "7 Flows", s: "5 flows × 2 examples, stage metrics", color: C.NAVY },
  ], { x: 0.6, y: 1.75, w: 12.1, h: 1.35, fs: 12.5, sfs: 10.5, sOff: 0.32, gap: 0.22 });
  T(s, "Artifacts: catalog / inventory / session_switches.parquet · embeddings.npy + faiss index · covisitation_graph.pt · ranker JSON · metrics JSON/CSV · flow_report.json · PNG plots", { x: 0.6, y: 3.2, w: 12.1, h: 0.5, fontSize: 11.5, color: C.MUTED, italic: true });
  T(s, "ONLINE  ·  per request, retrieval p50 " + D.latency.stages_ms.total_ms.p50.toFixed(1) + " ms (+ ≈1.3 s only if a Qwen sentence is requested)", { x: 0.6, y: 3.85, w: 10, h: 0.35, fontSize: 14, bold: true, color: C.GREEN });
  chain(s, [
    { t: "Request", s: "sku_id, node, k, τ, caps", color: C.GREEN }, { t: "Retrieve", s: "FAISS + graph row", color: C.GREEN },
    { t: "Fuse", s: "α from N_i", color: C.GREEN }, { t: "Guardrails", s: "rules + stock + price", color: C.GREEN },
    { t: "Re-rank", s: "XGBoost scores", color: C.GREEN }, { t: "Explain", s: "badges, rationale", color: C.GREEN }, { t: "Response", s: "top-K JSON + latencies", color: C.GREEN },
  ], { x: 0.6, y: 4.25, w: 12.1, h: 1.25, fs: 12.5, sfs: 10.5, sOff: 0.32, gap: 0.22 });
  const surf = [["Flask API + Swagger", "/health · /substitute · /cold-start/enrich · /feedback", "server"], ["Streamlit workbench", "6 tabs: PDP, tuner, cold-start, evaluation, telemetry, flows", "desktop"], ["run_e2e.sh", "pipeline → tests → servers → Playwright → artifact audit", "terminal"]];
  surf.forEach((r, i) => {
    const x = 0.6 + i * 4.08;
    badge(s, r[2], x, 5.8, 0.55, C.NAVY);
    T(s, r[0], { x: x + 0.68, y: 5.78, w: 3.2, h: 0.3, fontSize: 14, bold: true, color: C.NAVY });
    T(s, r[1], { x: x + 0.68, y: 6.1, w: 3.3, h: 0.7, fontSize: 11.5, color: C.MUTED });
  });

  s = L.content("Documentation map and how to run it");
  table(s, [["What", "Where", "Purpose"],
    ["README.md", "repo root", "architecture, GPU notes, API, results, outputs reference, limitations"],
    ["run_e2e.sh / run_e2e.ps1", "repo root", "one command: env check → pipeline → pytest → servers → Playwright → artifact audit"],
    ["scripts/run_pipeline.py", "scripts/", "orchestrates the nine offline stages; --only selects stages"],
    ["config/settings.py + .env", "config/", "τ, safety stock, price cap, VLM URL/model, ports, CPU/GPU switch"],
    ["src/{data,models,llm,evaluation,api,ui}", "src/", "feature store, graph, encoder, retriever, ranker, Qwen client, metrics, Flask, Streamlit"],
    ["tests/test_pipeline.py, verify_e2e_ui.py", "tests/", D.n_tests + " pytest checks and Playwright screenshots of Swagger + 6 tabs"],
    ["outputs/", "outputs/", "all data, models, plots, metrics, screenshots and logs, committed for reproducibility"],
    ["Swagger UI", "/apidocs/", "live, try-it-out API documentation (Flasgger)"]],
    { x: 0.6, y: 1.5, w: 8.0, colW: [2.6, 1.2, 4.2], fs: 11, align: ["left", "left", "left"], rowH: 0.52 });
  card(s, 8.9, 1.5, 3.8, 2.6, { title: "Run it", fill: C.NAVY, titleColor: C.WHITE, noShadow: false });
  T(s, ["pip install -r requirements.txt", "cp .env.example .env", "chmod +x run_e2e.sh", "FRESH=1 ./run_e2e.sh"].join("\n"), { x: 9.1, y: 2.0, w: 3.5, h: 1.4, fontFace: "Courier New", fontSize: 12, color: "BFEFD9" });
  T(s, "Windows without Git Bash: run_e2e.ps1", { x: 9.1, y: 3.5, w: 3.5, h: 0.4, fontSize: 11, color: "BFD0DE", italic: true });
  card(s, 8.9, 4.3, 3.8, 2.25, { title: "Last verified run", body: D.n_tests + " tests passed (1 gated screenshot test), 7 screenshots captured, 35 artifacts and 1,500 product images validated; exit code 0.", fill: C.PALEG, icon: "check", color: C.GREEN });

  s = L.content("Data: a synthetic but realistic retail world");
  const ds = D.data;
  stat(s, 0.6, 1.5, 2.0, 1.2, "1,500", "SKUs", C.NAVY); stat(s, 2.75, 1.5, 2.0, 1.2, "9 · 4", "leaf categories · verticals", C.NAVY);
  stat(s, 4.9, 1.5, 2.0, 1.2, "5", "fulfilment nodes", C.NAVY); stat(s, 0.6, 2.85, 2.0, 1.2, "50,000", "session switch events", C.BLUE);
  stat(s, 2.75, 2.85, 2.0, 1.2, "300", "cold-start SKUs (20%), zero graph history", C.RED, { labSize: 11 }); stat(s, 4.9, 2.85, 2.0, 1.2, pc(ds.accept_rate, 1), "switches accepted (cart recovered)", C.GREEN, { labSize: 11 });
  const sp = ds.events_by_split;
  barChart(s, [{ name: "events", labels: ["graph", "rank_train", "rank_val", "test"], values: [sp.graph, sp.rank_train, sp.rank_val, sp.test] }],
    { x: 0.6, y: 4.2, w: 6.3, h: 2.15, colors: [C.BLUE], fmt: "#,##0", title: "Events by split (sessions never cross splits)", axFmt: "#,##0", dlSize: 10 });
  table(s, [["Vertical", "Leaf categories", "SKUs"], ["Grocery", "milk · coffee · sparkling water", ds.leaf_counts.milk + ds.leaf_counts.coffee + ds.leaf_counts.sparkling_water],
    ["Apparel", "trail running shoes · waterproof jackets", ds.leaf_counts.trail_running_shoes + ds.leaf_counts.waterproof_jackets],
    ["Electronics", "USB-C GaN chargers · laptop sleeves", ds.leaf_counts.usb_c_gan_charger + ds.leaf_counts.laptop_sleeve],
    ["Home", "insulated tumblers · air-fryer liners", ds.leaf_counts.insulated_tumbler + ds.leaf_counts.air_fryer_liner]],
    { x: 7.3, y: 1.5, w: 5.4, colW: [1.3, 3.2, 0.9], fs: 12, rowH: 0.45, align: ["left", "left", "center"] });
  table(s, [["Stock status (SKU × node)", "Count"], ["Healthy (≥ 2 units)", ds.stock_status.healthy], ["Low (1 unit)", ds.stock_status.low], ["Out of stock (0)", ds.stock_status.oos]],
    { x: 7.3, y: 4.0, w: 5.4, colW: [3.9, 1.5], fs: 12, rowH: 0.4 });
  note(s, "Each SKU has a 224×224 rendered PNG, brand, price, unit price, margin, rating and leaf-specific hard facets.", 6.5);

  s = L.content("Data design choices that keep the evaluation honest");
  card(s, 0.6, 1.5, 3.9, 2.4, { icon: "layers", color: C.BLUE, title: "Session-based splits", body: "Warm events split by session: graph 50%, ranker-train 20%, ranker-val 10%, test 20%. The graph and ranker never see test sessions." });
  card(s, 4.7, 1.5, 3.9, 2.4, { icon: "flag", color: C.RED, title: "True cold-start", body: "300 SKUs (20%) have no events in the graph split, so N_i = 0 and α = 0. Their events are split by source SKU, not by session." });
  card(s, 8.8, 1.5, 3.9, 2.4, { icon: "percent", color: C.GREEN, title: "Logged propensity", body: "Every event carries the probability the logging policy showed the switched SKU, enabling a self-normalised IPS estimate (masked below 30 supporting events)." });
  card(s, 0.6, 4.1, 3.9, 2.4, { icon: "shield", color: C.ORANGE, title: "Hard facets per leaf", body: "Every SKU keeps at least 8 facet-compatible alternatives (min 8, median 37), so guardrails never leave a shopper with an empty list by construction." });
  card(s, 4.7, 4.1, 3.9, 2.4, { icon: "bulb", color: C.VIOLET, title: "Latent similarity", body: "A hidden similarity (colour, style, brand tier, price) drives both which SKU is chosen and whether it is accepted, giving the ranker real signal." });
  card(s, 8.8, 4.1, 3.9, 2.4, { icon: "warn", color: C.RED, title: "What this means", body: "Observed switch targets are compatible and in stock by construction, so guardrail retention is near 100%. Absolute numbers are not production predictions.", fill: C.PALER });
};
module.exports.divider = divider;
