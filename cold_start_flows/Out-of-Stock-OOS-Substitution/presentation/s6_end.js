// Sections 8-10: conclusion, appendix, glossary and abbreviations.
const L = require("./lib.js");
const { pres, D, C, T, bullets, card, stat, pill, note, pic, table, barChart, badge, f2, f3, pc, P, state, ASSET, OUTP, FH, FL, FP, FLOW_KEYS, FLOW_SHORT, POL_ORDER, POLC } = L;
const { divider } = require("./s1_intro.js");
const { stageRows } = require("./s4_metrics.js");

function dense(title, header, rows, o) {
  const s = L.content(title);
  table(s, [header].concat(rows), Object.assign({ x: 0.6, y: 1.4, w: 12.1, fs: 11, rowH: o.rowH || 0.4, align: ["left"].concat(header.slice(1).map(() => "left")) }, o));
  if (o.note) note(s, o.note, 6.6);
  return s;
}

module.exports = async function () {
  // ================================================================= 8 CONCLUSION
  divider(8, "Conclusion", "What we learned, what to be careful about, and what comes next", ["Key takeaways", "Limitations and risks", "Next steps"]);

  let s = L.content("Key takeaways");
  const tk = [["Hybrid wins everywhere", "Hybrid+XGBoost has the best Recall@5, NDCG@5, MRR and replay CTR/cart-recovery in all five flows and overall (Recall@5 " + f3(P("Hybrid+XGBoost", "recall@5")) + " vs " + f3(P("Graph-only", "recall@5")) + " graph-only).", "check", C.GREEN],
    ["Cold-start is the headline", "Graph-only reaches 0.030 at N = 0; the hybrid reaches " + f3(FP("cold_start", "Hybrid+XGBoost", "recall@5")) + " using content and rules.", "flag", C.RED],
    ["Guardrails are non-negotiable", "100% attribute-equivalent lists versus 38.5% (content-only) and 86.1% (graph-only); retrieval stays at ≈ 4 ms p50.", "shield", C.BLUE],
    ["α is the right control", "One interpretable weight hands over from content to behaviour as evidence grows; the ranker adds 1–7 points on top.", "scale", C.AQUA],
    ["Explain, don't decide", "Qwen3-VL phrases computed facts with a deterministic fallback; selection stays auditable.", "robot", C.VIOLET]];
  tk.forEach((r, i) => {
    const y = 1.4 + i * 1.05;
    badge(s, r[2], 0.6, y + 0.1, 0.7, r[3]);
    T(s, r[0], { x: 1.5, y, w: 10, h: 0.38, fontSize: 17, bold: true, color: C.NAVY, fontFace: FH });
    T(s, r[1], { x: 1.5, y: y + 0.4, w: 11.1, h: 0.62, fontSize: 13, color: C.MUTED });
  });

  s = L.content("Limitations and risks");
  table(s, [["Limitation", "Why it matters", "Mitigation / next step"],
    ["All data is synthetic", "Acceptance is a hidden model shared with the features, which favours the learned ranker; numbers are not production lift", "replay on real OOS logs, then an A/B test on cart-recovery rate"],
    ["Guardrail retention ≈ 100% by construction", "real shoppers also switch to non-equivalent items that the rules would reject", "measure rejected-but-accepted switches on real data; make rules configurable per leaf"],
    ["Warm, strong-evidence flow: small gain", "hybrid ≈ graph-only (0.688 vs 0.691); XGBoost adds 0.9 pt", "keep the ranker for thin-evidence flows; consider α priors per category"],
    ["Single global τ = 15", "evidence needed differs by category and seasonality", "learn τ (or α) per leaf from validation data"],
    ["faiss-cpu and CPU scoring on Windows", "no Windows faiss-gpu wheel; GPU XGBoost predict is unsafe off the main thread", "Linux + faiss-gpu for scale; keep the CPU scoring copy online"],
    ["Live cold-start index is in-memory", "restart loses added SKUs; dev Flask server", "persist ingested vectors; serve with gunicorn/waitress"],
    ["VLM latency and GPU sharing", "≈ 1.3 s p50 per rationale batch, shares 24 GB with the 30B model", "cache rationales, request only for the visible top-3, scale VLM separately"]],
    { x: 0.6, y: 1.4, w: 12.1, colW: [3.0, 4.9, 4.2], fs: 11, align: ["left", "left", "left"], rowH: 0.64 });

  s = L.content("Next steps");
  const steps = [["1", "Validate on real data", "replay historical OOS events; compare to current substitution rules; then a controlled A/B test on cart-recovery rate and revenue per OOS event", C.RED],
    ["2", "Productionise serving", "gunicorn/waitress, persisted live index, Docker image, artifacts manifest with checksums (both offered follow-ups, not yet built)", C.BLUE],
    ["3", "Learn what is hand-set", "per-leaf τ or α, rule thresholds from data, calibrated acceptance by node and vertical", C.GREEN],
    ["4", "Scale retrieval", "Linux with faiss-gpu, larger catalogs, incremental graph updates from streaming events", C.ORANGE],
    ["5", "Close the loop", "feed /api/v1/feedback into retraining, monitor drift in α routing and guardrail rejection rates", C.VIOLET]];
  steps.forEach((r, i) => {
    const y = 1.4 + i * 1.05;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.05, w: 0.7, h: 0.7, fill: { color: r[3] }, line: { color: r[3], width: 0 } });
    T(s, r[0], { x: 0.6, y: y + 0.05, w: 0.7, h: 0.7, fontSize: 22, bold: true, color: C.WHITE, align: "center", valign: "middle", fontFace: FH });
    T(s, r[1], { x: 1.55, y, w: 10.8, h: 0.38, fontSize: 17, bold: true, color: C.NAVY, fontFace: FH });
    T(s, r[2], { x: 1.55, y: y + 0.4, w: 11.1, h: 0.62, fontSize: 13, color: C.MUTED });
  });

  // ================================================================= 9 APPENDIX
  divider(9, "Appendix", "Reference detail: environment, configuration, features, rules, API, outputs, tests, full tables, galleries, second examples", ["A1–A7 reference", "A8–A10 full metric tables", "A11–A12 galleries", "A13–A17 second examples", "A18–A19 lessons and layout"]);

  const e = D.env;
  dense("A1 · Environment and versions", ["Component", "Version / value", "Notes"], [
    ["Python / platform", e.python.split(" ")[0] + " · " + e.platform, "Windows 11, Git Bash + PowerShell"], ["GPU", e.gpu + " · " + Math.round(e.vram_total_mb / 1024) + " GB · cc " + e.compute_capability, "CUDA driver ceiling; torch uses the cu128 build"],
    ["PyTorch", e.torch + " (" + e.torch_cuda_build + ")", "CUDA available: " + e.cuda_available], ["XGBoost", e.xgboost, "device=cuda, tree_method=hist"], ["FAISS", e.faiss.version + (e.faiss.gpu_api ? " (GPU)" : " (CPU only)"), "faiss-gpu → faiss-cpu → torch matmul chain"],
    ["open_clip", "4.3.0 · ViT-B-32 laion2b_s34b_b79k", "fp16 on CUDA; weights cached locally"], ["Flask / Flasgger", "2.2.5 / Swagger at /apidocs/", "JSON request + latency logging"], ["Streamlit", "1.12.0", "no st.rerun, cache_resource, nested columns"],
    ["Playwright", "Chromium, headless", "captures Swagger + 6 tabs"], ["VLM server", e.vlm.model + " @ " + e.vlm.base_url, "status at run: " + e.vlm.status + ", mode " + e.vlm.mode]], { colW: [2.4, 5.4, 4.3], rowH: 0.46 });

  const xp = D.xgb.params;
  dense("A2 · Configuration and hyperparameters", ["Parameter", "Value", "Meaning"], [
    ["tau (τ)", "15", "confidence prior in α = N/(N+τ)"], ["safety_stock_min", "2", "minimum units at the node before a candidate is eligible"], ["max_price_increase_pct", "60", "price-rise cap (97% of true switches fall within it)"],
    ["decay_lambda (λ)", "0.0023 / s", "co-visitation time decay, half-life ≈ 5 min"], ["candidate_pool", "300", "FAISS neighbours before guardrails"], ["top_k", "5", "default list length"],
    ["seed / n_skus / n_events", "42 / 1,500 / 50,000", "deterministic synthetic data; 20% cold-start SKUs"], ["XGBoost", "depth " + xp.max_depth + ", eta " + xp.eta + ", subsample " + xp.subsample + ", colsample " + xp.colsample_bytree, "min_child_weight " + xp.min_child_weight + ", λ_L2 " + xp.reg_lambda + ", early stopping on AUCPR"],
    ["VLM timeout / breaker", "60 s / 30 s", "request timeout; circuit-breaker cool-down"], ["ports", "API 5000 · UI 8501", "overridable in .env"]], { colW: [3.0, 4.2, 4.9], rowH: 0.5 });

  dense("A3 · The eleven ranker features", ["Feature", "Definition", "Signal type"], [
    ["s_graph", "normalised co-visitation score of the candidate for the source SKU", "behaviour"], ["s_visual", "image-image cosine between source and candidate", "content"], ["s_text", "text-text cosine between source and candidate", "content"],
    ["s_hybrid", "α·graph + (1−α)·content fusion score", "fusion"], ["alpha_weight", "α used for this source SKU", "evidence"], ["price_ratio", "candidate price ÷ source price", "commercial"], ["unit_price_ratio", "candidate unit price ÷ source unit price", "commercial"],
    ["margin_delta", "candidate margin − source margin", "commercial"], ["brand_match", "1 if same brand, else 0", "preference"], ["rating_delta", "candidate rating − source rating", "quality"], ["stock_depth", "log(1 + units at the node)", "availability"]], { colW: [2.4, 7.4, 2.3], rowH: 0.42 });

  dense("A4 · Hard-attribute guardrail rules per leaf category", ["Leaf (vertical)", "Candidate must satisfy"], [
    ["milk · coffee · sparkling water (grocery)", "dietary tags ⊇ source tags · unit size within ×1.5 · pack count within ×0.5–2"], ["trail running shoes (apparel)", "same size · gender compatible (unisex allowed) · waterproof rating ≥ source"],
    ["waterproof jackets (apparel)", "same size · gender compatible · waterproof rating ≥ source"], ["USB-C GaN charger (electronics)", "wattage ≥ source · same connector type · same compatible device"], ["laptop sleeve (electronics)", "same compatible device"],
    ["insulated tumbler (home)", "capacity within ±15% · same material"], ["air-fryer liner (home)", "same dimensions · same material"], ["all leaves", "same leaf category · node stock ≥ 2 · price rise ≤ 60%"]], { colW: [4.2, 7.9], rowH: 0.55, note: "Source: src/data/feature_store.py (facets_compatible). Every rejected candidate keeps its reason string, e.g. size_mismatch or insufficient_stock:1<2." });

  dense("A5 · API reference (request and response fields)", ["Endpoint", "Request fields", "Response highlights"], [
    ["POST /api/v1/substitute", "sku_id*, node*, k, tau, alpha_override, safety_stock_min, max_price_increase_pct, use_ranker, rationale, include_rejected", "source, node, N_i, alpha, tau, cold_start, ranker, pool_size, n_eligible, candidates[] (scores, features, badges, diff, rationale), rejection_counts, latency_ms"],
    ["POST /api/v1/cold-start/enrich", "title*, specs, image_path | image_b64, price, node, k", "extracted facets + source (vlm | fallback), timings (VLM / CLIP / index), α = 0 substitutes"],
    ["POST /api/v1/feedback", "action* (impression | click | cart_recovery), sku_id, substitute_id, node, rank, simulated", "event id, updated KPI counters"], ["GET /api/v1/kpis", "none", "impressions, clicks, cart_recoveries, substitution_ctr, cart_recovery_rate"],
    ["GET /health", "none", "cuda, vram, artifacts loaded, index + encoder backend, ranker modes, vlm status, kpis"]], { colW: [2.7, 4.5, 4.9], rowH: 0.82, note: "* required. Validation errors return HTTP 400 {error}. Full try-it-out documentation: /apidocs/." });

  dense("A6 · outputs/ reference", ["Folder", "Contents", "Produced by"], [
    ["data/", "catalog.parquet, inventory.parquet, session_switches.parquet, images/ (1,500 PNG), ingested/, data_summary.json", "synthetic_catalog.py"], ["models/", "covisitation_graph.pt, multimodal_embeddings.npy (+image/text), faiss_multimodal.index, substitution_ranker_xgb.json, encoder_meta.json", "graph, encoder, ranker"],
    ["feature_visualizations/", "category_stockout_heatmap, embedding_umap_clusters (t-SNE), alpha_decay_routing_curve, covisitation_network_sample, pairwise_feature_distributions", "feature_visualizer.py"],
    ["plots/", "xgb_training_learning_curve, shap_feature_importance, recall_ndcg_at_k_comparison, cold_vs_warm_slice_lift, calibration_reliability_curve, end_to_end_flow_metrics", "ranker, offline_metrics, flow_report"],
    ["metrics/", "training_history.json, offline_eval_summary.json, offline_eval_slices.csv, latency_benchmark.json, flow_report.json, feedback_events.jsonl, environment.json", "pipeline stages"],
    ["screenshots/", "swagger_api_docs.png, tab1 … tab6 PNGs", "verify_e2e_ui.py (Playwright)"], ["logs/", "pipeline_execution, training_audit, flask_api, vlm_inference (+ server logs)", "all components"]], { colW: [2.4, 7.2, 2.5], rowH: 0.62 });

  dense("A7 · Testing and automation", ["Layer", "What is verified"], [
    ["pytest · " + D.n_tests + " tests", "every artifact present, non-empty and loadable · α(0)=0 and monotonic · facet rules · stock/price/leaf guardrails · cold-start routing · ranker (CPU/GPU paths, multi-thread regression) · eval sanity · VLM fallback · all Flask endpoints and Swagger · flow report structure"],
    ["Playwright", "Swagger page and all six Streamlit tabs render without Streamlit exceptions; buttons are clicked (Replace in Cart, Inspect with Qwen3-VL, Send request, Explain with Qwen3-VL); screenshots must be non-trivial"],
    ["run_e2e.sh", "1 env + outputs hierarchy → 2 pipeline → 3 pytest → 4 start Flask :5000 + Streamlit :8501 → 5 Playwright → 6 artifact audit (32+ artifacts + 1,500 images); always stops only the servers it started"],
    ["Determinism", "seed 42; the headline metrics were identical across two full from-scratch runs"], ["VLM independence", "tests force USE_VLM=0; the VLM paths are exercised with a stub and the live server only in the UI run"]], { colW: [2.4, 9.7], rowH: 0.8 });

  // A8-A10 full tables
  const cats = Object.keys(D.slices.category).sort();
  const r8 = [["Category", "Positives", "XGB R@1", "XGB R@5", "XGB NDCG@5", "XGB MRR", "XGB CTR@3", "Best baseline R@5", "Lift vs best baseline"]];
  cats.forEach((c) => { const v = D.slices.category[c], x = v["Hybrid+XGBoost"], b = Math.max(v["Graph-only"]["recall@5"], v["Content-only"]["recall@5"]); r8.push([c.replace(/_/g, " "), String(x.n_positive), f3(x["recall@1"]), f3(x["recall@5"]), f3(x["ndcg@5"]), f3(x.mrr), f3(x["ctr_replay@3"]), f3(b), "+" + (100 * (x["recall@5"] / b - 1)).toFixed(0) + "%"]); });
  s = L.content("A8 · Per-category metrics for the production policy");
  table(s, r8, { x: 0.6, y: 1.4, w: 12.1, colW: [2.4, 1.0, 1.1, 1.1, 1.3, 1.1, 1.2, 1.5, 1.4], fs: 12, rowH: 0.45 });
  note(s, "Hybrid+XGBoost against the better single-signal baseline per leaf. All four policies per slice: outputs/metrics/offline_eval_slices.csv.", 6.4);

  const nodes = Object.keys(D.slices.fulfillment_node).sort();
  dense("A9 · Full per-node metrics", ["Node", "Policy", "Positives", "R@5", "NDCG@5", "MRR", "AEP@5", "CTR@3", "Cart-rec.@3"],
    nodes.flatMap((n) => ["Graph-only", "Hybrid+XGBoost"].map((p, i) => { const v = D.slices.fulfillment_node[n][p]; return [i ? "" : n, { text: p, options: { color: POLC[p], bold: true } }, String(v.n_positive), f3(v["recall@5"]), f3(v["ndcg@5"]), f3(v.mrr), f3(v["aep@5"]), f3(v["ctr_replay@3"]), f3(v["cart_recovery_replay@3"])]; })),
    { colW: [1.9, 1.9, 1.0, 1.0, 1.1, 1.0, 1.0, 1.0, 1.2], rowH: 0.43, align: ["left", "left"].concat(Array(7).fill("center")), note: "Graph-only and Hybrid+XGBoost shown; Content-only and Hybrid are in offline_eval_slices.csv." });

  const tiers = ["cold (N=0)", "low (1-4)", "mid (5-24)", "high (25+)"];
  dense("A10 · Full per-tier metrics (N_i history)", ["Tier", "Policy", "Positives", "R@1", "R@5", "NDCG@5", "MRR", "AEP@5"],
    tiers.flatMap((t) => POL_ORDER.map((p, i) => { const v = D.slices.cold_start_tier[t][p]; return [i ? "" : t, { text: p, options: { color: POLC[p], bold: true } }, i ? "" : String(v.n_positive), f3(v["recall@1"]), f3(v["recall@5"]), f3(v["ndcg@5"]), f3(v.mrr), f3(v["aep@5"])]; })),
    { colW: [1.9, 2.2, 1.1, 1.1, 1.1, 1.2, 1.2, 1.3], rowH: 0.3, fs: 10.5, align: ["left", "left"].concat(Array(6).fill("center")) });

  // galleries
  s = L.content("A11 · Feature visualisations");
  [["category_stockout_heatmap.png", 0.6, 1.35], ["embedding_umap_clusters.png", 6.75, 1.35], ["covisitation_network_sample.png", 0.6, 4.05], ["pairwise_feature_distributions.png", 6.75, 4.05]].forEach((g) => pic(s, OUTP("feature_visualizations", g[0]), g[1], g[2], 5.95, 2.6, { frame: true }));
  note(s, "Top: stock-out heatmap by category and node; embedding map (t-SNE; umap-learn is installed but crashes on NumPy 2). Bottom: co-visitation network sample; pairwise feature distributions.", 6.7);
  s = L.content("A12 · Training and evaluation plots");
  [["shap_feature_importance.png", 0.6, 1.35], ["recall_ndcg_at_k_comparison.png", 6.75, 1.35], ["cold_vs_warm_slice_lift.png", 0.6, 4.05], ["end_to_end_flow_metrics.png", 6.75, 4.05]].forEach((g) => pic(s, OUTP("plots", g[0]), g[1], g[2], 5.95, 2.6, { frame: true }));

  // second examples
  FLOW_KEYS.forEach((f, i) => {
    const ex = FL(f).examples[1], t = ex.trace;
    s = L.content("A" + (13 + i) + " · Flow " + (i + 1) + ", ex. 2: " + t.title);
    table(s, stageRows(ex.metrics), { x: 0.6, y: 1.35, w: 6.2, colW: [1.55, 0.7, 0.75, 0.85, 2.35], fs: 10, rowH: 0.42, align: ["left", "center", "center", "center", "left"] });
    T(s, t.source + " at " + t.node + ": N_i = " + t.N_i + ", α = " + t.alpha.toFixed(3) + ", pool " + t.pool_size + " → " + t.n_eligible + " eligible; " + ex.metrics.n_events + " held-out events, " + ex.metrics.n_positive + " recovered.", { x: 0.6, y: 5.2, w: 6.2, h: 0.9, fontSize: 12.5, color: C.INK });
    pic(s, ASSET("f" + (i + 1) + "_e2b.png"), 7.0, 1.35, 5.7, 5.0, { frame: true, align: "right", valign: "top" });
    note(s, "Streamlit Tab 6 replacement cards for example 2; ticks mark the SKU the cohort actually recovered the cart with.", 6.75);
  });

  dense("A18 · Engineering lessons from building and testing it", ["Issue", "Symptom", "Resolution"], [
    ["XGBoost CUDA predict off the main thread", "Flask worker call killed the process / exit code 127", "CPU copy of the same model for per-request scoring; CUDA for batches ≥ 2,000 rows on the main thread; regression test"],
    ["Streamlit 1.12 limits", "nested columns error; local image paths not served; $…$ rendered as LaTeX", "stacked buttons, PIL images, escape dollar signs, avoid newer APIs"], ["umap-learn on NumPy 2", "np.infty import crash", "guard the import and fall back to t-SNE, title says so"],
    ["No Windows faiss-gpu wheel", "index stays on CPU", "backend chain faiss-gpu → faiss-cpu → torch matmul; index saved in CPU format"], ["IPS estimates unstable", "low-overlap policies gave inflated SNIPS", "headline uses replay CTR / cart-recovery; SNIPS masked below 30 supporting events"],
    ["shap import chain", "absl/transformers import failure", "XGBoost native pred_contribs for SHAP"], ["Stray dev servers", "ports 5000/8501 left busy", "scripts stop only the PIDs they started (taskkill by PID)"]], { colW: [3.2, 4.1, 4.8], rowH: 0.66 });

  dense("A19 · Repository layout", ["Path", "Contents"], [
    ["config/settings.py", "pydantic settings; creates the outputs/ hierarchy on import"], ["scripts/run_pipeline.py", "env → data → embeddings → graph → viz → ranker → eval → flows → feedback"], ["src/data/", "synthetic_catalog, feature_store (inventory, unit price, facet validator, badges), feature_visualizer"],
    ["src/models/", "covisitation_graph, multimodal_encoder (+VectorIndex), hybrid_retriever, substitution_ranker, runtime"], ["src/llm/qwen_vl_client.py", "OpenAI-compatible VLM client, circuit breaker, rule fallback"], ["src/evaluation/", "offline_metrics (+latency benchmark), flow_report (5 flows × 2 examples, stage metrics)"],
    ["src/api/ · src/ui/", "Flask service + Swagger; 6-tab Streamlit workbench"], ["tests/ · run_e2e.sh/.ps1", D.n_tests + " pytest tests, Playwright verifier, end-to-end automation"], ["presentation/", "this deck: prepare_data.py → deck_data.json → build_deck.js (pptxgenjs), assets/ crops, capture_flow_shots.py"]], { colW: [3.4, 8.7], rowH: 0.52 });

  // ================================================================= 10 GLOSSARY
  divider(10, "Glossary and abbreviations", "Plain-language definitions of the domain and technical terms used in this deck", ["Key domain concepts", "Key technical concepts", "Full glossary A–Z", "Abbreviations"]);

  const cardGrid = (title, items, color) => {
    const s2 = L.content(title);
    items.forEach((it, i) => {
      const x = 0.6 + (i % 4) * 3.07, y = 1.4 + Math.floor(i / 4) * 2.65;
      s2.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.93, h: 2.5, rectRadius: 0.08, fill: { color: C.LIGHT }, line: { color: C.LIGHT, width: 0 }, shadow: L.shadow() });
      T(s2, it[0], { x: x + 0.15, y: y + 0.12, w: 2.63, h: 0.5, fontSize: 15, bold: true, color, fontFace: FH, valign: "middle" });
      T(s2, it[1], { x: x + 0.15, y: y + 0.68, w: 2.63, h: 1.75, fontSize: 11.5, color: C.INK });
    });
    return s2;
  };
  cardGrid("Key domain concepts", [
    ["Out-of-stock (OOS)", "The item a shopper wants is unavailable at their fulfilment node right now. A per-node fact, not a catalogue fact."],
    ["SKU", "Stock-keeping unit: one unique sellable variant (brand, size, colour, pack). The unit of everything here."],
    ["Substitution", "Offering an in-stock, equivalent product instead of the unavailable one, ranked and explained."],
    ["Cart recovery", "The shopper accepts a substitute and completes the purchase that would otherwise have been lost. The positive label."],
    ["Cold-start SKU", "A new or rarely-seen item with no behavioural history (N_i = 0); only its image and text are known."],
    ["Fulfilment node", "A store or warehouse that can serve an order. Stock, and therefore eligibility, is evaluated per node."],
    ["Safety stock", "Minimum units required at the node (≥ 2 here) before a product may be offered, so the order can really be fulfilled."],
    ["PDP / OOS page", "Product detail page where the shopper lands; the out-of-stock version shows the replacement list."],
  ], C.RED);
  cardGrid("Key technical concepts", [
    ["α (alpha) and τ (tau)", "α = N/(N+τ) is the weight on behaviour. τ (15) is the evidence count at which graph and content count equally."],
    ["Co-visitation graph", "A directed graph: an edge i→j says shoppers who could not buy i switched to j, weighted by recency (time decay)."],
    ["PPMI", "Positive pointwise mutual information: how much more often j follows i than chance, clipped at 0. Removes popularity bias."],
    ["CLIP embedding", "A vector from a vision-language model that places images and text in one space; near vectors look and read alike."],
    ["FAISS index", "A library for fast nearest-neighbour search over vectors; returns the most similar SKUs in about 0.4 ms."],
    ["Hard facet / guardrail", "A non-negotiable attribute rule (size, diet, wattage…) or availability check applied before any ranking."],
    ["XGBoost re-ranker", "A gradient-boosted tree model that scores each eligible candidate's probability of being accepted."],
    ["VLM (Qwen3-VL)", "A vision-language model that reads product images and phrases explanations; never chooses the substitute."],
  ], C.BLUE);

  const G = [
    ["Attribute badge", "short label such as ‘Same Size’ or ‘12% Lower Unit Price’, computed from catalog data"], ["Attribute-Equivalence Precision (AEP@K)", "share of the top-K that satisfy the source's hard attributes"],
    ["Brand tier", "value / classic / premium positioning of a brand, a latent driver of acceptance in the synthetic data"], ["Calibration (ECE)", "how closely predicted probabilities match observed frequencies; ECE is the average gap"],
    ["Candidate pool", "FAISS neighbours plus graph neighbours before any guardrail (≈ 300)"], ["Circuit breaker", "temporarily stops calling a failing VLM (30 s) and serves fallbacks instead"],
    ["Cold-start tier", "N_i bucket: cold (0), low (1–4), mid (5–24), high (25+)"], ["Eligible set", "candidates that survive every guardrail and can be ranked"],
    ["Early stopping", "ending training when validation AUCPR stops improving (round 161)"], ["Equivalence precision", "share of any candidate set that satisfies the source's hard facets"],
    ["Facet", "a structured product attribute (size, gender, wattage, capacity, material…)"], ["Fusion score", "α·graph + (1−α)·content, before re-ranking"],
    ["Held-out (test) split", "20% of warm sessions plus half the cold sources, never used for training"], ["Hybrid policy", "α-weighted blend of graph and content, behind all guardrails"],
    ["Half-life (time decay)", "time for a pair's weight to halve; ≈ 5 minutes for λ = 0.0023 /s"], ["Learning curve", "training and validation loss by boosting round; shows convergence"],
    ["Leaf category", "the lowest category level (milk, tumbler…); rules and candidate pools are per leaf"], ["Logged propensity", "probability that the logging policy showed the item; used for IPS weighting"],
    ["Margin delta", "candidate margin minus source margin, a ranker feature"], ["Mean reciprocal rank (MRR)", "average of 1/rank of the recovered target"],
    ["N_i", "number of historical switches from the source SKU in the graph split"], ["Positive", "a held-out event whose switch was accepted and recovered the cart"],
    ["Rationale", "one short, grounded sentence explaining why a substitute fits"], ["Rejection reason", "the first guardrail a candidate failed, kept for audit"],
    ["Replay CTR / cart-recovery @3", "share of events whose clicked / recovering SKU is in the top-3"], ["Self-normalised IPS (SNIPS)", "counterfactual estimate using propensities; masked below 30 supporting events"],
    ["Session", "one shopper visit; the unit used for data splits and pair mining"], ["SHAP value", "contribution of each feature to a prediction; here XGBoost native pred_contribs"],
    ["Switch event", "an OOS moment followed by the SKU the shopper chose instead"], ["Target retention", "share of recovered targets still in the candidate set after a stage"],
    ["Unit price", "price per ounce/unit used to compare different pack sizes fairly"], ["Vertical", "top-level business area (grocery, apparel, electronics, home)"],
    ["Merchandiser", "the business user who manages the catalog and substitution rules"], ["Playwright", "browser automation used to capture the UI screenshots"],
    ["Swagger / OpenAPI", "machine-readable API description with a try-it-out page"], ["Transition probability", "row-normalised co-visitation weight: P(j | i)"],
  ];
  G.sort((a, b) => a[0].localeCompare(b[0]));
  for (let k = 0; k < 3; k++) {
    const part = G.slice(k * 12, k * 12 + 12);
    dense("Glossary A–Z (" + (k + 1) + " of 3): " + part[0][0].slice(0, 1) + "–" + part[part.length - 1][0].slice(0, 1), ["Term", "Meaning"], part.map((r) => [r[0], r[1]]), { colW: [3.6, 8.5], rowH: 0.4, fs: 11.5 });
  }

  const A = [
    ["A/B test", "controlled experiment", "online comparison of two experiences on real shoppers"], ["AEP", "Attribute-Equivalence Precision", "share of recommendations that satisfy hard attributes"], ["API", "Application Programming Interface", "the Flask HTTP service"],
    ["AUC", "Area Under the ROC Curve", "ranking quality of the acceptance model"], ["AUCPR", "Area Under the Precision-Recall Curve", "more informative than AUC for rare positives"], ["CI", "Continuous Integration", "automated test runs; VLM-free by design"],
    ["CLIP", "Contrastive Language-Image Pre-training", "joint image-text embedding model"], ["CPU / GPU", "Central / Graphics Processing Unit", "GPU = RTX 3090 here"], ["CRR", "Cart-Recovery Rate", "share of OOS moments ending in a recovered cart"],
    ["CSV / JSON", "Comma-separated values / JavaScript Object Notation", "metric and artifact file formats"], ["CTR", "Click-Through Rate", "share of lists whose item was clicked"], ["CUDA", "Compute Unified Device Architecture", "NVIDIA GPU compute platform"],
    ["ECE", "Expected Calibration Error", "mean gap between predicted and observed probability"], ["E2E", "End to end", "from raw data to screenshots and audit"], ["FAISS", "Facebook AI Similarity Search", "vector search library"],
    ["fp16", "16-bit floating point", "half precision used for CLIP on the GPU"], ["GaN", "Gallium nitride", "compact USB-C charger technology (a product leaf)"], ["IPS / SNIPS", "Inverse Propensity Scoring / Self-Normalised IPS", "counterfactual estimators"],
    ["KPI", "Key Performance Indicator", "CTR and cart-recovery rate"], ["LLM / VLM", "Large Language / Vision-Language Model", "Qwen3-VL is a VLM"], ["ML", "Machine Learning", ""],
    ["MRR", "Mean Reciprocal Rank", "average of 1/rank of the target"], ["NDCG", "Normalised Discounted Cumulative Gain", "rank-aware hit metric"], ["N_i", "history count of SKU i", "drives α"],
    ["OOS", "Out of Stock", "the triggering event"], ["PDP", "Product Detail Page", "where the OOS page is shown"], ["PMI / PPMI", "(Positive) Pointwise Mutual Information", "association strength used in the graph"],
    ["PNG", "Portable Network Graphics", "224×224 product renders and screenshots"], ["p50 / p95 / p99", "50th / 95th / 99th percentile", "latency percentiles"], ["SHAP", "SHapley Additive exPlanations", "feature attribution"],
    ["SKU", "Stock-Keeping Unit", "one sellable variant"], ["t-SNE / UMAP", "t-distributed Stochastic Neighbour Embedding / Uniform Manifold Approximation", "2-D embedding maps (t-SNE used here)"], ["UI", "User Interface", "Streamlit workbench"],
    ["USB-C", "Universal Serial Bus Type-C", "connector facet for chargers"], ["ViT-B-32", "Vision Transformer, base, 32-pixel patches", "the CLIP image tower"], ["VRAM", "Video RAM", "GPU memory, 24 GB, shared with the VLM"],
    ["XGB", "eXtreme Gradient Boosting", "the re-ranker"], ["α · τ · λ", "alpha · tau · lambda", "fusion weight · evidence prior · time-decay rate"],
  ];
  A.sort((a, b) => a[0].localeCompare(b[0]));
  const per = 13, parts = Math.ceil(A.length / per);
  for (let k = 0; k < parts; k++) {
    const part = A.slice(k * per, k * per + per);
    dense("Abbreviations (" + (k + 1) + " of " + parts + ")", ["Abbreviation", "Expansion", "Meaning in this project"], part, { colW: [2.0, 5.0, 5.1], rowH: 0.36, fs: 11.5 });
  }
};
