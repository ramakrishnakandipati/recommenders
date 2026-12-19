// Builds Dynamic_Feed_Ranking.pptx from outputs/{models,reports,screenshots,plots}.
// Usage (from presentation/): PPTX_SKILL_DIR=<pptx skill dir> node build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const SKILL = process.env.PPTX_SKILL_DIR;
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));

const ROOT = path.resolve(__dirname, "..");
const OUTFILE = path.join(__dirname, "Dynamic_Feed_Ranking.pptx");
const rd = (...p) => JSON.parse(fs.readFileSync(path.join(ROOT, "outputs", ...p), "utf8").replace(/\bNaN\b/g, "null"));
const M = rd("models", "metrics.json"), PS = rd("reports", "policy_sim.json"), PA = rd("reports", "pareto.json"), FA = rd("reports", "fairness.json");
const LA = rd("reports", "latency.json"), FL = rd("reports", "flows.json"), MC = rd("reports", "model_comparison.json"), DM = rd("data", "data_meta.json"), HP = rd("reports", "ple_history.json");
const ASSET = (f) => path.join(__dirname, "assets", f);
const SHOT = (f) => path.join(ROOT, "outputs", "screenshots", f);
const PLOT = (f) => path.join(ROOT, "outputs", "plots", f);

const THEME = {
  name: "Two-Sided Teal", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "10272F", lt1: "FFFFFF", dk2: "114B5F", lt2: "EAF3F4", accent1: "1B9E77", accent2: "E08A1E", accent3: "D1495B",
    accent4: "5E6B7A", accent5: "8FC1CF", accent6: "3A6EA5", hlink: "3A6EA5", folHlink: "5E6B7A" },
};
// hex copies for chart/table options (scheme colors are not allowed there)
const H = { ink: "10272F", teal: "114B5F", tint: "EAF3F4", green: "1B9E77", amber: "E08A1E", coral: "D1495B", slate: "5E6B7A", sky: "8FC1CF", blue: "3A6EA5", grey: "C9D3D8", pale: "F5F9F9" };
const POL = { pure_relevance: H.slate, margin_only: H.amber, balanced: H.green };
const POLN = { pure_relevance: "Pure relevance", margin_only: "Margin-only", balanced: "Balanced (constrained)" };

const pc = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const f3 = (x) => (x == null || Number.isNaN(x) ? "n/a" : x.toFixed(3));
const f2 = (x) => x.toFixed(2);
const usd = (x, d = 0) => `$${Number(x).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d })}`;
const sgn = (x, d = 0) => `${x >= 0 ? "+" : "-"}${Math.abs(x).toFixed(d)}`;

// ---- derived numbers used on several slides
const PO = PS.policies, BAL = PO.balanced, REL = PO.pure_relevance, MAR = PO.margin_only;
const L50 = (k) => LA[k].p50, L95 = (k) => LA[k].p95;
const RK = MC.stage2_ranking, RT = MC.stage1_retrieval, VLM = MC.stage2b_vlm;

(async () => {
  // ---- story crops from the Streamlit screenshots (full-resolution columns of the flow tabs)
  const crops = {};
  const FLOWSHOT = { distressed_stay: "tab6_flow1_distressed_stay.png", cold_start: "tab6_flow2_cold_start.png", margin_cancel: "tab6_flow3_margin_cancel.png", dinner_ads: "tab6_flow4_dinner_ads.png" };
  const COL = [{ left: 378, width: 612 }, { left: 1004, width: 612 }];
  for (const [fid, file] of Object.entries(FLOWSHOT)) {
    const meta = await sharp(SHOT(file)).metadata();
    for (let c = 0; c < 2; c++) {
      for (const [part, top, h] of [["funnel", 405, 335], ["top2", 1760, 235]]) {
        const out = `${fid}_${"AB"[c]}_${part}.png`;
        await sharp(SHOT(file)).extract({ left: COL[c].left, top, width: COL[c].width, height: Math.min(h, meta.height - top) }).toFile(ASSET(out));
        crops[out] = ASSET(out);
      }
    }
  }
  const TOPCROP = (f, h) => ({ left: 300, top: 110, width: 1400, height: h });
  for (const [src, dst, h] of [["tab1_live_feed_simulator.png", "tour1.png", 1850], ["tab2_pareto_tradeoff.png", "tour2.png", 1500], ["tab3_model_diagnostics_gpu.png", "tour3.png", 1600],
    ["tab4_liquidity_fairness.png", "tour4.png", 1500], ["tab5_vlm_copilot.png", "tour5.png", 1300]]) {
    const m = await sharp(SHOT(src)).metadata();
    await sharp(SHOT(src)).extract({ left: 300, top: 110, width: 1400, height: Math.min(h, m.height - 110) }).toFile(ASSET(dst));
  }

  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
  pres.title = "Dynamic Feed Ranking for Two-Sided Marketplaces"; pres.author = "Marketplace ML team"; pres.subject = "End-to-end flow, models, metrics, scenarios, glossary";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  const X0 = 0.6, CW = 12.13;

  pres.defineSlideMaster({ title: "COVER", background: { color: H.ink }, objects: [] });
  pres.defineSlideMaster({
    title: "SECTION", background: { color: H.teal },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.3, w: 11.5, h: 1.2, fontSize: 44, bold: true, color: C.background1, margin: 0, align: "left" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.6, w: 11.0, h: 2.4, fontSize: 18, color: C.accent5, margin: 0 }, text: "" } }],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: "FFFFFF" },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: X0, y: 0.35, w: CW, h: 0.8, fontSize: 28, bold: true, color: C.text2, margin: 0, valign: "middle", align: "left" }, text: "" } },
      { text: { text: "Dynamic Feed Ranking  |  geo-retrieval, multi-objective ranking, constrained re-ranking", options: { x: X0, y: 7.05, w: 9, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } }],
    slideNumber: { x: 12.2, y: 7.05, w: 0.55, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
  });

  // ---------------------------------------------------------------- helpers
  let nSlides = 0;
  const sections = [];
  let curSec = null;
  const beginSection = (title) => { pres.addSection({ title }); curSec = title; sections.push({ title, start: nSlides + 1 }); };
  const addSlide = (master = "CONTENT") => { nSlides++; return pres.addSlide({ masterName: master, sectionTitle: curSec }); };
  const content = (title, notes) => { const s = addSlide("CONTENT"); s.addText(title, { placeholder: "title" }); if (notes) s.addNotes(notes); return s; };
  const t = (s, text, x, y, w, h, o = {}) => s.addText(text, Object.assign({ x, y, w, h, margin: 0, fontSize: 14, color: C.text1, valign: "top", isTextBox: true }, o));
  const shadow = () => ({ type: "outer", color: "10272F", blur: 8, offset: 2, angle: 90, opacity: 0.14 });
  const card = (s, x, y, w, h, fill = C.background1) =>
    s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: H.grey, width: 0.75 }, shadow: shadow() });
  const tile = (s, x, y, w, h, big, label, color = C.accent1, sub) => {
    card(s, x, y, w, h);
    t(s, big, x + 0.15, y + 0.1, w - 0.3, h * 0.46, { fontSize: 30, bold: true, color, fontFace: "Cambria", valign: "middle" });
    t(s, label, x + 0.15, y + h * 0.56, w - 0.3, h * 0.26, { fontSize: 12, color: C.accent4 });
    if (sub) t(s, sub, x + 0.15, y + h * 0.78, w - 0.3, h * 0.2, { fontSize: 10, color: C.accent4 });
  };
  const bullets = (s, items, x, y, w, h, o = {}) => t(s, items.map((it, i) => ({ text: it, options: { bullet: { indent: 16 }, breakLine: i < items.length - 1, paraSpaceAfter: 6 } })), x, y, w, h, Object.assign({ fontSize: 14 }, o));
  const badge = (s, n, x, y, d = 0.42, fill = C.accent1) => {
    s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
    t(s, String(n), x, y, d, d, { fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
  };
  const imgSize = {};
  const img = async (s, file, x, y, maxW, maxH, o = {}) => {
    if (!imgSize[file]) { const m = await sharp(file).metadata(); imgSize[file] = [m.width, m.height]; }
    const [iw, ih] = imgSize[file];
    const k = Math.min(maxW / iw, maxH / ih);
    const w = iw * k, h = ih * k;
    const ox = o.center ? (maxW - w) / 2 : 0;
    s.addImage({ path: file, x: x + ox, y, w, h, altText: o.alt || path.basename(file) });
    return { w, h };
  };
  const frame = (s, x, y, w, h) => s.addShape(pres.ShapeType.rect, { x, y, w, h, fill: { color: "FFFFFF", transparency: 100 }, line: { color: H.grey, width: 1 } });
  const th = (text, o = {}) => ({ text, options: Object.assign({ bold: true, color: "FFFFFF", fill: { color: H.teal }, fontSize: 12, align: "left", valign: "middle" }, o) });
  const td = (text, o = {}) => ({ text: String(text), options: Object.assign({ fontSize: 12, color: H.ink, valign: "middle" }, o) });
  const table = (s, rows, x, y, w, colW, o = {}) =>
    s.addTable(rows, Object.assign({ x, y, w, colW, border: { type: "solid", pt: 0.5, color: H.grey }, fontSize: 12, margin: [0.04, 0.08, 0.04, 0.08], autoPage: false }, o));
  const chartBase = () => ({ showTitle: true, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: H.ink, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, catAxisLabelColor: H.slate, valAxisLabelColor: H.slate, valGridLine: { color: "E1E8EA", size: 0.5 },
    catGridLine: { style: "none" }, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: H.ink, legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: H.slate });
  const chevrons = (s, items, y, h, colors) => {
    const n = items.length, gap = 0.28, w = (CW - gap * (n - 1)) / n;
    items.forEach((it, i) => {
      const x = X0 + i * (w + gap);
      card(s, x, y, w, h);
      s.addShape(pres.ShapeType.roundRect, { x, y, w, h: 0.55, rectRadius: 0.08, fill: { color: colors ? colors[i] : H.teal }, line: { color: colors ? colors[i] : H.teal } });
      t(s, it.head, x + 0.12, y, w - 0.24, 0.55, { fontSize: 14, bold: true, color: C.background1, valign: "middle" });
      t(s, it.body, x + 0.12, y + 0.65, w - 0.24, h - 0.75, { fontSize: it.size || 14 });
      if (i < n - 1) s.addShape(pres.ShapeType.rightArrow, { x: x + w + 0.03, y: y + h / 2 - 0.12, w: gap - 0.06, h: 0.24, fill: { color: H.slate }, line: { color: H.slate } });
    });
  };
  const sectionSlide = (num, title, lines) => {
    beginSection(title);
    const s = addSlide("SECTION");
    t(s, num, 0.9, 1.2, 2.5, 1.1, { fontSize: 54, bold: true, color: C.accent2, fontFace: "Cambria" });
    s.addText(title, { placeholder: "title" });
    s.addText(lines.join("\n"), { placeholder: "body" });
    return s;
  };
  const takeaway = (s, text, y = 6.35) => { s.addShape(pres.ShapeType.roundRect, { x: X0, y, w: CW, h: 0.55, rectRadius: 0.08, fill: { color: H.tint }, line: { color: H.tint } });
    t(s, text, X0 + 0.2, y, CW - 0.4, 0.55, { fontSize: 14, bold: true, color: C.text2, valign: "middle" }); };

  // ================================================================ 1 COVER
  beginSection("Overview");
  let s = addSlide("COVER");
  t(s, "GPU-ACCELERATED MARKETPLACE AI", 0.9, 1.5, 9, 0.4, { fontSize: 16, bold: true, color: C.accent2, charSpacing: 4 });
  t(s, "Dynamic Feed Ranking for Two-Sided Marketplaces", 0.9, 2.1, 11.2, 1.7, { fontSize: 48, bold: true, color: C.background1, fontFace: "Cambria", valign: "top" });
  t(s, "Balancing user affinity against inventory liquidity, seller fairness, cancellation risk and net margin: geo-retrieval, multi-objective ranking and constrained re-ranking", 0.9, 4.0, 10.8, 1.1, { fontSize: 20, color: C.accent5 });
  t(s, "End-to-end flow  |  all models compared  |  overall, flow-level and stage-level metrics  |  Streamlit stories  |  appendix and glossary", 0.9, 5.5, 11.5, 0.4, { fontSize: 14, color: C.background2 });
  t(s, "RTX 3090 (CUDA)  |  Two-Tower + FAISS, PLE + PAL, Lagrangian / DPP / GSP re-ranker  |  local qwen3-vl-30b-a3b-instruct", 0.9, 6.0, 11.5, 0.4, { fontSize: 12, color: C.accent5 });
  s.addNotes("Cover. The deck follows the repository README: problem, end-to-end flow, all models with comparison metrics, flow-level and stage-level metrics, Streamlit scenario stories, appendix and glossary. All numbers are read from outputs/ at build time.");

  // ================================================================ 2 TOC (filled at the end)
  const tocSlide = content("Table of contents");

  // ================================================================ 3 EXEC SUMMARY
  s = content("Executive summary", "Numbers are from outputs/models/metrics.json, reports/policy_sim.json, reports/latency.json and reports/model_comparison.json.");
  const dMargin = (BAL.net_margin / REL.net_margin - 1) * 100, dGmv = (BAL.gmv / REL.gmv - 1) * 100, coldX = BAL.cold_start_exposure_share / REL.cold_start_exposure_share;
  tile(s, X0, 1.4, 2.9, 1.45, `${LA.total.p50.toFixed(1)} ms`, "pipeline p50 per request", C.accent1, `p95 ${LA.total.p95.toFixed(1)} ms, 4 stages, CUDA`);
  tile(s, X0 + 3.08, 1.4, 2.9, 1.45, `${sgn(dMargin, 0)}%`, "net margin vs relevance", C.accent2, `GMV ${sgn(dGmv, 1)}%, 500 simulated sessions`);
  tile(s, X0 + 6.16, 1.4, 2.9, 1.45, `${coldX.toFixed(1)}x`, "cold-start exposure", C.accent6, `${pc(BAL.cold_start_exposure_share)} vs ${pc(REL.cold_start_exposure_share)}`);
  tile(s, X0 + 9.24, 1.4, 2.9, 1.45, `${f3(M.cancel.auc)}`, "pCancel AUC (calibrated)", C.accent3, `pCTR ${f3(M.ctr.auc_observed)} | pCVR ${f3(M.cvr.auc)} | pRepeat ${f3(M.repeat.auc)}`);
  bullets(s, [
    "One request flows through four stages: geo + ANN retrieval, a 5-head PLE ranker, a value utility, and a constrained re-ranker (fairness duals, liquidity, DPP diversity, GSP ads).",
    `The balanced policy earns the most GMV (${usd(BAL.gmv)}) and ${sgn(dMargin, 0)}% more net margin than pure relevance, but gives up overall fairness (Gini ${f3(BAL.exposure_gini)} vs ${f3(REL.exposure_gini)}) and fill rate (${f3(BAL.fill_rate)} vs ${f3(REL.fill_rate)}).`,
    "A plain logistic / ridge baseline is as good as the PLE on this synthetic data; the PLE's value here is one multi-task, position-aware model for five heads, not raw accuracy.",
    `The hard geo filter makes ${pc(1 - RT.geo_filter_click_coverage, 0)} of logged clicks unreachable, which caps retrieval recall for every model; the two-tower still beats popularity at Recall@20 (${f3(RT["Two-Tower (ours)"].recall_at_20)} vs ${f3(RT.Popularity.recall_at_20)}).`,
    "Everything is reproducible with one command (bash run_e2e.sh); 36 tests pass and a Streamlit control tower with 6 tabs documents each scenario.",
  ], X0, 3.1, CW, 3.6, { fontSize: 15 });

  // ================================================================ SECTION 1: CONTEXT
  sectionSlide("1", "Context and documentation", ["The two-sided ranking problem, what the system optimises, and how the repository documents the end-to-end flow"]);

  s = content("Why feed ranking in a two-sided marketplace is hard", "Relevance alone starves new sellers, strands perishable inventory and ignores margin and cancellations.");
  card(s, X0, 1.4, 5.5, 4.6); card(s, X0 + 6.63, 1.4, 5.5, 4.6);
  t(s, "Demand side: the traveller / diner", X0 + 0.25, 1.55, 5.0, 0.4, { fontSize: 18, bold: true, color: C.text2, fontFace: "Cambria" });
  bullets(s, ["Wants the most relevant, well-priced, close option", "Is time-sensitive: tonight vs next month", "Dislikes cancellations and long ETAs", "Returns only if the experience was good (repeat)"], X0 + 0.25, 2.1, 4.2, 3.8, { fontSize: 18, paraSpaceAfter: 14 });
  t(s, "Supply side: the seller and the platform", X0 + 6.88, 1.55, 5.0, 0.4, { fontSize: 18, bold: true, color: C.text2, fontFace: "Cambria" });
  bullets(s, ["Perishable inventory (rooms expire, kitchens saturate)", "New sellers need exposure before they have data", "Take rate, subsidies and fulfilment cost set net margin", "Ads must never hurt the user experience"], X0 + 6.88, 2.1, 4.2, 3.8, { fontSize: 18, paraSpaceAfter: 14 });
  s.addShape(pres.ShapeType.ellipse, { x: 5.9, y: 3.1, w: 1.5, h: 1.5, fill: { color: H.green }, line: { color: H.green } });
  t(s, "Feed ranker", 5.9, 3.1, 1.5, 1.5, { fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
  takeaway(s, `A pure-relevance feed gives new sellers only ${pc(REL.cold_start_exposure_share)} of exposure; the constrained feed lifts that to ${pc(BAL.cold_start_exposure_share)} while keeping GMV above the baseline.`);

  s = content("What the system optimises", "Utility and constraints from the README.");
  card(s, X0, 1.4, CW, 1.55);
  t(s, "Utility(u, i) = w_ctr * pCTR  +  w_margin * pCVR * (1 - pCancel) * NetMargin  +  w_gmv * pCVR * E[GMV]  +  w_repeat * pRepeat  -  lambda_eta * Friction", X0 + 0.25, 1.5, CW - 0.5, 0.75, { fontSize: 16, bold: true, color: C.text2, valign: "middle" });
  t(s, "NetMargin(i) = E[GMV] * TakeRate  -  Subsidy  -  FulfilmentCost        (each term is max-abs scaled per request so weights are comparable)", X0 + 0.25, 2.3, CW - 0.5, 0.5, { fontSize: 14, color: C.accent4, valign: "middle" });
  const cons = [["Seller fairness", "Lagrangian multipliers mu_s lift sellers below their exposure floor; cold-start prior"], ["Liquidity", "Boost inventory expiring in <48 h; throttle the last unit of an overloaded seller"],
    ["Diversity", "Greedy DPP over category, price tier and H3 sub-zone similarity"], ["Sponsored slots", "GSP auction at slots 3 and 8 behind a quality and CVR guardrail"]];
  cons.forEach((c, i) => { const x = X0 + (i % 2) * 6.15; const y = 3.2 + Math.floor(i / 2) * 1.5; card(s, x, y, 5.95, 1.3); badge(s, i + 1, x + 0.2, y + 0.4, 0.5);
    t(s, c[0], x + 0.9, y + 0.12, 4.9, 0.4, { fontSize: 16, bold: true, color: C.text2 }); t(s, c[1], x + 0.9, y + 0.55, 4.9, 0.7, { fontSize: 13 }); });
  takeaway(s, "Five weights and three constraint families are exposed as sliders in the UI and as JSON in the API.", 6.35);

  s = content("Documentation at a glance", "README.md is the entry point; Swagger lives at /apidocs; every artifact is under outputs/.");
  const docCols = [
    ["Repository", ["config/settings.yaml: sizes, seeds, weights, ports, LLM endpoint", "src/data: synthetic marketplace + feature store", "src/models: two-tower, PLE + PAL, training, model comparison", "src/ranking: utility, re-ranker, pipeline, reports, flows", "src/api, src/ui: Flask + Swagger, Streamlit (6 tabs)"]],
    ["Documentation and artifacts", ["README.md: Mermaid architecture, math, curl examples, results", "/apidocs: OpenAPI for every endpoint", "outputs/models: checkpoints, FAISS index, metrics.json", "outputs/reports: policy, Pareto, fairness, latency, flows, model comparison", "outputs/plots, screenshots, logs"]],
    ["Run and verify", ["bash run_e2e.sh: install, data, train, tests, servers, UI check", "pytest tests/test_pipeline.py: 36 tests", "tests/verify_ui_playwright.py: 10 views, screenshots", "Optional: LM Studio on :1234 for the live VLM", "Mock mode keeps offline runs deterministic"]]];
  docCols.forEach((c, i) => { const x = X0 + i * 4.1; card(s, x, 1.4, 3.93, 5.1); badge(s, i + 1, x + 0.2, 1.55, 0.45, [C.accent1, C.accent6, C.accent2][i]);
    t(s, c[0], x + 0.8, 1.55, 3.0, 0.45, { fontSize: 17, bold: true, color: C.text2, valign: "middle", fontFace: "Cambria" }); bullets(s, c[1], x + 0.2, 2.2, 3.55, 4.2, { fontSize: 15, paraSpaceAfter: 10 }); });

  // ================================================================ SECTION 2: END-TO-END FLOW
  sectionSlide("2", "End-to-end flow", ["Online request path, offline lifecycle, data, and a detailed walk through each of the four stages"]);

  s = content("Online flow: one request through four stages", "Latencies are p50 over 300 requests (reports/latency.json), FAISS-CPU backend on this machine.");
  chevrons(s, [
    { head: "Request", body: "user id, metro or H3 cell, hour, lead days, weekend, business weights", size: 14 },
    { head: "1  Geo + ANN", body: `H3 k-ring / metro mask, stock > 0, user tower, FAISS top-200\nRecall@20 ${f3(RT["Two-Tower (ours)"].recall_at_20)}`, size: 14 },
    { head: "2  PLE ranker", body: `pCTR, pCVR, pCancel, E[GMV], pRepeat on CUDA (bf16)\nAUC ${f3(M.ctr.auc_observed)} / ${f3(M.cvr.auc)} / ${f3(M.cancel.auc)}`, size: 14 },
    { head: "3  Utility", body: "net margin, GMV, cancel risk, friction, repeat; max-abs scaled terms", size: 14 },
    { head: "4  Re-rank", body: `mu_s fairness, liquidity, DPP, GSP ads\nGini ${f3(BAL.exposure_gini)}`, size: 14 },
    { head: "Feed", body: "20 slots with decomposed scores, badges, waterfall counts, stage latency", size: 14 }], 1.4, 3.4, [H.slate, H.green, H.blue, H.amber, H.coral, H.teal]);
  [["Stage 1", L50("stage1_geo_faiss"), L95("stage1_geo_faiss"), C.accent1], ["Stage 2", L50("stage2_ple_gpu"), L95("stage2_ple_gpu"), C.accent6], ["Stage 3", L50("stage3_utility"), L95("stage3_utility"), C.accent2], ["Stage 4", L50("stage4_constrained_rerank"), L95("stage4_constrained_rerank"), C.accent3]]
    .forEach((st, i) => tile(s, X0 + i * 3.06, 4.95, 2.9, 1.3, `${st[1].toFixed(1)} ms`, `${st[0]} p50`, st[3], `p95 ${st[2].toFixed(1)} ms`));
  takeaway(s, `Total p50 ${LA.total.p50.toFixed(1)} ms, p95 ${LA.total.p95.toFixed(1)} ms; response assembly adds ${LA.assemble.p50.toFixed(1)} ms.`, 6.45);

  s = content("Offline lifecycle: one command, six steps", "run_e2e.sh is idempotent and cleans up the servers it started.");
  chevrons(s, [
    { head: "1  Install", body: "venv, CUDA torch 2.6, FAISS, Playwright; verify CUDA, FAISS and LLM", size: 14 },
    { head: "2  Data", body: `${DM.n_users.toLocaleString()} users, ${DM.n_listings.toLocaleString()} listings, ${DM.n_impressions.toLocaleString()} impressions, ${DM.n_listings.toLocaleString()} listing images`, size: 14 },
    { head: "3  Train", body: "two-tower (12 ep), FAISS index, PLE + PAL and a position-blind PLE (early stop), Platt calibration", size: 14 },
    { head: "4  Reports", body: "policy sim (500 sessions), Pareto (12 presets), fairness, latency, 4 flows", size: 14 },
    { head: "5  Test", body: "36 pytest tests: math, GPU forwards, fairness, API", size: 14 },
    { head: "6  Serve + verify", body: "Flask :5000, Streamlit :8501, Playwright over 10 views, screenshots", size: 14 }], 1.4, 3.6, [H.slate, H.blue, H.green, H.amber, H.coral, H.teal]);
  card(s, X0, 5.25, CW, 1.15);
  t(s, "Everything lands in outputs/: data/ (parquet + 1,200 images), models/ (.pt, FAISS index, metrics.json), plots/ (7 PNG), reports/ (JSON + flows.md), screenshots/ (10 PNG), logs/.", X0 + 0.25, 5.3, CW - 0.5, 1.05, { fontSize: 14, valign: "middle" });
  takeaway(s, "Seeded generator, deterministic dual state in flows: the same command reproduces every number in this deck.", 6.5);

  s = content("Data: a synthetic lodging and delivery marketplace", "Generated by src/data/generate_marketplace_data.py with seed 42.");
  tile(s, X0, 1.4, 2.9, 1.3, DM.n_users.toLocaleString(), "users (3 price tiers)", C.accent1, "home H3 cell, preferred categories");
  tile(s, X0 + 3.08, 1.4, 2.9, 1.3, DM.n_listings.toLocaleString(), "listings across 4 metros", C.accent6, `${DM.cold_start_listings} cold-start, ${DM.distressed_listings} distressed`);
  tile(s, X0 + 6.16, 1.4, 2.9, 1.3, DM.n_impressions.toLocaleString(), "logged impressions", C.accent2, "20-slot sessions, 30% randomised");
  tile(s, X0 + 9.24, 1.4, 2.9, 1.3, "1,200", "listing card images", C.accent3, "quality drives blur and noise");
  bullets(s, ["Listings carry H3 cell, category, price, take rate 10-28%, subsidy, fulfilment cost, stock 1-20, hours to expiry, cancel rate and an exposure quota.", "Labels follow a generative chain: examination by slot, click, booking, cancellation, GMV, margin, 30-day repeat.", "A hidden quality drives every probability; the models only see a noisy image-quality proxy, which is the cold-start signal.", "30% of sessions are randomised-order exploration, which makes the position effect identifiable."], X0, 2.95, 6.4, 3.4, { fontSize: 14 });
  const dt = [[th("Funnel label"), th("Rate", { align: "right" })], [td("CTR (click / impression)"), td(pc(DM.ctr), { align: "right" })], [td("CVR (booking / click)"), td(pc(DM.cvr_given_click), { align: "right" })], [td("Cancel (cancel / booking)"), td(pc(DM.cancel_given_book), { align: "right" })], [td("Repeat (repeat / completed)"), td(pc(DM.repeat_given_completed), { align: "right" })]];
  table(s, dt, 7.4, 3.05, 5.3, [3.5, 1.8], { rowH: 0.45 });
  t(s, "Splits by day: train 48,000, validation 6,000, test 6,000 impressions.", 7.4, 5.45, 5.3, 0.6, { fontSize: 12, color: C.accent4 });

  s = content("Position bias is real in the logs, so ranking must correct for it", "ctr_by_slot comes from data_meta.json.");
  const slots = Object.keys(DM.ctr_by_slot).map(Number).sort((a, b) => a - b);
  s.addChart(pres.charts.LINE, [{ name: "Observed CTR", labels: slots.map(String), values: slots.map((k) => DM.ctr_by_slot[k]) }],
    Object.assign(chartBase(), { x: X0, y: 1.4, w: 7.3, h: 4.8, title: "Observed CTR by feed slot (all impressions)", chartColors: [H.green], lineSize: 3, lineDataSymbolSize: 7, showLegend: false, valAxisLabelFormatCode: "0%", showValue: false,
      showCatAxisTitle: true, catAxisTitle: "slot (1 = top)", catAxisTitleColor: H.slate, catAxisTitleFontSize: 11 }));
  bullets(s, [`CTR falls from ${pc(DM.ctr_by_slot["1"])} at slot 1 to ${pc(DM.ctr_by_slot["20"])} at slot 20, mostly because users never examine lower slots.`, "Training uses P(click) = P(examined | slot) x P(click | examined): the position tower only exists during training (PAL).", "At inference the slot input is dropped, so the model scores relevance, not where the logging policy happened to place an item.", "Debiasing check on the test split: Spearman vs the true P(click | examined) is 0.742 for PAL vs 0.723 for a position-blind PLE."], 8.2, 1.5, 4.5, 4.6, { fontSize: 14 });
  takeaway(s, "The gain from PAL is modest on this data and only appeared once 30% of sessions were randomised.", 6.4);

  // ---------------- Stage 1
  s = content("Stage 1: geo filter, two-tower retrieval and the vector index", "Waterfall counts come from flows.json (balanced policy, first two flows).");
  const wf = (f, e) => FL.flows[f].examples[e].policies.balanced.waterfall;
  const w1 = wf(0, 0), w2 = wf(1, 0);
  s.addChart(pres.charts.BAR, [{ name: "Flow 1A Miami (tonight)", labels: ["Catalog", "After geo", "In stock", "Retrieved"], values: [w1.all, w1.after_geo, w1.after_availability, w1.after_retrieval] },
    { name: "Flow 2A Austin (fairness)", labels: ["Catalog", "After geo", "In stock", "Retrieved"], values: [w2.all, w2.after_geo, w2.after_availability, w2.after_retrieval] }],
    Object.assign(chartBase(), { x: X0, y: 1.4, w: 5.8, h: 4.2, barDir: "col", title: "Candidate waterfall (listings)", chartColors: [H.green, H.blue], showValue: true, dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisHidden: true, valGridLine: { style: "none" } }));
  bullets(s, [
    "Hard filter first: stays by metro destination, dining and delivery by H3 k-ring (k = 8); stock > 0. It runs as a GPU boolean mask before any vector scoring.",
    "Two towers (user + context, listing + supply) trained with in-batch InfoNCE, logQ correction, metro-homogeneous batches and id-dropout for cold start.",
    `Vector index backend: ${LA.backend}; index search ${M.retrieval.latency.p50_ms.toFixed(2)} ms p50, stage total ${L50("stage1_geo_faiss").toFixed(1)} ms p50 (target <15 ms). FAISS-GPU, then torch-CUDA exact search, are automatic fallbacks.`,
    `Only ${pc(RT.geo_filter_click_coverage)} of logged test clicks fall inside the geo filter: the other ${pc(1 - RT.geo_filter_click_coverage)} are unreachable by any retriever.`], 6.7, 1.4, 6.05, 4.5, { fontSize: 14 });
  takeaway(s, `Recall@20 / @50 / @200: ${f3(RT["Two-Tower (ours)"].recall_at_20)} / ${f3(RT["Two-Tower (ours)"].recall_at_50)} / ${f3(RT["Two-Tower (ours)"].recall_at_200)} (counted over all ${RT.n_queries} test clicks).`, 6.2);

  // ---------------- Stage 2 architecture
  s = content("Stage 2: PLE multi-task ranker with a PAL position tower", "27 numeric features plus 7 categorical embeddings feed the shared projection.");
  const bx = (x, y, w, h, text, fill, o = {}) => { s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill } });
    t(s, text, x + 0.08, y, w - 0.16, h, Object.assign({ fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" }, o)); };
  const arrow = (x, y, w) => s.addShape(pres.ShapeType.rightArrow, { x, y, w, h: 0.28, fill: { color: H.slate }, line: { color: H.slate } });
  bx(X0, 2.2, 1.9, 1.6, "Inputs\n27 numeric\n7 embeddings", H.slate); arrow(2.55, 2.85, 0.45);
  bx(3.05, 2.2, 1.7, 1.6, "Shared projection\n(64-d)", H.blue); arrow(4.8, 2.85, 0.45);
  bx(5.3, 1.6, 2.6, 2.8, "CGC layers x2\nshared experts x2\ntask experts x2 per task\ngate per task", H.green); arrow(7.95, 2.85, 0.45);
  ["pCTR", "pCVR", "pCancel", "E[GMV]", "pRepeat"].forEach((h, i) => bx(8.5, 1.45 + i * 0.6, 1.5, 0.5, h, [H.green, H.blue, H.coral, H.amber, H.teal][i], { fontSize: 12 }));
  [["BCE", ""], ["BCE (ESMM)", ""], ["BCE | booked", ""], ["Huber log-GMV", ""], ["BCE | completed", ""]].forEach((h, i) => t(s, h[0], 10.1, 1.45 + i * 0.6, 2.6, 0.5, { fontSize: 12, valign: "middle", color: C.accent4 }));
  bx(5.3, 4.75, 2.6, 0.95, "PAL position tower\nslot embedding to exam logit", H.coral, { fontSize: 12 });
  t(s, "training only; multiplies the relevance logit so P(click) = P(exam) x P(click | exam)", 8.1, 4.75, 4.6, 0.95, { fontSize: 13, valign: "middle" });
  bullets(s, ["Masked losses: CVR via ESMM on all rows, cancel on bookings, GMV on bookings, repeat on completed bookings", "bf16 autocast, grad clipping, early stopping on validation loss (best epoch kept); Platt calibration on validation positives"], X0, 5.85, CW, 0.9, { fontSize: 13 });

  // ---------------- Stage 3 worked example
  const ex = FL.flows[0].examples[0], top = ex.policies.balanced.top5[0];
  s = content("Stage 3: utility of one real candidate, term by term", "Item is rank 1 of flow 1 example A; numbers from flows.json.");
  const nmCalc = top.e_gmv * top.take_rate - top.subsidy - top.fulfillment_cost;
  const rows3 = [[th("Quantity"), th("Value", { align: "right" }), th("How it is used")],
    [td("pCTR / pCVR / pCancel"), td(`${f3(top.pCTR)} / ${f3(top.pCVR)} / ${f3(top.pCancel)}`, { align: "right" }), td("from the PLE heads (CVR and cancel Platt-calibrated)")],
    [td("pRepeat"), td(f3(top.pRepeat), { align: "right" }), td("long-term retention term")],
    [td("E[GMV]"), td(usd(top.e_gmv, 2), { align: "right" }), td("exp of the log-GMV head")],
    [td("Take rate / subsidy / fulfilment"), td(`${pc(top.take_rate, 1)} / ${usd(top.subsidy, 2)} / ${usd(top.fulfillment_cost, 2)}`, { align: "right" }), td("seller unit economics")],
    [td("Net margin"), td(usd(top.net_margin, 2), { align: "right" }), td("E[GMV] x take - subsidy - fulfilment")],
    [td("Friction penalty"), td(f3(top.friction), { align: "right" }), td("ETA, surge and seller cancel rate")],
    [td("Utility (scaled)"), td(f3(top.utility), { align: "right", bold: true }), td("weighted sum of max-abs scaled terms")],
    [td("Fairness / liquidity bonus"), td(`${f3(top.fairness_bonus)} / ${f3(top.liquidity_bonus)}`, { align: "right" }), td("added in Stage 4")],
    [td("Final score, rank"), td(`${f3(top.final_score)}, #${top.rank}`, { align: "right", bold: true }), td(`relevance-only rank would be #${top.unconstrained_rank}`)]];
  table(s, rows3, X0, 1.4, 8.2, [2.7, 2.1, 3.4], { rowH: 0.46 });
  card(s, 9.1, 1.4, 3.63, 4.6);
  t(s, "Reading the example", 9.3, 1.5, 3.3, 0.4, { fontSize: 16, bold: true, color: C.text2, fontFace: "Cambria" });
  bullets(s, [`Listing #${top.listing_id} is a ${top.category.replace("_", " ")} at ${usd(top.base_price)}`, `Net margin ${usd(top.net_margin, 2)} is the main reason it ranks well`, "Utility is a value score; Stage 4 then adds marketplace terms"], 9.3, 2.0, 3.3, 3.9, { fontSize: 13 });
  takeaway(s, "Every item in the API response carries this decomposition, which is also what the VLM auditor explains.", 6.3);

  // ---------------- Stage 4 components
  s = content("Stage 4: four constraint families on the GPU", "All components are torch tensor ops in src/ranking/constrained_reranker.py.");
  const c4 = [["Lagrangian fairness pacing", "mu_s <- clip(mu_s + eta (target_s - trailing_s) / target_s, 0, 3)", "bonus = strength x (0.15 mu_s + 0.25 x cold-start flag)", C.accent1],
    ["Liquidity and perishability", "bonus = boost x 0.25 x urgency(hours) when hours < 48 and stock > 0", "scarcity penalty when stock = 1 and the seller is over quota", C.accent2],
    ["DPP / MMR diversity", "kernel L = diag(q) [(1-lam) I + lam S] diag(q), greedy MAP", "S from category, price tier, H3 sub-zone; lam = 0 equals score order", C.accent6],
    ["GSP sponsored slots", "rank by bid x pCTR; winner pays the minimum CPC to hold its rank", "guardrail: pCVR >= 0.01 and quality percentile >= 0.35; slots 3 and 8", C.accent3]];
  c4.forEach((c, i) => { const x = X0 + (i % 2) * 6.15, y = 1.4 + Math.floor(i / 2) * 2.45; card(s, x, y, 5.95, 2.25);
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.2, y: y + 0.2, w: 0.55, h: 0.55, fill: { color: [H.green, H.amber, H.blue, H.coral][i] }, line: { color: [H.green, H.amber, H.blue, H.coral][i] } });
    t(s, String(i + 1), x + 0.2, y + 0.2, 0.55, 0.55, { fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    t(s, c[0], x + 0.95, y + 0.2, 4.8, 0.5, { fontSize: 17, bold: true, color: C.text2, fontFace: "Cambria", valign: "middle" });
    t(s, c[1], x + 0.25, y + 0.9, 5.45, 0.65, { fontSize: 13 }); t(s, c[2], x + 0.25, y + 1.55, 5.45, 0.65, { fontSize: 13, color: C.accent4 }); });
  takeaway(s, "Weights from the UI sliders (fairness_strength, liquidity_boost, diversity_lambda) scale these terms; zero disables a constraint.", 6.4);

  // ---------------- Lagrangian convergence
  s = content("Fairness: exposure shares, Lorenz curves, duals", "From reports/fairness.json; image is outputs/plots/seller_fairness.png.");
  const fg = FA.group_share;
  t(s, `Cold-start sellers hold ${pc(FA.group_population_share["cold-start"], 0)} of listings. Exposure share: pure relevance ${pc(fg.pure_relevance["cold-start"])}, margin-only ${pc(fg.margin_only["cold-start"])}, balanced ${pc(fg.balanced["cold-start"])}. Gini: ${f3(FA.gini.pure_relevance)} / ${f3(FA.gini.margin_only)} / ${f3(FA.gini.balanced)}.`, X0, 1.35, CW, 0.7, { fontSize: 14 });
  const ir = await img(s, PLOT("seller_fairness.png"), X0, 2.1, CW, 3.9, { center: true, alt: "Seller fairness plots" });
  frame(s, X0 + (CW - ir.w) / 2, 2.1, ir.w, ir.h);
  takeaway(s, `Margin-only concentrates exposure (Gini ${f3(FA.gini.margin_only)}); the balanced policy stays close to pure relevance (${f3(FA.gini.balanced)}) while serving cold-start sellers.`, 6.3);

  // ---------------- Serving
  s = content("Serving: Flask API with Swagger", "Routes from src/api/app.py; docs at /apidocs.");
  const ap = [[th("Route"), th("Purpose")], [td("GET /health"), td("CUDA device, VRAM, model versions, index backend, LLM live or mock")], [td("POST /api/v1/rank"), td("full 4-stage ranking, waterfall, decomposed scores, stage latency")],
    [td("POST /api/v1/simulate_policy"), td("500-session comparison of three policies")], [td("POST /api/v1/flow, GET /api/v1/flows"), td("worked flows with metrics at every stage")],
    [td("POST /api/v1/llm/audit_feed"), td("explain a ranking, tag a listing image, turn a goal into weights")], [td("GET /api/v1/reports/<name>, /meta, /listing/<id>"), td("saved reports, personas, listing card and economics")]];
  table(s, ap, X0, 1.4, 7.4, [3.2, 4.2], { rowH: 0.62 });
  card(s, 8.3, 1.4, 4.43, 4.45);
  t(s, "Reliability", 8.5, 1.5, 4.0, 0.4, { fontSize: 16, bold: true, color: C.text2, fontFace: "Cambria" });
  bullets(s, ["Pydantic validation: bad input returns HTTP 400", "Request id header and JSON request log", "Thread lock around the shared pipeline", "Dual state frozen unless update_duals is set", "LLM probe 1 s, cached; mock on failure"], 8.5, 2.0, 4.0, 3.7, { fontSize: 13 });
  takeaway(s, "Contract tests cover health, rank, simulate, flow and audit endpoints, plus the 400 paths.", 6.3);

  // ---------------- VLM
  s = content("Local multimodal LLM: qwen3-vl-30b-a3b-instruct as co-pilot", "Endpoint http://127.0.0.1:1234 (LM Studio); automatic mock fallback.");
  card(s, X0, 1.4, 5.95, 3.4); card(s, X0 + 6.18, 1.4, 5.95, 3.4);
  t(s, "1  Listing quality and cold-start tagging", X0 + 0.25, 1.5, 5.5, 0.45, { fontSize: 16, bold: true, color: C.text2, fontFace: "Cambria" });
  bullets(s, ["Input: the card image plus the description", "Output: quality score, ambiance tags, visual issues, price tier and CTR / CVR priors", "Gives a new listing a prior before it has any interaction data"], X0 + 0.25, 2.05, 5.5, 2.7, { fontSize: 14 });
  t(s, "2  Ranking auditor and merchandising co-pilot", X0 + 6.43, 1.5, 5.5, 0.45, { fontSize: 16, bold: true, color: C.text2, fontFace: "Cambria" });
  bullets(s, ["Explains why an item was boosted or throttled using the real score decomposition", "Turns a PM goal into clamped JSON weights, with an optional simulator dry-run", "Example: maximise weekend hotel fill in Miami without hurting cancellations"], X0 + 6.43, 2.05, 5.5, 2.7, { fontSize: 14 });
  const vl = VLM && VLM["Qwen3-VL (live)"];
  t(s, vl ? `Live check on ${VLM.n} listings: Spearman vs true quality ${f3(vl.spearman)} (heuristic mock ${f3(VLM["Heuristic mock"].spearman)}), ${vl.latency_s.toFixed(1)} s per call, ${pc(vl.valid_json_rate, 0)} valid JSON.` : "Live endpoint was not reachable when the comparison was run; mock results only.", X0, 5.05, CW, 0.7, { fontSize: 14 });
  takeaway(s, "Every response carries its mode (live or mock), so a screenshot or a number always says which path produced it.", 6.0);

  // ================================================================ SECTION 3: MODELS
  sectionSlide("3", "Models and comparison across the flow", ["Every model and component, what it is compared against at its stage, and what the numbers say"]);

  s = content("Model inventory: what runs at each stage", "Metrics from outputs/models/metrics.json and outputs/reports/model_comparison.json.");
  const inv = [[th("Component"), th("Stage"), th("Role"), th("Headline metric")],
    [td("Geo + stock filter (rule)"), td("1"), td("hard feasibility: metro / H3 k-ring, stock > 0"), td(`keeps ${pc(RT.geo_filter_click_coverage, 0)} of logged clicks`)],
    [td("Two-tower + InfoNCE"), td("1"), td("user x listing embeddings for candidate recall"), td(`Recall@50 ${f3(RT["Two-Tower (ours)"].recall_at_50)}`)],
    [td("FAISS index (cpu / gpu / torch)"), td("1"), td("top-200 inner-product search"), td(`${M.retrieval.latency.p50_ms.toFixed(2)} ms p50 (${LA.backend})`)],
    [td("PLE ranker with PAL"), td("2"), td("5 heads: CTR, CVR, cancel, GMV, repeat"), td(`AUC ${f3(M.ctr.auc_observed)} / ${f3(M.cvr.auc)} / ${f3(M.cancel.auc)} / ${f3(M.repeat.auc)}`)],
    [td("Position-blind PLE (ablation)"), td("2"), td("same net, no position tower"), td(`Spearman ${f3(M.debiasing.spearman_true_pclick_naive)} vs PAL ${f3(M.debiasing.spearman_true_pclick_PAL)}`)],
    [td("Platt calibrators"), td("2"), td("fix cancel, CVR and repeat probabilities"), td(`cancel logloss ${f3(M.cancel.logloss_raw)} to ${f3(M.cancel.logloss_calibrated)}`)],
    [td("Value utility"), td("3"), td("net-margin aware scalar per candidate"), td("no learned parameters")],
    [td("Constrained re-ranker"), td("4"), td("duals, liquidity, DPP, GSP ads"), td(`Gini ${f3(BAL.exposure_gini)}, cold ${pc(BAL.cold_start_exposure_share)}`)],
    [td("Qwen3-VL (LM Studio)"), td("side"), td("listing tagging, audit, goal to weights"), td(vl ? `${vl.latency_s.toFixed(1)} s per call` : "mock only")]];
  table(s, inv, X0, 1.35, CW, [3.0, 0.8, 4.4, 3.93], { rowH: 0.5 });

  s = content("Stage 1 comparison: two-tower vs popularity vs random", "Random is the expected recall of a uniform ranking inside the geo-filtered pool; clicks outside the filter count as misses for every model.");
  const rm = ["Random (geo-filtered)", "Popularity", "Two-Tower (ours)"], rk = ["recall_at_20", "recall_at_50", "recall_at_200"];
  s.addChart(pres.charts.BAR, rm.map((m) => ({ name: m.replace(" (ours)", ""), labels: ["Recall@20", "Recall@50", "Recall@200"], values: rk.map((k) => RT[m][k]) })),
    Object.assign(chartBase(), { x: X0, y: 1.4, w: 7.4, h: 4.6, barDir: "col", barGapWidthPct: 60, title: `Retrieval recall over ${RT.n_queries} test clicks`, chartColors: [H.sky, H.slate, H.green], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisLabelFormatCode: "0.0" }));
  bullets(s, [`At the top of the list the two-tower wins: Recall@20 ${f3(RT["Two-Tower (ours)"].recall_at_20)} vs ${f3(RT.Popularity.recall_at_20)} for popularity and ${f3(RT["Random (geo-filtered)"].recall_at_20)} for random.`, `At Recall@200 popularity is level (${f3(RT.Popularity.recall_at_200)} vs ${f3(RT["Two-Tower (ours)"].recall_at_200)}) and random is not far behind, because the geo pool is small.`, `${pc(1 - RT.geo_filter_click_coverage, 0)} of clicks sit outside the hard geo filter and cannot be recalled by any model.`, "Stage 1 is a cheap candidate generator; ranking quality is decided in Stage 2."], 8.3, 1.5, 4.43, 4.5, { fontSize: 14 });
  takeaway(s, "Personalised retrieval helps most where it matters (top 20), but the margin over popularity is small on synthetic data.", 6.3);

  s = content("Stage 2 comparison: AUC per task across four models", "Popularity uses listing impression history as score; logistic and ridge use the same features plus one-hot categoricals. Test split 6,000 impressions.");
  const names = ["Popularity", "Logistic / Ridge", "PLE (position-blind)", "PLE + PAL (ours)"];
  const tk = [["ctr", "pCTR (all rows)"], ["cvr", "pCVR (clicks)"], ["cancel", "pCancel (bookings)"], ["repeat", "pRepeat (completed)"]];
  s.addChart(pres.charts.BAR, names.map((n) => ({ name: n, labels: tk.map((k) => k[1]), values: tk.map((k) => RK[n][k[0]].auc) })),
    Object.assign(chartBase(), { x: X0, y: 1.4, w: 7.6, h: 4.7, barDir: "col", barGapWidthPct: 50, title: "Test AUC by task", chartColors: [H.sky, H.slate, H.amber, H.green], showValue: true, dataLabelFormatCode: "0.00", dataLabelFontSize: 10, dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisMinVal: 0.4, valAxisMaxVal: 0.85, valAxisLabelFormatCode: "0.00", valAxisMajorUnit: 0.1 }));
  const best = (k) => Math.max(...names.map((n) => RK[n][k].auc));
  const rows2 = [[th("Task"), th("Best model"), th("Best AUC", { align: "right" }), th("PAL", { align: "right" })]].concat(tk.map(([k, lab]) => { const bn = names.find((n) => RK[n][k].auc === best(k)); return [td(lab.split(" ")[0]), td(bn), td(f3(best(k)), { align: "right" }), td(f3(RK["PLE + PAL (ours)"][k].auc), { align: "right" })]; }));
  rows2.push([td("log-GMV R2"), td("Logistic / Ridge"), td(f3(RK["Logistic / Ridge"].gmv.r2), { align: "right" }), td(f3(RK["PLE + PAL (ours)"].gmv.r2), { align: "right" })]);
  table(s, rows2, 8.5, 1.5, 4.23, [1.2, 1.5, 0.8, 0.73], { rowH: 0.5, fontSize: 11 });
  t(s, "The simple baseline matches or beats the PLE on three of four tasks. PAL wins only on pRepeat AUC and the debiasing check on the next slide.", 8.5, 5.0, 4.23, 1.2, { fontSize: 13, color: C.accent4 });
  takeaway(s, "A single multi-task PLE with position debiasing is competitive, not dominant, on this synthetic data.", 6.3);

  s = content("Debiasing and calibration: where PAL and Platt help", "From metrics.json and model_comparison.json.");
  const sp = [["Popularity", RK.Popularity.ctr.spearman_true_pclick], ["Logistic / Ridge", RK["Logistic / Ridge"].ctr.spearman_true_pclick], ["PLE (position-blind)", RK["PLE (position-blind)"].ctr.spearman_true_pclick], ["PLE + PAL", RK["PLE + PAL (ours)"].ctr.spearman_true_pclick]];
  s.addChart(pres.charts.BAR, [{ name: "Spearman", labels: sp.map((x) => x[0]), values: sp.map((x) => x[1]) }],
    Object.assign(chartBase(), { x: X0, y: 1.4, w: 5.9, h: 4.4, barDir: "bar", title: "Spearman vs true P(click | examined)", chartColors: [H.green], showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd", showLegend: false, valAxisMinVal: 0, valAxisMaxVal: 1 }));
  const cal = [[th("Head"), th("Logloss raw", { align: "right" }), th("calibrated", { align: "right" }), th("ECE raw", { align: "right" }), th("calibrated", { align: "right" })]].concat(["cvr", "cancel", "repeat"].map((k) => [td(k), td(f3(M[k].logloss_raw), { align: "right" }), td(f3(M[k].logloss_calibrated), { align: "right" }), td(f3(M[k].ece_raw), { align: "right" }), td(f3(M[k].ece_calibrated), { align: "right" })]));
  table(s, cal, 6.8, 1.5, 5.93, [1.2, 1.2, 1.2, 1.15, 1.18], { rowH: 0.5, fontSize: 11 });
  bullets(s, [`PAL beats the position-blind PLE on both checks (${f3(M.debiasing.spearman_true_pclick_PAL)} vs ${f3(M.debiasing.spearman_true_pclick_naive)}), but the logistic baseline scores higher on this synthetic target.`, `Calibration lowers logloss for cancel and repeat; for CVR it is neutral (${f3(M.cvr.logloss_calibrated)} vs ${f3(M.cvr.logloss_raw)}). ECE of pCTR on observed clicks: ${f3(M.ctr.ece_observed)}.`], 6.8, 4.2, 5.93, 1.9, { fontSize: 13 });
  takeaway(s, "Eval rows are small for cancel (159) and repeat (124), so those AUCs carry wide error bars.", 6.3);

  s = content("Qwen3-VL vs the mock and a simple image feature", "24 random listings; ground truth is the latent listing quality used to generate labels. Live calls via LM Studio.");
  const vv = [["Image-quality proxy feature", VLM["Image-quality proxy feature (img_quality)"].spearman], ["Heuristic mock", VLM["Heuristic mock"].spearman], ["Qwen3-VL (live)", vl ? vl.spearman : null]].filter((x) => x[1] != null);
  s.addChart(pres.charts.BAR, [{ name: "Spearman", labels: vv.map((x) => x[0]), values: vv.map((x) => x[1]) }],
    Object.assign(chartBase(), { x: X0, y: 1.4, w: 6.5, h: 4.3, barDir: "bar", title: `Spearman vs latent quality (n = ${VLM.n})`, chartColors: [H.blue], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: false, valAxisMinVal: 0, valAxisMaxVal: 1 }));
  tile(s, 7.5, 1.4, 2.5, 1.5, vl ? `${vl.latency_s.toFixed(1)} s` : "n/a", "live latency per listing", C.accent6);
  tile(s, 10.2, 1.4, 2.5, 1.5, vl ? pc(vl.valid_json_rate, 0) : "n/a", "valid JSON responses", C.accent1);
  bullets(s, ["The VLM does not beat a precomputed image-quality feature, nor the heuristic, at ranking quality on these synthetic cards.", "Its value is structured output (tags, issues, price tier, priors) and natural-language explanation, not a better quality score.", "The mock keeps tests deterministic and the pipeline usable when LM Studio is off."], 7.5, 3.1, 5.23, 3.0, { fontSize: 14 });
  takeaway(s, "Treat the VLM as a co-pilot for cold-start priors and explanations; do not replace a learned image feature with it.", 6.3);

  s = content("Stage 3 and 4 comparison: three ranking policies over 500 sessions", "Oracle expected-value simulator with inventory depletion; reports/policy_sim.json.");
  const pk = ["pure_relevance", "margin_only", "balanced"];
  s.addChart(pres.charts.BAR, [{ name: "GMV ($ thousand)", labels: pk.map((k) => POLN[k]), values: pk.map((k) => PO[k].gmv / 1000) }, { name: "Net margin ($ thousand)", labels: pk.map((k) => POLN[k]), values: pk.map((k) => PO[k].net_margin / 1000) }],
    Object.assign(chartBase(), { x: X0, y: 1.4, w: 5.9, h: 4.6, barDir: "col", barGapWidthPct: 60, title: "Outcome per 500 sessions ($ thousand)", chartColors: [H.blue, H.amber], showValue: true, dataLabelFormatCode: "0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisHidden: true, valGridLine: { style: "none" } }));
  const mt = [["GMV", (p) => usd(p.gmv)], ["Net margin", (p) => usd(p.net_margin)], ["Cancel rate", (p) => pc(p.cancel_rate)], ["Fill rate", (p) => f3(p.fill_rate)], ["Distressed fill", (p) => f3(p.distressed_fill_rate)], ["Exposure Gini", (p) => f3(p.exposure_gini)], ["Cold-start share", (p) => pc(p.cold_start_exposure_share)], ["Ad revenue", (p) => usd(p.ad_revenue)]];
  const pt = [[th("Metric"), th("Relevance", { align: "right" }), th("Margin", { align: "right" }), th("Balanced", { align: "right" })]].concat(mt.map(([n, f]) => [td(n), ...pk.map((k) => td(f(PO[k]), { align: "right" }))]));
  table(s, pt, 6.7, 1.5, 6.03, [1.8, 1.4, 1.4, 1.43], { rowH: 0.48, fontSize: 11 });
  takeaway(s, "Margin-only wins net margin but halves fill; balanced wins GMV and cold-start exposure but gives up some fill rate versus relevance.", 6.3);

  s = content("Models across the flow: where each stage adds value", "Summary of the comparison: baseline vs our model at each stage.");
  const mx = [[th("Stage"), th("Baseline"), th("Our model"), th("Metric"), th("Verdict")],
    [td("1 Retrieval"), td("Popularity"), td("Two-tower + FAISS"), td(`Recall@20 ${f3(RT.Popularity.recall_at_20)} vs ${f3(RT["Two-Tower (ours)"].recall_at_20)}`), td("small win")],
    [td("2 pCTR"), td("Logistic"), td("PLE + PAL"), td(`AUC ${f3(RK["Logistic / Ridge"].ctr.auc)} vs ${f3(RK["PLE + PAL (ours)"].ctr.auc)}`), td("baseline ahead")],
    [td("2 pCVR"), td("Logistic"), td("PLE + PAL"), td(`AUC ${f3(RK["Logistic / Ridge"].cvr.auc)} vs ${f3(RK["PLE + PAL (ours)"].cvr.auc)}`), td("baseline ahead")],
    [td("2 pCancel"), td("Logistic"), td("PLE + PAL"), td(`AUC ${f3(RK["Logistic / Ridge"].cancel.auc)} vs ${f3(RK["PLE + PAL (ours)"].cancel.auc)}`), td("tie")],
    [td("2 pRepeat"), td("Logistic"), td("PLE + PAL"), td(`AUC ${f3(RK["Logistic / Ridge"].repeat.auc)} vs ${f3(RK["PLE + PAL (ours)"].repeat.auc)}`), td("small win")],
    [td("2 E[GMV]"), td("Ridge"), td("PLE + PAL"), td(`R2 ${f3(RK["Logistic / Ridge"].gmv.r2)} vs ${f3(RK["PLE + PAL (ours)"].gmv.r2)}`), td("baseline ahead")],
    [td("3-4 Policy"), td("Pure relevance"), td("Balanced"), td(`GMV ${sgn(dGmv, 1)}%, NM ${sgn(dMargin, 0)}%`), td("clear win")],
    [td("4 Exposure"), td("Pure relevance"), td("Balanced"), td(`cold share ${pc(REL.cold_start_exposure_share)} to ${pc(BAL.cold_start_exposure_share)}`), td("clear win")]];
  table(s, mx, X0, 1.35, CW, [1.6, 2.0, 2.2, 4.4, 1.93], { rowH: 0.52, fontSize: 12 });
  takeaway(s, "The value comes from the system (utility plus constraints), more than from any single model.", 6.3);

  // ================================================================ SECTION 4: METRICS
  sectionSlide("4", "Metrics: overall, stage and flow", ["Model quality, business outcomes, latency per stage, and the metrics logged inside each worked flow"]);

  s = content("Overall metrics scorecard", "All values from outputs/ at build time.");
  [[`${f3(M.ctr.auc_observed)}`, "pCTR AUC", `ECE ${f3(M.ctr.ece_observed)}`, C.accent1], [`${f3(M.cvr.auc)}`, "pCVR AUC", `${M.cvr.n_eval} eval rows`, C.accent6], [`${f3(M.cancel.auc)}`, "pCancel AUC", `${M.cancel.n_eval} eval rows`, C.accent3], [`${f3(M.repeat.auc)}`, "pRepeat AUC", `${M.repeat.n_eval} eval rows`, C.accent2]]
    .forEach((x, i) => tile(s, X0 + i * 3.06, 1.4, 2.9, 1.4, x[0], x[1], x[3], x[2]));
  [[`${f3(M.gmv.r2_log)}`, "log-GMV R2", `MAE ${f3(M.gmv.mae_log)}`, C.accent6], [`${f3(RT["Two-Tower (ours)"].recall_at_50)}`, "Recall@50", `@20 ${f3(RT["Two-Tower (ours)"].recall_at_20)}, @200 ${f3(RT["Two-Tower (ours)"].recall_at_200)}`, C.accent1], [`${usd(BAL.gmv)}`, "balanced GMV / 500 sessions", `${sgn(dGmv, 1)}% vs relevance`, C.accent2], [`${LA.total.p50.toFixed(0)} ms`, "pipeline p50", `p95 ${LA.total.p95.toFixed(0)} ms`, C.accent3]]
    .forEach((x, i) => tile(s, X0 + i * 3.06, 3.0, 2.9, 1.4, x[0], x[1], x[3], x[2]));
  t(s, `Hardware: ${M.gpu.device}, ${(M.gpu.total_mb / 1024).toFixed(0)} GB; training ${M.retrieval.train_s.toFixed(0)} s (two-tower) and ${M.ranker_train_s.toFixed(0)} s (rankers). Splits: ${M.splits.train.toLocaleString()} / ${M.splits.val.toLocaleString()} / ${M.splits.test.toLocaleString()} impressions. Seed 42.`, X0, 4.7, CW, 0.7, { fontSize: 14 });
  takeaway(s, "Model AUCs are moderate by design: the synthetic labels are noisy, so the numbers show relative behaviour, not production accuracy.", 5.6);

  s = content("Business metrics: the Pareto frontier of marketplace trade-offs", "12 presets, 200 sessions each; reports/pareto.json. Points on the frontier are not dominated on GMV, net margin, fill and Gini.");
  const pre = PA.presets;
  s.addChart(pres.charts.SCATTER, [{ name: "Exposure Gini", values: pre.map((p) => p.exposure_gini) }, { name: "GMV ($ thousand)", values: pre.map((p) => p.gmv / 1000) }],
    Object.assign(chartBase(), { x: X0, y: 1.4, w: 6.2, h: 4.8, title: "GMV vs exposure Gini across 12 presets", chartColors: [H.green], lineSize: 0, lineDataSymbolSize: 10, showLegend: false, showValAxisTitle: true, valAxisTitle: "GMV ($ thousand)", valAxisTitleColor: H.slate, valAxisTitleFontSize: 11, showCatAxisTitle: true, catAxisTitle: "exposure Gini (lower = fairer)", catAxisTitleColor: H.slate, catAxisTitleFontSize: 11 }));
  const front = pre.filter((p) => p.pareto_optimal);
  const pr = [[th("Preset"), th("GMV", { align: "right" }), th("NM", { align: "right" }), th("Fill", { align: "right" }), th("Gini", { align: "right" })]].concat(pre.map((p) => [td(p.preset.replace(/_/g, " ") + (p.pareto_optimal ? " *" : ""), { fontSize: 11 }), td(usd(p.gmv / 1000) + "k", { align: "right", fontSize: 11 }), td(usd(p.net_margin / 1000) + "k", { align: "right", fontSize: 11 }), td(f3(p.fill_rate), { align: "right", fontSize: 11 }), td(f3(p.exposure_gini), { align: "right", fontSize: 11 })]));
  table(s, pr, 7.0, 1.4, 5.73, [2.3, 0.9, 0.9, 0.8, 0.83], { rowH: 0.34, fontSize: 11 });
  takeaway(s, `${front.length} of ${pre.length} presets are Pareto-optimal (marked *): no single preset wins every metric, so weights are a business choice.`, 6.35);

  s = content("Stage-level metrics: latency budget per request", "reports/latency.json: 300 requests, warm; CUDA synchronised timers. Stage 2 and 4 are GPU-bound.");
  const lk = [["stage1_geo_faiss", "1 Geo + ANN"], ["stage2_ple_gpu", "2 PLE"], ["stage3_utility", "3 Utility"], ["stage4_constrained_rerank", "4 Re-rank"], ["assemble", "Assemble"]];
  s.addChart(pres.charts.BAR, [{ name: "p50", labels: lk.map((k) => k[1]), values: lk.map((k) => LA[k[0]].p50) }, { name: "p95", labels: lk.map((k) => k[1]), values: lk.map((k) => LA[k[0]].p95) }],
    Object.assign(chartBase(), { x: X0, y: 1.4, w: 7.4, h: 4.7, barDir: "col", barGapWidthPct: 60, title: "Latency per stage (ms)", chartColors: [H.green, H.amber], showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisHidden: true, valGridLine: { style: "none" } }));
  tile(s, 8.4, 1.4, 4.3, 1.5, `${LA.total.p50.toFixed(1)} ms`, "total p50", C.accent1, `p95 ${LA.total.p95.toFixed(1)} ms over ${LA.n} requests`);
  bullets(s, [`Stage 2 (${LA.stage2_ple_gpu.p50.toFixed(1)} ms) and Stage 4 (${LA.stage4_constrained_rerank.p50.toFixed(1)} ms) dominate; ANN search itself is ${M.retrieval.latency.p50_ms.toFixed(2)} ms.`, "These timings were taken with LM Studio holding the GPU, so a quiet machine is faster; an earlier run measured about 21 ms p50.", "Even so, the pipeline is far below a typical 100 ms feed budget."], 8.4, 3.1, 4.3, 3.0, { fontSize: 13 });
  takeaway(s, "Latency is measured end to end, not summed from parts: total includes request parsing and JSON assembly.", 6.35);

  // stage metrics table for flow examples
  const FLOWSN = FL.flows;
  const stageRows = (ex) => { const sm = ex.policies.balanced.stage_metrics; return [sm.stage1_geo_ann.catalog + " > " + sm.stage1_geo_ann.after_geo_filter, sm.stage2_ple.pCTR_mean.toFixed(3), sm.stage2_ple.pCancel_mean.toFixed(3), usd(sm.stage3_utility.net_margin_mean, 1), pc(sm.stage3_utility.negative_margin_share, 0), `${sm.stage4_rerank.cold_start_in_feed} / ${sm.stage4_rerank.distressed_in_feed}`, `${sm.stage4_rerank.ads_shown}/${sm.stage4_rerank.ads_eligible} (${sm.stage4_rerank.ads_rejected_by_guardrail} rej.)`, `${sm.stage4_rerank.top10_overlap_with_relevance}/10`]; };
  const stageLabels = ["1  catalog > after geo", "2  mean pCTR", "2  mean pCancel", "3  mean net margin", "3  negative-margin share", "4  cold-start / distressed in feed", "4  ads shown/eligible (rejected)", "4  top-10 overlap with relevance"];
  const shortNm = (f, e) => `${["1", "2", "3", "4"][f]}${"AB"[e]}`;
  s = content("Stage-level metrics inside the eight worked examples", "Balanced policy; flows.json stage_metrics.");
  const colsets = FLOWSN.flatMap((f, fi) => f.examples.map((e, ei) => ({ k: shortNm(fi, ei), v: stageRows(e) })));
  const st = [[th("Stage metric"), ...colsets.map((c) => th(c.k, { align: "right" }))]].concat(stageLabels.map((l, ri) => [td(l, { fontSize: 11 }), ...colsets.map((c) => td(c.v[ri], { align: "right", fontSize: 10 }))]));
  table(s, st, X0, 1.35, CW, [3.0, ...Array(8).fill(1.141)], { rowH: 0.46, fontSize: 10 });
  t(s, "Examples: 1A Miami budget tonight, 1B San Francisco luxury tomorrow, 2A Austin mid-tier, 2B New York budget, 3A New York luxury, 3B Miami mid-tier, 4A San Francisco diner, 4B Austin lunch.", X0, 5.8, CW, 0.5, { fontSize: 12, color: C.accent4 });
  takeaway(s, "A feed with 0 of 10 top slots in common with relevance (1A) is a different product, which is why every slot shows its relevance rank.", 6.35);

  s = content("Flow-level metrics: balanced vs pure relevance in each example", "balanced_vs_relevance_pct from flows.json, per 1,000 identical sessions.");
  const fr = [[th("Flow and example"), th("GMV", { align: "right" }), th("Net margin", { align: "right" }), th("Bookings", { align: "right" }), th("Distressed", { align: "right" }), th("Cold-start", { align: "right" })]];
  FLOWSN.forEach((f, fi) => f.examples.forEach((e, ei) => { const d = e.balanced_vs_relevance_pct; const c = (v) => td(`${sgn(v, 0)}%`, { align: "right", color: v >= 0 ? "14704F" : H.coral, bold: true });
    fr.push([td(`${fi + 1}${"AB"[ei]}  ${e.name.split("·").pop().trim().replace(/\uFFFD/g, "-")}`, { fontSize: 11 }), c(d.gmv), c(d.net_margin), c(d.bookings), c(d.distressed_bookings), c(d.cold_start_bookings)]); }));
  table(s, fr, X0, 1.35, CW, [4.6, 1.5, 1.5, 1.5, 1.5, 1.53], { rowH: 0.5, fontSize: 12 });
  takeaway(s, "Cold-start bookings rise in all eight examples; bookings fall in all eight, because the constrained feed sacrifices some relevance and fill.", 6.35);

  s = content("Flow-level metrics: net margin by policy", "outcomes in flows.json; oracle simulator.");
  const lab = FLOWSN.flatMap((f, fi) => f.examples.map((e, ei) => shortNm(fi, ei)));
  const ser = ["pure_relevance", "margin_only", "balanced"].map((k) => ({ name: POLN[k], labels: lab, values: FLOWSN.flatMap((f) => f.examples.map((e) => e.policies[k].outcomes.net_margin / 1000)) }));
  s.addChart(pres.charts.BAR, ser, Object.assign(chartBase(), { x: X0, y: 1.4, w: CW, h: 4.7, barDir: "col", barGapWidthPct: 50, title: "Net margin per 1,000 sessions ($ thousand)", chartColors: [H.slate, H.amber, H.green], showValue: true, dataLabelFormatCode: "0", dataLabelFontSize: 10, dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisHidden: true, valGridLine: { style: "none" } }));
  takeaway(s, "Margin-only maximises margin in most examples; balanced is close in several and ahead where cancellations are costly.", 6.35);

  // ================================================================ SECTION 5: STORIES
  sectionSlide("5", "Scenario stories", ["Four traveller and diner stories, each with a funnel screenshot, stage metrics, outcomes and the resulting top of the feed"]);

  const SHOTCROP = (fid, c, part) => ASSET(`${fid}_${"AB"[c]}_${part}.png`);
  const storyText = {
    distressed_stay: ["A traveller searches hours before check-in. Rooms expiring in under 48 hours are perishable revenue; the liquidity bonus lifts them when relevant.", "Lever: liquidity_boost"],
    cold_start: ["A new seller has no history, so a relevance-only feed never shows it. Lagrangian duals and a cold-start prior buy it fair exposure.", "Lever: fairness_strength"],
    margin_cancel: ["A merchandiser turns up margin and friction. The feed shifts from clicky items to profitable, low-cancellation ones.", "Levers: w_margin, lambda_eta"],
    dinner_ads: ["Dinner and lunch feeds mix diversity with sponsored slots. DPP spreads cuisines; the GSP guardrail screens weak ads.", "Levers: diversity_lambda, ads"],
  };
  for (const [fi, f] of FLOWSN.entries()) {
    const ids = f.id, [story, lever] = storyText[ids];
    // slide A: funnels
    s = content(`Story ${fi + 1}: ${f.title.replace(/^Flow \d+\s*\S\s*/, "").replace(/\s*\(.*\)$/, "")}`, `${story} ${lever}.`);
    t(s, story + "  " + lever + ".", X0, 1.3, CW, 0.7, { fontSize: 14 });
    for (let c = 0; c < 2; c++) { const ex = f.examples[c]; const x = X0 + c * 6.2;
            const r = await img(s, SHOTCROP(ids, c, "funnel"), x, 2.2, 5.9, 3.5, { alt: `Streamlit funnel for ${ex.name}` }); frame(s, x, 2.2, r.w, r.h); }
    const w0 = f.examples.map((e) => e.policies.balanced.waterfall);
    takeaway(s, `Candidate funnel: ${w0[0].all} > ${w0[0].after_geo} > ${w0[0].after_ranking} for A, and ${w0[1].all} > ${w0[1].after_geo} > ${w0[1].after_ranking} for B (Streamlit screenshot).`, 6.1);
    // slide B: outcomes table + top2
    s = content(`Story ${fi + 1} outcomes: three policies, per 1,000 sessions`, "Outcome tables from flows.json; right-hand screenshots are the top of the constrained feed in the Streamlit tab.");
    for (let c = 0; c < 2; c++) { const ex = f.examples[c]; const x = X0 + c * 6.2;
      const rows = [[th(`${shortNm(fi, c)}`), th("GMV", { align: "right" }), th("NM", { align: "right" }), th("Cancel", { align: "right" }), th("Dist.", { align: "right" }), th("Cold", { align: "right" })]];
      for (const k of pk) { const o = ex.policies[k].outcomes; rows.push([td(POLN[k].replace(" (constrained)", ""), { fontSize: 11 }), td(usd(o.gmv / 1000, 0) + "k", { align: "right", fontSize: 11 }), td(usd(o.net_margin / 1000, 1) + "k", { align: "right", fontSize: 11 }), td(pc(o.cancel_rate, 1), { align: "right", fontSize: 11 }), td(Math.round(o.distressed_bookings), { align: "right", fontSize: 11 }), td(Math.round(o.cold_start_bookings), { align: "right", fontSize: 11 })]); }
      table(s, rows, x, 1.4, 5.9, [1.6, 0.95, 0.9, 0.9, 0.75, 0.8], { rowH: 0.42, fontSize: 11 });
      const r = await img(s, SHOTCROP(ids, c, "top2"), x, 3.55, 5.9, 2.4, { alt: `Top of feed ${ex.name}` }); frame(s, x, 3.55, r.w, r.h); }
    const dd = f.examples.map((e) => e.balanced_vs_relevance_pct);
    takeaway(s, `Balanced vs relevance: A GMV ${sgn(dd[0].gmv, 0)}%, net margin ${sgn(dd[0].net_margin, 0)}%, cold-start ${sgn(dd[0].cold_start_bookings, 0)}%; B GMV ${sgn(dd[1].gmv, 0)}%, net margin ${sgn(dd[1].net_margin, 0)}%, cold-start ${sgn(dd[1].cold_start_bookings, 0)}%.`, 6.2);
  }

  s = content("Control tower tour: six tabs, one product", "Cropped Streamlit screenshots from outputs/screenshots.");
  const tour = [["tour1.png", "1  Live feed simulator"], ["tour2.png", "2  Trade-off and Pareto"], ["tour3.png", "3  Diagnostics and GPU"], ["tour4.png", "4  Liquidity and fairness"], ["tour5.png", "5  VLM co-pilot"]];
  for (let i = 0; i < 5; i++) { const x = X0 + i * 2.45; t(s, tour[i][1], x, 1.35, 2.3, 0.4, { fontSize: 12, bold: true, color: C.text2 }); const r = await img(s, ASSET(tour[i][0]), x, 1.8, 2.3, 4.3, { alt: tour[i][1] }); frame(s, x, 1.8, r.w, r.h); }
  takeaway(s, "Tab 6 (End-to-End Flows) is the source of the story slides; every number there is read from the API.", 6.35);

  // ================================================================ CONCLUSION
  beginSection("Conclusion");
  s = content("Takeaways and next steps", "Wrap-up.");
  card(s, X0, 1.4, 5.95, 4.7); card(s, X0 + 6.18, 1.4, 5.95, 4.7);
  t(s, "What we learned", X0 + 0.25, 1.55, 5.4, 0.45, { fontSize: 18, bold: true, color: C.text2, fontFace: "Cambria" });
  bullets(s, [`Constraints, not models, move the business: balanced GMV ${sgn(dGmv, 1)}%, net margin ${sgn(dMargin, 0)}%, cold-start exposure ${coldX.toFixed(1)}x.`, "Baselines are strong on synthetic data; keep them as a regression check.", "Position debiasing needs randomised traffic to be identifiable.", "Every stage is observable: waterfall, decomposed scores, latency."], X0 + 0.25, 2.1, 5.4, 3.9, { fontSize: 17, paraSpaceAfter: 12 });
  t(s, "Next steps", X0 + 6.43, 1.55, 5.4, 0.45, { fontSize: 18, bold: true, color: C.text2, fontFace: "Cambria" });
  bullets(s, ["Replace synthetic data with logged traffic; keep the 30% exploration slice", "Run FAISS-GPU on Linux or WSL and re-measure latency", "Fit duals online and add guardrail alerts on cancel rate", "A/B test the balanced preset against relevance by metro"], X0 + 6.43, 2.1, 5.4, 3.9, { fontSize: 17, paraSpaceAfter: 12 });

  // ================================================================ APPENDIX
  sectionSlide("A", "Appendix", ["Configuration, API example, diagnostic plots, tests, limitations and reproduction steps"]);

  const plotSlide = async (title, file, note, notes) => { const sl = content(title, notes); const r = await img(sl, PLOT(file), X0, 1.35, CW, 4.7, { center: true, alt: title }); frame(sl, X0 + (CW - r.w) / 2, 1.35, r.w, r.h); takeaway(sl, note, 6.3); };
  await plotSlide("A1  Training curves", "training_loss.png", `Two-tower and PLE training with early stopping (${HP.length || Object.keys(HP).length} history entries logged in ple_history.json).`, "outputs/plots/training_loss.png");
  await plotSlide("A2  ROC curves per task", "roc_curves.png", "ROC for CTR, CVR, cancel and repeat on the test split.", "outputs/plots/roc_curves.png");
  await plotSlide("A3  Calibration curves", "calibration_curves.png", "Reliability diagrams on the test split: points near the diagonal mean predicted rates match observed rates.", "outputs/plots/calibration_curves.png");
  await plotSlide("A4  Position bias and PAL debiasing", "position_bias_debiasing.png", "Position-blind predictions track slot (correlation about -0.98); PAL removes slot from the relevance score at inference.", "outputs/plots/position_bias_debiasing.png");
  await plotSlide("A5  GMV vs fairness Pareto plot", "pareto_gmv_vs_gini.png", "Each point is one preset; the frontier shows the price of fairness.", "outputs/plots/pareto_gmv_vs_gini.png");
  await plotSlide("A6  Latency breakdown", "latency_breakdown.png", "Stage latency distribution from the 300-request benchmark.", "outputs/plots/latency_breakdown.png");

  s = content("A7  Key configuration (config/settings.yaml)", "Selected values; see the file for all.");
  const cf = [[th("Group"), th("Setting"), th("Value")], [td("data"), td("users / listings / impressions"), td(`${DM.n_users} / ${DM.n_listings} / ${DM.n_impressions.toLocaleString()}`)], [td("retrieval"), td("embedding, top-k, geo k-ring"), td("64-d, 200, k = 8")],
    [td("retrieval"), td("epochs, batch"), td("12, 512")], [td("ranker"), td("PLE layers, experts, epochs, batch"), td("2 CGC layers, 2 shared + 2 per task, 30, 1,024")], [td("utility"), td("terms"), td("CTR, margin, GMV, repeat, friction (max-abs scaled)")],
    [td("fairness"), td("dual cap, cold-start boost"), td("mu clipped to [0, 3], prior flag 0.25")], [td("liquidity"), td("window"), td("< 48 h to expiry, stock > 0")], [td("ads"), td("slots, guardrail"), td("3 and 8; pCVR >= 0.01, quality pct >= 0.35")], [td("llm"), td("endpoint, model"), td("http://127.0.0.1:1234, qwen3-vl-30b-a3b-instruct")]];
  table(s, cf, X0, 1.35, CW, [1.8, 4.4, 5.93], { rowH: 0.5, fontSize: 12 });

  s = content("A8  API example: request and response excerpt", "curl against POST /api/v1/rank.");
  card(s, X0, 1.4, 5.95, 4.6); card(s, X0 + 6.18, 1.4, 5.95, 4.6);
  t(s, "Request", X0 + 0.25, 1.5, 5.4, 0.4, { fontSize: 16, bold: true, color: C.text2, fontFace: "Cambria" });
  t(s, 'POST /api/v1/rank\n{\n  "user_id": 9,\n  "metro": "Miami",\n  "hour": 20,\n  "lead_days": 0.5,\n  "weights": {\n    "liquidity_boost": 1.0,\n    "fairness_strength": 0.3\n  },\n  "detail": true\n}', X0 + 0.25, 2.0, 5.4, 3.9, { fontSize: 13, fontFace: "Courier New" });
  t(s, "Response (excerpt)", X0 + 6.43, 1.5, 5.4, 0.4, { fontSize: 16, bold: true, color: C.text2, fontFace: "Cambria" });
  t(s, `{\n  "feed": [ { "rank": 1, "listing_id": ${top.listing_id},\n    "pCTR": ${top.pCTR}, "pCVR": ${top.pCVR},\n    "final_score": ${top.final_score},\n    "unconstrained_rank": ${top.unconstrained_rank} } ],\n  "waterfall": { "all": 1200,\n    "after_geo": ${w1.after_geo}, ... },\n  "stage_metrics": { ... },\n  "latency_ms": { "total": ... }\n}`, X0 + 6.43, 2.0, 5.4, 3.9, { fontSize: 13, fontFace: "Courier New" });

  s = content("A9  Testing and quality gates", "36 pytest tests; Playwright UI check.");
  const tg = [["36", "pytest tests", "math, GPU forwards, fairness, API contract", C.accent1], ["10", "Playwright views", "6 tabs, no Streamlit exceptions, screenshots", C.accent6], ["0", "hard failures", "run_e2e.sh exit code 0 from scratch", C.accent2]];
  tg.forEach((x, i) => tile(s, X0 + i * 4.1, 1.4, 3.93, 1.7, x[0], x[1], x[3], x[2]));
  bullets(s, ["Unit: utility hand calculation, net-margin identity, PAL ignores slot at inference, head shapes and finite loss", "Algorithm: dual monotonicity lowers Gini, liquidity applies only under its condition, DPP more diverse than top-k, GSP guardrail", "Service: /health, /rank, /simulate_policy, /flow, /llm/audit_feed, 400 on bad input, Swagger present", "UI: Playwright opens every tab and flow sub-tab and saves full-page screenshots"], X0, 3.4, CW, 2.8, { fontSize: 14 });

  s = content("A10  Limitations and honest caveats", "Be explicit about what the numbers do and do not show.");
  const lim = [["Synthetic data", "Labels come from a hand-built generative chain; real traffic will differ in every metric."], ["Oracle simulator", "Policy outcomes use true latent probabilities; it ranks policies fairly but overstates absolute dollars."], ["FAISS on Windows", "faiss-cpu was used; GPU index needs Linux or WSL. Latency was measured with LM Studio sharing the GPU."], ["Small eval slices", "Cancel and repeat AUCs rest on 159 and 124 rows."], ["Trade-offs", "Balanced loses fill rate vs relevance and bookings in every example; it is a business choice, not a free win."], ["VLM", "Qwen3-VL did not beat a precomputed image feature on quality ranking."]];
  lim.forEach((l, i) => { const x = X0 + (i % 2) * 6.15, y = 1.4 + Math.floor(i / 2) * 1.6; card(s, x, y, 5.95, 1.45); t(s, l[0], x + 0.25, y + 0.12, 5.4, 0.4, { fontSize: 15, bold: true, color: C.text2 }); t(s, l[1], x + 0.25, y + 0.52, 5.4, 0.9, { fontSize: 12.5 }); });

  s = content("A11  Reproduce everything", "One script reproduces data, models, reports, tests, servers and screenshots.");
  chevrons(s, [{ head: "Clone", body: "repo at Dynami_Feed-Ranking", size: 14 }, { head: "bash run_e2e.sh", body: "venv, CUDA torch, data, train, reports, flows, tests", size: 14 }, { head: "Inspect", body: "outputs/ models, plots, reports, screenshots, logs", size: 14 }, { head: "Explore", body: "Swagger :5000/apidocs, Streamlit :8501", size: 14 }, { head: "Rebuild deck", body: "cd presentation, npm install, node build_deck.js", size: 14 }], 1.6, 3.4, [H.slate, H.green, H.blue, H.amber, H.teal]);
  t(s, "Optional: start LM Studio on port 1234 with qwen3-vl-30b-a3b-instruct loaded for live VLM calls; otherwise the mock is used. Model comparison: python -m src.models.model_comparison.", X0, 5.4, CW, 0.9, { fontSize: 14, color: C.accent4 });

  // ================================================================ GLOSSARY
  sectionSlide("G", "Glossary", ["Abbreviations, meanings and high-level definitions, with the domain terms first"]);
  const GL = [
    ["Domain and business", [
      ["Two-sided marketplace", "Platform matching two groups", "Connects guests/diners (demand) with hosts/restaurants (supply); value grows with both sides."],
      ["GMV", "Gross Merchandise Value", "Total booking value before fees, refunds or costs."],
      ["NM", "Net Margin", "What the platform keeps: GMV x take rate - subsidy - fulfilment cost."],
      ["Take rate", "Commission share", "Fraction of GMV the platform charges the seller (10-28% here)."],
      ["Subsidy", "Platform-funded discount", "Money the platform adds to win a booking; reduces margin."],
      ["Fulfilment cost", "Cost to deliver", "Per-order cost such as delivery or support."],
      ["Fill rate", "Share of inventory sold", "Bookings divided by available stock; low fill means wasted capacity."],
      ["Distressed inventory", "Perishable stock", "Rooms or slots expiring within 48 hours that earn nothing if unsold."],
      ["Liquidity", "Ability to clear inventory", "How quickly supply converts to bookings; the liquidity bonus targets it."],
      ["Cold start", "New seller, no data", "A listing without interaction history, at risk of never being shown."]]],
    ["Domain and business (continued)", [
      ["Cancellation", "Booking later undone", "Reduces realised revenue and trust; modelled as pCancel."],
      ["Repeat", "30-day return", "Whether the user books again; a retention signal."],
      ["Friction", "Cost of effort", "Penalty for long ETA, surge pricing or a flaky seller."],
      ["Seller exposure", "Impression share", "How often a seller appears in feeds; basis for fairness quotas."],
      ["Metro / H3 cell", "Market / hexagon", "Metro is a city market; H3 is Uber's hexagonal geo index."],
      ["Slot", "Feed position", "Positions 1-20 in the feed; lower slots get fewer views."],
      ["Sponsored slot", "Paid ad position", "Slots 3 and 8, sold by auction and screened by quality guardrails."],
      ["Fairness quota", "Exposure target", "Share of impressions a seller group should get; enforced by duals."],
      ["Perishable", "Value expires", "Unsold stock loses value at check-in time."],
      ["Persona / tier", "User segment", "Budget, mid-tier or luxury traveller; drives price affinity."]]],
    ["Modelling", [
      ["CTR / CVR", "Click / conversion rate", "Probability of a click, and of a booking given a click."],
      ["pCancel / pRepeat", "Predicted probabilities", "Model outputs for cancellation and 30-day repeat."],
      ["E[GMV]", "Expected GMV", "Predicted booking value, from the log-GMV head."],
      ["Two-tower", "Dual-encoder retrieval", "One network embeds users, another listings; similarity gives candidates."],
      ["InfoNCE", "Contrastive loss", "Pulls positive pairs together against in-batch negatives."],
      ["logQ correction", "Sampling-bias fix", "Adjusts in-batch negatives for popularity."],
      ["PLE", "Progressive Layered Extraction", "Multi-task network with shared and task-specific experts."],
      ["CGC / MMoE", "Gated expert layers", "Experts mixed by learned per-task gates (CGC is the PLE building block)."],
      ["PAL", "Position-bias-aware learning", "Splits click probability into examination by slot times relevance."],
      ["ESMM", "Entire-space multi-task", "Trains CVR on all impressions as CTR x CVR to avoid selection bias."]]],
    ["Modelling and metrics", [
      ["Platt scaling", "Logistic calibration", "Fits a sigmoid on scores so probabilities match frequencies."],
      ["AUC", "Area under ROC", "Chance a positive outranks a negative; 0.5 is random."],
      ["Logloss", "Cross-entropy", "Penalises confident wrong probabilities."],
      ["ECE", "Expected calibration error", "Average gap between predicted and observed rates."],
      ["Recall@k", "Hit rate in top k", "Share of true clicks found in the top k retrieved items."],
      ["Spearman", "Rank correlation", "Agreement between two orderings, -1 to 1."],
      ["R2", "Variance explained", "Share of log-GMV variance the model captures."],
      ["Gini", "Inequality index", "0 = equal exposure, 1 = all to one seller."],
      ["Pareto frontier", "Non-dominated set", "Settings where no metric improves without another worsening."],
      ["Oracle simulator", "Ground-truth evaluator", "Scores feeds with the generator's true probabilities."]]],
    ["Retrieval and re-ranking", [
      ["ANN / FAISS", "Approximate nearest neighbour", "Fast vector search library; here exact inner-product on CPU."],
      ["Geo filter / k-ring", "Hard locality mask", "Keeps listings within k hexagon steps, or the same metro."],
      ["Lagrangian dual (mu)", "Constraint price", "A multiplier that rises while a seller is under-exposed, boosting it."],
      ["Liquidity bonus", "Expiry boost", "Score lift for stock expiring soon."],
      ["Scarcity throttle", "Last-unit guard", "Penalty when only one unit remains and the seller is over quota."],
      ["DPP", "Determinantal point process", "Picks a diverse, high-quality set via a similarity kernel."],
      ["MMR", "Maximal marginal relevance", "Greedy trade-off between relevance and novelty."],
      ["GSP / CPC", "Generalised second-price / cost per click", "Ad auction where winners pay the next bid; CPC is the price per click."],
      ["Guardrail", "Safety floor", "Minimum quality and CVR an ad needs to be shown."],
      ["VLM / Qwen3-VL", "Vision-language model", "Local multimodal LLM that tags listing images and explains ranks."]]],
  ];
  GL.forEach(([head, rows], gi) => {
    s = content(`Glossary ${gi + 1} of ${GL.length}: ${head}`, "Terms and definitions.");
    const gr = [[th("Term"), th("Meaning"), th("High-level definition")]].concat(rows.map((r) => [td(r[0], { bold: true, fontSize: 12 }), td(r[1], { fontSize: 12 }), td(r[2], { fontSize: 12 })]));
    table(s, gr, X0, 1.3, CW, [2.4, 3.0, 6.73], { rowH: 0.5, fontSize: 12 });
  });

  // ================================================================ TOC fill
  const tocItems = sections.filter((x) => x.title !== "Overview");
  const tocRows = [[th("Section"), th("Starts at slide", { align: "right" })]];
  const lead = [["Executive summary", 3]].map((x) => [td(x[0]), td(x[1], { align: "right" })]);
  tocSlide.addText("", { x: 0, y: 0, w: 0.1, h: 0.1, isTextBox: true });
  tocItems.forEach((x, i) => { const isApp = ["Appendix", "Glossary"].includes(x.title); const cx = X0 + (i % 2) * 6.15, cy = 1.35 + Math.floor(i / 2) * 1.3;
    card(tocSlide, cx, cy, 5.95, 1.1); badge(tocSlide, i + 1, cx + 0.2, cy + 0.3, 0.5, isApp ? C.accent4 : C.accent1);
    t(tocSlide, x.title, cx + 0.9, cy + 0.1, 4.9, 0.55, { fontSize: 17, bold: true, color: C.text2, valign: "middle", fontFace: "Cambria" });
    t(tocSlide, `Slide ${x.start}`, cx + 0.9, cy + 0.68, 4.2, 0.35, { fontSize: 13, color: C.accent4 }); });
  t(tocSlide, "Executive summary: slide 3", X0, 6.6, CW, 0.4, { fontSize: 13, color: C.accent4 });
  tocSlide.addNotes("Table of contents with slide numbers.");

  await pres.writeFile({ fileName: OUTFILE });
  await applyTheme(OUTFILE, THEME);
  console.log("wrote", OUTFILE, nSlides, "slides");
})();
