// Builds Omnichannel_Cart_Cross_Sell.pptx from outputs/metrics/*.json + screenshots.
// Usage (from presentation/): PPTX_SKILL_DIR=<skill dir> node build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const SKILL = process.env.PPTX_SKILL_DIR;
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));

const ROOT = path.resolve(__dirname, "..");
const OUTFILE = path.join(__dirname, "Omnichannel_Cart_Cross_Sell.pptx");
const J = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, "outputs", "metrics", f), "utf8"));
const E = J("eval_metrics.json"), F = J("flow_results.json"), M = J("model_flow_matrix.json");
const ASSET = (f) => path.join(__dirname, "assets", f);
const SHOT = (f) => path.join(ROOT, "outputs", "screenshots", f);
const PLOT = (f) => path.join(ROOT, "outputs", "plots", f);

const THEME = {
  name: "Checkout Indigo", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1A1F36", lt1: "FFFFFF", dk2: "22305C", lt2: "EEF1F8", accent1: "3454D1", accent2: "F59E0B", accent3: "E4572E",
    accent4: "5B6478", accent5: "9DB1E8", accent6: "14866D", hlink: "3454D1", folHlink: "5B6478" },
};
const H = { indigo: "3454D1", amber: "F59E0B", coral: "E4572E", slate: "5B6478", peri: "9DB1E8", green: "14866D", navy: "22305C", ink: "1A1F36", tint: "EEF1F8", grey: "C9CFDD" };

const pc = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const f3 = (x) => x.toFixed(3);
const MODELS = ["Popularity", "PMI/Swing", "SASRec", "VisualCompat", "Hybrid (RRF)", "Hybrid + Ranker (P only)", "Full Hybrid + Multi-Objective Ranker", "Full + Guardrails (ship-to-home)"];
const SHORT = { "Popularity": "Popularity", "PMI/Swing": "PMI / Swing", "SASRec": "SASRec", "VisualCompat": "Visual compat", "Hybrid (RRF)": "Hybrid (RRF)",
  "Hybrid + Ranker (P only)": "Hybrid + Ranker (P only)", "Full Hybrid + Multi-Objective Ranker": "Full hybrid (multi-objective)", "Full + Guardrails (ship-to-home)": "Full + guardrails" };
const EM = E.metrics.models, POP = F.overall.population;

(async () => {
  // cropped screenshot views (top of each tall Streamlit capture) used as story images
  for (const [src, dst, h] of [["01_live_cart_checkout.png", "crop_live.png", 1250], ["02_live_cart_bopis_scenario.png", "crop_bopis.png", 1250],
    ["08_rules_guardrail_xray.png", "crop_xray.png", 1500], ["09_model_graph_explorer.png", "crop_explorer.png", 1500], ["10_evaluation_gpu_telemetry.png", "crop_eval.png", 1500]]) {
    const m = await sharp(SHOT(src)).metadata();
    await sharp(SHOT(src)).extract({ left: 0, top: 110, width: m.width, height: Math.min(h, m.height - 110) }).toFile(ASSET(dst));
  }
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
  pres.title = "Omnichannel Cart & Checkout Cross-Selling"; pres.author = "Cart cross-sell team"; pres.subject = "End-to-end flow, models, metrics";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  const W = 13.333, X0 = 0.6, CW = 12.13;

  pres.defineSlideMaster({ title: "COVER", background: { color: H.ink }, objects: [] });
  pres.defineSlideMaster({
    title: "SECTION", background: { color: H.navy },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.3, w: 11.5, h: 1.2, fontSize: 44, bold: true, color: C.background1, margin: 0, align: "left" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.6, w: 11.0, h: 2.4, fontSize: 18, color: C.accent5, margin: 0 }, text: "" } }],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: "FFFFFF" },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: X0, y: 0.35, w: CW, h: 0.8, fontSize: 28, bold: true, color: C.text2, margin: 0, valign: "middle", align: "left" }, text: "" } },
      { text: { text: "Omnichannel Cart Cross-Sell  |  Complete the Look / Frequently Bought Together", options: { x: X0, y: 7.05, w: 9, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } }],
    slideNumber: { x: 12.2, y: 7.05, w: 0.55, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
  });

  // ---------------------------------------------------------------- helpers
  let nSlides = 0;
  const secStart = {};
  const sections = [];
  let curSec = null;
  const beginSection = (title) => { pres.addSection({ title }); curSec = title; sections.push({ title, start: nSlides + 1 }); };
  const addSlide = (master = "CONTENT") => { nSlides++; return pres.addSlide({ masterName: master, sectionTitle: curSec }); };
  const content = (title, notes) => { const s = addSlide("CONTENT"); s.addText(title, { placeholder: "title" }); if (notes) s.addNotes(notes); return s; };
  const t = (s, text, x, y, w, h, o = {}) => s.addText(text, Object.assign({ x, y, w, h, margin: 0, fontSize: 14, color: C.text1, valign: "top", isTextBox: true }, o));
  const shadow = () => ({ type: "outer", color: "1A1F36", blur: 8, offset: 2, angle: 90, opacity: 0.14 });
  const card = (s, x, y, w, h, fill = C.background1, name) =>
    s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: H.grey, width: 0.75 }, shadow: shadow(), objectName: name });
  const tile = (s, x, y, w, h, big, label, color = C.accent1, sub) => {
    card(s, x, y, w, h);
    t(s, big, x + 0.15, y + 0.12, w - 0.3, h * 0.5, { fontSize: 30, bold: true, color, fontFace: "Cambria", valign: "middle" });
    t(s, label, x + 0.15, y + h * 0.58, w - 0.3, h * 0.4, { fontSize: 12, color: C.accent4, valign: "top" });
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
  const lerp = (a, b, k) => Math.round(a + (b - a) * k);
  const heat = (v, lo, hi) => { const k = Math.max(0, Math.min(1, (v - lo) / (hi - lo))); const c0 = [255, 255, 255], c1 = [155, 177, 232];
    return [0, 1, 2].map((i) => lerp(c0[i], c1[i], k).toString(16).padStart(2, "0")).join("").toUpperCase(); };
  const th = (text, o = {}) => ({ text, options: Object.assign({ bold: true, color: "FFFFFF", fill: { color: H.navy }, fontSize: 12, align: "left", valign: "middle" }, o) });
  const td = (text, o = {}) => ({ text: String(text), options: Object.assign({ fontSize: 12, color: H.ink, valign: "middle" }, o) });
  const table = (s, rows, x, y, w, colW, o = {}) =>
    s.addTable(rows, Object.assign({ x, y, w, colW, border: { type: "solid", pt: 0.5, color: H.grey }, fontSize: 12, margin: [0.04, 0.08, 0.04, 0.08], autoPage: false }, o));
  const chartBase = () => ({ showTitle: true, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: H.ink, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, catAxisLabelColor: H.slate, valAxisLabelColor: H.slate, valGridLine: { color: "E3E7F0", size: 0.5 },
    catGridLine: { style: "none" }, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: H.ink, legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: H.slate });
  const chevrons = (s, items, y, h, colors) => {
    const n = items.length, gap = 0.28, w = (CW - gap * (n - 1)) / n;
    items.forEach((it, i) => {
      const x = X0 + i * (w + gap);
      card(s, x, y, w, h);
      s.addShape(pres.ShapeType.roundRect, { x, y, w, h: 0.55, rectRadius: 0.08, fill: { color: colors ? colors[i] : H.navy }, line: { color: colors ? colors[i] : H.navy } });
      t(s, it.head, x + 0.12, y, w - 0.24, 0.55, { fontSize: 14, bold: true, color: C.background1, valign: "middle" });
      t(s, it.body, x + 0.12, y + 0.65, w - 0.24, h - 0.75, { fontSize: it.size || 12 });
      if (i < n - 1) s.addShape(pres.ShapeType.rightArrow, { x: x + w + 0.03, y: y + h / 2 - 0.12, w: gap - 0.06, h: 0.24, fill: { color: H.slate }, line: { color: H.slate } });
    });
  };
  const sectionSlide = (num, title, lines) => {
    beginSection(title);
    const s = addSlide("SECTION");
    t(s, num, 0.9, 1.2, 2, 1.1, { fontSize: 54, bold: true, color: C.accent2, fontFace: "Cambria" });
    s.addText(title, { placeholder: "title" });
    s.addText(lines.join("\n"), { placeholder: "body" });
    return s;
  };

  // ================================================================ 1 COVER
  beginSection("Overview");
  let s = addSlide("COVER");
  t(s, "GPU-ACCELERATED RETAIL AI", 0.9, 1.5, 9, 0.4, { fontSize: 16, bold: true, color: C.accent2, charSpacing: 4 });
  t(s, "Omnichannel Cart & Checkout Cross-Selling", 0.9, 2.1, 11.2, 1.7, { fontSize: 48, bold: true, color: C.background1, fontFace: "Cambria", valign: "top" });
  t(s, "\"Complete the Look\" and \"Frequently Bought Together\" with BOPIS parity, free-shipping bridging, substitute suppression and price-anchoring guardrails",
    0.9, 4.0, 10.5, 1.0, { fontSize: 20, color: C.accent5 });
  t(s, "End-to-end flow  |  7 models and components  |  overall, flow-level and stage-level metrics  |  Streamlit stories  |  glossary", 0.9, 5.5, 11.5, 0.4, { fontSize: 14, color: C.background2 });
  t(s, "RTX 3090 (CUDA)  |  SASRec + PMI/Swing + Visual compatibility + XGBoost  |  local qwen3-vl-30b-a3b-instruct", 0.9, 6.0, 11.5, 0.4, { fontSize: 12, color: C.accent5 });
  s.addNotes("Cover. The deck follows the repository README: problem, models, end-to-end flow, model comparison with metrics, flow stories, documentation, appendix and glossary.");

  // ================================================================ 2 TOC (filled at the end)
  const tocSlide = content("Table of contents");

  // ================================================================ 3 EXEC SUMMARY
  s = content("Executive summary", "Headline numbers come straight from outputs/metrics/eval_metrics.json and flow_results.json.");
  const full = EM["Full Hybrid + Multi-Objective Ranker"], pop = EM["Popularity"];
  [[f3(full.HitRate10 ?? full["HitRate@10"]), "HitRate@10 of the full hybrid", H.indigo, `vs ${f3(pop["HitRate@10"])} popularity`],
   [`${full["Simulated_AOV_Lift_%"].toFixed(2)}%`, "simulated AOV lift (6-slot carousel)", H.green, `popularity ${pop["Simulated_AOV_Lift_%"].toFixed(2)}%`],
   [pc(POP.retrieval["target_recall@150"]), "target retrieved in 150 candidates", H.indigo, "3 retrievers fused by RRF"],
   [pc(POP.carousel.mean_expected_attach_rate), "expected attach rate per carousel", H.amber, `+$${POP.carousel.mean_expected_aov_lift_usd.toFixed(2)} AOV / +$${POP.carousel.mean_expected_margin_lift_usd.toFixed(2)} margin`],
   [`${POP.carousel.p50_total_ms.toFixed(0)} ms`, "p50 end-to-end latency, no VLM", H.coral, `p95 ${POP.carousel.p95_total_ms.toFixed(0)} ms`],
   [`${E.ranker.val_auc.toFixed(3)}`, "ranker validation AUC (XGBoost, CUDA)", H.green, "isotonic-calibrated"]].forEach((a, i) => {
    const x = X0 + (i % 3) * 4.1, y = 1.35 + Math.floor(i / 3) * 1.65;
    tile(s, x, y, 3.9, 1.5, a[0], a[1], a[2] === H.indigo ? C.accent1 : a[2] === H.green ? C.accent6 : a[2] === H.amber ? C.accent2 : C.accent3, a[3]);
  });
  card(s, X0, 4.75, CW, 2.1);
  t(s, "What it means", X0 + 0.25, 4.85, 4, 0.35, { fontSize: 16, bold: true, color: C.text2 });
  bullets(s, [
    `A sequence model (SASRec) is the strongest single retriever (HR@10 ${f3(EM.SASRec["HitRate@10"])}); fusing PMI/Swing, SASRec and visual neighbours then re-ranking lifts HR@10 to ${f3(EM["Hybrid + Ranker (P only)"]["HitRate@10"])}.`,
    `The margin and free-shipping multiplier gives up ${(EM["Hybrid + Ranker (P only)"]["HitRate@10"] - full["HitRate@10"]).toFixed(3)} HR@10 for +${(full["Simulated_AOV_Lift_%"] - EM["Hybrid + Ranker (P only)"]["Simulated_AOV_Lift_%"]).toFixed(2)} pt of AOV lift.`,
    `Guardrails are deliberately strict: they block the exact target in ${pc(POP.rules.target_blocked_rate, 0)} of carts (mostly the 2-per-category cap), but complementarity rises to ${f3(EM["Full + Guardrails (ship-to-home)"].Complementarity_Score)}.`],
    X0 + 0.25, 5.25, CW - 0.5, 1.55, { fontSize: 14 });

  // ================================================================ SECTION 1
  sectionSlide("01", "Problem, solution and data", ["Why cart cross-sell is hard in omnichannel retail", "High-level end-to-end flow and architecture", "Synthetic data and evaluation protocol"]);
  s = content("The business problem and the four checkout guardrails");
  t(s, "Goal: grow Average Order Value (AOV) and attach rate at the moment of highest purchase intent - the cart - without hurting the experience.", X0, 1.3, 5.6, 1.0, { fontSize: 16 });
  bullets(s, ["Show 4-6 complementary items (\"Complete the Look\" / \"Frequently Bought Together\")", "Rank by P(attach) weighted by margin, so revenue and profit both improve", "Respect where the shopper picks up and what stock is real", "Stay under 50 ms so the cart page never waits"], X0, 2.4, 5.6, 2.8);
  tile(s, X0, 5.35, 2.7, 1.3, "AOV", "and attach rate: the primary levers", C.accent1);
  tile(s, X0 + 2.9, 5.35, 2.7, 1.3, "< 50 ms", "latency budget (measured 16 ms)", C.accent6);
  const gr = [["BOPIS store-stock parity", "Buy Online, Pick up In Store: never recommend an item that is out of stock at the chosen store (stock <= 0 is dropped)."],
    ["Free-shipping bridging", "If the cart is $13 short of free shipping, boost items whose price closes the gap (score x 1.3)."],
    ["Substitute suppression", "Do not recommend a second item from a category the cart already has (e.g. another blazer), unless the category is multi-buy."],
    ["Price-anchoring cap", "Reject items priced above 0.45 x cart total - unless they bridge free shipping - so the add-on feels small."]];
  gr.forEach((g, i) => {
    const y = 1.3 + i * 1.38;
    card(s, 6.6, y, 6.13, 1.25);
    badge(s, i + 1, 6.8, y + 0.15);
    t(s, g[0], 7.4, y + 0.1, 5.2, 0.35, { fontSize: 15, bold: true, color: C.text2 });
    t(s, g[1], 7.4, y + 0.48, 5.2, 0.75, { fontSize: 12 });
  });

  s = content("High-level end-to-end flow", "Documentation level view. Every box maps to a section of the README and a module in src/.");
  chevrons(s, [
    { head: "1 Data", body: "Synthetic catalog (1,500 SKUs), 25,000 chained baskets, store inventory for 5 stores + warehouse, 224px product images.\n\nsrc/data/" },
    { head: "2 Train", body: "PMI/Swing graph, ResNet50 + InfoNCE visual head, SASRec transformer (AMP), XGBoost attach ranker on CUDA.\n\nsrc/models/" },
    { head: "3 Serve", body: "Retrieve 150 -> rank 50 -> guardrails -> carousel of 6. Flask API and Streamlit call the same pipeline.\n\nsrc/engine/" },
    { head: "4 Explain", body: "Local VLM (qwen3-vl) writes a headline and a one-line rationale per item; template fallback if offline.\n\nvlm_stylist.py" },
    { head: "5 Measure", body: "Offline benchmark, population stage metrics, 4 flows x 2 traced examples, tests and verify_app.py.\n\nsrc/flows.py" }], 1.35, 3.0,
    [H.indigo, H.green, H.navy, H.amber, H.coral]);
  card(s, X0, 4.6, CW, 2.2);
  t(s, "One command each", X0 + 0.25, 4.7, 4, 0.35, { fontSize: 16, bold: true, color: C.text2 });
  t(s, [
    { text: "python run_pipeline.py", options: { bold: true, breakLine: false } }, { text: "   data -> graph -> visual -> SASRec -> ranker -> evaluation -> flows (7 stages, about 7 minutes on an RTX 3090)", options: { breakLine: true } },
    { text: "python -m src.api.app", options: { bold: true, breakLine: false } }, { text: "   REST API with Swagger at /apidocs (POST /api/v1/recommend/cart)", options: { breakLine: true } },
    { text: "streamlit run src/ui/streamlit_app.py", options: { bold: true, breakLine: false } }, { text: "   5-tab workbench including End-to-End Flows", options: { breakLine: true } },
    { text: "python verify_app.py", options: { bold: true, breakLine: false } }, { text: "   pytest + Flask (VLM offline and live) + Streamlit boot: 21 checks", options: {} }],
    X0 + 0.25, 5.15, CW - 0.5, 1.6, { fontSize: 14, paraSpaceAfter: 5 });

  s = content("System architecture: offline training and online serving");
  const lane = (y, label, color) => { s.addShape(pres.ShapeType.roundRect, { x: X0, y, w: CW, h: 2.4, rectRadius: 0.06, fill: { color: H.tint }, line: { color: H.grey, width: 0.5 } });
    t(s, label, X0 + 0.15, y + 0.08, 9, 0.3, { fontSize: 13, bold: true, color }); };
  lane(1.25, "OFFLINE  run_pipeline.py (GPU)", C.accent1);
  const box = (x, y, w, h, head, body, fill = C.background1) => { card(s, x, y, w, h, fill); t(s, head, x + 0.1, y + 0.06, w - 0.2, 0.3, { fontSize: 12, bold: true, color: C.text2 }); t(s, body, x + 0.1, y + 0.38, w - 0.2, h - 0.42, { fontSize: 11, color: C.accent4 }); };
  const arrow = (x, y) => s.addShape(pres.ShapeType.rightArrow, { x, y, w: 0.22, h: 0.2, fill: { color: H.slate }, line: { color: H.slate } });
  box(X0 + 0.15, 1.7, 1.75, 1.8, "Synthetic data", "1,500 SKUs, 25k baskets, 6 locations, images"); arrow(X0 + 1.93, 2.45);
  box(X0 + 2.2, 1.7, 1.9, 0.85, "PMI + Swing", "time-decayed, hub penalty"); box(X0 + 2.2, 2.62, 1.9, 0.85, "Visual compat", "ResNet50 + InfoNCE head");
  box(X0 + 4.4, 1.7, 1.9, 0.85, "SASRec", "causal transformer, AMP"); box(X0 + 4.4, 2.62, 1.9, 0.85, "FAISS indices", "SASRec + visual vectors");
  arrow(X0 + 6.33, 2.45);
  box(X0 + 6.6, 1.7, 2.0, 1.8, "XGBoost ranker", "CUDA hist trees, 21 features, isotonic calibration"); arrow(X0 + 8.63, 2.45);
  box(X0 + 8.9, 1.7, 2.9, 1.8, "Evaluation + flows", "benchmark, population stage metrics, 8 traced examples, plots, JSON artifacts");
  lane(3.8, "ONLINE  CartCrossSellPipeline (about 16 ms)", C.accent6);
  box(X0 + 0.15, 4.25, 1.7, 1.8, "Request", "cart SKUs, mode, store, threshold, top-k"); arrow(X0 + 1.88, 5.0);
  box(X0 + 2.15, 4.25, 2.0, 1.8, "1 Retrieval", "3 sources -> RRF -> 150 candidates (5.6 ms)"); arrow(X0 + 4.18, 5.0);
  box(X0 + 4.45, 4.25, 2.0, 1.8, "2 Ranking", "P(attach) x margin^a x bridge boost -> top 50 (10 ms)"); arrow(X0 + 6.48, 5.0);
  box(X0 + 6.75, 4.25, 2.1, 1.8, "3 Guardrails", "dedupe, BOPIS, substitutes, price cap, diversity (0.7 ms)"); arrow(X0 + 8.88, 5.0);
  box(X0 + 9.15, 4.25, 2.65, 1.8, "4 Carousel", "6 items + KPIs + audit log; optional VLM rationale (about 5 s live, cached)");
  t(s, "Flask API and the Streamlit workbench call the same in-process pipeline, so every surface reports identical behaviour.", X0, 6.4, CW, 0.5, { fontSize: 14, color: C.accent4 });

  s = content("Data and evaluation protocol: time-ordered, leakage-free");
  [["1,500", "SKUs across 5 verticals"], ["25,000", "chained baskets (3.58 items avg)"], ["6", "stock locations (5 stores + warehouse)"], ["3,750", "held-out test baskets"]].forEach((a, i) =>
    tile(s, X0 + i * 3.06, 1.3, 2.9, 1.25, a[0], a[1], C.accent1));
  t(s, "Time-ordered split (no future leakage)", X0, 2.85, 8, 0.4, { fontSize: 16, bold: true, color: C.text2 });
  [[0.65, "65%  Retrieval fit: PMI/Swing, SASRec, visual head", H.indigo], [0.20, "20%  Ranker", H.green], [0.15, "15%  Test", H.coral]].reduce((x, a) => {
    const w = CW * a[0]; s.addShape(pres.ShapeType.rect, { x, y: 3.3, w, h: 0.7, fill: { color: a[2] }, line: { color: "FFFFFF", width: 1.5 } });
    t(s, a[1], x + 0.1, 3.3, w - 0.2, 0.7, { fontSize: a[0] < 0.2 ? 12 : 13, bold: true, color: C.background1, valign: "middle" }); return x + w; }, X0);
  bullets(s, ["Why three parts: ranker features come from models that never saw the ranker's baskets, so P(attach) is not inflated by in-sample retrieval scores.",
    "Task: cart = basket prefix, target = the item the shopper actually added next (leave-last-out). The target must survive retrieval, ranking and guardrails.",
    "Complement chains: Blazer -> Chinos -> Leather Belt -> Loafers; Espresso Machine -> Milk Frother -> Descaling Tablets; Laptop -> Sleeve -> Mouse -> Hub.",
    "Realism knobs: style, colour-family and partner-group affinity, 10% popularity noise, shown-but-ignored negatives, return flags, 8% store stock-outs, free-shipping-seeking behaviour."],
    X0, 4.25, CW, 2.6, { fontSize: 14 });

  // ================================================================ SECTION 2 MODELS
  sectionSlide("02", "The models", ["Seven components, each with a clear job", "What each learns, where it runs, how it performs alone"]);
  s = content("Model landscape: one job per component");
  const tm = E.timings_s;
  table(s, [
    [th("Component"), th("Job in the flow"), th("Learns from"), th("Output"), th("Runs on"), th("Train time", { align: "right" })],
    [td("PMI + Swing graph", { bold: true }), td("Retrieval: items bought together"), td("Time-decayed basket co-occurrence"), td("Dense item-item PMI and Swing scores"), td("CPU (numpy/scipy)"), td(`${tm.graph.toFixed(1)} s`, { align: "right" })],
    [td("Visual compat", { bold: true }), td("Retrieval: items that look good together"), td("Co-purchased cross-category image pairs"), td("128-d anchor / candidate embeddings + FAISS"), td("GPU (ResNet50, AMP)"), td(`${tm.visual.toFixed(0)} s`, { align: "right" })],
    [td("SASRec", { bold: true }), td("Retrieval: next item given cart order"), td("Basket sequences"), td("64-d user vector, item embeddings + FAISS"), td("GPU (AMP)"), td(`${tm.sasrec.toFixed(0)} s`, { align: "right" })],
    [td("Hybrid retrieval (RRF)", { bold: true }), td("Fuse the three sources"), td("-"), td("150 candidates with source tags"), td("CPU + FAISS"), td("-", { align: "right" })],
    [td("XGBoost ranker", { bold: true }), td("Rank: P(attach | item, cart)"), td("Ranker-split carts, 21 features"), td("Calibrated probability"), td("GPU train, CPU serve"), td(`${tm.ranker.toFixed(0)} s`, { align: "right" })],
    [td("Rules engine", { bold: true }), td("Enforce checkout guardrails"), td("Deterministic rules"), td("Carousel + reason-coded audit log"), td("CPU"), td("-", { align: "right" })],
    [td("VLM stylist", { bold: true }), td("Explain and audit the look"), td("Pretrained qwen3-vl-30b-a3b-instruct"), td("Headline, rationale, harmony 1-10"), td("Local server (LM Studio)"), td("-", { align: "right" })]],
    X0, 1.35, CW, [1.9, 2.6, 2.4, 2.7, 1.6, 0.93], { rowH: 0.62 });
  t(s, "Popularity (global purchase counts) is the non-personalised baseline used in every comparison.", X0, 6.4, CW, 0.4, { fontSize: 14, color: C.accent4 });

  const modelSlide = async (title, left, stats, right, notes) => {
    const sl = content(title, notes);
    bullets(sl, left, X0, 1.3, 6.4, 4.2, { fontSize: 14 });
    stats.forEach((a, i) => tile(sl, 7.4 + (i % 2) * 2.72, 1.3 + Math.floor(i / 2) * 1.45, 2.6, 1.3, a[0], a[1], a[2] || C.accent1));
    card(sl, 7.4, 4.35, 5.33, 2.45);
    t(sl, right.head, 7.6, 4.45, 5, 0.35, { fontSize: 14, bold: true, color: C.text2 });
    t(sl, right.body, 7.6, 4.85, 4.95, 1.9, { fontSize: 12 });
    return sl;
  };
  await modelSlide("PMI and Swing: who is bought together, without hub bias", [
    "Co-occurrence is time-decayed: a basket from 45 days ago counts half (half-life 45 d).",
    "PMI = log( C_ij x W / (n_i x n_j) ), floored at 0 and shrunk by C/(C+3) so rare pairs cannot dominate.",
    "Swing sums, over pairs of baskets containing both items, 1 / (alpha + overlap of the two baskets) - baskets that share many items count less.",
    "Hub penalty: Swing is divided by degree^0.25, so popular basics do not appear next to everything.",
    "Cart score = mean of the cart items' neighbour rows; top 60 PMI and top 60 Swing items enter retrieval."],
    [[f3(EM["PMI/Swing"]["HitRate@10"]), "HitRate@10 alone", C.accent1], [f3(EM["PMI/Swing"].Complementarity_Score), "complementarity", C.accent6], [f3(EM["PMI/Swing"]["NDCG@10"]), "NDCG@10"], [`${EM["PMI/Swing"]["Simulated_AOV_Lift_%"].toFixed(2)}%`, "simulated AOV lift", C.accent2]],
    { head: "Strength and limit", body: "Fast, interpretable and strong on category-level fit (CategoryHR@10 0.722). It ignores order and cannot tell which colourway or brand fits, so exact-SKU hits trail SASRec." });
  await modelSlide("Visual compatibility: items that look good together", [
    "Backbone: ResNet50 (ImageNet weights) frozen on GPU under autocast; 2,048-d features cached for all 1,500 product images.",
    "Head: two MLPs - one embeds the anchor (cart) side, one the candidate side - 128-d, L2-normalised (dual projection).",
    "Loss: symmetric InfoNCE over 171k co-purchased pairs from DIFFERENT category_l3; in-batch duplicates of the positive are masked.",
    "Effect: neighbours are harmonious items of other categories, not duplicates. FAISS inner-product index serves the top 60.",
    "Product cards encode silhouette, colour palette and a style badge, so the image carries real signal for the model and the VLM."],
    [[f3(EM.VisualCompat["HitRate@10"]), "HitRate@10 alone", C.accent3], [f3(EM.VisualCompat["CategoryHitRate@10"]), "CategoryHR@10"], [f3(EM.VisualCompat.Complementarity_Score), "complementarity", C.accent6], [`${E.visual_backbone.replace("resnet50-", "")}`, "backbone weights", C.accent4]],
    { head: "Strength and limit", body: "Weak as a stand-alone ranker (it only sees look and colour) but adds diversity inside the hybrid: it is the only source that can surface a harmonious item with no purchase history." });
  await modelSlide("SASRec: the strongest single retriever", [
    "Self-Attentive Sequential Recommendation: nn.TransformerEncoder, 2 layers, 2 heads, d = 64, learnable positions, causal mask, LayerNorm, dropout 0.2.",
    "Input: the cart as an ordered sequence; output: a user vector at the last position scored against item embeddings.",
    "Training: sampled softmax with 256 shared negatives, AdamW, mixed precision (autocast + GradScaler) on CUDA, early stopping on validation HitRate@10.",
    `Best validation HR@10 ${E.sasrec_best_val_hr10.toFixed(3)} (stopped at epoch 37 of 60, ${tm.sasrec.toFixed(0)} s).`,
    "Serving: normalised item embeddings in FAISS; one batch-of-1 transformer forward per request (about 3 ms)."],
    [[f3(EM.SASRec["HitRate@10"]), "HitRate@10 alone", C.accent1], [f3(EM.SASRec["HitRate@5"]), "HitRate@5"], [f3(EM.SASRec["NDCG@10"]), "NDCG@10"], [`${EM.SASRec["Simulated_AOV_Lift_%"].toFixed(2)}%`, "simulated AOV lift", C.accent2]],
    { head: "Strength and limit", body: "Learns order (blazer before belt before loafers), so it wins on exact next-item hits. It does not know prices, stock or free-shipping distance - the ranker and rules add those." });
  s = content("The attach-rate ranker: probability x profit x free-shipping boost", "Score(c|cart) = P(attach) * (price*margin)^alpha * (1 + beta*bridges)");
  card(s, X0, 1.3, CW, 1.05, H.tint);
  t(s, "Score(c | cart) = P(attach | c, cart)  x  (price x margin)^0.25  x  (1 + 0.30 x bridges_free_shipping)", X0 + 0.25, 1.38, CW - 0.5, 0.9, { fontSize: 20, bold: true, color: C.text2, valign: "middle", align: "center" });
  const fg = [["Retriever signals (4)", "pmi_score, swing_score, sasrec_cosine_sim, visual_compat_score"], ["Cart & price context (5)", "cart_total, distance_to_free_shipping, fills_free_shipping_gap, price_ratio_to_cart, category_pair_prior"],
    ["Style & context (4)", "same_style_tag, item_pop_log, cart_size, n_sources"], ["Relative rank / gap (8)", "per-signal rank and gap-to-best within the candidate set"]];
  fg.forEach((g, i) => { const y = 2.6 + i * 0.9; card(s, X0, y, 6.9, 0.8); t(s, g[0], X0 + 0.15, y + 0.06, 6.6, 0.3, { fontSize: 13, bold: true, color: C.text2 }); t(s, g[1], X0 + 0.15, y + 0.38, 6.6, 0.4, { fontSize: 11, color: C.accent4 }); });
  [[E.ranker.val_auc.toFixed(3), "validation AUC", C.accent1], [pc(E.ranker.positive_rate, 2), "positive rate (1.47M rows)", C.accent4], [E.ranker.device.toUpperCase(), "XGBoost device (hist)", C.accent6], [E.ranker.val_logloss_calibrated.toFixed(4), `calibrated log-loss (raw ${E.ranker.val_logloss_raw.toFixed(4)})`, C.accent2]].forEach((a, i) =>
    tile(s, 7.75 + (i % 2) * 2.5, 2.6 + Math.floor(i / 2) * 1.45, 2.4, 1.3, a[0], a[1], a[2]));
  t(s, "Label = the item added next. Training on \"any later item\" misaligned with the leave-last-out test and made the ranker lose to SASRec alone (0.362 vs 0.373); aligning it fixed that (0.390). Isotonic calibration keeps probabilities honest for KPIs; serving runs on CPU (tiny batches).", 7.75, 5.55, 4.98, 1.3, { fontSize: 12, color: C.accent4 });

  s = content("Rules engine: deterministic, auditable guardrails");
  chevrons(s, [{ head: "1 Cart dedupe", body: "Drop items already in the cart.\n\nALREADY_IN_CART" }, { head: "2 BOPIS parity", body: "store_stock <= 0 at the chosen store is dropped.\n\nBOPIS_STORE_OUT_OF_STOCK" },
    { head: "3 Substitutes", body: "Same category_l3 as a cart item, unless multi-buy.\n\nSUBSTITUTE_SAME_CATEGORY" }, { head: "4 Price cap", body: "price > 0.45 x cart total, unless it bridges free shipping.\n\nPRICE_ANCHOR_CAP" },
    { head: "5 Diversity", body: "At most 2 per category_l2 in the final top-K.\n\nDIVERSITY_CAP_L2" }], 1.3, 2.35, [H.slate, H.coral, H.amber, H.indigo, H.green]);
  const dp = POP.rules.drops_per_cart;
  s.addChart(pres.charts.BAR, [{ name: "avg drops per cart", labels: ["BOPIS out of stock", "Substitute", "Price cap", "Diversity (L2)"], values: [dp.BOPIS_STORE_OUT_OF_STOCK, dp.SUBSTITUTE_SAME_CATEGORY, dp.PRICE_ANCHOR_CAP, dp.DIVERSITY_CAP_L2] }],
    Object.assign(chartBase(), { x: X0, y: 3.85, w: 6.4, h: 3.0, barDir: "col", chartColors: [H.indigo], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", showLegend: false, title: "Average items dropped per cart (3,750 carts)" }));
  card(s, 7.3, 3.95, 5.43, 2.85);
  t(s, "Why the numbers look big", 7.5, 4.05, 5, 0.35, { fontSize: 14, bold: true, color: C.text2 });
  bullets(s, ["Rules see the top 50 ranked items: 50 in, about 4 out. Most drops are near-duplicate colourways (diversity) and expensive items (price cap).", "Every drop is logged with a reason code, so the UI can show exactly why an item vanished.", "BOPIS drops are rarer (1.1 per cart on average) but absolute: never shown."], 7.5, 4.45, 5.05, 2.3, { fontSize: 12 });

  s = content("VLM stylist: multimodal \"Complete the Look\" rationale", "Live server: qwen3-vl-30b-a3b-instruct through the OpenAI-compatible endpoint.");
  chevrons(s, [{ head: "Input", body: "Up to 3 cart images + up to 6 recommendation images (base64 PNG) with title, category, colour, style and price.", size: 12 },
    { head: "Prompt", body: "System prompt asks for JSON only: headline, item_explanations per SKU, visual_harmony_score 1-10.", size: 12 },
    { head: "Cache", body: "Keyed by (frozenset(cart), tuple(recs)), memory + disk: repeat carts answer in about 1 ms.", size: 12 },
    { head: "Fallback", body: "Server down, timeout or bad JSON: deterministic template from style, colour family and category. Never raises.", size: 12 }], 1.3, 2.2, [H.indigo, H.navy, H.green, H.coral]);
  const ex4 = F.flows[3].examples[0];
  card(s, X0, 3.8, 7.2, 3.0);
  t(s, "Live example (Flow 4, boho cart)", X0 + 0.2, 3.9, 6.8, 0.35, { fontSize: 14, bold: true, color: C.text2 });
  t(s, [{ text: `Headline: "${ex4.styling.headline}"`, options: { bold: true, breakLine: true } }, { text: `Harmony score: ${ex4.styling.visual_harmony_score}/10   |   source: vlm   |   first call ~5 s`, options: { breakLine: true } },
    { text: `"${ex4.recommendations.find((r) => r.vlm_styling_rationale).vlm_styling_rationale}"`, options: { italic: true } }], X0 + 0.2, 4.35, 6.8, 2.3, { fontSize: 14, paraSpaceAfter: 8 });
  tile(s, 8.1, 3.8, 2.3, 1.4, "~5 s", "live VLM call (9 images)", C.accent3); tile(s, 10.5, 3.8, 2.23, 1.4, "~1 ms", "cached repeat", C.accent6);
  t(s, "Offline or forced-offline (VLM_FORCE_OFFLINE=1) the template is used and the cache is bypassed, so tests are deterministic.", 8.1, 5.4, 4.6, 1.3, { fontSize: 12, color: C.accent4 });

  // ================================================================ SECTION 3 E2E FLOW
  sectionSlide("03", "Detailed end-to-end flow", ["Online request: four traced stages with latency and funnel", "Offline pipeline: seven stages with timings", "What is measured at every stage"]);
  s = content("Online flow: 118 candidates become 4 picks in 16 ms");
  const fun = POP.rules.mean_funnel;
  chevrons(s, [
    { head: "1 Retrieval  5.6 ms", body: `PMI, Swing, SASRec (FAISS), visual (FAISS), top 60 each; reciprocal-rank fusion.\n${fun.retrieved.toFixed(0)} candidates (${POP.retrieval.mean_multi_source_candidates.toFixed(0)} multi-source).\nTarget recall ${pc(POP.retrieval["target_recall@150"])}`, size: 12 },
    { head: "2 Ranking  10.1 ms", body: `21 features, calibrated P(attach), margin and bridge multiplier; keep top 50.\nTarget in top-10: ${pc(POP.ranking["target_hit@10"])}; top-50: ${pc(POP.ranking["target_hit@50"])}`, size: 12 },
    { head: "3 Guardrails  0.7 ms", body: `Dedupe, BOPIS, substitutes, price cap, diversity.\n50 -> ${fun.after_bopis.toFixed(1)} -> ${fun.after_substitute.toFixed(1)} -> ${fun.after_price_cap.toFixed(1)} -> ${fun.final.toFixed(1)}\nTarget blocked: ${pc(POP.rules.target_blocked_rate)}`, size: 12 },
    { head: "4 Carousel + KPIs", body: `Expected attach ${pc(POP.carousel.mean_expected_attach_rate)}, AOV +$${POP.carousel.mean_expected_aov_lift_usd.toFixed(2)}, margin +$${POP.carousel.mean_expected_margin_lift_usd.toFixed(2)}.\nTarget shown (hit@6): ${pc(POP.carousel["target_hit@6"])}`, size: 12 }],
    1.3, 2.6, [H.indigo, H.green, H.coral, H.navy]);
  s.addChart(pres.charts.BAR, [{ name: "mean items", labels: ["Retrieved", "Ranked", "After dedupe", "After BOPIS", "After substitutes", "After price cap", "Carousel"],
    values: [fun.retrieved, fun.ranked, fun.after_dedupe, fun.after_bopis, fun.after_substitute, fun.after_price_cap, fun.final] }],
    Object.assign(chartBase(), { x: X0, y: 4.05, w: 7.6, h: 2.85, barDir: "bar", chartColors: [H.indigo], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", showLegend: false, title: "Mean candidate funnel per cart", catAxisOrientation: "maxMin" }));
  card(s, 8.5, 4.15, 4.23, 2.65);
  t(s, "Latency (p50, no VLM)", 8.7, 4.25, 3.9, 0.35, { fontSize: 14, bold: true, color: C.text2 });
  bullets(s, [`End-to-end ${POP.carousel.p50_total_ms.toFixed(1)} ms (p95 ${POP.carousel.p95_total_ms.toFixed(1)} ms)`, "Budget 50 ms: 3x headroom", "Ranker on CPU: tiny batches beat a GPU round-trip", "VLM adds about 5 s once, then a cache hit"], 8.7, 4.65, 3.9, 2.1, { fontSize: 12 });

  s = content("Offline pipeline: seven stages, about seven minutes on one GPU");
  const stg = [["1 Data + images", tm.data], ["2 PMI + Swing", tm.graph], ["3 Visual + FAISS", tm.visual], ["4 SASRec (AMP)", tm.sasrec], ["5 XGBoost ranker", tm.ranker], ["6 Evaluation", tm.eval], ["7 Flows", 67.4]];
  s.addChart(pres.charts.BAR, [{ name: "seconds", labels: stg.map((a) => a[0]), values: stg.map((a) => +a[1].toFixed(1)) }],
    Object.assign(chartBase(), { x: X0, y: 1.3, w: 6.9, h: 5.5, barDir: "bar", chartColors: [H.green], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", showLegend: false, title: "Stage wall-clock time (seconds)", catAxisOrientation: "maxMin" }));
  const ps = [["Data", "catalog, inventory, sessions parquet, 1,500 PNG cards"], ["Graph", "sparse co-occurrence -> dense PMI and Swing, category priors"], ["Visual", "ResNet50 features on GPU, 30 epochs InfoNCE, FAISS index file"],
    ["SASRec", "AMP training, best checkpoint by validation HR@10"], ["Ranker", "1.47M candidate rows, CUDA XGBoost, isotonic calibration"], ["Evaluation", "8 models x 3,750 carts, 6 segments, plots"], ["Flows", "full-pipeline trace of every test cart + 8 examples"]];
  ps.forEach((p, i) => { const y = 1.3 + i * 0.79; badge(s, i + 1, 7.75, y + 0.05, 0.38, i % 2 ? C.accent6 : C.accent1); t(s, [{ text: p[0] + "  ", options: { bold: true } }, { text: p[1], options: {} }], 8.3, y, 4.43, 0.7, { fontSize: 12 }); });

  s = content("What is measured at every stage");
  table(s, [
    [th("Stage"), th("Question"), th("Stage-level metrics"), th("Source")],
    [td("1 Retrieval", { bold: true }), td("Did we even find the right item?"), td("target recall@150, candidates per source, multi-source count, RRF rank, ms"), td("flow_results.json")],
    [td("2 Ranking", { bold: true }), td("Did the ranker put it near the top?"), td("target in top-10 / top-50, rank gain vs RRF, top-1 and mean-top-10 attach probability, bridging items, ms"), td("flow_results.json, eval_metrics.json")],
    [td("3 Guardrails", { bold: true }), td("Did a rule block it, and why?"), td("funnel counts, drops by reason code, target blocked-by, ms"), td("audit log")],
    [td("4 Carousel", { bold: true }), td("Was it shown, and what is it worth?"), td("target in carousel (hit@6), expected attach rate, AOV lift, margin lift, bridging count, p50/p95 latency"), td("KPIs")],
    [td("Offline benchmark", { bold: true }), td("How does each model compare?"), td("HitRate@5/@10, NDCG@10, CategoryHR@10, Complementarity, simulated AOV lift"), td("eval_metrics.json")]],
    X0, 1.35, CW, [1.8, 3.0, 5.0, 2.33], { rowH: 0.8 });
  t(s, "Population metrics use all 3,750 test carts, each in its own fulfilment mode and threshold; flows add two hand-traced real baskets per scenario.", X0, 6.2, CW, 0.6, { fontSize: 14, color: C.accent4 });

  // ================================================================ SECTION 4 COMPARISON
  sectionSlide("04", "Model comparison and metrics", ["All models on all metrics", "How models behave across flows and segments", "Overall, flow-level and stage-level scorecards"]);
  s = content("All models, all metrics (3,750 held-out test carts)", "Complementarity = non-substitute items with category-pair lift >= 1.5. Simulated AOV lift = revenue of held-out items captured in the 6-slot carousel / base cart value.");
  const cols = ["HitRate@5", "HitRate@10", "NDCG@10", "CategoryHitRate@10", "Complementarity_Score", "Simulated_AOV_Lift_%"];
  const best = cols.map((c) => Math.max(...MODELS.map((m) => EM[m][c])));
  table(s, [[th("Model"), th("HR@5", { align: "right" }), th("HR@10", { align: "right" }), th("NDCG@10", { align: "right" }), th("Category HR@10", { align: "right" }), th("Complementarity", { align: "right" }), th("AOV lift %", { align: "right" })]].concat(
    MODELS.map((m) => [td(SHORT[m], { bold: m.startsWith("Full Hybrid") })].concat(cols.map((c, i) => {
      const v = EM[m][c]; const isBest = v === best[i];
      return td(c === "Simulated_AOV_Lift_%" ? v.toFixed(2) : v.toFixed(3), { align: "right", bold: isBest, fill: { color: isBest ? "DDE6FB" : m.startsWith("Full Hybrid") ? "F3F6FD" : "FFFFFF" } });
    })))), X0, 1.3, CW, [3.4, 1.4, 1.4, 1.4, 1.5, 1.6, 1.43], { rowH: 0.5 });
  t(s, "Bold with blue fill = best in column. Candidate recall@150 of the hybrid retrieval stage: " + pc(E.metrics["candidate_recall@150"]) + " (the ceiling for any ranker on this candidate set).", X0, 5.95, CW, 0.7, { fontSize: 14, color: C.accent4 });

  s = content("Ranking quality and business value by model");
  s.addChart(pres.charts.BAR, [{ name: "HitRate@10", labels: MODELS.map((m) => SHORT[m]), values: MODELS.map((m) => +EM[m]["HitRate@10"].toFixed(3)) }],
    Object.assign(chartBase(), { x: X0, y: 1.25, w: 6.0, h: 4.1, barDir: "bar", chartColors: [H.indigo], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", showLegend: false, title: "HitRate@10", catAxisOrientation: "maxMin" }));
  s.addChart(pres.charts.BAR, [{ name: "AOV lift %", labels: MODELS.map((m) => SHORT[m]), values: MODELS.map((m) => +EM[m]["Simulated_AOV_Lift_%"].toFixed(2)) }],
    Object.assign(chartBase(), { x: 6.73, y: 1.25, w: 6.0, h: 4.1, barDir: "bar", chartColors: [H.green], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: false, title: "Simulated AOV lift (%)", catAxisOrientation: "maxMin" }));
  bullets(s, [`Best relevance: Hybrid + Ranker (P only) - HR@10 ${f3(EM["Hybrid + Ranker (P only)"]["HitRate@10"])}. Best revenue: full multi-objective - ${full["Simulated_AOV_Lift_%"].toFixed(2)}% AOV lift.`,
    "Visual compat and popularity cannot compete alone; their value is diversity (visual) and a sanity floor (popularity).",
    `Guardrails cost exact-SKU hits (${f3(EM["Full + Guardrails (ship-to-home)"]["HitRate@10"])}) but keep category-level hit rate at ${f3(EM["Full + Guardrails (ship-to-home)"]["CategoryHitRate@10"])} and the highest complementarity.`],
    X0, 5.5, CW, 1.4, { fontSize: 14 });

  s = content("Model contribution along the flow: from popularity to guardrails", "Each bar adds one stage of the end-to-end flow.");
  const prog = [["Popularity", pop["HitRate@10"]], ["Best single retriever (SASRec)", EM.SASRec["HitRate@10"]], ["Hybrid retrieval (RRF)", EM["Hybrid (RRF)"]["HitRate@10"]], ["+ Ranker", EM["Hybrid + Ranker (P only)"]["HitRate@10"]], ["+ Margin / free-shipping boost", full["HitRate@10"]], ["+ Guardrails (exact SKU)", EM["Full + Guardrails (ship-to-home)"]["HitRate@10"]]];
  s.addChart(pres.charts.BAR, [{ name: "HitRate@10", labels: prog.map((p) => p[0]), values: prog.map((p) => +p[1].toFixed(3)) }],
    Object.assign(chartBase(), { x: X0, y: 1.25, w: 7.4, h: 5.6, barDir: "col", chartColors: [H.indigo], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", showLegend: false, title: "HitRate@10 as stages are added", catAxisLabelFontSize: 10 }));
  table(s, [[th("Stage"), th("Models"), th("Measured effect")],
    [td("1 Retrieval", { bold: true }), td("PMI/Swing, SASRec, Visual -> RRF"), td(`Hybrid ${f3(EM["Hybrid (RRF)"]["HitRate@10"])} is below SASRec ${f3(EM.SASRec["HitRate@10"])}: fusion adds recall (${pc(E.metrics["candidate_recall@150"], 0)} in 150) but not precision`)],
      [td("2 Ranking", { bold: true }), td("XGBoost + calibration"), td(`+${(EM["Hybrid + Ranker (P only)"]["HitRate@10"] - EM["Hybrid (RRF)"]["HitRate@10"]).toFixed(3)} HR@10 over RRF; beats SASRec by ${(EM["Hybrid + Ranker (P only)"]["HitRate@10"] - EM.SASRec["HitRate@10"]).toFixed(3)}`)],
      [td("2b Objective", { bold: true }), td("margin^a x bridge boost"), td(`-${(EM["Hybrid + Ranker (P only)"]["HitRate@10"] - full["HitRate@10"]).toFixed(3)} HR@10, +${(full["Simulated_AOV_Lift_%"] - EM["Hybrid + Ranker (P only)"]["Simulated_AOV_Lift_%"]).toFixed(2)} pt AOV lift`)],
      [td("3 Guardrails", { bold: true }), td("Rules engine"), td(`Exact SKU ${f3(EM["Full + Guardrails (ship-to-home)"]["HitRate@10"])}; complementarity ${f3(full.Complementarity_Score)} -> ${f3(EM["Full + Guardrails (ship-to-home)"].Complementarity_Score)}`)]],
    8.2, 1.35, 4.53, [1.1, 1.5, 1.93], { fontSize: 11, rowH: 1.0 });

  s = content("Models across flows: HitRate@10 by population", "Same eight models evaluated on the populations behind each flow, plus vertical segments. BOPIS sessions are scored on relevance only (stock rules are in the guardrail stage).");
  const segs = Object.keys(M.by_segment);
  const segLabel = { "All test carts": "All carts", "Free-shipping gap (ship, cart below threshold)": "Flow 1 free-shipping gap", "BOPIS sessions": "Flow 2 BOPIS", "Apparel / footwear / accessories": "Apparel, footwear, access.", "Home decor": "Home decor", "Tech gadgets": "Tech gadgets" };
  const allV = []; segs.forEach((g) => MODELS.forEach((m) => allV.push(M.by_segment[g].models[m]["HitRate@10"])));
  table(s, [[th("Model")].concat(segs.map((g) => th(`${segLabel[g]} (n=${M.by_segment[g].n_carts})`, { align: "center", fontSize: 10 })))].concat(
    MODELS.map((m) => [td(SHORT[m], { bold: m.startsWith("Full Hybrid") })].concat(segs.map((g) => { const v = M.by_segment[g].models[m]["HitRate@10"]; return td(v.toFixed(3), { align: "center", fill: { color: heat(v, 0, 0.46) } }); })))),
    X0, 1.25, CW, [2.6].concat(segs.map(() => (CW - 2.6) / 6)), { rowH: 0.44 });
  bullets(s, ["Ordering of models is stable in every population: SASRec is the best single retriever, the ranker adds 1-4 points, popularity is near zero.",
    "Free-shipping-gap carts are the easiest (0.446): lower-priced baskets are more template-like. Home decor is the hardest for the margin objective (0.350 vs 0.364 P-only).",
    "Flows 3 and 4 (guardrails, VLM stylist) run on all 3,750 carts, so they share the All-carts column."], X0, 6.0, CW, 0.95, { fontSize: 12, paraSpaceAfter: 3 });

  s = content("Overall scorecard: stage-level metrics for all 3,750 carts");
  table(s, [[th("Stage"), th("Metric"), th("Value", { align: "right" }), th("Reading")],
    [td("1 Retrieval", { bold: true }), td("Target recall@150"), td(pc(POP.retrieval["target_recall@150"]), { align: "right", bold: true }), td("ceiling for everything downstream")],
    [td(""), td("Multi-source candidates per cart"), td(POP.retrieval.mean_multi_source_candidates.toFixed(1), { align: "right" }), td("retrievers agree on about 40% of candidates")],
    [td("2 Ranking", { bold: true }), td("Target in top-10 / top-50"), td(`${pc(POP.ranking["target_hit@10"])} / ${pc(POP.ranking["target_hit@50"])}`, { align: "right", bold: true }), td("most targets are in the top 50")],
    [td(""), td("Mean top-1 attach probability"), td(pc(POP.ranking.mean_top1_attach_prob), { align: "right" }), td("calibrated, not over-confident")],
    [td("3 Guardrails", { bold: true }), td("Funnel 50 -> carousel"), td(`${fun.ranked.toFixed(0)} -> ${fun.final.toFixed(1)}`, { align: "right", bold: true }), td("dedupe, BOPIS, substitutes, cap, diversity")],
    [td(""), td("Target blocked by a rule"), td(pc(POP.rules.target_blocked_rate), { align: "right" }), td("price cap and the 2-per-L2 cap dominate")],
    [td("4 Carousel", { bold: true }), td("Target in 6-slot carousel"), td(pc(POP.carousel["target_hit@6"]), { align: "right", bold: true }), td("exact SKU after all guardrails")],
    [td(""), td("Expected attach rate"), td(pc(POP.carousel.mean_expected_attach_rate), { align: "right" }), td("probability at least one item attaches")],
    [td(""), td("Expected AOV / margin lift"), td(`+$${POP.carousel.mean_expected_aov_lift_usd.toFixed(2)} / +$${POP.carousel.mean_expected_margin_lift_usd.toFixed(2)}`, { align: "right" }), td("per cart, probability-weighted")],
    [td("End-to-end", { bold: true }), td("Latency p50 / p95"), td(`${POP.carousel.p50_total_ms.toFixed(1)} / ${POP.carousel.p95_total_ms.toFixed(1)} ms`, { align: "right", bold: true }), td("RTX 3090 host, no VLM")]],
    X0, 1.3, CW, [1.9, 3.6, 2.1, 4.53], { rowH: 0.5 });

  s = content("Flow-level metrics: four flows side by side");
  table(s, [[th("Metric")].concat(F.flows.map((f, i) => th(`Flow ${i + 1}\n${f.title}`, { align: "center", fontSize: 11 })))].concat([
    ["Population (carts)", (p) => p.n_carts.toLocaleString("en-US")],
    ["1 Retrieval: target recall@150", (p) => pc(p.retrieval["target_recall@150"])],
    ["2 Ranking: target in top-10", (p) => pc(p.ranking["target_hit@10"])],
    ["3 Guardrails: target blocked", (p) => pc(p.rules.target_blocked_rate)],
    ["3 Guardrails: items kept of 50", (p) => p.rules.mean_funnel.final.toFixed(1)],
    ["4 Carousel: target hit@6", (p) => pc(p.carousel["target_hit@6"])],
    ["Bridging items per carousel", (p) => p.carousel.mean_bridging_in_carousel.toFixed(2)],
    ["Expected attach rate", (p) => pc(p.carousel.mean_expected_attach_rate)],
    ["Expected AOV lift ($)", (p) => "+" + p.carousel.mean_expected_aov_lift_usd.toFixed(2)],
    ["Latency p50 (ms)", (p) => p.carousel.p50_total_ms.toFixed(1)]].map((r) => [td(r[0], { bold: true })].concat(F.flows.map((f) => td(r[1](f.population), { align: "center" }))))),
    X0, 1.25, CW, [3.7, 2.1, 2.1, 2.1, 2.13], { rowH: 0.42 });
  t(s, "Flow 1 carts are cheaper baskets below their threshold (more bridging items and a higher AOV lift); Flow 2 is BOPIS only (more stock drops); Flows 3 and 4 use all carts.", X0, 6.5, CW, 0.5, { fontSize: 12, color: C.accent4 });

  s = content("Stage survival by flow: retrieved, ranked, shown");
  s.addChart(pres.charts.BAR, [
    { name: "Retrieved (150)", labels: F.flows.map((f) => f.title), values: F.flows.map((f) => +f.population.retrieval["target_recall@150"].toFixed(3)) },
    { name: "Ranker top-10", labels: F.flows.map((f) => f.title), values: F.flows.map((f) => +f.population.ranking["target_hit@10"].toFixed(3)) },
    { name: "In carousel (hit@6)", labels: F.flows.map((f) => f.title), values: F.flows.map((f) => +f.population.carousel["target_hit@6"].toFixed(3)) }],
    Object.assign(chartBase(), { x: X0, y: 1.25, w: 8.0, h: 5.6, barDir: "col", barGrouping: "clustered", chartColors: [H.indigo, H.green, H.coral], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: true, legendPos: "b", title: "Share of target items surviving each stage", catAxisLabelFontSize: 10, valAxisMaxVal: 1 }));
  card(s, 8.9, 1.35, 3.83, 5.4);
  t(s, "Reading the chart", 9.1, 1.45, 3.4, 0.35, { fontSize: 15, bold: true, color: C.text2 });
  bullets(s, ["Retrieval keeps 8 of 10 targets in every flow (88% in Flow 1).", "The ranker pulls 38-45% of targets into the top 10.", "Guardrails then keep 15-16%: the exact SKU is often a near-duplicate colourway that diversity removes, even though its category is still shown.", "Category-level hit rate stays 0.685 vs 0.784 without rules."], 9.1, 1.9, 3.45, 4.7, { fontSize: 13 });

  // ================================================================ SECTION 5 FLOWS & STORIES
  sectionSlide("05", "Flows and Streamlit stories", ["Four scenarios, two real held-out baskets each", "Every request traced through retrieval, ranking, guardrails and carousel", "Screenshots from the Streamlit workbench tell the story"]);
  s = content("Story: Maya fills a cart and the carousel completes the look", "Streamlit tab 1: scenario Smart Casual Blazer Cart, $7 away from free shipping.");
  let r0 = await img(s, ASSET("crop_live.png"), X0, 1.3, 7.6, 5.55);
  frame(s, X0, 1.3, r0.w, r0.h);
  [["1", "One-click scenario loads a $68 blazer cart; threshold $75."], ["2", "Six cards: attach probability, source tags (PMI/Swing, SASRec, VisualCompat)."], ["3", "Green \"Bridges Free Shipping!\" badges: each closes the $7 gap."], ["4", "KPI banner: cart $67.77 -> projected AOV $80.84, attach 22.2%, 18 ms."]].forEach((a, i) => {
    const y = 1.4 + i * 1.35; badge(s, a[0], 8.55, y); t(s, a[1], 9.1, y - 0.02, 3.6, 1.2, { fontSize: 14 }); });
  s = content("Story: Priya picks up a tech setup in store #102");
  r0 = await img(s, ASSET("crop_bopis.png"), X0, 1.3, 7.6, 5.55);
  frame(s, X0, 1.3, r0.w, r0.h);
  [["1", "Scenario BOPIS Store #102 Tech Setup selects Pickup and the store."], ["2", "Cards show in-store stock badges: only items with stock > 0 appear."], ["3", "The guardrail audit (tab 3) lists what was dropped and why."], ["4", "Same retrieval and ranking as ship-to-home; only the rules differ."]].forEach((a, i) => {
    const y = 1.4 + i * 1.35; badge(s, a[0], 8.55, y, 0.42, C.accent6); t(s, a[1], 9.1, y - 0.02, 3.6, 1.2, { fontSize: 14 }); });

  const flowSlides = async (n, tag) => {
    const f = F.flows[n - 1], p = f.population;
    s = content(`Flow ${n}: ${f.title}`, f.description);
    t(s, f.description, X0, 1.25, 5.3, 1.7, { fontSize: 14 });
    [[pc(p.retrieval["target_recall@150"]), "retrieved"], [pc(p.ranking["target_hit@10"]), "ranker top-10"], [pc(p.rules.target_blocked_rate), "blocked by rules"], [pc(p.carousel["target_hit@6"]), "in carousel"]].forEach((a, i) =>
      tile(s, X0 + (i % 2) * 2.7, 3.05 + Math.floor(i / 2) * 1.45, 2.55, 1.3, a[0], a[1], [C.accent1, C.accent6, C.accent3, C.accent2][i]));
    t(s, `Population: ${p.n_carts.toLocaleString("en-US")} test carts - ${p.carousel.mean_bridging_in_carousel.toFixed(2)} bridging items per carousel, p50 ${p.carousel.p50_total_ms.toFixed(1)} ms`, X0, 6.05, 5.3, 0.7, { fontSize: 12, color: C.accent4 });
    const ex = f.examples, rows = [[th("Stage metric"), th(ex[0].label.split(":")[0] + "\n" + ex[0].label.split(":")[1].trim().slice(0, 40), { fontSize: 10 }), th(ex[1].label.split(":")[0] + "\n" + ex[1].label.split(":")[1].trim().slice(0, 40), { fontSize: 10 })]];
    const g = (e) => e.stages;
    [["Mode / store", (e) => e.fulfillment_mode + (e.store_id ? " " + e.store_id : "")],
     ["Cart total", (e) => `$${g(e).carousel.kpis.cart_total.toFixed(0)} (thr $${e.free_shipping_threshold.toFixed(0)})`],
     ["Target item", (e) => `${e.target.category_l3} $${e.target.price.toFixed(0)}`],
     ["1 Candidates / multi-source", (e) => `${g(e).retrieval.n_candidates} / ${g(e).retrieval.multi_source}`],
     ["1 Target RRF rank", (e) => String(g(e).retrieval.target_rrf_rank)],
     ["2 Target ranker rank", (e) => String(g(e).ranking.target_ranker_rank)],
     ["2 Top-1 attach prob", (e) => pc(g(e).ranking.top1_attach_prob)],
     ["3 Funnel 50 -> final", (e) => `${g(e).rules.funnel.ranked} -> ${g(e).rules.funnel.final}`],
     ["3 Target blocked by", (e) => g(e).rules.target_blocked_by || "none"],
     ["4 Target shown (pos)", (e) => `${g(e).carousel.target_in_carousel ? "yes" : "no"} (${g(e).carousel.target_position ?? "-"})`],
     ["4 AOV lift / margin", (e) => `+$${g(e).carousel.kpis.expected_aov_lift.toFixed(2)} / +$${g(e).carousel.kpis.expected_margin_lift.toFixed(2)}`],
     ["Latency", (e) => `${g(e).carousel.total_ms.toFixed(0)} ms`]].forEach((r) => rows.push([td(r[0], { bold: true, fontSize: 11 }), td(r[1](ex[0]), { fontSize: 11 }), td(r[1](ex[1]), { fontSize: 11 })]));
    table(s, rows, 6.2, 1.3, 6.53, [2.1, 2.215, 2.215], { rowH: 0.42, fontSize: 11 });

    for (let k = 0; k < 2; k++) {
      const e = ex[k];
      s = content(`Story ${n}.${k + 1}: ${e.label.split(":")[1].trim()}`.slice(0, 70), e.why);
      t(s, [{ text: e.why + "  ", options: { bold: true } }, { text: `Target (star in the app): ${e.target.title}, $${e.target.price.toFixed(0)}. Target retrieved: ${e.stages.retrieval.target_in_candidates ? "yes" : "no"}; ranker rank ${e.stages.ranking.target_ranker_rank}; blocked by: ${e.stages.rules.target_blocked_by || "none"}; shown: ${e.stages.carousel.target_in_carousel ? "yes" : "no"}.`, options: {} }],
        X0, 1.2, CW, 0.62, { fontSize: 13, color: C.accent4 });
      const rr = await img(s, ASSET(`${tag}_ex${k + 1}_stages.png`), X0, 1.9, 8.3, 4.95); frame(s, X0, 1.9, rr.w, rr.h);
      const g = e.stages, px = X0 + rr.w + 0.3, pw = X0 + CW - px;
      card(s, px, 1.9, pw, 4.95); t(s, "Stage metrics", px + 0.15, 1.98, pw - 0.3, 0.35, { fontSize: 14, bold: true, color: C.text2 });
      bullets(s, [`Retrieval: ${g.retrieval.n_candidates} candidates, target RRF rank ${g.retrieval.target_rrf_rank}`, `Ranking: target ranker rank ${g.ranking.target_ranker_rank}, top-1 attach ${pc(g.ranking.top1_attach_prob)}`,
        `Guardrails: 50 -> ${g.rules.funnel.final}, target blocked by ${g.rules.target_blocked_by || "none"}`, `Carousel: target ${g.carousel.target_in_carousel ? "shown at #" + g.carousel.target_position : "not shown"}, AOV +$${g.carousel.kpis.expected_aov_lift.toFixed(2)}, ${g.carousel.total_ms.toFixed(0)} ms`],
        px + 0.15, 2.4, pw - 0.3, 4.3, { fontSize: 13 });
    }
  };
  for (let n = 1; n <= 4; n++) await flowSlides(n, ["f1", "f2", "f3", "f4"][n - 1]);
  s = content("Story 4.3: the carousel with live VLM rationale (boho cart)", "Captured from the Streamlit flows tab; the text was generated by qwen3-vl-30b-a3b-instruct.");
  const rc = await img(s, ASSET("f4_ex1_carousel.png"), X0, 1.3, CW, 4.75); frame(s, X0, 1.3, rc.w, rc.h);
  t(s, `Each card carries attach probability, retrieval-source tags and the VLM's one-sentence rationale. Espresso cart headline: "${F.flows[3].examples[1].styling.headline}" (harmony ${F.flows[3].examples[1].styling.visual_harmony_score}/10).`, X0, 6.2, CW, 0.65, { fontSize: 13, color: C.accent4 });

  // ================================================================ SECTION 6 DOCS & OPS
  sectionSlide("06", "Documentation and operations", ["Repository map and README", "REST API surface", "Quality gates, limits and next steps"]);
  s = content("Documentation at a glance: repository and README map");
  table(s, [[th("Path"), th("What it holds")],
    [td("README.md", { bold: true }), td("Architecture (Mermaid), setup, .env, data protocol, benchmark table, API curls, flows with screenshots")],
    [td("configs/config.yaml", { bold: true }), td("All hyperparameters, business rules (cap 0.45, 2 per L2, threshold 75), alpha 0.25, beta 0.30, VLM timeouts")],
    [td("run_pipeline.py", { bold: true }), td("7-stage pipeline; flags --quick, --skip-data, --reuse-models, --flows-only")],
    [td("src/data, src/models", { bold: true }), td("Generator, dataset; PMI/Swing, visual compat, SASRec, hybrid retrieval, XGBoost ranker")],
    [td("src/engine", { bold: true }), td("rules_engine, vlm_stylist, pipeline (orchestrator), evaluation")],
    [td("src/flows.py", { bold: true }), td("4 flows x 2 traced examples + population stage metrics")],
    [td("src/api, src/ui", { bold: true }), td("Flask + Swagger API; 5-tab Streamlit workbench")],
    [td("tests, verify_app.py", { bold: true }), td("13 pytest tests; 21 end-to-end checks incl. live VLM")],
    [td("outputs/", { bold: true }), td("data, models, faiss, plots, metrics, screenshots, logs")]],
    X0, 1.3, CW, [3.0, 9.13], { rowH: 0.52 });
  s = content("REST API surface");
  table(s, [[th("Endpoint"), th("Purpose"), th("Key response fields")],
    [td("GET /health", { bold: true }), td("GPU, models, FAISS, VLM connectivity"), td("cuda_available, device_name, vram_gb, faiss_index_count, vlm.reachable")],
    [td("GET /api/v1/catalog", { bold: true }), td("Search SKUs, store inventory"), td("items[], per-location inventory")],
    [td("POST /api/v1/recommend/cart", { bold: true }), td("Core real-time cross-sell"), td("recommendations[] (attach_prob, expected_aov_lift, expected_margin_lift, bridges_free_shipping, retrieval_sources, vlm_styling_rationale), kpis, funnel, latency_ms, audit_log")],
    [td("POST /api/v1/recommend/explain-vlm", { bold: true }), td("Multimodal audit of one cart + candidate"), td("headline, explanation, visual_harmony_score, source (vlm | fallback | cache)")],
    [td("GET /api/v1/metrics", { bold: true }), td("Offline metrics and plot links"), td("HitRate, NDCG, Complementarity, AOV lift, feature importance")],
    [td("/apidocs", { bold: true }), td("Swagger UI"), td("OpenAPI from flasgger")]],
    X0, 1.3, CW, [3.3, 3.2, 5.63], { rowH: 0.62 });
  t(s, "Example payload: {\"cart_skus\": [\"SKU_0012\",\"SKU_0045\"], \"fulfillment_mode\": \"BOPIS\", \"store_id\": \"STORE_102\", \"free_shipping_threshold\": 75.0, \"top_k\": 6, \"use_vlm_stylist\": true}", X0, 5.9, CW, 0.9, { fontSize: 12, color: C.accent4 });
  s = content("Quality gates: tests, verification and honesty about limits");
  [["13", "pytest tests (models, rules, API, flows)", C.accent1], ["21", "verify_app.py checks, VLM offline and live", C.accent6], ["16 ms", "p50 serving latency, no VLM", C.accent2]].forEach((a, i) => tile(s, X0 + i * 4.1, 1.3, 3.9, 1.3, a[0], a[1], a[2]));
  card(s, X0, 2.9, 5.95, 3.9); t(s, "What is verified", X0 + 0.2, 3.0, 5.5, 0.35, { fontSize: 15, bold: true, color: C.text2 });
  bullets(s, ["Hub penalty, causal masking and cross-category retrieval unit tests", "Every BOPIS response has stock > 0 at the chosen store", "Substitute, price-cap, bridge-exception and diversity rules", "Flask boots twice: VLM forced offline (template) and live (source = vlm)", "Streamlit boots headless and executes all 5 tabs"], X0 + 0.2, 3.4, 5.55, 3.3, { fontSize: 13 });
  card(s, 6.78, 2.9, 5.95, 3.9); t(s, "Limits and next steps", 6.98, 3.0, 5.5, 0.35, { fontSize: 15, bold: true, color: C.text2 });
  bullets(s, ["Data is synthetic: absolute numbers will differ on real baskets", "Exact-SKU hit rate under guardrails is low by design; tune cap and diversity per business", "Visual encoder sees rendered cards, not real photography", "faiss-gpu is unavailable on Windows (CPU index; GPU path coded)", "Next: online A/B on real traffic, per-store price rules, bandit exploration"], 6.98, 3.4, 5.55, 3.3, { fontSize: 13 });

  // ================================================================ APPENDIX
  sectionSlide("A", "Appendix", ["Configuration, features and data schema", "Ranker diagnostics and training curves", "All eight traced examples and reason codes", "Workbench tour"]);
  s = content("A1  Configuration and hyperparameters");
  table(s, [[th("Area"), th("Setting"), th("Value")],
    [td("Data"), td("SKUs / baskets / days / stores"), td("1,500 / 25,000 / 120 / 5 + warehouse; stock-out rate 8%; thresholds {50, 75, 100}")],
    [td("PMI / Swing"), td("half-life, min pair count, shrink, alpha, hub penalty"), td("45 d, 2, 3.0, 1.0, 0.25; Swing uses most recent 200 baskets per item")],
    [td("Visual"), td("embed dim, hidden, batch, epochs, temperature"), td("128, 512, 1024, 30, 0.07; AdamW lr 1e-3")],
    [td("SASRec"), td("d, layers, heads, max_len, dropout, negatives"), td("64, 2, 2, 10, 0.2, 256; AdamW lr 1e-3, patience 6")],
    [td("Retrieval"), td("per source / candidates / ranked / RRF k"), td("60 / 150 / 50 / 60")],
    [td("Ranker"), td("trees, depth, lr, subsample, label"), td("500 (early stop 30), 6, 0.06, 0.8, label = next item; alpha 0.25, beta 0.30")],
    [td("Rules"), td("price cap, per-L2, default threshold, top-k"), td("0.45 x cart, 2, $75, 6")],
    [td("VLM"), td("timeout, probe, images"), td("90 s, 2 s, 3 cart + 6 recommendation images")]],
    X0, 1.3, CW, [1.8, 4.4, 5.93], { rowH: 0.58 });
  s = content("A2  The 21 ranker features");
  const feats = [["Retriever signals", "pmi_score, swing_score, sasrec_cosine_sim, visual_compat_score"], ["Cart and price", "cart_total, distance_to_free_shipping = max(0, threshold - total), fills_free_shipping_gap, price_ratio_to_cart"],
    ["Style and priors", "same_style_tag (majority cart style), category_pair_prior (P(cat c | cat a) from retrieval baskets)"], ["Supplementary context", "item_pop_log, cart_size, n_sources (how many retrievers proposed it)"],
    ["Relative rank and gap", "rank_pmi, rank_swing, rank_sasrec, rank_visual; gap_pmi, gap_swing, gap_sasrec, gap_visual (distance to the best candidate)"]];
  feats.forEach((f, i) => { const y = 1.3 + i * 1.0; card(s, X0, y, CW, 0.88); t(s, f[0], X0 + 0.2, y + 0.08, 3.0, 0.8, { fontSize: 14, bold: true, color: C.text2, valign: "middle" }); t(s, f[1], X0 + 3.4, y + 0.08, 8.5, 0.8, { fontSize: 13, valign: "middle" }); });
  t(s, "The first ten are the specified features; the supplementary and relative-rank features were added to give the trees scale-free views of each retriever.", X0, 6.4, CW, 0.5, { fontSize: 12, color: C.accent4 });
  s = content("A3  Data schema");
  table(s, [[th("Table"), th("Key columns")],
    [td("catalog.parquet", { bold: true }), td("sku_id, title, brand, category_l1/l2/l3, color, color_family, style_tag, price, margin_pct, size_options, is_multi_buy, popularity, group_id, image_path")],
    [td("inventory.parquet", { bold: true }), td("sku_id, location_id (STORE_101..105, WAREHOUSE_ONLINE), stock")],
    [td("sessions.parquet", { bold: true }), td("session_id, ts, user_id, theme, channel, store_id, fulfillment_mode, free_ship_threshold, items[], returns[], negatives[]")],
    [td("catalog_images/*.png", { bold: true }), td("224 x 224 cards: category silhouette, colour swatch, style badge, price")],
    [td("outputs/models", { bold: true }), td("co_visitation.npz, category_prior.npz, visual_compat.pt, sasrec.pt, ranker.json + isotonic pickle, training histories")],
    [td("outputs/faiss", { bold: true }), td("visual_compat.index, sasrec_items.index")],
    [td("outputs/metrics", { bold: true }), td("eval_metrics.json, flow_results.json, model_flow_matrix.json")]],
    X0, 1.3, CW, [3.0, 9.13], { rowH: 0.62 });
  s = content("A4  Ranker diagnostics: what the trees use");
  const fi = Object.entries(E.feature_importance).sort((a, b) => b[1] - a[1]).slice(0, 12).reverse();
  s.addChart(pres.charts.BAR, [{ name: "importance", labels: fi.map((a) => a[0]), values: fi.map((a) => +a[1].toFixed(3)) }],
    Object.assign(chartBase(), { x: X0, y: 1.25, w: 6.6, h: 5.6, barDir: "bar", chartColors: [H.indigo], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", showLegend: false, title: "XGBoost feature importance (top 12)", catAxisLabelFontSize: 10 }));
  await img(s, PLOT("calibration.png"), 7.5, 1.3, 5.2, 4.2); frame(s, 7.5, 1.3, 5.2, 4.2);
  t(s, `Calibration: isotonic regression lowers validation log-loss from ${E.ranker.val_logloss_raw.toFixed(4)} to ${E.ranker.val_logloss_calibrated.toFixed(4)}; AUC ${E.ranker.val_auc.toFixed(3)}; best XGBoost iteration ${E.ranker.best_iteration}.`, 7.5, 5.65, 5.2, 1.2, { fontSize: 12, color: C.accent4 });
  s = content("A5  Training curves");
  await img(s, PLOT("training_curves.png"), X0, 1.3, CW, 3.6); frame(s, X0, 1.3, CW, 3.6);
  bullets(s, [`SASRec: loss falls from 5.27 to 2.70; validation HR@10 peaks at ${E.sasrec_best_val_hr10.toFixed(3)} around epoch 31 and early stopping ends training at epoch 37.`, "Visual head: InfoNCE falls from 5.95 to 5.49 over 30 epochs (random-guess level for a 1,024 batch is ln 1024 = 6.93).", "Both train in minutes on one RTX 3090 with autocast; the ranker needs seconds."], X0, 5.1, CW, 1.7, { fontSize: 14 });
  s = content("A6  All eight traced examples, stage by stage");
  const allEx = []; F.flows.forEach((f, i) => f.examples.forEach((e) => allEx.push([i + 1, e])));
  table(s, [[th("Flow"), th("Example"), th("Retrieval cand. / rank"), th("Ranker rank"), th("Funnel"), th("Blocked by"), th("In carousel"), th("AOV lift"), th("ms")]].concat(
    allEx.map(([n, e]) => { const g = e.stages; return [td(String(n), { fontSize: 11 }), td(e.label.split(":")[1].trim().slice(0, 34), { fontSize: 11 }), td(`${g.retrieval.n_candidates} / ${g.retrieval.target_rrf_rank}`, { fontSize: 11 }),
      td(String(g.ranking.target_ranker_rank), { fontSize: 11 }), td(`50 -> ${g.rules.funnel.final}`, { fontSize: 11 }), td(g.rules.target_blocked_by || "none", { fontSize: 11 }),
      td(g.carousel.target_in_carousel ? "yes" : "no", { fontSize: 11 }), td(`+$${g.carousel.kpis.expected_aov_lift.toFixed(2)}`, { fontSize: 11 }), td(g.carousel.total_ms.toFixed(0), { fontSize: 11 })]; })),
    X0, 1.3, CW, [0.6, 3.4, 1.7, 1.1, 1.1, 1.9, 1.0, 0.8, 0.53], { rowH: 0.5, fontSize: 11 });
  t(s, "Examples 1-2 of Flow 3 show targets blocked on purpose: diversity cap (substitute example) and price cap (anchoring example). The Flow 4 rows include live VLM time.", X0, 6.15, CW, 0.7, { fontSize: 12, color: C.accent4 });
  s = content("A7  Guardrail reason codes and average drops per cart");
  table(s, [[th("Reason code"), th("Meaning"), th("Drops per cart", { align: "right" })],
    [td("ALREADY_IN_CART", { bold: true }), td("candidate is already in the cart"), td("0.00", { align: "right" })],
    [td("BOPIS_STORE_OUT_OF_STOCK", { bold: true }), td("stock <= 0 at the pickup store (BOPIS only)"), td(dp.BOPIS_STORE_OUT_OF_STOCK.toFixed(2), { align: "right" })],
    [td("SUBSTITUTE_SAME_CATEGORY", { bold: true }), td("same category_l3 as a cart item and not multi-buy"), td(dp.SUBSTITUTE_SAME_CATEGORY.toFixed(2), { align: "right" })],
    [td("PRICE_ANCHOR_CAP", { bold: true }), td("price > 0.45 x cart total and does not bridge free shipping"), td(dp.PRICE_ANCHOR_CAP.toFixed(2), { align: "right" })],
    [td("DIVERSITY_CAP_L2", { bold: true }), td("third item from the same category_l2 in the top-K"), td(dp.DIVERSITY_CAP_L2.toFixed(2), { align: "right" })]],
    X0, 1.3, CW, [4.0, 6.0, 2.13], { rowH: 0.6 });
  t(s, "An item is dropped by the first rule it fails, in the order above. The Streamlit Rules and Guardrail X-Ray tab lets you move the cap, diversity and toggles and watch the funnel change.", X0, 5.2, CW, 1.0, { fontSize: 14, color: C.accent4 });
  s = content("A8  Workbench tour: guardrail X-ray, model explorer, evaluation");
  const tour = [["crop_xray.png", "Rules and Guardrail X-Ray: funnel and blocked items"], ["crop_explorer.png", "Model and Graph Explorer: neighbours, heatmap, embeddings"], ["crop_eval.png", "Evaluation and GPU telemetry"]];
  for (let i = 0; i < 3; i++) { const x = X0 + i * 4.1; await img(s, ASSET(tour[i][0]), x, 1.3, 3.9, 4.9); frame(s, x, 1.3, 3.9, 3.65); t(s, tour[i][1], x, 5.1, 3.9, 0.6, { fontSize: 13, bold: true, color: C.text2 }); }
  bullets(s, ["Tab 3: move the price cap, diversity cap and rule toggles; the funnel and audit table update live.", "Tab 4: neighbours from each retriever for any SKU, category heatmap, PCA of embeddings.", "Tab 5: the benchmark table, training curves, feature importance, calibration, GPU telemetry."], X0, 5.8, CW, 1.1, { fontSize: 12, paraSpaceAfter: 3 });

  // ================================================================ GLOSSARY
  sectionSlide("G", "Glossary", ["Abbreviations and acronyms", "Retail and domain terms", "Machine-learning terms"]);
  const gl = (title, rows) => {
    const parts = Math.ceil(rows.length / 16), size = Math.ceil(rows.length / parts);
    for (let p = 0; p < parts; p++) {
      s = content(parts > 1 ? `${title} (${p + 1}/${parts})` : title);
      const chunk = rows.slice(p * size, (p + 1) * size), half = Math.ceil(chunk.length / 2);
      [chunk.slice(0, half), chunk.slice(half)].forEach((part, c) => table(s, [[th("Term"), th("Meaning")]].concat(part.map((r) => [td(r[0], { bold: true, fontSize: 12 }), td(r[1], { fontSize: 12 })])),
        X0 + c * 6.15, 1.3, 5.98, [1.55, 4.43], { rowH: 0.58, fontSize: 12 }));
    }
  };
  gl("Abbreviations and acronyms", [
    ["AOV", "Average Order Value: total revenue / number of orders"], ["BOPIS", "Buy Online, Pick up In Store"], ["FBT", "Frequently Bought Together carousel"], ["CTL", "Complete the Look: visually matching items"],
    ["SKU", "Stock Keeping Unit: one sellable product variant"], ["KPI", "Key Performance Indicator"], ["PMI", "Pointwise Mutual Information (association strength)"], ["PPMI", "Positive PMI: PMI floored at zero"],
    ["SASRec", "Self-Attentive Sequential Recommendation (transformer)"], ["RRF", "Reciprocal Rank Fusion: merges ranked lists by 1/(k+rank)"], ["FAISS", "Facebook AI Similarity Search: vector index library"], ["AMP", "Automatic Mixed Precision (fp16/fp32 on GPU)"],
    ["CUDA", "NVIDIA GPU compute platform"], ["VLM", "Vision-Language Model (reads images and text)"], ["XGB", "XGBoost gradient-boosted decision trees"], ["AUC", "Area Under the ROC Curve (ranking separability)"],
    ["HR@K", "HitRate@K: share of carts whose target is in the top K"], ["NDCG@K", "Normalised Discounted Cumulative Gain at K"], ["L1/L2/L3", "category_l1 / l2 / l3: department / group / leaf category"], ["API", "Application Programming Interface (here REST/Flask)"],
    ["UI", "User Interface (Streamlit workbench)"], ["CORS", "Cross-Origin Resource Sharing"], ["PCA", "Principal Component Analysis (2-D embedding view)"], ["JSON", "JavaScript Object Notation"]]);
  gl("Retail and domain terms", [
    ["Cross-sell", "Recommending additional, related products to what is in the cart"], ["Attach rate", "Share of orders where a recommended item is added to the cart"], ["AOV lift", "Increase in average order value caused by recommendations"],
    ["Margin lift", "Added gross profit: probability x price x margin %"], ["Free-shipping threshold", "Cart value above which delivery is free (e.g. $75)"], ["Bridging", "Item whose price closes the gap to the free-shipping threshold"],
    ["BOPIS parity", "Online recommendations must match what is in stock at the pickup store"], ["Substitute", "Item that serves the same need as a cart item (same leaf category)"], ["Complement", "Item used together with a cart item (belt with chinos)"],
    ["Multi-buy category", "Category where buying several is normal (socks, cables, candles)"], ["Price anchoring", "Shoppers judge an add-on against cart value; large add-ons feel expensive"], ["Complementarity score", "Share of recommendations that are non-substitute with category-pair lift >= 1.5"],
    ["Style tag", "Aesthetic label: Minimalist, Streetwear, Smart Casual, Boho, Tech"], ["Carousel", "The 4-6 item strip shown on the cart page"], ["Omnichannel", "Online, app and store experiences treated as one journey"], ["Guardrail", "Deterministic business rule applied after ranking"]]);
  gl("Machine-learning terms", [
    ["Retrieval", "Cheap first stage that narrows the catalog to a few hundred candidates"], ["Ranking", "Second stage that scores candidates with richer features"], ["Co-visitation", "Items appearing in the same basket or session"],
    ["Swing", "Item similarity that down-weights baskets overlapping heavily (hub-resistant)"], ["Hub item", "Very popular item connected to almost everything"], ["Time decay", "Older baskets count less (half-life 45 days)"],
    ["InfoNCE", "Contrastive loss: pull true pairs together, push in-batch others apart"], ["Dual projection", "Two embedding heads: anchor side and candidate side"], ["Causal mask", "Attention mask so a position sees only earlier items"],
    ["Sampled softmax", "Softmax over the target plus sampled negatives (cheaper)"], ["Isotonic calibration", "Monotone mapping that makes scores match observed frequencies"], ["Leave-last-out", "Hold out the last basket item as the test target"],
    ["Leakage", "Evaluation information leaking into training (avoided by the time split)"], ["Embedding", "Learned dense vector for an item or cart"], ["Funnel", "Candidate counts shrinking stage by stage"], ["Audit log", "Reason-coded list of every dropped candidate"]]);

  // ================================================================ closing
  beginSection("Summary");
  s = content("Summary and next steps");
  [["1", "A four-stage flow", "retrieval -> ranking -> guardrails -> carousel, 16 ms end to end, fully traced with stage metrics."], ["2", "Seven components", "SASRec leads single retrievers; the hybrid + ranker adds recall and precision; rules and VLM make it shippable."],
    ["3", "Honest metrics", `HR@10 ${f3(full["HitRate@10"])}, AOV lift ${full["Simulated_AOV_Lift_%"].toFixed(2)}%, guardrails trade exact hits for complementarity.`], ["4", "Next", "Validate on real baskets, run an A/B test, tune caps per category, add bandit exploration."]].forEach((a, i) => {
    const x = X0 + (i % 2) * 6.15, y = 1.4 + Math.floor(i / 2) * 2.5; card(s, x, y, 5.98, 2.3); badge(s, a[0], x + 0.2, y + 0.2, 0.5, i === 3 ? C.accent3 : C.accent1);
    t(s, a[1], x + 0.9, y + 0.22, 4.8, 0.45, { fontSize: 18, bold: true, color: C.text2 }); t(s, a[2], x + 0.9, y + 0.8, 4.8, 1.4, { fontSize: 16 }); });

  // ---------------------------------------------------------------- fill TOC (needs section start pages)
  const toc = sections.filter((x) => x.title !== "Overview");
  const half = Math.ceil(toc.length / 2);
  const tocNames = { "Problem, solution and data": "Why it matters, high-level flow, architecture, data and protocol", "The models": "PMI/Swing, visual compat, SASRec, ranker, rules engine, VLM stylist",
    "Detailed end-to-end flow": "Online request flow, offline pipeline, stage-level measurements", "Model comparison and metrics": "All models x all metrics, flows x models, overall / flow / stage scorecards",
    "Flows and Streamlit stories": "Four flows x two examples, screenshot stories", "Documentation and operations": "Repository map, API, quality gates and limits", "Appendix": "Config, features, schema, diagnostics, examples, tour",
    "Glossary": "Abbreviations, retail terms, ML terms", "Summary": "Key messages and next steps" };
  toc.forEach((sec, i) => {
    const col = i < half ? 0 : 1, row = i < half ? i : i - half, x = X0 + col * 6.15, y = 1.3 + row * 1.12;
    card(tocSlide, x, y, 5.98, 0.98);
    tocSlide.addShape(pres.ShapeType.roundRect, { x: x + 0.15, y: y + 0.19, w: 0.6, h: 0.6, rectRadius: 0.08, fill: { color: H.indigo }, line: { color: H.indigo } });
    t(tocSlide, String(sec.start), x + 0.15, y + 0.19, 0.6, 0.6, { fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    t(tocSlide, sec.title, x + 0.95, y + 0.1, 4.9, 0.38, { fontSize: 15, bold: true, color: C.text2 });
    t(tocSlide, tocNames[sec.title] || "", x + 0.95, y + 0.5, 4.9, 0.45, { fontSize: 11, color: C.accent4 });
  });
  t(tocSlide, "Numbers show the first slide of each section.", X0, 6.75, 6, 0.3, { fontSize: 11, color: C.accent4 });

  await pres.writeFile({ fileName: OUTFILE });
  await applyTheme(OUTFILE, THEME);
  console.log("written", OUTFILE, nSlides, "slides");
})();
