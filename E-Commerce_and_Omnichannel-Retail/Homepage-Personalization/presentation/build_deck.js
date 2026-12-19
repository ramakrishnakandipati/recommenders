// Builds Omnichannel_Homepage_Personalization.pptx from deck_data.json + outputs/ assets.
// Usage: node presentation/build_deck.js   (run from the project root)
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const SKILL = process.env.PPTX_SKILL_DIR;
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(__dirname, "Omnichannel_Homepage_Personalization.pptx");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const A = (f) => path.join(__dirname, "assets", f);
const SHOT = (f) => path.join(ROOT, "outputs", "screenshots", f);
const PLOT = (f) => path.join(ROOT, "outputs", "plots", f);
const FEAT = (f) => path.join(ROOT, "outputs", "feature_visualizations", f);

const THEME = {
  name: "Retail Teal",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: { dk1: "14231F", lt1: "FFFFFF", dk2: "0F3D37", lt2: "EEF4F1", accent1: "0F766E", accent2: "F59E0B",
    accent3: "E4572E", accent4: "5B6B66", accent5: "8FB8AE", accent6: "2F4858", hlink: "0F766E", folHlink: "5B6B66" },
};
// hex copies for options that cannot take scheme colors (charts)
const H = { teal: "0F766E", amber: "F59E0B", coral: "E4572E", slate: "5B6B66", sage: "8FB8AE", dark: "0F3D37", grey: "B8C4C0", ink: "14231F" };

const f2 = (x) => (x == null ? "n/a" : Number(x).toFixed(2));
const f3 = (x) => (x == null ? "n/a" : Number(x).toFixed(3));
const pc = (x) => `${Math.round(x * 100)}%`;
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const S = D.summary, R = S.retrieval, HP = S.homepage, CMP = D.compare;
const TASKS = ["pCTR", "pATC", "pCVR", "pReturn", "pRetention"];
const FLOW_NAMES = ["Long-term loyalist", "Real-time session shift", "Omnichannel BOPIS", "Cold-start visitor"];

async function imgSize(file) { const m = await sharp(file).metadata(); return { w: m.width, h: m.height }; }

async function build(secNums) {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "Omnichannel Homepage Personalization - end-to-end flow, models and metrics";
  pres.author = "Homepage Personalization project";
  const C = pres.SchemeColor;
  const marks = {}; // section -> first slide number
  let sec = null;
  const sizes = {};
  for (const f of fs.readdirSync(path.join(__dirname, "assets"))) sizes[A(f)] = await imgSize(A(f));
  for (const f of fs.readdirSync(SHOT("")).filter((x) => x.endsWith(".png"))) sizes[SHOT(f)] = await imgSize(SHOT(f));
  for (const f of fs.readdirSync(PLOT("")).filter((x) => x.endsWith(".png"))) sizes[PLOT(f)] = await imgSize(PLOT(f));
  for (const f of fs.readdirSync(FEAT("")).filter((x) => x.endsWith(".png"))) sizes[FEAT(f)] = await imgSize(FEAT(f));

  // ------------------------------------------------------------------ layouts
  const footer = { text: { text: "Omnichannel Homepage Personalization  |  end-to-end flow, models and metrics", options: { x: 0.6, y: 7.05, w: 9, h: 0.3, fontSize: 10, color: C.accent4, margin: 0, isTextBox: true } } };
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: C.background1 },
    objects: [footer, { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 0.85, fontSize: 32, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } }],
    slideNumber: { x: 12.2, y: 7.05, w: 0.55, h: 0.3, fontSize: 10, color: C.accent4 },
  });
  pres.defineSlideMaster({
    title: "TITLE", background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.0, w: 11.5, h: 1.8, fontSize: 48, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.0, w: 11, h: 1.0, fontSize: 22, color: C.accent5, valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "SECTION", background: { color: C.accent1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.7, w: 11.5, h: 1.3, fontSize: 46, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.15, w: 10.5, h: 1.2, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
    ],
  });

  // ------------------------------------------------------------------ helpers
  const newSlide = (title, notes) => {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sec });
    s.addText(title, { placeholder: "title" });
    if (notes) s.addNotes(notes);
    return s;
  };
  const section = (num, title, blurb) => {
    sec = `${num}. ${title}`;
    pres.addSection({ title: sec });
    const s = pres.addSlide({ masterName: "SECTION", sectionTitle: sec });
    marks[sec] = pres.slides.length;
    s.addText((typeof num === "number" ? String(num).padStart(2, "0") : num), { x: 0.9, y: 1.2, w: 3, h: 1.4, fontSize: 72, bold: true, color: C.accent2, fontFace: "Cambria", margin: 0, isTextBox: true, objectName: "Section number" });
    s.addText(title, { placeholder: "title" });
    s.addText(blurb, { placeholder: "body" });
    return s;
  };
  const bullets = (items, o = {}) => items.map((it, i) => {
    const last = i === items.length - 1;
    if (Array.isArray(it)) return [{ text: it[0] + " ", options: { bold: true, bullet: true, color: C.text2 } }, { text: it[1], options: { breakLine: !last } }];
    return [{ text: it, options: { bullet: true, breakLine: !last } }];
  }).flat();
  const text = (s, items, x, y, w, h, o = {}) => s.addText(bullets(items), { x, y, w, h, fontSize: o.fontSize || 16, color: C.text1, valign: "top", paraSpaceAfter: o.gap == null ? 8 : o.gap, margin: 0, isTextBox: true, objectName: o.name || "Body text" });
  const para = (s, t, x, y, w, h, o = {}) => s.addText(t, { x, y, w, h, fontSize: o.fontSize || 16, color: o.color || C.text1, bold: !!o.bold, italic: !!o.italic, align: o.align || "left", valign: o.valign || "top", margin: 0, isTextBox: true, objectName: o.name || "Text" });
  const card = (s, x, y, w, h, head, body, o = {}) => {
    s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: o.fill || C.background2 }, line: { color: o.fill || C.background2, width: 0 }, rectRadius: 0.08, objectName: `Card ${head}` });
    s.addText(head, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.4, fontSize: o.headSize || 16, bold: true, color: o.headColor || C.text2, margin: 0, isTextBox: true, valign: "top", objectName: `Card title ${head}` });
    s.addText(body, { x: x + 0.2, y: y + 0.6, w: w - 0.4, h: h - 0.75, fontSize: o.size || 14, color: C.text1, margin: 0, isTextBox: true, valign: "top", objectName: `Card body ${head}` });
  };
  const stat = (s, x, y, w, value, label, o = {}) => {
    s.addShape(pres.ShapeType.roundRect, { x, y, w, h: o.h || 1.45, fill: { color: o.fill || C.background2 }, line: { color: o.fill || C.background2, width: 0 }, rectRadius: 0.08, objectName: `Stat ${label}` });
    s.addText(value, { x: x + 0.1, y: y + 0.12, w: w - 0.2, h: 0.75, fontSize: o.vsize || 36, bold: true, color: o.color || C.accent1, align: "center", valign: "middle", margin: 0, fontFace: "Cambria", isTextBox: true, objectName: `Stat value ${label}` });
    s.addText(label, { x: x + 0.1, y: y + 0.88, w: w - 0.2, h: (o.h || 1.45) - 0.95, fontSize: 13, color: C.accent4, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: `Stat label ${label}` });
  };
  const image = (s, file, x, y, maxW, maxH, alt) => {
    const { w, h } = sizes[file];
    const k = Math.min(maxW / w, maxH / h);
    const iw = w * k, ih = h * k;
    const ix = x + (maxW - iw) / 2, iy = y + (maxH - ih) / 2;
    s.addShape(pres.ShapeType.rect, { x: ix - 0.04, y: iy - 0.04, w: iw + 0.08, h: ih + 0.08, fill: { color: C.background1 }, line: { color: C.accent5, width: 0.75 }, objectName: "Image frame" });
    s.addImage({ path: file, x: ix, y: iy, w: iw, h: ih, altText: alt });
    return { x: ix, y: iy, w: iw, h: ih };
  };
  const source = (s, t) => para(s, t, 0.6, 6.72, 12.1, 0.28, { fontSize: 10, color: C.accent4, name: "Source note" });
  const hdr = (t, o = {}) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.accent1 }, fontSize: o.fontSize || 12, align: o.align || "left", valign: "middle" } });
  const cell = (t, o = {}) => ({ text: String(t), options: { fontSize: o.fontSize || 12, bold: !!o.bold, color: o.color || C.text1, fill: { color: o.fill || C.background1 }, align: o.align || "left", valign: "middle" } });
  const table = (s, rows, x, y, w, colW, o = {}) => s.addTable(rows, { x, y, w, colW, border: { type: "solid", pt: 0.5, color: "D5DEDA" }, margin: [0.04, 0.08, 0.04, 0.08], rowH: o.rowH, autoPage: false, objectName: o.name || "Table" });
  const chartBase = (title, o = {}) => ({
    showTitle: true, title, titleFontSize: 14, titleColor: H.dark, titleFontFace: "+mj-lt",
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
    catAxisLabelColor: H.slate, valAxisLabelColor: H.slate, catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
    dataLabelFontSize: 10, dataLabelColor: H.ink, legendFontSize: 11, legendColor: H.slate,
    valGridLine: { color: "E3EAE7", size: 0.5 }, catGridLine: { style: "none" }, ...o,
  });

  // ================================================================== 1. title
  let s = pres.addSlide({ masterName: "TITLE" });
  s.addText("Omnichannel Homepage Personalization", { placeholder: "title" });
  s.addText("End-to-end flow, models, metrics and scenario stories for a GPU-accelerated retail recommender", { placeholder: "body" });
  s.addText("Two-Tower retrieval  >  omnichannel rules  >  MMoE ranking  >  business score + MMR  >  4 carousels", { x: 0.9, y: 5.6, w: 11.5, h: 0.4, fontSize: 16, color: C.accent2, margin: 0, isTextBox: true, objectName: "Pipeline tagline" });
  s.addText("All results are measured on synthetic data (10,000 users, 5,000 SKUs, 25 stores, 150,000 funnel events)", { x: 0.9, y: 6.3, w: 11.5, h: 0.35, fontSize: 13, color: C.accent5, margin: 0, isTextBox: true, objectName: "Data caveat" });
  s.addNotes("Opening. This deck explains the system end to end: what each stage does, which models are involved, how they compare with baselines, and how four representative shopper scenarios behave in the Streamlit workbench. All numbers come from the repository's outputs folder and are measured on synthetic data.");

  // ================================================================== 2. TOC (numbers filled on 2nd pass)
  s = newSlide("Table of contents");
  const toc = [
    ["1", "Problem and end-to-end flow", "Objectives, pipeline, request lifecycle, documentation overview"],
    ["2", "Models", "Two-Tower, MMoE, rules, MMR, Thompson Sampling"],
    ["3", "Overall metrics and model comparison", "Retrieval, ranking, baselines, trade-offs, latency"],
    ["4", "Flow-level and stage-level metrics", "4 flows x 2 examples, funnel, model comparison across flows"],
    ["5", "Scenario stories (Streamlit)", "Loyalist, session shift, BOPIS, cold start, workbench tour"],
    ["6", "Findings and next steps", "What works, limits, recommendations"],
    ["A", "Appendix", "Formulas, configuration, visuals, full tables, tests, API, data"],
    ["G", "Glossary and abbreviations", "Domain, ML and metric terms with definitions"],
  ];
  const secKeys = ["1. Problem and end-to-end flow", "2. Models", "3. Overall metrics and model comparison", "4. Flow-level and stage-level metrics", "5. Scenario stories (Streamlit)", "6. Findings and next steps", "A. Appendix", "G. Glossary and abbreviations"];
  toc.forEach((r, i) => {
    const y = 1.45 + i * 0.64;
    s.addShape(pres.ShapeType.ellipse, { x: 0.6, y, w: 0.46, h: 0.46, fill: { color: i === 6 || i === 7 ? C.accent4 : C.accent1 }, line: { color: C.background1, width: 0 }, objectName: `TOC badge ${r[0]}` });
    s.addText(r[0], { x: 0.6, y, w: 0.46, h: 0.46, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `TOC number ${r[0]}` });
    s.addText(r[1], { x: 1.3, y: y - 0.02, w: 5.2, h: 0.5, fontSize: 18, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true, objectName: `TOC title ${r[0]}` });
    s.addText(r[2], { x: 6.5, y: y - 0.02, w: 5.2, h: 0.5, fontSize: 14, color: C.accent4, valign: "middle", margin: 0, isTextBox: true, objectName: `TOC desc ${r[0]}` });
    s.addText(secNums && secNums[secKeys[i]] ? `slide ${secNums[secKeys[i]]}` : "", { x: 11.6, y: y - 0.02, w: 1.1, h: 0.5, fontSize: 14, bold: true, color: C.accent1, align: "right", valign: "middle", margin: 0, isTextBox: true, objectName: `TOC page ${r[0]}` });
  });

  // ================================================================== 3. exec summary
  s = newSlide("Executive summary", "Headline results. Retrieval finds the clicked item in the top 500 four times out of five; ranking AUCs are 0.80 to 0.84 for the click funnel; the whole pipeline runs in about 18 ms median, well under the 50 ms budget.");
  stat(s, 0.6, 1.4, 2.85, f2(R["recall@500"]), "Recall@500 of the clicked item (random: 0.10)");
  stat(s, 3.6, 1.4, 2.85, f2(S.task_auc.pCTR), "AUC of pCTR; pATC 0.82, pCVR 0.80");
  stat(s, 6.6, 1.4, 2.85, `${S.latency_ms.p50.toFixed(0)} ms`, `median latency; p99 ${S.latency_ms.p99.toFixed(0)} ms vs 50 ms budget`, { color: C.accent3 });
  stat(s, 9.6, 1.4, 3.1, pc(HP.catalog_coverage), "catalog coverage over 300 homepages");
  text(s, [
    ["What it is:", "a three-stage recommender that fuses long-term taste with live session intent and enforces online and store inventory rules."],
    ["Why two models:", "Two-Tower retrieval finds 500 candidates fast, including cold-start SKUs; MMoE scores five outcomes (click, cart, purchase, return, retention)."],
    ["Beats baselines:", "Recall@500 0.80 vs 0.65 (affinity x popularity); MMoE adds about 2 AUC points over logistic regression; the business score doubles expected margin vs pCTR-only."],
    ["Behaves as designed:", "BOPIS-only cuts candidates 470 to 157-179; 6 session clicks move the Continue carousel to 90-100% new category; no duplicates across carousels."],
    ["Honest limits:", "synthetic data; Top Picks barely moves for strong loyalists; pReturn is the weakest head (AUC 0.62)."],
  ], 0.6, 3.1, 12.1, 3.5, { fontSize: 16 });
  source(s, "Source: outputs/metrics/offline_eval_summary.json, model_comparison.json, flow_results.json");

  // ================================================================== SECTION 1
  section(1, "Problem and end-to-end flow", "Why homepage personalization is hard in an omnichannel business, and how one request flows through the system.");
  s = newSlide("The problem: one homepage, many competing goals", "Frame the business problem before the models. The same homepage must raise clicks and conversion, protect margin after returns, bring people back, and still respect what can actually be fulfilled.");
  card(s, 0.6, 1.4, 3.9, 2.4, "Objectives", "Raise CTR and conversion (CVR), maximise return-adjusted margin, improve 7-day retention.");
  card(s, 4.7, 1.4, 3.9, 2.4, "Signals to fuse", "Long-term affinity (who the shopper is) and real-time session intent (what they want now).");
  card(s, 8.8, 1.4, 3.9, 2.4, "Hard constraints", "Online stock, store stock for pickup (BOPIS), shipping region, no re-selling what was just bought.");
  card(s, 0.6, 4.0, 3.9, 2.5, "Experience risks", "Filter bubble (one category fills the page), duplicates across carousels, new SKUs never shown.");
  card(s, 4.7, 4.0, 3.9, 2.5, "Cold start", "New shoppers have no history; new arrivals have no interactions. Both need content-based retrieval and exploration.");
  card(s, 8.8, 4.0, 3.9, 2.5, "Latency", "A homepage request must finish well inside a 50 ms inference budget, including GPU stages and re-ranking.");

  s = newSlide("High-level end-to-end flow", "Walk left to right. Each box is a stage with one responsibility. The funnel narrows from the whole 5,000-item catalog to 500 candidates to about 460 eligible to 40 displayed items.");
  const stages = [
    ["1", "Encode user", "Encode long-term affinity, context and the last 10 clicks into one vector", "In: user, session, context  >  Out: 128-d user vector"],
    ["2", "Retrieve", "GPU nearest-neighbour search over item embeddings; add cold-start probe", "5,000 items  >  about 500 candidates"],
    ["3", "Apply rules", "Online stock, store stock (BOPIS), geo-fence, recent durable purchases", "About 500  >  about 460 (157-179 for BOPIS-only)"],
    ["4", "Score", "MMoE predicts pCTR, pATC, pCVR, pReturn, pRetention per candidate", "One batched GPU forward pass"],
    ["5", "Assemble", "Business score, MMR diversity, Thompson exploration, dedup across carousels", "Out: 4 carousels x 10 = 40 items"],
  ];
  stages.forEach((st, i) => {
    const x = 0.6 + i * 2.5;
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w: 2.2, h: 2.0, fill: { color: i % 2 ? C.accent1 : C.text2 }, line: { color: C.background1, width: 0 }, rectRadius: 0.08, objectName: `Stage box ${st[0]}` });
    s.addText(st[0], { x: x + 0.15, y: 1.6, w: 0.5, h: 0.5, fontSize: 24, bold: true, color: C.accent2, margin: 0, isTextBox: true, fontFace: "Cambria", objectName: `Stage number ${st[0]}` });
    s.addText(st[1], { x: x + 0.15, y: 2.1, w: 1.95, h: 0.5, fontSize: 17, bold: true, color: C.background1, margin: 0, isTextBox: true, valign: "top", objectName: `Stage name ${st[0]}` });
    s.addText(st[2], { x: x + 0.15, y: 2.6, w: 1.95, h: 0.85, fontSize: 12, color: C.background2, margin: 0, isTextBox: true, valign: "top", objectName: `Stage desc ${st[0]}` });
    s.addText(st[3], { x, y: 3.65, w: 2.2, h: 0.8, fontSize: 12, bold: true, color: C.text2, margin: 0, isTextBox: true, valign: "top", objectName: `Stage io ${st[0]}` });
    if (i < 4) s.addShape(pres.ShapeType.rightArrow, { x: x + 2.22, y: 2.3, w: 0.26, h: 0.4, fill: { color: C.accent2 }, line: { color: C.accent2, width: 0 }, objectName: "Flow arrow" });
  });
  card(s, 0.6, 4.7, 5.9, 1.85, "Inputs per request", "user_id or persona, store_id, BOPIS flag, live session items, context (device, time of day, channel) and objective sliders (CTR, CVR x margin, return penalty, MMR lambda, exploration).", { size: 13 });
  card(s, 6.8, 4.7, 5.9, 1.85, "Outputs per request", "Four carousels with fulfilment badges, per-item MMoE probabilities, candidate funnel counts, per-stage latencies and the MMoE expert gates used for explainability.", { size: 13 });

  s = newSlide("Request lifecycle and latency budget", "The pipeline spends most time in re-ranking (CUDA-graph MMR) and MMoE scoring. Retrieval and rules are about 2 ms together. Median 17.8 ms, p99 25.8 ms over 500 requests.");
  const lat = D.latency;
  const stg = ["user_encoding", "retrieval", "business_rules", "mmoe_scoring", "rerank_assembly", "response_build"];
  const stgLab = ["User encoding", "Retrieval", "Business rules", "MMoE scoring", "Re-rank + assembly", "Response build"];
  s.addChart(pres.charts.BAR, [{ name: "p50 (ms)", labels: stgLab, values: stg.map((k) => +lat[k].p50.toFixed(2)) }, { name: "p99 (ms)", labels: stgLab, values: stg.map((k) => +lat[k].p99.toFixed(2)) }],
    { x: 0.6, y: 1.35, w: 7.4, h: 5.2, barDir: "bar", barGrouping: "clustered", chartColors: [H.teal, H.amber], showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisMaxVal: 14, catAxisOrientation: "maxMin", ...chartBase("Stage latency over 500 requests (ms)") });
  stat(s, 8.4, 1.4, 2.0, `${lat.total.p50.toFixed(1)}`, "ms total p50");
  stat(s, 10.6, 1.4, 2.1, `${lat.total.p99.toFixed(1)}`, "ms total p99", { color: C.accent3 });
  text(s, [
    ["Budget:", "50 ms; 100% of the 500 benchmark requests were under it."],
    ["Sync-free MMR:", "the greedy MMR loop is captured as a CUDA graph (output identical to the eager version, tested); total latency was about 46 ms before the optimisation."],
    ["Live check:", "in the E2E run the pipeline measured p50/p95/p99 of 9.5 / 13.2 / 16.1 ms with a 12.8 ms HTTP round trip. Timings vary with GPU load."],
  ], 8.4, 3.1, 4.3, 3.5, { fontSize: 14 });
  source(s, "Source: outputs/metrics/latency_benchmarks.json, e2e_verification.json");

  s = newSlide("Documentation at a glance: what lives where", "High-level documentation of the repository. Everything the pipeline produces is written to a single outputs folder so results are reproducible and reviewable.");
  const comps = [
    ["Data", "src/data", "Synthetic generator for users, SKUs, stores, sessions and funnel events; feature store and DataLoaders with LogQ."],
    ["Models", "src/models", "Two-Tower retrieval and MMoE multi-task ranker, each with its trainer."],
    ["Retrieval", "src/retrieval", "ItemIndex: GPU FAISS if available, otherwise exact GPU top-k; persisted index."],
    ["Ranking", "src/ranking", "Hard omnichannel rules, business score, MMR, Thompson Sampling, carousel assembly."],
    ["Engine and flows", "src/engine.py, flows.py", "One inference engine shared by API, UI and evaluation; four traced flows."],
    ["Evaluation", "src/evaluation", "Metrics (JSON/CSV) and 300 DPI plots and feature visualizations."],
    ["API", "src/api/app.py", "Flask REST API with Swagger at /apidocs and JSONL telemetry."],
    ["UI and tests", "ui/, tests/, scripts/", "5-tab Streamlit workbench, 39 pytest tests, pipeline and E2E verification scripts."],
  ];
  comps.forEach((c, i) => {
    const x = 0.6 + (i % 4) * 3.05, y = 1.4 + Math.floor(i / 4) * 2.65;
    card(s, x, y, 2.9, 2.5, c[0], [{ text: c[1], options: { fontSize: 11, color: C.accent1, bold: true, breakLine: true } }, { text: c[2], options: { fontSize: 12 } }], { headSize: 15 });
  });

  s = newSlide("How to run it and what gets produced", "Quickstart and artifact map. make pipeline trains and evaluates everything in about three minutes on an RTX 3090.");
  const mk = [["make setup", "install requirements and Playwright browser"], ["make pipeline", "data > train > index > evaluate > flows > plots"], ["make flows", "run the 4 flows x 2 examples with stage traces"], ["make api", "Flask on :5055, Swagger at /apidocs"], ["make ui", "Streamlit workbench on :8511"], ["make test", "39 pytest tests (unit, rules, flows, API)"], ["make verify", "live API checks, latency, Playwright screenshots"]];
  table(s, [[hdr("Command"), hdr("What it does")], ...mk.map((r) => [cell(r[0], { bold: true, color: C.accent1 }), cell(r[1])])], 0.6, 1.4, 6.3, [1.9, 4.4], { name: "Commands table" });
  const outs = [["models/", "two_tower_best.pt, mmoe_best.pt, catalog_gpu.index, item_embeddings.npy, encoders.pkl"], ["metrics/", "offline_eval_summary.json, task_metrics.csv, *_history.csv, latency_benchmarks.json, flow_results.json, model_comparison.json"], ["plots/", "training curves, ROC/PR, MMR trade-off, latency, flow metrics, model comparison"], ["feature_visualizations/", "UMAP of items, cold vs warm alignment, intent drift, expert gates, feature distributions"], ["screenshots/", "Swagger, API response, 4 flow screenshots and 4 other Streamlit tabs"], ["logs/", "pipeline.log, training_audit.jsonl, eval_audit.jsonl, flask_api_telemetry.jsonl"]];
  table(s, [[hdr("outputs/ folder"), hdr("Contents")], ...outs.map((r) => [cell(r[0], { bold: true, color: C.accent1 }), cell(r[1], { fontSize: 11 })])], 7.2, 1.4, 5.5, [1.7, 3.8], { name: "Artifacts table" });
  source(s, "Source: Makefile, README.md, outputs/");

  // ================================================================== SECTION 2 models
  section(2, "Models", "Two learned models (Two-Tower and MMoE) plus a rule layer, a business scorer and a diversity re-ranker.");
  s = newSlide("Model inventory: what each component does", "Two components are learned with gradient descent; the rest are deterministic or sampled and tuned through configuration. This table is the map for the rest of the deck.");
  const inv = [
    ["Two-Tower retrieval", "Learned (InfoNCE + LogQ)", "User + session + context  >  128-d vector; item content  >  128-d vector", "Recall@K, cold-start Recall@K", "Recall@500 0.80"],
    ["Hard omnichannel rules", "Deterministic", "Candidates + store + BOPIS flag  >  eligible candidates", "Pass rate, funnel counts", "63-94% pass"],
    ["MMoE ranker", "Learned (multi-task BCE)", "User, item, cosine, 11 cross features  >  5 probabilities", "AUC, GAUC, log-loss per task", "AUC 0.62-0.84"],
    ["Business scorer", "Formula (tunable)", "5 probabilities + margin, price  >  one score", "Expected net margin", "$189 per slate"],
    ["MMR re-ranker", "Greedy algorithm", "Scores + item embeddings  >  diverse top-k", "Gini-Simpson diversity", "0.14 > 0.20"],
    ["Thompson Sampling", "Bayesian sampling", "pCTR prior of new arrivals  >  exploration bonus", "New arrivals shown", "9-16 per page"],
  ];
  table(s, [[hdr("Component"), hdr("Type"), hdr("Input  >  Output"), hdr("Judged by"), hdr("Headline")], ...inv.map((r, i) => r.map((c, j) => cell(c, { bold: j === 0, color: j === 0 ? C.text2 : C.text1, fill: i % 2 ? C.background2 : C.background1 })))], 0.6, 1.4, 12.1, [2.2, 2.1, 3.9, 2.2, 1.7], { name: "Model inventory", fontSize: 12 });
  para(s, "Learned models are trained on the synthetic click / cart / purchase / return logs; the other four components shape the final page without any training.", 0.6, 5.9, 12.1, 0.6, { fontSize: 14, color: C.accent4, italic: true });

  s = newSlide("Model 1: Two-Tower retrieval", "The user tower sees long-term affinity, context and a GRU plus self-attention encoding of the last 10 clicks. The item tower uses only content, so a SKU with zero interactions is retrievable from day one.");
  card(s, 0.6, 1.4, 5.9, 2.35, "User tower", "Long-term category and brand affinity + device, time, channel, store flag + GRU and multi-head self-attention over the last K = 10 session items. Output: L2-normalised 128-d vector.", { size: 14 });
  card(s, 0.6, 3.95, 5.9, 2.35, "Item tower", "Category, sub-category and brand embeddings + price, discount, margin, return risk + frozen 64-d multimodal embedding. No item-ID embedding. Output: 128-d vector.", { size: 14 });
  s.addShape(pres.ShapeType.rightArrow, { x: 6.6, y: 3.2, w: 0.5, h: 0.5, fill: { color: C.accent2 }, line: { color: C.accent2, width: 0 }, objectName: "Towers arrow" });
  card(s, 7.2, 1.4, 5.5, 2.35, "Training objective", "In-batch negative InfoNCE with LogQ correction: logits = (u . v) / tau - log Q(item). Popular items are down-weighted as negatives. AMP mixed precision on CUDA.", { size: 14 });
  card(s, 7.2, 3.95, 5.5, 2.35, "Results", `Best validation Recall@50 ${f3(D.tt.best_r50)} at epoch ${D.tt.best_epoch} of ${D.tt.epochs}. Test Recall@500 ${f2(R["recall@500"])}; cold-start Recall@500 ${f2(R["cold_start_recall@500"])}. Early stopping on validation recall.`, { size: 14 });

  s = newSlide("Model 2: MMoE multi-task ranker", "Six shared experts and five softmax gates, one per task. Gates let tasks share representation but weight experts differently, which is visible in the heatmap on the right.");
  const exp = ["Input features", "6 experts", "5 gates", "5 task towers"];
  exp.forEach((t, i) => {
    s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 1.4 + i * 0.95, w: 2.2, h: 0.75, fill: { color: i % 2 ? C.accent1 : C.text2 }, line: { color: C.background1, width: 0 }, rectRadius: 0.06, objectName: `MMoE block ${t}` });
    s.addText(t, { x: 0.6, y: 1.4 + i * 0.95, w: 2.2, h: 0.75, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `MMoE label ${t}` });
    if (i < 3) s.addShape(pres.ShapeType.downArrow, { x: 1.55, y: 2.17 + i * 0.95, w: 0.3, h: 0.18, fill: { color: C.accent2 }, line: { color: C.accent2, width: 0 }, objectName: "MMoE arrow" });
  });
  text(s, [
    ["Input (268-d):", "user vector, item vector, cosine, 11 cross features (session match, affinity, price fit, store stock)."],
    ["Experts:", "Linear > LayerNorm > SiLU > Dropout (0.3)."],
    ["Tasks:", "pCTR, pATC, pCVR, pRetention on all impressions (joint labels, ESMM-style); pReturn on purchases only."],
    ["Result:", `mean validation AUC ${f3(D.mm.best_auc)} (best epoch ${D.mm.best_epoch}); test AUC ${TASKS.map((t) => f2(S.task_auc[t])).join(" / ")}.`],
  ], 3.1, 1.4, 4.4, 5.0, { fontSize: 14 });
  image(s, FEAT("mmoe_expert_gate_heatmap.png"), 7.7, 1.4, 5.0, 4.6, "Heatmap of MMoE expert gate weights per task");
  para(s, "One expert carries about 44% of the pCTR gate weight in the sampled requests.", 7.7, 6.1, 5.0, 0.55, { fontSize: 12, color: C.accent4 });

  s = newSlide("Models 3-5: rules, business score and re-ranking", "These stages are not learned, but they decide what the shopper actually sees. The business score turns five probabilities into one number; MMR and Thompson Sampling fix the filter-bubble and cold-start problems.");
  card(s, 0.6, 1.4, 3.9, 5.1, "Hard rules", "Eligible if (in stock online AND ships to the store's region) OR in stock at the local store. BOPIS-only requires store stock. Durable items bought in the last 30 days, including live-session purchases, are suppressed.", { size: 14 });
  card(s, 4.7, 1.4, 3.9, 5.1, "Business score", [{ text: "Score = w_ctr x pCTR^a + w_cvr x pCVR^b x Margin + w_ret x pRetention - w_rtn x pReturn x ReturnCost x pCVR", options: { bold: true, color: C.accent1, breakLine: true } }, { text: " ", options: { breakLine: true } }, { text: "Margin and return cost scale with price relative to a reference price. Weights are sliders in the UI (defaults 1, 3, 0.3, 1.5).", options: {} }], { size: 14 });
  card(s, 8.8, 1.4, 3.9, 5.1, "MMR + Thompson + dedup", "MMR picks items maximising  lambda x relevance - (1 - lambda) x similarity to already chosen items (lambda 0.7). New arrivals get a Beta-sampled exploration bonus. A shared taken-mask guarantees no item appears in two carousels.", { size: 14 });

  s = newSlide("Training behaviour of both learned models", "Two-Tower validation loss bottoms out near epoch 11 while recall keeps its best at epoch 11; early stopping picks that checkpoint. MMoE is regularised (dropout 0.3, weight decay 0.01) because it overfits after epochs 4 to 6.");
  image(s, PLOT("two_tower_training_curves.png"), 0.6, 1.4, 6.0, 4.9, "Two-Tower training and validation curves");
  image(s, PLOT("mmoe_multitask_loss_and_auc.png"), 6.8, 1.4, 5.9, 4.9, "MMoE per-task loss and AUC curves");
  source(s, "Source: outputs/plots/two_tower_training_curves.png, mmoe_multitask_loss_and_auc.png; histories in outputs/metrics/*_history.csv");

  // ================================================================== SECTION 3 overall metrics
  section(3, "Overall metrics and model comparison", "Offline results on the held-out test split, and how each learned model compares with simple baselines.");
  s = newSlide("Overall scorecard", "The scorecard. Recall measures retrieval, AUC measures ranking, NDCG is low because many items are plausible per user, coverage and exposure Gini describe the whole catalog.");
  const cards = [[f3(R["recall@50"]), "Recall@50"], [f3(R["recall@200"]), "Recall@200"], [f3(R["recall@500"]), "Recall@500"], [f3(R["cold_start_recall@500"]), "Cold-start Recall@500"],
    [f3(S.task_auc.pCTR), "AUC pCTR"], [f3(S.task_auc.pCVR), "AUC pCVR"], [f3(S["ndcg@10"]), "NDCG@10 (by pCTR)"], [pc(HP.catalog_coverage), "Catalog coverage"]];
  cards.forEach((c, i) => stat(s, 0.6 + (i % 4) * 3.05, 1.4 + Math.floor(i / 4) * 1.65, 2.9, c[0], c[1], { fill: i < 4 ? C.background2 : C.background2, color: i < 4 ? C.accent1 : C.text2 }));
  text(s, [
    ["Test split:", `${R.n_test_positives.toLocaleString()} clicked impressions, of which ${R.n_cold_positives} target zero-interaction cold-start SKUs.`],
    ["Homepage (300 users):", `Top-Picks diversity ${f2(HP.gini_diversity)}, expected net margin@10 $${HP.net_margin_at_10 ? HP.net_margin_at_10.toFixed(0) : HP["net_margin@10"].toFixed(0)}, exposure Gini ${f2(HP.exposure_gini)}.`],
    ["NDCG@10:", `${f3(S["ndcg@10"])} ranking by pCTR, ${f3(S["ndcg@10_business_score"])} ranking by business score; one relevant item among 500 candidates.`],
  ], 0.6, 4.85, 12.1, 1.8, { fontSize: 15 });
  source(s, "Source: outputs/metrics/offline_eval_summary.json");

  s = newSlide("Retrieval metrics: warm vs cold-start", "Warm items are easier than cold items at small K, but at K = 500 cold-start Recall reaches 0.70 because the item tower uses content only. Random is 1%, 4%, 10% at K = 50, 200, 500.");
  const ks = ["50", "200", "500"];
  s.addChart(pres.charts.BAR, [
    { name: "Overall", labels: ks.map((k) => "Recall@" + k), values: ks.map((k) => +R["recall@" + k].toFixed(3)) },
    { name: "Warm items", labels: ks.map((k) => "Recall@" + k), values: ks.map((k) => +R["warm_recall@" + k].toFixed(3)) },
    { name: "Cold-start items", labels: ks.map((k) => "Recall@" + k), values: ks.map((k) => +R["cold_start_recall@" + k].toFixed(3)) },
    { name: "Random", labels: ks.map((k) => "Recall@" + k), values: ks.map((k) => +R["random_recall@" + k].toFixed(3)) }],
    { x: 0.6, y: 1.35, w: 8.0, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [H.teal, H.sage, H.amber, H.grey], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisMaxVal: 1, valAxisMinVal: 0, ...chartBase("Two-Tower retrieval recall on the test split") });
  text(s, [
    ["Strong at depth:", "80% of clicked items are inside the top 500."],
    ["Cold start works:", "69.6% of clicks on never-seen SKUs are recovered at K = 500, vs 0% for any popularity-based method."],
    ["Weak at shallow K:", "cold Recall@50 is only 0.08, so cold items rely on the cold-start probe and Thompson exploration."],
  ], 8.9, 1.5, 3.8, 5.0, { fontSize: 14 });
  source(s, "Source: outputs/metrics/offline_eval_summary.json");

  s = newSlide("Ranking metrics: five tasks from one MMoE", "Click-funnel tasks are well separated (AUC 0.80 to 0.84). Return and retention depend on weaker signals in the synthetic generator, so AUCs are lower. GAUC for pReturn is not defined because too few users have both classes.");
  s.addChart(pres.charts.BAR, [{ name: "AUC", labels: TASKS, values: TASKS.map((t) => +S.task_auc[t].toFixed(3)) }, { name: "GAUC", labels: TASKS, values: TASKS.map((t) => (S.gauc[t] == null ? 0 : +S.gauc[t].toFixed(3))) }],
    { x: 0.6, y: 1.35, w: 6.4, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [H.teal, H.amber], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisMinVal: 0.5, valAxisMaxVal: 0.9, ...chartBase("Test AUC and per-user GAUC (pReturn GAUC n/a)") });
  table(s, [[hdr("Task"), hdr("AUC", { align: "right" }), hdr("GAUC", { align: "right" }), hdr("Log-loss", { align: "right" }), hdr("Base rate", { align: "right" }), hdr("n", { align: "right" })],
    ...D.tasks.map((t, i) => [cell(t.task, { bold: true, fill: i % 2 ? C.background2 : C.background1 }), cell(f3(t.auc), { align: "right", fill: i % 2 ? C.background2 : C.background1 }), cell(t.gauc == null ? "n/a" : f3(t.gauc), { align: "right", fill: i % 2 ? C.background2 : C.background1 }), cell(f3(t.logloss), { align: "right", fill: i % 2 ? C.background2 : C.background1 }), cell(pc(t.base_rate), { align: "right", fill: i % 2 ? C.background2 : C.background1 }), cell(t.n.toLocaleString(), { align: "right", fill: i % 2 ? C.background2 : C.background1 })])],
    7.3, 1.5, 5.4, [1.25, 0.8, 0.8, 0.9, 0.9, 0.75], { name: "Task metrics" });
  para(s, "pReturn is trained and tested only on purchased rows (1,184 in test); it is the weakest head and should be treated as a coarse signal.", 7.3, 4.4, 5.4, 1.2, { fontSize: 14, color: C.accent4, italic: true });
  source(s, "Source: outputs/metrics/task_metrics.csv");

  s = newSlide("Model comparison 1: retrieval against baselines", "Four retrievers on the same test clicks. Popularity and affinity-times-popularity cannot retrieve cold items at all. Removing the session input from the Two-Tower costs 5 points of Recall@50 and 15 points at 500, which shows the session encoder matters.");
  const rn = Object.keys(CMP.retrieval);
  const rl = ["Popularity", "Affinity x popularity", "Two-Tower, no session", "Two-Tower (full)"];
  s.addChart(pres.charts.BAR, [
    { name: "Recall@50", labels: rl, values: rn.map((n) => +CMP.retrieval[n]["recall@50"].toFixed(3)) },
    { name: "Recall@500", labels: rl, values: rn.map((n) => +CMP.retrieval[n]["recall@500"].toFixed(3)) },
    { name: "Cold-start Recall@500", labels: rl, values: rn.map((n) => +CMP.retrieval[n]["cold_recall@500"].toFixed(3)) }],
    { x: 0.6, y: 1.35, w: 7.9, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [H.sage, H.teal, H.amber], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisMaxVal: 1, valAxisMinVal: 0, catAxisLabelFontSize: 10, ...chartBase("Retrieval recall by model") });
  text(s, [
    ["Full Two-Tower wins everywhere:", `Recall@50 ${f2(CMP.retrieval["Two-Tower (full)"]["recall@50"])} vs ${f2(CMP.retrieval["Long-term affinity x popularity"]["recall@50"])} for the best baseline, and ${f2(CMP.retrieval["Two-Tower (full)"]["recall@500"])} vs ${f2(CMP.retrieval["Long-term affinity x popularity"]["recall@500"])} at 500.`],
    ["Affinity baseline is strong:", "it uses the same long-term affinity features, so the shallow-K gap is small (0.01)."],
    ["Cold start:", "only the content-based towers retrieve new SKUs."],
  ], 8.8, 1.5, 3.9, 5.0, { fontSize: 14 });
  source(s, "Source: outputs/metrics/model_comparison.json (scripts/model_comparison.py)");

  s = newSlide("Model comparison 2: ranking and objective", "Left: MMoE against logistic regression on identical inputs, AUC per task. Right: what the business score and MMR change on the Top Picks carousel for 150 users.");
  const lr = CMP.ranking_auc["Logistic regression"], mm = CMP.ranking_auc.MMoE;
  s.addChart(pres.charts.BAR, [{ name: "Logistic regression", labels: TASKS, values: TASKS.map((t) => +lr[t].toFixed(3)) }, { name: "MMoE", labels: TASKS, values: TASKS.map((t) => +mm[t].toFixed(3)) }],
    { x: 0.6, y: 1.35, w: 6.1, h: 4.1, barDir: "col", barGrouping: "clustered", chartColors: [H.grey, H.teal], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisMinVal: 0.5, valAxisMaxVal: 0.9, ...chartBase("AUC per task") });
  const on = Object.keys(CMP.objective);
  const ol = ["pCTR only", "Business score", "Business + MMR"];
  s.addChart(pres.charts.BAR, [{ name: "Net margin@10 ($)", labels: ol, values: on.map((n) => +CMP.objective[n]["net_margin@10"].toFixed(1)) }],
    { x: 6.9, y: 1.35, w: 3.0, h: 4.1, barDir: "col", chartColors: [H.teal], showValue: true, dataLabelFormatCode: "0", dataLabelPosition: "outEnd", showLegend: false, catAxisLabelFontSize: 10, ...chartBase("Net margin@10 ($)") });
  s.addChart(pres.charts.BAR, [{ name: "Diversity", labels: ol, values: on.map((n) => +CMP.objective[n].gini_diversity.toFixed(3)) }],
    { x: 9.9, y: 1.35, w: 2.8, h: 4.1, barDir: "col", chartColors: [H.amber], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: false, catAxisLabelFontSize: 10, ...chartBase("Diversity (Gini-Simpson)") });
  text(s, [
    ["MMoE vs logistic regression:", `+${(100 * (mm.pCTR - lr.pCTR)).toFixed(1)} / +${(100 * (mm.pATC - lr.pATC)).toFixed(1)} / +${(100 * (mm.pCVR - lr.pCVR)).toFixed(1)} AUC points on pCTR / pATC / pCVR; no gain on pRetention (0.651 vs 0.649).`],
    ["Business score:", `doubles expected margin ($${CMP.objective[on[0]]["net_margin@10"].toFixed(0)} to $${CMP.objective[on[1]]["net_margin@10"].toFixed(0)}) at the same relevance model; MMR then lifts diversity ${f2(CMP.objective[on[1]].gini_diversity)} to ${f2(CMP.objective[on[2]].gini_diversity)} for about 2% margin.`],
  ], 0.6, 5.55, 12.1, 1.2, { fontSize: 14, gap: 4 });

  s = newSlide("Trade-off: diversity versus margin across MMR lambda", "Lowering lambda trades expected margin for category diversity. Between lambda 1.0 and 0.6 diversity rises by 70% for a 3% margin cost; below 0.4 margin collapses. The default of 0.7 sits on the flat part of the curve.");
  image(s, PLOT("mmr_diversity_vs_margin_tradeoff.png"), 0.6, 1.4, 6.6, 5.2, "Pareto curve of diversity against net margin across MMR lambda");
  const sw = D.sweep;
  table(s, [[hdr("lambda", { align: "right" }), hdr("Diversity", { align: "right" }), hdr("Net margin@10", { align: "right" }), hdr("Unique items", { align: "right" })],
    ...sw.filter((r, i) => [0, 2, 3, 4, 5, 6, 7, 8].includes(i)).map((r, i) => [cell(r.mmr_lambda.toFixed(1), { align: "right", bold: r.mmr_lambda === 0.7, fill: i % 2 ? C.background2 : C.background1 }), cell(f2(r.gini_diversity), { align: "right", fill: i % 2 ? C.background2 : C.background1 }), cell("$" + r["net_margin@10"].toFixed(0), { align: "right", fill: i % 2 ? C.background2 : C.background1 }), cell(String(r.n_unique_items), { align: "right", fill: i % 2 ? C.background2 : C.background1 })])],
    7.5, 1.5, 5.2, [1.1, 1.3, 1.6, 1.2], { name: "MMR sweep table" });
  source(s, "Source: outputs/metrics/mmr_sweep.csv (150 users, Top Picks carousel)");

  s = newSlide("Latency, reliability and verification", "Beyond accuracy: the system was exercised end to end. All 17 live checks passed and the pipeline stayed under budget across personas.");
  stat(s, 0.6, 1.4, 2.9, `${D.e2e.passed}/${D.e2e.total}`, "live E2E checks passed");
  stat(s, 3.7, 1.4, 2.9, "39", "automated tests passed");
  stat(s, 6.8, 1.4, 2.9, `${D.e2e.lat.pipeline_ms.p99.toFixed(0)} ms`, "pipeline p99 in live API run", { color: C.accent3 });
  stat(s, 9.9, 1.4, 2.8, "0", "duplicate items across carousels");
  table(s, [[hdr("Stage"), hdr("p50 ms", { align: "right" }), hdr("p95 ms", { align: "right" }), hdr("p99 ms", { align: "right" })],
    ...[...stg, "total"].map((k, i) => [cell(k === "total" ? "Total" : stgLab[i], { bold: k === "total", fill: i % 2 ? C.background2 : C.background1 }), cell(lat[k].p50.toFixed(1), { align: "right", fill: i % 2 ? C.background2 : C.background1, bold: k === "total" }), cell(lat[k].p95.toFixed(1), { align: "right", fill: i % 2 ? C.background2 : C.background1, bold: k === "total" }), cell(lat[k].p99.toFixed(1), { align: "right", fill: i % 2 ? C.background2 : C.background1, bold: k === "total" })])],
    0.6, 3.15, 6.0, [2.7, 1.1, 1.1, 1.1], { name: "Latency table" });
  text(s, [
    ["Checks cover:", "health, personas, session events, recommend for 4 personas, 120 timed requests, metrics endpoint, Swagger, validation errors."],
    ["Tests cover:", "embedding normalisation, LogQ loss formula, MMoE gates, BOPIS stock, dedup, MMR equivalence, flows, all endpoints."],
    ["Real-time check:", "6 clicks in a new category moved 0% to 22% of the page and 0% to 90% of the Continue carousel."],
  ], 6.9, 3.15, 5.8, 3.4, { fontSize: 14 });
  source(s, "Source: outputs/metrics/latency_benchmarks.json, e2e_verification.json; pytest run");

  // ================================================================== SECTION 4 flow-level
  section(4, "Flow-level and stage-level metrics", "Four flows with two examples each, traced through every stage so each request reports its own metrics.");
  s = newSlide("Flow design: 4 flows x 2 examples", "Each flow isolates one behaviour. Examples differ in user, store or scripted session. Every request is traced so the same stage metrics exist for all of them. Results are seeded and reproducible.");
  const fx = [
    ["1. Long-term loyalist", "#3174 Grocery fan, store 13", "#8407 Pet Supplies fan, store 12", "Homepage load from history + recent session"],
    ["2. Real-time session shift", "#9645 Apparel > Electronics, store 15", "#5195 Appliances > Electronics, store 10", "4 clicks in favourite category, then 6 clicks in a new one"],
    ["3. Omnichannel BOPIS", "#65 at store 10", "#9385 at store 15", "Online + store vs BOPIS-only on the same session"],
    ["4. Cold-start visitor", "#1 anonymous, Toys clicks, store 4", "#4 anonymous, Sports clicks, store 13", "Empty first visit, then 4 clicks in one category"],
  ];
  table(s, [[hdr("Flow"), hdr("Example 1"), hdr("Example 2"), hdr("Steps")], ...fx.map((r, i) => r.map((c, j) => cell(c, { bold: j === 0, color: j === 0 ? C.text2 : C.text1, fill: i % 2 ? C.background2 : C.background1, fontSize: 13 })))], 0.6, 1.5, 12.1, [2.6, 3.0, 3.0, 3.5], { name: "Flow design table" });
  para(s, "Stage metrics collected for every step: retrieval (candidates, top-10 cosine, category mix), rules (pass rate, drops per rule), MMoE (mean probabilities), re-rank (diversity, new arrivals, margin, duplicates) and per-stage latency.", 0.6, 5.0, 12.1, 1.2, { fontSize: 15, color: C.accent4, italic: true });

  s = newSlide("Flow-level metrics", "Aggregated over each flow's steps. BOPIS has the lowest pass rate because store stock is a strict filter. Session shift has high margin because its examples include high-priced durable categories. Diversity is lowest for BOPIS and session shift.");
  const fl = D.flows.map((f) => f.aggregate);
  const mk2 = (name, key, col, fmt, o = {}) => s.addChart(pres.charts.BAR, [{ name, labels: FLOW_NAMES.map((n) => n.replace("Omnichannel ", "").replace("Real-time ", "").replace("Long-term ", "")), values: fl.map((a) => +a[key].toFixed(3)) }], { barDir: "col", chartColors: [col], showValue: true, dataLabelFormatCode: fmt, dataLabelPosition: "outEnd", showLegend: false, catAxisLabelFontSize: 10, ...chartBase(name), ...o });
  mk2("Rule pass rate", "pass_rate", H.teal, "0%", { x: 0.6, y: 1.35, w: 4.0, h: 2.6, valAxisMaxVal: 1.1, valAxisMinVal: 0 });
  mk2("Page diversity (Gini-Simpson)", "page_gini_simpson", H.amber, "0.00", { x: 4.65, y: 1.35, w: 4.0, h: 2.6, valAxisMaxVal: 0.5, valAxisMinVal: 0 });
  mk2("Mean pCTR of shown items", "mean_pCTR", H.sage, "0.00", { x: 8.7, y: 1.35, w: 4.0, h: 2.6, valAxisMaxVal: 0.9, valAxisMinVal: 0 });
  mk2("Expected page margin ($)", "expected_net_margin", H.coral, "0", { x: 0.6, y: 4.05, w: 4.0, h: 2.6, valAxisMinVal: 0 });
  mk2("Mean latency (ms)", "latency_ms", H.slate, "0.0", { x: 4.65, y: 4.05, w: 4.0, h: 2.6, valAxisMaxVal: 50, valAxisMinVal: 0 });
  mk2("New arrivals shown per page", "new_arrivals", H.teal, "0.0", { x: 8.7, y: 4.05, w: 4.0, h: 2.6, valAxisMinVal: 0, valAxisMaxVal: 16 });
  source(s, "Source: outputs/metrics/flow_results.json (aggregate per flow; 0 duplicates in every flow; latency includes first-step overhead)");

  s = newSlide("Stage-level metrics: candidate funnel per step", "Stage by stage: retrieval always returns about 500; rules remove 6-11% for online shoppers but 64-69% for BOPIS-only. Everything ends in 40 displayed items.");
  const st = D.steps;
  const labs = st.map((x) => `F${x.flow}-E${x.example.split(":")[0].slice(-1)}-S${x.step}`);
  s.addChart(pres.charts.BAR, [
    { name: "Retrieved", labels: labs, values: st.map((x) => x.retrieved) },
    { name: "After inventory", labels: labs, values: st.map((x) => x.after_inventory) },
    { name: "After all rules", labels: labs, values: st.map((x) => x.final) },
    { name: "Displayed", labels: labs, values: st.map(() => 40) }],
    { x: 0.6, y: 1.35, w: 12.1, h: 3.5, barDir: "col", barGrouping: "clustered", chartColors: [H.sage, H.teal, H.dark, H.amber], showValue: false, showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 550, catAxisLabelFontSize: 10, ...chartBase("Candidates at each stage (F = flow, E = example, S = step)") });
  text(s, [
    ["Retrieval:", "ANN top-500 plus a small cold-start probe and session items gives 500-503 unique candidates every time."],
    ["Rules:", "pass rate 89-94% for online fulfilment; BOPIS-only steps F3-E1-S2 and F3-E2-S2 keep 157 and 179 (31% and 36%)."],
    ["Display:", "assembly always fills 4 x 10 = 40 slots with 0 duplicates, even when the pool shrinks to 157."],
  ], 0.6, 5.0, 12.1, 1.7, { fontSize: 14, gap: 4 });
  source(s, "Source: outputs/metrics/flow_results.json (14 steps); full table in the appendix");

  s = newSlide("Models compared across flows (1/2): table", "For each model or component, the mean of its stage metric over a flow's steps. The Two-Tower is most confident for loyalists and BOPIS shoppers, MMoE probabilities are highest when the session matches long-term taste.");
  const byFlow = [1, 2, 3, 4].map((fi) => st.filter((x) => x.flow === fi));
  const row = (label, fn, fmt, bold) => [cell(label, { bold: true, color: C.text2, fill: C.background2 }), ...byFlow.map((g) => cell(fmt(mean(g.map(fn))), { align: "right" }))];
  table(s, [[hdr("Model / component  |  metric"), ...FLOW_NAMES.map((n) => hdr(n, { align: "right" }))],
    row("Two-Tower  |  top-10 cosine", (x) => x.cos10, f3),
    row("Two-Tower  |  top ANN category share", (x) => x.top_cat_share, pc),
    row("Rules  |  pass rate", (x) => x.pass_rate, pc),
    row("MMoE  |  mean pCTR", (x) => x.p.pCTR, f2),
    row("MMoE  |  mean pATC", (x) => x.p.pATC, f2),
    row("MMoE  |  mean pCVR", (x) => x.p.pCVR, f2),
    row("MMoE  |  mean pReturn", (x) => x.p.pReturn, f2),
    row("MMoE  |  mean pRetention", (x) => x.p.pRetention, f2),
    row("Re-ranker  |  page diversity", (x) => x.gini, f2),
    row("Re-ranker  |  new arrivals shown", (x) => x.new, (v) => v.toFixed(1)),
    row("Re-ranker  |  expected page margin ($)", (x) => x.margin, (v) => "$" + v.toFixed(0)),
  ], 0.6, 1.4, 12.1, [3.7, 2.1, 2.2, 2.1, 2.0], { name: "Cross-flow model table", fontSize: 12 });
  source(s, "Source: outputs/metrics/flow_results.json; MMoE values are means over all scored candidates in the step");

  s = newSlide("Models compared across flows (2/2): charts", "Left: MMoE mean probabilities per flow. Right: Two-Tower top-10 cosine per step. With no session evidence the cold-start visitors have negative cosine (low confidence); four clicks restore it. Shifting intent also lowers confidence briefly.");
  s.addChart(pres.charts.BAR, TASKS.map((t, i) => ({ name: t, labels: FLOW_NAMES.map((n) => n.replace("Omnichannel ", "").replace("Real-time ", "").replace("Long-term ", "")), values: byFlow.map((g) => +mean(g.map((x) => x.p[t])).toFixed(3)) })),
    { x: 0.6, y: 1.35, w: 6.0, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [H.teal, H.sage, H.amber, H.coral, H.slate], showValue: false, showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 0.8, catAxisLabelFontSize: 10, ...chartBase("MMoE mean probability by flow") });
  s.addChart(pres.charts.BAR, [{ name: "Top-10 cosine", labels: labs, values: st.map((x) => +x.cos10.toFixed(3)) }],
    { x: 6.8, y: 1.35, w: 5.9, h: 5.2, barDir: "col", chartColors: [H.teal], invertedColors: [H.coral], showValue: false, showLegend: false, valAxisMinVal: -0.2, valAxisMaxVal: 0.25, catAxisLabelFontSize: 9, catAxisLabelRotate: 270, ...chartBase("Two-Tower top-10 cosine per step") });
  source(s, "Source: outputs/metrics/flow_results.json");

  // ================================================================== SECTION 5 stories
  section(5, "Scenario stories (Streamlit)", "Four shoppers, told through the End-to-End Flows tab of the Streamlit workbench: every stage, every metric.");
  s = newSlide("Story map: four shoppers, one workbench", "Each story uses the End-to-End Flows tab. The top block shows overall metrics and the flow summary; each step expands into the four stage panels.");
  const stories = [
    ["1", "The loyalist", "Knows what they like. Does the page stay focused without becoming a one-category wall?", C.accent1],
    ["2", "The session shifter", "Browses Apparel, then clicks into Electronics. Does the page follow within one request?", C.text2],
    ["3", "The pickup shopper", "Wants it today at the local store. What do the hard rules do to the candidate pool?", C.accent1],
    ["4", "The newcomer", "No history at all. How does the page start broad and focus as clicks arrive?", C.text2],
  ];
  stories.forEach((r, i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.4 + Math.floor(i / 2) * 2.6;
    s.addShape(pres.ShapeType.roundRect, { x, y, w: 5.95, h: 2.4, fill: { color: r[3] }, line: { color: r[3], width: 0 }, rectRadius: 0.08, objectName: `Story card ${r[0]}` });
    s.addText(r[0], { x: x + 0.25, y: y + 0.15, w: 0.7, h: 0.8, fontSize: 40, bold: true, color: C.accent2, fontFace: "Cambria", margin: 0, isTextBox: true, objectName: `Story number ${r[0]}` });
    s.addText(r[1], { x: x + 1.0, y: y + 0.25, w: 4.7, h: 0.6, fontSize: 22, bold: true, color: C.background1, margin: 0, isTextBox: true, valign: "middle", objectName: `Story title ${r[0]}` });
    s.addText(r[2], { x: x + 0.25, y: y + 1.05, w: 5.45, h: 1.2, fontSize: 15, color: C.background2, margin: 0, isTextBox: true, valign: "top", objectName: `Story text ${r[0]}` });
  });

  const storyPair = (n, name, sumTitle, sumNotes, sumBullets, stepFile, stepTitle, stepNotes, stepBullets) => {
    let t = newSlide(`Story ${n}: ${sumTitle}`, sumNotes);
    const im = image(t, A(`f${n}_summary.png`), 4.7, 1.35, 8.0, 5.3, `Streamlit flow summary for ${name}`);
    text(t, sumBullets, 0.6, 1.4, 3.85, 5.2, { fontSize: 14, gap: 6 });
    t = newSlide(`Story ${n}: ${stepTitle}`, stepNotes);
    image(t, A(stepFile), 4.7, 1.3, 8.0, 5.4, `Streamlit stage panels for ${name}`);
    text(t, stepBullets, 0.6, 1.4, 3.85, 5.2, { fontSize: 14, gap: 6 });
  };
  storyPair(1, "the long-term loyalist", "the loyalist, flow summary",
    "Two loyal shoppers, one Grocery and one Pet Supplies. Flow level: 91% of candidates pass the rules, page diversity 0.33, about 12 new arrivals on the page.",
    [["Setup:", "users #3174 (Grocery fan, store 13) and #8407 (Pet Supplies fan, store 12), loaded from their real history and recent session."],
     ["Flow level:", "pass rate 91%, page diversity 0.33, mean pCTR 0.51, latency about 19 ms."],
     ["Difference:", "expected page margin differs widely ($37 vs $503) because the favourite categories sit at different price levels."],
     ["Top block:", "the overall metrics strip stays visible so each flow can be read against the system benchmarks."]],
    "f1_step1.png", "the loyalist, stage by stage",
    "Stage panels for example 1. Retrieval is concentrated, rules remove 7%, MMoE gives mean pCTR 0.44, and the re-ranker still spreads the page across categories.",
    [["1 Retrieval:", "ANN top category Grocery 81% (Pet Supplies 67% for example 2); top-10 cosine 0.06-0.07."],
     ["2 Rules:", "473 > 467 candidates (93% pass); 89% for example 2."],
     ["3 MMoE:", "mean pCTR 0.44-0.45, pRetention 0.57, pReturn 0.15-0.16."],
     ["4 Re-rank:", "diversity 0.32-0.35, 11-13 new arrivals, 0 duplicates."]]);
  storyPair(2, "the real-time session shifter", "the session shift, flow summary",
    "Both examples browse a favourite category and then click six times in Electronics. The flow table shows the before and after rows for each example.",
    [["Setup:", "#9645 Apparel > Electronics (store 15) and #5195 Appliances > Electronics (store 10)."],
     ["Table rows:", "step 1 favourite category, step 2 six clicks in Electronics."],
     ["Headline:", "Electronics share of the page 0% > 35% and 0% > 22%; of the Continue carousel 0% > 100% and 0% > 90%."],
     ["Cost:", "mean MMoE pCTR over candidates falls (0.70 > 0.40 and 0.75 > 0.42) as intent becomes uncertain."]],
    "f2_step2.png", "after the intent shift",
    "Step 2 of example 1. The ANN top category moves from Apparel 85% to Electronics 50%, page diversity jumps from 0 to 0.49 and the Continue carousel is entirely Electronics.",
    [["1 Retrieval:", "top category Apparel 85% > Electronics 50%; cosine 0.18 > 0.10 (new intent is less certain)."],
     ["2 Rules:", "pass rate unchanged at 94%."],
     ["3 MMoE:", "mean pCTR 0.70 > 0.40; pReturn 0.20."],
     ["4 Re-rank:", "diversity 0.00 > 0.49; example 2 retrieval stays 73% Appliances, so its page share is 22%."]]);
  storyPair(3, "the omnichannel BOPIS shopper", "the pickup shopper, flow summary",
    "BOPIS flow: the same session is served twice, first online plus store fulfilment, then BOPIS only. The pass rate falls from 91-94% to 31-36%.",
    [["Setup:", "#65 at store 10 and #9385 at store 15, same session in both steps."],
     ["Flow level:", "pass rate 63% averaged over both steps; diversity 0.14; mean pCTR 0.64."],
     ["Effect:", "candidates 470 > 157 and 458 > 179 when pickup-only is switched on."],
     ["Margin:", "expected page margin $656 > $538 and $363 > $273 (-18% and -25%)."]],
    "f3_step2.png", "BOPIS-only, stage by stage",
    "Step 2 of example 1. 344 candidates are dropped by the inventory rule; all 40 displayed items are pickable at the store; relevance stays high.",
    [["1 Retrieval:", "unchanged: 501 candidates, Pet Supplies 91% of the ANN list."],
     ["2 Rules:", "pass rate 94% > 31%; 344 dropped by inventory, 0 by geo or purchase rules."],
     ["3 MMoE:", "probabilities barely change (pCTR 0.68 > 0.69): the filter, not the model, reshapes the page."],
     ["4 Re-rank:", "every displayed item is in store stock; one category only (diversity 0.00) in this example."]]);
  storyPair(4, "the cold-start visitor", "the newcomer, flow summary",
    "Two anonymous visitors. The first request has no history or session; four clicks follow. Retrieval confidence is negative on first visit and positive after clicks.",
    [["Setup:", "visitors #1 (store 4, Toys clicks) and #4 (store 13, Sports clicks), neutral context."],
     ["First visit:", "top-10 cosine -0.15 and -0.13; diversity 0.56 and 0.39; 11 and 16 new arrivals."],
     ["After 4 clicks:", "cosine +0.14 and +0.06; diversity 0.22 and 0.19; ANN top category Toys 78% and Sports 79%."],
     ["Flow level:", "diversity 0.34, pass rate 92%, latency about 18 ms."]],
    "f4_step2.png", "after four clicks, stage by stage",
    "Step 2 of example 1: four Toys clicks. Retrieval confidence turns positive, the ANN list focuses on Toys, diversity falls to 0.22 while new arrivals stay visible.",
    [["1 Retrieval:", "cosine -0.15 > 0.14; ANN top category Appliances 55% > Toys 78%."],
     ["2 Rules:", "pass rate 91% > 90%."],
     ["3 MMoE:", "mean pCTR 0.38 > 0.34, pRetention 0.40 > 0.47."],
     ["4 Re-rank:", "diversity 0.56 > 0.22; 12 new arrivals still shown through Thompson Sampling."]]);

  s = newSlide("Workbench tour: Live Simulator and explainability", "The first tab lets a viewer click products and watch carousels adapt. The third tab explains one request: funnel, stage latency, per-item task probabilities and expert gates.");
  const t1 = await (async () => { const f = SHOT("streamlit_tab1_simulator.png"); return f; })();
  image(s, t1, 0.6, 1.35, 6.0, 5.3, "Streamlit Live Simulator tab");
  image(s, SHOT("streamlit_tab3_explainability.png"), 6.8, 1.35, 5.9, 5.3, "Streamlit funnel and MMoE explainability tab");
  para(s, "Left: Live Simulator (persona, store, BOPIS, objective sliders, click to extend the session).  Right: Funnel and MMoE inspector.", 0.6, 6.68, 12.1, 0.3, { fontSize: 11, color: C.accent4 });

  s = newSlide("Workbench tour: Cold-Start Lab, Gallery, API", "The cold-start lab compares pure relevance with MMR and shows Thompson Sampling at three exploration levels. The gallery shows every saved plot; the API is documented in Swagger.");
  image(s, SHOT("streamlit_tab4_coldstart_lab.png"), 0.6, 1.35, 4.0, 5.2, "Streamlit cold-start and filter-bubble lab");
  image(s, SHOT("streamlit_tab5_metrics_gallery.png"), 4.7, 1.35, 4.0, 5.2, "Streamlit evaluation gallery");
  image(s, SHOT("swagger_ui.png"), 8.8, 1.35, 3.9, 5.2, "Swagger UI of the Flask API");
  para(s, "Left to right: Cold-Start and Filter-Bubble Lab, Evaluation Gallery, Swagger UI at /apidocs.", 0.6, 6.68, 12.1, 0.3, { fontSize: 11, color: C.accent4 });

  // ================================================================== SECTION 6 findings
  section(6, "Findings and next steps", "What the evidence supports, where the system is weak, and what to do next.");
  s = newSlide("Key findings", "The evidence-based summary. Keep the limits next to the wins.");
  card(s, 0.6, 1.4, 5.95, 2.6, "What works", "Retrieval beats popularity and affinity baselines and handles cold-start SKUs. MMoE beats logistic regression by about 2 AUC points on the click funnel. Hard rules are exact: 100% of BOPIS items are in store stock. Latency p99 is 16-26 ms.", { size: 14 });
  card(s, 6.75, 1.4, 5.95, 2.6, "What the business score buys", "Expected margin per Top Picks slate roughly doubles ($92 to $189-192) versus ranking on pCTR alone; MMR then buys diversity for about a 2% margin cost at lambda 0.7.", { size: 14 });
  card(s, 0.6, 4.2, 5.95, 2.4, "Limits", "Synthetic data: absolute numbers do not transfer. pReturn AUC 0.62 and NDCG@10 0.013 are modest. Cold-start Recall@50 is 0.08.", { size: 14 });
  card(s, 6.75, 4.2, 5.95, 2.4, "Behaviour to watch", "Strong loyalists keep Top Picks on long-term taste (6 clicks moved the Continue carousel 0% > 90% but Top Picks 0% > 0%). First-visit retrieval confidence is negative.", { size: 14 });

  s = newSlide("Recommended next steps", "Suggested follow-ups, ordered by expected value. None of them has been tried yet.");
  text(s, [
    ["1. Validate on real logs.", "Replay historical sessions; compare CTR, CVR and return-adjusted margin against the current homepage before any online test."],
    ["2. Strengthen session influence.", "Give the MMoE explicit session-intent features or a recency-weighted intent score so Top Picks reacts to strong shifts; measure the margin cost."],
    ["3. Improve cold-start confidence.", "Add context and store-level priors to the user tower for first-visit shoppers; tune Thompson prior strength on real new-arrival CTRs."],
    ["4. Improve pReturn.", "Add return reasons, size/fit signals and a larger purchase sample; calibrate before using it in the score."],
    ["5. Productionise retrieval.", "Run faiss-gpu on Linux, add an IVF index for larger catalogs, and add online monitoring of coverage, diversity and stock-out rate."],
  ], 0.6, 1.45, 12.1, 5.1, { fontSize: 16, gap: 12 });

  // ================================================================== APPENDIX
  section("A", "Appendix", "Formulas, configuration, feature visualizations, full stage tables, tests, API, data and repository map.");
  s = newSlide("A1. Mathematical formulations", "Reference formulas for the loss, the business score and the diversity re-ranker.");
  const fm = [
    ["Two-Tower logits", "logits_ij = (u_i . v_j) / tau - log Q(j)", "tau = 0.07; Q(j) = smoothed training click frequency of item j; duplicate in-batch positives masked."],
    ["Loss", "L = CE(logits, diag)", "Cross-entropy of each user against its positive item among in-batch items."],
    ["MMoE", "y_t = tower_t( sum_e softmax(W_t x)_e . expert_e(x) )", "6 experts, 5 tasks. Loss = sum_t w_t BCE_t, with pReturn masked to purchases."],
    ["Business score", "S = w_ctr pCTR^a + w_cvr pCVR^b Margin + w_ret pRet - w_rtn pReturn ReturnCost pCVR", "Margin and ReturnCost scale with price / reference price (capped at 6x); return cost scale 0.5."],
    ["MMR", "argmax_i  lambda rel(i) - (1 - lambda) max_{j in S} sim(i, j)", "rel is min-max normalised; sim is cosine of item embeddings; lambda = 0.7."],
    ["Thompson Sampling", "theta ~ Beta(1 + k p, 1 + k (1 - p))", "k = 4 + 196 (1 - exploration); bonus = exploration x (theta - p)."],
    ["Gini-Simpson", "1 - sum_c p_c^2", "Probability that two items drawn from a list have different categories."],
    ["Expected net margin", "sum_i pCVR_i x margin_i x price_i x (1 - pReturn_i)", "Model-based expected profit of a slate."],
  ];
  table(s, [[hdr("Item"), hdr("Formula"), hdr("Notes")], ...fm.map((r, i) => r.map((c, j) => cell(c, { bold: j === 0, color: j === 0 ? C.text2 : C.text1, fill: i % 2 ? C.background2 : C.background1, fontSize: 11 })))], 0.6, 1.35, 12.1, [2.0, 5.3, 4.8], { name: "Formulas" });

  s = newSlide("A2. Configuration and hyperparameters", "Defaults from configs/config.yaml. All business weights are adjustable at run time through the API or the Streamlit sliders.");
  const cf = [["Data", "10,000 users | 5,000 SKUs | 12 categories | 50 brands | 25 stores | 150,000 events | 15% cold-start SKUs | 64-d multimodal"],
    ["Two-Tower", "emb 128 | hidden 256 | 4 heads | tau 0.07 | batch 512 | lr 0.002 | up to 30 epochs, patience 4 | AMP"],
    ["MMoE", "6 experts x 128 | 5 gates | tower 64 | dropout 0.3 | lr 0.0005 | weight decay 0.01 | batch 2048 | 10 epochs"],
    ["Retrieval", "Top-500 ANN + 60-item cold-start probe | backend: faiss-gpu if available else exact torch-cuda | CPU FAISS persisted"],
    ["Business", "w_ctr 1.0 | w_cvr 3.0 | w_ret 0.3 | w_rtn 1.5 | alpha = beta = 1 | MMR lambda 0.7 | carousel size 10 | suppress 30 days"],
    ["Carousels", "Continue Where You Left Off | Top Picks For You | Available Today at Your Store (BOPIS) | New Arrivals and Trending"],
    ["Serving", "API port 5055 | UI port 8511 | latency budget 50 ms | JSONL telemetry per request"]];
  table(s, [[hdr("Area"), hdr("Settings")], ...cf.map((r, i) => r.map((c, j) => cell(c, { bold: j === 0, color: j === 0 ? C.text2 : C.text1, fill: i % 2 ? C.background2 : C.background1, fontSize: 13 })))], 0.6, 1.45, 12.1, [1.9, 10.2], { name: "Config table" });

  s = newSlide("A3. Embedding and cold-start visualizations", "UMAP of item embeddings shows category clusters; cold-start items (stars) land inside the clusters of their warm neighbours: 100% of cold items have a same-category majority among their 10 nearest warm items.");
  image(s, FEAT("item_embedding_umap_categories.png"), 0.6, 1.35, 6.0, 5.2, "UMAP of item embeddings by category");
  image(s, FEAT("cold_vs_warm_item_alignment.png"), 6.8, 1.35, 5.9, 5.2, "Cold-start vs warm item alignment");

  s = newSlide("A4. Session drift and feature distributions", "Left: a user embedding moves from the favourite category to the new one as clicks arrive; across 200 users the share of the new category in the top 30 rose from 3.5% to 55%. Right: feature and funnel distributions of the synthetic data.");
  image(s, FEAT("user_session_intent_drift.png"), 0.6, 1.35, 6.0, 5.2, "User embedding drift as session clicks change category");
  image(s, FEAT("omnichannel_feature_distributions.png"), 6.8, 1.35, 5.9, 5.2, "Omnichannel feature distributions");

  s = newSlide("A5. Evaluation plots: ROC / PR and latency", "ROC and precision-recall curves for all five MMoE tasks, and the stage latency distribution over 500 requests.");
  image(s, PLOT("mmoe_roc_pr_curves.png"), 0.6, 1.35, 6.0, 5.2, "ROC and PR curves for five tasks");
  image(s, PLOT("inference_latency_breakdown.png"), 6.8, 1.35, 5.9, 5.2, "Inference latency breakdown");

  s = newSlide("A6. Model comparison and flow plots", "The generated comparison plot (retrieval, ranking, objective) and the flow metrics plot used in this deck.");
  image(s, PLOT("model_comparison.png"), 0.6, 1.35, 12.1, 2.5, "Model comparison plot");
  image(s, PLOT("end_to_end_flow_metrics.png"), 2.2, 3.95, 8.9, 2.7, "End-to-end flow metrics plot");

  const stepRows = (fn) => st.map((x, i) => fn(x, i));
  const lab = (x) => `F${x.flow} E${x.example.split(":")[0].slice(-1)} S${x.step}`;
  s = newSlide("A7. Stage-level table (1/2): funnel and retrieval", "All 14 flow steps. Funnel counts, pass rate, retrieval confidence and the dominant ANN category.");
  table(s, [[hdr("Step", { fontSize: 11 }), hdr("Scenario", { fontSize: 11 }), hdr("Retr.", { align: "right", fontSize: 11 }), hdr("Inv.", { align: "right", fontSize: 11 }), hdr("Final", { align: "right", fontSize: 11 }), hdr("Pass", { align: "right", fontSize: 11 }), hdr("Cos10", { align: "right", fontSize: 11 }), hdr("Top ANN category", { fontSize: 11 })],
    ...stepRows((x, i) => { const fl_ = i % 2 ? C.background2 : C.background1; return [cell(lab(x), { fontSize: 11, bold: true, fill: fl_ }), cell(x.label.length > 38 ? x.label.slice(0, 36) + ".." : x.label, { fontSize: 11, fill: fl_ }), cell(x.retrieved, { fontSize: 11, align: "right", fill: fl_ }), cell(x.after_inventory, { fontSize: 11, align: "right", fill: fl_ }), cell(x.final, { fontSize: 11, align: "right", fill: fl_ }), cell(pc(x.pass_rate), { fontSize: 11, align: "right", fill: fl_ }), cell(f3(x.cos10), { fontSize: 11, align: "right", fill: fl_ }), cell(`${x.top_cat} ${pc(x.top_cat_share)}`, { fontSize: 11, fill: fl_ })]; })],
    0.6, 1.3, 12.1, [1.1, 4.3, 0.8, 0.8, 0.8, 0.8, 0.9, 2.6], { name: "Stage table 1", rowH: 0.31 });

  s = newSlide("A8. Stage-level table (2/2): scoring and assembly", "MMoE mean probabilities and re-ranking outcomes for the same 14 steps.");
  table(s, [[hdr("Step", { fontSize: 11 }), hdr("pCTR", { align: "right", fontSize: 11 }), hdr("pATC", { align: "right", fontSize: 11 }), hdr("pCVR", { align: "right", fontSize: 11 }), hdr("pRet.", { align: "right", fontSize: 11 }), hdr("pRetn.", { align: "right", fontSize: 11 }), hdr("Divers.", { align: "right", fontSize: 11 }), hdr("New", { align: "right", fontSize: 11 }), hdr("Margin $", { align: "right", fontSize: 11 }), hdr("Latency ms", { align: "right", fontSize: 11 })],
    ...stepRows((x, i) => { const fl_ = i % 2 ? C.background2 : C.background1; const c = (v, o = {}) => cell(v, { fontSize: 11, align: "right", fill: fl_, ...o }); return [cell(lab(x), { fontSize: 11, bold: true, fill: fl_ }), c(f2(x.p.pCTR)), c(f2(x.p.pATC)), c(f2(x.p.pCVR)), c(f2(x.p.pReturn)), c(f2(x.p.pRetention)), c(f2(x.gini)), c(x.new), c(x.margin.toFixed(0)), c(x.lat.toFixed(1))]; })],
    0.6, 1.3, 12.1, [1.4, 1.0, 1.0, 1.0, 1.0, 1.1, 1.1, 0.9, 1.5, 2.1], { name: "Stage table 2", rowH: 0.31 });

  s = newSlide("A9. Testing, verification and telemetry", "Quality evidence: automated tests, live checks and request telemetry.");
  card(s, 0.6, 1.4, 3.9, 5.1, "39 automated tests", "Two-Tower shapes, L2 norm and empty-session safety; LogQ loss against the formula; MMoE gates sum to 1; BOPIS stock; dedup; durable suppression; MMR graph vs eager; Thompson variance; artifact generation; flows; all API endpoints.", { size: 14 });
  card(s, 4.7, 1.4, 3.9, 5.1, "17 live E2E checks", "Flask and Streamlit launched as processes; all personas; 120 timed requests; real-time click flow; /metrics; Swagger; validation errors; Streamlit without exceptions; 10 screenshots captured with headless Playwright.", { size: 14 });
  card(s, 8.8, 1.4, 3.9, 5.1, "Telemetry and logs", "Every API request is appended to flask_api_telemetry.jsonl (method, path, status, latency, pipeline ms, funnel). Training and evaluation write training_audit.jsonl and eval_audit.jsonl; pipeline.log holds the stage log.", { size: 14 });

  s = newSlide("A10. API reference", "Five endpoints plus session reset. Swagger UI documents request and response shapes.");
  const api = [["GET", "/health", "GPU status, model paths, index size and backend, uptime"], ["GET", "/api/v1/users/presets", "four personas with starting sessions"], ["POST", "/api/v1/session/event", "ingest click, cart or purchase into a live session"], ["DELETE", "/api/v1/session/{id}", "reset a live session"], ["POST", "/api/v1/homepage/recommend", "full pipeline: carousels, badges, probabilities, funnel, latencies, expert gates"], ["GET", "/api/v1/metrics", "saved offline metrics from outputs/metrics"]];
  table(s, [[hdr("Method"), hdr("Path"), hdr("Purpose")], ...api.map((r, i) => r.map((c, j) => cell(c, { bold: j < 2, color: j === 0 ? C.accent1 : C.text1, fill: i % 2 ? C.background2 : C.background1, fontSize: 13 })))], 0.6, 1.45, 12.1, [1.3, 4.2, 6.6], { name: "API table" });
  para(s, "Example body for recommend: {\"preset_id\": \"bopis\", \"objective\": {\"mmr_lambda\": 0.6, \"explore\": 0.8}}", 0.6, 5.0, 12.1, 0.5, { fontSize: 14, color: C.accent4, italic: true });

  s = newSlide("A11. Synthetic data design and caveats", "How the data was generated and what that means for interpreting results.");
  text(s, [
    ["Users:", "4 segments (power shopper, bargain hunter, omnichannel BOPIS, new cold-start), long-term category and brand affinity, price tier, online-vs-store ratio, preferred store, return rate."],
    ["Items:", "category, brand, price, discount, margin, return risk, multimodal embedding, warehouse stock, per-store stock, shipping regions; 15% are new arrivals with zero training interactions."],
    ["Events:", "impressions with click > add-to-cart > purchase > return and a 7-day repeat label; sessions include real-time intent shifts. Time-ordered train/validation/test split; cold SKUs appear only in validation and test."],
    ["Labels:", "drawn from a latent preference model (affinity, session-intent match, price fit, discount sensitivity), so the signal the models learn is the signal that was planted."],
    ["Caveat:", "absolute metrics, especially the strength of session effects and loyalist behaviour, are properties of the generator and say nothing about production traffic."],
  ], 0.6, 1.45, 12.1, 5.1, { fontSize: 15, gap: 10 });

  s = newSlide("A12. Repository and artifact map", "Where to find each result referenced in this deck.");
  const rm = [["Overall metrics", "outputs/metrics/offline_eval_summary.json, task_metrics.csv"], ["Model comparison", "outputs/metrics/model_comparison.json; outputs/plots/model_comparison.png; scripts/model_comparison.py"], ["Flow and stage metrics", "outputs/metrics/flow_results.json; src/flows.py; outputs/plots/end_to_end_flow_metrics.png"], ["Latency", "outputs/metrics/latency_benchmarks.json, latency_raw.csv"], ["Screenshots", "outputs/screenshots/ (10 files); story images in presentation/assets/"], ["Models and index", "outputs/models/two_tower_best.pt, mmoe_best.pt, catalog_gpu.index"], ["Deck sources", "presentation/build_deck.js, deck_data.json, capture_story_assets.py"]];
  table(s, [[hdr("Topic"), hdr("Location")], ...rm.map((r, i) => r.map((c, j) => cell(c, { bold: j === 0, color: j === 0 ? C.text2 : C.text1, fill: i % 2 ? C.background2 : C.background1, fontSize: 13 })))], 0.6, 1.45, 12.1, [2.9, 9.2], { name: "Artifact map" });

  // ================================================================== GLOSSARY
  section("G", "Glossary and abbreviations", "Domain, ML and metric terms used in this deck, with plain-language meanings and what they mean in this project.");
  const abbr = [["AMP", "Automatic Mixed Precision"], ["ANN", "Approximate Nearest Neighbour"], ["API", "Application Programming Interface"], ["ATC", "Add To Cart"], ["AUC", "Area Under the ROC Curve"], ["BCE", "Binary Cross-Entropy"], ["BOPIS", "Buy Online, Pick up In Store"], ["CTR", "Click-Through Rate"], ["CUDA", "NVIDIA GPU compute platform"], ["CVR", "Conversion Rate"], ["E2E", "End-to-End"], ["ESMM", "Entire Space Multi-task Model"], ["FAISS", "Facebook AI Similarity Search"], ["GAUC", "Group (per-user) AUC"], ["GRU", "Gated Recurrent Unit"], ["JSONL", "JSON Lines (one JSON per line)"], ["MMoE", "Multi-gate Mixture-of-Experts"], ["MMR", "Maximal Marginal Relevance"], ["NDCG", "Normalised Discounted Cumulative Gain"], ["OpenAPI", "Standard REST API description (Swagger)"], ["REST", "Representational State Transfer"], ["SKU", "Stock Keeping Unit"], ["UMAP", "Uniform Manifold Approximation and Projection"], ["UI", "User Interface"], ["VRAM", "GPU video memory"]];
  s = newSlide("Abbreviations");
  const cols = 3, per = Math.ceil(abbr.length / cols);
  for (let c = 0; c < cols; c++) {
    const part = abbr.slice(c * per, (c + 1) * per);
    table(s, [[hdr("Abbr."), hdr("Meaning")], ...part.map((r, i) => [cell(r[0], { bold: true, color: C.accent1, fill: i % 2 ? C.background2 : C.background1 }), cell(r[1], { fontSize: 11, fill: i % 2 ? C.background2 : C.background1 })])], 0.6 + c * 4.1, 1.35, 3.9, [1.1, 2.8], { name: `Abbreviation table ${c + 1}`, rowH: 0.42 });
  }
  const gloss = (title, rows, notes) => {
    const sl = newSlide(title, notes);
    table(sl, [[hdr("Term"), hdr("Meaning"), hdr("In this project")], ...rows.map((r, i) => r.map((c, j) => cell(c, { bold: j === 0, color: j === 0 ? C.text2 : C.text1, fill: i % 2 ? C.background2 : C.background1, fontSize: 12 })))], 0.6, 1.3, 12.1, [2.3, 4.3, 5.5], { name: "Glossary table" });
  };
  gloss("Glossary: retail and domain terms (1/2)", [
    ["Omnichannel", "Selling through online and physical stores as one business", "Rules check both online stock and per-store stock"],
    ["Homepage personalization", "Showing each visitor a different page", "4 carousels per request, built from one ranked pool"],
    ["Carousel", "A horizontal row of product cards", "Continue, Top Picks, BOPIS, New Arrivals and Trending"],
    ["SKU", "A distinct sellable product variant", "5,000 SKUs; 750 flagged as new arrivals"],
    ["BOPIS", "Buy online, pick up in store", "Needs stock at the user's store; BOPIS-only mode is strict"],
    ["Cold start", "A user or item with no history", "Anonymous visitors and 15% new SKUs; handled by content and exploration"],
    ["New arrival", "Recently launched SKU", "is_new flag; never appears in training events"],
    ["Fulfilment badge", "Label of how an item can be received", "Ships online, Pick up today, or both"],
  ]);
  gloss("Glossary: retail and domain terms (2/2)", [
    ["Long-term affinity", "Stable preference learned from past behaviour", "Category and brand affinity vectors per user"],
    ["Session intent", "What the shopper wants right now", "Last 10 clicks encoded by GRU + self-attention"],
    ["Filter bubble", "Feed narrows to one theme", "Countered by MMR and the Discovery carousel"],
    ["Geo-fence", "Restricting items by delivery region", "ship_ok[item, region] per store region"],
    ["Durable goods", "Items bought rarely (appliances, furniture)", "Recently bought durable items are suppressed for 30 days"],
    ["Funnel", "View > add to cart > purchase > return", "Labels for the five MMoE tasks; also the candidate funnel"],
    ["Return-adjusted margin", "Profit after expected returns", "pCVR x margin x price x (1 - pReturn)"],
    ["Retention (7-day)", "Shopper returns within a week", "pRetention task; repeat_visit_7d label"],
  ]);
  gloss("Glossary: machine-learning terms (1/2)", [
    ["Embedding", "A vector that represents an entity", "128-d user and item vectors; 64-d multimodal item input"],
    ["Two-Tower model", "Separate encoders for user and item into a shared space", "Retrieval by inner product of normalised vectors"],
    ["ANN / FAISS", "Fast nearest-neighbour search over vectors", "GPU search; exact matmul top-k used on this machine"],
    ["InfoNCE", "Contrastive loss: positive vs in-batch negatives", "Temperature tau = 0.07"],
    ["LogQ correction", "Subtract log sampling probability from logits", "Reduces popularity bias of in-batch negatives"],
    ["GRU / self-attention", "Sequence encoders", "Encode the last 10 session items"],
    ["MMoE", "Multi-gate mixture of experts for multi-task learning", "6 experts, 5 gates, 5 tasks"],
    ["Expert gate", "Softmax weights over experts for one task", "Shown as a heatmap for explainability"],
  ]);
  gloss("Glossary: machine-learning terms (2/2)", [
    ["ESMM-style labels", "Train conversion on all impressions as a joint event", "pATC, pCVR use joint labels; avoids selection bias"],
    ["MMR", "Greedy re-ranking balancing relevance and novelty", "Lambda 0.7; GPU, CUDA-graph captured"],
    ["Thompson Sampling", "Sample from a Beta posterior to explore", "Gives new arrivals a chance to be shown"],
    ["L2 normalisation", "Scale a vector to length 1", "Makes inner product equal cosine similarity"],
    ["AMP", "Mixed 16/32-bit training", "torch.amp autocast + GradScaler on CUDA"],
    ["CUDA graph", "Record GPU kernels once, replay cheaply", "Cut MMR launch overhead; output identical"],
    ["UMAP", "2-D projection preserving neighbourhoods", "Used for embedding visualizations"],
    ["Early stopping", "Stop when validation stops improving", "Two-Tower patience 4"],
  ]);
  gloss("Glossary: metrics (1/2)", [
    ["CTR / pCTR", "Share of impressions clicked / predicted probability", "Base rate 32%; AUC 0.84"],
    ["CVR / pCVR", "Share converting to purchase / predicted probability", "Base rate 7.9%; AUC 0.80"],
    ["pATC, pReturn, pRetention", "Predicted add-to-cart, return and 7-day repeat probabilities", "AUC 0.82, 0.62, 0.65"],
    ["AUC", "Chance a random positive outranks a random negative", "Per-task ranking quality; 0.5 is random"],
    ["GAUC", "AUC computed per user then averaged by impressions", "Removes between-user effects"],
    ["Recall@K", "Share of clicked items found in the top K", "Retrieval metric: K = 50, 200, 500"],
    ["Cold-start Recall@K", "Recall@K restricted to never-seen SKUs", "0.08 at 50, 0.70 at 500"],
    ["NDCG@10", "Rewards putting the relevant item near the top", "0.013 by pCTR; low because many items are plausible"],
  ]);
  gloss("Glossary: metrics (2/2) and system terms", [
    ["Gini-Simpson diversity", "1 minus the sum of squared category shares", "Higher = less filter bubble; Top Picks 0.18"],
    ["Exposure Gini", "Inequality of how often items are shown", "0.75 over 300 homepages (0 = even)"],
    ["Catalog coverage", "Share of SKUs shown at least once", "52% over 300 homepages"],
    ["Expected net margin@10", "Model-based profit of a 10-item slate", "About $189 per slate"],
    ["Pass rate", "Share of candidates surviving hard rules", "89-94% online; 31-36% BOPIS-only"],
    ["p50 / p95 / p99", "Latency percentiles", "Total 17.8 / 23.6 / 25.8 ms"],
    ["Swagger / OpenAPI", "Interactive documentation of a REST API", "Served at /apidocs"],
    ["Streamlit / Playwright", "Python UI framework / headless browser automation", "5-tab workbench; screenshots for this deck"],
  ]);

  return { pres, marks };
}

(async () => {
  const first = await build(null);
  const second = await build(first.marks);
  await second.pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT, "slides:", second.pres.slides.length);
})().catch((e) => { console.error(e); process.exit(1); });
