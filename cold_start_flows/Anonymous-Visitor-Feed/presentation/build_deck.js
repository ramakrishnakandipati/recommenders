// Builds Anonymous_Visitor_Feed_Presentation.pptx from deck_data.json (all numbers come from real outputs).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const React = require("react");
const RDS = require("react-dom/server");
const fa = require("react-icons/fa");
const { applyTheme } = require("./apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const OUT = path.join(__dirname, "Anonymous_Visitor_Feed_Presentation.pptx");
const SHOT = (n) => path.join(__dirname, "..", "outputs", "screenshots", n);
const VIZ = (n) => path.join(__dirname, "..", "outputs", "visualizations", n);

// ---------------------------------------------------------------- theme
const THEME = {
  name: "Anonymous Visitor Feed", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2733", lt1: "FFFFFF", dk2: "0E1F3D", lt2: "F3F6FA", accent1: "12A594", accent2: "F2A03D", accent3: "2F6FDE",
            accent4: "7B5EA7", accent5: "E4572E", accent6: "8A98A8", hlink: "2F6FDE", folHlink: "7B5EA7" },
};
const NAVY = "0E1F3D", INK = "1B2733", MUTED = "5B6B7B", LIGHT = "F3F6FA", WHITE = "FFFFFF", TEAL = "12A594", AMBER = "F2A03D", BLUE = "2F6FDE",
      PURPLE = "7B5EA7", CORAL = "E4572E", GRAY = "8A98A8", GOLD = "C9A227", SOFT = "DDE5EE";
const POL = { random: GRAY, popularity: GOLD, bandit_only: BLUE, thompson: PURPLE, sasrec_only: TEAL, hybrid: AMBER };
const POL_ORDER = ["random", "popularity", "bandit_only", "thompson", "sasrec_only", "hybrid"];
const FONT_H = "Cambria", FONT_B = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: FONT_H, bodyFontFace: FONT_B };
pres.title = "Anonymous Visitor Feed & Cold-Start Recommendation System";
pres.author = "Anonymous Visitor Feed project";
pres.subject = "End-to-end flow, models, metrics, scenarios, appendix and glossary";

pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: NAVY }, objects: [] });
pres.defineSlideMaster({ title: "SECTION_DARK", background: { color: NAVY }, objects: [] });
pres.defineSlideMaster({
  title: "CONTENT", background: { color: WHITE },
  objects: [
    { text: { text: "Anonymous Visitor Feed  |  SASRec + Contextual Bandit", options: { x: 0.6, y: 7.1, w: 7, h: 0.3, fontFace: FONT_B, fontSize: 10, color: GRAY, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.5, w: 12.1, h: 0.75, fontFace: FONT_H, fontSize: 30, bold: true, color: NAVY, margin: 0, valign: "middle" }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.08, w: 0.6, h: 0.3, fontFace: FONT_B, fontSize: 10, color: GRAY, align: "right" },
});

// ---------------------------------------------------------------- helpers
let SECTION = "";
let slideNo = 0;
const TOC = []; // {title, slide}
const sh = () => ({ type: "outer", color: "000000", opacity: 0.14, blur: 8, offset: 2, angle: 90 });

function iconB64(name, color = "#FFFFFF", size = 256) {
  const C = fa[name]; if (!C) throw new Error("icon " + name);
  const svg = RDS.renderToStaticMarkup(React.createElement(C, { color, size: String(size) }));
  return sharp(Buffer.from(svg)).png().toBuffer().then((b) => "image/png;base64," + b.toString("base64"));
}
const ICONS = {};
async function loadIcons() {
  const list = { user: "FaUserSecret", bolt: "FaBolt", brain: "FaBrain", search: "FaSearch", cart: "FaShoppingCart", cube: "FaCube", chart: "FaChartLine", gpu: "FaMicrochip",
    cloud: "FaRobot", db: "FaDatabase", check: "FaCheckCircle", warn: "FaExclamationTriangle", flask: "FaFlask", layers: "FaLayerGroup", clock: "FaClock", tag: "FaTags",
    gem: "FaGem", puzzle: "FaPuzzlePiece", dice: "FaDice", book: "FaBook", rocket: "FaRocket", eye: "FaEye", sync: "FaSyncAlt", shield: "FaShieldAlt", code: "FaCode", plug: "FaPlug", desktop: "FaDesktop" };
  for (const [k, v] of Object.entries(list)) { ICONS[k + "_w"] = await iconB64(v, "#FFFFFF"); ICONS[k + "_n"] = await iconB64(v, "#" + NAVY); ICONS[k + "_t"] = await iconB64(v, "#" + TEAL); }
}
function iconCircle(slide, key, x, y, d = 0.55, fill = TEAL) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: "icon-circle-" + key });
  const p = d * 0.26; slide.addImage({ data: ICONS[key + "_w"], x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, altText: key + " icon" });
}
const imgSize = {};
async function loadImgs(files) { for (const f of files) { const m = await sharp(f).metadata(); imgSize[f] = [m.width, m.height]; } }
function fitImg(slide, file, x, y, w, h, opts = {}) {
  const [iw, ih] = imgSize[file]; const r = Math.min(w / iw, h / ih); const dw = iw * r, dh = ih * r;
  slide.addImage({ path: file, x: x + (w - dw) / 2, y: y + (h - dh) / 2, w: dw, h: dh, altText: opts.alt || path.basename(file), ...(opts.shadow ? { shadow: sh() } : {}) });
  return { w: dw, h: dh, x: x + (w - dw) / 2, y: y + (h - dh) / 2 };
}
function notesFor(slide, t) { if (t) slide.addNotes(t); }
function content(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SECTION || undefined });
  slideNo++;
  s.addText(title, { placeholder: "title" });
  if (SECTION) s.addText(SECTION.toUpperCase(), { x: 0.6, y: 0.22, w: 8, h: 0.28, fontFace: FONT_B, fontSize: 11, bold: true, color: TEAL, charSpacing: 2, margin: 0, isTextBox: true });
  notesFor(s, notes); return s;
}
function section(num, title, sub) {
  SECTION = title;
  pres.addSection({ title });
  const s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: title }); slideNo++;
  TOC.push({ title, num, slide: slideNo });
  s.addText(String(num).padStart(2, "0"), { x: 0.9, y: 2.0, w: 3, h: 1.4, fontFace: FONT_H, fontSize: 80, bold: true, color: TEAL, margin: 0, isTextBox: true });
  s.addText(title, { x: 0.9, y: 3.4, w: 11.5, h: 1.0, fontFace: FONT_H, fontSize: 40, bold: true, color: WHITE, margin: 0, isTextBox: true });
  if (sub) s.addText(sub, { x: 0.9, y: 4.45, w: 10.5, h: 0.9, fontFace: FONT_B, fontSize: 18, color: SOFT, margin: 0, isTextBox: true });
  return s;
}
function card(s, x, y, w, h, { title, body, icon, fill = WHITE, tcolor = NAVY, bcolor = INK, bsize = 13, tsize = 15, noShadow = false } = {}) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: SOFT, width: 0.75 }, shadow: noShadow ? undefined : sh() });
  let ty = y + 0.15, tx = x + 0.2, tw = w - 0.4;
  if (icon) { iconCircle(s, icon, x + 0.2, y + 0.18, 0.5); tx = x + 0.85; tw = w - 1.05; }
  if (title) s.addText(title, { x: tx, y: icon ? y + 0.18 : ty, w: tw, h: icon ? 0.5 : 0.35, fontFace: FONT_B, fontSize: tsize, bold: true, color: tcolor, margin: 0, valign: "middle", isTextBox: true });
  if (body) {
    const by = icon ? y + 0.8 : y + (title ? 0.58 : 0.15);
    if (Array.isArray(body)) s.addText(body.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < body.length - 1, paraSpaceAfter: 3 } })), { x: x + 0.2, y: by, w: w - 0.4, h: y + h - by - 0.1, fontFace: FONT_B, fontSize: bsize, color: bcolor, margin: 0, valign: "top", isTextBox: true });
    else s.addText(body, { x: x + 0.2, y: by, w: w - 0.4, h: y + h - by - 0.1, fontFace: FONT_B, fontSize: bsize, color: bcolor, margin: 0, valign: "top", isTextBox: true });
  }
}
function stat(s, x, y, w, h, big, label, { fill = NAVY, color = WHITE, lcolor = SOFT, bigSize = 34 } = {}) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, shadow: sh() });
  s.addText(big, { x: x + 0.1, y: y + 0.12, w: w - 0.2, h: h * 0.55, fontFace: FONT_H, fontSize: bigSize, bold: true, color, align: "center", valign: "middle", margin: 0, isTextBox: true, fit: "shrink" });
  s.addText(label, { x: x + 0.12, y: y + h * 0.62, w: w - 0.24, h: h * 0.34, fontFace: FONT_B, fontSize: 12, color: lcolor, align: "center", valign: "top", margin: 0, isTextBox: true });
}
function bullets(s, items, x, y, w, h, { size = 15, color = INK, gap = 6 } = {}) {
  s.addText(items.map((t, i) => {
    if (typeof t === "string") return { text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: gap } };
    return { text: t.text, options: { bullet: true, bold: !!t.bold, breakLine: i < items.length - 1, paraSpaceAfter: gap, color: t.color || color } };
  }), { x, y, w, h, fontFace: FONT_B, fontSize: size, color, margin: 0, valign: "top", isTextBox: true });
}
function hdr(cells, fill = NAVY) { return cells.map((c) => ({ text: c, options: { bold: true, color: WHITE, fill: { color: fill }, align: "left", valign: "middle" } })); }
function tbl(s, header, rows, { x = 0.6, y = 1.5, w = 12.1, colW, fontSize = 12, rowH = 0.34, hfill = NAVY, firstBold = false, zebra = true } = {}) {
  const body = rows.map((r, ri) => r.map((c, ci) => {
    const o = (typeof c === "object" && c !== null && c.text !== undefined) ? c : { text: String(c) };
    return { text: o.text, options: Object.assign({ color: INK, fill: { color: zebra && ri % 2 ? LIGHT : WHITE }, bold: firstBold && ci === 0, valign: "middle", align: ci === 0 ? "left" : (o.align || "left") }, o.options || {}) };
  }));
  s.addTable([hdr(header, hfill)].concat(body), { x, y, w, colW, fontFace: FONT_B, fontSize, rowH, border: { type: "solid", pt: 0.5, color: SOFT }, margin: [0.03, 0.08, 0.03, 0.08], autoPage: false });
}
const f2 = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(d);
const pct = (v, d = 1) => (v === null || v === undefined) ? "-" : (100 * v).toFixed(d) + "%";
function heat(v, lo, hi, base = TEAL) {
  const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo || 1)));
  const mix = (a, b) => Math.round(a + (b - a) * t).toString(16).padStart(2, "0");
  const c = base; const r = parseInt(c.slice(0, 2), 16), g = parseInt(c.slice(2, 4), 16), b = parseInt(c.slice(4, 6), 16);
  return mix(255, r) + mix(255, g) + mix(255, b);
}
const chartBase = (title) => ({ showTitle: true, title, titleFontFace: FONT_B, titleFontSize: 14, titleColor: NAVY, catAxisLabelFontFace: FONT_B, valAxisLabelFontFace: FONT_B,
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, valGridLine: { color: SOFT, size: 0.5 }, catGridLine: { style: "none" },
  legendFontFace: FONT_B, legendFontSize: 11, legendColor: INK, dataLabelFontFace: FONT_B, dataLabelFontSize: 10, dataLabelColor: INK });

const mc = D.mc, ev = D.evaluation, ope = D.ope, fl = D.flows, ranking = ev.ranking;
const lbl = (k) => mc[k].label;
const FLOW_SHORT = { F1: "Zero-click landing", F2: "Intent lock-in", F3: "Cart to purchase", F4: "Intent shift", F5: "Cold-start SKU" };

async function main() {
  await loadIcons();
  const shots = ["00_swagger_ui.png", "01_tab1_t0_cold_start_feed.png", "02_tab1_after_interactions_intent_lock_in.png", "03_tab2_explore_exploit_lab.png", "04_tab3_cold_start_ingestion.png",
    "05_tab4_ope_kpi.png", "06_tab5_telemetry_artifacts.png", "07_tab6_flows_overview.png", "08_tab6_flow_f1.png", "09_tab6_flow_f2.png", "10_tab6_flow_f3.png", "11_tab6_flow_f4.png", "12_tab6_flow_f5.png"].map(SHOT);
  const viz = ["sasrec_training_curves.png", "ope_policy_comparison.png", "bandit_regret_and_decay.png", "embedding_projections.png", "sasrec_attention_heatmap.png", "flows_intent_match.png", "model_comparison_flows.png"].map(VIZ);
  await loadImgs(shots.concat(viz));

  // ============================================================ 1 TITLE
  { const s = pres.addSlide({ masterName: "TITLE_DARK" }); slideNo++;
    s.addText("Anonymous Visitor Feed", { x: 0.9, y: 1.7, w: 11.5, h: 1.0, fontFace: FONT_H, fontSize: 54, bold: true, color: WHITE, margin: 0, isTextBox: true });
    s.addText("Cold-start recommendations with a session transformer and a GPU contextual bandit", { x: 0.9, y: 2.8, w: 11, h: 0.9, fontFace: FONT_B, fontSize: 24, color: SOFT, margin: 0, isTextBox: true });
    s.addText("End-to-end flow  |  models and comparison  |  flow- and stage-level metrics  |  scenarios  |  appendix  |  glossary", { x: 0.9, y: 4.2, w: 11.5, h: 0.5, fontFace: FONT_B, fontSize: 16, color: TEAL, bold: true, margin: 0, isTextBox: true });
    s.addText("SASRec  |  LinUCB / Thompson sampling  |  vector retrieval  |  qwen3-vl-30b-a3b-instruct  |  Flask + Streamlit", { x: 0.9, y: 6.5, w: 11.5, h: 0.4, fontFace: FONT_B, fontSize: 14, color: GRAY, margin: 0, isTextBox: true });
    iconCircle(s, "user", 11.4, 0.7, 1.0, TEAL);
    notesFor(s, "Welcome. This deck explains how the system serves a good first feed to a visitor we know nothing about, how it adapts within the session, how every model compares, and what the metrics say at overall, flow and stage level."); }

  // ============================================================ 2 TOC (filled after, placeholder slide index reserved)
  const tocSlide = content("Table of contents", "Eight sections, then an appendix and a glossary.");

  // ============================================================ 3 EXEC SUMMARY
  { const s = content("Executive summary", "Key message: a bandit for the first impression, a session transformer once we see behaviour, and a guardrail so the feed never collapses to one topic.");
    const hy = mc.hybrid, bo = mc.bandit_only, pol = ope.policies["LinUCB bandit (t=0)"], lg = ope.logging_policy;
    stat(s, 0.6, 1.5, 2.9, 1.6, pct(pol.bounce_rate.DR), "bounce rate at t=0 with LinUCB (DR estimate) vs " + pct(lg.bounce_rate) + " logging", { fill: NAVY });
    stat(s, 3.7, 1.5, 2.9, 1.6, pct(pol.cvr.DR, 2), "first-session CVR (DR) vs " + pct(lg.cvr, 2) + " logging", { fill: TEAL });
    stat(s, 6.8, 1.5, 2.9, 1.6, "+" + (100 * fl.overall.mean_match_lift).toFixed(0) + " pp", "intent-category share of the feed, first feed to last, across 10 journeys", { fill: BLUE });
    stat(s, 9.9, 1.5, 2.8, 1.6, f2(hy.latency.t2.p99, 1) + " ms", "p99 latency, hybrid stage (target < 30 ms)", { fill: PURPLE });
    card(s, 0.6, 3.4, 6.0, 3.4, { title: "What we built", icon: "rocket", body: ["t=0: GPU LinUCB / Thompson bandit picks the feed from arrival context only", "t>=1: SASRec turns events into an intent vector, retrieval + hybrid rerank with decaying exploration", "MMR plus a guardrail: at least 3 sub-categories above the fold", "qwen3-vl tags brand-new SKUs; they get an exposure floor so they can be discovered", "Flask API, 6-tab Streamlit workbench, pytest + Playwright"], bsize: 13 });
    card(s, 6.8, 3.4, 5.9, 3.4, { title: "What the evidence says", icon: "chart", body: ["Hybrid wins the journeys: best mean intent share (" + f2(hy.overall.mean_intent_share) + ") and feed-pick rate (" + pct(hy.overall.feed_pick_rate, 0) + ")", "SASRec-only is best on raw next-item HR@10 (" + pct(mc.sasrec_only.ranking["hybrid_slate_HR@10"]) + " vs " + pct(hy.ranking["hybrid_slate_HR@10"]) + ") but breaks the 3-sub-category rule in " + pct(1 - mc.sasrec_only.ranking.pct_slates_ge3_subcats, 0) + " of slates", "Bandit-only cannot lock onto intent after t=0 (share " + f2(bo.overall.mean_intent_share) + ")", "All results are on synthetic data: relative, not absolute, evidence"], bsize: 13 }); }

  // ============================================================ SECTION 1
  section(1, "Problem and documentation overview", "Why anonymous visitors are hard, what we optimise, and the whole system on one page");
  { const s = content("The cold-start problem for anonymous visitors", "No login, no history: the first screen decides whether the visitor stays.");
    card(s, 0.6, 1.5, 3.9, 2.5, { title: "Zero history", icon: "user", body: "An anonymous visitor arrives with no profile, no purchases and no clicks. All we have is passive context: campaign, referrer, device, region and hour." });
    card(s, 4.7, 1.5, 3.9, 2.5, { title: "One shot to engage", icon: "clock", body: "In our simulation " + pct(D.data.bounce_rate, 0) + " of first-session visitors bounce immediately and only " + pct(D.data.cvr, 1) + " buy. A weak first feed wastes paid traffic." });
    card(s, 8.8, 1.5, 3.9, 2.5, { title: "Intent appears fast", icon: "bolt", body: "Two or three clicks reveal what the visitor wants. The system has to switch from guessing to following within the same session." });
    s.addText("Two regimes, two tools", { x: 0.6, y: 4.3, w: 6, h: 0.4, fontFace: FONT_B, fontSize: 18, bold: true, color: NAVY, margin: 0, isTextBox: true });
    tbl(s, ["Regime", "What we know", "Tool", "Risk it manages"], [["t = 0 (zero-click)", "Arrival context only", "Contextual bandit (LinUCB / Thompson)", "Explore vs exploit with no data"], ["t >= 1 (in-session)", "Ordered events: view, dwell, add, filter", "SASRec intent vector + bandit bonus", "Lock-in too early, filter bubble"]], { y: 4.8, colW: [2.2, 3.3, 3.6, 3.0], fontSize: 13, rowH: 0.45 }); }

  { const s = content("Goals and KPIs", "Business KPIs at the top, system KPIs underneath.");
    const k = [["Bounce rate", "Share of sessions with no engagement after landing. Lower is better.", "chart"], ["First-session CVR", "Share of sessions that purchase in the first visit. Higher is better.", "cart"],
               ["Intent share", "Share of the 10-item feed in the visitor's intent category. Measures lock-in.", "eye"], ["Diversity guardrail", "At least 3 distinct sub-categories in the top 6 slots (above the fold).", "shield"],
               ["Serving latency", "p99 under 30 ms for the model path (API budget 50 ms).", "clock"], ["Cold-SKU discovery", "A brand-new SKU must be able to surface for matching visitors.", "gem"]];
    k.forEach((c, i) => card(s, 0.6 + (i % 3) * 4.1, 1.5 + Math.floor(i / 3) * 2.7, 3.9, 2.5, { title: c[0], icon: c[2], body: c[1], bsize: 14 })); }

  { const s = content("The whole system on one page", "Read left to right: request path online, learning loop online, offline lifecycle at the bottom.");
    const box = (x, y, w, h, t, sub, fill, tc = WHITE) => { s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08, shadow: sh() });
      s.addText([{ text: t, options: { bold: true, fontSize: 14, breakLine: !!sub } }].concat(sub ? [{ text: sub, options: { fontSize: 11 } }] : []), { x: x + 0.08, y, w: w - 0.16, h, fontFace: FONT_B, color: tc, align: "center", valign: "middle", margin: 0, isTextBox: true }); };
    const arr = (x1, y1, x2, y2, c = GRAY) => s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), line: { color: c, width: 2, endArrowType: "triangle" }, flipH: x2 < x1, flipV: y2 < y1 });
    box(0.6, 1.7, 1.9, 1.1, "Anonymous visitor", "context + events", NAVY);
    box(3.0, 1.7, 1.9, 1.1, "Flask API", "/recommend  /feedback", BLUE);
    box(5.4, 1.45, 3.6, 1.6, "Pipeline", "context encoder | bandit | SASRec | index | reranker", TEAL);
    box(9.5, 1.7, 1.5, 1.1, "Feed", "10 items + propensity", AMBER, INK);
    box(11.2, 1.7, 1.5, 1.1, "Streamlit", "6-tab workbench", PURPLE);
    arr(2.5, 2.25, 3.0, 2.25); arr(4.9, 2.25, 5.4, 2.25); arr(9.0, 2.25, 9.5, 2.25); arr(11.0, 2.25, 11.2, 2.25);
    box(3.0, 3.55, 1.9, 0.8, "Session store", "TTL, thread-safe", GRAY);
    box(5.4, 3.55, 3.6, 0.8, "Online learning", "reward -> A += x x^T, b += r x (CUDA)", CORAL);
    box(9.5, 3.55, 3.2, 0.8, "qwen3-vl (local LLM)", "tags new SKUs, explains feeds", PURPLE);
    arr(4.0, 3.55, 4.0, 2.8); arr(7.2, 3.55, 7.2, 3.05); arr(11.0, 3.55, 7.9, 3.05, PURPLE);
    s.addText("Offline lifecycle", { x: 0.6, y: 4.65, w: 4, h: 0.35, fontFace: FONT_B, fontSize: 15, bold: true, color: NAVY, margin: 0, isTextBox: true });
    const st = [["Generate data", "2,500 SKUs, 15,000 sessions"], ["Train", "SASRec + bandit warm-start"], ["Evaluate", "ranking, OPE, regret, latency"], ["Flows", "5 flows x 2 examples"], ["Compare", "6 policies x 10 journeys"], ["Test", "pytest + Playwright"]];
    st.forEach((c, i) => { box(0.6 + i * 2.07, 5.1, 1.85, 1.15, c[0], c[1], i % 2 ? "2B3F63" : NAVY); if (i < 5) arr(2.45 + i * 2.07, 5.67, 2.67 + i * 2.07, 5.67); });
    s.addText("Everything lands in outputs/ (data, models, indices, visualizations, metrics, logs, screenshots).", { x: 0.6, y: 6.45, w: 12, h: 0.4, fontFace: FONT_B, fontSize: 13, italic: true, color: MUTED, margin: 0, isTextBox: true }); }

  { const s = content("Documentation map: where to find what", "The README is the entry point; Swagger documents the API; outputs/ holds every artifact.");
    tbl(s, ["Artifact", "Where", "What it documents"], [
      ["README.md", "repo root", "Architecture, results, flows, caveats, screenshots"], ["Swagger UI", "http://127.0.0.1:5055/apidocs", "All 6 REST endpoints with try-it-out"],
      ["config.yaml", "repo root", "Hyperparameters, reward weights, decay, LLM endpoint, ports"], ["src/", "data_generator, models/, retrieval/, pipeline, train, evaluate, flows, model_comparison", "Implementation, one concern per file"],
      ["outputs/metrics/", "ope.json, evaluation.json, flows.json, model_comparison.json, *.csv", "Every number in this deck"], ["outputs/visualizations/", "PNG + interactive HTML", "Training, OPE, regret, embeddings, attention, flows, comparison"],
      ["outputs/screenshots/", "13 Playwright captures", "Swagger and all 6 Streamlit tabs"], ["tests/", "test_models_and_api.py, test_e2e_ui.py", "16 unit/API tests + browser end-to-end"], ["run_e2e.sh", "repo root", "One command: data, train, evaluate, flows, tests, UI verification"]],
      { colW: [2.6, 5.2, 4.3], fontSize: 12, rowH: 0.5, firstBold: true }); }

  // ============================================================ SECTION 2
  section(2, "Detailed end-to-end flow", "From the first request to the learning update: every step, with the data that moves between them");
  { const s = content("Request lifecycle, step by step", "Eight steps; steps 4 and 5 differ by regime.");
    const steps = [["1", "Request", "POST /api/v1/feed/recommend with session_id, context, events, top_k. Pydantic validates; bad input returns 400."], ["2", "Session", "Session store loads or creates the session (TTL). Events from the request replace stored events."],
      ["3", "Encode context", "Context becomes a 32-d vector x: one-hots for source, campaign, referrer, device, geo + cyclic hour + bias."], ["4", "Score", "Bandit gives per-arm mean mu and variance for 24 collections (batched solve on CUDA). If events exist, SASRec encodes them into u_t."],
      ["5", "Retrieve", "t=0: candidates from the top bandit arms. t>=1: top-50 by u_t from the vector index, seen items removed."], ["6", "Rerank", "Hybrid score = z(SASRec) + 0.5 z(mu) + decayed UCB bonus; MMR; guardrail; cold-SKU floor."],
      ["7", "Respond", "Items, propensities, explore/exploit tags, stage name, alpha, sub-categories above fold, latency breakdown."], ["8", "Feedback", "Visitor acts; /feedback maps action to shaped reward and updates the bandit on the GPU."]];
    steps.forEach((c, i) => { const x = 0.6 + (i % 4) * 3.07, y = 1.5 + Math.floor(i / 4) * 2.75;
      s.addShape(pres.shapes.RECTANGLE, { x, y, w: 2.9, h: 2.5, fill: { color: LIGHT }, line: { color: SOFT, width: 0.75 } });
      s.addShape(pres.shapes.OVAL, { x: x + 0.15, y: y + 0.15, w: 0.5, h: 0.5, fill: { color: i === 3 || i === 4 ? AMBER : TEAL }, line: { color: WHITE, width: 0 } });
      s.addText(c[0], { x: x + 0.15, y: y + 0.15, w: 0.5, h: 0.5, fontFace: FONT_H, fontSize: 16, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
      s.addText(c[1], { x: x + 0.75, y: y + 0.15, w: 2.0, h: 0.5, fontFace: FONT_B, fontSize: 16, bold: true, color: NAVY, valign: "middle", margin: 0, isTextBox: true });
      s.addText(c[2], { x: x + 0.15, y: y + 0.8, w: 2.6, h: 1.6, fontFace: FONT_B, fontSize: 12.5, color: INK, valign: "top", margin: 0, isTextBox: true }); }); }

  { const s = content("Path A: zero-click landing (t = 0)", "At t=0 only context is available, so exploration is at its maximum.");
    card(s, 0.6, 1.5, 6.0, 2.6, { title: "How the slate is built", icon: "dice", body: ["x = encode(utm, referrer, device, geo, hour)", "UCB per collection = mu + alpha * sqrt(x' A^-1 x), alpha = alpha0 = 0.3", "Take the top 6 collections; candidates = their most popular items", "MMR + guardrail pick 10 items; items tagged explore vs exploit"], bsize: 13 });
    card(s, 0.6, 4.3, 6.0, 2.5, { title: "Why a bandit and not SASRec here", icon: "brain", body: "SASRec needs events to encode; with none, it has nothing to say. The bandit uses context to pick promising collections and its variance term deliberately tries uncertain ones, which feeds the learning loop." , bsize: 13 });
    fitImg(s, shots[1], 6.9, 1.5, 5.8, 5.3, { alt: "Streamlit tab 1 at t=0", shadow: true }); }

  { const s = content("Path B: in-session hybrid (t >= 1)", "As events accumulate, alpha shrinks and SASRec takes over; the bandit keeps a small, decaying exploration bonus.");
    card(s, 0.6, 1.5, 6.0, 3.1, { title: "How the slate is built", icon: "brain", body: ["u_t = SASRec(last 20 events: item, action, time delta)", "Retrieve top-50 items by inner product with u_t (seen items removed)", "score = z(SASRec) + 0.5 z(mu_arm) + 0.45 * alpha(k)/alpha0 * z(sqrt var)", "alpha(k) = alpha0 / sqrt(k + 1), k = events so far", "MMR lambda 0.7, then guardrail: >= 3 sub-categories in the top 6"], bsize: 13 });
    s.addChart(pres.charts.LINE, [{ name: "alpha(k), alpha0 = 0.3", labels: Array.from({ length: 11 }, (_, i) => String(i)), values: Array.from({ length: 11 }, (_, i) => 0.3 / Math.sqrt(i + 1)) }],
      Object.assign(chartBase("Exploration decay across the session"), { x: 0.6, y: 4.75, w: 6.0, h: 2.15, chartColors: [AMBER], lineSize: 3, lineDataSymbolSize: 7, showLegend: false, catAxisTitle: "events so far (k)", showCatAxisTitle: true, catAxisTitleFontSize: 10, valAxisMinVal: 0 }));
    fitImg(s, shots[2], 6.9, 1.5, 5.8, 5.3, { alt: "Streamlit tab 1 after interactions", shadow: true }); }

  { const s = content("Feedback loop and reward shaping", "The shaped reward is what the bandit learns from; purchase is scaled by margin so the bandit optimises profit, not just conversion.");
    tbl(s, ["Visitor action", "Reward", "Why"], [["Immediate bounce", "-1.0", "The feed failed: strongest negative signal"], ["Engaged click / dwell", "+0.1", "Weak positive: interest, not yet value"], ["Add to cart", "+0.5", "Strong intent"], ["First-session purchase", "2.0 x margin", "Profit-weighted: a 40% margin item gives +0.8"]],
      { x: 0.6, y: 1.5, w: 6.4, colW: [2.2, 1.3, 2.9], fontSize: 13, rowH: 0.55 });
    card(s, 7.3, 1.5, 5.4, 2.65, { title: "Online update (on the GPU)", icon: "sync", body: ["A[arm] += x x^T", "b[arm] += reward * x", "k += 1  (global update counter)", "Arm = the collection of the item acted on", "Each update also appends the event to the session so SASRec sees it"], bsize: 13 });
    card(s, 0.6, 4.55, 12.1, 2.25, { title: "Worked example from the flows (F3)", icon: "cart", body: "Earbuds purchase: click +0.1, dwell +0.1, add-to-cart +0.5, purchase 2 x 0.348 margin = +0.70 for a total of " + f2(fl.flows[2].examples[0].overall.total_shaped_reward) + ". Yoga-mat abandon: click +0.1, add +0.5, bounce -1.0 gives " + f2(fl.flows[2].examples[1].overall.total_shaped_reward) + ": the bandit learns that this path ended badly.", bsize: 14 }); }

  { const s = content("Cold-start SKU ingestion path", "A new product has no interactions. We borrow structure from its neighbours and force a little exposure.");
    const st = [["POST /catalog/cold-start", "name, description, category, price, margin"], ["LLM enrichment", "qwen3-vl returns intent tags, occasions, style (fallback: rules)"], ["Embed", "content vector near its sub-category centroid + text vector"], ["Hot-add", "row appended to model tables and the vector index (no retrain)"], ["Serve", "injected when intent matches; last slot guaranteed until 30 impressions"]];
    st.forEach((c, i) => { const x = 0.6 + i * 2.45; s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 2.25, h: 2.0, fill: { color: i === 4 ? AMBER : NAVY }, line: { color: NAVY, width: 0 }, rectRadius: 0.08, shadow: sh() });
      s.addText([{ text: c[0], options: { bold: true, fontSize: 14, breakLine: true } }, { text: c[1], options: { fontSize: 11.5 } }], { x: x + 0.1, y: 1.6, w: 2.05, h: 2.0, fontFace: FONT_B, color: i === 4 ? INK : WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true }); });
    card(s, 0.6, 3.95, 6.0, 2.85, { title: "Why this is needed", icon: "gem", body: ["SASRec scores a zero-history item arbitrarily (we measured -7.5 vs 1.6 to 4.5)", "Fix: neutral prior (median candidate score) plus a decaying exposure bonus", "Without the floor the SKU surfaced in only ~3 of 4 test runs"], bsize: 13 });
    const f5 = fl.flows[4].examples;
    card(s, 6.8, 3.95, 5.9, 2.85, { title: "Evidence from flow F5", icon: "check", body: ["Both new SKUs enter the feed at stage " + f5.map((e) => e.overall.cold_first_stage).join(" and ") + " (zero-click)", "Best rank " + f5.map((e) => e.overall.cold_best_rank).join(" and ") + "; both visitors go on to convert (" + f5.map((e) => e.overall.outcome.replace(/_/g, " ")).join(", ") + ")", "Non-matching intent: the SKU never appears (unit-tested)"], bsize: 13 }); }

  { const s = content("Where the local LLM is used (and what if it is offline)", "The LLM never sits on the ranking path, so an outage cannot hurt latency or ranking.");
    card(s, 0.6, 1.5, 3.9, 3.0, { title: "SKU enrichment", icon: "tag", body: "Prompt returns compact JSON: intent_tags, occasions, style, category_guess. Used to build the SKU's text embedding before hot-add." });
    card(s, 4.7, 1.5, 3.9, 3.0, { title: "Session explanation", icon: "cloud", body: "Given stage, context, last events, slate and explore/exploit counts, the model writes a short merchandiser-facing explanation of the intent shift." });
    card(s, 8.8, 1.5, 3.9, 3.0, { title: "Fallback", icon: "shield", body: "Timeout 20 s, no retries. If the server is down: rule-based tags and a templated explanation, marked source = fallback. /health reports LLM connectivity." });
    tbl(s, ["Setting", "Value"], [["Endpoint", D.config.llm.base_url], ["Model", D.config.llm.model], ["Used in", "POST /catalog/cold-start, POST /session/explain, Streamlit tabs 1 and 3"]], { y: 4.85, w: 12.1, colW: [2.5, 9.6], fontSize: 13, rowH: 0.5 }); }

  { const s = content("Offline lifecycle: from data to verified artifacts", "run_e2e.sh runs all six steps and stops at the first failure.");
    const st = [["1  Data", "data_generator", "catalog, sessions with exact logged propensities, 70/15/15 time split"], ["2  Train", "train", "SASRec (bf16, AdamW, sampled BCE) + offline bandit warm-start"], ["3  Evaluate", "evaluate", "HR/NDCG, coverage, ILD, IPS/SNIPS/DR, regret, latency, plots"], ["4  Flows", "flows + model_comparison", "5 flows x 2 examples, then 6 policies x 10 journeys"], ["5  Test", "pytest", "16 tests: causal mask, ridge equivalence, MMR, OPE math, API, flows"], ["6  UI verify", "Playwright", "Launch Flask + Streamlit, run a session, capture 13 screenshots"]];
    st.forEach((c, i) => { const y = 1.5 + i * 0.9; s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y, w: 12.1, h: 0.78, fill: { color: i % 2 ? LIGHT : WHITE }, line: { color: SOFT, width: 0.5 } });
      s.addText(c[0], { x: 0.8, y, w: 2.2, h: 0.78, fontFace: FONT_B, fontSize: 16, bold: true, color: NAVY, valign: "middle", margin: 0, isTextBox: true });
      s.addText(c[1], { x: 3.0, y, w: 2.9, h: 0.78, fontFace: "Courier New", fontSize: 13, color: TEAL, bold: true, valign: "middle", margin: 0, isTextBox: true });
      s.addText(c[2], { x: 6.0, y, w: 6.5, h: 0.78, fontFace: FONT_B, fontSize: 13.5, color: INK, valign: "middle", margin: 0, isTextBox: true }); }); }

  { const s = content("API surface and serving contract", "The API is thin: all logic lives in the pipeline so the UI, tests and flows use the same code.");
    tbl(s, ["Endpoint", "Purpose", "Key response fields"], [
      ["GET /health", "GPU, CUDA device, index count, backend, LLM connectivity", "gpu, faiss_index_count, index_backend, llm_online"], ["POST /api/v1/feed/recommend", "Ranked feed for a session", "items[], stage, alpha, exploration{}, subcats_above_fold, latency_ms{}"],
      ["POST /api/v1/feed/feedback", "Shaped reward + online GPU bandit update", "reward, arm, bandit_updates, events_in_session"], ["POST /api/v1/catalog/cold-start", "Enrich, embed, hot-add a new SKU", "item_id, enrichment, llm_used, faiss_total"],
      ["POST /api/v1/session/explain", "LLM explanation of intent shift", "explanation, source, stage"], ["GET /api/v1/metrics", "Saved eval + OPE + live telemetry", "evaluation, ope, live_serving{p50,p95,p99}"]],
      { colW: [3.6, 4.4, 4.1], fontSize: 12, rowH: 0.62, firstBold: true });
    s.addText("Every response carries X-Response-Time-ms. Validation errors return 400 with details; unknown item returns 404.", { x: 0.6, y: 6.35, w: 12, h: 0.4, fontFace: FONT_B, fontSize: 13, italic: true, color: MUTED, margin: 0, isTextBox: true }); }

  // ============================================================ SECTION 3 MODELS
  section(3, "Models", "Six policies are compared; four are real models, two are baselines");
  { const s = content("Model catalog", "The first four rows are components; the production policy is the hybrid of SASRec and the bandit.");
    tbl(s, ["Model / policy", "Role", "Input", "Output", "Where it runs", "Used when"], [
      ["LinUCB (disjoint)", "Contextual bandit with optimism", "context x (32-d)", "mu, variance per arm", "CUDA, batched solve", "t = 0 and bonus at t >= 1"], ["Linear Thompson sampling", "Contextual bandit with posterior sampling", "context x", "sampled score per arm", "CUDA, Cholesky", "alternative explorer"],
      ["SASRec", "Session transformer", "last 20 events", "intent vector u_t (64-d)", "CUDA, bf16", "t >= 1"], ["Vector retrieval", "Exact inner-product search", "u_t, item table", "top-50 item ids", "CUDA (" + ev.index_backend + ")", "t >= 1"],
      ["Hybrid reranker", "Blend + MMR + guardrail", "candidates, scores", "final 10-item slate", "CPU (numpy)", "always"], ["Popularity / Random", "Baselines", "catalog", "top-10 / random-10", "CPU", "comparison only"]],
      { colW: [2.2, 2.6, 1.8, 2.0, 1.8, 1.7], fontSize: 11.5, rowH: 0.6, firstBold: true });
    s.addText("Hybrid = SASRec + LinUCB + MMR + guardrail + cold-start floor. SASRec has " + D.config.sasrec.layers + " layers, " + D.config.sasrec.heads + " heads, dim " + D.config.sasrec.dim + "; bandit has " + D.config.bandit.n_clusters + " arms (collections).", { x: 0.6, y: 6.3, w: 12.1, h: 0.5, fontFace: FONT_B, fontSize: 13, italic: true, color: MUTED, margin: 0, isTextBox: true }); }

  { const s = content("Contextual bandit: LinUCB", "One ridge regression per arm, kept on the GPU as stacked tensors; scoring is a single batched linear solve.");
    card(s, 0.6, 1.5, 6.2, 2.4, { title: "Math", icon: "code", body: ["Per arm a: A_a = lambda I + sum x x^T,  b_a = sum r x", "mu_a(x) = x^T A_a^-1 b_a", "score = mu_a(x) + alpha * sqrt(x^T A_a^-1 x)", "alpha(k) = alpha0 / sqrt(k + 1)"], bsize: 14 });
    card(s, 0.6, 4.1, 6.2, 2.7, { title: "Implementation notes", icon: "gpu", body: ["A: [24, 32, 32] and b: [24, 32] on CUDA, float32", "torch.linalg.solve against [b | X^T] gives mu and variance in one call", "update_batch uses einsum so offline warm-start is one GPU op", "Unit test: equals the closed-form ridge solution to 1e-3"], bsize: 13 });
    const lc = mc.bandit_only;
    stat(s, 7.1, 1.5, 2.7, 1.5, f2(lc.ope_t0.bounce_dr * 100, 1) + "%", "bounce at t=0 (DR)", { fill: BLUE }); stat(s, 10.0, 1.5, 2.7, 1.5, f2(lc.ope_t0.cvr_dr * 100, 2) + "%", "first-session CVR (DR)", { fill: TEAL });
    stat(s, 7.1, 3.2, 2.7, 1.5, Math.round(lc.cum_regret_6000).toLocaleString(), "cumulative regret, 6,000 sessions", { fill: NAVY }); stat(s, 10.0, 3.2, 2.7, 1.5, f2(lc.latency.t0.p99, 1) + " ms", "p99 latency at t=0", { fill: PURPLE });
    s.addText("Weakness: the policy is linear in context, so it cannot follow in-session intent. That is why SASRec takes over from t=1.", { x: 7.1, y: 5.0, w: 5.6, h: 1.4, fontFace: FONT_B, fontSize: 14, italic: true, color: MUTED, margin: 0, isTextBox: true }); }

  { const s = content("Contextual bandit: linear Thompson sampling", "Same statistics as LinUCB, different exploration mechanism.");
    card(s, 0.6, 1.5, 6.2, 2.3, { title: "Math", icon: "code", body: ["Posterior per arm: N(A^-1 b, v^2 A^-1), v = 0.5", "Draw theta_a via Cholesky of A^-1; score = x^T theta_a", "Exploration comes from sampling noise, not an explicit bonus"], bsize: 14 });
    card(s, 0.6, 4.0, 6.2, 2.8, { title: "How it behaves here", icon: "dice", body: ["Per-request randomness: the same context can get different slates", "Lower cumulative regret than random, but worse than LinUCB (" + Math.round(mc.thompson.cum_regret_6000).toLocaleString() + " vs " + Math.round(mc.bandit_only.cum_regret_6000).toLocaleString() + ")", "On zero-click landing (F1) it picks off-intent categories more often: mean intent share " + f2(mc.thompson.flows.F1.mean_intent_share) + " vs " + f2(mc.bandit_only.flows.F1.mean_intent_share)], bsize: 13 });
    s.addChart(pres.charts.BAR, [{ name: "Cumulative regret", labels: ["Random", "Thompson", "LinUCB"], values: [mc.random.cum_regret_6000, mc.thompson.cum_regret_6000, mc.bandit_only.cum_regret_6000] }],
      Object.assign(chartBase("Cumulative regret, 6,000 simulated sessions (lower is better)"), { x: 7.1, y: 1.5, w: 5.6, h: 5.3, barDir: "col", chartColors: [GRAY, PURPLE, BLUE], showLegend: false, showValue: true, dataLabelFormatCode: "#,##0", dataLabelPosition: "outEnd", valAxisMinVal: 0 })); }

  { const s = content("SASRec: the session transformer", "Causal self-attention over the last 20 events; the last position is the intent vector.");
    const bx = (y, t, fill) => { s.addShape(pres.shapes.RECTANGLE, { x: 0.8, y, w: 5.4, h: 0.62, fill: { color: fill }, line: { color: fill, width: 0 } }); s.addText(t, { x: 0.8, y, w: 5.4, h: 0.62, fontFace: FONT_B, fontSize: 13, bold: true, color: fill === AMBER || fill === SOFT ? INK : WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true }); };
    bx(1.5, "u_t  (intent vector, 64-d) = hidden state at last position", AMBER); bx(2.25, "LayerNorm", GRAY); bx(3.0, "2 x [ causal multi-head attention (2 heads) + feed-forward ]", TEAL);
    bx(3.75, "sum:  item content + ID emb | action emb | position | time delta", NAVY); bx(4.5, "events: (item, action, time delta) x last 20, left-padded", SOFT);
    s.addText("Inputs", { x: 0.8, y: 5.3, w: 5.4, h: 0.3, fontFace: FONT_B, fontSize: 13, bold: true, color: NAVY, margin: 0, isTextBox: true });
    s.addText("Actions: view, dwell_10s, quick_add, filter_click. Padding rows never become NaN (diagonal always visible).", { x: 0.8, y: 5.6, w: 5.4, h: 0.9, fontFace: FONT_B, fontSize: 12.5, color: INK, margin: 0, isTextBox: true });
    const hist = D.training.history; const last = hist[hist.length - 1];
    stat(s, 6.6, 1.5, 2.9, 1.4, pct(ranking["sasrec_next_item_HR@10"]), "HR@10 next item (test)", { fill: TEAL }); stat(s, 9.8, 1.5, 2.9, 1.4, pct(ranking["sasrec_next_item_NDCG@10"]), "NDCG@10 next item", { fill: NAVY });
    fitImg(s, viz[0], 6.6, 3.1, 6.1, 2.5, { alt: "SASRec training curves" });
    s.addText("Trained " + hist.length + " epochs in " + f2(D.training.train_seconds, 0) + " s on the GPU (bf16); final loss " + f2(last.loss, 2) + ". Only ~2.7k sessions have enough events, so absolute accuracy is modest (ceiling ~13% with ~52 items per sub-category).", { x: 6.6, y: 5.7, w: 6.1, h: 1.1, fontFace: FONT_B, fontSize: 12.5, color: MUTED, margin: 0, isTextBox: true }); }

  { const s = content("Retrieval and the hybrid reranker", "Retrieval gets candidates; the reranker decides the final order and enforces the business rules.");
    card(s, 0.6, 1.4, 4.0, 2.3, { title: "Vector retrieval", icon: "search", body: ["Item table = content projection + learned ID embedding", "Exact inner product, top-50", "FAISS-GPU if available; here a torch-CUDA kernel (" + ev.index_backend + ")", "Hot-add without rebuild"], bsize: 12.5 });
    card(s, 4.8, 1.4, 4.0, 2.3, { title: "Hybrid score", icon: "layers", body: ["z(SASRec) + 0.5 z(bandit mean)", "+ 0.45 * alpha(k)/alpha0 * z(sqrt var)", "+ cold-SKU exposure bonus", "alpha decays with in-session step"], bsize: 12.5 });
    card(s, 9.0, 1.4, 3.7, 2.3, { title: "MMR + guardrail", icon: "shield", body: ["MMR lambda 0.7 penalises near-duplicates and repeated sub-categories", "Swap rule: top 6 must hold >= 3 sub-categories"], bsize: 12.5 });
    tbl(s, ["Policy", "Slates with >= 3 sub-categories above fold", "Mean sub-categories above fold"], POL_ORDER.map((k) => [lbl(k), { text: pct(mc[k].ranking.pct_slates_ge3_subcats, 0), options: { bold: k === "sasrec_only", color: k === "sasrec_only" ? CORAL : INK } }, f2(mc[k].ranking.mean_subcats_above_fold, 2)]),
      { y: 3.95, colW: [3.6, 5.0, 3.5], fontSize: 11, rowH: 0.3 });
    s.addText("Guardrail effect: SASRec-only ranks well but " + pct(1 - mc.sasrec_only.ranking.pct_slates_ge3_subcats, 0) + " of its slates violate the 3-sub-category rule; every policy that uses the reranker satisfies it 100% of the time.", { x: 0.6, y: 6.5, w: 12.1, h: 0.5, fontFace: FONT_B, fontSize: 12.5, italic: true, color: MUTED, margin: 0, isTextBox: true }); }

  { const s = content("Baselines and how cold start is handled across policies", "Baselines make the gains interpretable.");
    tbl(s, ["Policy", "How it ranks", "What it cannot do"], [["Random", "10 random unseen items", "Any personalisation; 1/8 chance of the right category"], ["Popularity", "Top-10 popular unseen items (also SASRec's t=0 fallback)", "Use context or events; ignores new SKUs' popularity prior"],
      ["LinUCB bandit", "Context -> collections; same slate logic at every step", "React to in-session behaviour"], ["Thompson sampling", "Same, with posterior sampling", "Stable slates; follow intent"], ["SASRec only", "Top-10 by u_t when events exist; popularity at t=0", "Diversity guarantee; exploration; cold SKUs"], ["Hybrid (production)", "All components + MMR + guardrail + cold floor", "Beat SASRec on raw HR@10 (it trades accuracy for diversity)"]],
      { colW: [2.4, 5.2, 4.5], fontSize: 12.5, rowH: 0.62, firstBold: true });
    s.addText("Logging policy (data generation): 55% softmax over a noisy belief + 45% uniform. Mixing in uniform exploration gives every arm support so OPE weights stay bounded; an earlier near-deterministic logger made the learned bandit worse than random.", { x: 0.6, y: 5.9, w: 12.1, h: 0.9, fontFace: FONT_B, fontSize: 13, color: INK, margin: 0, isTextBox: true }); }

  // ============================================================ SECTION 4 OVERALL RESULTS
  section(4, "Overall results", "Offline evidence: off-policy evaluation, ranking quality, regret and latency");
  { const s = content("Overall scorecard", "Hybrid is the production policy; everything else is reference.");
    stat(s, 0.6, 1.5, 2.9, 1.6, pct(ope.policies["LinUCB bandit (t=0)"].bounce_rate.DR), "bounce, LinUCB t=0 (DR); logging " + pct(ope.logging_policy.bounce_rate), { fill: NAVY });
    stat(s, 3.7, 1.5, 2.9, 1.6, pct(ope.policies["LinUCB bandit (t=0)"].cvr.DR, 2), "first-session CVR (DR); logging " + pct(ope.logging_policy.cvr, 2), { fill: TEAL });
    stat(s, 6.8, 1.5, 2.9, 1.6, pct(ranking["sasrec_next_item_HR@10"]), "SASRec next-item HR@10", { fill: BLUE }); stat(s, 9.9, 1.5, 2.8, 1.6, pct(ranking.catalog_coverage, 0), "catalog coverage of hybrid slates", { fill: PURPLE });
    stat(s, 0.6, 3.35, 2.9, 1.6, f2(ranking.intra_list_diversity, 2), "intra-list diversity (1 = all different)", { fill: "2B3F63" }); stat(s, 3.7, 3.35, 2.9, 1.6, pct(ranking.pct_slates_ge3_subcats, 0), "slates with >= 3 sub-categories above fold", { fill: "2B3F63" });
    stat(s, 6.8, 3.35, 2.9, 1.6, f2(ev.latency.hybrid_sasrec_bandit.total.p99, 1) + " ms", "p99 total, hybrid stage", { fill: "2B3F63" }); stat(s, 9.9, 3.35, 2.8, 1.6, D.training.best_val_ndcg10 ? f2(D.training.train_seconds, 0) + " s" : "-", "SASRec training time (RTX 3090)", { fill: "2B3F63" });
    bullets(s, ["Data: " + D.data.n_items.toLocaleString() + " SKUs, " + D.data.n_sessions.toLocaleString() + " sessions, test split " + ope.n_test.toLocaleString() + " sessions; synthetic, seed " + D.config.seed, "OPE uses exact logged propensities, weight clipping 20 and bootstrap CIs; DR agrees with the simulator's ground truth"], 0.6, 5.3, 12.1, 1.4, { size: 14 }); }

  { const s = content("Off-policy evaluation of the t = 0 policies", "OPE answers: what would have happened if we had served this policy, using only logged data?");
    const names = Object.keys(ope.policies);
    s.addChart(pres.charts.BAR, ["IPS", "SNIPS", "DR"].map((e) => ({ name: e, labels: ["Logging"].concat(names.map((n) => n.replace(" (t=0)", "").replace(" (non-contextual)", ""))), values: [ope.logging_policy.bounce_rate].concat(names.map((n) => ope.policies[n].bounce_rate[e])) })),
      Object.assign(chartBase("Bounce rate by estimator (lower is better; logging = observed)"), { x: 0.6, y: 1.45, w: 6.2, h: 3.4, barDir: "col", chartColors: [GRAY, BLUE, TEAL], showLegend: true, legendPos: "b", valAxisMinVal: 0.5, valAxisMaxVal: 1.0, valAxisLabelFormatCode: "0%" }));
    s.addChart(pres.charts.BAR, ["IPS", "SNIPS", "DR"].map((e) => ({ name: e, labels: ["Logging"].concat(names.map((n) => n.replace(" (t=0)", "").replace(" (non-contextual)", ""))), values: [ope.logging_policy.cvr].concat(names.map((n) => ope.policies[n].cvr[e])) })),
      Object.assign(chartBase("First-session CVR by estimator (higher is better)"), { x: 6.9, y: 1.45, w: 5.8, h: 3.4, barDir: "col", chartColors: [GRAY, BLUE, TEAL], showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisLabelFormatCode: "0.0%" }));
    tbl(s, ["Policy", "Bounce DR", "95% CI (DR)", "Simulated truth", "CVR DR", "ESS"], names.map((n) => { const p = ope.policies[n]; return [n, f2(p.bounce_rate.DR, 3), "[" + f2(p.bounce_rate.ci95.DR[0], 3) + ", " + f2(p.bounce_rate.ci95.DR[1], 3) + "]", f2(p.simulated_true_bounce_rate, 3), f2(p.cvr.DR, 4), String(Math.round(p.bounce_rate.ess))]; }),
      { y: 5.0, colW: [3.2, 1.6, 2.4, 1.9, 1.5, 1.5], fontSize: 12, rowH: 0.34 }); }

  { const s = content("Ranking quality and exploration efficiency", "SASRec-only is the most accurate ranker, the hybrid gives some accuracy back for diversity.");
    s.addChart(pres.charts.BAR, [{ name: "HR@10", labels: POL_ORDER.map(lbl), values: POL_ORDER.map((k) => mc[k].ranking["hybrid_slate_HR@10"]) }],
      Object.assign(chartBase("Next-item HR@10 on test sessions with >= 3 events (slate from each policy)"), { x: 0.6, y: 1.45, w: 6.6, h: 3.6, barDir: "bar", chartColors: POL_ORDER.map((k) => POL[k]), showLegend: false, showValue: true, dataLabelFormatCode: "0.0%", valAxisLabelFormatCode: "0%", dataLabelPosition: "outEnd", valAxisMinVal: 0 }));
    s.addChart(pres.charts.BAR, [{ name: "NDCG@10", labels: POL_ORDER.map(lbl), values: POL_ORDER.map((k) => mc[k].ranking["hybrid_slate_NDCG@10"]) }],
      Object.assign(chartBase("NDCG@10"), { x: 7.3, y: 1.45, w: 5.4, h: 3.6, barDir: "bar", chartColors: POL_ORDER.map((k) => POL[k]), showLegend: false, showValue: true, dataLabelFormatCode: "0.0%", valAxisLabelFormatCode: "0%", dataLabelPosition: "outEnd", valAxisMinVal: 0 }));
    tbl(s, ["Policy", "Catalog coverage", "Intra-list diversity", "Mean sub-cats above fold"], POL_ORDER.map((k) => [lbl(k), pct(mc[k].ranking.catalog_coverage, 0), f2(mc[k].ranking.intra_list_diversity, 2), f2(mc[k].ranking.mean_subcats_above_fold, 2)]), { y: 5.2, colW: [4.0, 2.7, 2.7, 2.7], fontSize: 11.5, rowH: 0.27 }); }

  { const s = content("Latency: serving budget and where the time goes", "Median stage cost is ~10 ms end to end; the API budget is 50 ms.");
    const comps = ["context_encode", "bandit", "sasrec", "retrieve", "rerank"]; const L = ev.latency;
    s.addChart(pres.charts.BAR, ["zero_click_bandit", "hybrid_sasrec_bandit"].map((st, i) => ({ name: i ? "Hybrid stage (t>=1)" : "Zero-click (t=0)", labels: comps.concat(["total"]), values: comps.concat(["total"]).map((c) => L[st][c].p50) })),
      Object.assign(chartBase("p50 latency by component (ms)"), { x: 0.6, y: 1.45, w: 6.4, h: 3.8, barDir: "col", chartColors: [BLUE, AMBER], showLegend: true, legendPos: "b", showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", valAxisMinVal: 0 }));
    tbl(s, ["Policy", "t=0 p50 / p99", "2 events p50 / p99"], POL_ORDER.map((k) => [lbl(k), f2(mc[k].latency.t0.p50, 1) + " / " + f2(mc[k].latency.t0.p99, 1) + " ms", f2(mc[k].latency.t2.p50, 1) + " / " + f2(mc[k].latency.t2.p99, 1) + " ms"]), { x: 7.3, y: 1.5, w: 5.4, colW: [2.2, 1.6, 1.6], fontSize: 11.5, rowH: 0.42 });
    bullets(s, ["Bandit scoring is ~2 ms (one batched solve)", "SASRec forward is ~3 ms; retrieval is under 1 ms for 2,500 items", "Measured after 40 warm-up calls; first call on a cold GPU is slower", "Hybrid costs more than baselines because of MMR and bandit scoring: the price of the guardrail"], 7.3, 4.65, 5.4, 2.2, { size: 13 }); }

  { const s = content("Training, regret and what the embeddings look like", "Supporting evidence for the models behind the numbers.");
    fitImg(s, viz[2], 0.6, 1.45, 6.1, 2.6, { alt: "bandit regret and decay" }); fitImg(s, viz[1], 6.9, 1.45, 5.8, 2.6, { alt: "OPE comparison" });
    fitImg(s, viz[3], 0.6, 4.2, 6.1, 2.7, { alt: "embedding projections" }); fitImg(s, viz[4], 6.9, 4.2, 5.8, 2.7, { alt: "attention heatmap" }); }

  // ============================================================ SECTION 5 COMPARISON
  section(5, "Model comparison across the flows", "Six policies run through the same ten visitor journeys, plus the offline metrics");
  { const s = content("How the comparison is made", "Same journeys, same visitor behaviour, only the ranking policy changes.");
    card(s, 0.6, 1.5, 6.0, 5.3, { title: "Protocol", icon: "flask", body: ["Policies: Random, Popularity, LinUCB, Thompson, SASRec-only, Hybrid", "Journeys: 5 flows x 2 examples (10 scripted visitors)", "At each stage the visitor acts on the best intent match in the feed; if none, navigates via search (counted as a miss)", "Bandit state restored after each run, so policies do not influence each other", "Cold-start floor applies only to the hybrid policy", "Offline: next-item HR/NDCG, coverage, diversity, p50/p99 latency per policy; OPE and regret from the evaluation run"], bsize: 13.5 });
    tbl(s, ["Metric", "Meaning"], [["Mean intent share", "Share of the 10 feed items in the intent category, averaged over stages"], ["Final intent share", "Same, at the last stage"], ["Feed-pick rate", "Share of steps where the target was in the feed (no search needed)"], ["Sub-cats above fold", "Distinct sub-categories in top 6"], ["ILD", "Intra-list diversity: 1 - mean pairwise cosine"], ["HR@10 / NDCG@10", "Held-out next item in top-10 / rank-discounted"]], { x: 6.9, y: 1.5, w: 5.8, colW: [2.0, 3.8], fontSize: 11.5, rowH: 0.62, firstBold: true }); }

  { const s = content("All models, all journeys: overall comparison", "Best value in each column is highlighted.");
    const cols = [["mean_intent_share", "Mean intent share", 1], ["final_intent_share", "Final intent share", 1], ["feed_pick_rate", "Feed-pick rate", 1], ["subcats_above_fold", "Sub-cats fold", 1], ["ild", "ILD", 1]];
    const best = {}; cols.forEach(([k]) => { best[k] = Math.max(...POL_ORDER.map((p) => mc[p].overall[k])); });
    const bestHR = Math.max(...POL_ORDER.map((p) => mc[p].ranking["hybrid_slate_HR@10"])), bestN = Math.max(...POL_ORDER.map((p) => mc[p].ranking["hybrid_slate_NDCG@10"]));
    const cell = (t, isBest) => ({ text: t, options: isBest ? { bold: true, fill: { color: "CFF1EC" } } : {} });
    tbl(s, ["Policy"].concat(cols.map((c) => c[1])).concat(["HR@10", "NDCG@10", "p99 ms (2 ev)", "Bounce DR t=0"]),
      POL_ORDER.map((p) => [lbl(p)].concat(cols.map(([k]) => cell(f2(mc[p].overall[k], 2), mc[p].overall[k] === best[k]))).concat([cell(pct(mc[p].ranking["hybrid_slate_HR@10"]), mc[p].ranking["hybrid_slate_HR@10"] === bestHR), cell(pct(mc[p].ranking["hybrid_slate_NDCG@10"]), mc[p].ranking["hybrid_slate_NDCG@10"] === bestN), f2(mc[p].latency.t2.p99, 1), mc[p].ope_t0 && mc[p].ope_t0.bounce_dr ? pct(mc[p].ope_t0.bounce_dr) : "n/a"])),
      { y: 1.4, colW: [2.6, 1.05, 1.05, 1.0, 0.95, 0.65, 0.8, 0.9, 1.05, 1.1], fontSize: 11, rowH: 0.5, firstBold: true });
    bullets(s, ["Hybrid wins what the visitor feels: intent share and feed-pick rate. SASRec-only wins raw accuracy (HR@10, NDCG@10).", "Bounce DR is defined at t=0 only; the hybrid shares LinUCB's slate there. SASRec has no t=0 signal, so n/a.", "Random and popularity are cheap (about 1 ms) but never follow intent."], 0.6, 5.65, 12.1, 1.3, { size: 13 }); }

  { const s = content("Comparison by flow: mean intent share", "Hybrid is first or second in four of five flows; SASRec-only is strongest on cart-to-purchase (F3).");
    s.addChart(pres.charts.BAR, POL_ORDER.map((k) => ({ name: lbl(k), labels: Object.keys(FLOW_SHORT).map((f) => f + " " + FLOW_SHORT[f]), values: Object.keys(FLOW_SHORT).map((f) => mc[k].flows[f].mean_intent_share) })),
      Object.assign(chartBase("Mean intent-category share of the feed over the stages of each flow"), { x: 0.6, y: 1.45, w: 12.1, h: 4.1, barDir: "col", chartColors: POL_ORDER.map((k) => POL[k]), showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", catAxisLabelFontSize: 11 }));
    const wins = Object.keys(FLOW_SHORT).map((f) => { const sc = POL_ORDER.map((k) => [k, mc[k].flows[f].mean_intent_share]).sort((a, b) => b[1] - a[1]); return f + ": " + lbl(sc[0][0]) + " (" + f2(sc[0][1]) + "), then " + lbl(sc[1][0]) + " (" + f2(sc[1][1]) + ")"; });
    bullets(s, wins, 0.6, 5.65, 12.1, 1.3, { size: 12.5, gap: 2 }); }

  { const s = content("Policy x flow matrix", "Darker teal = higher mean intent share. Numbers are means over the two examples of each flow.");
    const all = POL_ORDER.flatMap((k) => Object.keys(FLOW_SHORT).map((f) => mc[k].flows[f].mean_intent_share)); const lo = Math.min(...all), hi = Math.max(...all);
    tbl(s, ["Policy"].concat(Object.keys(FLOW_SHORT).map((f) => f + " " + FLOW_SHORT[f])).concat(["All 10"]),
      POL_ORDER.map((k) => [lbl(k)].concat(Object.keys(FLOW_SHORT).map((f) => ({ text: f2(mc[k].flows[f].mean_intent_share), options: { fill: { color: heat(mc[k].flows[f].mean_intent_share, lo, hi) }, align: "center" } }))).concat([{ text: f2(mc[k].overall.mean_intent_share), options: { bold: true, fill: { color: heat(mc[k].overall.mean_intent_share, lo, hi) }, align: "center" } }])),
      { y: 1.4, colW: [2.9, 1.5, 1.5, 1.5, 1.5, 1.7, 1.5], fontSize: 13, rowH: 0.5, firstBold: true, zebra: false });
    s.addText("Feed-pick rate (share of steps served directly by the feed)", { x: 0.6, y: 4.95, w: 8, h: 0.35, fontFace: FONT_B, fontSize: 14, bold: true, color: NAVY, margin: 0, isTextBox: true });
    tbl(s, ["Policy"].concat(Object.keys(FLOW_SHORT)).concat(["All"]), POL_ORDER.filter((k) => ["random", "bandit_only", "sasrec_only", "hybrid"].includes(k)).map((k) => [lbl(k)].concat(Object.keys(FLOW_SHORT).map((f) => f2(mc[k].flows[f].feed_pick_rate))).concat([f2(mc[k].overall.feed_pick_rate)])), { y: 5.35, colW: [2.9, 1.5, 1.5, 1.5, 1.5, 1.7, 1.5], fontSize: 11, rowH: 0.28 }); }

  { const s = content("Stage-by-stage: how each model follows the visitor", "Intent share at each stage for two journeys; stage 0 is the zero-click feed.");
    const key = (a) => Object.keys(D.stage_series).find((x) => x.startsWith(a));
    const mk = (k, x, y, w, ttl) => { const ser = D.stage_series[k]; const n = Math.max(...Object.values(ser).map((v) => v.length));
      s.addChart(pres.charts.LINE, POL_ORDER.filter((p) => ser[p]).map((p) => ({ name: lbl(p), labels: Array.from({ length: n }, (_, i) => String(i)), values: ser[p] })),
        Object.assign(chartBase(ttl), { x, y, w, h: 4.3, chartColors: POL_ORDER.filter((p) => ser[p]).map((p) => POL[p]), lineSize: 2.5, lineDataSymbolSize: 6, showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", showCatAxisTitle: true, catAxisTitle: "stage (events so far)", catAxisTitleFontSize: 10 })); };
    mk(key("F4|Road"), 0.6, 1.45, 6.0, "F4: Road Shoes -> Smartwatches (shift after stage 3)"); mk(key("F3|Earbuds"), 6.8, 1.45, 5.9, "F3: Earbuds purchase");
    bullets(s, ["Random/Popularity are flat near 0.1; LinUCB cannot react to events, so its curve is context-driven and noisy", "SASRec-only and Hybrid climb after the first events; Hybrid recovers from the F4 shift within one action"], 0.6, 5.95, 12.1, 1.0, { size: 13 }); }

  { const s = content("Where each model wins and loses", "No single model is best on every axis: that is why the production policy is a hybrid.");
    const items = [["Hybrid", TEAL, "Best intent share (" + f2(mc.hybrid.overall.mean_intent_share) + ") and feed-pick rate (" + f2(mc.hybrid.overall.feed_pick_rate) + "); 100% guardrail; only policy that surfaces cold SKUs by design. Costs ~10 ms and gives back some HR@10."],
      ["SASRec only", GOLD, "Best HR@10 / NDCG@10 and strong on cart journeys. But " + pct(1 - mc.sasrec_only.ranking.pct_slates_ge3_subcats, 0) + " of slates break diversity, no t=0 signal, no exploration."],
      ["LinUCB", BLUE, "Best at t=0 (bounce " + pct(mc.bandit_only.ope_t0.bounce_dr) + ") and lowest regret among learners; learns online. Cannot follow in-session intent (mean share " + f2(mc.bandit_only.overall.mean_intent_share) + ")."],
      ["Thompson", PURPLE, "Similar to LinUCB with randomised slates; higher regret (" + Math.round(mc.thompson.cum_regret_6000).toLocaleString() + ") and weaker zero-click lock-in."],
      ["Popularity", GRAY, "About 1 ms, zero personalisation: mean intent share " + f2(mc.popularity.overall.mean_intent_share) + ", at the level of random."],
      ["Random", GRAY, "Floor for every metric (mean intent share " + f2(mc.random.overall.mean_intent_share) + "): useful to show the others are real."]];
    items.forEach((c, i) => card(s, 0.6 + (i % 3) * 4.1, 1.5 + Math.floor(i / 3) * 2.7, 3.9, 2.5, { title: c[0], body: c[2], bsize: 12.5, tcolor: c[1] === GRAY || c[1] === GOLD ? NAVY : c[1] })); }

  { const s = content("Cold-start surfacing and diversity: by model", "A new SKU should be discoverable; the feed should stay diverse. Only the hybrid is designed for both.");
    tbl(s, ["Policy", "F5: cold SKUs surfaced (of 2)", "F5 mean intent share", "Sub-cats above fold (all)", "Slates >= 3 sub-cats", "Bounce DR (t=0)", "Cum. regret"], POL_ORDER.map((k) => [lbl(k), { text: String(mc[k].flows.F5.cold_surfaced) + " / 2", options: { bold: k === "hybrid" } }, f2(mc[k].flows.F5.mean_intent_share), f2(mc[k].overall.subcats_above_fold), pct(mc[k].ranking.pct_slates_ge3_subcats, 0), mc[k].ope_t0 && mc[k].ope_t0.bounce_dr ? pct(mc[k].ope_t0.bounce_dr) : "n/a", mc[k].cum_regret_6000 ? Math.round(mc[k].cum_regret_6000).toLocaleString() : "n/a"]),
      { colW: [2.5, 2.2, 1.7, 1.7, 1.5, 1.3, 1.2], fontSize: 11.5, rowH: 0.52, firstBold: true });
    card(s, 0.6, 5.3, 12.1, 1.55, { title: "Reading the table", body: "Hybrid is the only policy with a guaranteed exposure path for cold SKUs and a hard diversity rule. Thompson can surface a SKU by chance through sampling noise, which is not a reliable mechanism. Regret and bounce are only defined for the bandit-based policies.", bsize: 13.5 }); }

  { const s = content("Comparison summary across the flow", "One picture for the whole comparison.");
    fitImg(s, viz[6], 0.6, 1.4, 12.1, 4.0, { alt: "model comparison across flows" });
    bullets(s, ["Hybrid: " + f2(mc.hybrid.overall.mean_intent_share) + " mean intent share, " + f2(mc.hybrid.overall.feed_pick_rate) + " feed-pick rate, 100% diversity guardrail", "SASRec-only: " + f2(mc.sasrec_only.overall.mean_intent_share) + ", best HR@10 (" + pct(mc.sasrec_only.ranking["hybrid_slate_HR@10"]) + ") but " + pct(1 - mc.sasrec_only.ranking.pct_slates_ge3_subcats, 0) + " diversity violations", "LinUCB " + f2(mc.bandit_only.overall.mean_intent_share) + " | Thompson " + f2(mc.thompson.overall.mean_intent_share) + " | Popularity " + f2(mc.popularity.overall.mean_intent_share) + " | Random " + f2(mc.random.overall.mean_intent_share)], 0.6, 5.55, 12.1, 1.4, { size: 14 }); }

  // ============================================================ SECTION 6 FLOW / STAGE METRICS
  section(6, "Flow-level and stage-level metrics", "Five flows x two examples: overall, per-flow and per-stage numbers for the hybrid system");
  { const s = content("Overall metrics for all ten journeys", "Hybrid policy. Intent share is the primary metric; sub-category share is capped by MMR on purpose.");
    const rows = []; fl.flows.forEach((f) => f.examples.forEach((e) => { const o = e.overall; rows.push([f.id, e.example, o.outcome.replace(/_/g, " "), f2(o.match_t0) + " -> " + f2(o.match_final), (o.total_shaped_reward >= 0 ? "+" : "") + f2(o.total_shaped_reward), String(o.first_intent_in_fold), f2(o.feed_pick_rate), f2(o.explore_share_t0, 1) + " -> " + f2(o.explore_share_final, 1), f2(o.latency_mean_ms, 1) + " / " + f2(o.latency_max_ms, 1)]); }));
    tbl(s, ["Flow", "Example", "Outcome", "Intent share t0 -> end", "Reward", "1st in fold", "Feed picks", "Explore", "ms mean/max"], rows, { y: 1.45, colW: [0.6, 3.1, 1.9, 1.7, 0.8, 0.8, 0.9, 1.1, 1.2], fontSize: 10.5, rowH: 0.43 });
    s.addText("Across 10 journeys: mean lift +" + (100 * fl.overall.mean_match_lift).toFixed(0) + " pp, " + fl.overall.purchases + " purchases, mean stage latency " + f2(fl.overall.mean_latency_ms, 1) + " ms (max " + f2(fl.overall.max_latency_ms, 1) + " ms), at least " + fl.overall.min_subcats_above_fold + " sub-categories above the fold at every stage.", { x: 0.6, y: 6.45, w: 12.1, h: 0.5, fontFace: FONT_B, fontSize: 13, bold: true, color: NAVY, margin: 0, isTextBox: true }); }

  { const s = content("Flow-level aggregates and trajectories", "Mean of the two examples in each flow.");
    tbl(s, ["Flow", "Intent share t0", "Intent share end", "Lift", "Mean reward", "Mean latency ms", "Min sub-cats fold"], fl.flows.map((f) => [f.id + " " + FLOW_SHORT[f.id], f2(f.aggregate.match_t0), f2(f.aggregate.match_final), f2(f.aggregate.match_lift), f2(f.aggregate.total_shaped_reward), f2(f.aggregate.latency_mean_ms, 1), f2(f.aggregate.min_subcats_above_fold, 1)]), { y: 1.45, colW: [3.0, 1.6, 1.6, 1.2, 1.5, 1.8, 1.4], fontSize: 12.5, rowH: 0.42, firstBold: true });
    fitImg(s, viz[5], 0.6, 4.2, 12.1, 2.7, { alt: "flows intent match trajectories" }); }

  const FLOW_NOTES = {
    F1: ["One click moves the intent category from 10-20% of the feed to 100%.", "Both visitors are served from the feed (feed-pick rate 1.0): zero-click context was enough to get a relevant item in the top 10.", "Exploration share falls and alpha decays from 0.30 as soon as the first event arrives."],
    F2: ["Serums starts at 0.80 intent share (context already pointed at Beauty) and locks in to 1.00.", "Trail shoes is the weakest journey: the bandit and SASRec rarely surface Footwear; the visitor had to search 3 of 4 times.", "SASRec is weak on rarer sub-categories (small training set)."],
    F3: ["Purchase journey earns +1.40 (profit-weighted purchase); the abandon journey ends at -0.40 after a bounce.", "Intent share climbs 0.30 to 0.60 and 0.00 to 0.60 as events accumulate.", "The bandit receives the negative reward on the abandoned arm."],
    F4: ["After the shift (filter click on a new category) the new intent reaches 40% of the feed within one action in both examples.", "SASRec's recent-event focus plus decaying alpha allows re-targeting; Road Shoes -> Smartwatches ends at 0.80.", "Sub-category share stays low because MMR spreads the slate."],
    F5: ["Both new SKUs are in the feed from the first stage (exposure floor) and convert: purchase and add-to-cart.", "LLM tags (e.g. trail running, lightweight shoes) fed the embedding; no retraining or index rebuild.", "Intent share still rises 0.10 to 0.50 and 0.80 to 1.00."] };
  fl.flows.forEach((f, fi) => {
    const s = content(f.id + "  " + f.title, f.description);
    const exs = f.examples; const n = Math.max(...exs.map((e) => e.stages.length));
    s.addChart(pres.charts.LINE, exs.map((e) => ({ name: e.example, labels: Array.from({ length: n }, (_, i) => String(i)), values: e.stages.map((x) => x.cat_match).concat(Array(n - e.stages.length).fill(null)) })).concat(exs.map((e) => ({ name: e.example + " (explore share)", labels: Array.from({ length: n }, (_, i) => String(i)), values: e.stages.map((x) => x.n_explore / 10).concat(Array(n - e.stages.length).fill(null)) }))),
      Object.assign(chartBase("Intent share (solid) and explore share (lighter) by stage"), { x: 0.6, y: 1.45, w: 6.0, h: 3.3, chartColors: [BLUE, AMBER, "9DB8F2", "F8D3A0"], lineSize: 2.5, lineDataSymbolSize: 6, showLegend: true, legendPos: "b", legendFontSize: 9, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", showCatAxisTitle: true, catAxisTitle: "stage", catAxisTitleFontSize: 10 }));
    bullets(s, FLOW_NOTES[f.id], 0.6, 4.95, 6.0, 2.0, { size: 12.5, gap: 4 });
    exs.forEach((e, i) => { const o = e.overall, x = 6.9, y = 1.45 + i * 2.75;
      s.addShape(pres.shapes.RECTANGLE, { x, y, w: 5.8, h: 2.6, fill: { color: LIGHT }, line: { color: SOFT, width: 0.75 }, shadow: sh() });
      s.addText(e.example, { x: x + 0.15, y: y + 0.08, w: 5.5, h: 0.35, fontFace: FONT_B, fontSize: 14, bold: true, color: NAVY, margin: 0, isTextBox: true });
      const m = [[o.outcome.replace(/_/g, " "), "outcome"], [f2(o.match_t0) + " -> " + f2(o.match_final), "intent share"], [(o.total_shaped_reward >= 0 ? "+" : "") + f2(o.total_shaped_reward), "shaped reward"], [f2(o.latency_mean_ms, 1) + " ms", "mean latency"], ["stage " + o.handoff_stage, "SASRec hand-off"], [f2(o.feed_pick_rate), "feed-pick rate"]];
      m.forEach((c, j) => { const cx = x + 0.15 + (j % 3) * 1.85, cy = y + 0.55 + Math.floor(j / 3) * 1.0;
        s.addText(c[0], { x: cx, y: cy, w: 1.75, h: 0.55, fontFace: FONT_H, fontSize: c[0].length > 12 ? 13 : 17, bold: true, color: TEAL, valign: "middle", margin: 0, isTextBox: true, fit: "shrink" });
        s.addText(c[1], { x: cx, y: cy + 0.55, w: 1.75, h: 0.3, fontFace: FONT_B, fontSize: 11, color: MUTED, margin: 0, isTextBox: true }); }); }); });

  { const s = content("Stage-level view: one journey in full (F3, earbuds purchase)", "Every stage records the same metrics; the appendix has all ten journeys.");
    const e = fl.flows[2].examples[0];
    tbl(s, ["Stage", "Action", "Feed shown (policy stage)", "Intent share", "Sub share", "1st match rank", "Sub-cats fold", "Explore / exploit", "alpha", "Reward", "Latency ms"], e.stages.map((x) => [String(x.stage), x.action, x.stage_name.replace(/_/g, " "), f2(x.cat_match), f2(x.sub_match), x.first_match_rank == null ? "-" : String(x.first_match_rank), String(x.subcats_above_fold), x.n_explore + " / " + x.n_exploit, f2(x.alpha), f2(x.reward), f2(x.lat_total, 1)]),
      { colW: [0.6, 1.2, 2.3, 0.9, 0.9, 0.9, 0.9, 1.2, 0.7, 0.8, 1.0], fontSize: 11.5, rowH: 0.5 });
    bullets(s, ["Stage 0 is the bandit slate (explore 4 / exploit 6); from stage 1 SASRec drives retrieval and alpha shrinks", "Intent share doubles after the first events and stays above 0.6", "Each action is the next step of the script: click, dwell, add to cart, purchase", "Latency per stage stays near 10 ms"], 0.6, 4.65, 12.1, 2.2, { size: 14 }); }

  // ============================================================ SECTION 7 STORY
  section(7, "Scenarios as a story", "One product team, one week: follow the Streamlit workbench from a TikTok visitor's first second to the merchandiser's dashboard");
  const story = (title, scene, shot, points, crop) => { const s = content(title, scene);
    const box = fitImg(s, shot, 0.6, 1.4, 7.3, 5.55, { alt: title + " (Streamlit screenshot)", shadow: true });
    s.addShape(pres.shapes.RECTANGLE, { x: 8.2, y: 1.4, w: 4.5, h: 5.55, fill: { color: LIGHT }, line: { color: SOFT, width: 0.75 } });
    s.addText(scene, { x: 8.4, y: 1.55, w: 4.1, h: 1.7, fontFace: FONT_H, fontSize: 15, italic: true, color: NAVY, valign: "top", margin: 0, isTextBox: true });
    bullets(s, points, 8.4, 3.35, 4.1, 3.5, { size: 12.5, gap: 5 }); return s; };
  { const s = content("The cast", "Four people, one system.");
    const c = [["Maya, the visitor", "Arrives from a TikTok influencer drop on an iPhone at 9 pm. Has never visited. Wants to browse, not to sign up.", "user"], ["Ravi, the merchandiser", "Launches a new trail runner today and needs it seen by the right shoppers, fast.", "tag"], ["Dana, the growth analyst", "Must prove the new feed beats the old one before it ships: bounce, CVR, diversity.", "chart"], ["Sam, the ML engineer", "Tunes exploration, watches latency, and keeps the GPU path under the budget.", "gpu"]];
    c.forEach((x, i) => card(s, 0.6 + (i % 2) * 6.15, 1.5 + Math.floor(i / 2) * 2.7, 5.95, 2.5, { title: x[0], icon: x[2], body: x[1], bsize: 14.5 })); }
  story("Scene 1: Maya lands, and we know almost nothing", "Maya taps a TikTok link. No profile, no events. The bandit sees only the arrival context.", shots[1], ["Tab 1 loads the t=0 feed in " + f2(fl.flows[0].examples[0].stages[0].lat_total, 1) + " ms", "Stage: zero_click_bandit; alpha(k) = 0.30", "Each card shows explore/exploit tag and propensity", "At least 3 sub-categories in the first 6 slots"]);
  story("Scene 2: Maya clicks, and the feed follows her", "She clicks, dwells, adds to cart. After each action the feed re-ranks and the bandit learns.", shots[2], ["Stage switches to hybrid_sasrec_bandit after the first event", "Attention heatmap shows which earlier events drive the intent vector", "Alpha shrinks; explore share falls", "'Explain intent' asks qwen3-vl for a merchandiser-friendly rationale"]);
  story("Scene 3: Sam tunes exploration and rewards", "Sam moves sliders to see UCB bounds, MMR lambda and reward weights react in real time.", shots[3], ["UCB confidence bounds per collection for the current context", "Slate preview with alpha0 and lambda overrides", "Online simulation: a fresh bandit with the chosen reward weights learns from simulated visitors", "Cumulative reward and regret chart"]);
  story("Scene 4: Ravi launches a brand-new SKU", "A trail runner with zero history is submitted; the LLM tags it, the index grows by one, and probe feeds show where it appears.", shots[4], ["qwen3-vl returns intent tags and occasions", "Hot-added to the index, no retraining", "30 probe sessions: it appears only where the intent matches", "Exposure floor guarantees a slot until 30 impressions"]);
  story("Scene 5: Dana proves the lift before launch", "OPE replays logged traffic against the new policy: bounce down, CVR up, without risking real visitors.", shots[5], ["IPS, SNIPS and DR with bootstrap CIs and effective sample size", "Simulated ground truth agrees with DR (" + f2(ope.policies["LinUCB bandit (t=0)"].simulated_true_bounce_rate, 3) + " vs " + f2(ope.policies["LinUCB bandit (t=0)"].bounce_rate.DR, 3) + ")", "Ranking, coverage and regret tables", "All plots from outputs/visualizations"]);
  story("Scene 6: Sam checks the GPU and the artifacts", "Telemetry tab: CUDA memory, latency percentiles, a benchmark button and a browser for every output file.", shots[6], ["Device RTX 3090, " + ev.index_backend + " index", "p50/p95/p99 per component, both stages", "Live latency histogram from served requests", "Inspect any JSON, CSV, log or image in outputs/"]);
  story("Scene 7: The ten journeys, side by side", "Tab 6 replays five flows with two visitors each and records metrics at every stage and overall.", shots[7], ["Overall table for all journeys", "Intent-share trajectories by flow", "Detail view per flow with stage tables and explore/exploit curves", "Bandit state is restored after every run"]);
  story("Scene 8: Purchase vs. abandoned cart (F3)", "Same funnel, two endings. The bandit receives +1.40 for the earbuds purchase and -0.40 when the yoga-mat cart is abandoned.", shots[10], ["Reward shaping visible stage by stage", "Intent share rises as events accumulate", "Latency stays near 10 ms", "Outcome labels: first-session purchase vs cart-abandon bounce"]);
  story("Scene 9: The visitor changes their mind (F4)", "After three footwear actions, the visitor filters for smartwatches. How fast does the feed follow?", shots[11], ["Recovery: new intent reaches 40% of the feed within " + fl.flows[3].examples.map((e) => e.overall.shift_recovery_actions).join(" and ") + " action(s)", "Alpha has decayed, so the feed is not stuck in exploration", "Sub-category share stays low by design (MMR)", "Catalog navigation counts as a miss in feed-pick rate"]);
  story("Scene 10: A new product finds its audience (F5)", "Ravi's trail runner and a vitamin-C serum are ingested live; matching visitors see them and buy.", shots[12], ["SKU ingestion details at the top of each example", "cold_rank column shows its position in the feed", "Outcomes: purchase and add-to-cart", "Without the exposure floor, discovery was unreliable"]);
  story("Epilogue: the API behind the story", "Everything Maya, Ravi, Dana and Sam used is one REST API with Swagger documentation.", shots[0], ["Six endpoints, try-it-out in the browser", "Validation errors return 400 with details", "Same pipeline code serves UI, tests and flows", "X-Response-Time-ms on every response"]);

  // ============================================================ SECTION 8 CONCLUSION
  section(8, "Conclusions", "What the evidence supports, what it does not, and what comes next");
  { const s = content("Limitations and honest caveats", "These are as important as the headline numbers.");
    const c = [["Synthetic data", "All lifts depend on the simulator's click model. Use them for relative comparison, not as production forecasts.", "warn"], ["Small SASRec training set", "Only ~2.7k engaged sessions; HR@10 is " + pct(ranking["sasrec_next_item_HR@10"]) + " against a ~13% ceiling. Rare sub-categories are weak (F2 trail shoes).", "brain"],
      ["OPE scope", "OPE covers only the t=0 arm decision. The t>=1 hybrid is judged by ranking and scripted journeys, not by OPE.", "flask"], ["Linear bandit", "Cannot capture interactions: the bandit leaves headroom (oracle bounce ~0.41 vs " + pct(ope.policies["LinUCB bandit (t=0)"].simulated_true_bounce_rate, 0) + ").", "chart"],
      ["No FAISS-GPU on Windows", "Exact torch-CUDA search is used; fine at 2,500 items, would need FAISS-GPU or IVF at millions.", "gpu"], ["Scripted visitors", "Flows use a deterministic visitor, not real behaviour. Two examples per flow show mechanisms, not statistics.", "user"]];
    c.forEach((x, i) => card(s, 0.6 + (i % 3) * 4.1, 1.5 + Math.floor(i / 3) * 2.7, 3.9, 2.5, { title: x[0], icon: x[2], body: x[1], bsize: 12.5 })); }
  { const s = content("Next steps", "Ordered by expected value and risk.");
    tbl(s, ["Priority", "Step", "Why"], [["1", "Shadow-test on real traffic with logged propensities", "Replace simulator evidence; validate OPE vs A/B"], ["2", "Richer SASRec training data and sub-category-aware loss", "Fix weak journeys like F2 trail shoes"], ["3", "Neural / feature-crossed bandit (or LinUCB on SASRec features)", "Close the gap to the oracle bounce rate"],
      ["4", "FAISS-GPU or IVF index on Linux", "Scale beyond a few thousand SKUs"], ["5", "Cold-SKU exposure budget as a managed parameter", "Control cost vs discovery per category"], ["6", "Real-time Redis session store", "Multi-instance serving"]], { colW: [1.1, 6.1, 4.9], fontSize: 13.5, rowH: 0.62, firstBold: true }); }
  { const s = pres.addSlide({ masterName: "TITLE_DARK" }); slideNo++; SECTION = "Conclusions";
    s.addText("Key takeaways", { x: 0.9, y: 0.9, w: 11, h: 0.8, fontFace: FONT_H, fontSize: 40, bold: true, color: WHITE, margin: 0, isTextBox: true });
    const t = [["A bandit for the first impression, a transformer for the session.", "Neither alone is enough: LinUCB cannot follow intent, SASRec has nothing to say at t=0."], ["The guardrail is a feature, not a tax.", "It costs HR@10 (" + pct(mc.sasrec_only.ranking["hybrid_slate_HR@10"]) + " to " + pct(mc.hybrid.ranking["hybrid_slate_HR@10"]) + ") and buys 100% compliance and the best feed-pick rate."], ["New products need a deliberate path to exposure.", "Zero-history items are invisible to learned scores; a neutral prior plus a decaying floor fixes that."], ["Measure by flow and by stage.", "Overall averages hide the weak journeys; stage metrics show exactly where lock-in happens."]];
    t.forEach((x, i) => { s.addText(x[0], { x: 0.9, y: 2.0 + i * 1.2, w: 11.5, h: 0.45, fontFace: FONT_B, fontSize: 19, bold: true, color: TEAL, margin: 0, isTextBox: true }); s.addText(x[1], { x: 0.9, y: 2.45 + i * 1.2, w: 11.5, h: 0.6, fontFace: FONT_B, fontSize: 15, color: SOFT, margin: 0, isTextBox: true }); });
    s.addText("Thank you  |  Questions", { x: 0.9, y: 6.7, w: 8, h: 0.4, fontFace: FONT_B, fontSize: 16, color: GRAY, margin: 0, isTextBox: true }); }

  // ============================================================ APPENDIX
  section(9, "Appendix", "Reference material: configuration, math, data, full stage tables, reproducibility");
  { const s = content("A1  Configuration (config.yaml)", "All hyperparameters live in one file and are loaded by pydantic.");
    const c = D.config; tbl(s, ["Group", "Key settings"], [["data", "n_items " + c.data.n_items + ", n_sessions " + c.data.n_sessions + ", emb_dim " + c.data.emb_dim], ["sasrec", "dim " + c.sasrec.dim + ", heads " + c.sasrec.heads + ", layers " + c.sasrec.layers + ", max_len " + c.sasrec.max_len + ", epochs " + c.sasrec.epochs + ", batch " + c.sasrec.batch_size + ", lr " + c.sasrec.lr + ", n_neg " + c.sasrec.n_neg],
      ["bandit", "n_clusters " + c.bandit.n_clusters + ", ctx_dim " + c.bandit.ctx_dim + ", alpha0 " + c.bandit.alpha0 + ", ridge " + c.bandit.ridge + ", ts_scale " + c.bandit.ts_scale], ["reward", "bounce " + c.reward.bounce + ", engaged_click " + c.reward.engaged_click + ", add_to_cart " + c.reward.add_to_cart + ", purchase = " + c.reward.purchase_margin_mult + " x margin"],
      ["retrieval", "candidates " + c.retrieval.candidates + ", top_k " + c.retrieval.top_k + ", above_fold " + c.retrieval.above_fold + ", min_subcats " + c.retrieval.min_subcats + ", mmr_lambda " + c.retrieval.mmr_lambda + ", bonus_weight " + c.retrieval.bonus_weight + ", temperature " + c.retrieval.temperature + ", cold_boost " + c.retrieval.cold_boost + ", cold_exposure_cap " + c.retrieval.cold_exposure_cap],
      ["llm", c.llm.base_url + ", model " + c.llm.model + ", timeout " + c.llm.timeout_s + " s"], ["device / ports", "cuda gpu " + c.device.gpu_id + ", bf16 " + c.device.bf16 + ", API " + c.api.port + ", UI " + c.ui.port]], { colW: [2.0, 10.1], fontSize: 12.5, rowH: 0.62, firstBold: true }); }
  { const s = content("A2  Data and simulator", "Synthetic but structured so that context genuinely predicts intent.");
    card(s, 0.6, 1.5, 6.0, 5.3, { title: "Catalog and sessions", icon: "db", body: ["2,500 SKUs: 8 categories x 3 collections x 2 sub-categories (48 sub-categories, 24 bandit arms)", "Price (log-normal), margin per category, 64-d embedding around sub-category centroids", "15,000 sessions with utm_source, utm_campaign, referrer, device_os, geo_region, hour_of_day", "Events: view, dwell_10s, quick_add, filter_click", "Outcomes: immediate_bounce, engaged_click, add_to_cart, first_session_purchase", "Time-ordered split 70 / 15 / 15"], bsize: 13 });
    tbl(s, ["Statistic", "Value"], [["Bounce rate (logged)", pct(D.data.bounce_rate)], ["Add-to-cart rate", pct(D.data.atc_rate)], ["First-session CVR", pct(D.data.cvr, 2)], ["Mean logged propensity", f2(D.data.mean_propensity, 3)], ["Logging policy", "55% softmax(noisy belief) + 45% uniform"], ["Click model", "p = 0.12 + 0.50 [sub-cat in arm] + 0.22 [category match] - 0.04 [mobile]"]], { x: 6.9, y: 1.5, w: 5.8, colW: [2.2, 3.6], fontSize: 12, rowH: 0.7, firstBold: true }); }
  { const s = content("A3  Off-policy estimators", "Used on the t = 0 arm decision with exact logged propensities.");
    card(s, 0.6, 1.5, 6.0, 2.4, { title: "Estimators (policy pi, logging mu)", body: ["w = min( pi(a|x) / mu(a|x), 20 )", "IPS = mean( w * y )", "SNIPS = sum( w * y ) / sum( w )", "DR = mean( sum_a pi(a|x) q(x,a) + w * (y - q(x, a_logged)) )"], bsize: 14 });
    card(s, 6.9, 1.5, 5.8, 2.4, { title: "Setup", body: ["q: per-arm ridge reward model fit on the train split", "95% CI: bootstrap, 200 resamples", "ESS = (sum w)^2 / sum w^2 reports overlap", "Validated: unit test on a known-value bandit"], bsize: 14 });
    tbl(s, ["Policy (t=0)", "ESS", "Bounce IPS", "Bounce SNIPS", "Bounce DR", "Simulated truth"], Object.keys(ope.policies).map((n) => { const p = ope.policies[n]; return [n, String(Math.round(p.bounce_rate.ess)), f2(p.bounce_rate.IPS, 3), f2(p.bounce_rate.SNIPS, 3), f2(p.bounce_rate.DR, 3), f2(p.simulated_true_bounce_rate, 3)]; }), { y: 4.2, colW: [3.6, 1.2, 1.8, 1.9, 1.8, 1.8], fontSize: 12, rowH: 0.45 }); }
  { const s = content("A4  Latency details by component", "From the evaluation run: 300 requests per stage after warm-up.");
    const L = ev.latency, comps = ["context_encode", "bandit", "sasrec", "retrieve", "rerank", "total"];
    tbl(s, ["Component", "Zero-click p50", "p95", "p99", "Hybrid p50", "p95", "p99"], comps.map((c) => [c, f2(L.zero_click_bandit[c].p50, 2), f2(L.zero_click_bandit[c].p95, 2), f2(L.zero_click_bandit[c].p99, 2), f2(L.hybrid_sasrec_bandit[c].p50, 2), f2(L.hybrid_sasrec_bandit[c].p95, 2), f2(L.hybrid_sasrec_bandit[c].p99, 2)]), { colW: [2.6, 1.9, 1.3, 1.3, 1.9, 1.3, 1.3], fontSize: 13, rowH: 0.5, firstBold: true });
    s.addText("All values in ms. GPU: " + ev.gpu.name + ", torch " + ev.gpu.torch + ", index backend " + ev.index_backend + ". Meets the < 30 ms p99 target: " + L.meets_30ms_p99 + ".", { x: 0.6, y: 5.6, w: 12.1, h: 0.5, fontFace: FONT_B, fontSize: 13, italic: true, color: MUTED, margin: 0, isTextBox: true }); }
  { const s = content("A5  Tests and reproducibility", "One command reproduces everything; the tests encode the properties that matter.");
    card(s, 0.6, 1.5, 6.0, 5.3, { title: "Test coverage (16 unit/API + 2 browser)", icon: "check", body: ["GPU tensors on CUDA (models, bandit, index)", "SASRec causal masking: future tokens cannot change past outputs; padding never NaN", "LinUCB update equals closed-form ridge solution", "alpha decay; MMR + guardrail keep >= 3 sub-categories and no duplicates", "OPE math on a known-value bandit", "Index add/search/save/load round trip", "All Flask routes incl. validation and 404", "Cold-start item surfaces only for matching intent", "Flows: 5 x 2, bandit restored, metrics present", "Playwright: Flask + Streamlit session, 13 screenshots"], bsize: 12.5 });
    card(s, 6.9, 1.5, 5.8, 5.3, { title: "Commands", icon: "code", body: ["bash run_e2e.sh  (data, train, evaluate, flows, tests, UI)", "python -m src.flows", "python -m src.model_comparison", "python api/app.py  -> /apidocs", "streamlit run ui/streamlit_app.py", "node presentation/build_deck.js  (this deck)", "Seed 42; Python 3.9, torch 2.8 + CUDA 12.8, RTX 3090"], bsize: 12.5 }); }

  // appendix: full stage tables for the ten journeys
  fl.flows.forEach((f) => f.examples.forEach((e, ei) => {
    const s = content("A6  Stage metrics: " + f.id + " " + e.example, f.title);
    tbl(s, ["St", "Action", "Picked item", "Src", "Feed stage", "Intent", "Sub", "1st rank", "Fold", "Expl/Exploit", "alpha", "ILD", "Rwd", "ms"],
      e.stages.map((x) => [String(x.stage), x.action, (x.picked_name || "").slice(0, 24), x.picked_source || "", x.stage_name === "zero_click_bandit" ? "t=0 bandit" : "hybrid", f2(x.cat_match), f2(x.sub_match), x.first_match_rank == null ? "-" : String(x.first_match_rank), String(x.subcats_above_fold), x.n_explore + "/" + x.n_exploit, f2(x.alpha), f2(x.ild), f2(x.reward), f2(x.lat_total, 1)]),
      { y: 1.4, colW: [0.45, 1.15, 2.25, 0.8, 1.15, 0.7, 0.6, 0.75, 0.6, 1.1, 0.65, 0.65, 0.65, 0.6], fontSize: 10.5, rowH: 0.4 });
    const o = e.overall; const y0 = 1.4 + 0.4 * (e.stages.length + 1) + 0.25;
    s.addText("Overall: outcome " + o.outcome.replace(/_/g, " ") + " | intent share " + f2(o.match_t0) + " -> " + f2(o.match_final) + " | reward " + f2(o.total_shaped_reward) + " | feed-pick " + f2(o.feed_pick_rate) + " | hand-off stage " + o.handoff_stage + " | latency mean/max " + f2(o.latency_mean_ms, 1) + "/" + f2(o.latency_max_ms, 1) + " ms" + (o.cold_best_rank ? " | cold SKU best rank " + o.cold_best_rank : "") + (o.shift_recovery_actions != null ? " | shift recovery " + o.shift_recovery_actions + " action(s)" : ""), { x: 0.6, y: Math.min(y0, 6.2), w: 12.1, h: 0.7, fontFace: FONT_B, fontSize: 12.5, bold: true, color: NAVY, margin: 0, isTextBox: true });
  }));
  { const s = content("A7  Per-policy, per-flow metrics (full)", "Mean over the two examples of each flow; feed-pick rate and final intent share.");
    tbl(s, ["Policy", "Metric"].concat(Object.keys(FLOW_SHORT)).concat(["All"]), POL_ORDER.flatMap((k) => [[lbl(k), "final intent"].concat(Object.keys(FLOW_SHORT).map((f) => f2(mc[k].flows[f].final_intent_share))).concat([f2(mc[k].overall.final_intent_share)]), ["", "feed-pick"].concat(Object.keys(FLOW_SHORT).map((f) => f2(mc[k].flows[f].feed_pick_rate))).concat([f2(mc[k].overall.feed_pick_rate)])]),
      { y: 1.4, colW: [2.9, 1.6, 1.3, 1.3, 1.3, 1.3, 1.3, 1.1], fontSize: 10.5, rowH: 0.4, firstBold: true }); }

  // ============================================================ GLOSSARY
  section(10, "Glossary", "Abbreviations, domain terms, and the most important concepts in plain language");
  const abbr = [["A/B test", "Controlled online experiment comparing two variants on live traffic"], ["API", "Application Programming Interface: here, the Flask REST service"], ["ATC", "Add to cart"], ["bf16", "bfloat16: 16-bit float format used for faster GPU training and inference"], ["CI", "Confidence interval (here: bootstrap 95%)"], ["CORS", "Cross-Origin Resource Sharing: lets a browser UI call the API"], ["CPU / GPU", "Central / graphics processing unit; CUDA is NVIDIA's GPU compute platform"], ["CTR", "Click-through rate"],
    ["CVR", "Conversion rate: share of sessions that purchase"], ["DM", "Direct method: OPE using only the reward model"], ["DR", "Doubly robust: OPE combining reward model and importance weights"], ["DPP", "Determinantal point process: a diversity method (not used; MMR is)"], ["ESS", "Effective sample size of importance weights"], ["FAISS", "Facebook AI Similarity Search: vector index library"], ["HR@K", "Hit rate at K: held-out item appears in top K"], ["ILD", "Intra-list diversity: 1 - mean pairwise similarity"],
    ["IPS", "Inverse propensity scoring: reweights logged data to estimate a new policy"], ["KPI", "Key performance indicator"], ["LinUCB", "Linear upper-confidence-bound contextual bandit"], ["LLM / VLM", "Large language model / vision-language model (qwen3-vl)"], ["MMR", "Maximal marginal relevance: re-ranks to balance relevance and diversity"], ["NDCG@K", "Normalised discounted cumulative gain at K"], ["OPE", "Off-policy evaluation: estimate a policy's value from logs"], ["SASRec", "Self-Attentive Sequential Recommendation"],
    ["SKU", "Stock-keeping unit: one sellable product"], ["SNIPS", "Self-normalised IPS"], ["TS", "Thompson sampling"], ["TTL", "Time to live: how long a session is kept"], ["UCB", "Upper confidence bound"], ["UTM", "Urchin Tracking Module: campaign tags in a URL (source, campaign)"]];
  for (let i = 0; i < abbr.length; i += 10) { const s = content("Glossary: abbreviations (" + (i / 10 + 1) + "/3)", "Alphabetical; the first column is the abbreviation as it appears in the deck.");
    tbl(s, ["Abbreviation", "Meaning"], abbr.slice(i, i + 10), { colW: [2.2, 9.9], fontSize: 13, rowH: 0.5, firstBold: true }); }
  const domain = [["Anonymous visitor", "Someone browsing without being logged in; no stored history. Only passive context and in-session events exist."], ["Cold start", "The situation where the system has little or no data about a user (user cold start) or an item (item cold start)."], ["Zero-click / t = 0", "The first feed shown before the visitor has done anything; decided from context alone."],
    ["Intent", "What the visitor is trying to find or buy, inferred from events. Here measured as the category/sub-category share of the feed."], ["Bounce / bounce rate", "Leaving right after landing without engaging. Bounce rate is the share of sessions that do."], ["First-session conversion (CVR)", "A purchase during the visitor's first visit; the most valuable and rarest outcome."], ["Above the fold", "The first 6 feed slots a visitor sees without scrolling; the guardrail applies here."],
    ["Feed / slate", "The ordered list of items shown (10 here)."], ["Passive context", "Signals available on arrival: UTM source/campaign, referrer, device OS, region, hour of day."], ["Collection / arm", "A group of related products (24 total) that the bandit chooses between; one bandit arm per collection."], ["Margin", "Profit share of an item's price; purchase reward is scaled by it."], ["Merchandising", "Deciding which products to feature and how; here the system's slate and explanations."]];
  for (let i = 0; i < domain.length; i += 6) { const s = content("Glossary: domain terms (" + (i / 6 + 1) + "/2)", "Plain-language definitions of the retail and product terms used throughout.");
    tbl(s, ["Term", "Definition"], domain.slice(i, i + 6), { colW: [2.8, 9.3], fontSize: 13, rowH: 0.75, firstBold: true }); }
  const ml = [["Contextual bandit", "An online learner that picks one of several options (arms) given context, observes a reward, and balances trying new options (explore) with using the best known (exploit)."], ["Explore vs exploit", "Exploring gathers information; exploiting uses it. An item is tagged explore if it would not be in the slate without the bandit bonus."], ["Regret", "How much reward was lost versus always choosing the best arm; lower is better."], ["Propensity", "The probability the logging policy chose the action it did; required for off-policy evaluation."],
    ["Off-policy evaluation", "Estimating how a new policy would perform using data logged under a different policy, without deploying it."], ["Session-based recommendation", "Recommending from the events of the current session only (no long-term profile)."], ["Self-attention / causal mask", "A transformer mechanism where each event weighs earlier events; the causal mask prevents looking at future events."], ["Intent vector (u_t)", "A 64-d summary of the session so far; items with high inner product with it are retrieved."],
    ["Alpha decay", "alpha(k) = alpha0 / sqrt(k+1): the exploration bonus shrinks as the session gains evidence."], ["MMR / diversity guardrail", "Re-ranking that penalises repetition and a hard rule of >= 3 sub-categories in the top 6."], ["Reward shaping", "Mapping business outcomes to numeric rewards (bounce -1, click +0.1, ATC +0.5, purchase 2 x margin)."], ["Exposure floor", "Guarantee that a brand-new item is shown to matching visitors until it has enough impressions."]];
  for (let i = 0; i < ml.length; i += 6) { const s = content("Glossary: modelling and evaluation concepts (" + (i / 6 + 1) + "/2)", "The ideas needed to read the results.");
    tbl(s, ["Term", "Definition"], ml.slice(i, i + 6), { colW: [2.8, 9.3], fontSize: 13, rowH: 0.75, firstBold: true }); }
  { const s = content("Glossary: metrics used in this deck", "Where each metric is computed and how to read it.");
    tbl(s, ["Metric", "Definition", "Better"], [["Bounce rate", "Share of sessions with immediate bounce (logged or OPE estimate)", "lower"], ["First-session CVR", "Share of sessions ending in purchase", "higher"], ["HR@10, NDCG@10", "Held-out next item in the top 10; rank-discounted version", "higher"], ["Catalog coverage", "Share of the catalog that appears in any evaluated slate", "higher"], ["Intra-list diversity", "1 - mean cosine similarity of the 10 items", "higher"], ["Intent share", "Share of the 10 items in the visitor's intent category (sub-category share also reported)", "higher"], ["Feed-pick rate", "Share of journey steps where the wanted item was in the feed", "higher"], ["Cumulative regret", "Sum of (best arm's expected reward - chosen arm's) over sessions", "lower"], ["p50 / p95 / p99 latency", "Median / 95th / 99th percentile response time in ms", "lower"], ["ESS", "Effective sample size of importance weights; low means unreliable OPE", "higher"]], { colW: [2.6, 8.4, 1.1], fontSize: 11, rowH: 0.45, firstBold: true }); }

  // ============================================================ fill TOC
  { const s = tocSlide; const secs = TOC.filter((t) => t.num <= 10);
    const left = secs.slice(0, 5), right = secs.slice(5);
    [left, right].forEach((col, ci) => col.forEach((t, i) => { const x = 0.6 + ci * 6.15, y = 1.45 + i * 1.1;
      s.addShape(pres.shapes.RECTANGLE, { x, y, w: 5.95, h: 0.95, fill: { color: LIGHT }, line: { color: SOFT, width: 0.5 } });
      s.addText(String(t.num).padStart(2, "0"), { x: x + 0.15, y, w: 0.9, h: 0.95, fontFace: FONT_H, fontSize: 28, bold: true, color: TEAL, valign: "middle", margin: 0, isTextBox: true });
      s.addText(t.title, { x: x + 1.15, y, w: 3.8, h: 0.95, fontFace: FONT_B, fontSize: 16, bold: true, color: NAVY, valign: "middle", margin: 0, isTextBox: true });
      s.addText("slide " + t.slide, { x: x + 4.9, y, w: 0.95, h: 0.95, fontFace: FONT_B, fontSize: 12, color: MUTED, valign: "middle", align: "right", margin: 0, isTextBox: true }); })); }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, "slides:", slideNo);
}
main().catch((e) => { console.error(e); process.exit(1); });
