// Shared theme + helpers for the OOS Substitution deck (pptxgenjs, 13.33 x 7.5 in).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const React = require("react");
const RDS = require("react-dom/server");
const fa = require("react-icons/fa");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const ROOT = path.join(__dirname, "..");
const ASSET = (n) => path.join(__dirname, "assets", n);
const OUTP = (...p) => path.join(ROOT, "outputs", ...p);

// ---------------------------------------------------------------- palette (OOS red -> in-stock green, ink backgrounds)
const THEME = {
  name: "OOS Substitution Engine", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "16202B", lt1: "FFFFFF", dk2: "0F2A3D", lt2: "F4F6F8", accent1: "D64545", accent2: "1E9E6A", accent3: "257DE0",
            accent4: "6A4CE2", accent5: "F47230", accent6: "8A98A8", hlink: "257DE0", folHlink: "6A4CE2" },
};
const C = { NAVY: "0F2A3D", INK: "16202B", MUTED: "5A6978", LIGHT: "F4F6F8", WHITE: "FFFFFF", RED: "D64545", GREEN: "1E9E6A", BLUE: "257DE0",
            VIOLET: "6A4CE2", ORANGE: "F47230", AQUA: "00B894", AMBER: "F2A600", GRAY: "8A98A8", SOFT: "E3E8EE", PALEG: "E3F5EC", PALER: "FBE7E7",
            PALEB: "E4EEFB", PALEV: "ECE8FB", PALEO: "FDEBE0" };
const POL_ORDER = ["Graph-only", "Content-only", "Hybrid", "Hybrid+XGBoost"];
const POLC = { "Graph-only": C.BLUE, "Content-only": C.ORANGE, "Hybrid": C.AQUA, "Hybrid+XGBoost": C.VIOLET };
const FLOW_KEYS = ["warm_high", "warm_blend", "cold_start", "stock_pressure", "facet_conflict"];
const FLOW_SHORT = { warm_high: "Warm · strong", warm_blend: "Warm · thin", cold_start: "Cold-start", stock_pressure: "Stock pressure", facet_conflict: "Not equivalent" };
const FH = "Cambria", FB = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: FH, bodyFontFace: FB };
pres.title = "Out-of-Stock Substitution Engine: end-to-end flow, models, metrics and scenarios";
pres.author = "OOS Substitution Engine project";
pres.subject = "End-to-end flow, models, comparison across flows, stage-level metrics, scenarios, appendix, glossary";

const FOOT = "Out-of-Stock Substitution Engine  |  end-to-end flow, models & metrics";
pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: C.NAVY }, objects: [] });
pres.defineSlideMaster({ title: "SECTION_DARK", background: { color: C.NAVY }, objects: [],
  slideNumber: { x: 12.2, y: 7.08, w: 0.6, h: 0.3, fontFace: FB, fontSize: 10, color: C.GRAY, align: "right" } });
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.WHITE },
  objects: [
    { text: { text: FOOT, options: { x: 0.6, y: 7.1, w: 8, h: 0.3, fontFace: FB, fontSize: 10, color: C.GRAY, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.8, fontFace: FH, fontSize: 30, bold: true, color: C.NAVY, margin: 0, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.08, w: 0.6, h: 0.3, fontFace: FB, fontSize: 10, color: C.GRAY, align: "right" },
});

// ---------------------------------------------------------------- state
const state = { n: 0, section: "", sections: [], tocSlide: null };
const shadow = () => ({ type: "outer", color: "000000", opacity: 0.12, blur: 8, offset: 2, angle: 90 });

function begin(sectionTitle) {
  state.section = sectionTitle;
  pres.addSection({ title: sectionTitle });
}
function content(title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: state.section });
  state.n += 1;
  if (title.length > 56) console.warn("LONG TITLE (" + title.length + "): " + title);
  s.addText(title, { placeholder: "title" });
  return s;
}
function bare(master) {
  const s = pres.addSlide({ masterName: master, sectionTitle: state.section });
  state.n += 1;
  return s;
}

// ---------------------------------------------------------------- icons
const ICONS = {};
const ICON_LIST = {
  cart: "FaShoppingCart", box: "FaBoxOpen", warn: "FaExclamationTriangle", graph: "FaProjectDiagram", image: "FaImage", scale: "FaBalanceScale",
  shield: "FaShieldAlt", tree: "FaTree", robot: "FaRobot", db: "FaDatabase", server: "FaServer", desktop: "FaDesktop", chart: "FaChartBar",
  clock: "FaClock", gpu: "FaMicrochip", check: "FaCheckCircle", search: "FaSearch", cogs: "FaCogs", book: "FaBook", user: "FaUserCircle",
  store: "FaStore", warehouse: "FaWarehouse", tag: "FaTag", rocket: "FaRocket", flask: "FaFlask", layers: "FaLayerGroup", bolt: "FaBolt",
  code: "FaCode", file: "FaFileAlt", list: "FaListUl", sitemap: "FaSitemap", route: "FaRoute", bulb: "FaLightbulb", users: "FaUsers",
  eye: "FaEye", filter: "FaFilter", sort: "FaSortAmountDown", plug: "FaPlug", flag: "FaFlag", map: "FaMapSigns", target: "FaBullseye",
  shoe: "FaShoePrints", coffee: "FaCoffee", bell: "FaBell", sync: "FaSync", lock: "FaLock", percent: "FaPercent", terminal: "FaTerminal",
};
function iconPng(name, color, size = 256) {
  const Cmp = fa[ICON_LIST[name]];
  if (!Cmp) throw new Error("icon missing: " + name);
  const svg = RDS.renderToStaticMarkup(React.createElement(Cmp, { color, size: String(size) }));
  return sharp(Buffer.from(svg)).png().toBuffer().then((b) => "image/png;base64," + b.toString("base64"));
}
async function loadIcons() {
  for (const k of Object.keys(ICON_LIST)) {
    ICONS[k] = { w: await iconPng(k, "#FFFFFF"), n: await iconPng(k, "#" + C.NAVY), r: await iconPng(k, "#" + C.RED), g: await iconPng(k, "#" + C.GREEN) };
  }
}
function badge(slide, icon, x, y, d, color, variant = "w") {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 } });
  const p = d * 0.26;
  slide.addImage({ data: ICONS[icon][variant], x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, altText: icon + " icon" });
}

// ---------------------------------------------------------------- text helpers
function T(slide, text, o = {}) {
  slide.addText(text, Object.assign({ fontFace: FB, fontSize: 14, color: C.INK, margin: 0, valign: "top", isTextBox: true }, o));
}
function bullets(slide, items, o = {}) {
  const fsz = o.fontSize || 14;
  const runs = [];
  items.forEach((it, i) => {
    const last = i === items.length - 1;
    const txt = typeof it === "string" ? it : it.t;
    const parts = typeof it === "object" && it.b ? [{ text: it.b + " ", options: { bold: true } }, { text: txt }] : [{ text: txt }];
    parts.forEach((p, j) => runs.push({ text: p.text, options: Object.assign({ bullet: j === 0 ? { indent: 14 } : undefined, breakLine: j === parts.length - 1 && !last,
      paraSpaceAfter: o.gap === undefined ? 6 : o.gap }, p.options || {}) }));
  });
  T(slide, runs, Object.assign({ x: o.x, y: o.y, w: o.w, h: o.h, fontSize: fsz, color: o.color || C.INK }, o.extra || {}));
}
function card(slide, x, y, w, h, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: o.fill || C.LIGHT }, line: { color: o.line || o.fill || C.LIGHT, width: 0.75 }, shadow: o.noShadow ? undefined : shadow() });
  let ty = y + 0.14;
  if (o.icon) { badge(slide, o.icon, x + 0.18, y + 0.16, 0.5, o.color || C.NAVY); }
  const tx = x + (o.icon ? 0.82 : 0.2), tw = w - (o.icon ? 1.0 : 0.4);
  if (o.title) {
    T(slide, o.title, { x: tx, y: o.icon ? y + 0.16 : ty, w: tw, h: o.icon ? 0.5 : 0.35, fontSize: o.titleSize || 15, bold: true, color: o.titleColor || C.NAVY, valign: o.icon ? "middle" : "top" });
    ty = (o.icon ? y + 0.78 : ty + 0.4);
  }
  if (o.body) {
    T(slide, o.body, { x: x + 0.2, y: ty, w: w - 0.4, h: h - (ty - y) - 0.1, fontSize: o.bodySize || 12.5, color: o.bodyColor || C.INK });
  }
}
function stat(slide, x, y, w, h, value, label, color = C.NAVY, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: o.fill || C.LIGHT }, line: { color: o.fill || C.LIGHT, width: 0.75 }, shadow: shadow() });
  T(slide, value, { x: x + 0.1, y: y + 0.12, w: w - 0.2, h: h * 0.5, fontSize: o.valSize || 32, bold: true, color, fontFace: FH, align: "center", valign: "middle" });
  T(slide, label, { x: x + 0.12, y: y + h * 0.58, w: w - 0.24, h: h * 0.38, fontSize: o.labSize || 12, color: C.MUTED, align: "center", valign: "top" });
}
function pill(slide, x, y, w, h, text, fill, color = C.WHITE, size = 11) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: h / 2, fill: { color: fill }, line: { color: fill, width: 0 } });
  T(slide, text, { x, y, w, h, fontSize: size, bold: true, color, align: "center", valign: "middle" });
}
function note(slide, text, y = 6.62, color = C.MUTED) {
  T(slide, text, { x: 0.6, y, w: 12.1, h: 0.4, fontSize: 11, italic: true, color });
}

// ---------------------------------------------------------------- images
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function pic(slide, file, x, y, w, h, o = {}) {
  const s = pngSize(file), r = s.w / s.h;
  let iw = w, ih = w / r;
  if (ih > h) { ih = h; iw = h * r; }
  const ox = o.align === "left" ? 0 : o.align === "right" ? w - iw : (w - iw) / 2;
  const oy = o.valign === "top" ? 0 : (h - ih) / 2;
  if (o.frame) slide.addShape(pres.shapes.RECTANGLE, { x: x + ox - 0.04, y: y + oy - 0.04, w: iw + 0.08, h: ih + 0.08, fill: { color: C.WHITE }, line: { color: C.SOFT, width: 1 }, shadow: shadow() });
  slide.addImage({ path: file, x: x + ox, y: y + oy, w: iw, h: ih, altText: o.alt || path.basename(file) });
  return { x: x + ox, y: y + oy, w: iw, h: ih };
}

// ---------------------------------------------------------------- tables
const f2 = (v) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toFixed(2));
const f3 = (v) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toFixed(3));
const pc = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : (100 * v).toFixed(d) + "%");
function mix(a, b, t) {
  const pa = [0, 2, 4].map((i) => parseInt(a.substr(i, 2), 16)), pb = [0, 2, 4].map((i) => parseInt(b.substr(i, 2), 16));
  return pa.map((v, i) => Math.round(v + (pb[i] - v) * t).toString(16).padStart(2, "0")).join("").toUpperCase();
}
const heat = (v, lo, hi, col = "9AD9C0") => (v === null || Number.isNaN(v) ? C.WHITE : mix("FFFFFF", col, Math.max(0, Math.min(1, (v - lo) / (hi - lo || 1)))));
function table(slide, rows, o = {}) {
  const fsz = o.fs || 11;
  const ncol = rows[0].length;
  const out = rows.map((r, ri) => r.map((c, ci) => {
    const cell = typeof c === "object" && c !== null && c.text !== undefined ? c : { text: String(c) };
    const opt = Object.assign({ fontFace: FB, fontSize: fsz, color: C.INK, valign: "middle", align: (o.align && o.align[ci]) || (ci === 0 ? "left" : "center") }, cell.options || {});
    if (ri === 0 && !o.noHeader) Object.assign(opt, { bold: true, color: C.WHITE, fill: { color: o.hdr || C.NAVY } });
    else {
      if (!opt.fill) opt.fill = { color: o.zebra === false ? C.WHITE : (ri % 2 ? C.WHITE : "F7F9FB") };
      if (ci === 0 && o.firstBold !== false) opt.bold = opt.bold !== undefined ? opt.bold : true;
    }
    return { text: cell.text, options: opt };
  }));
  slide.addTable(out, { x: o.x, y: o.y, w: o.w, colW: o.colW, rowH: o.rowH, border: { type: "solid", pt: 0.5, color: "DCE2E9" }, margin: o.margin || [0.03, 0.07, 0.03, 0.07], autoPage: false });
}

// ---------------------------------------------------------------- charts
const AX = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mj-lt" };
function chartBase(o) {
  return Object.assign({
    x: o.x, y: o.y, w: o.w, h: o.h, chartColors: o.colors, showLegend: !!o.legend, legendPos: "b", legendFontSize: 11, legendColor: C.INK,
    showValue: o.showValue !== false, dataLabelFormatCode: o.fmt || "0.00", dataLabelFontSize: o.dlSize || 10, dataLabelColor: C.INK,
    catAxisLabelFontSize: o.catSize || 11, catAxisLabelColor: C.MUTED, valAxisLabelFontSize: 10, valAxisLabelColor: C.MUTED,
    valGridLine: { color: "E3E8EE", size: 0.75 }, catGridLine: { style: "none" }, valAxisMinVal: o.min === undefined ? 0 : o.min, valAxisMaxVal: o.max,
    valAxisLabelFormatCode: o.axFmt || "0.0", showTitle: !!o.title, title: o.title, titleFontSize: 13, titleColor: C.INK, valAxisLineShow: false, catAxisLineShow: true,
  }, AX, o.extra || {});
}
function barChart(slide, series, o) {
  slide.addChart(pres.charts.BAR, series, Object.assign(chartBase(o), { barDir: o.dir || "col", barGrouping: o.grouping || "clustered", barGapWidthPct: o.gap || 55, dataLabelPosition: o.dlPos || "outEnd" }));
}
function lineChart(slide, series, o) {
  slide.addChart(pres.charts.LINE, series, Object.assign(chartBase(o), { lineSize: 3, lineDataSymbolSize: 8, lineDataSymbol: "circle", dataLabelPosition: o.dlPos || "t" }));
}

// ---------------------------------------------------------------- flow diagrams
function chain(slide, steps, o) {
  // steps: [{t, s?, color?, icon?}] laid out horizontally with arrows
  const n = steps.length, gap = o.gap || 0.32, w = (o.w - gap * (n - 1)) / n;
  steps.forEach((st, i) => {
    const x = o.x + i * (w + gap), col = st.color || o.color || C.NAVY;
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: o.y, w, h: o.h, rectRadius: 0.08, fill: { color: st.fill || col }, line: { color: st.fill || col, width: 0 }, shadow: shadow() });
    let ty = o.y + 0.1;
    if (st.icon) { badge(slide, st.icon, x + w / 2 - 0.22, o.y + 0.12, 0.44, st.badge || "FFFFFF", "n"); ty = o.y + 0.62; }
    T(slide, st.t, { x: x + 0.05, y: ty, w: w - 0.1, h: 0.5, fontSize: o.fs || 12.5, bold: true, color: st.fg || C.WHITE, align: "center", valign: "top" });
    if (st.s) T(slide, st.s, { x: x + 0.07, y: ty + (o.sOff || 0.5), w: w - 0.14, h: o.h - (ty - o.y) - (o.sOff || 0.5) - 0.06, fontSize: o.sfs || 10.5, color: st.fg || C.WHITE, align: "center", valign: "top" });
    if (i < n - 1) slide.addShape(pres.shapes.RIGHT_TRIANGLE === undefined ? pres.shapes.RECTANGLE : pres.shapes.RECTANGLE, { x: x + w + 0.04, y: o.y + o.h / 2 - 0.02, w: gap - 0.08, h: 0.04, fill: { color: C.GRAY }, line: { color: C.GRAY, width: 0 } });
    if (i < n - 1) T(slide, "▶", { x: x + w + gap / 2 - 0.1, y: o.y + o.h / 2 - 0.13, w: 0.2, h: 0.26, fontSize: 11, color: C.GRAY, align: "center", valign: "middle" });
  });
}

// ---------------------------------------------------------------- metrics access
const P = (p, k) => D.summary.overall[p][k];
const FL = (f) => D.flows.flows[f];
const FP = (f, p, k) => D.flows.flows[f].overall.policies[p][k];

module.exports = { pres, D, C, THEME, POL_ORDER, POLC, FLOW_KEYS, FLOW_SHORT, FH, FB, state, ASSET, OUTP, ROOT, begin, content, bare, loadIcons, ICONS, badge, T, bullets, card, stat, pill, note,
  pic, pngSize, table, f2, f3, pc, heat, mix, barChart, lineChart, chain, P, FL, FP, shadow, fa };
