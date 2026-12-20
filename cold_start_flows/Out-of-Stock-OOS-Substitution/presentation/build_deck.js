// Builds OOS_Substitution_Engine_Presentation.pptx from deck_data.json (real project outputs) + screenshot crops.
const path = require("path");
const L = require("./lib.js");
const { applyTheme } = require("./apply_theme.js");
const { pres, C, T, state, FH } = L;

const OUT = path.join(__dirname, "OOS_Substitution_Engine_Presentation.pptx");
const DESC = {
  1: "Why substitution matters, the architecture, high-level documentation, data",
  2: "Nine offline stages, α fusion, guardrails, ranker, explanations, online request, cold-start enrichment",
  3: "Every model and component, four policies, model cards, capability matrix",
  4: "Metric definitions, four-policy comparison, Recall@K, cold vs warm, slices, ranker, latency",
  5: "Five flows: all models compared with every metric, lift, one slide per flow, winners",
  6: "Set-size funnel, retention and equivalence, ranking stages, worked example",
  7: "A shopper, a merchandiser and an operator, told through the Streamlit workbench",
  8: "Takeaways, limitations and risks, next steps",
  9: "Environment, configuration, features, rules, API, outputs, tests, full tables, galleries, second examples",
  10: "Domain and technical concepts, A–Z glossary, abbreviations",
};

(async () => {
  await L.loadIcons();
  await require("./s1_intro.js")();
  await require("./s2_flow.js")();
  await require("./s3_models.js")();
  await require("./s4_metrics.js")();
  await require("./s5_story.js")();
  await require("./s6_end.js")();

  // fill the table of contents now that every section's first slide number is known
  const s = state.tocSlide;
  const secs = state.sections.filter((x) => x.num > 0);
  secs.forEach((sec, i) => {
    const col = i < 5 ? 0 : 1, row = i % 5;
    const x = 0.6 + col * 6.15, y = 1.4 + row * 1.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.95, h: 0.93, rectRadius: 0.08, fill: { color: C.LIGHT }, line: { color: C.LIGHT, width: 0 }, shadow: L.shadow() });
    T(s, String(sec.num).padStart(2, "0"), { x: x + 0.15, y: y + 0.05, w: 0.85, h: 0.83, fontSize: 30, bold: true, color: C.RED, fontFace: FH, valign: "middle" });
    T(s, sec.title, { x: x + 1.05, y: y + 0.07, w: 4.0, h: 0.34, fontSize: 15, bold: true, color: C.NAVY, fontFace: FH });
    T(s, DESC[sec.num], { x: x + 1.05, y: y + 0.42, w: 4.1, h: 0.48, fontSize: 10.5, color: C.MUTED });
    T(s, "slide " + sec.n, { x: x + 5.0, y: y + 0.07, w: 0.85, h: 0.34, fontSize: 12, bold: true, color: C.BLUE, align: "right" });
  });
  T(s, "Total " + state.n + " slides · the appendix and the glossary are the last two sections.", { x: 0.6, y: 6.65, w: 12.1, h: 0.3, fontSize: 11, italic: true, color: C.MUTED });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, L.THEME);
  console.log("wrote", OUT, "slides:", state.n);
})().catch((e) => { console.error(e); process.exit(1); });
