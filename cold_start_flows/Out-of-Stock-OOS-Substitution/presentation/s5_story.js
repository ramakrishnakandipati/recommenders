// Section 7: scenarios told as a story over real Streamlit screenshots.
const L = require("./lib.js");
const { pres, D, C, T, bullets, card, stat, pill, note, pic, table, badge, f2, f3, pc, P, state, ASSET, OUTP, FH, FL, FP, FLOW_KEYS, FLOW_SHORT } = L;
const { divider } = require("./s1_intro.js");

function shotSlide(title, img, o) {
  const s = L.content(title);
  const sz = L.pngSize(img), tall = sz.w / sz.h < 1.1;
  const w = o.textW || (tall ? 5.4 : 4.1);
  T(s, o.who, { x: 0.6, y: 1.4, w, h: 0.9, fontSize: tall ? 14 : 13, italic: true, color: C.MUTED });
  bullets(s, o.points, { x: 0.6, y: o.pointsY || 2.35, w, h: o.pointsH || 3.0, fontSize: tall ? 14 : 12.5, gap: 6 });
  if (o.stats) o.stats.forEach((st, i) => stat(s, 0.6 + (i % 2) * (w / 2 + 0.05), 5.4 + Math.floor(i / 2) * 0.0, w / 2 - 0.05, 1.3, st[0], st[1], st[2] || C.NAVY, { valSize: 22, labSize: 10.5 }));
  pic(s, img, 0.6 + w + 0.3, 1.35, 12.7 - (0.6 + w + 0.3), o.imgH || 5.35, { frame: true, align: tall ? "center" : "right", valign: "top" });
  if (o.cap) note(s, o.cap, 6.78);
  return s;
}

const STORY = {
  warm_high: { name: "Warm SKU, strong evidence", who: "Maya reaches checkout with a best-selling tumbler. It just sold out at her store.",
    pts: (t) => ["Thousands of earlier shoppers hit the same gap: N_i = " + t.N_i + ", so α = " + t.alpha.toFixed(3) + " and the graph leads.", "Hard facets (capacity ±15%, material) and stock remove " + (t.pool_size - t.n_eligible) + " of " + t.pool_size + " candidates.", "Content only breaks near-ties."] },
  warm_blend: { name: "Warm SKU, thin evidence", who: "Maya wants a coffee that few shoppers have been blocked on before.",
    pts: (t) => ["Only N_i = " + t.N_i + " earlier switches: α = " + t.alpha.toFixed(3) + ", about half behaviour and half look.", "The graph alone would be noisy; CLIP similarity shares the vote.", "Guardrails reduce " + t.pool_size + " candidates to " + t.n_eligible + "."] },
  cold_start: { name: "Cold-start SKU", who: "Dev's team listed new trail shoes last week. No shopper has ever switched from or to them.",
    pts: (t) => ["N_i = 0, so α = 0: the engine has only the image and the text.", "Size, gender and waterproof rules cut " + t.pool_size + " candidates to " + t.n_eligible + ".", "XGBoost still ranks the survivors using look-alike, price and brand features."] },
  stock_pressure: { name: "Stock pressure at the node", who: "Maya's usual item is out, and so are most of its look-alikes at her store.",
    pts: (t) => ["Most facet-compatible alternatives are unavailable at " + t.node + ".", "The stock gate leaves " + t.n_eligible + " of " + t.pool_size + " pooled candidates.", "Nothing the shopper cannot actually receive is ever shown."] },
  facet_conflict: { name: "Look-alikes that are not equivalent", who: "Maya needs a specific fit. The prettiest match online has the wrong size, material or device.",
    pts: (t) => ["Unguarded, the closest look-alikes break a hard attribute.", "Hard facets remove them before ranking: " + t.pool_size + " → " + t.n_eligible + " candidates.", "Attribute-equivalence precision is 100% for what is shown."] },
};

module.exports = async function () {
  divider(7, "Scenarios: the engine as a story", "A shopper, a merchandiser and an operator, told through the real Streamlit workbench", ["Cast", "Shopper PDP", "Tuning", "New SKU", "Five flow scenarios", "Evidence", "Operations", "Integration"]);

  let s = L.content("The cast and the storyboard");
  const cast = [["Maya", "Shopper", "hits an out-of-stock item and wants something that fits", "user", C.RED], ["Dev", "Merchandiser", "tunes rules, onboards new SKUs, reads the evidence", "tag", C.BLUE], ["Sam", "Operations / engineer", "watches latency, VRAM, logs and integrates via the API", "server", C.GREEN]];
  cast.forEach((c, i) => {
    const x = 0.6 + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.4, w: 3.9, h: 1.65, rectRadius: 0.08, fill: { color: C.LIGHT }, line: { color: C.LIGHT, width: 0 }, shadow: L.shadow() });
    badge(s, c[3], x + 0.2, 1.6, 0.75, c[4]);
    T(s, c[0], { x: x + 1.1, y: 1.58, w: 2.6, h: 0.4, fontSize: 20, bold: true, color: C.NAVY, fontFace: FH });
    T(s, c[1], { x: x + 1.1, y: 2.0, w: 2.6, h: 0.3, fontSize: 12.5, bold: true, color: c[4] });
    T(s, c[2], { x: x + 0.2, y: 2.45, w: 3.5, h: 0.55, fontSize: 11.5, color: C.MUTED });
  });
  const scenes = [["1", "Maya meets the OOS page", "Tab 1"], ["2", "Dev tunes α and guardrails", "Tab 2"], ["3", "A new SKU arrives", "Tab 3"], ["4–8", "Five situations, five flows", "Tab 6"], ["9", "Leadership wants evidence", "Tabs 4, 6"], ["10", "Sam checks health, integrates", "Tab 5, Swagger"]];
  scenes.forEach((c, i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 3.4 + Math.floor(i / 3) * 1.55;
    pill(s, x, y, 0.8, 0.42, "Scene " + c[0], C.NAVY, C.WHITE, 11);
    T(s, c[1], { x: x + 0.95, y: y - 0.02, w: 2.9, h: 0.5, fontSize: 14.5, bold: true, color: C.NAVY, valign: "middle" });
    T(s, "Streamlit " + c[2], { x: x + 0.95, y: y + 0.5, w: 2.9, h: 0.35, fontSize: 11.5, color: C.MUTED });
  });
  note(s, "Names are illustrative personas; every screenshot, number and recommendation is real output of the project.", 6.6);

  shotSlide("Scene 1 · Maya meets the out-of-stock page (Tab 1)", ASSET("s_tab1.png"), {
    who: "Maya's oat milk is out of stock at Store #01. The page proposes four replacements in a blink.",
    points: ["Source: Sunny Roast Classic Forest Oat Milk, N_i = 17, α = 0.531: graph and content share the score.", "80 of 299 pooled candidates survive the guardrails; the top 4 are shown.", "Every card carries computed badges (Same 64 oz Size, Same Brand, In Stock at Store #01) and a Qwen3-VL sentence.", "‘Replace in Cart’ logs a click and a cart recovery: the sidebar KPIs update live."],
    pointsY: 2.2, pointsH: 3.6, cap: "Streamlit Tab 1 as captured by Playwright; the API serves each card (retrieval p50 3.7 ms + one batched rationale call).", imgH: 5.3 });

  shotSlide("Scene 2 · Dev tunes α and audits rejections (Tab 2)", ASSET("s_tab2.png"), {
    who: "Dev wants to see what τ, safety stock or the price cap would change, and why items were dropped.",
    points: ["Sliders for τ, a manual α override, safety_stock_min and max_price_increase_pct re-run the retriever in-process.", "The α(N) curve marks the SKU's current position (N_i = 17, α = 0.531).", "Top candidates show hybrid, graph and content scores next to price.", "The audit table lists every rejected item with its reason, e.g. insufficient_stock, price_increase_exceeds_cap, pack_count_mismatch."],
    pointsY: 2.2, pointsH: 3.8, cap: "Streamlit Tab 2: tuning runs on a CPU copy of the retriever so it never competes with the API for VRAM.", imgH: 5.3 });

  shotSlide("Scene 3a · A brand-new SKU arrives (Tab 3)", ASSET("s_tab3a.png"), {
    who: "Dev uploads a photo and a raw title for a milk product that has never been sold.",
    points: ["Qwen3-VL reads the image: category milk, colour teal, bottle silhouette, pack count 2 (from the ‘x2’ badge).", "Only facets the leaf cares about are kept; explicit title/spec facts override visual guesses.", "CLIP embeds the image on the GPU and the SKU is added to the live FAISS index at once.", "N_i = 0 so α = 0: recommendations are 100% content, guarded by the hard facets."],
    pointsY: 2.2, pointsH: 3.8, cap: "Streamlit Tab 3 (real Qwen3-VL call).", imgH: 5.3 });
  shotSlide("Scene 3b · …and gets immediate, guarded recommendations", ASSET("s_tab3b.png"), {
    who: "The new SKU already has substitutes, before a single shopper has switched from it.",
    points: ["The same retriever, guardrails and ranker serve it as any catalog SKU.", "Latency breakdown (VLM extract, CLIP embed, index add, retrieval) is shown under the cards.", "Index size grows by one vector; persisted models are untouched, so a restart resets the live additions."],
    pointsY: 2.2, pointsH: 3.0, cap: "Streamlit Tab 3, lower half.", imgH: 4.0, textW: 4.0 });

  // five flow scenarios
  FLOW_KEYS.forEach((f, i) => {
    const F = FL(f), ex = F.examples[0], t = ex.trace, st = STORY[f];
    const topObs = t.final_top.filter((c) => c.is_observed_recovery).length;
    const ung = t.unguarded_content_top3.filter((c) => !c.equivalent).length;
    shotSlide("Scenario " + (i + 1) + " · " + st.name, ASSET("f" + (i + 1) + "_e1a.png"), {
      who: st.who, points: ["Source: " + t.title + " (" + t.source + ") at " + t.node + "."].concat(st.pts(t)).concat(["Flow metrics: " + F.overall.n_events.toLocaleString("en-US") + " events, Recall@5 " + f3(FP(f, "Hybrid+XGBoost", "recall@5")) + " vs " + f3(Math.max(FP(f, "Graph-only", "recall@5"), FP(f, "Content-only", "recall@5"))) + " best baseline."]),
      pointsY: 2.25, pointsH: 3.9, cap: "Streamlit Tab 6 (End-to-End Flows), example 1: source SKU, α routing, guardrail rejections and the seven-stage metric table for this SKU's held-out events.", imgH: 5.0, textW: 4.1 });
    shotSlide("Scenario " + (i + 1) + " · what Maya sees: " + FLOW_SHORT[f], ASSET("f" + (i + 1) + "_e1b.png"), {
      who: "The five replacements, with a green tick on the SKU shoppers in this cohort actually recovered their cart with.",
      points: [topObs + " of the 5 shown replacements were real recoveries; top-1 is " + t.final_top[0].title + " (P(accept) " + f3(t.final_top[0].scores.p_accept) + ").", ung + " of the 3 closest unguarded look-alikes would have broken a hard attribute.", "Qwen3-VL phrases the badges; the sentence is tagged Qwen3-VL (or rule fallback).", "Retrieval took " + t.latency_ms.total_ms.toFixed(0) + " ms for this request."],
      pointsY: 2.25, pointsH: 3.9, cap: "Streamlit Tab 6, example 1: replacement cards, badges, P(accept) and live Qwen3-VL rationales via the API.", imgH: 5.0, textW: 4.1 });
  });

  s = L.content("Five scenarios, one table");
  const rows = [["Scenario", "Source SKU", "N_i", "α", "Pool → eligible", "Recall@5 flow (XGB)", "Lesson"]];
  const lessons = ["behaviour leads; content breaks ties", "graph and content share the vote", "content + rules rescue a no-history SKU", "stock gate removes the unreachable", "guardrails stop good-looking wrong items"];
  FLOW_KEYS.forEach((f, i) => { const t = FL(f).examples[0].trace; rows.push([(i + 1) + " · " + FLOW_SHORT[f], t.title, String(t.N_i), t.alpha.toFixed(2), t.pool_size + " → " + t.n_eligible, f3(FP(f, "Hybrid+XGBoost", "recall@5")), lessons[i]]); });
  table(s, rows, { x: 0.6, y: 1.45, w: 12.1, colW: [2.0, 3.2, 0.7, 0.7, 1.3, 1.5, 2.7], fs: 11, rowH: 0.72, align: ["left", "left", "center", "center", "center", "center", "left"] });
  note(s, "Example 1 of each flow shown; the appendix has the second example of every flow.", 6.0);

  shotSlide("Scene 9 · Leadership wants the evidence (Tab 4)", ASSET("s_tab4.png"), {
    who: "A decision-maker asks: is this better than what we have, and where?",
    points: ["Tab 4 shows the overall four-policy table (Recall, NDCG, MRR, AEP, replay CTR and cart-recovery).", "Cold-versus-warm slices, then every plot: Recall/NDCG@K, learning curve, SHAP, calibration, feature visualisations.", "A slice explorer filters by category, fulfilment node and N_i tier.", "Everything is read from outputs/metrics, so the screen always matches the files."],
    pointsY: 2.2, pointsH: 3.8, cap: "Streamlit Tab 4 (top of the page).", imgH: 5.3 });

  shotSlide("Scene 9b · …and the flow explorer (Tab 6)", ASSET("s_tab6a.png"), {
    who: "Tab 6 lets anyone move from the five-flow summary to a single SKU's walk-through.",
    points: ["Overall metrics per flow and a policy comparison with lift versus the best baseline.", "A flow selector reveals the seven-stage table, the policy table and two worked examples.", "‘Explain with Qwen3-VL’ calls the live API for grounded rationales.", "Hybrid+XGBoost leads in every flow: from +1% (warm, strong) to +183% (cold-start)."],
    pointsY: 2.2, pointsH: 3.8, cap: "Streamlit Tab 6 (top of the page).", imgH: 5.3 });

  shotSlide("Scene 10 · Sam checks health and watches latency (Tab 5)", ASSET("s_tab5.png"), {
    who: "Sam wants to know the service is healthy and what a request costs.",
    points: ["GPU name, VRAM used (the 30B VLM shares the card), index backend and VLM status at a glance.", "Latency percentiles per stage from the benchmark.", "A log-tail viewer for pipeline, training, API and VLM logs.", "A live payload tester sends real requests to the API."],
    pointsY: 2.2, pointsH: 3.5, cap: "Streamlit Tab 5 (top of the page).", imgH: 5.3 });

  s = L.content("Scene 10b · Sam integrates through the API (Swagger)");
  T(s, "Four endpoints, JSON in and out, documented and try-it-out at /apidocs/.", { x: 0.6, y: 1.4, w: 4.4, h: 0.8, fontSize: 13, italic: true, color: C.MUTED });
  T(s, ["curl -s -X POST :5000/api/v1/substitute \\", "  -H 'Content-Type: application/json' -d '{", "  \"sku_id\": \"sku_0021\",", "  \"node\": \"STORE_FL_01\",", "  \"k\": 4, \"rationale\": true }'"].join("\n"), { x: 0.6, y: 2.3, w: 4.4, h: 1.9, fontFace: "Courier New", fontSize: 10.5, color: "1B5E4A", fill: { color: C.PALEG } });
  bullets(s, ["Returns ranked candidates, score breakdown, badges, optional rationale, per-stage latencies and the rejection audit.", "Errors are 400 with a clear message; image paths are restricted to the project.", "/api/v1/feedback closes the loop: impressions, clicks and cart recoveries update the live KPIs."], { x: 0.6, y: 4.4, w: 4.4, h: 2.2, fontSize: 12.5, gap: 6 });
  pic(s, ASSET("s_swagger.png"), 5.3, 1.35, 7.4, 5.3, { frame: true, align: "right", valign: "top" });
};
