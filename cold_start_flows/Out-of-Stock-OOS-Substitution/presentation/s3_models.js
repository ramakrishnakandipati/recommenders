// Section 3: every model/component and the four ranking policies.
const L = require("./lib.js");
const { pres, D, C, T, bullets, card, stat, pill, note, pic, table, barChart, badge, f2, f3, pc, P, state, ASSET, OUTP, FH, FL, POL_ORDER, POLC } = L;
const { divider } = require("./s1_intro.js");

function modelCard(o) {
  const s = L.content(o.title);
  badge(s, o.icon, 0.6, 1.4, 0.7, o.color);
  T(s, o.tag, { x: 1.45, y: 1.4, w: 5.2, h: 0.75, fontSize: 13.5, italic: true, color: C.MUTED, valign: "middle" });
  T(s, "How it works", { x: 0.6, y: 2.3, w: 5.9, h: 0.35, fontSize: 15, bold: true, color: C.NAVY, fontFace: FH });
  bullets(s, o.how, { x: 0.6, y: 2.7, w: 5.9, h: 2.5, fontSize: 12.5, gap: 4 });
  card(s, 0.6, 5.3, 2.9, 1.35, { title: "Strengths", body: o.pros, fill: C.PALEG, bodySize: 11.5, titleColor: C.GREEN });
  card(s, 3.6, 5.3, 2.9, 1.35, { title: "Limits", body: o.cons, fill: C.PALER, bodySize: 11.5, titleColor: C.RED });
  const n = o.stats.length;
  o.stats.forEach((st, i) => stat(s, 6.9 + (i % 2) * 2.95, 1.4 + Math.floor(i / 2) * 1.6, 2.8, 1.45, st[0], st[1], st[2] || o.color, { valSize: 28, labSize: 11 }));
  if (o.pol) table(s, [["Recall@5 by flow", "Recall@5", "NDCG@5", "MRR"]].concat(L.FLOW_KEYS.map((f) => [L.FLOW_SHORT[f], f3(L.FP(f, o.pol, "recall@5")), f3(L.FP(f, o.pol, "ndcg@5")), f3(L.FP(f, o.pol, "mrr"))])), { x: 6.9, y: 4.75, w: 5.8, colW: [2.4, 1.1, 1.15, 1.15], fs: 11, rowH: 0.31, hdr: o.color });
  if (o.rows) table(s, o.rows, { x: 6.9, y: 1.4 + Math.ceil(n / 2) * 1.6 + 0.1, w: 5.75, fs: 11, colW: o.colW, align: ["left"].concat(o.rows[0].slice(1).map(() => "center")), rowH: 0.36 });
  return s;
}

module.exports = async function () {
  divider(3, "Models and policies compared", "Every component, what it learns, where it runs, and how the four ranking policies differ",
    ["Model inventory", "Policies", "Graph", "CLIP content", "Hybrid fusion", "XGBoost", "Qwen3-VL", "Capability matrix"]);

  let s = L.content("Model and component inventory");
  table(s, [["#", "Model / component", "Role", "Technology", "Runs on", "Fitted from", "Artifact"],
    ["1", "Co-visitation graph", "behavioural similarity, evidence count N_i", "torch dense/sparse, PPMI", "CUDA", "graph-split events", "covisitation_graph.pt"],
    ["2", "CLIP ViT-B-32", "image + text embeddings (512-d)", "open_clip, fp16", "CUDA", "pretrained, frozen", "multimodal_embeddings.npy"],
    ["3", "Vector index", "nearest-neighbour search", "FAISS (gpu→cpu→torch chain)", "CPU (Windows)", "embeddings", "faiss_multimodal.index"],
    ["4", "α fusion", "weights graph vs content per source SKU", "rule: N / (N + τ)", "CPU", "τ = 15 (config)", "settings.py"],
    ["5", "Guardrail validator", "hard facets, node stock, price cap", "per-leaf rules", "CPU", "domain rules", "feature_store.py"],
    ["6", "XGBoost re-ranker", "P(accept) on 11 features", "xgboost 2.1.4, hist", "CUDA train, CPU/CUDA infer", "rank_train / rank_val", "substitution_ranker_xgb.json"],
    ["7", "Qwen3-VL-30B-A3B", "facet extraction, shopper rationales", "OpenAI-compatible server", "GPU (LM Studio)", "pretrained, not fine-tuned", "vlm_inference.log"],
    ["8", "Deterministic fallbacks", "hash encoder, regex extractor, templates", "plain Python", "CPU", "n/a", "tests run VLM-free"]],
    { x: 0.6, y: 1.4, w: 12.1, colW: [0.4, 1.9, 2.8, 2.2, 1.45, 1.6, 1.75], fs: 11, align: ["center", "left", "left", "left", "left", "left", "left"], rowH: 0.52 });
  note(s, "Only models 1 and 6 are trained here; CLIP and Qwen3-VL are used as shipped, which keeps the project reproducible in under two minutes.", 6.4);

  // policies
  s = L.content("Four ranking policies, one pool, different signals");
  table(s, [["Policy", "Candidate pool", "Ranking signal", "Facet + price guardrails", "Learned", "Purpose in the study"],
    [{ text: "Graph-only", options: { color: C.BLUE } }, "same leaf, in stock", "co-visitation score", "no", "no", "behavioural baseline"],
    [{ text: "Content-only", options: { color: C.ORANGE } }, "same leaf, in stock", "CLIP joint cosine", "no", "no", "content baseline (cold-start capable)"],
    [{ text: "Hybrid", options: { color: "00997A" } }, "same leaf, in stock, facets, price", "α·graph + (1−α)·content", "yes", "no", "the proposed fusion"],
    [{ text: "Hybrid + XGBoost", options: { color: C.VIOLET } }, "same as Hybrid", "XGBoost P(accept)", "yes", "yes", "the production configuration"]],
    { x: 0.6, y: 1.5, w: 12.1, colW: [1.9, 2.6, 2.2, 2.1, 1.0, 2.3], fs: 12.5, align: ["left", "left", "left", "center", "center", "left"], rowH: 0.62 });
  card(s, 0.6, 4.75, 5.9, 1.8, { title: "Why the baselines skip guardrails", body: "Graph-only and Content-only represent what each signal alone would show. Their attribute-equivalence precision (0.861 and 0.385) is the cost of having no rules.", fill: C.PALEB, icon: "scale", color: C.BLUE, bodySize: 12 });
  card(s, 6.8, 4.75, 5.9, 1.8, { title: "Fairness of the comparison", body: "All four policies rank the same SKUs for the same held-out events; positives are only the SKU the shopper switched to and recovered the cart with.", fill: C.PALEG, icon: "check", color: C.GREEN, bodySize: 12 });

  const co = D.summary.cold_vs_warm;
  const po = (p, k) => P(p, k);
  modelCard({ title: "Model 1 · Co-visitation graph (behaviour)", icon: "graph", color: C.BLUE, tag: "“Shoppers who could not buy X chose Y”: directed, time-decayed, PMI-weighted.",
    how: ["Each (OOS SKU → switched SKU) pair inside a session and leaf gets weight exp(−λΔt).", "Row-normalise to transition probabilities; PPMI removes popularity bias.", "N_i (history count) tells the system how much to trust the row.", "Dense CUDA tensors for 1,500 × 1,500; built in " + D.graph.seconds + " s."],
    pros: "Captures real preferences, hard to fake with looks; strongest where history is deep.", cons: "Blind to SKUs with N = 0; noisy when N is small.",
    pol: "Graph-only", stats: [[f3(po("Graph-only", "recall@5")), "overall Recall@5"], [f3(co.warm["Graph-only"]["recall@5"]), "warm Recall@5", C.GREEN], [f3(co.cold["Graph-only"]["recall@5"]), "cold-start Recall@5", C.RED], [pc(po("Graph-only", "aep@5"), 1), "attribute-equivalence@5", C.ORANGE]] });

  modelCard({ title: "Model 2 · CLIP ViT-B-32 content similarity", icon: "image", color: C.ORANGE, tag: "“Looks and reads like X”: joint image + text embedding, searched with FAISS.",
    how: ["open_clip ViT-B-32 (laion2b_s34b_b79k), fp16 on CUDA, " + D.encoder.seconds.toFixed(0) + " s for 1,500 SKUs.", "Joint vector = L2-normalised mean of image and text vectors.", "Separate s_visual and s_text become ranker features.", "FAISS top-300 gives the retrieval pool; new SKUs are added live."],
    pros: "Works with zero history; understands colour, silhouette, text.", cons: "Ignores hard attributes (size, wattage) and behaviour; our rendered icons carry little beyond colour/shape.",
    pol: "Content-only", stats: [[f3(po("Content-only", "recall@5")), "overall Recall@5"], [f3(co.cold["Content-only"]["recall@5"]), "cold-start Recall@5", C.GREEN], [f3(co.warm["Content-only"]["recall@5"]), "warm Recall@5", C.RED], [pc(po("Content-only", "aep@5"), 1), "attribute-equivalence@5", C.RED]] });

  modelCard({ title: "Model 3 · α-weighted hybrid fusion + guardrails", icon: "scale", color: C.AQUA, tag: "Trust behaviour in proportion to evidence; never trade away a hard rule.",
    how: ["α = N/(N+τ) per source SKU; manual override available.", "Both signals min-max normalised over surviving candidates.", "Guardrails run first: leaf → hard facets → stock ≥ 2 → price cap.", "Ranks by α·graph + (1−α)·content."],
    pros: "Smooth hand-over from content to behaviour; explainable; cheap (no training).", cons: "τ is a single global constant; weights are not learned per category.",
    pol: "Hybrid", stats: [[f3(po("Hybrid", "recall@5")), "overall Recall@5"], [f3(co.cold.Hybrid["recall@5"]), "cold-start Recall@5", C.GREEN], [f3(co.warm.Hybrid["recall@5"]), "warm Recall@5", C.GREEN], [pc(po("Hybrid", "aep@5"), 0), "attribute-equivalence@5", C.GREEN]] });

  const xg = D.xgb;
  modelCard({ title: "Model 4 · XGBoost re-ranker (P(accept))", icon: "tree", color: C.VIOLET, tag: "Learns which eligible candidate a shopper is likely to accept and recover the cart with.",
    how: ["11 features: three similarities, hybrid score, α, price/unit-price ratios, margin and rating deltas, brand match, stock depth.", "GPU hist trees, early stopped at round " + xg.best_round + "; native SHAP.", "Trained on rank_train, tuned on rank_val, scored on test.", "Per-request scoring on a CPU copy (thread-safe); large batches on CUDA."],
    pros: "Adds +" + (100 * (po("Hybrid+XGBoost", "recall@5") - po("Hybrid", "recall@5"))).toFixed(1) + " pt Recall@5 over the fusion score; calibrated (ECE " + xg.test.ece.toFixed(4) + ").", cons: "Learns the synthetic acceptance model; gains may differ on real data.",
    pol: "Hybrid+XGBoost", stats: [[f3(po("Hybrid+XGBoost", "recall@5")), "overall Recall@5"], [f3(co.cold["Hybrid+XGBoost"]["recall@5"]), "cold-start Recall@5", C.GREEN], [f3(xg.test.auc), "test AUC"], [f3(xg.test.aucpr), "test AUCPR (base " + f3(xg.test.base_rate) + ")"]] });

  const lat = D.latency.stages_ms;
  modelCard({ title: "Model 5 · Qwen3-VL-30B-A3B (explain and enrich)", icon: "robot", color: C.GREEN, tag: "A local VLM that reads images and phrases facts; it never selects substitutes.",
    how: ["Served by LM Studio at 127.0.0.1:1234 (OpenAI-compatible).", "Cold-start: image + title → JSON facets; title/spec facts override visual guesses.", "Rationales: one batched call, numeric-grounding check, template fallback.", "30 s circuit breaker; CI and tests run with the VLM off."],
    pros: "Zero-shot reading of new products; natural phrasing; local, private, no per-call cost.", cons: "~1 s+ per call and shares the 24 GB GPU; output must be validated.",
    stats: [[(lat.vlm_rationale_ms.p50 / 1000).toFixed(2) + " s", "rationale batch p50"], [(lat.vlm_rationale_ms.p95 / 1000).toFixed(2) + " s", "rationale batch p95", C.ORANGE], ["≈ 1–3 s", "facet extraction per image"], ["0", "tests that need the VLM", C.GREEN]] });

  // capability matrix
  s = L.content("Capability matrix: what each policy can and cannot do");
  const Y = { text: "✓", options: { color: C.GREEN, bold: true, fontSize: 16 } }, N = { text: "✗", options: { color: C.RED, bold: true, fontSize: 16 } };
  const rows = [["Policy", "Uses behaviour", "Uses content", "Cold-start ready", "Hard guardrails", "Learned re-rank", "Recall@5", "Cold R@5", "AEP@5"]];
  [["Graph-only", Y, N, N, N, N], ["Content-only", N, Y, Y, N, N], ["Hybrid", Y, Y, Y, Y, N], ["Hybrid+XGBoost", Y, Y, Y, Y, Y]].forEach((r) => {
    const p = r[0];
    rows.push([{ text: p, options: { color: POLC[p], bold: true } }].concat(r.slice(1)).concat([f3(po(p, "recall@5")), f3(co.cold[p]["recall@5"]), f3(po(p, "aep@5"))]));
  });
  table(s, rows, { x: 0.6, y: 1.5, w: 12.1, colW: [2.3, 1.3, 1.2, 1.3, 1.3, 1.3, 1.2, 1.1, 1.1], fs: 13, rowH: 0.7, align: ["left"].concat(Array(8).fill("center")) });
  card(s, 0.6, 5.3, 12.1, 1.3, { title: "Reading it", body: "No single signal is enough: graph-only fails cold-start, content-only fails equivalence and warm accuracy. The hybrid fixes both; the ranker adds a smaller, consistent lift on top.", fill: C.PALEB, bodySize: 13 });
};
