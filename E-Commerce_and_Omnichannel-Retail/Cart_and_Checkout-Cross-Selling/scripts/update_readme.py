"""Regenerate the auto-generated flows + screenshots section of README.md from outputs/metrics/flow_results.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- FLOWS:START -->", "<!-- FLOWS:END -->"
SHOTS = [("01_live_cart_checkout", "Tab 1 - live cart with attach probabilities, source tags and free-shipping badges"),
         ("02_live_cart_bopis_scenario", "Tab 1 - one-click BOPIS Store #102 tech scenario"),
         ("03_flows_overview_free_shipping", "Tab 2 - End-to-End Flows: scorecard, population funnel, free-shipping example"),
         ("04_flow_bopis_example1", "Flow 2 - BOPIS store parity, example 1"),
         ("05_flow_substitute_example1", "Flow 3 - substitute suppression"),
         ("06_flow_substitute_example2", "Flow 3 - price anchoring"),
         ("07_flow_complete_example1", "Flow 4 - Complete the Look with the live qwen3-vl stylist"),
         ("08_rules_guardrail_xray", "Tab 3 - Rules & Guardrail X-Ray"),
         ("09_model_graph_explorer", "Tab 4 - Model & Graph Explorer"),
         ("10_evaluation_gpu_telemetry", "Tab 5 - Evaluation & GPU telemetry")]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build() -> str:
    fr = json.loads((ROOT / "outputs/metrics/flow_results.json").read_text(encoding="utf-8"))
    pop = fr["overall"]["population"]
    o = ["## 9. End-to-end flows (Streamlit tab 2, `src/flows.py`)", "",
         "Four flows, two real held-out test baskets each (cart = basket prefix, **target** = the item the shopper actually added next). "
         "Every request is traced through four stages and judged against the target. Numbers below are generated from "
         "`outputs/metrics/flow_results.json` (`python run_pipeline.py --flows-only`, then `python scripts/update_readme.py`).", "",
         "```mermaid", "flowchart LR",
         "  C[Cart + mode + threshold] --> R1[1 Retrieval<br/>PMI/Swing + SASRec + Visual -> RRF 150]",
         "  R1 --> R2[2 Ranker<br/>P attach x margin^a x bridge boost -> top 50]",
         "  R2 --> R3[3 Guardrails<br/>dedupe, BOPIS, substitutes, price cap, L2 diversity]",
         "  R3 --> R4[4 Carousel + KPIs<br/>optional VLM stylist]",
         "  R1 -.target retrieved?.-> M[(stage metrics)]", "  R2 -.target rank?.-> M", "  R3 -.target blocked?.-> M", "  R4 -.target shown?.-> M", "```", "",
         f"### Overall scorecard ({pop['n_carts']:,} test carts, live pipeline, each cart in its own fulfilment mode)", "",
         "| Stage | Metric | Value |", "|---|---|---|",
         f"| 1 Retrieval | target in the 150 candidates | **{pct(pop['retrieval']['target_recall@150'])}** |",
         f"| 1 Retrieval | multi-source candidates / cart (agreement between retrievers) | {pop['retrieval']['mean_multi_source_candidates']:.1f} |",
         f"| 2 Ranking | target in ranker top-10 / top-50 | **{pct(pop['ranking']['target_hit@10'])}** / {pct(pop['ranking']['target_hit@50'])} |",
         f"| 2 Ranking | mean top-1 attach probability | {pct(pop['ranking']['mean_top1_attach_prob'])} |",
         f"| 3 Guardrails | mean funnel (ranked -> carousel) | {pop['rules']['mean_funnel']['ranked']:.0f} -> {pop['rules']['mean_funnel']['after_bopis']:.1f} (BOPIS) -> "
         f"{pop['rules']['mean_funnel']['after_substitute']:.1f} (substitutes) -> {pop['rules']['mean_funnel']['after_price_cap']:.1f} (price cap) -> {pop['rules']['mean_funnel']['final']:.1f} (diversity) |",
         f"| 3 Guardrails | target blocked by a rule | {pct(pop['rules']['target_blocked_rate'])} |",
         f"| 4 Carousel | target in the 6-slot carousel | **{pct(pop['carousel']['target_hit@6'])}** |",
         f"| 4 Carousel | expected attach rate / AOV lift / margin lift | {pct(pop['carousel']['mean_expected_attach_rate'])} / +${pop['carousel']['mean_expected_aov_lift_usd']:.2f} / +${pop['carousel']['mean_expected_margin_lift_usd']:.2f} |",
         f"| End-to-end | latency p50 / p95 (no VLM) | {pop['carousel']['p50_total_ms']:.1f} / {pop['carousel']['p95_total_ms']:.1f} ms |",
         "", f"All 8 hand-traced examples: target retrieved {pct(fr['overall']['examples']['target_retrieved'])}, "
         f"target shown in the carousel {pct(fr['overall']['examples']['target_in_carousel'])} "
         "(the two guardrail examples deliberately show a target being blocked).", "",
         "![flow metrics](outputs/plots/flow_metrics.png)", ""]
    mp = ROOT / "outputs/metrics/model_flow_matrix.json"
    if mp.exists():
        mm = json.loads(mp.read_text(encoding="utf-8"))["by_segment"]
        segs = list(mm)
        names = list(mm[segs[0]]["models"])
        o += ["### Every model across flows and segments (HitRate@10)", "",
              "Same 8 models scored on the populations behind each flow and on three verticals "
              "(`python -m src.engine.evaluation` writes `outputs/metrics/model_flow_matrix.json`). Flows 3 and 4 use all carts.", "",
              "| Model | " + " | ".join(f"{g} (n={mm[g]['n_carts']})" for g in segs) + " |", "|---|" + "---|" * len(segs)]
        for m in names:
            o.append(f"| {m} | " + " | ".join(f"{mm[g]['models'][m]['HitRate@10']:.3f}" for g in segs) + " |")
        o += ["", "Simulated AOV lift % for the same grid:", "",
              "| Model | " + " | ".join(segs) + " |", "|---|" + "---|" * len(segs)]
        for m in names:
            o.append(f"| {m} | " + " | ".join(f"{mm[g]['models'][m]['Simulated_AOV_Lift_%']:.2f}" for g in segs) + " |")
        o.append("")
    for n, f in enumerate(fr["flows"], 1):
        p = f["population"]
        fu = p["rules"]["mean_funnel"]
        o += [f"### Flow {n}: {f['title']}", "", f["description"], "",
              "```mermaid", "flowchart LR",
              f"  A[\"1 Retrieval<br/>{fu['retrieved']:.0f} candidates<br/>target found {pct(p['retrieval']['target_recall@150'])}\"] --> "
              f"B[\"2 Ranking<br/>top 50<br/>target in top-10 {pct(p['ranking']['target_hit@10'])}\"] --> "
              f"C[\"3 Guardrails<br/>50 -> {fu['after_bopis']:.1f} -> {fu['after_substitute']:.1f} -> {fu['after_price_cap']:.1f} -> {fu['final']:.1f}<br/>target blocked {pct(p['rules']['target_blocked_rate'])}\"] --> "
              f"D[\"4 Carousel<br/>target shown {pct(p['carousel']['target_hit@6'])}<br/>attach {pct(p['carousel']['mean_expected_attach_rate'])}\"]", "```", "",
              f"Population ({p['n_carts']:,} carts): retrieved **{pct(p['retrieval']['target_recall@150'])}**, ranker top-10 **{pct(p['ranking']['target_hit@10'])}**, "
              f"blocked by rules {pct(p['rules']['target_blocked_rate'])}, carousel **{pct(p['carousel']['target_hit@6'])}**, "
              f"{p['carousel']['mean_bridging_in_carousel']:.2f} free-shipping bridges per carousel, p50 {p['carousel']['p50_total_ms']:.1f} ms.", "",
              "| Example | Cart -> target | Retrieval | Ranking | Guardrails | Carousel & KPIs |", "|---|---|---|---|---|---|"]
        for e in f["examples"]:
            s = e["stages"]
            cart = " + ".join(f"{c['category_l3']} ${c['price']:.0f}" for c in e["cart"])
            r, k, ru, ca = s["retrieval"], s["ranking"], s["rules"], s["carousel"]
            fun = ru["funnel"]
            mode = e["fulfillment_mode"] + (f" @ {e['store_id']}" if e["store_id"] else "")
            drops = ", ".join(f"{a} {b}" for a, b in ru["drops_by_reason"].items()) or "none"
            o.append(f"| {e['label']}<br>{mode}, threshold ${e['free_shipping_threshold']:.0f} | {cart} -> **{e['target']['category_l3']} ${e['target']['price']:.0f}** | "
                     f"{r['n_candidates']} candidates ({r['multi_source']} multi-source); target RRF rank {r['target_rrf_rank']} | "
                     f"top-1 P {pct(k['top1_attach_prob'])}; target rank {r['target_rrf_rank']} -> **{k['target_ranker_rank']}**; {k['bridging_in_ranked']} bridging in top-50 | "
                     f"{fun['ranked']} -> {fun['final']}; drops: {drops}; target blocked: {ru['target_blocked_by'] or 'no'} | "
                     f"target shown: **{ca['target_in_carousel']}** (pos {ca['target_position']}); AOV ${ca['kpis']['cart_total']:.0f} -> ${ca['kpis']['projected_new_aov']:.0f}, "
                     f"attach {pct(ca['kpis']['expected_attach_rate'])}, margin +${ca['kpis']['expected_margin_lift']:.2f}; {ca['total_ms']:.0f} ms |")
        o.append("")
        for e in f["examples"]:
            if e["styling"]:
                o.append(f"* **{e['label']}** - VLM headline *\"{e['styling']['headline']}\"*, harmony {e['styling']['visual_harmony_score']}/10, "
                         f"source `{e['styling']['source']}`, VLM {e['latency_ms']['vlm_ms']:.0f} ms (first call; later calls are cached).")
        o.append("")
    o += ["### Streamlit screenshots (`outputs/screenshots/`)", "",
          "Regenerate with `python scripts/capture_screenshots.py` (Playwright, headless).", ""]
    for name, cap in SHOTS:
        if (ROOT / "outputs/screenshots" / f"{name}.png").exists():
            o += [f"**{cap}**", "", f"![{name}](outputs/screenshots/{name}.png)", ""]
    return "\n".join(o)


def main() -> None:
    p = ROOT / "README.md"
    text = p.read_text(encoding="utf-8")
    block = f"{START}\n{build()}\n{END}"
    if START in text:
        a, b = text.index(START), text.index(END) + len(END)
        text = text[:a] + block + text[b:]
    else:
        text = text.replace("## Layout", block + "\n\n## Layout", 1)
    p.write_text(text, encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
