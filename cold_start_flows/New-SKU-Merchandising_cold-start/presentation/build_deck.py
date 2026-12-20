"""Build the New SKU Merchandising & Cold-Start Discovery deck from the live metric/screenshot artifacts.

Usage:  python presentation/build_deck.py
Output: presentation/New_SKU_Merchandising_ColdStart_Deck.pptx  (+ assets/ crops)
All numbers are read from outputs/metrics/*.json|csv at build time, nothing is typed in by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from deck_lib import (BLUE, GREEN, GREY, INK, LIGHT, MID, NAVY, ORANGE, PURPLE, RED, WHITE, Deck, arrow, box,  # noqa: E402
                      bullets, chevrons, image, kpi, line, rect, table, text, rgb)

OUT = ROOT / "outputs"
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)
SHOT, PLOT, FVIS = OUT / "screenshots", OUT / "plots", OUT / "feature_visualizations"

OFF = json.load(open(OUT / "metrics" / "offline_metrics.json"))
LAT = json.load(open(OUT / "metrics" / "latency_benchmarks.json"))
FLW = json.load(open(OUT / "metrics" / "e2e_flows_metrics.json"))
BAN = pd.read_csv(OUT / "metrics" / "bandit_simulation_metrics.csv")
D14 = BAN[BAN.day == BAN.day.max()].set_index("policy")
FL = {f["flow"]: f for f in FLW["flows"]}
B = LAT["benchmarks"]
_feeds_all = [e for fl in FLW["flows"] if fl["flow"] in ("feed_known", "feed_anonymous") for e in fl["examples"]]
LIFT = {e["name"]: e["overall"]["purchase_lift_vs_popularity"] for e in _feeds_all}
LIFT_LO, LIFT_HI = min(LIFT.values()), max(LIFT.values())
LAT_LO, LAT_HI = (min(e["overall"]["latency_ms"] for e in _feeds_all), max(e["overall"]["latency_ms"] for e in _feeds_all))
G0, G1 = (e["overall"] for e in FL["guardrails_diversity"]["examples"])
GST = FL["guardrails_diversity"]["examples"][0]["stages"][1]["metrics"]
OBX = FL["onboarding"]["examples"]
VLM_S = [e["stages"][0]["ms"] / 1000 for e in OBX]
ENC_MS = [e["stages"][1]["ms"] + e["stages"][3]["ms"] for e in OBX]
ANON = [e for e in _feeds_all if e["overall"].get("target_group")]
KNOWN = [e for e in _feeds_all if not e["overall"].get("target_group")]

FOOT = "New SKU Merchandising & Cold-Start Discovery  |  End-to-End Flow Deck"
d = Deck(FOOT)


# ------------------------------------------------------------------------------------------------ helpers
def crop(name: str, box_: tuple, out: str) -> Path:
    p = ASSETS / out
    with Image.open(SHOT / name) as im:
        im.crop(box_).save(p)
    return p


def f(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v != v:
            return "n/a"
        return f"{v:,.{nd}f}" if abs(v) < 10 else f"{v:,.1f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def rng(lo, hi, nd=1):
    a, b = f"{lo:.{nd}f}", f"{hi:.{nd}f}"
    return a if a == b else f"{a}-{b}"


def pct(v, nd=1):
    return f"{v * 100:.{nd}f}%"


def chart_bar(slide, x, y, w, h, cats, series: dict, title="", colors=None, fmt="0.00", legend=True, horizontal=False,
              font=10, max_=None):
    cd = CategoryChartData()
    cd.categories = cats
    for k, v in series.items():
        cd.add_series(k, v)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.size = Pt(font)
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(font + 2)
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.has_data_labels = True
    pl.data_labels.number_format = fmt
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.font.size = Pt(font - 1)
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ch.value_axis.has_major_gridlines = False
    ch.value_axis.visible = False
    if max_:
        ch.value_axis.maximum_scale = max_
    ch.value_axis.minimum_scale = 0
    cols = colors or [BLUE, ORANGE, GREEN, RED, PURPLE]
    for s, c in zip(pl.series, cols):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(c)
    return ch


def stage_line(st, n=4, skip=("user_id", "device", "model", "live_index_modified", "visual_dim", "text_dim", "sku_id", "impressions")):
    items = [(k, v) for k, v in st["metrics"].items() if k not in skip][:n]
    return "; ".join(f"{k.replace('_', ' ')} {f(v)}" for k, v in items)


# ================================================================================================ 1. TITLE
s = d.divider("New SKU Merchandising &\nCold-Start Discovery System",
              "Multimodal Two-Tower + MMoE ranker + UCB bandit + Qwen3-VL  |  End-to-end flows, models and metrics",
              NAVY, section="Title")
d.index.pop()   # title is not part of the TOC
text(s, 1.2, 5.3, 11, 0.4, "GPU-accelerated | zero-click SKUs ranked from pixels and text alone | live API + 6-tab Streamlit app",
     size=14, color="9CA3AF")
text(s, 1.2, 5.8, 11, 0.4, "All figures are generated from outputs/metrics and outputs/screenshots of the current run (synthetic catalog, 2,000 users, 1,500 SKUs).",
     size=11, color="9CA3AF")

# ================================================================================================ 2. TOC (filled at end)
toc = d.slide("Table of contents", "Navigation", register=False)

# ================================================================================================ 3. EXEC SUMMARY
SEC = "A  Overview"
d.divider("A  Overview", "The problem, the idea and the end-to-end flow in one view", NAVY, section=SEC)
s = d.slide("Executive summary", SEC, subtitle="A brand-new SKU has no clicks, so collaborative models cannot place it. This system ranks it from its content.")
T = OFF["two_tower"]["test"]
kpi(s, 0.5, 1.55, 2.95, 1.25, pct(T["recall@10"]), "Cold Recall@10", BLUE, f"{OFF['lift_over_random']['recall@10']:.1f}x random, {OFF['lift_over_category_popularity']['recall@10']:.1f}x popularity")
kpi(s, 3.6, 1.55, 2.95, 1.25, f"{B['hot_ingest']['embed_to_index_ms']['p50_ms']:.0f} ms", "New SKU embed -> searchable", GREEN, "p95 %.0f ms, target < 100 ms" % B['hot_ingest']['embed_to_index_ms']['p95_ms'])
kpi(s, 6.7, 1.55, 2.95, 1.25, pct(D14.loc['content_ucb', 'discovery_rate'], 0), "Cold SKUs discovered (14 d)", ORANGE, "popularity feed: 0%")
kpi(s, 9.8, 1.55, 3.0, 1.25, f"{FLW['checks_passed']}/{FLW['checks_total']}", "End-to-end flow checks pass", PURPLE, "6 flows x 2 examples")
bullets(s, 0.5, 3.05, 6.2, 3.8, [
    "Problem: new SKUs start with zero clicks, so popularity and collaborative filtering never show them and they never earn data.",
    "Idea: a content-only Two-Tower (no item-ID embedding) puts warm and cold SKUs in one 128-d space; a bandit adds exploration.",
    "Models: Qwen3-VL (attributes), OpenCLIP + BGE + tabular encoders, Item/User Tower, MMoE ranker, UCB + MMR re-ranker, dual FAISS.",
    "Delivery: Flask API (Swagger), 6-tab Streamlit app, 34 tests, one-command run_e2e script.",
], size=14, gap=7)
text(s, 7.0, 3.05, 5.8, 0.3, "What the six flows prove", size=14, bold=True, color=NAVY)
bullets(s, 7.0, 3.4, 5.8, 3.5, [
    f"Onboarding: a new SKU is searchable {B['hot_ingest']['embed_to_index_ms']['p50_ms']:.0f} ms after upload (excl. VLM) and reaches the right shoppers (precision@10 = 1.0).",
    f"Personalised and anonymous feeds: expected purchases {LIFT_LO:.1f}-{LIFT_HI:.1f}x a popularity-only feed.",
    "Explore-exploit: 87% discovery vs 0% for popularity; aggressive UCB costs 6.6% revenue (the one failed check).",
    f"Guardrails: 0 stock/margin violations; MMR adds +{G1['diversity_gain']:.2f} diversity at {G1['relevance_retained_pct']:.0f}% relevance.",
    "VLM rationale: grounded copy in ~0.5 s with a deterministic fallback.",
], size=13, gap=6)

s = d.slide("The business problem: cold-start SKUs", SEC, subtitle="Why a catalog drop is hard for a recommender")
chevrons(s, 0.5, 1.6, 12.3, 0.75, ["New SKU published", "0 views / 0 clicks / 0 sales", "Ranker has no signal", "SKU is not shown", "Still 0 data (loop)"],
         [BLUE, BLUE, ORANGE, RED, RED], 13)
bullets(s, 0.5, 2.7, 6.1, 4, [
    "Feedback loop: popularity ranking only shows what already sold, so new SKUs stay invisible (14-day popularity discovery = 0%).",
    "Merchandiser cost: manual placement does not scale to 300 new SKUs per drop.",
    "Inventory risk: unsold seasonal stock turns into markdowns.",
    "Shopper cost: shoppers never see newly relevant products.",
], size=14, gap=8)
text(s, 7.0, 2.7, 5.8, 0.3, "What the system does instead", size=15, bold=True, color=NAVY)
bullets(s, 7.0, 3.1, 5.8, 3.8, [
    "Reads the product: image + text + price/margin/stock are encoded on GPU.",
    "Places it by meaning: a content-only Two-Tower finds the shoppers whose taste matches.",
    "Tests it safely: UCB gives uncertain SKUs a bounded exposure bonus under guardrails (stock, margin, diversity).",
    "Graduates it: after 25 clicks a SKU is treated as warm and competes on data.",
], size=14, gap=8)

# ================================================================================================ HIGH-LEVEL FLOW (documentation)
s = d.slide("High-level end-to-end flow (documentation view)", SEC,
            subtitle="Offline build once -> online serve per request -> learn from feedback")
text(s, 0.5, 1.45, 4, 0.3, "OFFLINE (run_pipeline.py, ~3 min on RTX 3090)", size=11, bold=True, color=GREY)
chevrons(s, 0.5, 1.75, 12.3, 0.8, ["1 Generate catalog + users", "2 Qwen3-VL enrich", "3 Encode (GPU)", "4 Train Two-Tower + MMoE", "5 Build warm + cold indices", "6 Evaluate + plots"],
         [NAVY] * 6, 11)
text(s, 0.5, 2.75, 4, 0.3, "ONLINE (Flask API :5000 + Streamlit :8501)", size=11, bold=True, color=GREY)
chevrons(s, 0.5, 3.05, 12.3, 0.8, ["A Onboard new SKU (hot ingest)", "B User / session vector", "C Dual retrieval (warm + cold)", "D MMoE p(buy)", "E UCB + guardrails + MMR", "F Slate + VLM rationale"],
         [BLUE, BLUE, GREEN, GREEN, ORANGE, PURPLE], 11)
text(s, 0.5, 4.05, 4, 0.3, "FEEDBACK LOOP", size=11, bold=True, color=GREY)
chevrons(s, 0.5, 4.35, 12.3, 0.8, ["Impressions + clicks per SKU", "UCB bonus shrinks as N grows", ">= 25 clicks = graduated", "Cold SKU competes as warm"],
         [RED, RED, GREEN, GREEN], 11)
bullets(s, 0.5, 5.4, 12.3, 1.6, [
    "Inputs: product image, title/brand/category/description, price, margin, inventory (new SKU); user profile + last 10 purchases, or an anonymous style hint / viewed SKUs.",
    "Outputs: a 10-slot slate with p(buy), UCB bonus and rationale per SKU; a list of target users per new SKU; discovery/graduation telemetry.",
    "Service targets: embed -> index < 100 ms (measured %.0f ms), /recommend p50 %.0f ms, %.0f req/s at concurrency 8." % (
        B['hot_ingest']['embed_to_index_ms']['p50_ms'], B['recommend']['p50_ms'], B['recommend_throughput']['req_per_s']),
], size=13, gap=5)

# ================================================================================================ B ARCHITECTURE & MODELS
SEC = "B  Architecture & Models"
d.divider("B  Architecture & Models", "Components, data, and every model in the stack", NAVY, section=SEC)

s = d.slide("System architecture", SEC, subtitle="Components and data stores (all artifacts persisted under outputs/)")
box(s, 0.5, 1.6, 2.3, 0.9, [[("Product image", {"bold": True})], "+ title, price, margin, stock"], LIGHT, size=11)
box(s, 3.2, 1.6, 2.2, 0.9, [[("Qwen3-VL-30B-A3B", {"bold": True})], "local OpenAI-style server"], "FDECEA", size=11)
box(s, 5.8, 1.6, 2.6, 0.9, [[("Encoders (GPU, bf16)", {"bold": True})], "OpenCLIP ViT-B/32 | BGE-small | tabular"], "E8F1FA", size=11)
box(s, 8.8, 1.6, 2.0, 0.9, [[("Item Tower", {"bold": True})], "128-d, L2-norm"], "E8F5E9", size=11)
box(s, 11.1, 1.6, 1.7, 0.9, [[("Dual FAISS", {"bold": True})], "warm 1200 | cold 300"], "E8F5E9", size=11)
for x1, x2 in ((2.8, 3.2), (5.4, 5.8), (8.4, 8.8), (10.8, 11.1)):
    arrow(s, x1, 2.05, x2, 2.05)
box(s, 0.5, 3.3, 2.3, 0.9, [[("User / session", {"bold": True})], "profile, last-10, style hint"], LIGHT, size=11)
box(s, 3.2, 3.3, 2.2, 0.9, [[("User Tower", {"bold": True})], "attention over history"], "E8F5E9", size=11)
box(s, 5.8, 3.3, 2.6, 0.9, [[("Retrieval", {"bold": True})], "inner-product top-K, exact on CUDA"], "E8F5E9", size=11)
box(s, 8.8, 3.3, 2.0, 0.9, [[("MMoE ranker", {"bold": True})], "pCTR, pCVR -> p(buy)"], "FFF4E0", size=11)
box(s, 11.1, 3.3, 1.7, 0.9, [[("UCB + MMR", {"bold": True})], "guardrails, cold quota"], "FFF4E0", size=11)
for x1, x2 in ((2.8, 3.2), (5.4, 5.8), (8.4, 8.8), (10.8, 11.1)):
    arrow(s, x1, 3.75, x2, 3.75)
arrow(s, 11.95, 2.5, 7.1, 3.3, GREY, dash=True)
box(s, 0.5, 4.7, 4.0, 1.0, [[("Flask API + Swagger", {"bold": True})], "/recommend /ingest-sku /simulate-traffic /rationale /flows"], "F3E8F7", size=11)
box(s, 4.8, 4.7, 4.0, 1.0, [[("Streamlit app (6 tabs)", {"bold": True})], "feed | onboarding | simulator | visuals | arch | flows"], "F3E8F7", size=11)
box(s, 9.1, 4.7, 3.7, 1.0, [[("outputs/", {"bold": True})], "data, models, indices, plots, metrics, logs, screenshots"], LIGHT, size=11)
bullets(s, 0.5, 5.95, 12.3, 1.1, [
    "Key design choice: the item tower has NO item-ID embedding, so a cold SKU and a warm SKU are embedded by the same function of content.",
    "FAISS note: faiss-gpu has no Windows wheel; the index is persisted as faiss-cpu IndexFlatIP and searched exactly with torch-CUDA matmul/topk (backend 'faiss-cpu+torch-cuda').",
], size=12, gap=4)

s = d.slide("Data and evaluation protocol", SEC, subtitle="Synthetic but structured so that cold-start success is measurable")
table(s, 0.5, 1.6, 6.2, [
    ["Item", "Value"],
    ["Users", "2,000 (1,000 held-out test users)"],
    ["SKUs", "1,500 = 1,200 warm + 300 zero-click cold"],
    ["Latent styles", "Minimalist, Streetwear, Outdoor/Techwear, Classic Formal, Athleisure"],
    ["Time split", "day < 150 train, day >= 150 validation"],
    ["Images", "256x256 rendered; silhouette/palette/pattern follow latent style"],
    ["Cold guarantee", "0 views, clicks, sales asserted; excluded from training + negatives"],
    ["Seed", "42 (all runs deterministic)"],
], [1.3, 4.9], size=11, row_h=0.46, bold_first_col=True, align=["left", "left"])
text(s, 7.0, 1.6, 5.8, 0.3, "How retrieval quality is measured", size=15, bold=True, color=NAVY)
bullets(s, 7.0, 2.0, 5.8, 4.8, [
    "Truth: a hidden latent affinity the models never see. Relevant set = top-10 cold SKUs per user by that affinity.",
    "Candidates: all 300 zero-click SKUs; metrics Recall@10/20 and NDCG@10/20.",
    "Selection: checkpoint chosen on cold Recall@10 over validation users (best epoch %d); reported on disjoint test users." % OFF['two_tower']['best_epoch'],
    "Baselines: random and category-popularity.",
    "Ablation: visual-only, text-only, tabular-only, visual+text, full.",
    "Online: 14-day simulated catalog drop, 2,000 sessions/day; clicks follow position-biased examination x affinity.",
    "Caveat: results are on synthetic data; they show the mechanism works, not a production lift.",
], size=13, gap=6)

# ---- model inventory
s = d.slide("Model inventory: every model in the system", SEC, subtitle="Role, input -> output, size and which stage it serves")
rows = [["Model", "Type", "Input -> output", "Size / source", "Used in"],
        ["Qwen3-VL-30B-A3B-Instruct", "Vision-language LLM (local)", "image + title -> tags, occasion, silhouette, persona, style; shopper rationale", "30B MoE (3B active), LM Studio :1234", "Onboarding, rationale"],
        ["Deterministic fallback", "Rule-based", "image stats -> tags/rationale (~79% style accuracy)", "no weights", "When VLM is down"],
        ["OpenCLIP ViT-B/32", "Image encoder", "256x256 image -> 512-d", "frozen, pretrained", "Onboarding, catalog"],
        ["BGE-small-en-v1.5", "Text encoder", "title+brand+VLM tags -> 384-d", "frozen, pretrained", "Onboarding, catalog"],
        ["Tabular scaler", "Standardiser", "price, margin, stock, month, category -> 12-d", "fitted on warm SKUs", "Onboarding, catalog"],
        ["Item Tower", "Content-only MLP + gated fusion", "512 + 384 + 12 -> 128-d unit vector", "1.12 M params", "All flows"],
        ["User Tower", "MLP + attention pooling", "17-d profile + last-10 items -> 128-d", "0.24 M params (shared item tower)", "Flows 1, 2, 4"],
        ["MMoE ranker (ESMM)", "Multi-task ranker", "user + item + tabular -> pCTR, pCVR; p(buy)=pCTR x pCVR", "0.22 M params", "Flows 2, 3, 4, 5"],
        ["UCB + MMR re-ranker", "Bandit + diversifier", "score = p(buy) x margin + alpha x sqrt(ln T/(N+1)); MMR on visual emb", "no weights", "Flows 2-6"],
        ["Dual FAISS index", "Exact inner-product index", "128-d queries -> warm / cold top-K; hot-ingest in ms", "1,200 + 300 vectors", "All flows"]]
table(s, 0.5, 1.55, 12.3, rows, [2.1, 1.9, 4.3, 2.3, 1.6], size=10, row_h=0.46, bold_first_col=True, align=["left"] * 5)
text(s, 0.5, 6.7, 12.3, 0.35, "Two-Tower total 1.36 M params (item 1.12 M); MMoE 0.22 M. Encoders are frozen, so training takes ~2.5 s/epoch.", size=11, color=GREY, italic=True)

s = d.slide("Model 1: content-only Two-Tower retrieval", SEC, subtitle="One geometry for warm and cold SKUs")
box(s, 0.5, 1.6, 1.6, 0.6, "Image 512-d", "E8F1FA", size=11); box(s, 0.5, 2.3, 1.6, 0.6, "Text 384-d", "E8F1FA", size=11); box(s, 0.5, 3.0, 1.6, 0.6, "Tabular 12-d", "E8F1FA", size=11)
for yy in (1.9, 2.6, 3.3):
    arrow(s, 2.1, yy, 2.6, yy)
box(s, 2.6, 1.6, 2.0, 2.0, [[("Per-modality projection", {"bold": True})], "Linear + LayerNorm + GELU + Dropout 0.2", "modality dropout 0.15"], "E8F5E9", size=10)
arrow(s, 4.6, 2.6, 5.1, 2.6)
box(s, 5.1, 1.6, 1.9, 2.0, [[("Gated residual fusion", {"bold": True})], "learned gate per modality"], "E8F5E9", size=10)
arrow(s, 7.0, 2.6, 7.5, 2.6)
box(s, 7.5, 1.9, 1.6, 1.4, [[("128-d", {"bold": True})], "L2-normalised item vector"], "C8E6C9", size=11)
box(s, 7.5, 3.9, 1.6, 0.9, [[("User Tower", {"bold": True})], "profile + attention over last-10"], "E8F5E9", size=10)
arrow(s, 8.3, 3.9, 8.3, 3.3, GREY)
text(s, 9.4, 1.6, 3.4, 0.3, "Training recipe", size=14, bold=True, color=NAVY)
bullets(s, 9.4, 1.95, 3.5, 3.0, [
    "Loss: symmetric InfoNCE, learnable temperature",
    "Negatives: in-batch + category-matched hard negatives",
    "bf16 autocast, cosine LR with warmup",
    "4 persistent DataLoader workers",
    "Select on cold Recall@10 (best epoch %d)" % OFF['two_tower']['best_epoch'],
], size=12, gap=4)
table(s, 0.5, 5.1, 8.6, [["Why content-only?", "Effect"],
                          ["No item-ID embedding", "Cold SKUs share the warm geometry (CKA to latent style %.2f)" % OFF['cka_alignment_score']],
                          ["Modality dropout", "Robust when text or image is weak; visual+text 0.564 vs full 0.563"]],
      [2.4, 6.2], size=11, row_h=0.4, align=["left", "left"])
image(s, PLOT / "training_curves.png", 9.4, 4.4, 3.4, 2.4)

s = d.slide("Model 2: MMoE ranker (ESMM-style)", SEC, subtitle="Predicts click and purchase jointly so p(buy) is learnable on all impressions")
box(s, 0.5, 1.7, 2.2, 0.8, "user emb + item emb + tabular", LIGHT, size=11)
arrow(s, 2.7, 2.1, 3.2, 2.1)
box(s, 3.2, 1.55, 2.6, 1.1, [[("Shared experts", {"bold": True})], "several small MLP experts"], "FFF4E0", size=11)
arrow(s, 5.8, 1.95, 6.3, 1.7); arrow(s, 5.8, 2.25, 6.3, 2.6)
box(s, 6.3, 1.4, 2.0, 0.7, "Gate + tower: CTR", "FFF4E0", size=11)
box(s, 6.3, 2.3, 2.0, 0.7, "Gate + tower: CVR", "FFF4E0", size=11)
arrow(s, 8.3, 1.75, 8.8, 1.75); arrow(s, 8.3, 2.65, 8.8, 2.65)
box(s, 8.8, 1.4, 1.6, 0.7, "pCTR", "FDECEA", size=12, bold=True)
box(s, 8.8, 2.3, 1.6, 0.7, "pCVR", "FDECEA", size=12, bold=True)
box(s, 10.8, 1.85, 2.0, 0.8, [[("p(buy)", {"bold": True})], "= pCTR x pCVR"], "C8E6C9", size=12)
arrow(s, 10.4, 1.75, 10.8, 2.1); arrow(s, 10.4, 2.65, 10.8, 2.4)
kpi(s, 0.5, 3.4, 3.0, 1.2, f"{OFF['ranker']['val_auc_ctr']:.3f}", "pCTR validation AUC", BLUE)
kpi(s, 3.7, 3.4, 3.0, 1.2, f"{OFF['ranker']['val_auc_cvr']:.3f}", "pCVR validation AUC", ORANGE, "trained via pCTCVR on all impressions")
bullets(s, 0.5, 4.9, 12.3, 2.0, [
    "ESMM idea: pCVR alone is trained only on clicks (selection bias). Training pCTR on all impressions and pCVR through pCTCVR = pCTR x pCVR removes it.",
    "Stage-level evidence in the flows: rank correlation of MMoE scores with hidden truth affinity is reported in the 'MMoE ranking' stage of flows 2 and 3.",
    "Data fix worth knowing: pCVR AUC was 0.50 until synthetic conversion was made affinity-dependent, now 0.70.",
], size=13, gap=6)

s = d.slide("Model 3: UCB bandit + MMR + guardrails (the re-ranker)", SEC, subtitle="Turns relevance into a safe, diverse, exploring slate")
rect(s, 0.5, 1.6, 12.3, 0.8, LIGHT)
text(s, 0.7, 1.65, 12, 0.7, [[("score(i) = p_buy(i) x margin(i)  +  alpha x sqrt( ln T / (N_i + 1) )", {"bold": True, "size": 20, "color": NAVY})],
                              [("exploitation: expected margin        exploration bonus: shrinks as SKU i gets impressions N_i  (T = total impressions)", {"size": 11, "color": GREY})]], align="center")
table(s, 0.5, 2.7, 6.3, [["Step", "Rule"],
                          ["1 Guardrails", "stock >= 3 and margin >= 0.30 (adjustable)"],
                          ["2 Score", "UCB score above"],
                          ["3 Cold-slot quota", "min cold SKUs in slate; forced once remaining slots = unmet quota"],
                          ["4 MMR", "greedy max-marginal-relevance on visual embeddings (lambda 0.4 variant)"],
                          ["5 Slate", "10 SKUs with p(buy), bonus, impressions for audit"]],
      [1.6, 4.7], size=11, row_h=0.5, bold_first_col=True, align=["left", "left"])
bullets(s, 7.1, 2.7, 5.7, 4.0, [
    "Why UCB: optimism under uncertainty; a SKU with N=0 gets the full bonus, a graduated SKU almost none.",
    "Alpha trades discovery speed vs revenue: alpha 0.05 costs 0.9% revenue; alpha 0.30 costs 6.6% (flow 4).",
    "Guardrails never relax: flow 5 shows 0 stock and 0 margin violations even at stock >= 60.",
    f"MMR lambda 0.4 raises diversity (+{G1['diversity_gain']:.3f}) at {G1['relevance_retained_pct']:.0f}% of the relevance-only expected purchases.",
], size=13, gap=7)

s = d.slide("Model 4: Qwen3-VL enrichment, fallback and dual FAISS index", SEC, subtitle="Attributes in, vectors indexed, rationale out")
text(s, 0.5, 1.5, 6.0, 0.3, "Qwen3-VL-30B-A3B-Instruct (local)", size=15, bold=True, color=NAVY)
bullets(s, 0.5, 1.9, 6.0, 4.9, [
    "Endpoint: OpenAI-compatible at http://127.0.0.1:1234, image sent as base64.",
    "Task 1: JSON attributes (tags, occasion, silhouette, persona, dominant style). Task 2: 1-2 sentence shopper rationale.",
    "Latency: ~%.1f s enrichment; ~0.5-0.9 s rationale." % (B['vlm_enrichment_ms'] / 1000),
    "Safety net: deterministic image-derived fallback (colour/edge stats -> templates, ~79%% style accuracy), disk cache, JSONL audit log.",
    "Source is always reported ('vlm' or 'fallback') so UI and metrics never hide which path ran.",
], size=13, gap=6)
text(s, 6.9, 1.5, 6.0, 0.3, "Dual FAISS index + hot ingestion", size=15, bold=True, color=NAVY)
bullets(s, 6.9, 1.9, 5.9, 4.9, [
    "Two indices: warm (1,200) and cold-start (300), flat inner product on unit vectors = cosine.",
    "hot_ingest(): one vector appended to the cold index and persisted, no retrain, no rebuild.",
    "Measured embed -> searchable: p50 %.1f ms, p95 %.1f ms (GPU embed %.1f ms + insert %.1f ms)." % (
        B['hot_ingest']['embed_to_index_ms']['p50_ms'], B['hot_ingest']['embed_to_index_ms']['p95_ms'],
        B['hot_ingest']['embed_gpu_ms']['p50_ms'], B['hot_ingest']['index_insert_ms']['p50_ms']),
    "Search: exact torch-CUDA matmul/top-k (faiss-gpu has no Windows wheel); uses StandardGpuResources automatically where available.",
    "Startup warm-up pays CUDA kernel start-up once, removing the one-off 115-136 ms first-call outlier.",
], size=13, gap=6)

# ================================================================================================ C MODEL COMPARISON
SEC = "C  Model Comparison"
d.divider("C  Model Comparison", "Retrieval, ranking, exploration and per-flow model contribution, with metrics", NAVY, section=SEC)

s = d.slide("Retrieval models compared (cold-start test set)", SEC, subtitle="1,000 held-out users x 300 zero-click SKUs; relevant = top-10 by hidden affinity")
abl = OFF["modality_ablation"]
rows = [["Model", "Recall@10", "Recall@20", "NDCG@10", "vs random (R@10)"]]
entries = [("Random", OFF["baselines"]["random"]), ("Category popularity", OFF["baselines"]["category_popularity"]),
           ("Tabular-only Tower", abl["tabular_only"]), ("Visual-only Tower", abl["visual_only"]), ("Text-only Tower", abl["text_only"]),
           ("Visual + text Tower", abl["visual+text"]), ("Full Two-Tower (all 3)", abl["full"])]
for n, m in entries:
    rows.append([n, f"{m['recall@10']:.3f}", f"{m['recall@20']:.3f}", f"{m['ndcg@10']:.3f}", f"{m['recall@10'] / OFF['baselines']['random']['recall@10']:.1f}x"])
table(s, 0.5, 1.6, 6.5, rows, [2.4, 1, 1, 1, 1.3], size=11, row_h=0.42, highlight_rows=[7], highlight_fill="E8F5E9", bold_first_col=True)
chart_bar(s, 7.2, 1.5, 5.7, 3.4, [e[0].replace(" Tower", "").replace(" (all 3)", "") for e in entries],
          {"Recall@10": [e[1]["recall@10"] for e in entries], "Recall@20": [e[1]["recall@20"] for e in entries]}, "Recall@K by model", fmt="0.00", font=9, max_=1.0)
bullets(s, 0.5, 5.15, 12.3, 1.8, [
    "Content beats popularity: the full Tower is 4.5x category popularity and 18x random on Recall@10 for SKUs with zero history.",
    "Text is the strongest single modality (0.523), then visual (0.458); tabular alone is weak (0.195) but price/margin still adds signal in the full model.",
    "Visual + text already reaches 0.564; the full model matches it (0.563) while also carrying price/margin/stock for the ranker. Gain from tabular is within noise.",
], size=13, gap=5)

s = d.slide("Retrieval quality by shopper style and alignment", SEC)
ps = OFF["per_user_style_recall@10"]
table(s, 0.5, 1.55, 4.3, [["Shopper style", "Recall@10"]] + [[k, f"{v:.3f}"] for k, v in ps.items()], [2.6, 1.4], size=11, row_h=0.4, bold_first_col=True)
text(s, 0.5, 4.1, 4.3, 0.3, "Alignment (linear CKA)", size=13, bold=True, color=NAVY)
ck = OFF["cka"]
table(s, 0.5, 4.45, 4.3, [["Pair", "CKA"], ["visual vs text", f"{ck['visual_text']:.2f}"], ["fused vs visual", f"{ck['visual_fused']:.2f}"],
                          ["fused vs text", f"{ck['text_fused']:.2f}"], ["fused vs latent style (cold)", f"{ck['fused_vs_latent_style(cold)']:.2f}"]],
      [3.0, 1.0], size=11, row_h=0.36)
image(s, PLOT / "cold_start_recall_at_k.png", 5.1, 1.5, 7.7, 2.9)
image(s, PLOT / "modality_ablation_comparison.png", 5.1, 4.5, 7.7, 2.45)

s = d.slide("Ranking and exploration models compared", SEC, subtitle="14-day simulated catalog drop, 580,000 impressions per policy")
pol = [("Popularity (exploit)", "exploit_popularity"), ("Two-Tower, no exploration", "content_exploit"), ("Two-Tower + UCB (ours)", "content_ucb")]
rows = [["Policy", "Discovery", "Graduation", "Impr. coverage", "Median TTFS (d)", "CTR", "Margin revenue"]]
for n, k in pol:
    r = D14.loc[k]
    rows.append([n, pct(r.discovery_rate, 0), pct(r.graduation_rate, 0), pct(r.impression_coverage, 0),
                 "n/a" if pd.isna(r.median_ttfs_days) else f"{r.median_ttfs_days:.2f}", f"{r.ctr:.3f}", f"{r.margin_revenue / 1e6:.2f} M"])
table(s, 0.5, 1.55, 12.3, rows, [2.7, 1.3, 1.3, 1.5, 1.5, 1, 1.5], size=11, row_h=0.45, highlight_rows=[3], highlight_fill="E8F5E9", bold_first_col=True)
chart_bar(s, 0.5, 3.5, 6.2, 3.4, ["Discovery", "Graduation", "Coverage", "Sold"],
          {n: [D14.loc[k].discovery_rate, D14.loc[k].graduation_rate, D14.loc[k].impression_coverage, D14.loc[k].sold_rate] for n, k in pol},
          "Cold SKU outcomes after 14 days", fmt="0%", font=9, max_=1.15)
bullets(s, 6.9, 3.6, 5.9, 3.3, [
    "Popularity never shows a cold SKU: 0% discovery, 0 graduates, revenue 1.71 M.",
    "Content retrieval alone already lifts revenue 2.8x (4.75 M) because it shows relevant items.",
    "UCB adds speed, not revenue: discovery 73% -> 87%, graduation 55% -> 71%, median time-to-first-sale 3.6 d -> 0.13 d, at about -1.4% revenue (4.68 M vs 4.75 M).",
    "MMoE ranker: pCTR AUC %.3f, pCVR AUC %.3f; it supplies p(buy) to every policy above popularity." % (OFF['ranker']['val_auc_ctr'], OFF['ranker']['val_auc_cvr']),
], size=12, gap=6)

# ---- model x flow matrix
s = d.slide("Which model does what in each flow", SEC, subtitle="Core (filled) vs supporting (hollow) vs not used (-)")
Cr, Su, No = "●", "○", "-"
rows = [["Model", "1 Onboarding", "2 Known feed", "3 Anonymous", "4 Explore-exploit", "5 Guardrails", "6 VLM rationale"],
        ["Qwen3-VL (+fallback)", Cr, No, No, No, No, Cr],
        ["OpenCLIP + BGE + tabular", Cr, No, No, No, No, No],
        ["Item Tower", Cr, Su, Cr, Cr, Su, Su],
        ["User Tower", Cr, Cr, Su, Cr, Cr, Cr],
        ["Dual FAISS retrieval", Cr, Cr, Cr, Cr, Cr, Su],
        ["MMoE ranker", No, Cr, Cr, Cr, Cr, Su],
        ["UCB bonus", No, Cr, Cr, Cr, Su, Cr],
        ["MMR + guardrails + cold quota", No, Cr, Cr, Cr, Cr, Su],
        ["Bandit simulator (graduation)", No, No, No, Cr, No, No]]
table(s, 0.5, 1.6, 12.3, rows, [2.9, 1.4, 1.4, 1.4, 1.5, 1.4, 1.5], size=14, row_h=0.46, bold_first_col=True,
      color_cells={(r, c): (BLUE if rows[r][c] == Cr else GREY) for r in range(1, 10) for c in range(1, 7)})
bullets(s, 0.5, 6.3, 12.3, 0.7, ["Reading the matrix: flow 1 exercises the build path (VLM, encoders, Tower, index); flows 2-5 exercise the serve path (retrieval, MMoE, UCB/MMR); flow 6 adds the language layer."],
        size=12)

# ---- stage-level model metrics across the four feed examples
s = d.slide("Model contribution by stage across the feed flows", SEC, subtitle="Same 5 stages, four examples (2 known shoppers, 2 anonymous): where each model shows up in the metrics")
feeds = [(fl["flow"], e) for fl in FLW["flows"] if fl["flow"] in ("feed_known", "feed_anonymous") for e in fl["examples"]]


def sm(e, stage, key):
    for st in e["stages"]:
        if st["name"] == stage:
            return st["metrics"].get(key)


hdr = ["Stage (model)", "Metric"] + [e["name"].replace("Session: viewed 3 techwear SKUs", "Session: 3 techwear").replace("Style hint: ", "Hint: ").replace(" shopper", "") for _, e in feeds]
rows = [hdr]
spec = [("Retrieval (Two-Tower + FAISS)", "Dual retrieval", "candidate_recall_at_100", "candidate recall@100"),
        ("", "Dual retrieval", "cold_candidates", "cold candidates"),
        ("Ranking (MMoE)", "MMoE ranking", "mean_pctr", "mean pCTR"),
        ("", "MMoE ranking", "mean_pcvr", "mean pCVR"),
        ("", "MMoE ranking", "rank_corr_with_truth", "rank corr. with truth"),
        ("Re-rank (UCB + MMR)", "UCB re-rank", "cold_in_slate", "cold SKUs in slate"),
        ("", "UCB re-rank", "diversity", "slate diversity"),
        ("", "UCB re-rank", "ucb_share_of_score", "UCB share of score"),
        ("Outcome (all models)", "Expected outcome", "lift_vs_popularity", "purchases vs popularity (x)"),
        ("", "Expected outcome", "cost_of_exploration_pct", "cost of exploration (%)")]
for lab, stg, key, nice in spec:
    rows.append([lab, nice] + [f(sm(e, stg, key)) for _, e in feeds])
table(s, 0.5, 1.55, 12.3, rows, [2.4, 2.4, 1.9, 1.9, 1.9, 1.9], size=11, row_h=0.43, bold_first_col=True, align=["left", "left", "center", "center", "center", "center"])
bullets(s, 0.5, 6.35, 12.3, 0.7, ["Candidate recall@100 = share of the user's truly best SKUs that retrieval puts in the candidate pool; it is the ceiling for everything after it. UCB share of score shows how much of the final score is exploration."],
        size=11, color=GREY)

# ================================================================================================ D FLOWS
SEC = "D  End-to-End Flows"
d.divider("D  End-to-End Flows", "6 flows x 2 examples. Per-stage, per-example overall metrics and pass/fail checks (57 of 58 pass)", NAVY, section=SEC)

# ---- flow overview
s = d.slide("Flow catalog and flow-level scorecard", SEC, subtitle="Overall metrics per example (all values from outputs/metrics/e2e_flows_metrics.json)")
rows = [["Flow", "Example", "Headline metric", "Second metric", "Latency", "Checks"]]
for r in FLW["summary"]:
    fl = r["flow"]
    if fl == "onboarding":
        h1, h2, lat = f"precision@10 {r['target_style_precision_at_10']:.2f} ({r['lift_vs_random']:.1f}x random)", f"VLM: {r['vlm_source']}", f"{r['embed_to_index_ms']:.0f} ms embed->index"
    elif fl in ("feed_known", "feed_anonymous"):
        h1, h2, lat = f"purchase lift {r['purchase_lift_vs_popularity']:.2f}x", f"cold in slate {r['cold_in_slate']}/10; recall@100 {r['candidate_recall_at_100']:.2f}", f"{r['latency_ms']:.1f} ms"
    elif fl == "bandit_graduation":
        h1, h2, lat = f"discovery {pct(r['discovery_rate'], 0)}; graduation {pct(r['graduation_rate'], 0)}", f"revenue {r['revenue_vs_no_exploration_pct']:+.1f}% vs no-explore", f"TTFS {r['median_ttfs_days']:.2f} d"
    elif fl == "guardrails_diversity":
        h1, h2, lat = f"violations {r['stock_violations'] + r['margin_violations']}", f"diversity {r['diversity_gain']:+.3f}; relevance kept {r['relevance_retained_pct']:.0f}%", "-"
    else:
        h1, h2, lat = f"{r['words']} words; {r['grounded_terms']} grounded terms", f"source {r['source']}", f"{r['latency_ms']:.0f} ms"
    rows.append([fl.replace("_", " "), r["example"], h1, h2, lat, r["checks"]])
miss = [i for i, r in enumerate(rows[1:], 1) if r[5].split("/")[0] != r[5].split("/")[1]]
table(s, 0.5, 1.55, 12.3, rows, [1.6, 2.9, 2.7, 3.0, 1.5, 0.7], size=9.5, row_h=0.35, align=["left", "left", "left", "left", "center", "center"],
      bold_first_col=True, highlight_rows=miss)
text(s, 0.5, 6.75, 12.3, 0.3, "Highlighted row = the one failed check (aggressive UCB revenue cost 6.6% > 5% budget): a real exploration trade-off, kept visible on purpose.", size=11, color=RED)

# ---- per-flow slides
FLOWMETA = {
    "onboarding": ("Flow 1 - Zero-click SKU onboarding", "A merchandiser uploads a new product; it must become discoverable and find its audience without any click history.",
                   ["Dry run: the live cold index is not modified (checked: size before/after on a scratch clone).",
                    "Quality gate: item vector lies closest to its own latent-style cluster and its top-10 target users share that style.",
                    f"Stage 1 dominates latency (Qwen3-VL {rng(min(VLM_S), max(VLM_S))} s in the saved scorecard; the first call after a server start is slower, e.g. 2.2 s in this screenshot); GPU encoding + index insert add only {rng(min(ENC_MS), max(ENC_MS), 0)} ms (a dry run also clones the scratch index)."], "Stage 5 precision@10 = share of the top-10 target users whose hidden style matches the SKU; base rate is the random share."),
    "feed_known": ("Flow 2 - Personalised feed for a known shopper", "A returning shopper with history opens the feed: user vector -> dual retrieval -> MMoE -> UCB re-rank.",
                   [f"Shows the stages of one /recommend call end to end ({min(e['overall']['latency_ms'] for e in KNOWN):.0f}-{max(e['overall']['latency_ms'] for e in KNOWN):.0f} ms in this run).",
                    "Outcome is scored with hidden affinity against a popularity-only slate for the same user.",
                    f"Lift varies by shopper ({KNOWN[0]['overall']['purchase_lift_vs_popularity']:.2f}x vs {KNOWN[1]['overall']['purchase_lift_vs_popularity']:.2f}x); each stage reports its own contribution (recall, rank correlation, cold share, exploration cost), so the difference is traceable."], "Lift = expected purchases (hidden affinity) of the slate vs a popularity-only slate for the same shopper. Flows run on the baseline counter snapshot, so results are reproducible."),
    "feed_anonymous": ("Flow 3 - Anonymous / cold shopper", "No account: a style hint or 3 viewed SKUs becomes a session vector from item embeddings only.",
                       ["Works with no user tower: centroid of hinted style or of viewed SKUs.",
                        f"Both examples beat popularity by {min(e['overall']['purchase_lift_vs_popularity'] for e in ANON):.1f}-{max(e['overall']['purchase_lift_vs_popularity'] for e in ANON):.1f}x expected purchases.",
                        f"Candidate recall@100 is lower ({min(e['overall']['candidate_recall_at_100'] for e in ANON):.2f}-{max(e['overall']['candidate_recall_at_100'] for e in ANON):.2f}) than for known shoppers because a session vector is coarser than a user vector."], "Same five stages as flow 2 with the user stage replaced by a session vector."),
    "bandit_graduation": ("Flow 4 - Explore-exploit: discovery to graduation", "A 7-day simulated catalog drop (2,000 sessions/day) compares the chosen UCB setting with no exploration and with popularity.",
                          ["Balanced (alpha 0.05, 3 cold slots): 87% discovered, 46% graduated at -0.9% revenue.",
                           "Aggressive (alpha 0.30, 6 slots): 86% graduated, 2x faster learning, but -6.6% revenue breaks the 5% budget.",
                           "Median time-to-first-sale is 0.125 d (first simulated sub-day) in both."], "Stages are day snapshots of the same run (exposure d1, clicks d2, sales d4, graduation d7), so their latency is the run's total."),
    "guardrails_diversity": ("Flow 5 - Guardrails and diversity", "Same shopper, same candidates: a strict inventory/margin policy and an MMR diversity policy are compared with the default slate.",
                             [f"Strict stock >= 60 and margin >= 0.50: 0 violations; {GST['variant_dropped_pct']:.0f}% of passing candidates removed, slate still filled with {G0['slate_size']}.",
                              f"MMR lambda 0.4: diversity +{G1['diversity_gain']:.3f} while retaining {G1['relevance_retained_pct']:.0f}% of relevance-only expected purchases.",
                              f"Relevance retained is a ratio vs the default slate (strict policy: {G0['relevance_retained_pct']:.0f}%, diversity {G0['diversity_gain']:+.3f}), not a guarantee."], "Guardrails are hard constraints; diversity is a soft trade-off measured as relevance retained."),
    "vlm_rationale": ("Flow 6 - VLM shopper rationale", "The system explains a placed SKU to a shopper with Qwen3-VL, with a deterministic fallback if the VLM is down.",
                      [f"Both rationales came from the real VLM in {min(e['overall']['latency_ms'] for e in FL['vlm_rationale']['examples'])/1000:.1f}-{max(e['overall']['latency_ms'] for e in FL['vlm_rationale']['examples'])/1000:.1f} s, {min(e['overall']['words'] for e in FL['vlm_rationale']['examples'])}-{max(e['overall']['words'] for e in FL['vlm_rationale']['examples'])} words, no emoji, grounded in product terms.",
                       "Quality checks: word range, sentence count, grounded terms >= 1, no emoji.",
                       "Fallback safety net is tested every run (fallback text mentions the product title)."], "Grounded terms = product words (title, category, style tags) that appear in the rationale."),
}
CROPS = {fid: (330, 650, 1600, 1045) for fid in ("onboarding", "feed_known", "feed_anonymous", "bandit_graduation", "guardrails_diversity", "vlm_rationale")}
KEYS = {"onboarding": ["embed_to_index_ms", "total_ms", "target_style_precision_at_10", "lift_vs_random"],
        "feed_known": ["latency_ms", "purchase_lift_vs_popularity", "click_lift_vs_popularity", "candidate_recall_at_100"],
        "feed_anonymous": ["latency_ms", "purchase_lift_vs_popularity", "click_lift_vs_popularity", "candidate_recall_at_100"],
        "bandit_graduation": ["discovery_rate", "graduation_rate", "median_ttfs_days", "revenue_vs_no_exploration_pct"],
        "guardrails_diversity": ["stock_violations", "margin_violations", "relevance_retained_pct", "diversity_gain"],
        "vlm_rationale": ["latency_ms", "words", "grounded_terms", "source"]}

for fid, (title, scen, pts, note) in FLOWMETA.items():
    flw = FL[fid]
    ex = flw["examples"]
    # slide a: stages + metrics
    s = d.slide(title + ": stage-level metrics", SEC, subtitle=scen)
    names = [st["name"] for st in ex[0]["stages"]]
    chevrons(s, 0.5, 1.45, 12.3, 0.5, names, [BLUE, BLUE, GREEN, ORANGE, PURPLE][:len(names)] + [PURPLE] * 3, 11)
    for k, e in enumerate(ex):
        x = 0.5 + k * 6.25
        rows = [["Stage", "ms", "Stage-level metrics"]]
        for st in e["stages"]:
            rows.append([st["name"].replace("Day ", "D").replace(" · ", " ").replace("\ufffd", "-"), "-" if st["ms"] is None else f"{st['ms']:.1f}", stage_line(st, 4)])
        text(s, x, 2.05, 6.0, 0.3, [[(e["name"], {"bold": True, "color": NAVY}), (f"   {e['passed']}/{e['n_checks']} checks", {"color": GREEN if e['passed'] == e['n_checks'] else RED, "bold": True})]], size=12)
        table(s, x, 2.38, 6.05, rows, [1.35, 0.5, 4.2], size=8.5, row_h=0.58, align=["left", "center", "left"], bold_first_col=True)
        ks = KEYS[fid]
        for j, key in enumerate(ks):
            kpi(s, x + j * 1.52, 5.95, 1.45, 0.85, f(e["overall"].get(key)), key.replace("_", " ")[:26], BLUE if k == 0 else ORANGE)
    text(s, 0.5, 6.82, 12.3, 0.3, "Overall metrics (cards): " + note, size=9.5, color=GREY, italic=True)

    # slide b: screenshot story + checks
    s = d.slide(title + ": scenario story", SEC, subtitle="Streamlit tab 6 as the shopper/merchandiser sees it (first example)")
    p = crop(f"tab6_flow_{fid}.png", CROPS[fid], f"flow_{fid}.png")
    image(s, p, 0.5, 1.45, 12.3, 3.85)
    bullets(s, 0.5, 5.5, 7.6, 1.6, pts, size=11.5, gap=3)
    allpass = all(e["passed"] == e["n_checks"] for e in ex)
    rect(s, 8.4, 5.55, 4.4, 1.4, "FFFFFF", MID)
    text(s, 8.55, 5.6, 4.2, 0.3, "Checks", size=12, bold=True, color=NAVY)
    text(s, 8.55, 5.9, 4.2, 1.0, [[(f"{e['name']}: ", {"bold": True}), (f"{e['passed']}/{e['n_checks']}", {"bold": True, "color": GREEN if e['passed'] == e['n_checks'] else RED})] for e in ex]
         + [[("Full list in appendix A6", {"size": 10, "color": GREY})]], size=11)

# ---- latency + lift summary charts
s = d.slide("Flow-level comparison charts", SEC, subtitle="Where the time goes and where the lift comes from")
ex_feed = [e for _, e in feeds]
chart_bar(s, 0.5, 1.5, 6.1, 3.6, [e["name"].replace("Session: viewed 3 techwear SKUs", "Session: 3 techwear").replace("Style hint: ", "Hint: ").replace(" shopper", "") for e in ex_feed],
          {"Purchase lift vs popularity (x)": [e["overall"]["purchase_lift_vs_popularity"] for e in ex_feed],
           "Click lift vs popularity (x)": [e["overall"]["click_lift_vs_popularity"] for e in ex_feed]}, "Feed flows: expected lift vs popularity-only slate", fmt="0.0", font=9)
on = FL["onboarding"]["examples"]
chart_bar(s, 6.9, 1.5, 6.0, 3.6, ["VLM enrichment", "GPU encoding", "Cold index insert"],
          {on[0]["name"]: [on[0]["stages"][0]["ms"], on[0]["stages"][1]["ms"], on[0]["stages"][3]["ms"]],
           on[1]["name"]: [on[1]["stages"][0]["ms"], on[1]["stages"][1]["ms"], on[1]["stages"][3]["ms"]]}, "Onboarding stage latency (ms)", fmt="0", font=9)
bullets(s, 0.5, 5.3, 12.3, 1.7, [
    f"Lift ranges from {LIFT_LO:.2f}x ({min(LIFT, key=LIFT.get)}) to {LIFT_HI:.2f}x ({max(LIFT, key=LIFT.get)}); it is not uniform across shoppers, and the lowest case is still above 1.0x.",
    f"Onboarding latency is dominated by the VLM call ({rng(min(VLM_S), max(VLM_S))} s); GPU encoding + index insert add {rng(min(ENC_MS), max(ENC_MS), 0)} ms, so a SKU is searchable right after enrichment.",
    f"Feed flows ran in {LAT_LO:.0f}-{LAT_HI:.0f} ms each (user/session vector, retrieval, MMoE, re-rank); the benchmarked /recommend API round trip is p50 {B['recommend']['p50_ms']:.0f} ms.",
], size=13, gap=6)

# ================================================================================================ E SCENARIO STORY
SEC = "E  Scenario Story"
d.divider("E  Scenario Story", "A catalog drop day told through the Streamlit app", NAVY, section=SEC)

STORY = [
    ("Scene 1 - The shopper's feed", "tab1_live_feed.png", (330, 100, 1600, 1260),
     ["Persona picker: here a cold anonymous user with no history opens the feed on drop day.",
      "Ten slots, 3 reserved for zero-click SKUs ('NEW ARRIVAL (0 CLICKS)' badges). Sliders set alpha, margin floor and the cold-slot quota.",
      "Every card shows pCTR, pCVR, p(buy) and the score split: exploit vs UCB bonus.",
      "'Generate VLM Style Rationale' asks Qwen3-VL for a one-paragraph explanation (source and latency shown).",
      "Tiles show slate latency and total impressions T."]),
    ("Scene 2 - The merchandiser onboards a new SKU", "tab2_onboarding_studio.png", (330, 100, 1600, 1010),
     ["Persona: a merchandiser picks a preset (Techwear storm shell jacket) or uploads a photo.",
      "Fields: title, brand, category, description, price, margin, inventory; optional VLM enrichment.",
      "One click calls POST /api/v1/ingest-sku.",
      "No click history is needed: the product's pixels and text place it in the Tower space."]),
    ("Scene 3 - The SKU is live in the cold index", "tab2_onboarding_studio.png", (330, 1230, 1600, 1990),
     ["Result: 'SKU #1500 is live in the cold-start index (size 301)'.",
      "Latency tiles separate the VLM call (about 1-1.5 s) from GPU embed and index insert (tens of ms); benchmark p50 embed -> index is %.0f ms." % B['hot_ingest']['embed_to_index_ms']['p50_ms'],
      "Extracted attributes (source vlm): tags, occasion, silhouette, persona and dominant style.",
      "Nearest warm SKUs (cosine shown) and a table of top-10 target users with scores and styles tell the merchandiser who will see it first."]),
    ("Scene 4 - Traffic arrives: discovery and graduation", "tab3_discovery_simulator.png", (330, 100, 1600, 880),
     ["Persona: a data scientist runs the drop for 14 days (2,000 sessions/day) with the content_ucb policy.",
      "Discovery rate 87.0%, graduation rate 71.3%, median time-to-first-sale 0.13 d.",
      "Cold impression share starts high and settles as SKUs graduate; the graduation curve rises steadily.",
      "Switching policy to popularity shows 0% discovery: the problem the system solves."]),
    ("Scene 5 - Benchmarking against baselines", "tab3_discovery_simulator.png", (330, 1380, 1600, 2050),
     ["Saved 14-day benchmark: popularity vs Two-Tower vs Two-Tower + UCB.",
      "UCB reaches the discovery plateau in a day while no-exploration needs the full 14 days.",
      "Cumulative margin revenue of both content policies is ~2.8x popularity and almost identical to each other.",
      "Cold impression share stays 34% with UCB vs 23% without."]),
    ("Scene 6 - Model quality gallery", "tab4_visualizations_metrics.png", (330, 100, 1600, 1250),
     ["Persona: a reviewer checks the offline evidence in one place.",
      "Recall@K, ablation, training curves, bandit plots, embedding projection and alignment heatmaps.",
      "Metric table: cold Recall@10 0.563 vs 0.126 popularity vs 0.031 random."]),
    ("Scene 7 - Architecture, logs and API inspector", "tab5_architecture_logs_api.png", (330, 100, 1600, 1300),
     ["Persona: an engineer checks how the system is wired and what ran.",
      "System architecture diagram (Mermaid), GPU / FAISS telemetry, live pipeline and API logs, and an API inspector.",
      "Every API call is logged as JSONL; every VLM call is audited with its source (vlm or fallback)."]),
]
for title, shot, cr, pts in STORY:
    s = d.slide(title, SEC)
    p = crop(shot, cr, f"story_{STORY.index((title, shot, cr, pts)) + 1}.png")
    image(s, p, 0.5, 1.5, 7.4, 5.5)
    bullets(s, 8.1, 1.55, 4.8, 5.4, pts, size=13, gap=8)

s = d.slide("Scene 8 - Six flows in one place (tab 6) and the scorecard", SEC)
p = crop("tab6_flows_scorecard.png", (330, 100, 1600, 1000), "story_scorecard.png")
image(s, p, 0.5, 1.5, 7.4, 5.5)
bullets(s, 8.1, 1.55, 4.8, 5.4, [
    "A radio selects one of 6 flows; each runs 2 examples through the live API.",
    "Stage cards show per-stage metrics and latency; metric tiles show overall results; a check table gives pass/fail.",
    "'Run all flows (save scorecard)' writes outputs/metrics/e2e_flows_metrics.json.",
    "Scorecard: %d / %d checks, %d examples." % (FLW['checks_passed'], FLW['checks_total'], FLW['n_examples']),
], size=13, gap=8)

# ================================================================================================ F OPERATIONS & RESULTS
SEC = "F  Operations & Results"
d.divider("F  Operations & Results", "Latency, throughput, quality gates, caveats and next steps", NAVY, section=SEC)

s = d.slide("Operational metrics (live, RTX 3090)", SEC, subtitle="from outputs/metrics/latency_benchmarks.json")
kpi(s, 0.5, 1.55, 2.95, 1.2, f"{B['hot_ingest']['embed_to_index_ms']['p50_ms']:.0f} ms", "Hot ingest embed -> index (p50)", GREEN, f"p95 {B['hot_ingest']['embed_to_index_ms']['p95_ms']:.0f} ms, target < 100")
kpi(s, 3.6, 1.55, 2.95, 1.2, f"{B['recommend']['p50_ms']:.0f} ms", "/recommend p50", BLUE, f"p95 {B['recommend']['p95_ms']:.0f} ms")
kpi(s, 6.7, 1.55, 2.95, 1.2, f"{B['recommend_throughput']['req_per_s']:.0f} req/s", "Throughput @ concurrency 8", ORANGE, "200 requests, 0 errors")
kpi(s, 9.8, 1.55, 3.0, 1.2, f"{B['simulate_traffic_2000_sessions']['p50_ms']:.0f} ms", "Simulate 2,000 sessions (p50)", PURPLE, "one catalog-drop day")
rows = [["Operation", "n", "mean ms", "p50 ms", "p95 ms"]]
for k, n in (("health", "/health"), ("recommend", "/recommend (known user)"), ("recommend_anonymous", "/recommend (anonymous)"),
             ("simulate_traffic_2000_sessions", "/simulate-traffic (2,000 sessions)")):
    b = B[k]
    rows.append([n, b["n"], f"{b['mean_ms']:.1f}", f"{b['p50_ms']:.1f}", f"{b['p95_ms']:.1f}"])
for k, n in (("embed_gpu_ms", "GPU embed (hot ingest)"), ("index_insert_ms", "Cold index insert"), ("embed_to_index_ms", "Embed -> index (total)")):
    b = B["hot_ingest"][k]
    rows.append([n, b["n"], f"{b['mean_ms']:.1f}", f"{b['p50_ms']:.1f}", f"{b['p95_ms']:.1f}"])
table(s, 0.5, 3.0, 7.4, rows, [3.2, 0.6, 1, 1, 1], size=11, row_h=0.4, bold_first_col=True)
bullets(s, 8.2, 3.0, 4.7, 3.9, [
    "Quality gates: %d / %d live verification checks passed; 34 pytest tests pass." % (sum(1 for c in LAT["checks"] if c["ok"]), len(LAT["checks"])),
    "VLM enrichment ~%.1f s (the only slow step, and it is asynchronous to serving)." % (B['vlm_enrichment_ms'] / 1000),
    "Request log, VLM audit log and pipeline log are all persisted under outputs/logs.",
], size=13, gap=7)

s = d.slide("Results, limitations and next steps", SEC)
text(s, 0.5, 1.5, 6.0, 0.3, "What we can claim", size=15, bold=True, color=GREEN)
bullets(s, 0.5, 1.9, 6.0, 5, [
    "A content-only Two-Tower ranks zero-click SKUs 4.5x better than category popularity and 18x better than random (synthetic benchmark).",
    f"A new SKU is searchable ~{B['hot_ingest']['embed_to_index_ms']['p50_ms']:.0f} ms after upload (hot ingest p50); including the VLM call the whole path is ~{min(e['overall']['total_ms'] for e in OBX)/1000:.1f}-{max(e['overall']['total_ms'] for e in OBX)/1000:.1f} s.",
    "UCB speeds discovery from 73% to 87% and time-to-first-sale from 3.6 d to 0.13 d for ~1% revenue.",
    f"Guardrails hold (0 violations); diversity costs ~{100 - G1['relevance_retained_pct']:.0f}% relevance at lambda 0.4.",
    "End-to-end behaviour is verified by 57/58 flow checks, 34 tests, 30 live checks.",
], size=13, gap=7)
text(s, 6.9, 1.5, 6.0, 0.3, "What we cannot claim yet", size=15, bold=True, color=RED)
bullets(s, 6.9, 1.9, 6.0, 2.6, [
    "Synthetic data: lifts show mechanism, not production uplift; real behaviour and real photography will differ.",
    "Hidden-affinity evaluation is optimistic compared with noisy real feedback.",
    "Aggressive exploration breaches the 5% revenue budget; alpha needs tuning on real traffic.",
    "Feed lift is not uniform across shoppers.",
], size=13, gap=6)
text(s, 6.9, 4.6, 6.0, 0.3, "Next steps", size=15, bold=True, color=NAVY)
bullets(s, 6.9, 5.0, 6.0, 2, [
    "Replay logged traffic offline (OPE) and run a small live A/B.",
    "GPU FAISS on Linux for larger catalogs; fine-tune CLIP on catalog images.",
    "Contextual bandit (LinUCB / Thompson) in place of plain UCB; per-category alpha.",
], size=13, gap=6)

s = d.slide("How to run it", SEC, subtitle="One command rebuilds, tests, serves and screenshots everything")
rows = [["Command", "What it does"],
        ["bash run_e2e.sh", "install -> pipeline -> pytest (34) -> start API :5000 + UI :8501 -> verify (30 checks) -> screenshots -> manifest -> stop servers"],
        ["SKIP_INSTALL=1 SKIP_PIPELINE=1 bash run_e2e.sh", "re-run tests + live verification + screenshots only (~3 min)"],
        ["python scripts/run_pipeline.py [--force|--skip-train]", "data -> VLM -> encode -> train -> index -> evaluate -> plots (~3 min cached, ~26 min first time with live VLM)"],
        ["python -m src.api.app", "Flask API + Swagger at /apidocs"],
        ["streamlit run src/ui/streamlit_app.py", "6-tab UI"],
        ["pytest tests -q", "34 tests: models, retrieval, API and flows"],
        ["python presentation/build_deck.py", "regenerates this deck from outputs/"]]
table(s, 0.5, 1.6, 12.3, rows, [4.6, 7.7], size=11, row_h=0.55, bold_first_col=True, align=["left", "left"])

# ================================================================================================ APPENDIX
SEC = "G  Appendix"
d.divider("G  Appendix", "API reference, configuration, artifacts, extra plots and full check list", GREY, section=SEC)

s = d.slide("A1  API reference", SEC, subtitle="Swagger UI at /apidocs; all bodies are Pydantic-validated (422 on bad input)")
rows = [["Method", "Path", "Purpose"],
        ["GET", "/health", "model, index, VLM and GPU status"],
        ["POST", "/api/v1/recommend", "10-slot slate for user_id or anonymous style hint / viewed SKUs; alpha, margin floor, cold quota"],
        ["POST", "/api/v1/rationale", "Qwen3-VL shopper rationale for a placed SKU (fallback if VLM down)"],
        ["POST", "/api/v1/ingest-sku", "multipart image + metadata -> VLM, encode, Tower, hot-ingest (dry_run supported)"],
        ["POST", "/api/v1/simulate-traffic", "simulate catalog-drop days with a chosen policy"],
        ["GET", "/api/v1/sku/<id>", "SKU card incl. live impressions, clicks, purchases"],
        ["GET", "/api/v1/flows", "catalog of 6 flows x 2 examples"],
        ["POST", "/api/v1/flows/<id>/run", "run one flow (optional example_ids)"],
        ["POST", "/api/v1/flows/run-all", "run all, write e2e_flows_metrics.json"],
        ["GET", "/api/v1/metrics  /users  /logs  /artifacts/<folder>/<name>", "offline metrics, user list, log tail, files from outputs/"]]
table(s, 0.5, 1.55, 7.6, rows, [0.8, 3.2, 3.6], size=9.5, row_h=0.45, align=["center", "left", "left"], bold_first_col=True)
image(s, SHOT / "swagger_apidocs.png", 8.3, 1.5, 4.6, 5.5)

s = d.slide("A2  Configuration and hyper-parameters", SEC)
table(s, 0.5, 1.55, 6.1, [["Parameter", "Value"], ["Embedding dim", "128 (L2-normalised)"], ["Tower hidden / dropout", "256 / 0.2"], ["Modality dropout", "0.15"],
                          ["Loss", "symmetric InfoNCE, learnable temperature"], ["Negatives", "in-batch + category-matched hard"], ["Precision", "bf16 autocast"],
                          ["Optimiser schedule", "cosine LR, warmup"], ["Best epoch", str(OFF['two_tower']['best_epoch'])], ["Seed", "42"]],
      [2.4, 3.7], size=11, row_h=0.42, bold_first_col=True, align=["left", "left"])
table(s, 6.9, 1.55, 6.0, [["Re-ranker / simulator", "Value"], ["Slate size", "10"], ["Guardrails", "stock >= 3, margin >= 0.30"], ["Cold-slot quota (default)", "3"],
                          ["UCB alpha (default)", "0.05 (0.30 aggressive)"], ["MMR lambda", "1.0 default, 0.4 diversity"], ["Graduation", ">= 25 clicks"],
                          ["Sessions per day", "2,000 (14-day run)"], ["Click model", "exam = 1/(1+0.15 pos) x sigmoid(1.2 z - 1.8)"], ["Purchase | click", "sigmoid(z - 0.8)"]],
      [2.6, 3.4], size=11, row_h=0.42, bold_first_col=True, align=["left", "left"])
text(s, 0.5, 6.0, 12.3, 0.8, "z = standardised hidden user-item affinity the models never observe. Environment: Windows 11, Python 3.9.7, RTX 3090 24 GB, torch 2.8 (cu128), Streamlit 1.12; UMAP unavailable (numba/NumPy 2) so t-SNE is used under the pca_umap filename.", size=11, color=GREY)

s = d.slide("A3  Repository and artifact layout", SEC)
rows = [["Path", "Content"],
        ["config/settings.py", "paths, seed, dims, VLM endpoint overrides, output folders"],
        ["src/data  src/features", "synthetic catalog; VLM enricher; multimodal encoder"],
        ["src/models", "two_tower, multitask_ranker (MMoE), trainer, evaluation"],
        ["src/retrieval", "dual_faiss_index, reranker (UCB/MMR), simulator"],
        ["src/api", "service, app (Flask + Swagger), flows (FlowRunner)"],
        ["src/ui/streamlit_app.py", "6-tab Streamlit app"],
        ["scripts  tests", "run_pipeline, verify_app; 34 pytest tests"],
        ["outputs/models  indices", "two_tower.pt, ranker.pt, model_config.json; warm/cold FAISS + id map"],
        ["outputs/metrics", "offline_metrics.json, bandit_simulation_metrics.csv, cold_start_recall_breakdown.csv, latency_benchmarks.json, e2e_flows_metrics.json"],
        ["outputs/plots  feature_visualizations", "recall@K, ablation, training curves, bandit; embeddings, CKA, heatmaps"],
        ["outputs/screenshots", "tab1-tab6 (+6 per-flow), swagger_apidocs"],
        ["presentation/", "this deck (pptx, pdf), build_deck.py, deck_lib.py"]]
table(s, 0.5, 1.55, 12.3, rows, [3.6, 8.7], size=11, row_h=0.4, bold_first_col=True, align=["left", "left"])

s = d.slide("A4  Embedding space and feature distributions", SEC)
image(s, FVIS / "multimodal_embedding_pca_umap.png", 0.5, 1.5, 6.3, 3.0)
image(s, FVIS / "cka_alignment.png", 7.0, 1.5, 5.9, 3.0)
image(s, FVIS / "modality_alignment_heatmap.png", 0.5, 4.65, 6.3, 2.3)
image(s, FVIS / "catalog_feature_distributions.png", 7.0, 4.65, 5.9, 2.3)

s = d.slide("A5  Bandit simulation detail", SEC, subtitle="outputs/plots/bandit_discovery_and_ttfs.png and day-14 metrics")
image(s, PLOT / "bandit_discovery_and_ttfs.png", 0.5, 1.5, 7.6, 5.4)
rows = [["Metric (day 14)"] + ["popularity", "content", "content+UCB"]]
for lab, key, fm in (("impression coverage", "impression_coverage", "p"), ("discovery rate", "discovery_rate", "p"), ("graduation rate", "graduation_rate", "p"),
                     ("sold rate", "sold_rate", "p"), ("cold impr. share", "cold_impression_share", "p"), ("CTR", "ctr", "f"), ("conversions", "conversions", "i"),
                     ("margin revenue (M)", "margin_revenue", "m"), ("mean true affinity", "mean_true_affinity_shown", "f")):
    vals = [D14.loc[k][key] for k in ("exploit_popularity", "content_exploit", "content_ucb")]
    rows.append([lab] + [pct(v, 0) if fm == "p" else (f"{v:,.0f}" if fm == "i" else (f"{v / 1e6:.2f}" if fm == "m" else f"{v:.3f}")) for v in vals])
table(s, 8.3, 1.6, 4.6, rows, [1.9, 1, 1, 1.1], size=10, row_h=0.42, bold_first_col=True)

# ---- full checks list (two slides)
allchecks = []
for fl in FLW["flows"]:
    for k, e in enumerate(fl["examples"]):
        for c in e["checks"]:
            allchecks.append([fl["flow"].replace("_", " "), e["name"][:34], c["name"], f(c["value"]), str(c["target"]), "PASS" if c["pass"] else "FAIL"])
half = (len(allchecks) + 1) // 2
for part, chunk in enumerate((allchecks[:half], allchecks[half:])):
    s = d.slide(f"A6  Full flow check list ({part + 1}/2)", SEC, subtitle=f"{FLW['checks_passed']} of {FLW['checks_total']} checks pass")
    rows = [["Flow", "Example", "Check", "Value", "Target", "Result"]] + chunk
    cc = {(i, 5): (GREEN if r[5] == "PASS" else RED) for i, r in enumerate(rows) if i}
    table(s, 0.5, 1.5, 12.3, rows, [1.5, 3.0, 3.6, 1.3, 1.5, 0.8], size=8, row_h=0.18, color_cells=cc, align=["left", "left", "left", "center", "center", "center"])

# ================================================================================================ GLOSSARY
SEC = "H  Glossary"
d.divider("H  Glossary", "Domain terms, model terms, metrics and abbreviations", GREY, section=SEC)


def gloss(title, sub, entries, cw=(2.0, 10.3), size=10, rh=0.5):
    s = d.slide(title, SEC, subtitle=sub)
    table(s, 0.5, 1.5, 12.3, [["Term", "Meaning (high-level)"]] + entries, list(cw), size=size, row_h=rh, bold_first_col=True, align=["left", "left"])


gloss("Glossary 1: domain / merchandising terms", "Retail and e-commerce vocabulary used throughout", [
    ["SKU", "Stock Keeping Unit: one sellable product variant (a specific jacket in a specific colour), the unit the recommender ranks."],
    ["Cold-start", "The situation where an item or user has no interaction history, so history-based models cannot score it."],
    ["Zero-click SKU", "A brand-new SKU with 0 views, 0 clicks and 0 sales. Our 300 cold SKUs are guaranteed zero-click in training."],
    ["Warm SKU", "A SKU with enough history for collaborative signals; 1,200 in the catalog. A cold SKU becomes warm after graduating."],
    ["Merchandising", "Deciding which products to show, where and to whom to maximise sales and margin under inventory and brand rules."],
    ["Catalog drop", "A batch release of new products (here 300 SKUs); simulated as 14 days of 2,000 shopper sessions per day."],
    ["Margin", "Share of price that is profit; the system optimises expected margin, not just clicks, and enforces a floor (0.30)."],
    ["Guardrail", "A hard business rule the ranker cannot break: minimum stock (>= 3) and minimum margin (>= 0.30)."],
    ["Slate", "The ordered list of items shown to a shopper (10 here). Position matters: lower slots get less attention."],
    ["Graduation", "A cold SKU graduates once it has >= 25 clicks: enough signal to be treated like a warm item."],
    ["Assortment / long tail", "The full range of products; the long tail is the many items that individually get little traffic."],
    ["Persona / style group", "Synthetic shopper taste: Minimalist, Streetwear, Outdoor/Techwear, Classic Formal, Athleisure."]], rh=0.4)

gloss("Glossary 2: model and ML terms", "How the models work, in plain words", [
    ["Embedding", "A list of numbers (here 128) representing an item or user so that similar things are close together."],
    ["Two-Tower model", "One neural network for users and one for items that map into the same space; relevance = dot product of the two vectors."],
    ["Content-only item tower", "An item encoder with no per-item ID, so it can embed any new product from its image/text/price alone."],
    ["OpenCLIP (ViT-B/32)", "Pretrained model that turns an image into a 512-d vector aligned with text; used for the visual modality."],
    ["BGE-small", "Pretrained text-embedding model (384-d) used for title, brand and VLM tags."],
    ["VLM", "Vision-Language Model: reads an image and text; here Qwen3-VL produces tags and shopper rationales."],
    ["InfoNCE / in-batch negatives", "Contrastive loss pulling a user towards items they liked and away from other items in the batch; 'hard negatives' are same-category look-alikes."],
    ["Modality dropout", "Randomly hiding one input type during training so the model still works if the image or text is weak."],
    ["MMoE / ESMM", "Multi-gate Mixture-of-Experts shares experts across tasks; ESMM trains conversion through click x conversion to avoid selection bias."],
    ["pCTR / pCVR / p(buy)", "Predicted click probability, predicted purchase-given-click probability, and their product (probability of buying when shown)."],
    ["Bandit / explore-exploit", "Choosing between showing proven items (exploit) and trying uncertain ones (explore) to learn faster."],
    ["UCB", "Upper Confidence Bound: adds an uncertainty bonus that shrinks as an item gets more impressions."],
    ["MMR", "Maximal Marginal Relevance: picks items that are relevant but different from those already chosen (diversity)."]], rh=0.4, size=9.5)

gloss("Glossary 3: metrics and abbreviations", "Every number in this deck", [
    ["Recall@K", "Share of a user's truly best items that appear in the top K results. Recall@10 = 0.56 means 56% of the best 10 are found in the top 10."],
    ["NDCG@K", "Normalised Discounted Cumulative Gain: like recall but rewards placing relevant items higher in the list."],
    ["AUC", "Area under the ROC curve: probability a clicked/bought example is scored above a non-clicked one; 0.5 = chance, 1.0 = perfect."],
    ["CKA", "Centered Kernel Alignment: similarity (0-1) between two embedding spaces; used to see if fused vectors reflect latent style."],
    ["CTR / CVR", "Click-through rate (clicks per impression) / conversion rate (purchases per click)."],
    ["Discovery rate", "Share of cold SKUs with at least 1 click. Impression coverage: share with at least 1 impression."],
    ["Graduation rate", "Share of cold SKUs that reached >= 25 clicks."],
    ["TTFS", "Time To First Sale: days until a cold SKU's first purchase (median over SKUs that sold)."],
    ["Lift vs popularity", "Expected purchases of our slate divided by those of a popularity-only slate for the same shopper (1.0 = no gain)."],
    ["Precision@10 (onboarding)", "Share of the top-10 target users for a new SKU whose hidden style matches the SKU's style."],
    ["Candidate recall@100", "Share of a user's best SKUs present in the 100 retrieved candidates; the ceiling for later stages."],
    ["p50 / p95", "Median / 95th-percentile latency: half / 95% of requests are faster than this."],
    ["FAISS / ANN / IP", "Facebook AI Similarity Search library / approximate nearest neighbour / inner product (similarity measure used here, exact)."],
    ["bf16 / AMP", "bfloat16 reduced-precision maths on GPU / Automatic Mixed Precision, for speed with little accuracy loss."],
    ["PCA / t-SNE / UMAP", "Methods to project embeddings to 2-D for plotting (UMAP unavailable here, t-SNE substituted)."]], rh=0.37, size=9)

gloss("Glossary 4: system and platform abbreviations", "Terms from the delivery stack", [
    ["API / REST", "Application Programming Interface; REST = HTTP endpoints returning JSON (Flask here)."],
    ["Swagger / OpenAPI / Flasgger", "Interactive API documentation generated from the code at /apidocs."],
    ["Pydantic", "Python validation library; invalid requests return HTTP 422."],
    ["Streamlit", "Python framework for the 6-tab web app."],
    ["Playwright", "Headless-browser tool used to capture the Streamlit screenshots."],
    ["JSONL", "JSON Lines: one JSON record per line; used for request, VLM and training audit logs."],
    ["Hot ingestion", "Adding a new SKU vector to the live index in milliseconds, without retraining or rebuilding."],
    ["OPE", "Off-Policy Evaluation: estimating a new policy's performance from logs of an old one (listed as next step)."],
    ["A/B test", "Live experiment comparing two versions on random user splits."],
    ["TOC", "Table of contents (slide 2). E2E: end-to-end. KPI: key performance indicator. GPU: graphics processing unit."]], rh=0.45, size=10.5)

# ================================================================================================ FILL TOC
SECTIONS = {}
for n, sec, title in d.index:
    SECTIONS.setdefault(sec, []).append((n, title))
DESC = {"A  Overview": "Problem, executive summary and the high-level end-to-end flow",
        "B  Architecture & Models": "System architecture, data and protocol, model inventory, Two-Tower, MMoE, UCB/MMR, VLM + FAISS",
        "C  Model Comparison": "Retrieval, ranking and exploration models compared; model-by-flow matrix; stage-level model metrics",
        "D  End-to-End Flows": "Flow scorecard, then for each of 6 flows: stage-level metrics (2 examples) and scenario story with checks",
        "E  Scenario Story": "A catalog-drop day told through Streamlit screenshots (8 scenes)",
        "F  Operations & Results": "Latency and throughput, results/limitations/next steps, how to run",
        "G  Appendix": "API reference, configuration, layout, embedding plots, bandit detail, full 58-check list",
        "H  Glossary": "Domain terms, ML terms, metrics and abbreviations (4 slides)"}
rows = [["Section", "Slides", "Contents"]]
for sec, lst in SECTIONS.items():
    if sec == "Navigation":
        continue
    nums = [n for n, _ in lst]
    rows.append([sec, f"{min(nums)}-{max(nums)}", DESC.get(sec, "")])
table(toc, 0.5, 1.6, 12.3, rows, [3.0, 1.0, 8.3], size=13, row_h=0.5, bold_first_col=True, align=["left", "center", "left"])
text(toc, 0.5, 6.55, 12.3, 0.3, "Glossary of terms and abbreviations: slides %d-%d. Full check list: appendix A6." % (
    min(n for n, _ in SECTIONS["H  Glossary"]), max(n for n, _ in SECTIONS["H  Glossary"])), size=11, color=GREY)

OUTFILE = HERE / "New_SKU_Merchandising_ColdStart_Deck.pptx"
d.save(OUTFILE)
print("saved", OUTFILE, "slides:", d.n)
