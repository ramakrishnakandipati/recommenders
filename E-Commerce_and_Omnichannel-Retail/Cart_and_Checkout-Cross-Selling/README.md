# Omnichannel Cart & Checkout Cross-Sell ("Complete the Look" / "Frequently Bought Together")

GPU-accelerated cart cross-sell that maximises **AOV** and **attach rate** while enforcing omnichannel checkout
guardrails: **BOPIS store-stock parity, free-shipping bridging, substitute suppression and price anchoring**.
A local **qwen3-vl-30b-a3b-instruct** VLM writes shopper-facing styling rationale (with a deterministic offline fallback).

## Architecture

```mermaid
flowchart LR
  subgraph Offline["run_pipeline.py (GPU)"]
    D[Synthetic data<br/>1,500 SKUs · 25k baskets · images · store stock] --> G[PMI + Swing graph<br/>time-decayed]
    D --> V[ResNet50 features -> dual-projection InfoNCE head]
    D --> S[SASRec transformer<br/>AMP, sampled softmax]
    V --> FV[(FAISS visual)]
    S --> FS[(FAISS SASRec)]
    G & FV & FS --> R[Hybrid retrieval<br/>RRF -> 150 candidates]
    R --> X[XGBoost CUDA ranker<br/>+ isotonic calibration]
    X --> E[Offline evaluation + plots]
  end
  subgraph Online["Inference (~15 ms without VLM)"]
    C[Cart + fulfillment + threshold] --> RET[Retrieval 150]
    RET --> RK[Ranker: P x margin^a x 1+b*bridge -> top 50]
    RK --> RULES[Rules engine<br/>dedupe · BOPIS · substitutes · price cap · diversity]
    RULES --> OUT[Carousel + audit log]
    OUT -.optional.-> VLM[qwen3-vl stylist<br/>cache + fallback]
  end
  API[Flask + Swagger] --> Online
  UI[Streamlit 4-tab workbench] --> Online
```

```mermaid
flowchart LR
  A[Retrieved 150] --> B[Ranked 50] --> C[Cart dedupe] --> D[BOPIS parity] --> E[Substitute suppression] --> F[Price anchor cap] --> G[L2 diversity] --> H[Final Top-K]
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # edit LOCAL_LLM_BASE_URL if your server is not on :1234
python run_pipeline.py        # ~7 min on an RTX 3090, 7 stages incl. end-to-end flows (--quick = smoke run, --flows-only = just stage 7)
python verify_app.py          # pytest + Flask (VLM offline AND live) + Streamlit boot
python -m src.api.app         # API on http://127.0.0.1:5055  (Swagger: /apidocs)
streamlit run src/ui/streamlit_app.py     # 5 tabs incl. End-to-End Flows
python scripts/capture_screenshots.py     # refresh outputs/screenshots/*.png
python scripts/update_readme.py           # refresh the flows section of this README
```

`.env` (VLM):

```
LOCAL_LLM_BASE_URL=http://127.0.0.1:1234/v1
LOCAL_LLM_MODEL=qwen3-vl-30b-a3b-instruct
LOCAL_LLM_API_KEY=not-needed
VLM_FORCE_OFFLINE=0      # 1 = always use the template stylist
```

CUDA is used automatically (CPU fallback everywhere). On Windows `faiss-gpu` has no wheels, so `faiss-cpu` is used
(`make_faiss_index` switches to GPU resources automatically when a GPU build is installed). XGBoost trains with
`device="cuda"`; at serving time the tiny 150-row batches run on CPU (faster than a GPU round-trip).

## Data & evaluation protocol

* 1,500 SKUs (5 verticals), 5 stores + `WAREHOUSE_ONLINE` (~8% store stock-outs), 25,000 chained baskets
  (Blazer -> Chinos -> Belt -> Loafers; Espresso Machine -> Frother -> Descaler ...), shown-but-ignored negatives, return flags.
* Time-ordered split: **65%** fits PMI/Swing, SASRec and the visual head; **20%** trains the ranker (so ranker features are never in-sample);
  **15% (3,750 baskets)** is held out for evaluation. Test task: cart = basket prefix, target = last item (leave-last-out).
* Ranker label = the item actually added next (`ranker.label_mode: next`). Training on "any later basket item" misaligned with the
  evaluation target and made the ranker *lose* to SASRec alone (HR@10 0.362 vs 0.373); aligning the label fixed it.
* `Simulated_AOV_Lift_%` = revenue of held-out items captured in the 6-slot carousel / base cart value. `Complementarity_Score` =
  share of recommendations that are non-substitutes with category-pair lift >= 1.5. `CategoryHitRate@10` = target's `category_l3` in top-10.

## Benchmark (this repo, RTX 3090, 3,750 test carts, candidate recall@150 = 0.817)

| Model | HitRate@5 | HitRate@10 | NDCG@10 | CategoryHR@10 | Complementarity | Sim. AOV lift % |
|---|---|---|---|---|---|---|
| Popularity | 0.032 | 0.061 | 0.029 | 0.189 | 0.205 | 1.47 |
| PMI/Swing | 0.148 | 0.220 | 0.122 | 0.722 | 0.714 | 3.88 |
| SASRec | 0.258 | 0.373 | 0.202 | 0.776 | 0.830 | 6.66 |
| VisualCompat | 0.036 | 0.087 | 0.037 | 0.565 | 0.828 | 1.21 |
| Hybrid (RRF) | 0.211 | 0.314 | 0.173 | 0.775 | 0.874 | 5.43 |
| Hybrid + Ranker (P only) | **0.265** | **0.390** | **0.214** | **0.793** | 0.889 | 7.12 |
| **Full Hybrid + Multi-Objective Ranker** | 0.261 | 0.382 | 0.209 | 0.784 | 0.897 | **7.64** |
| Full + Guardrails (ship-to-home) | 0.148 | 0.154 | 0.115 | 0.685 | **0.922** | 3.54 |

Reading it honestly:
* The margin/free-shipping multiplier trades ~0.8pt of HR@10 for +0.5pt AOV lift versus ranking by P(attach) alone.
* The guardrail row drops *exact-SKU* hit rate because the L2 diversity cap (2 per `category_l2`) and the 0.45x price-anchor cap
  intentionally remove near-duplicate colourways and expensive items the synthetic shoppers did buy; category-level hit rate stays at 0.685
  and complementarity rises to 0.92. Tune with `rules.max_price_ratio` / `rules.max_per_l2`.
* The visual retriever alone is weak by design (it only sees colour/style/silhouette); it adds diversity/complementarity inside the hybrid.
* Ranker (XGBoost, CUDA): val AUC 0.851, isotonic-calibrated. SASRec best val HR@10 0.349. Training times: visual 44 s, SASRec 201 s, ranker 16 s.
* Serving latency (no VLM), median over 100 calls: retrieval ~5 ms, ranking ~9 ms, rules ~0.3 ms, **total ~15 ms**. A live VLM call takes ~5 s and is cached by `(frozenset(cart), tuple(recs))`.

Artifacts: `outputs/{data,catalog_images,models,faiss,plots,metrics,logs,cache}`. Metrics JSON: `outputs/metrics/eval_metrics.json`.

## API

```bash
curl http://127.0.0.1:5055/health

curl -X POST http://127.0.0.1:5055/api/v1/recommend/cart -H "Content-Type: application/json" -d '{
  "cart_skus": ["SKU_0012","SKU_0045"], "fulfillment_mode": "BOPIS", "store_id": "STORE_102",
  "free_shipping_threshold": 75.0, "top_k": 6, "use_vlm_stylist": true}'

curl -X POST http://127.0.0.1:5055/api/v1/recommend/explain-vlm -H "Content-Type: application/json" \
  -d '{"cart_skus": ["SKU_0012"], "candidate_sku": "SKU_0100"}'

curl "http://127.0.0.1:5055/api/v1/catalog?category_l3=Blazer&store_id=STORE_101&include_inventory=true&limit=5"
curl http://127.0.0.1:5055/api/v1/metrics
```

`/recommend/cart` returns per item `attach_prob`, `expected_aov_lift`, `expected_margin_lift`, `bridges_free_shipping`,
`retrieval_sources` (SASRec / PMI/Swing / VisualCompat), `vlm_styling_rationale`, plus `kpis`, `funnel`, `latency_ms`
(`retrieval_ms`, `ranking_ms`, `rules_ms`, `vlm_ms`) and `audit_log` (every dropped item with a reason code:
`ALREADY_IN_CART`, `BOPIS_STORE_OUT_OF_STOCK`, `SUBSTITUTE_SAME_CATEGORY`, `PRICE_ANCHOR_CAP`, `DIVERSITY_CAP_L2`).
Optional body keys `rule_overrides` and `debug` power the Streamlit guardrail X-ray.

## Business rules

`Score = P(attach) x (price x margin)^alpha x (1 + beta x bridges_free_shipping)` with `alpha=0.25`, `beta=0.30`
(`configs/config.yaml`). Rules run in order: cart dedupe -> BOPIS (`store_stock <= 0` dropped) -> substitute suppression
(same `category_l3`, except multi-buy categories) -> price cap (`price > 0.45 x cart_total`, unless it bridges the free-shipping gap) -> max 2 per `category_l2`.

<!-- FLOWS:START -->
## End-to-end flows (Streamlit tab 2, `src/flows.py`)

Four flows, two real held-out test baskets each (cart = basket prefix, **target** = the item the shopper actually added next). Every request is traced through four stages and judged against the target. Numbers below are generated from `outputs/metrics/flow_results.json` (`python run_pipeline.py --flows-only`, then `python scripts/update_readme.py`).

```mermaid
flowchart LR
  C[Cart + mode + threshold] --> R1[1 Retrieval<br/>PMI/Swing + SASRec + Visual -> RRF 150]
  R1 --> R2[2 Ranker<br/>P attach x margin^a x bridge boost -> top 50]
  R2 --> R3[3 Guardrails<br/>dedupe, BOPIS, substitutes, price cap, L2 diversity]
  R3 --> R4[4 Carousel + KPIs<br/>optional VLM stylist]
  R1 -.target retrieved?.-> M[(stage metrics)]
  R2 -.target rank?.-> M
  R3 -.target blocked?.-> M
  R4 -.target shown?.-> M
```

### Overall scorecard (3,750 test carts, live pipeline, each cart in its own fulfilment mode)

| Stage | Metric | Value |
|---|---|---|
| 1 Retrieval | target in the 150 candidates | **81.7%** |
| 1 Retrieval | multi-source candidates / cart (agreement between retrievers) | 47.5 |
| 2 Ranking | target in ranker top-10 / top-50 | **38.2%** / 73.1% |
| 2 Ranking | mean top-1 attach probability | 8.7% |
| 3 Guardrails | mean funnel (ranked -> carousel) | 50 -> 48.9 (BOPIS) -> 42.9 (substitutes) -> 32.3 (price cap) -> 4.0 (diversity) |
| 3 Guardrails | target blocked by a rule | 55.2% |
| 4 Carousel | target in the 6-slot carousel | **15.2%** |
| 4 Carousel | expected attach rate / AOV lift / margin lift | 14.5% / +$6.76 / +$2.97 |
| End-to-end | latency p50 / p95 (no VLM) | 16.4 / 18.5 ms |

All 8 hand-traced examples: target retrieved 100.0%, target shown in the carousel 75.0% (the two guardrail examples deliberately show a target being blocked).

![flow metrics](outputs/plots/flow_metrics.png)

### Flow 1: Free-shipping bridge

A ship-to-home cart sits just below the free-shipping threshold. The ranker boosts items that close the gap (score x (1 + beta)) so the shopper can add one item and unlock free delivery.

Population (616 carts): retrieved **88.1%**, ranker top-10 **44.6%**, blocked by rules 62.0%, carousel **16.4%**, 3.25 free-shipping bridges per carousel, p50 16.4 ms.

| Example | Cart -> target | Retrieval | Ranking | Guardrails | Carousel & KPIs |
|---|---|---|---|---|---|
| Example 1: boho cart $64, $11 from free shipping<br>SHIP_TO_HOME, threshold $75 | Maxi Dress $64 -> **Sandals $60** | 93 candidates (32 multi-source); target RRF rank 1 | top-1 P 20.0%; target rank 1 -> **1**; 50 bridging in top-50 | 50 -> 6; drops: DIVERSITY_CAP_L2 31; target blocked: no | target shown: **True** (pos 1); AOV $64 -> $85, attach 33.6%, margin +$10.12; 17 ms |
| Example 2: cozy home cart $37, $13 from free shipping<br>SHIP_TO_HOME, threshold $50 | Throw Pillow $12 + Scented Candle $25 -> **Table Lamp $60** | 113 candidates (55 multi-source); target RRF rank 1 | top-1 P 5.2%; target rank 1 -> **4**; 50 bridging in top-50 | 50 -> 4; drops: DIVERSITY_CAP_L2 46; target blocked: no | target shown: **True** (pos 4); AOV $37 -> $44, attach 15.3%, margin +$2.85; 16 ms |


### Flow 2: BOPIS store parity

The shopper picks up in store. Strong candidates that are out of stock at that store must never be shown; every drop is logged with a reason code.

Population (1,133 carts): retrieved **81.3%**, ranker top-10 **38.1%**, blocked by rules 54.8%, carousel **14.5%**, 0.76 free-shipping bridges per carousel, p50 16.4 ms.

| Example | Cart -> target | Retrieval | Ranking | Guardrails | Carousel & KPIs |
|---|---|---|---|---|---|
| Example 1: STORE_103 pickup, audio cart<br>BOPIS @ STORE_103, threshold $75 | Headphones $168 -> **Headphone Case $14** | 106 candidates (51 multi-source); target RRF rank 12 | top-1 P 14.6%; target rank 12 -> **3**; 0 bridging in top-50 | 50 -> 2; drops: BOPIS_STORE_OUT_OF_STOCK 2, PRICE_ANCHOR_CAP 14, DIVERSITY_CAP_L2 32; target blocked: no | target shown: **True** (pos 2); AOV $168 -> $172, attach 19.0%, margin +$0.57; 17 ms |
| Example 2: STORE_101 pickup, lighting cart<br>BOPIS @ STORE_101, threshold $75 | Floor Lamp $104 + Smart Bulb $10 -> **Throw Pillow $17** | 91 candidates (62 multi-source); target RRF rank 2 | top-1 P 12.2%; target rank 2 -> **3**; 0 bridging in top-50 | 50 -> 4; drops: BOPIS_STORE_OUT_OF_STOCK 3, SUBSTITUTE_SAME_CATEGORY 1, PRICE_ANCHOR_CAP 11, DIVERSITY_CAP_L2 31; target blocked: no | target shown: **True** (pos 2); AOV $115 -> $120, attach 15.3%, margin +$2.20; 17 ms |


### Flow 3: Substitute suppression & price anchoring

High-scoring candidates that duplicate a cart item (same category_l3) or whose price anchors above 0.45 x cart total are removed unless they bridge free shipping.

Population (3,750 carts): retrieved **81.7%**, ranker top-10 **38.2%**, blocked by rules 55.2%, carousel **15.2%**, 0.76 free-shipping bridges per carousel, p50 16.4 ms.

| Example | Cart -> target | Retrieval | Ranking | Guardrails | Carousel & KPIs |
|---|---|---|---|---|---|
| Example 1: substitute suppression (mobile)<br>BOPIS @ STORE_104, threshold $50 | Screen Protector $20 + Wall Charger $30 + Sneakers $84 + Headphone Case $15 -> **USB Cable $7** | 150 candidates (38 multi-source); target RRF rank 122 | top-1 P 5.2%; target rank 122 -> **38**; 0 bridging in top-50 | 50 -> 4; drops: BOPIS_STORE_OUT_OF_STOCK 6, SUBSTITUTE_SAME_CATEGORY 4, PRICE_ANCHOR_CAP 6, DIVERSITY_CAP_L2 30; target blocked: DIVERSITY_CAP_L2 | target shown: **False** (pos None); AOV $148 -> $153, attach 12.1%, margin +$0.97; 19 ms |
| Example 2: price anchoring (boho)<br>SHIP_TO_HOME, threshold $50 | Maxi Dress $60 -> **Sandals $33** | 100 candidates (35 multi-source); target RRF rank 2 | top-1 P 9.8%; target rank 2 -> **10**; 0 bridging in top-50 | 50 -> 4; drops: PRICE_ANCHOR_CAP 46; target blocked: PRICE_ANCHOR_CAP | target shown: **False** (pos None); AOV $60 -> $61, attach 3.3%, margin +$0.43; 17 ms |


### Flow 4: Complete the Look with the VLM stylist

Cart images and the final carousel go to qwen3-vl-30b-a3b-instruct, which returns a headline, one-sentence rationale per item and a visual-harmony score. If the server is down a deterministic template is used.

Population (3,750 carts): retrieved **81.7%**, ranker top-10 **38.2%**, blocked by rules 55.2%, carousel **15.2%**, 0.76 free-shipping bridges per carousel, p50 16.4 ms.

| Example | Cart -> target | Retrieval | Ranking | Guardrails | Carousel & KPIs |
|---|---|---|---|---|---|
| Example 1: boho<br>SHIP_TO_HOME, threshold $50 | Maxi Dress $125 + Sandals $43 + Tote Bag $69 + Bracelet $46 + Sunglasses $75 -> **Denim Jacket $85** | 144 candidates (37 multi-source); target RRF rank 2 | top-1 P 3.0%; target rank 2 -> **1**; 0 bridging in top-50 | 50 -> 6; drops: SUBSTITUTE_SAME_CATEGORY 24, DIVERSITY_CAP_L2 8; target blocked: no | target shown: **True** (pos 1); AOV $358 -> $363, attach 11.4%, margin +$3.19; 18 ms |
| Example 2: espresso<br>SHIP_TO_HOME, threshold $100 | Milk Frother $26 + Descaling Tablets $12 + Coffee Beans $14 -> **Mug Set $21** | 111 candidates (58 multi-source); target RRF rank 14 | top-1 P 5.2%; target rank 14 -> **1**; 10 bridging in top-50 | 50 -> 2; drops: PRICE_ANCHOR_CAP 13, DIVERSITY_CAP_L2 35; target blocked: no | target shown: **True** (pos 1); AOV $52 -> $53, attach 10.1%, margin +$0.73; 17 ms |

* **Example 1: boho** - VLM headline *"Boho Essentials for a Warm-Weather Look"*, harmony 9/10, source `cache:vlm`, VLM 1 ms (first call; later calls are cached).
* **Example 2: espresso** - VLM headline *"Warm & Earthy Morning Brew Bundle"*, harmony 8/10, source `cache:vlm`, VLM 0 ms (first call; later calls are cached).

### Streamlit screenshots (`outputs/screenshots/`)

Regenerate with `python scripts/capture_screenshots.py` (Playwright, headless).

**Tab 1 - live cart with attach probabilities, source tags and free-shipping badges**

![01_live_cart_checkout](outputs/screenshots/01_live_cart_checkout.png)

**Tab 1 - one-click BOPIS Store #102 tech scenario**

![02_live_cart_bopis_scenario](outputs/screenshots/02_live_cart_bopis_scenario.png)

**Tab 2 - End-to-End Flows: scorecard, population funnel, free-shipping example**

![03_flows_overview_free_shipping](outputs/screenshots/03_flows_overview_free_shipping.png)

**Flow 2 - BOPIS store parity, example 1**

![04_flow_bopis_example1](outputs/screenshots/04_flow_bopis_example1.png)

**Flow 3 - substitute suppression**

![05_flow_substitute_example1](outputs/screenshots/05_flow_substitute_example1.png)

**Flow 3 - price anchoring**

![06_flow_substitute_example2](outputs/screenshots/06_flow_substitute_example2.png)

**Flow 4 - Complete the Look with the live qwen3-vl stylist**

![07_flow_complete_example1](outputs/screenshots/07_flow_complete_example1.png)

**Tab 3 - Rules & Guardrail X-Ray**

![08_rules_guardrail_xray](outputs/screenshots/08_rules_guardrail_xray.png)

**Tab 4 - Model & Graph Explorer**

![09_model_graph_explorer](outputs/screenshots/09_model_graph_explorer.png)

**Tab 5 - Evaluation & GPU telemetry**

![10_evaluation_gpu_telemetry](outputs/screenshots/10_evaluation_gpu_telemetry.png)

<!-- FLOWS:END -->

## Layout

```
run_pipeline.py  verify_app.py  configs/config.yaml  .env.example
src/utils   device.py (CUDA, AMP, telemetry, logging)  metrics.py  paths.py
src/data    generate_synthetic.py  dataset.py
src/models  co_visitation.py  visual_compat.py  sasrec.py  retrieval.py (hybrid RRF)  ranker.py
src/engine  rules_engine.py  vlm_stylist.py  pipeline.py  evaluation.py
src/flows.py (4 traced flows x 2 examples + population stage metrics)
scripts/    capture_screenshots.py  update_readme.py
src/api/app.py   src/ui/streamlit_app.py   tests/
```

## Verification

`python verify_app.py` runs pytest (13 tests), boots Flask twice (VLM forced offline -> template fallback; VLM live ->
`source=vlm`), checks SHIP_TO_HOME and BOPIS payloads, then boots Streamlit headless and executes the app script with
`streamlit.testing`. Last run: 21/21 checks passed.
