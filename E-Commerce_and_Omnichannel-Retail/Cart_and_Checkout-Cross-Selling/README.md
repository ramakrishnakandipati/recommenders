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
python run_pipeline.py        # ~5.5 min on an RTX 3090 (use --quick for a smoke run)
python verify_app.py          # pytest + Flask (VLM offline AND live) + Streamlit boot
python -m src.api.app         # API on http://127.0.0.1:5055  (Swagger: /apidocs)
streamlit run src/ui/streamlit_app.py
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

## Layout

```
run_pipeline.py  verify_app.py  configs/config.yaml  .env.example
src/utils   device.py (CUDA, AMP, telemetry, logging)  metrics.py  paths.py
src/data    generate_synthetic.py  dataset.py
src/models  co_visitation.py  visual_compat.py  sasrec.py  retrieval.py (hybrid RRF)  ranker.py
src/engine  rules_engine.py  vlm_stylist.py  pipeline.py  evaluation.py
src/api/app.py   src/ui/streamlit_app.py   tests/
```

## Verification

`python verify_app.py` runs pytest (12 tests), boots Flask twice (VLM forced offline -> template fallback; VLM live ->
`source=vlm`), checks SHIP_TO_HOME and BOPIS payloads, then boots Streamlit headless and executes the app script with
`streamlit.testing`. Last run: 21/21 checks passed.
