# Omnichannel Cart & Checkout Cross-Sell ("Complete the Look" / "Frequently Bought Together")

GPU-accelerated cart cross-sell that maximises **AOV** (Average Order Value) and **attach rate** while enforcing omnichannel
checkout guardrails: **BOPIS store-stock parity, free-shipping bridging, substitute suppression and price anchoring**.
A local **qwen3-vl-30b-a3b-instruct** VLM writes shopper-facing styling rationale (with a deterministic offline fallback).

**Headline results** (3,750 held-out carts, RTX 3090): full hybrid HitRate@10 **0.382** (popularity 0.061, best single model SASRec 0.373),
simulated AOV lift **7.64%** (popularity 1.47%), candidate recall@150 **81.7%**, serving latency **~16 ms p50** without the VLM.

## Contents

1. [What problem this solves](#1-what-problem-this-solves)
2. [Architecture](#2-architecture)
3. [End-to-end flow, step by step](#3-end-to-end-flow-step-by-step)
4. [The models](#4-the-models)
5. [Business rules (guardrails)](#5-business-rules-guardrails)
6. [Setup and run](#6-setup-and-run)
7. [Data and evaluation protocol](#7-data-and-evaluation-protocol)
8. [Metrics and model comparison](#8-metrics-and-model-comparison)
9. [Metrics at every stage and flow (Streamlit tab 2)](#9-end-to-end-flows-streamlit-tab-2-srcflowspy)
10. [API](#10-api) · [Layout](#layout) · [Presentation](#presentation) · [Verification](#verification) · [Glossary](#glossary)

## 1. What problem this solves

At the cart, purchase intent is highest. The system shows 4-6 complementary items and must be right about four things a plain
recommender ignores:

| Guardrail | Business reason | What the system does |
|---|---|---|
| **BOPIS parity** | A pickup shopper cannot buy an item that is out of stock at their store | Drops items with `store_stock <= 0` at the chosen store |
| **Free-shipping bridging** | A cart $13 short of free shipping is the best moment to add a ~$13+ item | Boosts items whose price closes the gap (score x 1.3) |
| **Substitute suppression** | A second blazer is not a cross-sell | Drops candidates in a category the cart already has (multi-buy categories exempt) |
| **Price anchoring** | A $200 add-on to a $50 cart feels expensive and is rarely added | Rejects price > 0.45 x cart total unless it bridges free shipping |

## 2. Architecture

### 2.1 System view: offline training and online serving

```mermaid
flowchart LR
  subgraph Offline["run_pipeline.py (GPU, ~7 min)"]
    D[Synthetic data<br/>1,500 SKUs · 25k baskets · images · store stock] --> G[PMI + Swing graph<br/>time-decayed]
    D --> V[ResNet50 features -> dual-projection InfoNCE head]
    D --> S[SASRec transformer<br/>AMP, sampled softmax]
    V --> FV[(FAISS visual)]
    S --> FS[(FAISS SASRec)]
    G & FV & FS --> R[Hybrid retrieval<br/>RRF -> 150 candidates]
    R --> X[XGBoost CUDA ranker<br/>+ isotonic calibration]
    X --> E[Offline evaluation + plots + flows]
  end
  subgraph Online["Inference (~16 ms without VLM)"]
    C[Cart + fulfillment + threshold] --> RET[Retrieval 150]
    RET --> RK[Ranker: P x margin^a x 1+b*bridge -> top 50]
    RK --> RULES[Rules engine<br/>dedupe · BOPIS · substitutes · price cap · diversity]
    RULES --> OUT[Carousel + audit log]
    OUT -.optional.-> VLM[qwen3-vl stylist<br/>cache + fallback]
  end
  API[Flask + Swagger] --> Online
  UI[Streamlit 5-tab workbench] --> Online
```

**How to read it.** The *offline* box runs once (`python run_pipeline.py`) and writes models, FAISS indices and metrics to `outputs/`.
The *online* box is one in-process `CartCrossSellPipeline`; the Flask API and the Streamlit app both call it, so every surface behaves identically.
The VLM is optional and sits after the rules, so it can never change *which* items are shown, only how they are explained.

### 2.2 Offline pipeline stages

```mermaid
flowchart TD
  S1["1 Data<br/>catalog, inventory, sessions, 224px images"] --> S2["2 PMI + Swing<br/>time decay, hub penalty"]
  S1 --> S3["3 Visual compat<br/>ResNet50 frozen + InfoNCE head -> FAISS"]
  S1 --> S4["4 SASRec<br/>causal transformer, AMP, early stop -> FAISS"]
  S2 & S3 & S4 --> S5["5 XGBoost ranker<br/>21 features, CUDA, isotonic"]
  S5 --> S6["6 Evaluation<br/>8 models x 3,750 carts x 6 segments"]
  S6 --> S7["7 Flows<br/>4 flows x 2 traced examples + stage metrics"]
```

| # | Stage | Input | Output | Time (RTX 3090) |
|---|---|---|---|---|
| 1 | Data + images | `configs/config.yaml` | `catalog/inventory/sessions.parquet`, 1,500 PNG cards | 0.3 s |
| 2 | PMI + Swing | retrieval split (65%) | `co_visitation.npz`, `category_prior.npz` | 2.6 s |
| 3 | Visual compat | product images + co-purchase pairs | `visual_compat.pt`, FAISS index | 44 s |
| 4 | SASRec | retrieval-split sequences | `sasrec.pt`, FAISS item index | 201 s |
| 5 | Ranker | ranker split (20%), 1.47M candidate rows | `ranker.json`, isotonic calibrator | 16 s |
| 6 | Evaluation | test split (15%) | `eval_metrics.json`, `model_flow_matrix.json`, plots | 41 s |
| 7 | Flows | test carts + 8 examples | `flow_results.json`, `flow_metrics.png` | 67 s |

### 2.3 Online request sequence

```mermaid
sequenceDiagram
  participant U as Cart page / client
  participant A as Flask API or Streamlit
  participant P as CartCrossSellPipeline
  participant R as Retrieval (PMI, Swing, SASRec, Visual)
  participant K as XGBoost ranker
  participant E as Rules engine
  participant V as VLM stylist
  U->>A: cart SKUs, mode, store, threshold, top_k
  A->>P: recommend()
  P->>R: top 60 per source, RRF fuse
  R-->>P: 150 candidates + source tags
  P->>K: 21 features per candidate
  K-->>P: calibrated P(attach), score, top 50
  P->>E: ranked list + store stock
  E-->>P: carousel + audit log (reason codes)
  opt use_vlm_stylist
    P->>V: cart + carousel images
    V-->>P: headline, rationale, harmony (cache or fallback)
  end
  P-->>A: items, KPIs, funnel, latency_ms, audit_log
  A-->>U: JSON / UI
```

### 2.4 Candidate funnel

```mermaid
flowchart LR
  A[Retrieved ~118] --> B[Ranked 50] --> C[Cart dedupe 50] --> D[BOPIS parity 48.9] --> E[Substitute suppression 42.9] --> F[Price anchor cap 32.3] --> G[L2 diversity] --> H[Final carousel ~4-6]
```

Mean numbers over the 3,750 test carts (`outputs/metrics/flow_results.json`): 118.3 retrieved -> 50 ranked -> 48.9 -> 42.9 -> 32.3 -> 4.0 shown
(the carousel has 6 slots; fewer survive when the guardrails remove most of the ranked list).

## 3. End-to-end flow, step by step

Every request passes the same four stages; the flows in section 9 are four *scenarios* that stress different stages.

| Step | Stage | What happens | Code | Typical time |
|---|---|---|---|---|
| 0 | Request | Cart SKUs, `fulfillment_mode` (SHIP_TO_HOME or BOPIS), `store_id`, free-shipping threshold, `top_k` are validated | `src/api/app.py` | <1 ms |
| 1 | Retrieval | Four sources each return their top 60: PMI (co-purchase strength), Swing (hub-resistant co-purchase), SASRec (next item given the ordered cart, FAISS), Visual compat (harmonising look in a different category, FAISS). Reciprocal Rank Fusion merges them into 150 candidates, each tagged with the sources that proposed it | `src/models/retrieval.py` | ~5.6 ms |
| 2 | Ranking | For each candidate 21 features are built (retriever scores, cart total, distance to free shipping, price ratio, style match, category-pair prior, within-set ranks and gaps). XGBoost predicts P(attach), isotonic calibration fixes the probabilities, then `Score = P x (price x margin)^0.25 x (1 + 0.30 x bridges)`. Top 50 are kept | `src/models/ranker.py` | ~10 ms |
| 3 | Guardrails | Cart dedupe -> BOPIS stock -> substitutes -> price cap -> max 2 per `category_l2`. Each drop is logged with a reason code | `src/engine/rules_engine.py` | ~0.7 ms |
| 4 | Carousel + KPIs | Top-K items with `attach_prob`, `expected_aov_lift`, `expected_margin_lift`, `bridges_free_shipping`; cart-level projected AOV and attach rate | `src/engine/pipeline.py` | <1 ms |
| 5 | Explain (optional) | The VLM gets up to 3 cart images + 6 recommendation images and returns a headline, one rationale per item and a harmony score 1-10; cached by `(frozenset(cart), tuple(recs))`; deterministic template if the server is down | `src/engine/vlm_stylist.py` | ~5 s live, ~1 ms cached |

### 3.1 Stage-by-stage logic diagrams

**Stage 1 - Retrieval**

```mermaid
flowchart LR
  CART[Cart SKUs] --> PMI[PMI row mean<br/>top 60]
  CART --> SW[Swing row mean<br/>top 60]
  CART --> SA[SASRec user vector<br/>FAISS top 60]
  CART --> VI[Visual anchor vectors<br/>FAISS top 60]
  PMI & SW & SA & VI --> RRF["Reciprocal Rank Fusion<br/>score = sum 1/(60+rank)"]
  RRF --> CAND["150 candidates<br/>+ source tags"]
```

**Stage 2 - Ranking**

```mermaid
flowchart LR
  CAND[150 candidates] --> F["21 features<br/>retriever scores · price/cart · free-ship gap · style · priors · ranks"]
  F --> XGB[XGBoost CUDA-trained<br/>P attach]
  XGB --> ISO[Isotonic calibration]
  ISO --> SC["Score = P x (price x margin)^0.25 x (1 + 0.30 x bridges)"]
  SC --> TOP[Top 50]
```

**Stage 3 - Guardrails**

```mermaid
flowchart LR
  T50[Top 50] --> R1{In cart?}
  R1 -- yes --> X1[ALREADY_IN_CART]
  R1 -- no --> R2{BOPIS and stock <= 0?}
  R2 -- yes --> X2[BOPIS_STORE_OUT_OF_STOCK]
  R2 -- no --> R3{Same category_l3 as cart, not multi-buy?}
  R3 -- yes --> X3[SUBSTITUTE_SAME_CATEGORY]
  R3 -- no --> R4{Price > 0.45 x cart and not bridging?}
  R4 -- yes --> X4[PRICE_ANCHOR_CAP]
  R4 -- no --> R5{Third item from same category_l2?}
  R5 -- yes --> X5[DIVERSITY_CAP_L2]
  R5 -- no --> KEEP[Keep for carousel]
```

**Stage 4 - Carousel, KPIs and VLM**

```mermaid
flowchart LR
  KEEP[Kept items, top-K] --> KPI["KPIs<br/>expected attach = 1 - prod(1 - p)<br/>AOV lift = sum p x price<br/>margin lift = sum p x price x margin"]
  KEEP --> IMG[Cart + item images]
  IMG --> VLM{VLM reachable and cache miss?}
  VLM -- yes --> LLM[qwen3-vl: headline, rationale, harmony]
  VLM -- no --> TPL[Template from style, colour, category]
  LLM & TPL --> CACHE[(memory + disk cache)]
```

## 4. The models

| Component | Job | Learns from | Output | Runs on | Train time |
|---|---|---|---|---|---|
| Popularity | Non-personalised baseline | Purchase counts | Global ranking | CPU | - |
| PMI + Swing | Retrieval: bought together | Time-decayed basket co-occurrence | Item-item scores | CPU | 2.6 s |
| Visual compat | Retrieval: looks good together | Co-purchased pairs across `category_l3` | 128-d vectors + FAISS | GPU | 44 s |
| SASRec | Retrieval: next item given cart order | Basket sequences | 64-d vectors + FAISS | GPU (AMP) | 201 s |
| Hybrid (RRF) | Fuse the retrievers | - | 150 tagged candidates | CPU + FAISS | - |
| XGBoost ranker | P(attach \| item, cart) | Ranker-split carts | Calibrated probability | GPU train / CPU serve | 16 s |
| Rules engine | Enforce guardrails | Deterministic rules | Carousel + audit log | CPU | - |
| VLM stylist | Explain the look | Pretrained qwen3-vl | Headline, rationale, harmony | Local server | - |

### 4.1 PMI + Swing (`src/models/co_visitation.py`)
* Baskets are weighted by a **time decay** (half-life 45 days). **PMI** = log(C_ij x W / (n_i x n_j)), floored at 0 and shrunk by C/(C+3) so rare pairs cannot dominate.
* **Swing** sums, over every pair of baskets that contain both items, 1 / (alpha + overlap of the two baskets): baskets that share many items count less. It is divided by degree^0.25, the **hub penalty**, so popular basics do not appear next to everything.
* Cart score = mean of the cart items' rows; top 60 of PMI and top 60 of Swing enter retrieval.
* *Strength:* fast, interpretable, strong at category level (CategoryHR@10 0.722). *Limit:* ignores order and look.

### 4.2 Visual compatibility (`src/models/visual_compat.py`)
* Frozen **ResNet50** (ImageNet) gives 2,048-d features for every product card (cached, GPU, autocast). A **dual-projection** head (two MLPs: anchor side, candidate side) maps to 128-d, L2-normalised.
* Loss: symmetric **InfoNCE** on ~171k co-purchased pairs from *different* `category_l3`, in-batch duplicates masked. 30 epochs, loss 5.95 -> 5.49.
* *Strength:* the only source that can surface a harmonising item with no purchase history. *Limit:* weak alone (HR@10 0.087).

### 4.3 SASRec (`src/models/sasrec.py`)
* `nn.TransformerEncoder`, 2 layers, 2 heads, d=64, learnable positions, **causal mask**, dropout 0.2; the cart is the ordered input, the last-position vector is the user vector.
* Sampled-softmax with 256 shared negatives, AdamW, AMP autocast + GradScaler, early stopping on validation HR@10 (best 0.349, stopped at epoch 37).
* *Strength:* learns order (blazer -> belt -> loafers); best single retriever. *Limit:* unaware of price, stock or free-shipping distance.

### 4.4 XGBoost attach ranker (`src/models/ranker.py`)
* 21 features: retriever signals (`pmi_score, swing_score, sasrec_cosine_sim, visual_compat_score`), cart/price context (`cart_total, distance_to_free_shipping, fills_free_shipping_gap, price_ratio_to_cart, category_pair_prior`), style/context (`same_style_tag, item_pop_log, cart_size, n_sources`) and 8 within-set rank/gap features.
* `device="cuda"`, `hist` trees, early stopping, then **isotonic calibration** (log-loss 0.0364 -> 0.0362). Validation AUC **0.851**, positive rate 0.74% over 1.47M rows. Top feature: `sasrec_cosine_sim` (0.347), then `rank_sasrec`, `gap_sasrec`.
* Label = the item added **next** (aligned with the leave-last-out test).

### 4.5 Rules engine and VLM stylist
See section 5 and section 3 step 5. Both are deterministic or fall back deterministically, so tests and the API are reproducible offline (`VLM_FORCE_OFFLINE=1`).

## 5. Business rules (guardrails)

`Score = P(attach) x (price x margin)^alpha x (1 + beta x bridges_free_shipping)` with `alpha=0.25`, `beta=0.30` (`configs/config.yaml`).
Rules run in order; an item is dropped by the first rule it fails.

| # | Rule | Reason code | Avg drops / cart |
|---|---|---|---|
| 1 | Item already in cart | `ALREADY_IN_CART` | 0.00 |
| 2 | BOPIS and `store_stock <= 0` at the chosen store | `BOPIS_STORE_OUT_OF_STOCK` | 1.11 |
| 3 | Same `category_l3` as a cart item (unless multi-buy category) | `SUBSTITUTE_SAME_CATEGORY` | 5.96 |
| 4 | `price > 0.45 x cart_total` unless it bridges free shipping | `PRICE_ANCHOR_CAP` | 10.59 |
| 5 | More than 2 per `category_l2` in the final top-K | `DIVERSITY_CAP_L2` | 23.85 |

## 6. Setup and run

```bash
pip install -r requirements.txt
cp .env.example .env          # edit LOCAL_LLM_BASE_URL if your server is not on :1234
python run_pipeline.py        # ~7 min on an RTX 3090, 7 stages incl. end-to-end flows (--quick = smoke run, --flows-only = just stage 7)
python verify_app.py          # pytest + Flask (VLM offline AND live) + Streamlit boot
python -m src.api.app         # API on http://127.0.0.1:5055  (Swagger: /apidocs)
streamlit run src/ui/streamlit_app.py     # 5 tabs incl. End-to-End Flows
python -m src.engine.evaluation           # refresh outputs/metrics/model_flow_matrix.json (model x segment grid)
python scripts/capture_screenshots.py     # refresh outputs/screenshots/*.png
python scripts/update_readme.py           # refresh the generated flows section of this README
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

## 7. Data and evaluation protocol

```mermaid
flowchart LR
  A["Baskets sorted by time"] --> B["First 65%<br/>16,250: PMI/Swing, SASRec, visual head"]
  A --> C["Next 20%<br/>5,000: ranker training"]
  A --> D["Last 15%<br/>3,750: test"]
  D --> E["Cart = basket prefix<br/>target = last item"]
```

* 1,500 SKUs (5 verticals), 5 stores + `WAREHOUSE_ONLINE` (~8% store stock-outs), 25,000 chained baskets
  (Blazer -> Chinos -> Belt -> Loafers; Espresso Machine -> Frother -> Descaler ...), shown-but-ignored negatives, return flags.
* Time-ordered split so nothing from the future leaks: ranker features come from models that never saw the ranker's baskets, so P(attach) is not inflated by in-sample retrieval scores.
* Ranker label = the item actually added next (`ranker.label_mode: next`). Training on "any later basket item" misaligned with the
  evaluation target and made the ranker *lose* to SASRec alone (HR@10 0.362 vs 0.373); aligning the label fixed it.

| Metric | Definition |
|---|---|
| HitRate@K | Share of test carts whose target item is in the top K |
| NDCG@K | Hit rate that rewards a higher position of the target |
| CategoryHitRate@10 | Target's `category_l3` appears in the top 10 (right idea, maybe wrong SKU) |
| Complementarity | Share of recommendations that are non-substitutes with category-pair lift >= 1.5 |
| Simulated AOV lift % | Revenue of held-out items captured in the 6-slot carousel / base cart value |
| Candidate recall@150 | Target is among the 150 retrieved candidates (ceiling for any ranker) |
| Expected attach rate | 1 - product(1 - p) over the carousel, from calibrated probabilities |

## 8. Metrics and model comparison

### 8.1 Offline benchmark (3,750 test carts, candidate recall@150 = 0.817)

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

![benchmark](outputs/plots/benchmark.png)

### 8.2 What each step adds (HitRate@10)

```mermaid
flowchart LR
  P["Popularity<br/>0.061"] --> S["Best single: SASRec<br/>0.373"] --> H["Hybrid RRF<br/>0.314"] --> K["+ Ranker<br/>0.390"] --> M["+ margin / free-ship boost<br/>0.382"] --> G["+ Guardrails exact SKU<br/>0.154"]
```

| Stage added | Models involved | Effect | Why |
|---|---|---|---|
| Retrieval | PMI/Swing, SASRec, Visual -> RRF | Hybrid 0.314 is *below* SASRec 0.373 | Fusion buys **recall** (81.7% of targets in 150) not precision; RRF treats weak and strong sources alike |
| Ranking | XGBoost + calibration | +0.076 over RRF, +0.017 over SASRec | Features see price, cart context and the agreement of retrievers |
| Objective | margin^0.25 x bridge boost | -0.008 HR@10, **+0.52 pt AOV lift** | Re-orders toward higher-margin and gap-closing items |
| Guardrails | Rules engine | Exact SKU 0.154; complementarity 0.897 -> 0.922 | Diversity and price caps remove near-duplicate colourways and expensive items the synthetic shoppers did buy |

### 8.3 Reading the comparison honestly
* **Best relevance:** Hybrid + Ranker (P only). **Best revenue:** Full multi-objective (7.64% AOV lift). They differ on purpose: the production objective optimises money, not only the next click.
* **SASRec is the strongest single model** because the synthetic baskets follow ordered complement chains; real data with less rigid order would narrow its lead over PMI/Swing.
* **Visual compat is weak alone** (it only sees colour, style and silhouette) but adds diversity and complementarity (0.828 alone, higher than PMI/Swing) inside the hybrid.
* **Popularity is a floor,** not a competitor: CategoryHR@10 0.189 shows it rarely even finds the right category.
* **The guardrail row looks bad on exact SKU by design.** Category hit rate stays at 0.685 and complementarity is the highest. Tune with `rules.max_price_ratio` / `rules.max_per_l2` if exact-SKU recall matters more than variety.
* Ranker: val AUC 0.851, calibrated. SASRec best val HR@10 0.349. Training: visual 44 s, SASRec 201 s, ranker 16 s.
* Serving latency (no VLM), median: retrieval ~5.6 ms, ranking ~10 ms, rules ~0.7 ms, **total ~16 ms (p95 18 ms)**. A live VLM call takes ~5 s and is cached.

### 8.4 Which model wins where

| Question | Answer |
|---|---|
| Best exact next-item accuracy | Hybrid + Ranker (P only), HR@10 0.390 |
| Best AOV lift | Full multi-objective, 7.64% |
| Best single retriever | SASRec, HR@10 0.373 |
| Best at surfacing harmonising items | Visual compat in the hybrid (complementarity 0.828 alone) |
| Cheapest to train | PMI/Swing, 2.6 s |
| Safest for checkout | Full + Guardrails: complementarity 0.922, no stock or substitute violations |

Artifacts: `outputs/{data,catalog_images,models,faiss,plots,metrics,logs,cache}`. Metrics JSON: `outputs/metrics/eval_metrics.json`, `flow_results.json`, `model_flow_matrix.json`.

<!-- FLOWS:START -->
## 9. End-to-end flows (Streamlit tab 2, `src/flows.py`)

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

### Every model across flows and segments (HitRate@10)

Same 8 models scored on the populations behind each flow and on three verticals (`python -m src.engine.evaluation` writes `outputs/metrics/model_flow_matrix.json`). Flows 3 and 4 use all carts.

| Model | All test carts (n=3750) | Free-shipping gap (ship, cart below threshold) (n=616) | BOPIS sessions (n=1133) | Apparel / footwear / accessories (n=1636) | Home decor (n=973) | Tech gadgets (n=1141) |
|---|---|---|---|---|---|---|
| Popularity | 0.061 | 0.049 | 0.060 | 0.076 | 0.001 | 0.090 |
| PMI/Swing | 0.220 | 0.239 | 0.215 | 0.186 | 0.245 | 0.247 |
| SASRec | 0.373 | 0.433 | 0.355 | 0.375 | 0.348 | 0.392 |
| VisualCompat | 0.087 | 0.080 | 0.082 | 0.084 | 0.096 | 0.085 |
| Hybrid (RRF) | 0.314 | 0.323 | 0.312 | 0.309 | 0.321 | 0.315 |
| Hybrid + Ranker (P only) | 0.390 | 0.455 | 0.384 | 0.388 | 0.364 | 0.416 |
| Full Hybrid + Multi-Objective Ranker | 0.382 | 0.446 | 0.381 | 0.383 | 0.350 | 0.408 |
| Full + Guardrails (ship-to-home) | 0.154 | 0.164 | 0.147 | 0.182 | 0.127 | 0.137 |

Simulated AOV lift % for the same grid:

| Model | All test carts | Free-shipping gap (ship, cart below threshold) | BOPIS sessions | Apparel / footwear / accessories | Home decor | Tech gadgets |
|---|---|---|---|---|---|---|
| Popularity | 1.47 | 4.45 | 1.21 | 2.27 | 0.05 | 1.38 |
| PMI/Swing | 3.88 | 16.40 | 3.66 | 4.66 | 3.90 | 3.22 |
| SASRec | 6.66 | 29.09 | 6.07 | 8.85 | 4.74 | 5.60 |
| VisualCompat | 1.21 | 5.21 | 1.16 | 1.32 | 1.04 | 1.19 |
| Hybrid (RRF) | 5.43 | 18.15 | 5.12 | 7.14 | 4.16 | 4.50 |
| Hybrid + Ranker (P only) | 7.12 | 28.70 | 6.69 | 9.06 | 5.12 | 6.30 |
| Full Hybrid + Multi-Objective Ranker | 7.64 | 30.49 | 7.42 | 9.68 | 5.59 | 6.75 |
| Full + Guardrails (ship-to-home) | 3.54 | 16.33 | 3.29 | 5.55 | 2.15 | 2.42 |

### Flow 1: Free-shipping bridge

A ship-to-home cart sits just below the free-shipping threshold. The ranker boosts items that close the gap (score x (1 + beta)) so the shopper can add one item and unlock free delivery.

```mermaid
flowchart LR
  A["1 Retrieval<br/>110 candidates<br/>target found 88.1%"] --> B["2 Ranking<br/>top 50<br/>target in top-10 44.6%"] --> C["3 Guardrails<br/>50 -> 50.0 -> 48.8 -> 34.7 -> 3.8<br/>target blocked 62.0%"] --> D["4 Carousel<br/>target shown 16.4%<br/>attach 14.7%"]
```

Population (616 carts): retrieved **88.1%**, ranker top-10 **44.6%**, blocked by rules 62.0%, carousel **16.4%**, 3.25 free-shipping bridges per carousel, p50 16.4 ms.

| Example | Cart -> target | Retrieval | Ranking | Guardrails | Carousel & KPIs |
|---|---|---|---|---|---|
| Example 1: boho cart $64, $11 from free shipping<br>SHIP_TO_HOME, threshold $75 | Maxi Dress $64 -> **Sandals $60** | 93 candidates (32 multi-source); target RRF rank 1 | top-1 P 20.0%; target rank 1 -> **1**; 50 bridging in top-50 | 50 -> 6; drops: DIVERSITY_CAP_L2 31; target blocked: no | target shown: **True** (pos 1); AOV $64 -> $85, attach 33.6%, margin +$10.12; 17 ms |
| Example 2: cozy home cart $37, $13 from free shipping<br>SHIP_TO_HOME, threshold $50 | Throw Pillow $12 + Scented Candle $25 -> **Table Lamp $60** | 113 candidates (55 multi-source); target RRF rank 1 | top-1 P 5.2%; target rank 1 -> **4**; 50 bridging in top-50 | 50 -> 4; drops: DIVERSITY_CAP_L2 46; target blocked: no | target shown: **True** (pos 4); AOV $37 -> $44, attach 15.3%, margin +$2.85; 16 ms |


### Flow 2: BOPIS store parity

The shopper picks up in store. Strong candidates that are out of stock at that store must never be shown; every drop is logged with a reason code.

```mermaid
flowchart LR
  A["1 Retrieval<br/>118 candidates<br/>target found 81.3%"] --> B["2 Ranking<br/>top 50<br/>target in top-10 38.1%"] --> C["3 Guardrails<br/>50 -> 46.3 -> 41.0 -> 31.3 -> 4.0<br/>target blocked 54.8%"] --> D["4 Carousel<br/>target shown 14.5%<br/>attach 14.6%"]
```

Population (1,133 carts): retrieved **81.3%**, ranker top-10 **38.1%**, blocked by rules 54.8%, carousel **14.5%**, 0.76 free-shipping bridges per carousel, p50 16.4 ms.

| Example | Cart -> target | Retrieval | Ranking | Guardrails | Carousel & KPIs |
|---|---|---|---|---|---|
| Example 1: STORE_103 pickup, audio cart<br>BOPIS @ STORE_103, threshold $75 | Headphones $168 -> **Headphone Case $14** | 106 candidates (51 multi-source); target RRF rank 12 | top-1 P 14.6%; target rank 12 -> **3**; 0 bridging in top-50 | 50 -> 2; drops: BOPIS_STORE_OUT_OF_STOCK 2, PRICE_ANCHOR_CAP 14, DIVERSITY_CAP_L2 32; target blocked: no | target shown: **True** (pos 2); AOV $168 -> $172, attach 19.0%, margin +$0.57; 17 ms |
| Example 2: STORE_101 pickup, lighting cart<br>BOPIS @ STORE_101, threshold $75 | Floor Lamp $104 + Smart Bulb $10 -> **Throw Pillow $17** | 91 candidates (62 multi-source); target RRF rank 2 | top-1 P 12.2%; target rank 2 -> **3**; 0 bridging in top-50 | 50 -> 4; drops: BOPIS_STORE_OUT_OF_STOCK 3, SUBSTITUTE_SAME_CATEGORY 1, PRICE_ANCHOR_CAP 11, DIVERSITY_CAP_L2 31; target blocked: no | target shown: **True** (pos 2); AOV $115 -> $120, attach 15.3%, margin +$2.20; 17 ms |


### Flow 3: Substitute suppression & price anchoring

High-scoring candidates that duplicate a cart item (same category_l3) or whose price anchors above 0.45 x cart total are removed unless they bridge free shipping.

```mermaid
flowchart LR
  A["1 Retrieval<br/>118 candidates<br/>target found 81.7%"] --> B["2 Ranking<br/>top 50<br/>target in top-10 38.2%"] --> C["3 Guardrails<br/>50 -> 48.9 -> 42.9 -> 32.3 -> 4.0<br/>target blocked 55.2%"] --> D["4 Carousel<br/>target shown 15.2%<br/>attach 14.5%"]
```

Population (3,750 carts): retrieved **81.7%**, ranker top-10 **38.2%**, blocked by rules 55.2%, carousel **15.2%**, 0.76 free-shipping bridges per carousel, p50 16.4 ms.

| Example | Cart -> target | Retrieval | Ranking | Guardrails | Carousel & KPIs |
|---|---|---|---|---|---|
| Example 1: substitute suppression (mobile)<br>BOPIS @ STORE_104, threshold $50 | Screen Protector $20 + Wall Charger $30 + Sneakers $84 + Headphone Case $15 -> **USB Cable $7** | 150 candidates (38 multi-source); target RRF rank 122 | top-1 P 5.2%; target rank 122 -> **38**; 0 bridging in top-50 | 50 -> 4; drops: BOPIS_STORE_OUT_OF_STOCK 6, SUBSTITUTE_SAME_CATEGORY 4, PRICE_ANCHOR_CAP 6, DIVERSITY_CAP_L2 30; target blocked: DIVERSITY_CAP_L2 | target shown: **False** (pos None); AOV $148 -> $153, attach 12.1%, margin +$0.97; 19 ms |
| Example 2: price anchoring (boho)<br>SHIP_TO_HOME, threshold $50 | Maxi Dress $60 -> **Sandals $33** | 100 candidates (35 multi-source); target RRF rank 2 | top-1 P 9.8%; target rank 2 -> **10**; 0 bridging in top-50 | 50 -> 4; drops: PRICE_ANCHOR_CAP 46; target blocked: PRICE_ANCHOR_CAP | target shown: **False** (pos None); AOV $60 -> $61, attach 3.3%, margin +$0.43; 17 ms |


### Flow 4: Complete the Look with the VLM stylist

Cart images and the final carousel go to qwen3-vl-30b-a3b-instruct, which returns a headline, one-sentence rationale per item and a visual-harmony score. If the server is down a deterministic template is used.

```mermaid
flowchart LR
  A["1 Retrieval<br/>118 candidates<br/>target found 81.7%"] --> B["2 Ranking<br/>top 50<br/>target in top-10 38.2%"] --> C["3 Guardrails<br/>50 -> 48.9 -> 42.9 -> 32.3 -> 4.0<br/>target blocked 55.2%"] --> D["4 Carousel<br/>target shown 15.2%<br/>attach 14.5%"]
```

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

## 10. API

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

| Endpoint | Purpose |
|---|---|
| `GET /health` | GPU, models, FAISS, VLM connectivity |
| `GET /api/v1/catalog` | Search SKUs and store inventory |
| `POST /api/v1/recommend/cart` | Core real-time cross-sell |
| `POST /api/v1/recommend/explain-vlm` | Multimodal audit of one cart + candidate |
| `GET /api/v1/metrics` | Offline metrics and plot links |
| `/apidocs` | Swagger UI |

`/recommend/cart` returns per item `attach_prob`, `expected_aov_lift`, `expected_margin_lift`, `bridges_free_shipping`,
`retrieval_sources` (SASRec / PMI/Swing / VisualCompat), `vlm_styling_rationale`, plus `kpis`, `funnel`, `latency_ms`
(`retrieval_ms`, `ranking_ms`, `rules_ms`, `vlm_ms`) and `audit_log` (every dropped item with a reason code).
Optional body keys `rule_overrides` and `debug` power the Streamlit guardrail X-ray.

## Layout

```
run_pipeline.py  verify_app.py  configs/config.yaml  .env.example
src/utils   device.py (CUDA, AMP, telemetry, logging)  metrics.py  paths.py
src/data    generate_synthetic.py  dataset.py
src/models  co_visitation.py  visual_compat.py  sasrec.py  retrieval.py (hybrid RRF)  ranker.py
src/engine  rules_engine.py  vlm_stylist.py  pipeline.py  evaluation.py
src/flows.py (4 traced flows x 2 examples + population stage metrics)
src/api/app.py   src/ui/streamlit_app.py   tests/
scripts/    capture_screenshots.py  update_readme.py
presentation/  build_deck.js (pptxgenjs) + Omnichannel_Cart_Cross_Sell.pptx + capture_story_assets.py
```

## Presentation

`presentation/Omnichannel_Cart_Cross_Sell.pptx` (63 slides): end-to-end flow, every model, model comparison, overall / flow / stage metrics,
Streamlit stories per flow, appendix and glossary. Rebuild: `cd presentation && npm install && python capture_story_assets.py && node build_deck.js`
(needs the pptx skill's `scripts/apply_theme.js` path in `PPTX_SKILL_DIR` and `NODE_PATH=$PWD/node_modules`).

## Verification

`python verify_app.py` runs pytest (13 tests), boots Flask twice (VLM forced offline -> template fallback; VLM live ->
`source=vlm`), checks SHIP_TO_HOME and BOPIS payloads, then boots Streamlit headless and executes the app script with
`streamlit.testing`. Last run: 21/21 checks passed.

## Glossary

| Term | Meaning |
|---|---|
| AOV | Average Order Value |
| BOPIS | Buy Online, Pick up In Store |
| FBT / CTL | Frequently Bought Together / Complete the Look |
| SKU | Stock Keeping Unit (one sellable variant) |
| Attach rate | Share of orders where a recommended item is added |
| Bridging | Item whose price closes the gap to the free-shipping threshold |
| Substitute | Item serving the same need as a cart item (same leaf category) |
| Price anchoring | Shoppers judge an add-on against the cart value |
| PMI | Pointwise Mutual Information (association strength) |
| Swing | Co-purchase similarity that down-weights heavily overlapping baskets |
| SASRec | Self-Attentive Sequential Recommendation (transformer) |
| InfoNCE | Contrastive loss pulling true pairs together |
| RRF | Reciprocal Rank Fusion of ranked lists, 1/(k+rank) |
| FAISS | Vector similarity search library |
| AMP | Automatic Mixed Precision |
| VLM | Vision-Language Model |
| HR@K / NDCG@K | HitRate / Normalised Discounted Cumulative Gain at K |
| AUC | Area Under the ROC Curve |
| L1/L2/L3 | Category levels: department / group / leaf |
