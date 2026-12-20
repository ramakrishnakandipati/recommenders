# Out-of-Stock (OOS) Substitution Engine

GPU-accelerated **weighted hybrid retrieval + re-ranking** for the moment a shopper's target SKU is unavailable.
A directed **co-visitation graph** (behavioural signal) and **CLIP image+text similarity** (content signal) are fused with an
item-specific confidence weight `α(Nᵢ) = Nᵢ / (Nᵢ + τ)`, filtered by **hard-attribute and per-node safety-stock guardrails**, re-ranked
by a **GPU XGBoost** acceptance model, and explained to the shopper by a local **`qwen3-vl-30b-a3b-instruct`** (with a deterministic
fallback so CI never depends on it).

> **Read this first — the data is synthetic.** Catalogue, inventory, images and 50,000 switch events are generated; shopper acceptance
> comes from a hidden latent model. The numbers below show that the *pipeline works and the components behave as designed*, not what lift
> you would see in production. See [Limitations](#limitations-and-honest-caveats).

Everything here was produced by one command: `FRESH=1 ./run_e2e.sh` (exit 0 — 33 tests, 7 screenshots, 35 artifacts + 1,500 images validated).

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [How it works in one page](#how-it-works-in-one-page)
3. [Architecture](#architecture): system context, components, offline and online lifecycles
4. [Stage-by-stage flows](#stage-by-stage-flows): a diagram, inputs, process, outputs and metrics for each of the 7 stages
5. [End-to-end flows](#end-to-end-flows): five shopper situations, two worked examples each, metrics at every stage
6. [Model comparison](#model-comparison): every model and policy, compared overall, per flow and per stage
7. [Metrics reference](#metrics-reference)
8. [Quick start](#quick-start) · [GPU notes](#gpu-acceleration-notes) · [Latency](#latency-300-requests-rtx-3090-host-ms) · [API](#api) · [Streamlit workbench](#streamlit-workbench)
9. [Data and evaluation design](#data-and-evaluation-design) · [Limitations](#limitations-and-honest-caveats) · [Repository layout](#repository-layout)
10. [Presentation and glossary](#presentation-and-glossary)

## Results at a glance

Held-out sessions: 10,622 events, 4,182 positives (a *positive* = the SKU the shopper switched to **and** whose cart was recovered).

| Policy | Recall@1 | Recall@5 | Recall@10 | NDCG@5 | MRR | Attr. Equivalence Precision@5 | CTR@3 (replay) | Cart-recovery@3 (replay) |
|---|---|---|---|---|---|---|---|---|
| Graph-only | 0.284 | 0.577 | 0.670 | 0.437 | 0.416 | 0.861 | 0.270 | 0.189 |
| Content-only (CLIP) | 0.047 | 0.186 | 0.313 | 0.112 | 0.129 | 0.385 | 0.051 | 0.039 |
| Hybrid (α-fusion + guardrails) | 0.297 | 0.666 | 0.797 | 0.490 | 0.460 | **1.000** | 0.302 | 0.212 |
| **Hybrid + XGBoost** | **0.320** | **0.689** | **0.819** | **0.514** | **0.483** | **1.000** | **0.311** | **0.221** |

Cold-start (Nᵢ = 0, 566 positives) vs warm (Nᵢ > 0, 3,616 positives):

| Segment | Policy | Recall@5 | NDCG@5 | CTR@3 | Cart-recovery@3 |
|---|---|---|---|---|---|
| **cold** | Graph-only | 0.030 | 0.017 | 0.011 | 0.007 |
| cold | Content-only | 0.233 | 0.160 | 0.092 | 0.071 |
| cold | Hybrid (α = 0) | 0.587 | 0.417 | 0.279 | 0.210 |
| cold | **Hybrid + XGBoost** | **0.661** | **0.468** | **0.287** | **0.218** |
| **warm** | Graph-only | 0.663 | 0.503 | 0.308 | 0.215 |
| warm | Content-only | 0.178 | 0.105 | 0.046 | 0.035 |
| warm | Hybrid | 0.678 | 0.502 | 0.305 | 0.212 |
| warm | **Hybrid + XGBoost** | **0.694** | **0.521** | **0.315** | **0.221** |

![recall/ndcg](outputs/plots/recall_ndcg_at_k_comparison.png)
![cold vs warm](outputs/plots/cold_vs_warm_slice_lift.png)

How to read these honestly:

* **Cold-start is where the design pays off** — graph-only has no signal for a SKU with no history (Recall@5 0.03). The hybrid at α = 0 reaches 0.59.
  *Most of that jump comes from the hard-facet guardrails, not from CLIP alone*: unguarded content-only reaches just 0.23 and puts a non-equivalent
  item in 62 % of its top-5 (AEP 0.385). That is the point of the guardrails, but it is not a "CLIP is great" result.
* **Warm SKUs: modest gains.** Hybrid+XGBoost vs the strong graph-only baseline is +3 pts Recall@5 and +1 pt CTR@3. Hybrid alone is on par with graph-only on NDCG@5.
* **Replay CTR / cart-recovery @3** = share of test events in which the SKU the shopper actually clicked (or that recovered the cart) is inside the top-3 list.
  A self-normalised IPS estimator using logged propensities is also in `offline_eval_summary.json`, but it needs ≥ 30 supporting events per cell and is noisy for low-overlap policies, so it is not used for the headline.
* The ranker (`test` AUC 0.861, AUCPR 0.127 vs 0.0125 base rate; ECE 0.0005) predicts P(this candidate is the one chosen *and* recovered | eligible pool) — a small number by construction (≈1 positive per ~80 eligible candidates), well calibrated, and used for ranking, not as a shopper-facing percentage.

## How it works in one page

When a shopper's item is out of stock at their fulfilment node, the engine answers one question: **which in-stock items would this shopper accept instead, and why?**

| Step | What happens | Why it exists |
|---|---|---|
| 1. Look up evidence | Count how many times shoppers switched away from this SKU (`N`) | Decides how much to trust behaviour versus appearance |
| 2. Retrieve candidates | FAISS finds ~300 look-alikes (CLIP image + text); the co-visitation graph adds items real shoppers switched to | Two independent views of "similar" |
| 3. Fuse | `score = α·graph + (1−α)·content`, `α = N / (N + τ)` | New SKUs lean on content, popular SKUs lean on behaviour |
| 4. Guard | Same leaf category → hard facets (size, wattage, dietary…) → stock ≥ 2 at the node → price cap | A wrong-size shoe is worse than no suggestion |
| 5. Re-rank | XGBoost scores `P(accept)` from 11 features | Learns what pure similarity cannot: price, brand, margin, depth of stock |
| 6. Explain | Computed badges; Qwen3-VL only phrases them (rule fallback otherwise) | Trust without letting a generative model pick items |
| 7. Learn | Clicks and cart recoveries are logged to `feedback_events.jsonl` | Closes the loop and feeds the live KPIs |

```mermaid
flowchart LR
    A([Shopper hits an out-of-stock item]) --> B["Retrieve<br/>graph + CLIP"] --> C["Fuse<br/>alpha(N)"] --> D["Guardrails<br/>facets, stock, price"] --> E["Re-rank<br/>XGBoost P(accept)"] --> F["Explain<br/>badges + Qwen3-VL"] --> G([Top-K in-stock substitutes])
    G --> H[("Feedback log<br/>click / cart recovery")]
```

## Architecture

### System context

```mermaid
flowchart TB
    subgraph CLIENTS["Clients"]
      U1["Shopper PDP / cart<br/>(Streamlit Tab 1)"]
      U2["Merchandiser<br/>(Tabs 2, 3, 4)"]
      U3["Operator / integrator<br/>(Tab 5, Swagger, curl)"]
    end
    subgraph SERVE["Serving layer (Flask + Flasgger, :5000)"]
      API["/health · /substitute ·<br/>/cold-start/enrich · /feedback · /kpis"]
      SVC["Service: lazy singleton,<br/>thread lock for live index adds"]
    end
    subgraph CORE["Engine (src/models)"]
      RET["HybridRetriever<br/>alpha-fusion + guardrails"]
      RNK["SubstitutionRanker<br/>XGBoost (CPU copy per request)"]
      IDX["VectorIndex<br/>faiss-gpu, faiss-cpu or torch"]
      GRA["Co-visitation graph<br/>(torch tensors)"]
      FS["FeatureStore<br/>catalog, inventory, facet rules, badges"]
    end
    subgraph EXT["External, optional"]
      VLM["Qwen3-VL-30B-A3B<br/>LM Studio :1234"]
    end
    subgraph ART["outputs/ (artifacts)"]
      A1[("data/ parquet + PNGs")]
      A2[("models/ graph, embeddings,<br/>index, ranker")]
      A3[("metrics/ json + csv")]
    end
    U1 --> API
    U2 --> SVC
    U3 --> API
    API --> SVC --> RET
    RET --> IDX
    RET --> GRA
    RET --> FS
    RET --> RNK
    SVC -. "facets, rationales" .-> VLM
    CORE -. loads .-> A2
    FS -. loads .-> A1
    SVC -- appends --> A3
```

### Components

| Component | Module | Responsibility | Runs on | Persisted as |
|---|---|---|---|---|
| Synthetic catalogue and logs | `src/data/synthetic_catalog.py` | 1,500 SKUs, 224² PNGs, 5-node inventory, 50,000 switch events with logged propensity | CPU | `catalog.parquet`, `inventory.parquet`, `session_switches.parquet`, `images/` |
| Feature store | `src/data/feature_store.py` | stock lookup, unit price, hard-facet validator with rejection reason, attribute badges | CPU | loaded from the parquet files |
| Multimodal encoder | `src/models/multimodal_encoder.py` | open_clip ViT-B-32 image + text towers, joint 512-d embedding, `VectorIndex`, live `add_sku` | CUDA fp16 | `multimodal_embeddings.npy`, `faiss_multimodal.index` |
| Co-visitation graph | `src/models/covisitation_graph.py` | time-decayed directed pairs, row-normalised transitions, PPMI, `N_i` | CUDA | `covisitation_graph.pt` |
| Hybrid retriever | `src/models/hybrid_retriever.py` | pool, α-fusion, guardrails in order, rejection audit, per-stage timings | CPU + index | in memory |
| Re-ranker | `src/models/substitution_ranker.py` | 11 pairwise features, XGBoost `P(accept)`, SHAP, calibration | CUDA train; CPU per request | `substitution_ranker_xgb.json` |
| VLM client | `src/llm/qwen_vl_client.py` | facet extraction, batched rationales, circuit breaker, rule fallback | external GPU | `vlm_inference.log` |
| Evaluation | `src/evaluation/` | offline metrics, slices, latency benchmark, five-flow report | CPU/CUDA | `metrics/*.json`, `plots/*.png` |
| API and UI | `src/api/`, `src/ui/` | Flask + Swagger; six-tab Streamlit workbench | CPU | logs, screenshots |

### Offline lifecycle (`scripts/run_pipeline.py`, about 74 s on an RTX 3090)

```mermaid
flowchart LR
    S0["0 env<br/>2.3 s"] --> S1["1 data<br/>12.9 s"] --> S2["2 embeddings + index<br/>8.2 s"] --> S3["3 graph<br/>0.2 s"] --> S4["4 visualisations<br/>12.6 s"] --> S5["5 ranker<br/>6.0 s"] --> S6["6 evaluation + latency<br/>14.1 s"] --> S7["7 flows<br/>13.9 s"] --> S8["8 feedback seed<br/>4.0 s"]
    S1 -. "split by session" .-> S3
    S1 -. "split by session" .-> S5
    S3 -. "train sessions only" .-> S5
```

Step by step:

1. **env** records Python, torch, CUDA, FAISS, XGBoost and VLM status to `environment.json` and decides the device.
2. **data** generates the catalogue, inventory and 50,000 switch events, then splits them: warm events by *session* (graph 50 %, ranker-train 20 %, ranker-val 10 %, test 20 %); cold-start SKUs (300, zero graph history) by *source SKU*.
3. **embeddings** encodes every image and title on the GPU, averages them into one L2-normalised vector and builds the FAISS index.
4. **graph** builds the co-visitation matrix from the *graph* split only, so evaluation sessions never influence it.
5. **visualisations** draws the five diagnostic figures (heatmap, embedding map, α curve, network, feature distributions).
6. **ranker** builds the candidate rows with the 11 features, trains XGBoost on `rank_train`, early-stops on `rank_val`, scores `test`, and writes SHAP, learning-curve and calibration plots.
7. **evaluation** replays the held-out events through all four policies and writes overall, sliced and latency metrics.
8. **flows** re-cuts the same events into the five flows and records a metric after every pipeline stage.
9. **feedback seed** writes simulated clicks and recoveries (`"simulated": true`) so the KPI counters are not empty.

### Online request lifecycle (`POST /api/v1/substitute`, retrieval p50 3.7 ms)

```mermaid
sequenceDiagram
    participant C as Client
    participant A as Flask API
    participant R as HybridRetriever
    participant I as FAISS index
    participant G as Graph
    participant F as FeatureStore
    participant X as XGBoost CPU copy
    participant V as Qwen3-VL
    C->>A: sku_id, node, k, tau, safety_stock_min, price cap
    A->>R: retrieve for sku and node
    R->>I: content top-300 (0.4 ms)
    R->>G: transition row and N_i (0.1 ms)
    R->>R: compute alpha, fuse and normalise scores
    R->>F: check leaf, facets, node stock and price cap (0.8 ms)
    F-->>R: eligible set plus a reason for every rejection
    R->>X: 11 features per candidate (1.2 ms)
    X-->>R: P(accept)
    R-->>A: top-K, scores, badges, stage timings
    opt rationale requested
      A->>V: one batched call, facts only (about 1.3 s)
      V-->>A: sentences, or fallback templates
    end
    A-->>C: JSON, rationale source is vlm or rule_fallback
```

1. The API validates the request (400 on bad input) and gets the shared `Service`.
2. The retriever fetches the content neighbours from FAISS and the graph row for the source SKU; `N` is the number of historical switches.
3. It computes `α`, min-max normalises both signals over the pool and blends them.
4. Guardrails run **in a fixed order** and each rejected candidate keeps its first failing reason: wrong leaf, hard-facet mismatch, stock below the safety level at the *shopper's* node, price rise above the cap.
5. Survivors get 11 features and an XGBoost `P(accept)`; the list is sorted by it.
6. Badges are computed from data. If `rationale=true`, one batched VLM call phrases the top-K; any number the model adds that is not in the supplied facts causes the rationale to be rejected for the template.
7. The response carries scores, badges, rationales labelled by source, stage latencies and (optionally) the rejection audit.

### Cold-start enrichment (`POST /api/v1/cold-start/enrich`)

```mermaid
sequenceDiagram
    participant UI as Streamlit or client
    participant API as Flask
    participant VLM as qwen3-vl
    participant ENC as CLIP on GPU
    participant IDX as Live FAISS index
    participant RT as HybridRetriever
    UI->>API: title, specs, image (path or base64)
    API->>VLM: image + title, return JSON facets
    VLM-->>API: facets (or regex fallback if offline)
    API->>API: title and spec facts override visual guesses
    API->>ENC: embed image + text
    ENC-->>API: 512-d vector
    API->>IDX: add_sku (searchable at once, in memory)
    API->>RT: retrieve with N = 0, so alpha = 0
    RT-->>API: guardrailed, XGBoost-ranked substitutes
    API-->>UI: facets, timings (VLM, CLIP, index), substitutes
```

### The three ideas

1. **α(Nᵢ) routing.** `N_i` is the number of historical OOS switches for the source SKU (graph split only). `α(0) = 0` → 100 % multimodal content; `α → 1` as evidence accumulates. `τ` (default 15), a manual α override, and `safety_stock_min` / `max_price_increase_pct` are all tunable per request.
   ![alpha](outputs/feature_visualizations/alpha_decay_routing_curve.png)
2. **Guardrails before ranking.** Same leaf category → hard facets (dietary tags ⊇, size/pack ratio, shoe/jacket size+gender+waterproof ≥, charger wattage ≥ / connector / device, tumbler capacity ±15 % + material, liner dimensions + material) → node stock ≥ `safety_stock_min` → price cap. Every rejected candidate keeps its reason (Tab 2 audit table).
3. **Honest explanations.** Badges ("Same Size & Fit", "12 % Lower Unit Price", "In Stock at Store #01") are computed from data. The VLM only *phrases* them; its output is rejected if it contains a number that is not in the supplied facts, and every card is labelled **Qwen3-VL** or **rule fallback**.

### Design decisions

| Decision | Alternative rejected | Reason |
|---|---|---|
| α = N/(N+τ), one interpretable knob | learned gate per category | explainable, tunable live in Tab 2, and no extra training data needed |
| Guardrails **before** the ranker | let the ranker learn compatibility | a hard rule is guaranteed; a learned one is probabilistic |
| VLM phrases, never selects | VLM ranks candidates | selection stays deterministic and auditable |
| CPU XGBoost copy per request | CUDA predict in workers | CUDA `predict()` off the main thread killed the Flask worker; CPU is also faster for ~80 rows |
| Train graph and ranker on separate session splits | one shared split | no evaluation leakage |

## Stage-by-stage flows

Each stage lists what goes in, what is done, what comes out and the metric that shows its effect. Numbers are from the held-out test split
(10,622 events, 4,182 positives) unless stated.

### Stage 1 · Data generation

```mermaid
flowchart LR
    A["Seed 42<br/>9 leaf templates"] --> B["1,500 SKUs<br/>facets, price, margin, rating"]
    B --> C["Repair facets so each SKU has<br/>at least 8 compatible alternatives"]
    C --> D["Render 224x224 PNGs<br/>5-node inventory 0 / 1 / 2-50"]
    D --> E["Sample 50,000 switches from compatible,<br/>in-stock candidates + logged propensity"]
    E --> F[("catalog, inventory,<br/>session_switches, images")]
```

| | |
|---|---|
| Input | seed, leaf templates, brand tiers, colour palettes, latent similarity and acceptance model |
| Process | create SKUs; guarantee ≥ 8 facet-compatible alternatives; render images; sample switches by a hidden softmax; hold out 300 SKUs (20 %) from the logs as true cold-start |
| Output | `catalog.parquet`, `inventory.parquet`, `session_switches.parquet`, 1,500 PNGs, `data_summary.json` |
| Key numbers | 1,500 SKUs · 50,000 events · 39.2 % accepted · 300 cold SKUs · stock: 5,357 healthy / 438 low / 1,705 out-of-stock SKU-node cells |
| Why it matters | switch targets are compatible and in stock *by construction*, so later "retention" metrics are about 100 % and must be re-measured on real logs |

### Stage 2 · Multimodal embeddings and vector index

```mermaid
flowchart LR
    I["SKU image"] --> IE["CLIP image tower<br/>fp16, CUDA"]
    T["Title + specs"] --> TE["CLIP text tower"]
    IE --> N1["L2-normalise"]
    TE --> N2["L2-normalise"]
    N1 --> J["Joint = normalised mean<br/>512-d"]
    N2 --> J
    N1 -. s_visual .-> K[("ranker features")]
    N2 -. s_text .-> K
    J --> X[("FAISS index<br/>cosine top-N")]
```

| | |
|---|---|
| Input | product PNG and text of each SKU; `open_clip ViT-B-32 (laion2b_s34b_b79k)` |
| Process | encode on the GPU, normalise, average, index; keep image-only and text-only vectors for ranker features |
| Output | `multimodal_embeddings.npy` (1,500×512), `faiss_multimodal.index`, `encoder_meta.json` |
| Metrics | 8.2 s to encode 1,500 SKUs, 584 MB peak VRAM, FAISS search p50 0.36 ms (`faiss-cpu`) |

### Stage 3 · Directed co-visitation graph

```mermaid
flowchart LR
    S["Graph split<br/>23,893 events"] --> P["Pair each OOS SKU with the SKU the shopper<br/>switched to, same leaf, weight exp(-lambda dt)"]
    P --> M["Dense CUDA matrix 1,500x1,500"]
    M --> T["Row-normalise<br/>transition probability"]
    T --> PP["PPMI = max(0, log p_ij / (p_i p_j))"]
    M --> N["N_i = history count per SKU"]
    PP --> O[("covisitation_graph.pt")]
    N --> O
```

| | |
|---|---|
| Input | `graph` split only (never the test split); λ = 0.0023 /s (5-min half-life) |
| Process | decayed directed pair counts → transition probabilities → PPMI to remove popularity bias |
| Output | `covisitation_graph.pt`; `N_i` for every SKU |
| Key numbers | 24,817 decayed pairs · 1,154 SKUs with history · 346 with `N = 0` · median warm `N` = 5 · max 4,137 · built in 0.2 s |

### Stage 4 · Dynamic weighted fusion (α)

```mermaid
flowchart TB
    Q(["OOS SKU, N_i"]) --> A{"N_i = 0 ?"}
    A -- yes --> C["alpha = 0<br/>100 percent content"]
    A -- no --> B["alpha = N / (N + tau), tau = 15"]
    B --> L{"alpha"}
    L -- "above 0.62 (N at least 25)" --> G["graph-led<br/>content breaks ties"]
    L -- "0.06 to 0.62 (N 1 to 24)" --> H["blend"]
    C --> F["score = alpha x graph_norm + (1 - alpha) x content_norm"]
    G --> F
    H --> F
```

| N<sub>i</sub> | 0 | 1 | 5 | 15 | 25 | 100 | 1,000 | 4,137 |
|---|---|---|---|---|---|---|---|---|
| α | 0.000 | 0.063 | 0.250 | 0.500 | 0.625 | 0.870 | 0.985 | 0.996 |

Both signals are min-max normalised over the surviving pool before blending. `τ` and a manual `alpha_override` are request parameters and Tab 2 sliders.

### Stage 5 · Guardrails

```mermaid
flowchart LR
    P["Pool<br/>299 median"] --> L{"Same leaf<br/>category?"}
    L -- no --> R1["reject different_leaf_category"]
    L -- yes --> H{"Hard facets<br/>compatible?"}
    H -- no --> R2["reject size_mismatch, material_mismatch,<br/>waterproof_rating_lower ..."]
    H -- yes --> S{"Stock at node<br/>at least 2?"}
    S -- no --> R3["reject insufficient_stock"]
    S -- yes --> PR{"Price rise<br/>at most 60 percent?"}
    PR -- no --> R4["reject price_increase_exceeds_cap"]
    PR -- yes --> OK["Eligible set<br/>14 to 33 median"]
```

Rules per leaf: milk, coffee, sparkling water: dietary tags ⊇, unit size, pack count. Trail shoes and waterproof jackets: size, gender, waterproof rating ≥. USB-C GaN chargers: wattage ≥, connector, device. Laptop sleeves: compatible device. Insulated tumblers: capacity ±15 %, material. Air-fryer liners: dimensions, material.
Order matters: a candidate is counted against the first rule it breaks, which is exactly what the Tab 2 audit table shows.

| Stage effect (median over events) | Warm strong | Warm thin | Cold-start | Stock pressure | Not equivalent |
|---|---|---|---|---|---|
| Pool → eligible | 299 → 33 | 299 → 17 | 299 → 17 | 299 → 21 | 299 → 14 |
| Equivalence precision, pool → eligible | 21 % → 100 % | 18 % → 100 % | 16 % → 100 % | 16 % → 100 % | 12 % → 100 % |
| Targets kept after the price cap | 99.2 % | 98.4 % | 98.2 % | 97.8 % | 98.8 % |

### Stage 6 · XGBoost re-ranker

```mermaid
flowchart LR
    E["Eligible candidates"] --> FB["11 pairwise features"]
    FB --> XG["XGBoost binary:logistic<br/>device=cuda, hist, depth 5, eta 0.06"]
    XG --> PA["P(accept)"]
    PA --> RK["Sort descending, top-K"]
    XG -.-> SH["SHAP + calibration"]
```

| | |
|---|---|
| Input | `s_graph, s_visual, s_text, s_hybrid, alpha_weight, price_ratio, unit_price_ratio, margin_delta, brand_match, rating_delta, stock_depth` |
| Process | trained on `rank_train` (grouped by source SKU), early-stopped on `rank_val`; best round 161 of 202 |
| Output | `substitution_ranker_xgb.json`, learning curve, SHAP plot, calibration curve |
| Quality | test AUC 0.861 · AUCPR 0.127 (base rate 0.0125) · ECE 0.0005 · Brier 0.0115 |

Feature importance (mean absolute SHAP):

| Rank | Feature | mean abs SHAP |
|---|---|---|
| 1 | `s_hybrid` | 0.835 |
| 2 | `s_graph` | 0.438 |
| 3 | `alpha_weight` | 0.390 |
| 4 | `price_ratio` | 0.261 |
| 5 | `unit_price_ratio` | 0.144 |
| 6 | `s_text` | 0.105 |
| 7 | `stock_depth` | 0.095 |
| 8 | `s_visual` | 0.082 |
| 9 | `margin_delta` | 0.074 |
| 10 | `rating_delta` | 0.047 |
| 11 | `brand_match` | 0.043 |

The fusion score (`s_hybrid`) and the graph signal dominate, followed by the evidence weight `alpha_weight` and the price ratio; brand match and rating difference matter least.

### Stage 7 · Explanation and feedback

```mermaid
flowchart LR
    T["Top-K substitutes"] --> BG["Computed badges<br/>size, brand, unit price, stock"]
    BG --> Q{"rationale requested<br/>and VLM online?"}
    Q -- yes --> V["One batched Qwen3-VL call<br/>facts only"]
    V --> CK{"numbers all in<br/>the facts?"}
    CK -- yes --> OKR["rationale, source = vlm"]
    CK -- no --> TPL
    Q -- no --> TPL["template rationale<br/>source = rule_fallback"]
    OKR --> OUT["Response"]
    TPL --> OUT
    OUT --> FB[("click / cart_recovery<br/>feedback_events.jsonl")]
    FB --> K["Live CTR and cart-recovery KPIs"]
```

| | |
|---|---|
| Input | the ranked list and the computed attribute differences |
| Process | badges from data; one batched VLM call (30 s circuit breaker); numeric grounding check; template fallback |
| Output | badges, a one-sentence rationale per item, `source` label, `feedback_events.jsonl` |
| Metrics | rationale batch p50 1.29 s (p95 2.50 s); 0 tests need the VLM |

## End-to-end flows

`python scripts/run_pipeline.py --only flows` (also part of the full pipeline) writes `outputs/metrics/flow_report.json` and
`outputs/plots/end_to_end_flow_metrics.png`; Tab 6 of the workbench renders them. A **flow** is a population of held-out OOS events that stress one
behaviour of the system. Each flow has two worked examples (different categories, picked deterministically: most recovered cart-saves first),
a seven-stage metric table for the whole flow and for each example, the final top-5 with badges, the unguarded content-only top-3
for contrast, and the rank every policy gave the shopper's real switches.

| Flow | Population (held-out events) | Routing |
|---|---|---|
| 1 · Warm, strong evidence | N ≥ 25 — 6,975 events, 2,636 positives | α ≥ 0.62, graph-led |
| 2 · Warm, thin evidence | 1 ≤ N < 25 — 2,315 events, 980 positives | α 0.06–0.62, graph + content blended |
| 3 · Cold-start | N = 0 — 1,332 events, 566 positives | α = 0, 100 % multimodal content |
| 4 · Stock pressure | top quartile of "share of facet-compatible alternatives out of stock at the node" (≥ 43 %) — 2,709 events, 1,008 positives | stock guardrail removes the bulk |
| 5 · Look-alikes that are not equivalent | unguarded content-only AEP@5 ≤ 0.2 — 5,535 events, 2,107 positives | hard facets must catch them |

Populations overlap (a cold-start event can also be under stock pressure).

### How events are routed to flows

```mermaid
flowchart TB
    E(["Held-out OOS event"]) --> N{"N_i"}
    N -- "at least 25" --> F1["Flow 1<br/>warm, strong evidence"]
    N -- "1 to 24" --> F2["Flow 2<br/>warm, thin evidence"]
    N -- "0" --> F3["Flow 3<br/>cold-start"]
    E --> SP{"alternatives out of stock<br/>at the node: top quartile?"}
    SP -- yes --> F4["Flow 4<br/>stock pressure"]
    E --> CF{"unguarded content-only<br/>AEP@5 at most 0.2?"}
    CF -- yes --> F5["Flow 5<br/>look-alikes not equivalent"]
```

Flows 1–3 partition the events by history; flows 4 and 5 are orthogonal cuts, so one event can belong to a history flow and to flow 4 and/or 5.
The seven pipeline stages measured in each flow are the ones documented in [Stage-by-stage flows](#stage-by-stage-flows).


**Overall metrics per flow** (Recall@5 by policy; Hybrid+XGBoost quality alongside):

| Flow | Graph | Content | Hybrid | **Hybrid+XGB** | R@1 | NDCG@5 | MRR | AEP@5 | CTR@3 | Cart-rec.@3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 · Warm, strong | 0.691 | 0.171 | 0.688 | **0.697** | 0.335 | 0.526 | 0.495 | 1.00 | 0.314 | 0.217 |
| 2 · Warm, thin | 0.586 | 0.199 | 0.652 | **0.685** | 0.317 | 0.508 | 0.476 | 1.00 | 0.317 | 0.233 |
| 3 · Cold-start | 0.030 | 0.233 | 0.587 | **0.661** | 0.260 | 0.468 | 0.435 | 1.00 | 0.287 | 0.218 |
| 4 · Stock pressure | 0.619 | 0.172 | 0.736 | **0.766** | 0.379 | 0.586 | 0.548 | 1.00 | 0.363 | 0.243 |
| 5 · Not equivalent | 0.654 | 0.061 | 0.765 | **0.775** | 0.366 | 0.584 | 0.542 | 1.00 | 0.356 | 0.248 |

**Stage-by-stage metrics** (median set size · share of recovered targets still present · share of the set satisfying the source's hard facets):

| Stage | 1 Warm strong | 2 Warm thin | 3 Cold-start | 4 Stock pressure | 5 Not equivalent |
|---|---|---|---|---|---|
| 1 · Pool (FAISS top-300 ∪ graph neighbours) | 299 · 100 % · 21 % | 299 · 100 % · 18 % | 299 · 100 % · 16 % | 299 · 100 % · 16 % | 299 · 100 % · 12 % |
| 2 · Same leaf + hard facets | 68 · 100 % · 100 % | 34 · 100 % · 100 % | 31 · 100 % · 100 % | 66 · 100 % · 100 % | 29 · 100 % · 100 % |
| 3 · Node stock ≥ 2 | 40 · 100 % | 21 · 100 % | 19 · 100 % | 34 · 100 % | 17 · 100 % |
| 4 · Price-rise cap = eligible set | 33 · 99.2 % | 17 · 98.4 % | 17 · 98.2 % | 21 · 97.8 % | 14 · 98.8 % |
| 5 · α-fusion ranking, Recall@5 | 0.688 | 0.652 | 0.587 | 0.736 | 0.765 |
| 6 · XGBoost re-rank, Recall@5 | 0.697 | 0.685 | 0.661 | 0.766 | 0.775 |
| 7 · Presented top-5, AEP@5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

![flow metrics](outputs/plots/end_to_end_flow_metrics.png)

### Worked examples (2 per flow)

| Flow | Example | Node | N<sub>i</sub> | α | Pool → eligible | Events (positives) | Recall@5 Hybrid → XGB |
|---|---|---|---|---|---|---|---|
| 1 | `sku_1324` Nest & Co Sport Forest Insulated Tumbler | STORE_FL_01 | 4,137 | 0.996 | 299 → 50 | 1,673 (558) | 0.548 → 0.548 |
| 1 | `sku_0853` Zapp Value White USB-C GaN Charger | STORE_FL_02 | 954 | 0.985 | 299 → 55 | 396 (196) | 0.347 → 0.372 |
| 2 | `sku_0287` Glacier Fizz Sport Navy Light Roast Coffee | STORE_FL_03 | 16 | 0.516 | 299 → 44 | 16 (12) | 0.917 → 0.917 |
| 2 | `sku_1023` Zapp Value Forest USB-C GaN Charger | STORE_FL_02 | 23 | 0.605 | 299 → 49 | 12 (9) | 0.333 → 0.333 |
| 3 | `sku_0550` Ridgeline Value Teal Trail Running Shoes | STORE_FL_02 | 0 | 0.000 | 299 → 10 | 17 (15) | 0.867 → 0.800 |
| 3 | `sku_1448` HouseBrand Value Grey Air Fryer Liners | STORE_FL_01 | 0 | 0.000 | 299 → 10 | 14 (12) | 1.000 → 1.000 |
| 4 | `sku_1276` KitchenKind Eco Teal Insulated Tumbler | STORE_FL_02 | 2,037 | 0.993 | 299 → 33 | 713 (230) | 0.722 → 0.722 |
| 4 | `sku_0678` Ridgeline Sport Forest Waterproof Jacket | STORE_FL_02 | 396 | 0.964 | 299 → 5 | 141 (50) | 1.000 → 1.000 |
| 5 | `sku_1324` Nest & Co Sport Forest Insulated Tumbler (same SKU as flow 1, different event subset) | STORE_FL_01 | 4,137 | 0.996 | 299 → 50 | 1,673 (558) | 0.548 → 0.548 |
| 5 | `sku_1111` Nimbus Tech Premium Black Laptop Sleeve | STORE_FL_02 | 525 | 0.972 | 299 → 15 | 223 (128) | 0.898 → 0.875 |

Walk-through of cold-start example 1 (`sku_0550`, trail running shoes, no history): FAISS returns 299 neighbours across categories → 110 are
other categories, 49 fail `waterproof_rating_lower`, 118 fail `size_mismatch`, 9 are below safety stock at the node, 3 exceed the price cap → **10 eligible**.
Unguarded content-only would rank `sku_0600` and `sku_0661` (cosine 0.993 / 0.989) second and third — both break a hard attribute.
The XGBoost top-5 puts the shopper's real recovery SKU first (P(accept) 0.203). The tab's **Explain with Qwen3-VL** button then calls the live API for grounded rationales
(e.g. "Same size & fit • $1.50 less • In stock at Store #02"), labelled **Qwen3-VL** or **rule fallback**.

How to read this honestly:

* **Retention is ~100 % at the first three stages by construction**: in this synthetic data every observed switch target was sampled from the facet-compatible, in-stock set,
  so the guardrails cannot lose it. What the stages do show is the *set-size collapse* (299 → 10–33 candidates) and the *equivalence-precision jump* (12–21 % → 100 %).
  Real logs would also contain non-equivalent switches the guardrails would reject; measure that on production data before trusting 100 %.
* The price cap is the only stage that costs targets (0.8–2.2 % of positives, e.g. the 97.8 % in the stock-pressure flow).
* **Warm, strong evidence is the weakest flow for the hybrid**: Hybrid (0.688) is no better than Graph-only (0.691), and XGBoost lifts it only to 0.697 (+0.6 pt over Graph-only). Behaviour already carries the signal.
  Gains grow as evidence thins (flow 2: +10 pts over graph-only) and are largest with none (flow 3).
* In flow 5, Content-only's AEP@5 is 0.12 and Graph-only's 0.82, versus 1.00 for both guarded policies: this is the case guardrails exist for.
* Per-example numbers come from few events (9–16 positives in several examples) and are illustrative, not statistically meaningful; the flow-level table is the benchmark.
  XGBoost does not win every example (flow 3 example 1 and flow 5 example 2 are slightly lower than the fusion score).

## Model comparison

The system has five learned or served models and four ranking *policies* built from them. All policies rank the same held-out events, so the comparison is like for like.

### The models

| # | Model | Role | Technology | Trained / fitted on | Runs on |
|---|---|---|---|---|---|
| 1 | Co-visitation graph | behavioural similarity and the evidence count `N` | dense CUDA tensors, time-decayed PPMI | `graph` split (50 % of warm sessions) | CUDA |
| 2 | CLIP ViT-B-32 + FAISS | content similarity from image and text | open_clip `laion2b_s34b_b79k`, fp16 | pretrained, frozen | CUDA (encode), CPU (index) |
| 3 | α-fusion with guardrails | combine 1 and 2; enforce hard rules | rule: `α = N/(N+τ)`, τ = 15 | no training | CPU |
| 4 | XGBoost re-ranker | learn `P(accept)` from 11 features | `xgboost 2.1.4`, hist, CUDA | `rank_train`, early-stop on `rank_val` | CUDA train, CPU serve |
| 5 | Qwen3-VL-30B-A3B | read images for new SKUs; phrase rationales | LM Studio, OpenAI-compatible | pretrained, not fine-tuned | external GPU |

### The four ranking policies

| Policy | Candidate pool | Ranking signal | Facet + price guardrails | Learned | Purpose |
|---|---|---|---|---|---|
| **Graph-only** | same leaf, in stock | co-visitation score | no | no | behavioural baseline |
| **Content-only** | same leaf, in stock | CLIP cosine | no | no | content baseline (works for cold start) |
| **Hybrid** | same leaf, in stock, facets, price | `α·graph + (1−α)·content` | yes | no | the proposed fusion |
| **Hybrid + XGBoost** | same as Hybrid | XGBoost `P(accept)` | yes | yes | production configuration |

The baselines deliberately skip the facet and price guardrails: they show what each signal alone would put in front of a shopper.
Their lower attribute-equivalence precision (graph 0.861, content 0.385) is the price of having no rules. The guarded policies score 1.000 by construction.

### Capability matrix

| Capability | Graph-only | Content-only | Hybrid | Hybrid + XGB |
|---|---|---|---|---|
| Uses shopper behaviour | ✔ | ✘ | ✔ | ✔ |
| Uses image + text content | ✘ | ✔ | ✔ | ✔ |
| Works with zero history | ✘ | ✔ | ✔ | ✔ |
| Hard-attribute guardrails | ✘ | ✘ | ✔ | ✔ |
| Learns price / brand / stock effects | ✘ | ✘ | ✘ | ✔ |
| Overall Recall@5 | 0.577 | 0.186 | 0.666 | **0.689** |
| Cold-start Recall@5 | 0.030 | 0.233 | 0.587 | **0.661** |
| Attribute-equivalence precision@5 | 0.861 | 0.385 | 1.000 | 1.000 |

### Overall comparison

| Policy | R@1 | R@3 | R@5 | R@10 | NDCG@5 | MRR | AEP@5 | CTR@3 | Cart-rec.@3 |
|---|---|---|---|---|---|---|---|---|---|
| Graph-only | 0.284 | 0.480 | 0.577 | 0.670 | 0.437 | 0.416 | 0.861 | 0.270 | 0.189 |
| Content-only | 0.047 | 0.100 | 0.186 | 0.313 | 0.112 | 0.129 | 0.385 | 0.051 | 0.039 |
| Hybrid | 0.297 | 0.539 | 0.666 | 0.797 | 0.490 | 0.460 | **1.000** | 0.302 | 0.212 |
| **Hybrid + XGB** | **0.320** | **0.561** | **0.689** | **0.819** | **0.514** | **0.483** | **1.000** | **0.311** | **0.221** |

Hybrid + XGB is +19 % Recall@5 over graph-only, ×3.7 over content-only and +2.3 pt over the fusion score alone. It leads at every K; the gap to graph-only is widest at K = 3–5.

### Comparison across the five flows

Recall@5 by flow (best in bold) and the lift of the production policy over the best single signal:

| Flow | Graph-only | Content-only | Hybrid | Hybrid+XGB | Best single signal | Lift of Hybrid+XGB over it | XGB over Hybrid |
|---|---|---|---|---|---|---|---|
| 1 · Warm, strong | 0.691 | 0.171 | 0.688 | **0.697** | 0.691 (graph) | +1% (+0.6 pt) | +0.9 pt |
| 2 · Warm, thin | 0.586 | 0.199 | 0.652 | **0.685** | 0.586 (graph) | +17% (+9.9 pt) | +3.3 pt |
| 3 · Cold-start | 0.030 | 0.233 | 0.587 | **0.661** | 0.233 (content) | +183% (+42.8 pt) | +7.4 pt |
| 4 · Stock pressure | 0.619 | 0.172 | 0.736 | **0.766** | 0.619 (graph) | +24% (+14.7 pt) | +3.0 pt |
| 5 · Not equivalent | 0.654 | 0.061 | 0.765 | **0.775** | 0.654 (graph) | +18% (+12.0 pt) | +1.0 pt |

![flow metrics](outputs/plots/end_to_end_flow_metrics.png)

**All metrics, all four models, every flow** (best per column in bold):

**1 · Warm, strong** — 6,975 events, 2,636 positives

| Policy | R@1 | R@3 | R@5 | R@10 | NDCG@5 | MRR | AEP@5 | CTR@3 | Cart-rec.@3 |
|---|---|---|---|---|---|---|---|---|---|
| Graph-only | **0.336** | 0.572 | 0.691 | 0.809 | 0.521 | 0.491 | 0.990 | 0.313 | 0.216 |
| Content-only | 0.030 | 0.068 | 0.171 | 0.315 | 0.094 | 0.111 | 0.381 | 0.034 | 0.026 |
| Hybrid | 0.332 | 0.566 | 0.688 | 0.808 | 0.519 | 0.489 | **1.000** | 0.310 | 0.214 |
| Hybrid+XGBoost | 0.335 | **0.575** | **0.697** | **0.820** | **0.526** | **0.495** | **1.000** | **0.314** | **0.217** |

**2 · Warm, thin** — 2,315 events, 980 positives

| Policy | R@1 | R@3 | R@5 | R@10 | NDCG@5 | MRR | AEP@5 | CTR@3 | Cart-rec.@3 |
|---|---|---|---|---|---|---|---|---|---|
| Graph-only | 0.306 | 0.501 | 0.586 | 0.645 | 0.454 | 0.428 | 0.806 | 0.291 | 0.212 |
| Content-only | 0.069 | 0.148 | 0.199 | 0.314 | 0.135 | 0.153 | 0.401 | 0.079 | 0.063 |
| Hybrid | 0.249 | 0.493 | 0.652 | 0.798 | 0.456 | 0.421 | **1.000** | 0.289 | 0.209 |
| Hybrid+XGBoost | **0.317** | **0.551** | **0.685** | **0.810** | **0.508** | **0.476** | **1.000** | **0.317** | **0.233** |

**3 · Cold-start** — 1,332 events, 566 positives

| Policy | R@1 | R@3 | R@5 | R@10 | NDCG@5 | MRR | AEP@5 | CTR@3 | Cart-rec.@3 |
|---|---|---|---|---|---|---|---|---|---|
| Graph-only | 0.004 | 0.016 | 0.030 | 0.065 | 0.017 | 0.041 | 0.283 | 0.011 | 0.007 |
| Content-only | 0.088 | 0.168 | 0.233 | 0.306 | 0.160 | 0.170 | 0.383 | 0.092 | 0.071 |
| Hybrid | 0.219 | 0.495 | 0.587 | 0.742 | 0.417 | 0.393 | **1.000** | 0.279 | 0.210 |
| Hybrid+XGBoost | **0.260** | **0.514** | **0.661** | **0.830** | **0.468** | **0.435** | **1.000** | **0.287** | **0.218** |

**4 · Stock pressure** — 2,709 events, 1,008 positives

| Policy | R@1 | R@3 | R@5 | R@10 | NDCG@5 | MRR | AEP@5 | CTR@3 | Cart-rec.@3 |
|---|---|---|---|---|---|---|---|---|---|
| Graph-only | 0.342 | 0.540 | 0.619 | 0.693 | 0.489 | 0.467 | 0.778 | 0.310 | 0.201 |
| Content-only | 0.049 | 0.115 | 0.172 | 0.252 | 0.110 | 0.126 | 0.386 | 0.061 | 0.043 |
| Hybrid | 0.349 | 0.610 | 0.736 | 0.858 | 0.554 | 0.517 | **1.000** | 0.349 | 0.227 |
| Hybrid+XGBoost | **0.379** | **0.652** | **0.766** | **0.878** | **0.586** | **0.548** | **1.000** | **0.363** | **0.243** |

**5 · Not equivalent** — 5,535 events, 2,107 positives

| Policy | R@1 | R@3 | R@5 | R@10 | NDCG@5 | MRR | AEP@5 | CTR@3 | Cart-rec.@3 |
|---|---|---|---|---|---|---|---|---|---|
| Graph-only | 0.315 | 0.542 | 0.654 | 0.738 | 0.493 | 0.460 | 0.822 | 0.301 | 0.207 |
| Content-only | 0.023 | 0.049 | 0.061 | 0.214 | 0.042 | 0.084 | 0.118 | 0.024 | 0.019 |
| Hybrid | 0.333 | 0.625 | 0.765 | 0.880 | 0.560 | 0.514 | **1.000** | 0.342 | 0.238 |
| Hybrid+XGBoost | **0.366** | **0.652** | **0.775** | **0.893** | **0.584** | **0.542** | **1.000** | **0.356** | **0.248** |

**Who wins where** (winner and its margin over the runner-up, in points):

| Flow | R@1 | R@5 | NDCG@5 | MRR | CTR@3 | Cart-rec.@3 |
|---|---|---|---|---|---|---|
| 1 · Warm, strong | Graph-only (+0.1 pt) | Hybrid+XGBoost (+0.6 pt) | Hybrid+XGBoost (+0.4 pt) | Hybrid+XGBoost (+0.4 pt) | Hybrid+XGBoost (+0.0 pt) | Hybrid+XGBoost (+0.1 pt) |
| 2 · Warm, thin | Hybrid+XGBoost (+1.1 pt) | Hybrid+XGBoost (+3.3 pt) | Hybrid+XGBoost (+5.2 pt) | Hybrid+XGBoost (+4.8 pt) | Hybrid+XGBoost (+2.7 pt) | Hybrid+XGBoost (+2.1 pt) |
| 3 · Cold-start | Hybrid+XGBoost (+4.1 pt) | Hybrid+XGBoost (+7.4 pt) | Hybrid+XGBoost (+5.1 pt) | Hybrid+XGBoost (+4.1 pt) | Hybrid+XGBoost (+0.8 pt) | Hybrid+XGBoost (+0.8 pt) |
| 4 · Stock pressure | Hybrid+XGBoost (+3.0 pt) | Hybrid+XGBoost (+3.0 pt) | Hybrid+XGBoost (+3.3 pt) | Hybrid+XGBoost (+3.1 pt) | Hybrid+XGBoost (+1.4 pt) | Hybrid+XGBoost (+1.6 pt) |
| 5 · Not equivalent | Hybrid+XGBoost (+3.3 pt) | Hybrid+XGBoost (+1.0 pt) | Hybrid+XGBoost (+2.4 pt) | Hybrid+XGBoost (+2.8 pt) | Hybrid+XGBoost (+1.4 pt) | Hybrid+XGBoost (+1.0 pt) |

### Comparison at each pipeline stage

Stage metrics are about the *candidate set*, not a policy, so they are identical for the four policies up to the guardrails; they diverge at the ranking stage.

| Stage | What changes | Warm strong | Warm thin | Cold-start | Stock pressure | Not equivalent |
|---|---|---|---|---|---|---|
| 1 Pool | size · equivalence precision | 299 · 21 % | 299 · 18 % | 299 · 16 % | 299 · 16 % | 299 · 12 % |
| 2 Leaf + facets | size · equivalence precision | 68 · 100 % | 34 · 100 % | 31 · 100 % | 66 · 100 % | 29 · 100 % |
| 3 Node stock | size | 40 | 21 | 19 | 34 | 17 |
| 4 Price cap | size · targets kept | 33 · 99.2 % | 17 · 98.4 % | 17 · 98.2 % | 21 · 97.8 % | 14 · 98.8 % |
| 5 Fusion ranking | Recall@5 (Hybrid) | 0.688 | 0.652 | 0.587 | 0.736 | 0.765 |
| 6 XGBoost re-rank | Recall@5 (Hybrid+XGB) | 0.697 | 0.685 | 0.661 | 0.766 | 0.775 |
| 6 gain | XGB minus fusion | +0.9 pt | +3.3 pt | +7.4 pt | +3.0 pt | +1.0 pt |

### Detailed reading

* **Graph-only** is a strong baseline where history is deep (flow 1: 0.691) and collapses at `N = 0` (0.030). It also puts a hard-attribute violation in about 14 % of its top-5 (AEP 0.861).
* **Content-only** never wins a flow but is the only unguarded signal that works with no history (0.233). Rendered flat-colour icons carry little visual information, so CLIP alone is weak; in flow 5 it reaches only 0.061 with AEP 0.118.
* **Hybrid** adds both signals and the guardrails. It equals graph-only in flow 1 (0.688 vs 0.691), so behaviour already carries the signal there, and it improves most where evidence is thin or absent (+6.6 pt in flow 2, +55.7 pt in flow 3 over graph-only).
* **Hybrid + XGBoost** is best or tied in nearly every cell of the winner table. Its gain over the fusion score is largest where evidence is thinnest (+7.4 pt cold-start) because price, brand and stock features then carry information the missing graph cannot.
* **Qwen3-VL** is not part of the ranking, so it does not move Recall; it affects *understanding* (cold-start facets) and *trust* (rationales). Its cost is latency (about 1.3 s per batched rationale call versus 3.7 ms for the whole retrieval).

### Strengths and limits

| Model | Strengths | Limits |
|---|---|---|
| Graph | real preferences, hard to fake; strongest with deep history | blind at `N = 0`; noisy when `N` is small; popularity-skewed |
| CLIP + FAISS | works with zero history; understands colour, shape, text | ignores size, wattage and behaviour; weak on flat icons |
| α-fusion + guardrails | smooth hand-over; explainable; 100 % attribute-equivalent | τ is one global constant, not learned per category |
| XGBoost | +2.3 pt Recall@5 overall; calibrated (ECE 0.0005) | learns a synthetic acceptance model; real-data gains may differ |
| Qwen3-VL | zero-shot facets; grounded phrasing; local and private | about 1 s per call, shares the GPU, needs validation (fallback is built in) |

The presentation (`presentation/`) walks through the same comparison slide by slide, including one slide per model.

## Metrics reference

| Metric | Definition | Reading it |
|---|---|---|
| **Positive** | held-out event where the shopper switched to a SKU **and** the cart was recovered | the thing a good list should contain |
| **Recall@K** | share of positives whose switch target is in the top-K | primary quality metric; K = 1, 3, 5, 10 |
| **NDCG@K** | like Recall but earlier ranks score more (`1/log₂(rank+1)`) | rewards putting the right item first |
| **MRR** | mean of `1/rank` of the target (0 if not retrieved) | how high the first hit is |
| **AEP@K** (attribute-equivalence precision) | share of the top-K that satisfy the source's hard facets | safety; guarded policies are 1.000 by construction |
| **CTR@3 (replay)** | share of events whose clicked SKU is in the top-3 | offline stand-in for click-through |
| **Cart-recovery@3 (replay)** | share of events whose recovering SKU is in the top-3 | offline stand-in for saved carts |
| **SNIPS** | self-normalised inverse-propensity estimate using logged propensities | in the JSON, masked below 30 supporting events; not used for headlines |
| **Target retention** | share of positives still in the candidate set after a stage | catches stages that throw away the right answer |
| **Equivalence precision** | share of a candidate set that satisfies the hard facets | shows the guardrails doing their job |
| **AUC / AUCPR / ECE / Brier** | ranker quality and calibration on `test` | 0.861 / 0.127 (base 0.0125) / 0.0005 / 0.0115 |
| **p50 / p95 / p99 (ms)** | latency percentiles per stage | retrieval p50 3.7 ms, p95 20.9 ms |

Three levels of metrics are reported: **overall** (all events), **flow-level** (five populations, four models each) and **stage-level** (set size, retention and equivalence at every pipeline stage). Overall and flow metrics are in `offline_eval_summary.json` and `flow_report.json`; slices by category, node and history tier are in `offline_eval_slices.csv`.

## Quick start

```bash
pip install -r requirements.txt          # install the CUDA build of torch for your driver (this repo was run on torch 2.8.0+cu128)
cp .env.example .env                     # optional
chmod +x run_e2e.sh && ./run_e2e.sh      # FRESH=1 wipes outputs/ first; USE_VLM=0 forces the rule fallback; INSTALL=1 pip-installs
# Windows without Git Bash:  powershell -File run_e2e.ps1 [-Fresh] [-Install]
```

`run_e2e.sh` (1) creates `outputs/` and checks Python/CUDA, (2) runs the pipeline, (3) runs pytest, (4) starts Flask `:5000` and Streamlit `:8501` in the background and waits for readiness,
(5) runs Playwright against Swagger and all six tabs, (6) audits every expected artifact, and always stops only the servers it started. Typical wall time on an RTX 3090: ~3 min.

Manual use:

```bash
python scripts/run_pipeline.py                 # or --only graph ranker eval flows
python -m src.api.app                          # http://127.0.0.1:5000/apidocs/
python -m streamlit run src/ui/streamlit_app.py
python -m pytest tests/test_pipeline.py        # VLM is forced off in tests
```

### Local VLM (qwen3-vl-30b-a3b-instruct)

Any OpenAI-compatible server works (LM Studio, vLLM, SGLang, Ollama, llama.cpp). In `.env`:

```
LOCAL_LLM_BASE_URL=http://127.0.0.1:1234/v1     # LM Studio default
LOCAL_LLM_MODEL=qwen3-vl-30b-a3b-instruct
USE_VLM=1                                        # 0 = never call the server
```

Used for (a) **cold-start facet extraction** from image + title (silhouette, colour, material, pack count, dietary/compatibility flags) and (b) **one batched rationale call** per result page.
If the server is down, mis-named, slow, or returns bad JSON the client opens a 30 s circuit breaker and falls back to regex/keyword extraction and template rationales — `source` in every response says which path produced it.
Facts stated explicitly in the title/specs always override the model's visual guesses. All prompts, latencies and fallback events go to `outputs/logs/vlm_inference.log`.
Measured here: facet extraction ≈ 1.5–3 s, batched rationale p50 ≈ 1.2 s (shares the 24 GB GPU with the 30B model).

## GPU acceleration notes

| Stage | Where it runs | Note |
|---|---|---|
| CLIP encode (images + specs) | CUDA, fp16 | 1,500 SKUs in ~7 s, ~0.6 GB peak VRAM |
| Co-visitation graph, transition, PPMI | torch sparse/dense on CUDA | 24.8k decayed pairs, 0.2 s |
| Vector search | FAISS | **`faiss-cpu` here** — there is no Windows `faiss-gpu` wheel. `VectorIndex` tries `faiss-gpu` → `faiss-cpu` → a torch CUDA matmul+top-k, and always saves a CPU-format index |
| XGBoost training | `device="cuda"`, `tree_method="hist"` | ~4.5 s, early-stopped at round 161 |
| XGBoost scoring | CUDA for large batches (≥ 2,000 rows, main thread — offline eval scores ~330k rows); CPU copy of the same model for per-request scoring | XGBoost's CUDA predictor is not safe on worker threads: a `predict()` from a Flask worker killed the process, and even a correct run exited with code 127. A regression test covers it. For ~80 candidates the CPU path is also faster (p50 ≈ 1 ms vs ≈ 10–40 ms GPU launch overhead) |
| UMAP | falls back to **t-SNE** | `umap-learn` is installed but crashes on NumPy 2 (`np.infty`); the file is still named `embedding_umap_clusters.png` and its title says t-SNE |

Everything falls back to CPU cleanly when CUDA is absent (`FORCE_CPU=true` or no GPU); the test-suite exercises the CPU paths explicitly.

## Latency (300 requests, RTX 3090 host, ms)

| Stage | p50 | p95 | p99 |
|---|---|---|---|
| FAISS content search | 0.39 | 0.56 | 0.66 |
| Graph row lookup | 0.09 | 0.12 | 0.15 |
| Guardrail filter | 0.83 | 1.50 | 1.59 |
| Feature build | 0.22 | 0.34 | 0.39 |
| XGBoost scoring | 1.22 | 17.97 | 19.36 |
| **Retrieval total** | **3.8** | **20.0** | **21.8** |
| Qwen3-VL batched rationale (5 pages) | 1,237 | 2,332 | 2,537 |

(`outputs/metrics/latency_benchmark.json`; the XGBoost tail is the first request touching a cold CPU copy and occasional large candidate pools.)

## API

Swagger UI: `http://127.0.0.1:5000/apidocs/` · every request is logged as JSON to `outputs/logs/flask_api.log` with a request id.

```bash
curl -s localhost:5000/health | jq '.cuda, .vlm.status, .index'

curl -s -X POST localhost:5000/api/v1/substitute -H 'Content-Type: application/json' -d '{
  "sku_id": "sku_0021", "node": "STORE_FL_01", "k": 4, "rationale": true,
  "tau": 15, "safety_stock_min": 2, "max_price_increase_pct": 60 }'
# optional: "alpha_override": 0.3, "use_ranker": false, "include_rejected": false

curl -s -X POST localhost:5000/api/v1/cold-start/enrich -H 'Content-Type: application/json' -d '{
  "title": "Aero Cook Teal Insulated Tumbler 30 oz stainless steel",
  "specs": "capacity 30 oz; stainless steel", "image_path": "outputs/data/images/sku_1200.png",
  "price": 31.5, "node": "STORE_FL_01", "k": 4 }'        # or "image_b64": "<base64 png>"

curl -s -X POST localhost:5000/api/v1/feedback -H 'Content-Type: application/json' -d '{
  "action": "click", "sku_id": "sku_0021", "substitute_id": "sku_0138", "node": "STORE_FL_01", "rank": 1 }'
# action ∈ impression | click | cart_recovery   →  appends to outputs/metrics/feedback_events.jsonl

curl -s localhost:5000/api/v1/kpis      # live Substitution CTR and Cart Recovery Rate
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | CUDA, GPU name, VRAM, loaded artifacts, index/encoder backend, ranker inference modes, VLM status, KPIs |
| `POST /api/v1/substitute` | ranked in-stock substitutes, score breakdown, diffs, optional rationales, stage latencies, rejection audit |
| `POST /api/v1/cold-start/enrich` | VLM facets → GPU CLIP embedding → **live** FAISS add → α = 0 substitutes (the live add is in-memory; persisted models are not modified) |
| `POST /api/v1/feedback` | event log + KPI counters |

Validation errors return `400 {"error": ...}`; `image_path` is restricted to images inside the project directory.

![swagger](outputs/screenshots/swagger_api_docs.png)

## Streamlit workbench

| Tab | What it shows |
|---|---|
| 1 · Shopper PDP & Cart Recovery | pick node + OOS SKU → visual cards, badges, Qwen rationales, P(accept); **Click** / **Replace in Cart** update live CTR and Cart Recovery Rate |
| 2 · α & Guardrail Tuner | sliders for τ, manual α, safety stock, price cap; live α(N) curve; **filtered-out candidates audit** with rejection reasons |
| 3 · Cold-Start VLM Inspector | pick a zero-history SKU or upload an image → Qwen facets → GPU embed → live index → α = 0 recommendations, with VLM/CLIP/index timings |
| 4 · Offline Evaluation | metric tables, all 10 plots, slice explorer over `offline_eval_slices.csv` |
| 5 · Telemetry & API Explorer | VRAM, latency percentiles, log tail viewer, live API payload tester |
| 6 · End-to-End Flows | 5 flows × 2 worked examples, metrics at every pipeline stage and overall (see [End-to-end flows](#end-to-end-flows)); **Explain with Qwen3-VL** calls the live API |

![tab1](outputs/screenshots/tab1_shopper_pdp_recovery.png)
![tab2](outputs/screenshots/tab2_hybrid_alpha_tuner.png)
![tab3](outputs/screenshots/tab3_cold_start_vlm_inspector.png)
![tab6](outputs/screenshots/tab6_end_to_end_flows.png)

<details><summary>Tab 4 and Tab 5 screenshots</summary>

![tab4](outputs/screenshots/tab4_offline_eval_diagnostics.png)
![tab5](outputs/screenshots/tab5_system_telemetry_api.png)

</details>

In the Tab 3 screenshot Qwen3-VL read the generated image correctly (category *milk*, colour *teal*, silhouette *bottle*, pack count 2 from the "x2" badge) without being given specs.

## Feature visualizations and training diagnostics

| | |
|---|---|
| ![](outputs/feature_visualizations/category_stockout_heatmap.png) | ![](outputs/feature_visualizations/embedding_umap_clusters.png) |
| ![](outputs/feature_visualizations/covisitation_network_sample.png) | ![](outputs/feature_visualizations/pairwise_feature_distributions.png) |
| ![](outputs/plots/xgb_training_learning_curve.png) | ![](outputs/plots/shap_feature_importance.png) |
| ![](outputs/plots/calibration_reliability_curve.png) | |

## `outputs/` reference

```text
outputs/
├── data/            catalog.parquet (1,500 SKUs, facets) · inventory.parquet (5 nodes × 1,500; 0 / 1 / 2–50) ·
│                    session_switches.parquet (50,000 events: split, propensity, outcomes) · images/ (1,500 × 224² PNG) ·
│                    ingested/ (images from live cold-start enrich) · data_summary.json
├── models/          covisitation_graph.pt · multimodal_embeddings.npy (+ image_/text_embeddings.npy) · faiss_multimodal.index (CPU format) ·
│                    substitution_ranker_xgb.json (weights + metadata attrs) · encoder_meta.json
├── feature_visualizations/   category_stockout_heatmap · embedding_umap_clusters · alpha_decay_routing_curve ·
│                             covisitation_network_sample · pairwise_feature_distributions        (all 300 DPI)
├── plots/           xgb_training_learning_curve · shap_feature_importance · recall_ndcg_at_k_comparison ·
│                    cold_vs_warm_slice_lift · calibration_reliability_curve · end_to_end_flow_metrics
├── metrics/         training_history.json (graph + XGBoost rounds) · offline_eval_summary.json · offline_eval_slices.csv ·
│                    latency_benchmark.json · flow_report.json · feedback_events.jsonl · environment.json
├── screenshots/     swagger_api_docs · tab1 … tab6 (Playwright)
└── logs/            pipeline_execution.log · training_audit.log · flask_api.log · vlm_inference.log (+ flask_/streamlit_server.log)
```

## Data and evaluation design

* **Catalogue:** 9 leaf categories in 4 verticals; each SKU snaps to a large compatible group if it would have < 8 facet-compatible alternatives. Ground-truth switches are sampled from facet-compatible, in-stock (≥ 2) candidates by a hidden softmax over latent similarity (colour, style, brand tier, price, noise), popularity, brand match and price ratio; acceptance is another hidden function of the same signals plus noise.
* **Splits (no leakage):** warm events are split **by session** — `graph` 50 % (builds the graph and `N_i`), `rank_train` 20 %, `rank_val` 10 %, `test` 20 %; cold-start events (5 %, 300 SKUs with zero graph history) are split **by source SKU** 40/10/50 %. ≈ 20 % of SKUs are therefore true cold-start sources.
* **Policies:** Graph-/Content-only share the same pool (same leaf, stock) but skip facet and price guardrails; Hybrid / Hybrid+XGB apply all of them. About 3 % of true targets exceed the default +60 % price cap and are unreachable for the guarded policies — that cost is included in their numbers.
* **Attribute Equivalence Precision@K** = share of the top-K that satisfy the source SKU's hard facets (1.000 for guarded policies by construction; it measures what the baselines would show shoppers).

## Limitations and honest caveats

* Synthetic everything; absolute numbers are not predictive of production. The hidden generative model shares signals (similarity, price, brand) with the features, which favours the learned ranker and hybrid.
* The cold-start headline is mostly guardrails + content; CLIP alone is weak here (rendered flat-colour icons carry little visual information beyond colour/shape/badge).
* Popularity is extremely skewed (top SKU N_i ≈ 4,100; median warm N_i = 5), so most SKUs sit at α < 0.5 with τ = 15.
* Live cold-start indexing is in-memory per API process; restart the API to reset it. Re-enriching the same title adds another vector.
* The Flask dev server is used for the demo; put gunicorn/waitress in front for real traffic.
* Streamlit is pinned by the environment at 1.12 (no `st.rerun`, `cache_resource`, nested columns); the UI avoids newer APIs.
* Simulated feedback seeded by the pipeline (`"simulated": true`, ~580 events) feeds the initial KPI counters; the UI test adds a few more.

## Repository layout

```text
config/settings.py            pydantic settings; creates outputs/ hierarchy on import
scripts/run_pipeline.py       env check → data → CLIP+FAISS → graph → visualizations → XGBoost → evaluation → flow report → feedback seed
src/data/                     synthetic_catalog · feature_store (inventory, unit price, facet validator, badges) · feature_visualizer
src/models/                   covisitation_graph · multimodal_encoder (+VectorIndex) · hybrid_retriever · substitution_ranker · runtime
src/llm/qwen_vl_client.py     OpenAI-compatible VLM client + circuit breaker + rule fallback
src/evaluation/               offline_metrics (+ latency benchmark) · flow_report (5 flows × 2 examples, stage metrics)
src/api/                      service (logic) · app (Flask + Flasgger)
src/ui/streamlit_app.py       6-tab workbench
src/utils/                    logging_utils · plot_style · io_utils · artifacts (expected-file manifest)
tests/                        test_pipeline.py (33 tests) · verify_e2e_ui.py (Playwright)
run_e2e.sh · run_e2e.ps1      end-to-end automation
```

## Presentation and glossary

`presentation/OOS_Substitution_Engine_Presentation.pptx` is a 113-slide deck: high-level documentation, the detailed end-to-end flow, every model and policy, overall / flow-level / stage-level metrics, ten real-screenshot scenarios told as a story, a 19-part appendix, a table of contents, and a glossary with abbreviations.
Rebuild it with `cd presentation && python prepare_data.py && node build_deck.js`.

Short glossary (the deck has the full A–Z list):

| Term | Meaning |
|---|---|
| **OOS** | out of stock: the shopper's chosen SKU is unavailable at their fulfilment node |
| **SKU** | stock-keeping unit: one sellable variant (brand, size, pack) |
| **Substitution** | offering an in-stock equivalent so the purchase can still complete |
| **Cart recovery** | the shopper accepts a substitute and completes the purchase |
| **Cold-start SKU** | a new item with no history (`N = 0`) |
| **Fulfilment node** | the store or warehouse that fills the order; stock is evaluated per node |
| **Safety stock** | minimum units required at the node (2 here) before an item may be offered |
| **Hard facet** | a non-negotiable attribute (size, wattage, dietary tag, capacity) a substitute must satisfy |
| **Leaf category** | the lowest-level product category (for example trail running shoes) |
| **Co-visitation graph** | directed graph of "shoppers who could not buy X chose Y", time-decayed |
| **PPMI** | positive pointwise mutual information: association strength with popularity removed |
| **CLIP** | model that embeds images and text in one vector space |
| **FAISS** | library for fast nearest-neighbour search over vectors |
| **α, τ** | weight on behaviour vs content, and the evidence level at which it is 0.5 |
| **VLM** | vision-language model (Qwen3-VL here) |
