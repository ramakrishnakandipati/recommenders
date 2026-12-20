TOC = """## Contents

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
"""

ONEPAGE = """## How it works in one page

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
"""

ARCH = """## Architecture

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
"""
