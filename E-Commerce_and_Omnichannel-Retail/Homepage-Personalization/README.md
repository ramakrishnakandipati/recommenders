# Omnichannel Homepage Personalization (GPU)

A multi-stage homepage / feed discovery system for e-commerce and omnichannel retail. It fuses **long-term user affinity** with **real-time session intent** and optimizes CTR, conversion, return-adjusted margin and 7-day retention. It enforces omnichannel business rules: online stock, BOPIS store availability, geo-fencing, cross-carousel deduplication and filter-bubble control.

Stack: PyTorch (CUDA, AMP) · FAISS / GPU top-k retrieval · Flask + Flasgger (Swagger) · Streamlit · Playwright.

> **Data is synthetic.** Labels come from a latent preference model (see `src/data/synthetic_generator.py`). Every number below is measured on that data and says nothing about production performance.

## Contents

1. [Quickstart](#quickstart)
2. [Architecture](#architecture): system context, pipeline at a glance, request lifecycle, training pipeline
3. [Stages in detail](#stages-in-detail): data, Two-Tower, index, rules, MMoE, scoring and assembly
4. [API](#api-srcapiapppy-swagger-at-apidocs)
5. [Metrics and results](#metrics-and-results-synthetic-data-rtx-3090)
6. [Model comparison](#model-comparison)
7. [End-to-end flows](#end-to-end-flows-srcflowspy-streamlit-tab-2)
8. [Presentation](#presentation), [Artifacts](#artifacts-in-outputs), [Repository layout](#repository-layout), [Streamlit workbench](#streamlit-workbench)

## Quickstart

```bash
make setup      # pip install -r requirements.txt && playwright install chromium
make pipeline   # data -> train -> index -> evaluate -> plots   (~3 min on an RTX 3090)
make api        # Flask on :5055, Swagger UI at http://127.0.0.1:5055/apidocs/
make ui         # Streamlit on :8511
make flows      # run the 4 end-to-end flows (2 examples each) -> outputs/metrics/flow_results.json
python scripts/model_comparison.py   # baselines vs models -> outputs/metrics/model_comparison.json
make test       # pytest tests/ -v   (39 tests, tiny model trained in a temp dir)
make verify     # launches API + UI, live requests, latency check, Playwright screenshots
```

Individual stages: `python scripts/run_pipeline.py --stage data --stage train --stage index --stage eval --stage flows --stage viz`.
All settings (dimensions, loss weights, business weights, carousel templates, paths) are in `configs/config.yaml`.

## Architecture

### 1. System context

Everything runs in one Python process on one GPU. The same `Engine` object (`src/engine.py`) is used by the Flask API, the Streamlit workbench, the offline evaluation and the flow runner, so every surface reports the same behaviour.

```mermaid
flowchart TB
    subgraph Clients
      ST[Streamlit workbench<br/>5 tabs, port 8511]
      CU[curl / Swagger UI<br/>port 5055 /apidocs]
      PW[Playwright<br/>verify_e2e.py]
    end
    subgraph Serving
      API[Flask + Flasgger API<br/>src/api/app.py]
      ENG[Engine<br/>src/engine.py]
    end
    subgraph GPU_models[Models and index on GPU]
      TT[Two-Tower<br/>user tower + item tower]
      IDX[ItemIndex<br/>faiss-gpu or torch-cuda]
      MM[MMoE ranker]
      RR[Rules + business score<br/>MMR + Thompson]
    end
    subgraph Storage[outputs folder]
      MOD[models]
      MET[metrics]
      PLT[plots and screenshots]
      LOG[logs and telemetry]
    end
    ST --> ENG
    CU --> API --> ENG
    PW --> API
    PW --> ST
    ENG --> TT --> IDX --> RR
    ENG --> MM --> RR
    MOD --> ENG
    API --> LOG
    ENG --> MET
```

| Layer | Component | File | Responsibility |
|---|---|---|---|
| Data | Synthetic generator, FeatureStore, DataLoaders | `src/data/` | 10k users, 5k SKUs, 25 stores, 150k funnel events; GPU-resident feature tensors; per-item LogQ |
| Models | Two-Tower, MMoE | `src/models/` | Learned retrieval and multi-task ranking |
| Retrieval | `ItemIndex` | `src/retrieval/faiss_index.py` | GPU top-k over item embeddings; saves a CPU FAISS index |
| Ranking | Rules, score, MMR, Thompson, carousels | `src/ranking/` | Everything after the models: eligibility, objective, diversity, exploration, assembly |
| Inference | `Engine` | `src/engine.py` | Wires the stages together; optional `trace=True` returns per-stage metrics |
| Evaluation | Metrics and plots | `src/evaluation/` | Offline metrics (JSON/CSV) and 300 DPI figures |
| Serving | Flask API | `src/api/app.py` | REST + Swagger, live session store, JSONL telemetry |
| UI | Streamlit | `ui/streamlit_app.py` | Simulator, flows, explainability, cold-start lab, gallery |

### 2. The pipeline at a glance

A request narrows 5,000 catalog items to 40 displayed items in five steps. The numbers are typical values measured in the flows below (one request, online fulfilment).

```mermaid
flowchart LR
    REQ[Request<br/>user, session, store,<br/>context, objective] --> S1
    S1["1 Encode user<br/>128-d vector"] --> S2
    S2["2 Retrieve<br/>5,000 to about 500"] --> S3
    S3["3 Hard rules<br/>about 500 to about 460"] --> S4
    S4["4 MMoE scoring<br/>5 probabilities each"] --> S5
    S5["5 Score, MMR, Thompson<br/>460 to 40 items"] --> OUT[4 carousels<br/>x 10 items]
```

| Step | Input | Output | Why it exists |
|---|---|---|---|
| 1. Encode user | long-term affinity, context, last K=10 session items | L2-normalised 128-d vector `u` | Fuse stable taste with live intent in one representation |
| 2. Retrieve | `u`, item embeddings | Top-500 plus a 60-item cold-start probe plus session items (about 500 unique) | Cheap recall over the whole catalog, including SKUs with no interactions |
| 3. Hard rules | candidates, store, BOPIS flag, purchase history | eligible candidates | Never show what cannot be fulfilled or was just bought |
| 4. MMoE scoring | `[u, v, cos, 11 cross features]` | pCTR, pATC, pCVR, pReturn, pRetention | One batched forward pass gives every business signal |
| 5. Re-rank and assemble | probabilities, margins, item embeddings | 4 carousels, no duplicates | Optimise margin, keep variety, explore new arrivals |

### 3. Request lifecycle (what happens on one call)

```mermaid
sequenceDiagram
    participant UI as Streamlit / client
    participant API as Flask API
    participant E as Engine (GPU)
    UI->>API: POST /session/event (click item 42)
    API-->>UI: live session [.., 42]
    UI->>API: POST /homepage/recommend (preset, store, objective)
    API->>E: recommend(user, session, store, bopis, objective)
    E->>E: 1 user tower (GRU + attention)
    E->>E: 2 ANN top-500 + cold probe
    E->>E: 3 rules (inventory, geo, BOPIS, purchases)
    E->>E: 4 MMoE forward on all eligible items
    E->>E: 5 business score, Thompson, MMR (CUDA graph), dedup
    E-->>API: carousels, funnel, probabilities, stage latencies, gates
    API-->>UI: JSON (+ telemetry line in outputs/logs)
```

### 4. Training and artifact pipeline (`make pipeline`)

```mermaid
flowchart LR
    D[data<br/>synthetic generator] --> TR[train<br/>Two-Tower, then MMoE]
    TR --> IX[index<br/>embed catalog, build ItemIndex]
    IX --> EV[eval<br/>recall, AUC, NDCG,<br/>latency, MMR sweep]
    EV --> FL[flows<br/>4 flows x 2 examples]
    FL --> VZ[viz<br/>plots and feature visuals]
    TR --> M1[(two_tower_best.pt<br/>mmoe_best.pt)]
    IX --> M2[(catalog_gpu.index<br/>item_embeddings.npy)]
    EV --> M3[(offline_eval_summary.json<br/>task_metrics.csv ...)]
    FL --> M4[(flow_results.json)]
```

---

## Stages in detail

Each stage below has a flow diagram, a step-by-step explanation, the settings that control it and the metrics that judge it.

### Stage 0: data and features (`src/data/`)

```mermaid
flowchart LR
    G[Generator] --> U[Users<br/>segment, affinities,<br/>price tier, store]
    G --> I[Items<br/>category, brand, price,<br/>margin, return risk, stock]
    G --> E[Events<br/>impression, click, cart,<br/>purchase, return, repeat7d]
    U --> SP[Time-ordered<br/>train / val / test]
    I --> SP
    E --> SP
    SP --> FS[FeatureStore on GPU<br/>plus per-item LogQ]
```

1. **Users** belong to four segments (power shopper, bargain hunter, omnichannel BOPIS, new cold-start) and have long-term category and brand affinities, a price tier, an online-vs-store ratio, a preferred store and a return tendency.
2. **Items** have category, brand, price, discount, margin, return risk, a 64-d multimodal embedding, warehouse stock, per-store stock and shipping regions. 15% are **new arrivals** that appear in no training event.
3. **Events** follow a funnel (impression, click, add-to-cart, purchase, return, 7-day repeat visit). Labels are drawn from a latent preference model, and sessions include explicit intent shifts.
4. The split is time-ordered; cold-start SKUs appear only in validation and test.

### Stage 1: Two-Tower retrieval (`src/models/two_tower.py`)

```mermaid
flowchart LR
    LT[Long-term affinity<br/>category + brand] --> UF
    CX[Context<br/>device, time, channel, store] --> UF
    SE[Last 10 session items<br/>content features] --> GRU[GRU] --> ATT[Multi-head<br/>self-attention] --> UF
    UF[Fuse + MLP] --> UN[L2 normalise<br/>u, 128-d]
    IC[Category, sub-category, brand<br/>embeddings] --> IF
    IP[Price, discount, margin,<br/>return risk] --> IF
    IM[Frozen multimodal<br/>64-d] --> IF
    IF[Fuse + MLP] --> VN[L2 normalise<br/>v, 128-d]
    UN --> DOT[Inner product<br/>cosine similarity]
    VN --> DOT
```

**Steps**
1. The *user tower* fuses long-term affinity and context with a GRU + multi-head self-attention encoding of the last K=10 session items. Session items are encoded from **content** features, so even new SKUs work as session context.
2. The *item tower* uses only content (no item-ID embedding), so a SKU with zero interactions is retrievable on day one.
3. Both outputs are L2-normalised, so the inner product equals cosine similarity.
4. **Training loss (LogQ-corrected in-batch InfoNCE):** `logits_ij = (u_i · v_j) / τ − log Q(j)`, `L = CE(logits, diag)`. `Q(j)` is the smoothed click frequency of item `j`; subtracting it stops popular items from dominating the in-batch negatives. Duplicate positives in a batch are masked. AMP (`autocast` + `GradScaler`) is used on CUDA.
5. Early stopping on validation Recall@50 (patience 4). Best checkpoint: epoch 11 of 15 run, Recall@50 0.366.

**Key settings:** `emb_dim 128`, `hidden_dim 256`, `n_heads 4`, `temperature 0.07`, `batch 512`, `lr 0.002`.

**Judged by:** Recall@K and cold-start Recall@K on the test split (see Results).

### Stage 1b: retrieval index (`src/retrieval/faiss_index.py`)

```mermaid
flowchart TB
    Q[query vector u] --> B{backend}
    B -->|faiss-gpu available| F[GPU flat inner-product index]
    B -->|CUDA but no GPU FAISS| T[torch-cuda<br/>matmul + topk]
    B -->|no CUDA| C[faiss-cpu IndexFlatIP]
    F --> R[top-500 ids + scores]
    T --> R
    C --> R
    R --> CP[add 60-item cold-start probe<br/>and session items]
    CP --> CAND[about 500 unique candidates]
```

| Backend | When |
|---|---|
| `faiss-gpu` (`StandardGpuResources`, `index_cpu_to_all_gpus`) | faiss-gpu build available (Linux) |
| `torch-cuda` exact inner-product top-k | CUDA available but FAISS has no GPU support |
| `faiss-cpu` | no CUDA |

A CPU `IndexFlatIP` is always persisted to `outputs/models/catalog_gpu.index`. **On the machine used for the recorded results (Windows), `faiss-gpu` is not installable, so retrieval ran on the `torch-cuda` backend.** It is an exact GPU matmul + top-k, the same search a flat GPU FAISS index performs. `/health` reports the backend in use.

The **cold-start probe** additionally scores all new arrivals against `u` and adds the top 60, so new SKUs reach the ranker even when the ANN list is dominated by warm items.

### Stage 2: omnichannel hard rules (`src/ranking/business_rules.py`)

```mermaid
flowchart LR
    CAND[about 500 candidates] --> INV{Inventory<br/>online in stock AND ships to region<br/>OR local store stock}
    INV -->|BOPIS-only| STO[require store stock]
    INV --> GEO[geo-fence check]
    STO --> GEO
    GEO --> PUR{Durable item bought<br/>in last 30 days?}
    PUR -->|yes| DROP[suppress]
    PUR -->|no| OK[eligible candidates]
```

**Steps**
1. **Inventory:** eligible if (in stock online **and** ships to the store's region) **or** in stock at the local store.
2. **BOPIS-only mode:** eligibility requires stock at the shopper's store.
3. **Geo-fence:** `ship_ok[item, region]` removes items that cannot ship to the region.
4. **Recent purchase suppression:** durable items (appliances, furniture, ...) bought within 30 days are removed, including purchases made in the live session.
5. Each rule reports how many items it dropped; the funnel counts are returned with every response.

**Judged by:** pass rate (eligible / retrieved) and per-rule drops. Online fulfilment passes 89-94%; BOPIS-only passes 31-36%.

### Stage 3: MMoE multi-task ranker (`src/models/mmoe.py`)

```mermaid
flowchart TB
    X["Input 268-d<br/>u, v, cosine, 11 cross features"] --> E1[Expert 1]
    X --> E2[Expert 2]
    X --> E3[... 6 experts<br/>Linear, LayerNorm, SiLU, Dropout]
    X --> G1[Gate pCTR]
    X --> G2[Gate pATC]
    X --> G3[Gate pCVR]
    X --> G4[Gate pReturn]
    X --> G5[Gate pRetention]
    E1 --> MIX[Gate-weighted sum per task]
    E2 --> MIX
    E3 --> MIX
    G1 --> MIX
    G2 --> MIX
    G3 --> MIX
    G4 --> MIX
    G5 --> MIX
    MIX --> T1[tower pCTR]
    MIX --> T2[tower pATC]
    MIX --> T3[tower pCVR]
    MIX --> T4[tower pReturn]
    MIX --> T5[tower pRetention]
```

**Steps**
1. For each eligible candidate, build `[u, v, cos(u,v), cross features]`. The 11 cross features include session/category match, long-term affinity, price-tier fit and store stock.
2. Six shared experts transform the input. Each task has its own softmax **gate** that chooses how much to trust each expert, so tasks share what they have in common but can specialise.
3. Each task tower outputs one probability. All candidates are scored in **one batched GPU forward pass**.
4. **Labels:** `pCTR`, `pATC`, `pCVR` and `pRetention` are trained on all impressions as joint labels (ESMM-style) to avoid sample-selection bias. `pReturn` is conditional on purchase, so it uses a masked BCE on purchased rows only.
5. The gate weights are returned for explainability (Streamlit tab 3).

**Key settings:** 6 experts × 128, tower 64, dropout 0.3, `lr 0.0005`, weight decay 0.01, batch 2048, task weights `[1, 1, 1, 0.7, 0.7]`, best validation mean AUC 0.744 at epoch 6.

**Judged by:** AUC, GAUC and log-loss per task.

### Stage 4: business score, exploration, MMR and assembly (`src/ranking/reranker.py`)

```mermaid
flowchart LR
    P[5 probabilities<br/>+ margin, price] --> SC[Business score]
    SC --> TS[Thompson bonus<br/>new arrivals only]
    TS --> C1[Carousel 1<br/>Continue]
    C1 -->|mark taken| C2[Carousel 2<br/>Top Picks, MMR]
    C2 -->|mark taken| C3[Carousel 3<br/>BOPIS, store stock only]
    C3 -->|mark taken| C4[Carousel 4<br/>New Arrivals and Trending]
    C4 --> PG[40 unique items]
```

**Steps**
1. **Business score:** `Score = w_ctr·pCTR^α + w_cvr·pCVR^β·Margin + w_ret·pRetention − w_rtn·pReturn·ReturnCost·pCVR`. Margin and ReturnCost scale with price relative to a reference price (capped at 6×). Defaults: `w_ctr 1.0, w_cvr 3.0, w_ret 0.3, w_rtn 1.5, α = β = 1`.
2. **Thompson Sampling** for new arrivals: `θ ~ Beta(1 + k·p̂, 1 + k·(1 − p̂))` with `k = 4 + 196·(1 − exploration)`. A wider posterior (low `k`) lets uncertain new items sometimes outrank proven ones.
3. **MMR** picks items one at a time: `argmax_i λ·rel(i) − (1 − λ)·max_{j ∈ S} sim(i, j)` with `λ = 0.7`. It is GPU-vectorised, and the sequential loop is captured as a **CUDA graph**; the output is identical to the eager loop (tested), and total pipeline latency fell from about 46 ms to under 20 ms across the optimisations (host syncs removed, then graph capture).
4. **Carousels** are filled in priority order (Continue Where You Left Off, Top Picks For You, Available Today at Your Store, New Arrivals and Trending). A shared `taken` mask guarantees no item appears twice on the page.

**Judged by:** Gini-Simpson diversity, expected net margin, catalog coverage, exposure Gini, new arrivals shown and duplicates (always 0).

---
## API (`src/api/app.py`, Swagger at `/apidocs/`)

| Endpoint | Purpose |
|---|---|
| `GET /health` | GPU status, model paths, index size/backend, uptime |
| `GET /api/v1/users/presets` | the 4 personas (Loyalist, Session Shifter, BOPIS Shopper, Cold-Start Visitor) |
| `POST /api/v1/session/event` | ingest click / add_to_cart / purchase into a live session |
| `POST /api/v1/homepage/recommend` | full pipeline; returns carousels, fulfillment badges, per-item MMoE probabilities, funnel counts, stage latencies, expert gates |
| `GET /api/v1/metrics` | saved offline evaluation from `outputs/metrics/` |

```bash
curl -s -X POST http://127.0.0.1:5055/api/v1/homepage/recommend \
  -H 'Content-Type: application/json' \
  -d '{"preset_id":"bopis","objective":{"mmr_lambda":0.6,"explore":0.8}}'
```
Every request is appended to `outputs/logs/flask_api_telemetry.jsonl`.

## Metrics and results (synthetic data, RTX 3090)

Test split: 4,869 clicked impressions, of which 605 target zero-interaction cold-start SKUs. Raw files are in `outputs/metrics/`.

### Metric guide

| Metric | Measures | Read it as |
|---|---|---|
| Recall@K | share of clicked items found in the top-K retrieved | higher is better; random = K/5,000 |
| Cold-start Recall@K | Recall@K only for never-seen SKUs | tests the content-based item tower |
| AUC | chance a random positive outranks a random negative | 0.5 = random, 1.0 = perfect |
| GAUC | AUC computed per user, averaged | removes between-user effects |
| NDCG@10 | rewards the relevant item appearing near the top | low when many items are plausible |
| Gini-Simpson diversity | 1 − Σ (category share)² of a slate | higher = less filter bubble |
| Expected net margin@10 | Σ pCVR · margin · price · (1 − pReturn) over a 10-item slate | model-based profit proxy |
| Catalog coverage | share of SKUs shown at least once | higher = broader exposure |
| Exposure Gini | inequality of how often items are shown | 0 = even, 1 = one item |
| Pass rate | eligible / retrieved after the hard rules | how strict the rules were |
| p50 / p95 / p99 | latency percentiles | tail latency matters for a page load |

### Overall results

| Retrieval (ANN vs. 5,000 SKUs) | @50 | @200 | @500 |
|---|---|---|---|
| Recall | 0.368 | 0.563 | 0.801 |
| Warm-item recall | 0.409 | 0.598 | 0.816 |
| Cold-start Recall | 0.076 | 0.319 | 0.696 |
| Random baseline | 0.010 | 0.040 | 0.100 |

| Task | AUC | GAUC | Log-loss | Base rate |
|---|---|---|---|---|
| pCTR | 0.837 | 0.837 | 0.458 | 32.5% |
| pATC | 0.820 | 0.814 | 0.344 | 15.9% |
| pCVR | 0.799 | 0.783 | 0.232 | 7.9% |
| pReturn (purchased rows only, n=1,184) | 0.617 | n/a | 0.441 | 16.9% |
| pRetention | 0.651 | 0.635 | 0.658 | 48.3% |

- **NDCG@10** (retrieval + MMoE, one clicked item among 500 candidates): 0.013 ranking by pCTR, 0.005 ranking by the business score. They are low because many items are plausible for each user; the business score deliberately trades click likelihood for margin.
- **Homepage (300 users):** catalog coverage 52%, exposure Gini 0.75, Top-Picks diversity 0.18, expected net margin@10 $189 per slate.
- **Training:** Two-Tower best Recall@50 0.366 (epoch 11, 15 epochs run, early stopping); MMoE best mean validation AUC 0.744 (epoch 6).
- **Session sensitivity:** with a 4-click then 6-click category shift, the new category's share of the retrieved top-30 rose from about 4% to about 55% (97.5% of 200 sampled users shifted; `session_drift.json`).
- **Cold-start alignment:** 100% of cold-start SKUs have a same-category majority among their 10 nearest warm neighbours. This is expected because the item tower is content-based, so it is an alignment check, not a held-out accuracy claim.

### Latency per stage (500 requests, warm GPU)

| Stage | p50 ms | p95 / p99 ms |
|---|---|---|
| User encoding | 3.1 | 4.7 / 5.5 |
| Retrieval | 0.6 | 1.0 / 1.3 |
| Business rules | 1.1 | 1.7 / 2.1 |
| MMoE scoring | 3.9 | 5.7 / 6.5 |
| Re-rank + assembly | 8.2 | 10.4 / 11.4 |
| Response build | 0.5 | 0.8 / 1.0 |
| **Total** | **17.8** | **23.6 / 25.8** |

All 500 requests were under the 50 ms budget. Timings vary with GPU load: the latest `make verify` run measured 9.5 / 13.2 / 16.1 ms (p50 / p95 / p99) for the pipeline and a 12.8 ms p50 HTTP round trip.

![latency](outputs/plots/inference_latency_breakdown.png)

---

## Model comparison

`python scripts/model_comparison.py` evaluates each learned model against simple baselines on the **same test split**, and writes `outputs/metrics/model_comparison.json` and `outputs/plots/model_comparison.png`.

![model comparison](outputs/plots/model_comparison.png)

### A. Retrieval: which retriever finds the clicked item?

| Retriever | Uses | Recall@50 | Recall@200 | Recall@500 | Cold-start Recall@500 |
|---|---|---|---|---|---|
| Popularity (train clicks) | global click counts | 0.266 | 0.406 | 0.513 | 0.000 |
| Long-term affinity × popularity | user category/brand affinity | 0.360 | 0.519 | 0.651 | 0.000 |
| Two-Tower, no session input | affinity + context + content | 0.319 | 0.468 | 0.652 | 0.489 |
| **Two-Tower (full)** | affinity + context + session + content | **0.368** | **0.563** | **0.801** | **0.696** |

**What this shows**
- *Popularity and affinity × popularity cannot retrieve cold-start items at all* (0.000), because they rely on interaction counts. Only the content-based towers can.
- *The affinity baseline is strong at shallow depth* (0.360 vs 0.368 at K=50), because it uses the same affinity features that generate the synthetic labels. The Two-Tower's advantage grows with depth: +15 points at K=500.
- *The session encoder matters:* removing session input costs about 5 points of Recall@50 and 15 points of Recall@500, and cuts cold-start Recall@500 from 0.696 to 0.489.

### B. Ranking: MMoE vs logistic regression (AUC on the same inputs)

| Task | Logistic regression | MMoE | Gain |
|---|---|---|---|
| pCTR | 0.816 | 0.837 | +0.021 |
| pATC | 0.797 | 0.820 | +0.023 |
| pCVR | 0.776 | 0.799 | +0.023 |
| pReturn | 0.599 | 0.617 | +0.018 |
| pRetention | 0.649 | 0.651 | +0.002 |

**What this shows:** the multi-task MMoE adds about 2 AUC points over a per-task logistic regression on the click funnel. There is no real gain for `pRetention`, which depends on weak signals in the generator; `pReturn` improves but stays the weakest head.

### C. Objective: what the business score and MMR change (Top Picks, 150 requests)

| Objective | Diversity (Gini-Simpson) | Net margin@10 | Unique items |
|---|---|---|---|
| pCTR only, no MMR | 0.118 | $92 | 775 |
| Business score, no MMR | 0.141 | $192 | 746 |
| **Business score + MMR (default, λ=0.7)** | **0.199** | **$188** | 734 |

**What this shows:** ranking by the business score roughly **doubles expected margin** ($92 to $192) using the same predictions. MMR then lifts diversity by about 40% (0.141 to 0.199) for about a 2% margin cost.

### D. MMR λ trade-off (`outputs/metrics/mmr_sweep.csv`)

| λ | Diversity | Net margin@10 | Unique items |
|---|---|---|---|
| 1.0 | 0.141 | $192 | 746 |
| 0.8 | 0.166 | $191 | 736 |
| **0.7 (default)** | **0.199** | **$188** | 734 |
| 0.6 | 0.236 | $186 | 737 |
| 0.5 | 0.313 | $178 | 723 |
| 0.4 | 0.576 | $142 | 615 |
| 0.3 | 0.819 | $82 | 390 |

Between λ=1.0 and 0.6 diversity rises about 68% for a 3% margin cost, so the curve is flat there. Below 0.5 margin drops sharply, so 0.7 sits on the flat part. The sweep drives the Pareto plot:

![mmr](outputs/plots/mmr_diversity_vs_margin_tradeoff.png)

### E. Which model does what (summary)

| Component | Learned? | Compared against | Headline |
|---|---|---|---|
| Two-Tower retrieval | yes | popularity, affinity × popularity, no-session variant | Recall@500 0.80 vs 0.65; only retriever with cold-start recall |
| Hard rules | no | n/a | 100% of BOPIS-only items are in store stock (tested) |
| MMoE ranker | yes | logistic regression | +2 AUC points on click funnel |
| Business score | no (formula) | pCTR-only ranking | about 2× expected margin |
| MMR | no (algorithm) | no re-ranking | +40% diversity for about 2% margin |
| Thompson Sampling | no (sampling) | n/a | 9-16 new arrivals shown per page |

### Known behaviour worth knowing
- **Strong loyalists resist session shifts in *Top Picks*.** For the Loyalist persona, 6 clicks in a new category moved 22% of the *whole page* (mostly the Continue carousel, 0% → 90%) but left Top Picks at 0%, because the MMoE relies heavily on the long-term-affinity feature. This follows the synthetic generator's logic. Weighting session signals more heavily is a modelling choice that was not tuned here.
- `pReturn` is the weakest head (AUC 0.62); its training set is small (about 1.4k purchases with returns).
- NDCG@10 is low in absolute terms.
- Absolute numbers depend on the synthetic data design; do not compare them across datasets.

---

## End-to-end flows (`src/flows.py`, Streamlit tab 2)

Four flows, each with **two examples** (different users, stores or scripted sessions). Every request runs with `trace=True`, so each stage reports its own metrics. Results are seeded (`seed 42`), so they reproduce exactly, and are saved in `outputs/metrics/flow_results.json`. The Streamlit tab shows the overall offline metrics, flow-level aggregates, a comparison table and a stage-by-stage breakdown with step-to-step deltas.

```mermaid
flowchart TB
    F1[Flow 1<br/>Long-term loyalist] --> R[run_flows in src/flows.py<br/>seeded, trace=True]
    F2[Flow 2<br/>Session shift] --> R
    F3[Flow 3<br/>Omnichannel BOPIS] --> R
    F4[Flow 4<br/>Cold-start visitor] --> R
    R --> ST[Per step: 4 stage blocks<br/>retrieval, rules, MMoE, re-rank<br/>+ stage latencies]
    ST --> AG[Per flow: aggregates]
    AG --> J[flow_results.json]
    J --> UI[Streamlit tab 2]
    J --> PL[end_to_end_flow_metrics.png]
```

| Flow | Example 1 | Example 2 | What it demonstrates |
|---|---|---|---|
| 1. Long-term loyalist | user #3174, Grocery fan, store 13 | user #8407, Pet Supplies fan, store 12 | Stable taste: high pCTR, concentrated Top Picks, MMR keeps variety |
| 2. Real-time session shift | user #9645, Apparel → Electronics, store 15 | user #5195, Appliances → Electronics, store 10 | 4 clicks in the favourite category, then 6 clicks in a new one |
| 3. Omnichannel BOPIS | user #65 at store 10 | user #9385 at store 15 | Online + store fulfilment vs BOPIS-only on the same session |
| 4. Cold-start visitor | anonymous #1 → 4 Toys clicks, store 4 | anonymous #4 → 4 Sports clicks, store 13 | No history: context + content, warming up as clicks arrive |

### How to read one flow step

Each step is one `Engine.recommend(..., trace=True)` call, and reports four stage blocks:

| Stage block | Question it answers | Metrics |
|---|---|---|
| ① Retrieval | Who is this user to the model, and which items are close? | unique candidates, top-10 mean cosine, ANN category mix |
| ② Omnichannel rules | How many candidates can actually be fulfilled? | pass rate, dropped by inventory / geo-fence / recent-purchase |
| ③ MMoE | How likely is each outcome for the eligible set? | mean predicted probability per task, business-score mean and max |
| ④ Re-rank and assembly | What does the page look like? | page and per-carousel diversity, new arrivals, store-pickup share, mean pCTR, expected net margin, duplicates |
| Overall | How fast, and how does it compare with offline results? | stage latencies; offline test metrics at the top of the tab |

### Flow 1: long-term loyalist

```mermaid
flowchart LR
    A[Load homepage with<br/>history + recent session] --> B[Retrieval concentrates on<br/>favourite category]
    B --> C[Rules remove 7-11%]
    C --> D[MMoE: high pCTR,<br/>high pRetention]
    D --> E[MMR still mixes<br/>categories on the page]
```

1. The user's history and last session items go into the user tower.
2. ANN returns candidates concentrated in the favourite category (Grocery 81%, Pet Supplies 67% of the ANN list).
3. Rules keep 93% and 89% of candidates.
4. MMoE assigns mean pCTR 0.44-0.45 and pRetention 0.57.
5. The re-ranker spreads the page (diversity 0.32 and 0.35) and shows 11-13 new arrivals.

### Flow 2: real-time session shift

```mermaid
flowchart LR
    A[Step 1: 4 clicks in<br/>favourite category] --> B[Page matches taste:<br/>diversity 0.00]
    B --> C[Step 2: 6 clicks in<br/>Electronics]
    C --> D[Session encoder moves u<br/>toward Electronics]
    D --> E[Continue carousel 100% / 90%<br/>Electronics, diversity rises]
```

1. Step 1 shows the page for the favourite category (Apparel 85% or Appliances 91% of the ANN list; page diversity 0.00).
2. After 6 Electronics clicks the session encoder moves `u`, and the new category enters the page: 35% / 22% of all items and 100% / 90% of the Continue carousel.
3. Retrieval confidence (top-10 cosine) drops (0.18 → 0.10 and 0.10 → −0.005) because the new intent conflicts with long-term taste, and mean pCTR over candidates falls (0.70 → 0.40 and 0.75 → 0.42).
4. Diversity rises (0.00 → 0.49 and 0.00 → 0.35). In example 2 the ANN top category stays Appliances (73%), so its page share is lower.

### Flow 3: omnichannel BOPIS

```mermaid
flowchart LR
    A[Step 1: online + store<br/>fulfilment] --> B[Rules keep 91-94%]
    B --> C[Step 2: BOPIS only<br/>pick up today]
    C --> D[Rules keep 31-36%<br/>344 / 324 dropped by inventory]
    D --> E[Every displayed item<br/>is in store stock]
```

1. Step 1 serves the user with online and store fulfilment (470 and 458 eligible).
2. Step 2 turns on BOPIS-only. Retrieval and MMoE are nearly unchanged (pCTR 0.68 → 0.69) because the filter, not the model, reshapes the page.
3. Eligible candidates fall to 157 and 179; 344 and 324 are dropped by the inventory rule, 0 by geo-fence or recent-purchase rules.
4. Expected page margin falls from $656 to $538 and from $363 to $273 (-18% and -25%), the cost of a smaller pool.

### Flow 4: cold-start visitor

```mermaid
flowchart LR
    A[Step 1: first visit<br/>no history, no session] --> B[Broad page:<br/>negative top-10 cosine]
    B --> C[Step 2: 4 clicks<br/>in one category]
    C --> D[Cosine turns positive,<br/>ANN focuses on that category]
    D --> E[Diversity falls, new arrivals<br/>still shown via Thompson]
```

1. The first request has only context and content: top-10 cosine is negative (−0.15 and −0.13), so the page is broad (diversity 0.56 and 0.39) with 11 and 16 new arrivals.
2. After 4 clicks, cosine turns positive (0.14 and 0.06) and the ANN list focuses on the clicked category (Toys 78%, Sports 79%).
3. Diversity falls to 0.22 and 0.19, while 12 and 9 new arrivals are still shown.

### Flow-level results (seeded run, one request per step)

| Flow | Mean latency | Rule pass rate | Page diversity | Mean pCTR shown | New arrivals / page | Expected page margin |
|---|---|---|---|---|---|---|
| 1. Loyalist | 18.7 ms | 91% | 0.33 | 0.51 | 12.0 | $270 |
| 2. Session shift | 21.4 ms | 92% | 0.21 | 0.68 | 10.3 | $797 |
| 3. BOPIS | 22.0 ms | 63% | 0.14 | 0.64 | 10.3 | $458 |
| 4. Cold-start | 17.8 ms | 92% | 0.34 | 0.59 | 12.0 | $301 |

Duplicates across carousels are 0 in every flow. Latency here includes first-step overhead, so it is higher than the steady-state benchmark.

![flow metrics](outputs/plots/end_to_end_flow_metrics.png)

### Stage-level results (14 steps)

| Step | Scenario | Retrieved | After inventory | Eligible | Pass | Top-10 cos | Top ANN category | Diversity | New | Margin |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 E1 | Loyalist, Grocery | 501 | 473 | 467 | 93% | 0.058 | Grocery 81% | 0.32 | 11 | $37 |
| F1 E2 | Loyalist, Pet Supplies | 502 | 482 | 445 | 89% | 0.071 | Pet Supplies 67% | 0.35 | 13 | $503 |
| F2 E1 S1 | Apparel favourite | 500 | 480 | 469 | 94% | 0.181 | Apparel 85% | 0.00 | 10 | $289 |
| F2 E1 S2 | After 6 Electronics clicks | 500 | 476 | 470 | 94% | 0.099 | Electronics 50% | 0.49 | 9 | $164 |
| F2 E2 S1 | Appliances favourite | 500 | 476 | 458 | 92% | 0.102 | Appliances 91% | 0.00 | 11 | $1,746 |
| F2 E2 S2 | After 6 Electronics clicks | 500 | 471 | 454 | 91% | −0.005 | Appliances 73% | 0.35 | 11 | $988 |
| F3 E1 S1 | Online + store | 501 | 483 | 470 | 94% | 0.146 | Pet Supplies 91% | 0.00 | 9 | $656 |
| F3 E1 S2 | BOPIS only | 501 | 157 | 157 | 31% | 0.146 | Pet Supplies 91% | 0.00 | 10 | $538 |
| F3 E2 S1 | Online + store | 503 | 471 | 458 | 91% | 0.044 | Books 52% | 0.29 | 11 | $363 |
| F3 E2 S2 | BOPIS only | 503 | 179 | 179 | 36% | 0.044 | Books 52% | 0.29 | 11 | $273 |
| F4 E1 S1 | First visit | 500 | 477 | 457 | 91% | −0.153 | Appliances 55% | 0.56 | 11 | $234 |
| F4 E1 S2 | After 4 Toys clicks | 500 | 476 | 448 | 90% | 0.136 | Toys 78% | 0.22 | 12 | $69 |
| F4 E2 S1 | First visit | 500 | 473 | 465 | 93% | −0.133 | Electronics 62% | 0.39 | 16 | $771 |
| F4 E2 S2 | After 4 Sports clicks | 500 | 471 | 464 | 93% | 0.056 | Sports 79% | 0.19 | 9 | $130 |

Eligible = after inventory, geo-fence and recent-purchase rules. Expected page margin is a model-based proxy and varies with the prices of the categories shown. The MMoE per-step mean probabilities are in `flow_results.json` and in the Streamlit stage panels.

### Model metrics compared across flows

Mean of each metric over a flow's steps (from `flow_results.json`):

| Model / component | Metric | Flow 1 | Flow 2 | Flow 3 | Flow 4 |
|---|---|---|---|---|---|
| Two-Tower | top-10 cosine | 0.064 | 0.094 | 0.095 | −0.023 |
| Rules | pass rate | 91% | 92% | 63% | 92% |
| MMoE | mean pCTR | 0.44 | 0.57 | 0.51 | 0.40 |
| MMoE | mean pRetention | 0.57 | 0.58 | 0.55 | 0.46 |
| Re-ranker | page diversity | 0.33 | 0.21 | 0.14 | 0.34 |
| Re-ranker | new arrivals / page | 12.0 | 10.3 | 10.3 | 12.0 |

Reading across flows:
- **Two-Tower confidence** is highest when the session and long-term taste agree and lowest for cold-start visitors on their first request.
- **Rules** only matter strongly for BOPIS-only (pass rate 63% averaged over both steps).
- **MMoE** assigns the highest pCTR when the session matches taste (Flow 2 step 1) and the lowest for anonymous visitors.
- **The re-ranker** keeps new arrivals visible (9-16 per page) in every flow, and diversity is lowest when the shopper's taste is concentrated (Flow 3 example 1, Flow 2 step 1).

### Reading the flows honestly
- In Flow 2 the shift is strongest in the Continue carousel. In example 2 the ANN top category stays Appliances even after the Electronics clicks, so the page-level share (22%) is lower than in example 1 (35%).
- In Flow 3 example 1 the page is a single category (Pet Supplies, diversity 0.00) in *both* steps, so the low diversity comes from the user's concentrated taste, not from the BOPIS rule. BOPIS-only mainly shrinks the candidate pool (501 → 157).
- In Flow 4 the first visit is the most diverse page, and diversity falls after 4 clicks in one category.
- Example margins ($37 to $1,746) differ mostly because categories sit at different price levels; compare steps within one example, not across examples.

---

## Presentation

A 65-slide PowerPoint covering the end-to-end flow, every model, comparisons, flow- and stage-level metrics, screenshot stories, an appendix and a glossary is in `presentation/Omnichannel_Homepage_Personalization.pptx`. It is generated by `presentation/build_deck.js` from `presentation/deck_data.json` (`node presentation/build_deck.js`, with `PPTX_SKILL_DIR` set to the pptx skill folder and `pptxgenjs` and `sharp` installed in `presentation/`).

---
## Artifacts in `outputs/`

| Folder | Contents |
|---|---|
| `models/` | `two_tower_best.pt`, `mmoe_best.pt`, `catalog_gpu.index`, `item_embeddings.npy`, `encoders.pkl`, `synthetic_dataset.pkl` |
| `metrics/` | `offline_eval_summary.json`, `task_metrics.csv`, `two_tower_history.csv`, `mmoe_history.csv`, `latency_benchmarks.json`, `mmr_sweep.csv`, `expert_gate_matrix.csv`, `latency_raw.csv`, `session_drift.json`, `cold_alignment.json`, `flow_results.json`, `model_comparison.json`, `e2e_verification.json` |
| `logs/` | `pipeline.log`, `training_audit.jsonl`, `eval_audit.jsonl`, `flask_api_telemetry.jsonl`, server logs |

### Plots (`outputs/plots/`, 300 DPI)
![two tower](outputs/plots/two_tower_training_curves.png)
![mmoe](outputs/plots/mmoe_multitask_loss_and_auc.png)
![roc pr](outputs/plots/mmoe_roc_pr_curves.png)
![mmr](outputs/plots/mmr_diversity_vs_margin_tradeoff.png)
![latency](outputs/plots/inference_latency_breakdown.png)
![flows](outputs/plots/end_to_end_flow_metrics.png)
![model comparison](outputs/plots/model_comparison.png)

### Feature visualizations (`outputs/feature_visualizations/`)
![umap](outputs/feature_visualizations/item_embedding_umap_categories.png)
![cold warm](outputs/feature_visualizations/cold_vs_warm_item_alignment.png)
![drift](outputs/feature_visualizations/user_session_intent_drift.png)
![gates](outputs/feature_visualizations/mmoe_expert_gate_heatmap.png)
![dist](outputs/feature_visualizations/omnichannel_feature_distributions.png)

### UI / API screenshots (`outputs/screenshots/`)
Swagger UI and the live API response:

![swagger](outputs/screenshots/swagger_ui.png)
![api](outputs/screenshots/api_recommend_response.png)

Tab 1 - Live Simulator:

![tab1](outputs/screenshots/streamlit_tab1_simulator.png)

Tab 2 - End-to-End Flows (one screenshot per flow):

![flow1](outputs/screenshots/streamlit_tab2_flow1_loyalist.png)
![flow2](outputs/screenshots/streamlit_tab2_flow2_session_shift.png)
![flow3](outputs/screenshots/streamlit_tab2_flow3_bopis.png)
![flow4](outputs/screenshots/streamlit_tab2_flow4_cold_start.png)

Tabs 3-5 - Explainability, Cold-Start Lab, Evaluation Gallery:

![tab3](outputs/screenshots/streamlit_tab3_explainability.png)
![tab4](outputs/screenshots/streamlit_tab4_coldstart_lab.png)
![tab5](outputs/screenshots/streamlit_tab5_metrics_gallery.png)

## Repository layout

```
configs/config.yaml       hyperparameters, business weights, carousel templates, paths
src/utils/                PathManager, CUDA/AMP helpers, structured logging
src/data/                 synthetic generator, FeatureStore + Datasets/DataLoaders (LogQ)
src/models/               two_tower.py, mmoe.py
src/retrieval/            faiss_index.py (GPU backends)
src/ranking/              business_rules.py, reranker.py (score, MMR graph, Thompson, carousels)
src/engine.py             end-to-end inference engine shared by API, UI and evaluation (optional stage trace)
src/flows.py              4 end-to-end flows x 2 examples with per-stage metrics
src/evaluation/           metrics.py, visualizer.py
src/api/app.py            Flask + Flasgger
ui/streamlit_app.py       5-tab workbench
scripts/                  run_pipeline.py, model_comparison.py, verify_e2e.py
presentation/             65-slide deck, builder (build_deck.js), data and story screenshots
tests/                    models, pipeline/rules/artifacts, flows, API
```

## Streamlit workbench
1. **Live Simulator:** pick a persona, store and BOPIS filter; click products to extend the live session and watch the 4 carousels adapt; tune CTR / CVR×Margin / return-penalty / MMR λ / exploration.
2. **End-to-End Flows:** overall offline metrics, pipeline diagram, 4 flows × 2 examples, stage-by-stage metrics with step deltas, and a flow comparison table.
3. **Funnel & MMoE Inspector:** candidate funnel, stage latencies, per-item task probabilities and expert-gate heatmap.
4. **Cold-Start & Filter-Bubble Lab:** pure relevance vs MMR side by side; new-arrival surfacing at 0 / selected / max exploration.
5. **Evaluation Gallery:** metrics, CSV tables and every saved plot / feature visualization.
