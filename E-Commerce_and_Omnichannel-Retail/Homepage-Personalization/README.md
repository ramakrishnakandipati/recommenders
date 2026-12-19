# Omnichannel Homepage Personalization (GPU)

A multi-stage homepage / feed discovery system for e-commerce and omnichannel retail. It fuses **long-term user affinity** with **real-time session intent** and optimizes CTR, conversion, return-adjusted margin and 7-day retention. It enforces omnichannel business rules: online stock, BOPIS store availability, geo-fencing, cross-carousel deduplication and filter-bubble control.

Stack: PyTorch (CUDA, AMP) · FAISS / GPU top-k retrieval · Flask + Flasgger (Swagger) · Streamlit · Playwright.

> **Data is synthetic.** Labels come from a latent preference model (see `src/data/synthetic_generator.py`). Every number below is measured on that data and says nothing about production performance.

## Quickstart

```bash
make setup      # pip install -r requirements.txt && playwright install chromium
make pipeline   # data -> train -> index -> evaluate -> plots   (~3 min on an RTX 3090)
make api        # Flask on :5055, Swagger UI at http://127.0.0.1:5055/apidocs/
make ui         # Streamlit on :8511
make flows      # run the 4 end-to-end flows (2 examples each) -> outputs/metrics/flow_results.json
make test       # pytest tests/ -v   (39 tests, tiny model trained in a temp dir)
make verify     # launches API + UI, live requests, latency check, Playwright screenshots
```

Individual stages: `python scripts/run_pipeline.py --stage data --stage train --stage index --stage eval --stage flows --stage viz`.
All settings (dimensions, loss weights, business weights, carousel templates, paths) are in `configs/config.yaml`.

## Architecture

```mermaid
flowchart LR
    subgraph Request
      U[user_id / persona] --> UT
      S[live session<br/>last K=10 items] --> UT
      C[context: device, time, channel,<br/>store, BOPIS flag, objective sliders]
    end
    UT["Stage 1 · User Tower<br/>long-term affinity + context<br/>GRU + Multi-Head Self-Attention"] --> ANN
    IT["Item Tower<br/>metadata + price/margin +<br/>frozen multimodal embedding"] --> ANN
    ANN["GPU ANN retrieval<br/>Top-500 + cold-start probe + session items"] --> R
    R["Hard omnichannel rules<br/>inventory · BOPIS store stock ·<br/>geo-fence · recent durable purchases"] --> M
    M["Stage 2 · MMoE<br/>6 experts, 5 gates<br/>pCTR pATC pCVR pReturn pRetention"] --> B
    B["Unified business score"] --> A
    A["Stage 3 · MMR + Thompson Sampling<br/>4 carousels, strict dedup"] --> OUT[Homepage]
    C --> R
    C --> B
```

```mermaid
sequenceDiagram
    participant UI as Streamlit / client
    participant API as Flask API
    participant E as Engine (GPU)
    UI->>API: POST /session/event (click item 42)
    API-->>UI: live session [.., 42]
    UI->>API: POST /homepage/recommend (preset, store, objective)
    API->>E: encode user+session -> ANN -> rules -> MMoE -> MMR
    E-->>API: carousels, funnel, probabilities, stage latencies
    API-->>UI: JSON (+ telemetry line in outputs/logs)
```

### Stage 1: Two-Tower retrieval (`src/models/two_tower.py`)
- **User tower:** long-term category/brand affinity and context features are fused with a GRU + multi-head self-attention encoder over the last K=10 session items, giving an L2-normalized `u ∈ R^128`. Session items are encoded from *content* features (category, brand, multimodal embedding, price), so cold-start SKUs also work as session context.
- **Item tower:** category, subcategory and brand embeddings, continuous price/discount/margin/return-risk features and a **frozen** 64-d multimodal embedding, giving an L2-normalized `v ∈ R^128`. There is no item-ID embedding, so zero-interaction SKUs are retrievable immediately.
- **Loss (LogQ-corrected in-batch InfoNCE):**

  `logits_ij = (u_i · v_j) / τ − log Q(j)`,  `L = CE(logits, diag)`

  `Q(j)` is the smoothed training-click frequency of item `j`. Duplicate positives inside a batch are masked. Training uses AMP (`torch.amp.autocast('cuda')` + `GradScaler`).

### Retrieval index (`src/retrieval/faiss_index.py`)
`ItemIndex` picks a backend automatically and `/health` reports it:

| Backend | When |
|---|---|
| `faiss-gpu` (`StandardGpuResources`, `index_cpu_to_all_gpus`) | faiss-gpu build available (Linux) |
| `torch-cuda` exact inner-product top-k | CUDA available but FAISS has no GPU support |
| `faiss-cpu` | no CUDA |

A CPU `IndexFlatIP` is always persisted to `outputs/models/catalog_gpu.index`. **On the machine used for the recorded results (Windows), `faiss-gpu` is not installable, so retrieval ran on the `torch-cuda` backend.** It is an exact GPU matmul + top-k, the same search a flat GPU FAISS index performs.

### Stage 2: MMoE ranker (`src/models/mmoe.py`)
6 shared experts (`Linear → LayerNorm → SiLU → Dropout`), 5 softmax gates and 5 task towers. Input = `[u, v, cos(u,v), 11 cross features]` (session/category match, affinity, price-tier fit, store stock, ...).
`pCTR`, `pATC`, `pCVR` and `pRetention` are trained on all impressions as **joint** labels. This ESMM-style setup avoids sample-selection bias. `pReturn` is a conditional probability, trained with a masked BCE on purchased rows only.

### Stage 3: rules, scoring, carousels (`src/ranking/`)
- **Hard rules:** (online stock **and** ships to the store's region) **or** local-store stock; BOPIS-only mode requires store stock; durable items bought in the last 30 days are suppressed, including live-session purchases.
- **Business score:**

  `Score(u,i) = w_ctr·pCTR^α + w_cvr·pCVR^β·Margin(i) + w_ret·pRetention − w_rtn·pReturn·ReturnCost(i)`

  with `Margin(i) = margin%·price/p_ref` and `ReturnCost(i) = c·price/p_ref`.
- **MMR:** `argmax_i λ·rel(i) − (1−λ)·max_{j∈S} sim(i,j)`. It is GPU-vectorized over candidates, and the sequential selection loop is captured as a **CUDA graph** (identical output to the eager loop, tested). That cut re-rank latency from about 16 ms to about 8 ms.
- **Thompson Sampling** for cold-start new arrivals: `θ ~ Beta(1+k·p̂, 1+k·(1−p̂))`, where the exploration slider lowers the pseudo-count `k`.
- **Carousels:** Continue Where You Left Off → Top Picks → BOPIS (store stock only) → New Arrivals & Trending. A shared `taken` mask guarantees no item appears twice on the page.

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

## Results (synthetic data, RTX 3090)

Test split: 4,869 clicked impressions, of which 605 target zero-interaction cold-start SKUs. Full details are in `outputs/metrics/`.

| Retrieval (ANN vs. 5,000 SKUs) | @50 | @200 | @500 |
|---|---|---|---|
| Recall | 0.368 | 0.563 | 0.801 |
| Cold-start Recall | 0.076 | 0.319 | 0.696 |
| Random baseline | 0.010 | 0.040 | 0.100 |

| Task | AUC | GAUC | Base rate |
|---|---|---|---|
| pCTR | 0.837 | 0.837 | 32.5% |
| pATC | 0.820 | 0.814 | 15.9% |
| pCVR | 0.799 | 0.783 | 7.9% |
| pReturn (purchased rows only, n=1,184) | 0.617 | n/a | 16.9% |
| pRetention | 0.651 | 0.635 | 48.3% |

- **NDCG@10** (retrieval + MMoE, single clicked item among 500 candidates): 0.013 when ranking by pCTR, 0.005 when ranking by the business score. These are low because many items are plausible for each user; they are reported as measured.
- **Homepage (300 users):** catalog coverage 52%, exposure Gini 0.75, Top-Picks category Gini-Simpson diversity 0.18, expected net margin@10 $189 per slate.
- **MMR trade-off (`mmr_sweep.csv`):** diversity rises from 0.14 (λ=1.0) to 0.58 (λ=0.4) while expected net margin falls from $192 to $142 per slate. It collapses below λ≈0.3.
- **Latency** (500 end-to-end requests, warm GPU): p50 / p95 / p99 = **17.8 / 23.6 / 25.8 ms**, all under the 50 ms budget. Timings vary with GPU load: the latest `make verify` run measured 9.5 / 13.2 / 16.1 ms for the pipeline and a 12.8 ms p50 HTTP round trip.
- **Session sensitivity:** with a 4-click then 6-click category shift, the share of the new category in the retrieved top-30 rose from about 4% to about 55% (97.5% of 200 sampled users shifted toward the new intent; `session_drift.json`).
- **Cold-start alignment:** 100% of cold-start SKUs have a same-category majority among their 10 nearest warm neighbours. This is expected because the item tower is content-based, so it is an alignment check, not a held-out accuracy claim.

### Known behaviour worth knowing
- **Strong loyalists resist session shifts in *Top Picks*.** For the Loyalist persona, 6 clicks in a new category moved 22% of the *whole page* (mostly the Continue carousel, 0% → 90%) but left Top Picks at 0%, because the MMoE relies heavily on the long-term-affinity feature. This follows the synthetic generator's logic: for a strongly loyal user, long-term taste dominates clicks. Weighting session signals more heavily is a modelling choice; it was not tuned here.
- `pReturn` is the weakest head (AUC 0.62). Its training set is small (about 1.4k purchases with returns).
- Only a small subset of the metrics depends on the synthetic data's design; do not compare absolute numbers across datasets.

## End-to-end flows (`src/flows.py`, Streamlit tab 2)

Four flows, each with **two examples** (different users, stores or scripted sessions). Every request is run with `trace=True`, so each stage reports its own metrics. The Streamlit tab shows the overall offline metrics, the flow-level aggregates, a comparison table and a stage-by-stage breakdown (with step-to-step deltas) for each example. Results are saved in `outputs/metrics/flow_results.json`.

| Flow | Example 1 | Example 2 | What it demonstrates |
|---|---|---|---|
| 1. Long-term loyalist | user #3174, Grocery fan | user #8407, Pet Supplies fan | Stable taste: high pCTR, concentrated Top Picks, MMR keeps variety |
| 2. Real-time session shift | user #9645, Apparel → Electronics | user #5195, Appliances → Electronics | 4 clicks in the favourite category, then 6 clicks in a new one |
| 3. Omnichannel BOPIS | user #65 at store #10 | user #9385 at store #15 | Online + store fulfilment vs. BOPIS-only on the same session |
| 4. Cold-start visitor | anonymous #1 → 4 Toys clicks | anonymous #4 → 4 Sports clicks | No history: context + content, warming up as clicks arrive |

Metrics reported at each stage:

| Stage | Metrics |
|---|---|
| ① Retrieval | unique candidates (ANN + cold-start probe + session items), top-10 mean cosine, ANN category mix |
| ② Omnichannel rules | pass rate, items dropped by inventory / geo-fence / recent-purchase rules, funnel |
| ③ MMoE | mean predicted probability per task, business-score mean / max |
| ④ Re-rank & assembly | page and per-carousel Gini-Simpson diversity, new arrivals, store-pickup share, mean pCTR, expected net margin, duplicates (always 0) |
| Overall | stage latencies, plus the offline test metrics shown at the top of the tab |

Results from the latest run (synthetic data; one request per step):

| Flow | Mean latency | Rule pass rate | Page diversity | Mean pCTR shown | Notes |
|---|---|---|---|---|---|
| 1. Loyalist | 9.3 ms | 91% | 0.33 | 0.51 | candidates 501→467 and 502→445 |
| 2. Session shift | 10.1 ms | 93% | 0.22 | 0.68 | clicked category: 0% → 35% / 22% of the page, 0% → 100% / 90% of the Continue carousel |
| 3. BOPIS | 12.4 ms | 63% | 0.14 | 0.64 | BOPIS-only cuts candidates 501→157 and 503→179 |
| 4. Cold-start | 10.0 ms | 92% | 0.32 | 0.58 | 9–16 new arrivals shown per page; diversity drops once clicks concentrate the page |

![flow metrics](outputs/plots/end_to_end_flow_metrics.png)

Reading the flows honestly:
- In Flow 2 the shift is strongest in the Continue carousel. In example 2, the ANN top category stays Appliances even after the Electronics clicks, so the page-level share (22%) is lower than in example 1 (35%).
- In Flow 3 example 1 the page is a single category (Pet Supplies, diversity 0.00) in *both* steps, so the low diversity comes from the user's concentrated taste, not from the BOPIS rule. BOPIS-only mainly shrinks the candidate pool (501 → 157).
- In Flow 4 the first visit is the most diverse page, and diversity falls after 4 clicks in one category.

## Artifacts in `outputs/`

| Folder | Contents |
|---|---|
| `models/` | `two_tower_best.pt`, `mmoe_best.pt`, `catalog_gpu.index`, `item_embeddings.npy`, `encoders.pkl`, `synthetic_dataset.pkl` |
| `metrics/` | `offline_eval_summary.json`, `task_metrics.csv`, `two_tower_history.csv`, `mmoe_history.csv`, `latency_benchmarks.json`, `mmr_sweep.csv`, `expert_gate_matrix.csv`, `latency_raw.csv`, `session_drift.json`, `cold_alignment.json`, `flow_results.json`, `e2e_verification.json` |
| `logs/` | `pipeline.log`, `training_audit.jsonl`, `eval_audit.jsonl`, `flask_api_telemetry.jsonl`, server logs |

### Plots (`outputs/plots/`, 300 DPI)
![two tower](outputs/plots/two_tower_training_curves.png)
![mmoe](outputs/plots/mmoe_multitask_loss_and_auc.png)
![roc pr](outputs/plots/mmoe_roc_pr_curves.png)
![mmr](outputs/plots/mmr_diversity_vs_margin_tradeoff.png)
![latency](outputs/plots/inference_latency_breakdown.png)
![flows](outputs/plots/end_to_end_flow_metrics.png)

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
scripts/                  run_pipeline.py, verify_e2e.py
tests/                    models, pipeline/rules/artifacts, flows, API
```

## Streamlit workbench
1. **Live Simulator:** pick a persona, store and BOPIS filter; click products to extend the live session and watch the 4 carousels adapt; tune CTR / CVR×Margin / return-penalty / MMR λ / exploration.
2. **End-to-End Flows:** overall offline metrics, pipeline diagram, 4 flows × 2 examples, stage-by-stage metrics with step deltas, and a flow comparison table.
3. **Funnel & MMoE Inspector:** candidate funnel, stage latencies, per-item task probabilities and expert-gate heatmap.
4. **Cold-Start & Filter-Bubble Lab:** pure relevance vs MMR side by side; new-arrival surfacing at 0 / selected / max exploration.
5. **Evaluation Gallery:** metrics, CSV tables and every saved plot / feature visualization.
