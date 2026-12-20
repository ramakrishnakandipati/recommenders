# Out-of-Stock (OOS) Substitution Engine

GPU-accelerated **weighted hybrid retrieval + re-ranking** for the moment a shopper's target SKU is unavailable.
A directed **co-visitation graph** (behavioural signal) and **CLIP image+text similarity** (content signal) are fused with an
item-specific confidence weight `α(Nᵢ) = Nᵢ / (Nᵢ + τ)`, filtered by **hard-attribute and per-node safety-stock guardrails**, re-ranked
by a **GPU XGBoost** acceptance model, and explained to the shopper by a local **`qwen3-vl-30b-a3b-instruct`** (with a deterministic
fallback so CI never depends on it).

> **Read this first — the data is synthetic.** Catalogue, inventory, images and 50,000 switch events are generated; shopper acceptance
> comes from a hidden latent model. The numbers below show that the *pipeline works and the components behave as designed*, not what lift
> you would see in production. See [Limitations](#limitations-and-honest-caveats).

Everything here was produced by one command: `FRESH=1 ./run_e2e.sh` (exit 0 — 32 tests, 6 screenshots, 32 artifacts + 1,500 images validated).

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

## Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline pipeline  (scripts/run_pipeline.py)"]
      D[synthetic_catalog<br/>1,500 SKUs · PNGs · 5 nodes · 50k switches] --> E[multimodal_encoder<br/>open_clip ViT-B-32 fp16 CUDA]
      D --> G[covisitation_graph<br/>exp-decay pairs · transition · PPMI · torch CUDA]
      E --> V[feature_visualizer<br/>5 × 300-DPI diagnostics]
      G --> V
      E --> R[substitution_ranker<br/>XGBoost device=cuda hist]
      G --> R
      R --> M[offline_metrics<br/>Recall/NDCG/MRR/AEP · slices · latency]
    end
    subgraph ONLINE["Online serving"]
      Q([OOS SKU + node]) --> F[FAISS content top-N]
      Q --> GR[graph row · N_i]
      F --> H{{"α = N / (N+τ)<br/>score = α·graph + (1-α)·content"}}
      GR --> H
      H --> GU[Guardrails: same leaf · hard facets ·<br/>stock ≥ safety_min at node · price cap]
      GU --> X[XGBoost P(accept)]
      X --> B[attribute-diff badges]
      B --> L[qwen3-vl rationale<br/>or rule template]
      L --> OUT([Top-K substitutes])
    end
    ONLINE -. reads .-> OFFLINE
```

```mermaid
sequenceDiagram
    participant UI as Streamlit
    participant API as Flask /api/v1
    participant RT as HybridRetriever
    participant VLM as qwen3-vl (LM Studio)
    UI->>API: POST /cold-start/enrich {title, image}
    API->>VLM: image + title → JSON facets (rules fill/override, fallback if offline)
    API->>API: CLIP embed on GPU → add to live FAISS index
    API->>RT: retrieve(new SKU)  (N_i = 0 ⇒ α = 0)
    RT-->>API: guardrailed, XGBoost-ranked substitutes
    API-->>UI: facets · latencies (VLM / CLIP / index) · substitutes
```

### The three ideas

1. **α(Nᵢ) routing.** `N_i` is the number of historical OOS switches for the source SKU (graph split only). `α(0) = 0` → 100 % multimodal content; `α → 1` as evidence accumulates. `τ` (default 15), a manual α override, and `safety_stock_min` / `max_price_increase_pct` are all tunable per request.
   ![alpha](outputs/feature_visualizations/alpha_decay_routing_curve.png)
2. **Guardrails before ranking.** Same leaf category → hard facets (dietary tags ⊇, size/pack ratio, shoe/jacket size+gender+waterproof ≥, charger wattage ≥ / connector / device, tumbler capacity ±15 % + material, liner dimensions + material) → node stock ≥ `safety_stock_min` → price cap. Every rejected candidate keeps its reason (Tab 2 audit table).
3. **Honest explanations.** Badges ("Same Size & Fit", "12 % Lower Unit Price", "In Stock at Store #01") are computed from data. The VLM only *phrases* them; its output is rejected if it contains a number that is not in the supplied facts, and every card is labelled **Qwen3-VL** or **rule fallback**.

## Quick start

```bash
pip install -r requirements.txt          # install the CUDA build of torch for your driver (this repo was run on torch 2.8.0+cu128)
cp .env.example .env                     # optional
chmod +x run_e2e.sh && ./run_e2e.sh      # FRESH=1 wipes outputs/ first; USE_VLM=0 forces the rule fallback; INSTALL=1 pip-installs
# Windows without Git Bash:  powershell -File run_e2e.ps1 [-Fresh] [-Install]
```

`run_e2e.sh` (1) creates `outputs/` and checks Python/CUDA, (2) runs the pipeline, (3) runs pytest, (4) starts Flask `:5000` and Streamlit `:8501` in the background and waits for readiness,
(5) runs Playwright against Swagger and all five tabs, (6) audits every expected artifact, and always stops only the servers it started. Typical wall time on an RTX 3090: ~3 min.

Manual use:

```bash
python scripts/run_pipeline.py                 # or --only graph ranker eval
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

![tab1](outputs/screenshots/tab1_shopper_pdp_recovery.png)
![tab2](outputs/screenshots/tab2_hybrid_alpha_tuner.png)
![tab3](outputs/screenshots/tab3_cold_start_vlm_inspector.png)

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
│                    cold_vs_warm_slice_lift · calibration_reliability_curve
├── metrics/         training_history.json (graph + XGBoost rounds) · offline_eval_summary.json · offline_eval_slices.csv ·
│                    latency_benchmark.json · feedback_events.jsonl · environment.json
├── screenshots/     swagger_api_docs · tab1 … tab5 (Playwright)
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
scripts/run_pipeline.py       env check → data → CLIP+FAISS → graph → visualizations → XGBoost → evaluation → feedback seed
src/data/                     synthetic_catalog · feature_store (inventory, unit price, facet validator, badges) · feature_visualizer
src/models/                   covisitation_graph · multimodal_encoder (+VectorIndex) · hybrid_retriever · substitution_ranker · runtime
src/llm/qwen_vl_client.py     OpenAI-compatible VLM client + circuit breaker + rule fallback
src/evaluation/               offline_metrics (+ latency benchmark)
src/api/                      service (logic) · app (Flask + Flasgger)
src/ui/streamlit_app.py       5-tab workbench
src/utils/                    logging_utils · plot_style · io_utils · artifacts (expected-file manifest)
tests/                        test_pipeline.py (32 tests) · verify_e2e_ui.py (Playwright)
run_e2e.sh · run_e2e.ps1      end-to-end automation
```
