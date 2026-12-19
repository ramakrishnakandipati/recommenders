# New SKU Merchandising & Cold-Start Discovery

GPU-accelerated system that surfaces **zero-click, zero-sale SKUs** by aligning multimodal product content
(OpenCLIP image + BGE text + tabular) into a collaborative user-item space with a Two-Tower model, then serving
it through dual exact-search indices, an MMoE ranker and a UCB bandit re-ranker. A locally hosted
`qwen3-vl-30b-a3b-instruct` enriches new SKUs from their images and writes shopper-facing rationales.

## Quick start
```bash
bash run_e2e.sh                       # install -> pipeline -> pytest (33) -> live API+UI -> verify (30 checks) -> manifest
SKIP_INSTALL=1 SKIP_PIPELINE=1 bash run_e2e.sh   # reuse existing outputs/ (PowerShell: ./run_e2e.ps1)
python scripts/run_pipeline.py [--skip-train] [--force-data]
python src/api/app.py                 # Flask :5000, Swagger at /apidocs/
streamlit run src/ui/streamlit_app.py # UI :8501 (talks to the API)
```
Environment: `VLM_BASE_URL` (default `http://127.0.0.1:1234`), `VLM_MODEL` (default `qwen3-vl-30b-a3b-instruct`).
If the VLM is unreachable, a deterministic image-derived fallback is used and tagged `source: fallback`.

## Architecture
```
image -> qwen3-vl (tags, occasion, silhouette, persona) -> BGE text ┐
image -> OpenCLIP ViT-B-32 ─────────────────────────────────────────┼-> Item Tower (gated fusion, 128-d, no item-ID)
price/margin/stock/season ──────────────────────────────────────────┘        │
user profile + attention over last-10 purchases -> User Tower (128-d)         ├-> warm index / cold-start index
                                                                              ▼
                      dual retrieval -> MMoE (pCTR, pCVR) -> UCB + guardrails + cold quota + MMR -> feed
```
Score = `p(buy) * margin + alpha * sqrt(ln T / (N_i + 1))`, `p(buy) = pCTR * pCVR` (ESMM-trained).
Guardrails: stock >= 3, margin >= 0.30. Cold SKUs are guaranteed `cold_slots` positions.

## Results (this run: RTX 3090, 2,000 users, 1,200 warm + 300 zero-click SKUs)
Protocol: per user, relevant = top-10 cold SKUs by *hidden* latent affinity; candidates = all 300 cold SKUs;
checkpoint chosen on validation users, numbers below are on 1,000 disjoint test users.

| Method | Recall@10 | Recall@20 | NDCG@10 |
|---|---|---|---|
| **Two-Tower (visual+text+tabular)** | **0.563** | **0.808** | **0.582** |
| visual + text | 0.564 | 0.805 | 0.577 |
| text only | 0.523 | 0.758 | 0.541 |
| visual only | 0.458 | 0.677 | 0.473 |
| tabular only | 0.195 | 0.338 | 0.211 |
| category popularity (no content) | 0.126 | 0.253 | 0.122 |
| random | 0.031 | 0.064 | 0.031 |

MMoE validation AUC (time split): pCTR 0.750, pCVR 0.702. Linear CKA of fused space vs latent style (cold SKUs): 0.688.

14-day simulated catalog drop (2,000 sessions/day), day 14:

| Policy | Cold SKUs clicked | Graduated (>=25 clicks) | Median TTFS (days) | Margin revenue |
|---|---|---|---|---|
| Pure exploitation (popularity) | 0% | 0% | none sold | 1.71M |
| Two-Tower, no exploration | 73% | 55% | 3.6 | 4.75M |
| **Two-Tower + UCB + quota + MMR** | **87%** | **71%** | **0.125** | 4.68M |

UCB buys faster discovery for about 1.4% less margin revenue than content-only exploitation.

Serving (from `outputs/metrics/latency_benchmarks.json`): `/recommend` p50 15 ms, ~80 req/s at concurrency 8;
hot ingestion embed->index p50 27 ms, p95 29 ms (VLM enrichment adds ~1.3 s and is reported separately).
The first ingest after server start can exceed 100 ms (CUDA warm-up; 115 ms observed once).

## End-to-end flows (Streamlit tab 6 · `GET /api/v1/flows`, `POST /api/v1/flows/{id}/run`, `POST /api/v1/flows/run-all`)
Six flows x two examples, each reported as ordered **stages** (metrics + latency), **overall metrics** and pass/fail **checks**.
Outcome metrics use the hidden latent affinity the models never saw. Onboarding runs as a dry run (live index untouched).
`run-all` writes `outputs/metrics/e2e_flows_metrics.json` (this run: **57 / 58 checks**).

| Flow | Stages measured | Example | Overall result |
|---|---|---|---|
| 1 Zero-click onboarding | VLM enrichment -> GPU encoding -> Item Tower -> cold index insert -> target users | Techwear jacket | embed->index 30.7 ms, target-style precision@10 1.00 (4.9x random) |
| | | Athleisure runners | embed->index 27.2 ms, precision@10 1.00 (4.7x random) |
| 2 Personalised feed | User Tower -> retrieval -> MMoE -> UCB re-rank -> expected outcome | Streetwear shopper | 7.8 ms, purchase lift vs popularity 1.02x, 9/10 cold, candidate recall@100 0.80 |
| | | Classic Formal shopper | 10.9 ms, lift 3.85x, candidate recall@100 0.50 |
| 3 Anonymous shopper | session vector -> retrieval -> MMoE -> re-rank -> expected outcome | Style hint: Athleisure | 7.0 ms, lift 4.00x |
| | | Session: 3 techwear SKUs | 7.2 ms, lift 2.98x |
| 4 Explore-exploit (7 days) | exposure -> first clicks -> first sales -> graduation -> business impact | Balanced UCB (alpha 0.05, 3 slots) | discovery 86.7%, graduation 45.7%, revenue -0.9% vs no exploration |
| | | Aggressive UCB (alpha 0.30, 6 slots) | discovery 87.0%, graduation 85.7%, revenue **-6.6%** (fails the <5% budget check, by design) |
| 5 Guardrails & diversity | pool -> guardrails -> cold quota -> MMR -> relevance cost | Stock>=60, margin>=0.50 | 0 violations, slate filled, relevance retained 137% |
| | | MMR lambda 0.4 vs 1.0 | 0 violations, diversity +0.064, relevance retained 95% |
| 6 VLM rationale | feed placement -> VLM generation -> quality -> fallback | Streetwear shopper | 0.51 s, source `vlm`, 29 words, 2 grounded terms |
| | | Classic Formal shopper | 0.59 s, source `vlm`, 35 words, 5 grounded terms |

Feed-flow numbers depend on live impression counters (UCB), which the simulator and earlier calls advance, so they vary
between runs (e.g. the Streetwear lift was 1.5x in an earlier run). Checks, not single values, are the stable signal.

## Screenshots (`outputs/screenshots/`)
Live Playwright captures of every Streamlit tab and Swagger: `tab1_live_feed`, `tab2_onboarding_studio`, `tab3_discovery_simulator`,
`tab4_visualizations_metrics`, `tab5_architecture_logs_api`, `swagger_apidocs`, and for tab 6 one per flow
(`tab6_flow_onboarding`, `tab6_flow_feed_known`, `tab6_flow_feed_anonymous`, `tab6_flow_bandit_graduation`,
`tab6_flow_guardrails_diversity`, `tab6_flow_vlm_rationale`) plus `tab6_flows_scorecard`.

## Caveats (read before trusting the numbers)
- **Synthetic data.** Affinity is generated from a latent style model, so absolute recall is not a prediction for real catalogs; the comparisons (lift over baselines, ablations, bandit policies) are the meaningful part.
- User profile features include style-affinity values directly, which makes the user side easy; the item side must still infer style from content.
- Click/purchase outcomes in the bandit simulator come from the same hidden affinity the ground truth uses.
- `faiss-gpu` has no Windows wheel: indices persist as faiss-cpu `IndexFlatIP` and search runs as an exact matmul/top-k on CUDA (`faiss-cpu+torch-cuda`). On Linux with `faiss-gpu`, `StandardGpuResources` is used automatically.
- UMAP is broken in this environment (NumPy 2 / numba), so the "UMAP" panel falls back to t-SNE; the file keeps its spec name.
- Fallback enrichment gets ~79% style accuracy from images; live Qwen tags are free-form and slightly noisier for the Two-Tower (cold R@10 0.563 vs 0.58 with fallback tags in an earlier run).
- `run_e2e.sh` restores the persisted indices after live verification so test SKUs don't remain; set `KEEP_VERIFY_STATE=1` to keep them.

## Layout
`config/settings.py` paths & constants · `src/data` synthetic catalog + studio images · `src/features` VLM client, encoders ·
`src/models` Two-Tower, MMoE + UCB, trainer, metrics · `src/retrieval` dual index, re-ranker, simulator ·
`src/api` Flask app, service, end-to-end flows · `src/ui` Streamlit · `scripts` pipeline & verification · `tests` (33 tests).
Everything generated lands in `outputs/{data,models,indices,plots,feature_visualizations,metrics,screenshots,logs}`.
