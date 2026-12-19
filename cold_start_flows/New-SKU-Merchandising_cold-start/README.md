# New SKU Merchandising & Cold-Start Discovery

GPU-accelerated system that surfaces **zero-click, zero-sale SKUs** by aligning multimodal product content
(OpenCLIP image + BGE text + tabular) into a collaborative user-item space with a Two-Tower model, then serving
it through dual exact-search indices, an MMoE ranker and a UCB bandit re-ranker. A locally hosted
`qwen3-vl-30b-a3b-instruct` enriches new SKUs from their images and writes shopper-facing rationales.

## Quick start
```bash
bash run_e2e.sh                       # install -> pipeline -> pytest -> live API+UI -> verify -> manifest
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
`src/api` Flask app + service · `src/ui` Streamlit · `scripts` pipeline & verification · `tests` (29 tests).
Everything generated lands in `outputs/{data,models,indices,plots,feature_visualizations,metrics,screenshots,logs}`.
