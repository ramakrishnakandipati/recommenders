# Anonymous Visitor Feed & Cold-Start Recommender

GPU-accelerated feed for visitors with **zero history**: a **contextual bandit** (batched LinUCB / Thompson sampling on CUDA) serves the t=0 landing feed from passive context only; once clicks arrive, a **SASRec** session transformer produces an intent vector, a vector index retrieves 50 candidates, and a **hybrid reranker** blends SASRec affinity with a decaying bandit UCB bonus `alpha(k)=alpha0/sqrt(k+1)`, then applies **MMR** and a **>=3 sub-categories above the fold** guardrail. A local **qwen3-vl-30b-a3b-instruct** (OpenAI-compatible, `http://127.0.0.1:1234/v1`) tags brand-new SKUs and explains feeds; everything degrades gracefully when the LLM is offline.

```
context x0 ──► GPU LinUCB/TS (24 arms = collections) ──► t=0 slate ─┐
events (t>=1) ─► SASRec (causal, L=20) ─► u_t ─► index top-50 ─► hybrid score ─► MMR + guardrail ─► feed
                                           bandit mu/var per arm ─┘  alpha(k)=alpha0/sqrt(k+1)
feedback ─► shaped reward (bounce -1, click +0.1, ATC +0.5, purchase 2*margin) ─► online A += xx', b += r x (CUDA)
```

## Run

```bash
pip install -r requirements.txt
bash run_e2e.sh        # data -> GPU train -> eval/OPE -> pytest -> Playwright (launches Flask + Streamlit)
python api/app.py      # API + Swagger UI at http://127.0.0.1:5055/apidocs
streamlit run ui/streamlit_app.py --server.port 8511
```
Config lives in `config.yaml` (`src/config.py` loads it). All artifacts land in `outputs/{data,models,indices,visualizations,metrics,logs,screenshots}`.

## Results (RTX 3090, synthetic data: 2,500 SKUs, 15,000 sessions, seed 42)

**Off-policy evaluation of the t=0 policy** (test split, 2,250 sessions, exact logged propensities, weight clip 20, ridge reward model for DR). "Sim. truth" is the exact expected bounce rate under the simulator's click model, a sanity check on the estimators.

| Policy | Bounce IPS / SNIPS / **DR** | Sim. truth | CVR IPS / SNIPS / **DR** | ESS |
|---|---|---|---|---|
| Logging policy | 0.800 | 0.803 | 0.0169 | - |
| Uniform random | 0.856 / 0.869 / 0.870 | 0.867 | 0.0126 / 0.0128 / 0.0124 | 1266 |
| Global best arm | 0.743 / 0.805 / 0.812 | 0.771 | 0.0083 / 0.0090 / 0.0093 | 302 |
| **LinUCB bandit** | 0.699 / 0.747 / **0.737** | 0.733 | 0.0252 / 0.0270 / **0.0294** | 269 |
| Thompson sampling | 0.774 / 0.771 / 0.770 | 0.759 | 0.0247 / 0.0246 / 0.0260 | 358 |

LinUCB lowers bounce by about 6 pp and raises first-session CVR from 1.7% to about 2.9% (DR). The oracle bounce rate is 0.41, so the linear bandit leaves headroom. Full CIs are in `outputs/metrics/ope.json`.

**Ranking** (test sessions with >=3 events): SASRec next-item HR@10 **6.9%**, NDCG@10 **3.6%** (popularity: 0%). The full hybrid slate scores HR@10 4.7%; it trades accuracy for diversity and exploration. Catalog coverage 39.6%, intra-list diversity 0.70, **100% of slates have >=3 sub-categories above the fold** (mean 5.1). Cumulative regret over 6,000 online sessions: LinUCB 2,132 vs Thompson 2,766 vs random 3,039.

**Latency** (GPU, 300 requests after warm-up, total pipeline ms): zero-click p50/p95/p99 = 7.1 / 8.5 / 10.6; hybrid = 10.1 / 14.0 / 17.3. Meets the <30 ms target.

## Layout

`src/data_generator.py` (catalog, sessions, exact propensities) · `src/models/{sasrec,contextual_bandit}.py` · `src/retrieval/{faiss_index,reranker}.py` · `src/pipeline.py` (recommend / feedback / cold-start hot-add) · `src/train.py` · `src/evaluate.py` · `src/llm_enricher.py` · `src/session_store.py` · `api/app.py` · `ui/streamlit_app.py` · `tests/`.

API: `GET /health`, `POST /api/v1/feed/recommend`, `POST /api/v1/feed/feedback`, `POST /api/v1/catalog/cold-start`, `POST /api/v1/session/explain`, `GET /api/v1/metrics`.

## Design notes and caveats (please read)

- **FAISS-GPU is not available on Windows via pip.** The index class uses `faiss.StandardGpuResources` when present; otherwise it searches with an exact torch-CUDA inner-product kernel and keeps a `faiss-cpu` copy for serialization. `/health` reports the active backend (`torch-cuda-exact` here), so nothing is mislabelled.
- **Cold-start SKUs** have no learned embedding. Their table row is built from same-sub-category neighbours (scaled to the neighbours' norm). Their SASRec affinity is replaced by a neutral prior, and they get a UCB-style exposure bonus that decays with impressions (`retrieval.cold_boost`). They surface only for sessions whose recent intent matches (18/30 probe feeds on first exposure; 0 for non-matching intent).
- **"Explore" tag** means the item would not be in the slate if the bandit bonus were zero (same MMR + guardrail).
- **OPE covers the t=0 arm decision** (collection-level actions with exact propensities). The t>=1 hybrid is evaluated with next-item ranking, not OPE.
- Data is **synthetic**; lifts depend on the simulator's click model and are not production predictions. The behaviour policy mixes 45% uniform exploration to guarantee overlap for OPE; an earlier, near-deterministic logger made the bandit worse than random.
- SASRec was trained on ~2.7k engaged sessions (most sessions bounce), so absolute ranking metrics are modest.
- The Streamlit UI targets the installed Streamlit 1.12 (no nested columns, `experimental_singleton`), runs the pipeline in-process, and does not include an API-URL toggle.

## Screenshots

`outputs/screenshots/`: `00_swagger_ui.png`, `01..02_tab1_*`, `03_tab2_*`, `04_tab3_*`, `05_tab4_*`, `06_tab5_*` (captured by `tests/test_e2e_ui.py`). Plots are in `outputs/visualizations/` (PNG and interactive HTML).
