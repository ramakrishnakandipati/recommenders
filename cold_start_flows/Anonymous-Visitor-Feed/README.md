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
bash run_e2e.sh        # data -> GPU train -> eval/OPE -> flows -> pytest -> Playwright (launches Flask + Streamlit)
python -m src.flows    # only the 5x2 end-to-end flows (writes outputs/metrics/flows*.json/csv + plot)
python api/app.py      # API + Swagger UI at http://127.0.0.1:5055/apidocs
streamlit run ui/streamlit_app.py --server.port 8511
```
The Streamlit workbench has 6 tabs (the 5 specified + the end-to-end flows tab). Config lives in `config.yaml` (`src/config.py` loads it). All artifacts land in `outputs/{data,models,indices,visualizations,metrics,logs,screenshots}`.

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

## End-to-end flows (Streamlit tab 6, `python -m src.flows`)

Five flows x two examples. A scripted anonymous visitor acts on the live feed (click / dwell / add-to-cart / purchase / bounce, or navigates via search when the feed has no matching item). Every action goes through the real feedback path (session state + online GPU bandit update); the bandit state is restored afterwards so runs are reproducible. A **stage** is one feed served (stage 0 = zero-click, stage k = after k actions). Metrics are recorded at every stage (intent-category share and sub-category share of the 10-item feed, first matching rank, sub-categories above the fold, explore/exploit split, alpha(k), ILD, reward, per-component latency) and overall (outcome, shaped reward, intent-share lift, hand-off stage, feed-pick rate, shift recovery, cold-SKU rank, latency). Per-stage data: `outputs/metrics/flows.json` and `flows_stage_metrics.csv`; overall: `flows_overall_metrics.csv`.

| Flow | Example | Outcome | Intent share t0 -> final | Shaped reward | 1st intent item above fold (stage) | Feed picks | Explore t0 -> end | alpha t0 -> end | Latency mean / max ms |
|---|---|---|---|---|---|---|---|---|---|
| F1 | TikTok / iOS / 9pm | engaged_click | 0.20 -> 1.00 (+0.80) | +0.10 | 0 | 1.00 | 0.2 -> 0.0 | 0.30 -> 0.21 | 7.9 / 8.9 |
| F1 | Google / Windows / 10am | engaged_click | 0.10 -> 1.00 (+0.90) | +0.10 | 1 | 1.00 | 0.2 -> 0.1 | 0.30 -> 0.21 | 7.5 / 8.5 |
| F2 | Trail shoes (Google / Windows) | add_to_cart | 0.00 -> 0.10 (+0.10) | +0.80 | 3 | 0.25 | 0.3 -> 0.1 | 0.30 -> 0.13 | 9.0 / 10.7 |
| F2 | Serums (Instagram / iOS) | add_to_cart | 0.80 -> 1.00 (+0.20) | +0.80 | 0 | 1.00 | 0.3 -> 0.0 | 0.30 -> 0.13 | 8.8 / 9.6 |
| F3 | Earbuds: purchase | first_session_purchase | 0.30 -> 0.60 (+0.30) | +1.40 | 0 | 1.00 | 0.1 -> 0.0 | 0.30 -> 0.13 | 8.6 / 9.5 |
| F3 | Yoga mats: cart abandon | cart_abandon_bounce | 0.00 -> 0.60 (+0.60) | -0.40 | 1 | 0.67 | 0.5 -> 0.0 | 0.30 -> 0.17 | 8.5 / 9.5 |
| F4 | Road Shoes -> Smartwatches | engaged_click | 0.00 -> 0.80 (+0.80) | +0.70 | 2 | 0.43 | 0.3 -> 0.1 | 0.30 -> 0.11 | 9.3 / 12.3 |
| F4 | Lipstick -> Tents | engaged_click | 0.20 -> 0.40 (+0.20) | +0.70 | 1 | 0.57 | 0.4 -> 0.1 | 0.30 -> 0.11 | 20.3 / 97.7 |
| F5 | New trail runner | first_session_purchase | 0.20 -> 0.50 (+0.30) | +1.10 | 0 | 0.40 | 0.4 -> 0.1 | 0.30 -> 0.12 | 15.5 / 27.0 |
| F5 | New vitamin-C serum | add_to_cart | 0.80 -> 1.00 (+0.20) | +0.90 | 0 | 1.00 | 0.5 -> 0.1 | 0.30 -> 0.12 | 14.1 / 20.7 |

**Across all 10 journeys:** mean intent-category share lift **+44 pp**, 2 first-session purchases, mean stage latency **11.0 ms** (max 97.7 ms), at least **4** sub-categories above the fold in every stage.

Flows: **F1** zero-click landing (t=0 bandit) - **F2** intent lock-in (hand-off to SASRec at stage 1) - **F3** cart -> purchase and reward shaping (B abandons the cart: total reward -0.40) - **F4** mid-session intent shift (new intent reaches >=40% of the feed 1/1 action(s) after the shift) - **F5** cold-start SKU ingestion -> surfacing -> conversion (the LLM-tagged SKU is in the feed from stage 0/0, best rank 2 / 1, and the visitor converts in both examples).

Honest reading: category-level lock-in is strong (F1: one click takes the intent category from 10-20% of the feed to 100%). Sub-category share stays low (about 0.1-0.5) because the MMR guardrail deliberately spreads the feed, and the small SASRec is weak on rarer sub-categories. The weakest journey is **F2 trail shoes**: the intent category only reaches 0.10 of the feed and the visitor had to navigate via search in 3 of 4 steps (feed-pick rate 0.25)).

![flows intent match](outputs/visualizations/flows_intent_match.png)

## Model comparison across the flows (`python -m src.model_comparison`)

The same 10 journeys are replayed with six ranking policies via `Pipeline.recommend(..., policy=...)`: `random`, `popularity`, `bandit_only` (LinUCB), `thompson`, `sasrec_only`, `hybrid` (production). Only the ranking changes; visitor behaviour, bandit restore and metrics are identical. Output: `outputs/metrics/model_comparison.json`, `model_comparison_overall.csv`, `model_comparison_stage_metrics.csv`.

| Policy | Mean intent share | Final intent share | Feed-pick rate | Sub-cats above fold | HR@10 (slate) | Slates >=3 sub-cats | p99 ms (2 events) |
|---|---|---|---|---|---|---|---|
| Random | 0.10 | 0.11 | 0.22 | 5.66 | 0.2% | 100% | 2.5 |
| Popularity | 0.09 | 0.09 | 0.01 | 6.00 | 0.0% | 100% | 2.6 |
| LinUCB bandit | 0.34 | 0.42 | 0.51 | 4.48 | 0.9% | 100% | 12.5 |
| Thompson sampling | 0.27 | 0.40 | 0.37 | 4.01 | 0.9% | 100% | 13.5 |
| SASRec only | 0.50 | 0.72 | 0.40 | 4.24 | 6.2% | 83% | 7.9 |
| Hybrid (SASRec + bandit) | 0.52 | 0.70 | 0.73 | 5.27 | 4.5% | 100% | 14.6 |

Reading: the hybrid is best on what the visitor feels (intent share, feed-pick rate) and is the only policy with a diversity guarantee and a cold-SKU exposure path; SASRec-only is best on raw next-item HR@10 but breaks the 3-sub-category rule in ~17% of slates; LinUCB/Thompson cannot follow in-session intent. All data is synthetic, so treat the comparison as relative.

![model comparison](outputs/visualizations/model_comparison_flows.png)

## Presentation

`presentation/Anonymous_Visitor_Feed_Presentation.pptx` (91 slides): table of contents, end-to-end flow documentation, all models, model comparison across flows, overall / flow-level / stage-level metrics, the Streamlit screenshots as a story, appendix (config, data, OPE math, latency, per-journey stage tables) and a glossary of abbreviations and domain terms. Rebuild: `cd presentation && npm install && python prepare_data.py && node build_deck.js` (numbers come from `outputs/metrics`).

## Layout

`src/data_generator.py` (catalog, sessions, exact propensities) · `src/models/{sasrec,contextual_bandit}.py` · `src/retrieval/{faiss_index,reranker}.py` · `src/pipeline.py` (recommend / feedback / cold-start hot-add) · `src/train.py` · `src/evaluate.py` · `src/flows.py` (end-to-end flows) · `src/llm_enricher.py` · `src/session_store.py` · `api/app.py` · `ui/streamlit_app.py` · `tests/`.

API: `GET /health`, `POST /api/v1/feed/recommend`, `POST /api/v1/feed/feedback`, `POST /api/v1/catalog/cold-start`, `POST /api/v1/session/explain`, `GET /api/v1/metrics`.

## Design notes and caveats (please read)

- **FAISS-GPU is not available on Windows via pip.** The index class uses `faiss.StandardGpuResources` when present; otherwise it searches with an exact torch-CUDA inner-product kernel and keeps a `faiss-cpu` copy for serialization. `/health` reports the active backend (`torch-cuda-exact` here), so nothing is mislabelled.
- **Cold-start SKUs** have no learned embedding. Their table row is built from same-sub-category neighbours (scaled to the neighbours' norm). Their SASRec affinity is replaced by a neutral prior, and they get a UCB-style exposure bonus that decays with impressions (`retrieval.cold_boost`). They are injected only for sessions whose recent intent matches (0 appearances for non-matching intent), get a decaying exposure bonus, and a matching zero-history SKU is **guaranteed the last feed slot until it has 30 impressions** (`retrieval.cold_exposure_cap`). Without that floor it surfaced in only about 3 of 4 test runs.
- **"Explore" tag** means the item would not be in the slate if the bandit bonus were zero (same MMR + guardrail).
- **OPE covers the t=0 arm decision** (collection-level actions with exact propensities). The t>=1 hybrid is evaluated with next-item ranking, not OPE.
- Data is **synthetic**; lifts depend on the simulator's click model and are not production predictions. The behaviour policy mixes 45% uniform exploration to guarantee overlap for OPE; an earlier, near-deterministic logger made the bandit worse than random.
- SASRec was trained on ~2.7k engaged sessions (most sessions bounce), so absolute ranking metrics are modest.
- The Streamlit UI targets the installed Streamlit 1.12 (no nested columns, `experimental_singleton`), runs the pipeline in-process, and does not include an API-URL toggle.

## Screenshots

Captured by `tests/test_e2e_ui.py` (headless Chromium) into `outputs/screenshots/`.

| | |
|---|---|
| ![swagger](outputs/screenshots/00_swagger_ui.png) Swagger UI | ![t0 feed](outputs/screenshots/01_tab1_t0_cold_start_feed.png) Tab 1: t=0 feed |
| ![lock-in](outputs/screenshots/02_tab1_after_interactions_intent_lock_in.png) Tab 1: after interactions | ![lab](outputs/screenshots/03_tab2_explore_exploit_lab.png) Tab 2: explore/exploit lab |
| ![cold](outputs/screenshots/04_tab3_cold_start_ingestion.png) Tab 3: cold-start SKU | ![ope](outputs/screenshots/05_tab4_ope_kpi.png) Tab 4: OPE / KPI |
| ![telemetry](outputs/screenshots/06_tab5_telemetry_artifacts.png) Tab 5: telemetry | ![flows](outputs/screenshots/07_tab6_flows_overview.png) Tab 6: flows overview |

Tab 6 per-flow detail (stage tables + trajectories): [F1](outputs/screenshots/08_tab6_flow_f1.png) · [F2](outputs/screenshots/09_tab6_flow_f2.png) · [F3](outputs/screenshots/10_tab6_flow_f3.png) · [F4](outputs/screenshots/11_tab6_flow_f4.png) · [F5](outputs/screenshots/12_tab6_flow_f5.png).

Plots are in `outputs/visualizations/` (PNG + interactive HTML):

![training](outputs/visualizations/sasrec_training_curves.png)
![ope](outputs/visualizations/ope_policy_comparison.png)
![regret](outputs/visualizations/bandit_regret_and_decay.png)
![embeddings](outputs/visualizations/embedding_projections.png)
![attention](outputs/visualizations/sasrec_attention_heatmap.png)
