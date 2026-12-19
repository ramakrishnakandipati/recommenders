# B2B Travel Contextual Bundling & Next-Best-Action Engine

GPU-accelerated engine that assembles **Lodging × Flights × Local Activities** packages for B2B accounts and picks the
**next-best bundle archetype** with causal uplift (CATE) and a contextual bandit, to maximise Net Dollar Retention (NDR)
and multi-vertical feature adoption without breaching a 12 % net-margin floor.

```
request ─► Stage 1  GPU masks (dest/origin, party capacity, duration, policy) + cosine retrieval + XGBoost-GPU affinity
                    └ top 12 hotels × 10 flights × 10 activities ─► ≤1,200 bundles (budget / policy / margin-floor masks)
        ─► Stage 2  DCNv2 (CUDA AMP): P(book | h,f,a,context,discount) + net-margin head
        ─► Stage 3a CausalForestDML (GPU-XGBoost nuisance): τ(x) on 90-day NDR and feature adoption → "Sure Thing" gate
        ─► Stage 3b LinUCB / Neural-Thompson bandit (GPU Cholesky posteriors): 4 arms, composite B2B reward
        ─► Opaque pricing: 8–15 % discount hidden in one package total, clamped by the 12 % margin floor
        ─► Pitch: qwen3-vl-30b-a3b-instruct (local, OpenAI-compatible) or deterministic template fallback
```

Arms: `UNBUNDLED_CONTROL`, `ALL_INCLUSIVE_CONVENIENCE`, `BUDGET_SAVER_OPAQUE`, `FEATURE_ADOPTION_NUDGE`.
Reward: `R = w1·NetMargin/100 + w2·1[NewFeatureAdopted] + w3·PredictedNDRLift` (defaults 1.0 / 1.5 / 20, see `.env.example`).

## Run everything

```bash
bash run_e2e.sh          # install → data → train → pytest → Flask:5000 + Streamlit:8501 → Playwright → shutdown
SKIP_INSTALL=1 bash run_e2e.sh   # skip pip / playwright install
```
Outputs: `outputs/models/`, `outputs/metrics.json`, `outputs/charts/*.png` (10), `outputs/screenshots/*.png` (6), `outputs/logs/`.

Individual steps: `python -m src.data.synthetic_generator`, `python -m src.models.train_all`, `python -m src.api.app`,
`streamlit run src/ui/streamlit_app.py`. Swagger UI: <http://localhost:5000/apidocs/>.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | CUDA/VRAM status, model load state, qwen endpoint connectivity |
| `GET /api/v1/accounts` | accounts + sparse telemetry profiles + NDR (filters: size, policy, sparse) |
| `POST /api/v1/recommend_bundle` | arm + UCB/Thompson bounds, CATE, top-3 bundles, opaque pricing, pitch, latency breakdown |
| `POST /api/v1/feedback` | online GPU bandit update (Sherman–Morrison) + persisted event |
| `GET /api/v1/ope_metrics` | IPS / SNIPS / DR with CIs, Qini AUC, per-arm reward distributions, margin audit |
| `GET /api/v1/analytics`, `/telemetry`, `/chart_audit`, `/charts[/name]` | UI data: uplift & bandit analytics, GPU/latency, VLM audit, chart PNGs |

## Results from the last run (RTX 3090, torch 2.8 + CUDA 12.8, 70/30 train/held-out split)

The data is synthetic with a **planted causal structure**, so estimates can be checked against ground truth.

| Component | Result |
|---|---|
| Stage 1 XGB-GPU affinity AUC (hotel / flight / activity) | 0.68 / 0.66 / 0.64 |
| Stage 2 DCNv2 (AMP) | AUC 0.726, margin-head MAE 0.011 |
| Stage 3a CATE (NDR) | Spearman vs true τ **0.95**; Qini coefficient = **94 %** of oracle ranking |
| Stage 3a CATE (adoption) | Spearman vs true τ only **0.10** – adoption uplift is weak; treat as secondary signal |
| "Sure Thing" gate precision | 73 % of accounts flagged τ ≤ 0 truly have τ ≤ 0 |
| OPE (DR estimate / true value) | logging 2.06 / 2.01 · LinUCB greedy 2.40 / 2.37 · Neural-TS 2.23 / 2.22 · oracle 2.60 / 2.52 |
| Cold-start regret @12k rounds | random 6,391 · LinUCB 4,049 · Neural-TS 3,156 · ε-greedy 3,421 |
| Margin guardrail | 0 floor violations in 60k logged bookings and 180 engine bundles; 0 discounts outside 8–15 % |
| Latency (warm, per recommendation) | mean 280 ms / p95 309 ms (Stage 1 ≈ 11 ms, Stage 2 ≈ 7 ms, Stage 3 ≈ 253 ms) |

Caveats: the greedy LinUCB policy has the highest value but Neural-TS has lower cold-start regret; ε-greedy beats LinUCB in
regret here, i.e. LinUCB's default α=1 over-explores. Stage 3 latency is dominated by CPU forest inference with confidence
intervals plus 64 Thompson draws for selection probabilities.

## Notes & deviations from the brief

* **Python / env**: developed on Python 3.9 (code is 3.9–3.12 compatible). Streamlit is capped at 1.12 on 3.9.7 (it excludes that patch release); `st.tabs` works there.
* **FAISS-GPU** has no Windows wheel; retrieval uses PyTorch batched cosine similarity on the GPU (FAISS is auto-detected if installed).
* **CuPy** is not used; all tensor work is PyTorch.
* **Qwen endpoint**: configured via `.env` (`LLM_BASE_URL`, `LLM_MODEL`). A background probe (2 s timeout) gates calls; if unreachable, pitches use a deterministic template and chart audits a heuristic reading `metrics.json`. All tests run offline. The live VLM path was **not exercised** in this environment (no local server).
* `oracle_*` columns in `bandit_logs.parquet` are ground truth for validation only and never used as model inputs.
* Online bandit state is in memory (events are persisted to `data/feedback_events.jsonl`; `POST /api/v1/bandit/reset` restores the offline posterior).

## Layout

```
config/settings.py            Pydantic settings, constants, device + XGBoost GPU param helpers
src/data/                     synthetic_generator, feature_store (tier pooling, cyclical encodings), catalog (GPU tensors), pricing_rules
src/models/                   candidate_gen, synergy_dcn, uplift_cate, contextual_bandit, ope_evaluator, charts, train_all, benchmark
src/services/                 bundling_engine (orchestrator), qwen_client
src/api/                      app (Flask + Flasgger + CORS + JSON logs), routes
src/ui/streamlit_app.py       5-tab command center (talks only to the Flask API)
tests/                        test_pipeline.py (17 tests), test_e2e_playwright.py
```
