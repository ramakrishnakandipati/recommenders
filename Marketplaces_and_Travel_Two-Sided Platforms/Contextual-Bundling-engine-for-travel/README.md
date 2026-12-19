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
Outputs: `outputs/models/`, `outputs/metrics.json`, `outputs/charts/*.png` (10), `outputs/screenshots/*.png` (11), `outputs/logs/`.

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
| `GET /api/v1/flows` | 5 end-to-end flows × 2 real accounts: per-stage metrics, checks, overall scorecard (`?refresh=true` recomputes) |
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
| Latency (warm, per recommendation) | mean 269 ms / p95 290 ms (Stage 1 ≈ 14 ms, Stage 2 ≈ 7 ms, Stage 3 ≈ 238 ms) |

Caveats: the greedy LinUCB policy has the highest value but Neural-TS has lower cold-start regret; ε-greedy beats LinUCB in
regret here, i.e. LinUCB's default α=1 over-explores. Stage 3 latency is dominated by CPU forest inference with confidence
intervals plus 64 Thompson draws for selection probabilities.

## End-to-end flows (Streamlit tab 6, `GET /api/v1/flows`)

Five flows, **two real accounts each**, are executed live through every stage. For each account the tab shows the stage's
metrics for that request next to the offline quality of the model behind the stage, then a per-example check list and an
overall scorecard. Accounts are picked deterministically by scoring all 2,500 accounts with the trained uplift model; the
learning flow replays feedback on a private copy of the bandit, so viewing flows never changes live state. Last run: **50 / 50 checks pass**.

Pipeline: `Stage 1 candidates → Stage 2 DCNv2 → Stage 3a uplift → Stage 3b bandit → Stage 4 opaque pricing → Stage 5 pitch (→ Stage 6 feedback)`.

| Flow | Example | Account · trip | Uplift (τ NDR) | NBA arm | Discount | Min net margin | P(book) |
|---|---|---|---|---|---|---|---|
| 1 Cold-start SMB, sparse telemetry | 1 | ACC00001 · SMB · Flex · NYC→LON 4n ×3 · sparsity 1.00 | Persuadable +1.47 pts | Adoption Nudge | 10.0 % | 14.2 % | 0.43 |
| | 2 | ACC00037 · SMB · Standard · SFO→TYO 5n ×2 · \$628 left | Lukewarm +0.83 pts | Budget Saver | 15.0 % | 12.2 % | 0.08 |
| 2 Persuadable: opaque saver | 1 | ACC01142 · Mid-Market · Flex · NYC→PAR 4n ×4 | Persuadable +3.59 pts | Budget Saver | 13.6 % | 16.4 % | 0.70 |
| | 2 | ACC00332 · Mid-Market · Standard · CHI→SIN 6n ×3 | Persuadable +3.13 pts | All-Inclusive | 8.0 % | 20.2 % | 0.63 |
| 3 Sure Thing: suppression | 1 | ACC00225 · Enterprise · Standard · NYC→LON 3n ×2 | Sure Thing −1.68 pts | Adoption Nudge | none | 25.0 % | 0.56 |
| | 2 | ACC01872 · Enterprise · Standard · SFO→DXB 5n ×3 | Sure Thing −1.61 pts | All-Inclusive | none | 24.2 % | 0.44 |
| 4 Guardrail stress | 1 | ACC02139 · Mid-Market · Strict · NYC→TYO 9n ×8 · \$6.4k left | Persuadable +2.79 pts | All-Inclusive | 8.5 % | 19.7 % | 0.26 |
| | 2 | ACC01201 · Mid-Market · Strict · LON→SIN 10n ×10 · \$8.2k left | Persuadable +3.01 pts | All-Inclusive | 8.6 % | 15.0 % | 0.20 |
| 5 Online learning loop | 1 (books + adopts ×50) | ACC01625 · Mid-Market · Strict · NYC→LON 4n ×3 | Persuadable +3.63 pts | Budget Saver | 14.5 % | 13.4 % | 0.74 |
| | 2 (declines ×50) | ACC00477 · Mid-Market · Standard · PAR→DXB 3n ×2 | Sure Thing −0.75 pts | All-Inclusive | none | 27.1 % | 0.58 |

What each flow demonstrates, with the stage metrics behind it:

1. **Cold-start SMB.** Both accounts have sparsity ≥ 0.99 (almost no telemetry). The bandit still returns a non-control arm; its posterior is **not** wider than for dense accounts (mean σ 0.085, the lowest of the five flows), so telemetry sparsity does not by itself trigger extra exploration in this run. Example 2 also shows Stage 1 widening the search: no bundle fits \$628, so the engine returns over-budget options **with an explicit note** (720 valid combinations) and the 15 % discount is clamped to a 12.2 % margin.
2. **Persuadable.** Composite uplift is positive and large, the gate is open, and the applied discount stays in the 8–15 % band (8.0 % and 13.6 %). Stage 2 lifts P(book) after discounting (e.g. 0.70 for the best bundle); margins stay at 16–20 %.
3. **Sure Thing.** Composite uplift ≤ 0 → Budget-Saver arm masked (3/4 arms allowed), price at retail parity, margin 24–25 % kept instead of burnt on a hidden discount.
4. **Guardrail stress.** No flight satisfies a Strict policy for either trip, so Stage 1 applies a **surfaced** policy exception ("no flight satisfies Strict policy; policy exception applied … showing policy exceptions for approval"). Every priced bundle still clears the 12 % floor; mean posterior std is 3–5× higher than in dense flows (0.32 / 0.54 vs ≈ 0.1), so these cases are marked as uncertain.
5. **Online learning.** The booking+adoption event yields reward 7.79/event (margin + 1.5 adoption + 20 × predicted lift); after 50 replays the chosen arm's posterior mean rises 2.72 → 3.01 and its std shrinks. The decline yields reward −0.15; the mean falls 0.518 → 0.502. Std shrinkage is small (≈ 1–3 %) because the offline posterior is already built from ~42k events, which is the honest picture, not a demo artefact.

**Overall scorecard** (shown at the top of the tab): 50/50 flow checks · min net margin across all flows 12.2 % (floor 12 %) ·
best-policy DR value 2.40 vs logging 2.06 (**+16.6 %**; oracle 2.52) · 0 margin-floor / 0 discount-range violations across 180 audited bundles ·
benchmark latency mean 269 ms / p95 290 ms (flow runs through the live API ≈ 390 ms mean: ten different accounts, Chromium and CUDA warm-up share the machine) · plus the stage-model table
(Stage 1 AUC 0.679/0.662/0.639 · DCNv2 AUC 0.73, margin MAE 0.011 · CATE Spearman 0.95 (NDR) / 0.10 (adoption) · Qini 94 % of oracle ·
cold-start regret 6,391 / 3,421 / 4,049 / 3,156 for random / ε-greedy / LinUCB / Neural-TS).

## Streamlit screenshots (`outputs/screenshots/`)

| Tab | Screenshot |
|---|---|
| 1 · Live Bundle Concierge | `tab1_bundle_concierge.png`, `tab1_feedback_update.png` |
| 2 · Causal Uplift & NDR | `tab2_causal_uplift.png` |
| 3 · Bandit & Sparse Telemetry Lab | `tab3_bandit_lab.png` |
| 4 · OPE & Margin Guardrails | `tab4_ope_margin.png` |
| 5 · VLM Diagnostics & Telemetry | `tab5_vlm_telemetry.png` |
| 6 · End-to-End Flows | `tab6_flow_cold_start.png`, `tab6_flow_persuadable.png`, `tab6_flow_sure_thing.png`, `tab6_flow_guardrails.png`, `tab6_flow_learning.png` |

![End-to-end flows: Sure Thing](outputs/screenshots/tab6_flow_sure_thing.png)
![End-to-end flows: online learning](outputs/screenshots/tab6_flow_learning.png)

## Presentation (`presentation/`)

`presentation/B2B_Contextual_Bundling_NBA_Engine.pptx` (57 slides, PDF copy alongside) covers the high-level documentation, the detailed
stage-by-stage flow, every model and a side-by-side comparison across the flows, overall / flow-level / stage-level metrics, the five
scenario stories told with the Streamlit screenshots, and an appendix (API, formulas, configuration, verification, layout) plus a glossary
with domain terms, ML terms and abbreviations. All numbers come from `outputs/metrics.json` and `GET /api/v1/flows`.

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
src/services/                 bundling_engine (orchestrator), flows (end-to-end scenarios), qwen_client
src/api/                      app (Flask + Flasgger + CORS + JSON logs), routes
src/ui/streamlit_app.py       6-tab command center (talks only to the Flask API)
tests/                        test_pipeline.py (18 tests), test_e2e_playwright.py
```
