# Marketplace Dynamic Feed Ranking (GPU)

A GPU-accelerated, end-to-end **dynamic feed ranker for a two-sided marketplace** (lodging, local experiences and delivery). It balances **demand-side affinity** against **supply-side constraints**: real-time inventory liquidity, H3 geography, seller exposure fairness (Lagrangian pacing + cold-start boost), cancellation risk and net margin / GMV. It ships with a Flask API, a 6-tab Streamlit control tower, and a local **Qwen3-VL** merchandising co-pilot.

Everything it produces (data, checkpoints, FAISS index, metrics, plots, screenshots, logs) is written to `outputs/`.

```bash
bash run_e2e.sh      # install -> verify CUDA/FAISS -> data -> train -> pytest -> API+UI -> Playwright -> cleanup
```

## Architecture

```mermaid
flowchart LR
  subgraph Data["Synthetic marketplace (outputs/data)"]
    U[2,500 users] --- L[1,200 listings + card images] --- I[60k logged impressions<br/>position-biased]
  end
  Req[/"POST /api/v1/rank<br/>user, metro, context, weights"/] --> S1
  subgraph S1["Stage 1 - Geo + ANN retrieval"]
    G["H3 k-ring / metro mask<br/>inventory > 0"] --> F["Two-tower user embedding<br/>FAISS (GPU if available) top-200"]
  end
  S1 --> S2["Stage 2 - PLE ranker (CUDA, AMP)<br/>pCTR pCVR pCancel E[GMV] pRepeat<br/>PAL position tower: training only"]
  S2 --> S3["Stage 3 - Utility<br/>margin, GMV, cancel risk, friction"]
  S3 --> S4
  subgraph S4["Stage 4 - Constrained re-ranker (torch GPU)"]
    A["Lagrangian fairness mu_s<br/>+ cold-start boost"] --> B["Liquidity: distressed &lt;48h boost<br/>scarcity throttle"] --> C["Greedy DPP / MMR diversity"] --> D["GSP sponsored slots<br/>quality + CVR guardrail"]
  end
  S4 --> Out[/"Ranked feed, waterfall counts,<br/>decomposed scores, stage latency"/]
  Out --> UI["Streamlit Control Tower (5 tabs)"]
  LLM["Qwen3-VL (LM Studio :1234)<br/>mock fallback if unreachable"] <--> API["Flask + Flasgger /apidocs"]
  API --> UI
  Req -.-> API
```

| Stage | File | GPU usage |
|---|---|---|
| 1 Geo + retrieval | `src/models/two_tower.py` | two-tower on CUDA (AMP), geo mask as GPU bool tensor, FAISS-GPU → FAISS-CPU → torch-CUDA exact fallback |
| 2 Multi-objective ranker | `src/models/ple_ranker.py` | PLE with 5 heads, bf16 autocast, `torch.compile` when Triton is available |
| 3 Utility | `src/ranking/utility.py` | vectorised torch tensors |
| 4 Constrained re-rank | `src/ranking/constrained_reranker.py` | dual updates, similarity matrices, DPP on GPU tensors |
| Orchestration | `src/ranking/pipeline.py` | per-stage CUDA-synchronised latency telemetry, per-stage metrics (`detail=True`) |
| Worked flows | `src/ranking/flows.py` | 4 flows × 2 examples, three policies each, metrics at every stage |

## Mathematical formulation

**Value utility** (each term is max-abs scaled per request so weights are comparable):

$$U(u,i)=w_{ctr}\,p_{CTR}+w_{margin}\,p_{CVR}(1-p_{Cancel})\,NM_i+w_{gmv}\,p_{CVR}\,\mathbb{E}[GMV_i]+w_{repeat}\,p_{Repeat}-\lambda_{eta}\,F_i$$

$$NM_i=\mathbb{E}[GMV_i]\cdot \text{TakeRate}_i-\text{Subsidy}_i-\text{FulfillmentCost}_i$$

`F_i` is a friction penalty built from ETA, surge and the seller's cancellation rate (`src/utils/h3_geo.py`).

**Seller-exposure floors via Lagrangian duals.** For each seller $s$ with target exposure share $\tau_s$ and trailing share $\hat e_s$ (an EMA over served feeds, position-weighted):

$$\mu_s \leftarrow \operatorname{clip}\!\Big(\mu_s+\eta\,\frac{\tau_s-\hat e_s}{\tau_s},\;0,\;\mu_{cap}\Big),\qquad
\text{fairness\_bonus}_s=\kappa\,(\beta\,\mu_s+\gamma\,\mathbb{1}[\text{cold-start}_s])$$

where $\kappa$ is the `fairness_strength` slider. Under-exposed sellers' multipliers grow; sellers meeting their floor decay to 0.

**Liquidity.** `liquidity_bonus = boost · scale · urgency(hours) · 1[hours<48 ∧ inventory>0]`; a scarcity penalty applies when `inventory = 1` and the seller is over its exposure quota.

**Diversity.** Fast-greedy DPP MAP (Chen et al., 2018) with kernel $L=\operatorname{diag}(q)\,[(1-\lambda)I+\lambda S]\,\operatorname{diag}(q)$, $q_i=\exp(\gamma z_i)$, where $S$ is the category / price-tier / H3-sub-zone similarity. $\lambda=0$ reduces exactly to score ordering (unit-tested). An MMR variant is included.

**Sponsored slots.** GSP auction on `bid × pCTR`, restricted to ads passing `pCVR ≥ floor` and a quality-percentile floor. The winner pays the minimum CPC that holds its rank. Ads fill slots 3 and 8.

**Position bias (PAL).** Training uses $P(\text{click})=\sigma(e_{slot})\cdot\sigma(r_{user,item})$. Only the relevance logit $r$ is used at inference, so the position tower is dropped. CVR uses an ESMM-style `pCTCVR` term plus a click-conditional term.

## Quick start

```bash
bash run_e2e.sh                      # everything, unattended (~6 min on an RTX 3090)

# or step by step
python -m src.data.generate_marketplace_data --force
python -m src.models.train           # also writes policy / Pareto / fairness / latency reports
python -m pytest tests/test_pipeline.py -q
python -m src.api.app                # http://127.0.0.1:5000/apidocs
streamlit run src/ui/streamlit_app.py
python tests/verify_ui_playwright.py
```

Requirements: Python ≥ 3.11 (the script creates `.venv`). On Windows use Git Bash; on Linux/WSL the script also tries `faiss-gpu-cu12`.

## API examples

```bash
curl -s localhost:5000/health | jq

curl -s -X POST localhost:5000/api/v1/rank -H 'Content-Type: application/json' -d '{
  "user_id": 5, "metro": "Miami", "hour": 19, "lead_days": 2,
  "weights": {"w_margin": 0.5, "w_gmv": 0.3, "fairness_strength": 0.8, "liquidity_boost": 0.6, "diversity_lambda": 0.4}
}' | jq '.waterfall, .latency_ms, .items[0]'

curl -s -X POST localhost:5000/api/v1/simulate_policy -H 'Content-Type: application/json' \
  -d '{"n_sessions": 500}' | jq '.policies'

curl -s -X POST localhost:5000/api/v1/llm/audit_feed -H 'Content-Type: application/json' -d '{
  "mode": "policy_from_text", "dry_run": true,
  "goal": "Maximize weekend hotel fill rate in Miami without hurting cancellation rate"}' | jq

curl -s -X POST localhost:5000/api/v1/llm/audit_feed -H 'Content-Type: application/json' \
  -d '{"mode": "listing_vlm", "listing_id": 3, "use_image": true}' | jq
curl -s -X POST localhost:5000/api/v1/llm/audit_feed -H 'Content-Type: application/json' \
  -d '{"mode": "explain", "user_id": 5}' | jq '.explanations[0]'
```

Flows: `GET /api/v1/flows` lists the worked flows; `POST /api/v1/flow` runs one example (`{"flow_id": "cold_start", "example_index": 1}`, or a custom `user_id` + context) and returns per-stage metrics plus expected outcomes for three policies.

Other routes: `GET /api/v1/meta`, `GET /api/v1/reports/<pareto|fairness|latency|policy_sim|metrics|…>`, `GET /api/v1/listing/<id>` and `/image`. Invalid input returns HTTP 400 with the validation errors.

## Running with qwen3-vl-30b-a3b-instruct

1. In **LM Studio**, load `qwen3-vl-30b-a3b-instruct` and start the local server (default `http://127.0.0.1:1234`). Any OpenAI-compatible server works, for example `vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct --port 8000`.
2. Point the app at it. The client appends `/v1` automatically.
   ```bash
   export LOCAL_LLM_BASE_URL=http://127.0.0.1:1234
   export LOCAL_LLM_MODEL=qwen3-vl-30b-a3b-instruct
   ```
3. `/health` reports `llm.mode = "live"`. If the endpoint is unreachable (1 s probe, cached 30 s), the client switches to a **deterministic mock**: image-statistics quality tags, templated audits built from the real score decomposition, and keyword-to-weight mapping. Tests and offline runs never block. Every LLM response carries a `llm`/`mode` field so you can see which path served it.

Workflows: (1) multimodal listing quality and cold-start priors from the card image plus description; (2) a ranking auditor that explains boosts and throttles, and a policy co-pilot that turns a natural-language goal into clamped JSON weights, with an optional simulator dry-run.

> The 30B model and the rankers won't comfortably share one 24 GB card at bf16. Run it quantized, on another machine, or let the mock cover it.

## Results (from `outputs/models/metrics.json`, seed 42)

Test split: 6,000 impressions (days ≥ 54); train 48,000 / val 6,000.

| Task | Metric | Value |
|---|---|---|
| pCTR (position-aware, observed) | AUC / ECE | 0.759 / 0.010 |
| pCVR \| click | AUC | 0.635 |
| pCancel \| booking | AUC (Platt-calibrated logloss 0.452) | 0.755 |
| pRepeat \| completed | AUC | 0.724 |
| E[GMV] | R² on log-GMV | 0.802 |
| Retrieval | Recall@20 / @50 / @200 | 0.160 / 0.316 / 0.688 (popularity: 0.130 / 0.300 / 0.687) |

cancel and repeat are evaluated on only 159 and 124 rows, so treat them as noisy.

**Position debiasing.** Spearman of the inference-time pCTR against the true P(click | examined): PAL 0.742 vs position-blind 0.723. This is a real but modest gain. It only became identifiable after I added 30% randomised-order exploration sessions to the logged data. With the purely biased log, PAL and the naive model were indistinguishable.

**Policy simulation** (500 sessions × traffic scale 12; ranking uses the learned models, outcomes use the data-generating funnel with position-dependent examination and inventory depletion):

| Policy | GMV | Net margin | Cancel rate | Fill rate | Distressed fill | Exposure Gini | Cold-start share |
|---|---|---|---|---|---|---|---|
| Pure relevance | $800.7k | $84.7k | 0.279 | 0.530 | 0.592 | **0.429** | 0.118 |
| Margin-only | $759.9k | **$99.7k** | 0.267 | 0.287 | 0.356 | 0.724 | 0.283 |
| Balanced constrained | **$824.6k** | $96.5k | 0.269 | 0.434 | 0.543 | 0.494 | 0.281 |

Balanced gives the best GMV and 14% more net margin than pure relevance, and 2.4× the cold-start exposure. It does **not** win everywhere: pure relevance has a lower overall exposure Gini (0.429 vs 0.494) and a higher fill rate. The constraints trade those against margin and cold-start exposure; the Pareto tab shows the full frontier across 12 presets.

**Latency** (per request, 300 requests, FAISS-CPU backend on this machine, p50 / p95 ms): Stage 1 geo+ANN 2.8 / 4.8 (the index search alone is 0.10 / 0.11), Stage 2 PLE 7.9 / 10.7, Stage 3 utility 1.0 / 1.8, Stage 4 re-rank 6.0 / 8.5, response assembly 3.0 / 4.1. **Total 21.4 / 27.8 ms.**

## End-to-end flows (Streamlit tab 6)

Tab **6 · End-to-End Flows** pushes concrete requests through all four stages and shows the metrics measured at each one. The **Overview** sub-tab has the system diagram annotated with live metrics, an overall scorecard and the index of examples. Each of the four **Flow** sub-tabs has **two worked examples** (different persona, metro and context). For every example it shows:

1. the stage-1 funnel (catalog → geo → in stock → retrieved → ranked);
2. a metrics table for each stage (ANN backend and scores, mean/p90 pCTR / pCVR / pCancel / E[GMV], utility and net margin, fairness / liquidity bonuses, ads and guardrail rejections, diversity, rank shift, stage latency);
3. oracle expected outcomes per 1,000 identical sessions for Pure relevance vs Margin-only vs Balanced;
4. the top-5 constrained feed with badges and the shift from the relevance rank.

All numbers below come from `outputs/reports/flows.json` (written by `src/ranking/flows.py`; dual state frozen, so they are deterministic). They are single-request illustrations, **not** averages. Balanced does not dominate in every example: the tables show where it gives up GMV for margin, cold-start exposure or distressed-inventory sales.

| Overview | Flow 1 — distressed stay |
|---|---|
| ![overview](outputs/screenshots/tab6_flows_overview.png) | ![flow1](outputs/screenshots/tab6_flow1_distressed_stay.png) |
| **Flow 2 — cold-start** | **Flow 3 — margin vs cancel** |
| ![flow2](outputs/screenshots/tab6_flow2_cold_start.png) | ![flow3](outputs/screenshots/tab6_flow3_margin_cancel.png) |
| **Flow 4 — dinner & ads** | |
| ![flow4](outputs/screenshots/tab6_flow4_dinner_ads.png) | |

<!-- FLOWS:START -->

#### Flow 1 · Last-minute stay with distressed inventory
_A traveller searches a few hours before check-in. Rooms expiring in <48 h are perishable revenue: Stage 4 lifts them when they are still relevant._

**A · Miami budget traveller, tonight** — user 9 (budget), Miami, hour 20, lead 0.5 d, levers `{'liquidity_boost': 1.0, 'fairness_strength': 0.3}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 163 → in stock 163 → retrieved 163; backend `faiss-cpu`; 5.9 ms |
| 2 PLE | mean pCTR 0.384, pCVR 0.228, pCancel 0.198 (p90 0.462), E[GMV] $369; 25.8 ms |
| 3 Utility | mean U 0.439 (max 1.114), mean net margin $50.5, negative-margin share 18%; 3.1 ms |
| 4 Re-rank | cold-start in feed 4, distressed 7, ads 2 (guardrail rejected 18), top-10 overlap with relevance 0/10, diversity 0.71 vs 0.69; 16.2 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | $100,966 | $1,250 | 0.202 | 213.3 | 47.8 | $0 |
| Margin-only | $132,924 | $23,211 | 0.159 | 1.9 | 110.3 | $0 |
| Balanced (constrained) | $187,215 | $26,153 | 0.207 | 309.8 | 198.8 | $822 |

**B · San Francisco luxury guest, tomorrow** — user 24 (luxury), San Francisco, hour 17, lead 1 d, levers `{'liquidity_boost': 0.9}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 194 → in stock 194 → retrieved 194; backend `faiss-cpu`; 8.8 ms |
| 2 PLE | mean pCTR 0.336, pCVR 0.219, pCancel 0.269 (p90 0.467), E[GMV] $266; 22.6 ms |
| 3 Utility | mean U 0.327 (max 1.224), mean net margin $29.7, negative-margin share 13%; 1.8 ms |
| 4 Re-rank | cold-start in feed 9, distressed 7, ads 2 (guardrail rejected 18), top-10 overlap with relevance 5/10, diversity 0.66 vs 0.65; 16.2 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | $1,037,347 | $149,413 | 0.165 | 737.5 | 280.4 | $0 |
| Margin-only | $865,465 | $161,993 | 0.162 | 506.7 | 679.5 | $0 |
| Balanced (constrained) | $898,670 | $149,846 | 0.156 | 809.5 | 785.2 | $671 |

#### Flow 2 · Cold-start seller discovery (Lagrangian fairness)
_New sellers have no interaction history. Dual multipliers mu_s plus a cold-start prior give them exposure that pure relevance never would._

**A · Austin mid-tier user, fairness 1.0** — user 7 (mid), Austin, hour 13, lead 5 d, levers `{'fairness_strength': 1.0}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 236 → in stock 236 → retrieved 200; backend `faiss-cpu`; 5.2 ms |
| 2 PLE | mean pCTR 0.346, pCVR 0.179, pCancel 0.350 (p90 0.525), E[GMV] $275; 21.1 ms |
| 3 Utility | mean U 0.258 (max 1.191), mean net margin $33.4, negative-margin share 20%; 4.9 ms |
| 4 Re-rank | cold-start in feed 14, distressed 4, ads 2 (guardrail rejected 17), top-10 overlap with relevance 4/10, diversity 0.71 vs 0.70; 18.3 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | $508,749 | $49,967 | 0.236 | 232.6 | 103.2 | $0 |
| Margin-only | $365,157 | $68,133 | 0.268 | 239.3 | 589.7 | $0 |
| Balanced (constrained) | $378,703 | $60,849 | 0.254 | 282.9 | 649.5 | $705 |

**B · New York budget user, fairness 0.9** — user 3 (budget), New York, hour 21, lead 7 d, levers `{'fairness_strength': 0.9}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 168 → in stock 168 → retrieved 168; backend `faiss-cpu`; 6.2 ms |
| 2 PLE | mean pCTR 0.334, pCVR 0.209, pCancel 0.194 (p90 0.513), E[GMV] $568; 23.8 ms |
| 3 Utility | mean U 0.360 (max 1.081), mean net margin $84.6, negative-margin share 5%; 2.1 ms |
| 4 Re-rank | cold-start in feed 8, distressed 3, ads 2 (guardrail rejected 18), top-10 overlap with relevance 2/10, diversity 0.72 vs 0.69; 17.2 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | $128,240 | $16,767 | 0.227 | 537.9 | 44.6 | $0 |
| Margin-only | $178,941 | $32,742 | 0.180 | 109.0 | 205.5 | $0 |
| Balanced (constrained) | $211,734 | $36,863 | 0.200 | 336.9 | 385.3 | $829 |

#### Flow 3 · Margin vs cancellation-risk trade-off
_Margin-heavy weights favour high take-rate sellers; the pCancel factor and friction penalty keep flaky sellers from taking over._

**A · New York luxury guest, margin 0.8 + friction 0.6** — user 38 (luxury), New York, hour 19, lead 10 d, levers `{'w_margin': 0.8, 'w_gmv': 0.1, 'lambda_eta': 0.6}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 242 → in stock 242 → retrieved 200; backend `faiss-cpu`; 5.7 ms |
| 2 PLE | mean pCTR 0.385, pCVR 0.228, pCancel 0.320 (p90 0.513), E[GMV] $251; 21.3 ms |
| 3 Utility | mean U 0.119 (max 0.921), mean net margin $28.3, negative-margin share 18%; 2.5 ms |
| 4 Re-rank | cold-start in feed 9, distressed 5, ads 2 (guardrail rejected 17), top-10 overlap with relevance 5/10, diversity 0.60 vs 0.58; 16.0 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | $706,386 | $78,030 | 0.374 | 330.8 | 478.1 | $0 |
| Margin-only | $498,383 | $88,709 | 0.285 | 133.0 | 359.1 | $0 |
| Balanced (constrained) | $563,105 | $81,035 | 0.322 | 197.7 | 747.9 | $1,235 |

**B · Miami mid-tier guest, margin 0.8** — user 8 (mid), Miami, hour 15, lead 4 d, levers `{'w_margin': 0.8, 'w_gmv': 0.1}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 171 → in stock 171 → retrieved 171; backend `faiss-cpu`; 5.7 ms |
| 2 PLE | mean pCTR 0.380, pCVR 0.245, pCancel 0.161 (p90 0.426), E[GMV] $179; 23.4 ms |
| 3 Utility | mean U 0.375 (max 1.344), mean net margin $15.0, negative-margin share 37%; 2.9 ms |
| 4 Re-rank | cold-start in feed 6, distressed 2, ads 2 (guardrail rejected 14), top-10 overlap with relevance 1/10, diversity 0.67 vs 0.67; 18.1 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | $143,621 | $11,442 | 0.235 | 447.5 | 49.2 | $0 |
| Margin-only | $241,238 | $39,563 | 0.172 | 8.0 | 152.7 | $0 |
| Balanced (constrained) | $241,960 | $36,398 | 0.171 | 8.5 | 246.8 | $683 |

#### Flow 4 · Dinner-time delivery with sponsored slots (GSP + diversity)
_Dining feeds are repetitive. DPP diversity spreads categories and price tiers, and the GSP auction fills slots 3 and 8 only with ads that pass the quality/CVR guardrail._

**A · San Francisco diner, Friday 19:00** — user 5 (mid), San Francisco, hour 19, lead 0 d, levers `{'diversity_lambda': 0.9}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 185 → in stock 185 → retrieved 185; backend `faiss-cpu`; 6.3 ms |
| 2 PLE | mean pCTR 0.338, pCVR 0.158, pCancel 0.256 (p90 0.493), E[GMV] $306; 23.0 ms |
| 3 Utility | mean U 0.295 (max 0.989), mean net margin $35.8, negative-margin share 11%; 2.3 ms |
| 4 Re-rank | cold-start in feed 7, distressed 8, ads 2 (guardrail rejected 15), top-10 overlap with relevance 5/10, diversity 0.81 vs 0.80; 17.9 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | $126,208 | $14,875 | 0.145 | 858.5 | 44.9 | $0 |
| Margin-only | $351,591 | $58,703 | 0.117 | 206.6 | 233.8 | $0 |
| Balanced (constrained) | $324,523 | $47,260 | 0.115 | 509.8 | 285.0 | $675 |

**B · Austin lunch order, 12:30** — user 14 (budget), Austin, hour 12.5, lead 0 d, levers `{'diversity_lambda': 0.9}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 267 → in stock 267 → retrieved 200; backend `faiss-cpu`; 10.0 ms |
| 2 PLE | mean pCTR 0.453, pCVR 0.208, pCancel 0.309 (p90 0.513), E[GMV] $192; 25.6 ms |
| 3 Utility | mean U 0.303 (max 0.977), mean net margin $18.8, negative-margin share 30%; 3.2 ms |
| 4 Re-rank | cold-start in feed 7, distressed 6, ads 2 (guardrail rejected 20), top-10 overlap with relevance 1/10, diversity 0.71 vs 0.70; 18.3 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | $208,789 | $12,335 | 0.121 | 298.4 | 78.4 | $0 |
| Margin-only | $188,839 | $27,442 | 0.187 | 232.9 | 321.2 | $0 |
| Balanced (constrained) | $233,742 | $26,383 | 0.198 | 499.0 | 354.8 | $859 |

<!-- FLOWS:END -->

### All Streamlit tabs

![tab1](outputs/screenshots/tab1_live_feed_simulator.png)
![tab2](outputs/screenshots/tab2_pareto_tradeoff.png)
![tab3](outputs/screenshots/tab3_model_diagnostics_gpu.png)
![tab4](outputs/screenshots/tab4_liquidity_fairness.png)
![tab5](outputs/screenshots/tab5_vlm_copilot.png)

## Honest notes and limitations

- **FAISS-GPU was not exercised here.** The Windows pip ecosystem has no `faiss-gpu` wheel, so this run used `faiss-cpu`. The GPU path (`StandardGpuResources`, flat index on GPU with exhaustive-search-then-prefilter) is implemented but untested on this machine; on Linux/WSL `run_e2e.sh` tries `faiss-gpu-cu12`. The <15 ms retrieval target is met on the CPU backend (index search 0.1 ms, Stage 1 total 2.8 ms p50) because the corpus is only 1,200 listings.
- **CuPy is not used.** The DPP/MMR similarity and dual updates use torch GPU tensors, which the spec allows.
- **The two-tower is only modestly better than popularity.** Per-metro corpora are about 300 listings, so Recall@200 is dominated by corpus size. Recall@20 is the more informative number (0.160 vs 0.130).
- **`torch.compile` is skipped on Windows** (no Triton) and runs eager; it is enabled automatically on Linux.
- **All data is synthetic.** Label rates (CTR ≈ 12%, cancel|book ≈ 27%) were tuned so the funnel has enough positives for 160-ish cancels in the test split; they are not calibrated to any real marketplace. The simulator's "oracle" outcomes come from the same generative model that produced the training data, so the policy comparison shows relative trade-offs, not production lift.
- Calibration is Platt scaling (logistic on the logit), chosen over isotonic because isotonic overfit on the ~100-row validation positives.

## Repository layout

```
config/settings.yaml        all sizes, seeds, weights, ports, LLM endpoint
src/utils/                  device.py, h3_geo.py, llm_client.py
src/data/                   generate_marketplace_data.py, feature_store.py
src/models/                 two_tower.py, ple_ranker.py, train.py, calibration.py
src/ranking/                utility.py, constrained_reranker.py, pipeline.py, reports.py, flows.py
src/api/app.py              Flask + Flasgger
src/ui/streamlit_app.py     5-tab control tower
tests/                      test_pipeline.py (36 tests), verify_ui_playwright.py
outputs/                    data/, models/, plots/, reports/, screenshots/, logs/  (git-ignored)
```

`reports.py` and `flows.py` are additions to the specified layout: they produce the policy comparison, Pareto sweep, fairness / dual-convergence, latency and worked-flow artifacts that `train.py` calls at the end.
