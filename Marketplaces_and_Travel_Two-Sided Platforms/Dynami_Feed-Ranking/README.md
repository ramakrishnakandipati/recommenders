# Marketplace Dynamic Feed Ranking (GPU)

A GPU-accelerated, end-to-end **dynamic feed ranker for a two-sided marketplace** (lodging, local experiences and delivery). It balances **demand-side affinity** against **supply-side constraints**: real-time inventory liquidity, H3 geography, seller exposure fairness (Lagrangian pacing + cold-start boost), cancellation risk and net margin / GMV. It ships with a Flask API, a 6-tab Streamlit control tower, and a local **Qwen3-VL** merchandising co-pilot.

Everything it produces (data, checkpoints, FAISS index, metrics, plots, screenshots, logs) is written to `outputs/`.

```bash
bash run_e2e.sh      # install -> verify CUDA/FAISS -> data -> train -> pytest -> API+UI -> Playwright -> cleanup
```

## Architecture

### 1. System context

Who talks to what. The ranker is a library behind a Flask API; the Streamlit control tower and the Qwen3-VL co-pilot are both clients of that API, and every artifact lands in `outputs/`.

```mermaid
flowchart LR
  subgraph Offline["Offline (run_e2e.sh)"]
    GEN["Synthetic data generator<br/>users, listings, images, impressions"] --> TRAIN["Training<br/>two-tower, PLE + PAL, calibrators"]
    TRAIN --> ART[("outputs/models<br/>.pt, FAISS index, metrics.json")]
    TRAIN --> REP["Reports<br/>policy sim, Pareto, fairness, latency, flows"]
  end
  subgraph Online["Online serving"]
    API["Flask + Flasgger<br/>/api/v1/rank, /simulate_policy, /flow, /llm/audit_feed"]
    PIPE["FeedPipeline<br/>4 stages on CUDA"]
    API --> PIPE
    PIPE --> ART
  end
  UI["Streamlit control tower<br/>6 tabs"] --> API
  LLM["Qwen3-VL via LM Studio :1234<br/>mock fallback"] <--> API
  REP --> UI
  PW["Playwright UI check<br/>screenshots"] --> UI
```

### 2. Online request path (four stages)

```mermaid
flowchart LR
  Req[/"POST /api/v1/rank<br/>user, metro or H3 cell, hour, lead days, weights"/] --> S1
  subgraph S1["Stage 1 - Geo + ANN retrieval"]
    G["H3 k-ring / metro mask<br/>inventory above 0"] --> F["Two-tower user embedding<br/>FAISS top-200"]
  end
  S1 --> S2["Stage 2 - PLE ranker (CUDA, bf16)<br/>pCTR pCVR pCancel E[GMV] pRepeat<br/>PAL position tower: training only"]
  S2 --> S3["Stage 3 - Value utility<br/>margin, GMV, cancel risk, friction"]
  S3 --> S4
  subgraph S4["Stage 4 - Constrained re-ranker (torch GPU)"]
    A["Lagrangian fairness mu_s<br/>+ cold-start boost"] --> B["Liquidity: distressed under 48h<br/>scarcity throttle"] --> C["Greedy DPP / MMR diversity"] --> D["GSP sponsored slots 3 and 8<br/>quality + CVR guardrail"]
  end
  S4 --> Out[/"Ranked feed + waterfall counts<br/>decomposed scores + stage latency"/]
```

### 3. Request sequence

```mermaid
sequenceDiagram
  autonumber
  participant C as Client (UI / curl)
  participant A as Flask API
  participant P as FeedPipeline
  participant G as GPU (torch)
  participant X as FAISS index
  C->>A: POST /api/v1/rank {user, context, weights}
  A->>A: validate (400 on bad input), request id
  A->>P: rank(RankRequest)
  P->>G: geo + stock boolean mask
  P->>G: user tower embedding
  P->>X: search top-200 (inner product)
  P->>G: PLE forward (5 heads, bf16)
  P->>G: utility, duals, liquidity, DPP, GSP
  P-->>A: feed, waterfall, scores, stage latency
  A-->>C: JSON response
```

### 4. Offline lifecycle

```mermaid
flowchart LR
  E["1 Env check<br/>CUDA, FAISS, LLM"] --> D["2 Generate data<br/>parquet + images"]
  D --> T1["3a Train two-tower<br/>InfoNCE + logQ"]
  T1 --> IDX["3b Build FAISS index"]
  D --> T2["3c Train PLE + PAL<br/>and position-blind PLE"]
  T2 --> CAL["3d Platt calibrators"]
  IDX --> RP["4 Reports + 4 flows"]
  CAL --> RP
  RP --> TS["5 pytest (36)"]
  TS --> SV["6 Serve API + UI"]
  SV --> PW["7 Playwright 10 views<br/>screenshots"]
```

### 5. Data model

```mermaid
erDiagram
  USER ||--o{ IMPRESSION : sees
  LISTING ||--o{ IMPRESSION : "shown in"
  USER {
    int user_id
    string tier
    string home_metro
    float repeat_propensity
  }
  LISTING {
    int listing_id
    string category
    float base_price
    float take_rate
    float subsidy
    int inventory
    float hours_to_expiry
    bool cold_start
    float latent_quality
  }
  IMPRESSION {
    int session
    int slot
    bool click
    bool book
    bool cancel
    float gmv
    bool repeat
  }
```

### Component map

| Stage | File | GPU usage |
|---|---|---|
| 1 Geo + retrieval | `src/models/two_tower.py` | two-tower on CUDA (AMP), geo mask as GPU bool tensor, FAISS-GPU, then FAISS-CPU, then torch-CUDA exact fallback |
| 2 Multi-objective ranker | `src/models/ple_ranker.py` | PLE with 5 heads, bf16 autocast, `torch.compile` when Triton is available |
| 3 Utility | `src/ranking/utility.py` | vectorised torch tensors |
| 4 Constrained re-rank | `src/ranking/constrained_reranker.py` | dual updates, similarity matrices, DPP on GPU tensors |
| Orchestration | `src/ranking/pipeline.py` | per-stage CUDA-synchronised latency telemetry, per-stage metrics (`detail=True`) |
| Worked flows | `src/ranking/flows.py` | 4 flows x 2 examples, three policies each, metrics at every stage |
| Model comparison | `src/models/model_comparison.py` | baselines and VLM comparison, writes `outputs/reports/model_comparison.json` |

## Stage-by-stage flows

Each stage states its **inputs, the steps it runs, its outputs, and the metrics that show it is healthy**. The same four stages appear in the API response (`stage_metrics`) and in Streamlit tab 6.

### Stage 1 - Geo filter and ANN retrieval

```mermaid
flowchart TD
  R[/"Request: user, metro or H3 cell"/] --> K{"Category type"}
  K -->|"stays"| M["Mask = listings in the destination metro"]
  K -->|"dining / delivery"| H["Mask = listings within H3 k-ring (k = 8) of the user cell"]
  M --> V["AND inventory above 0"]
  H --> V
  V --> E["User tower: user + context to a 64-d unit vector"]
  E --> S["FAISS inner-product search, top-200 inside the mask"]
  S --> O[/"Candidate ids + ANN scores + waterfall counts"/]
```

1. **Hard feasibility first.** A boolean mask on the GPU removes listings that are out of market or out of stock before any scoring, so later stages never recommend something unbookable.
2. **Embed the user.** The user tower sees the profile and request context and returns a 64-d L2-normalised vector.
3. **Search.** FAISS returns the top-200 by inner product inside the mask. With about 160-270 survivors per request in the worked flows, retrieval keeps nearly all of them.
4. **Output** the candidate list, ANN scores and the waterfall (catalog, after geo, in stock, retrieved).

*Health metrics:* Recall@k against held-out clicks, index latency, and how many clicks the geo filter makes unreachable (30% of logged test clicks).

### Stage 2 - PLE multi-task ranking with PAL

```mermaid
flowchart LR
  X["27 numeric + 7 categorical features<br/>user, listing, supply, context"] --> PR["Shared projection 64-d"]
  PR --> CGC["2 CGC layers<br/>2 shared experts + 2 experts per task<br/>per-task gate"]
  CGC --> H1["pCTR"]
  CGC --> H2["pCVR (ESMM)"]
  CGC --> H3["pCancel"]
  CGC --> H4["E[GMV] (log, Huber)"]
  CGC --> H5["pRepeat"]
  POS["Slot embedding"] -.->|"training only"| EX["Examination logit"]
  H1 -.-> MUL["P(click) = P(exam | slot) x P(click | exam)"]
  EX -.-> MUL
```

1. **Encode** numeric features and categorical embeddings into a shared 64-d representation.
2. **Route** through two CGC (customised gate control) layers: shared experts capture common signal, task experts specialise, and each task has its own gate.
3. **Predict** five heads. CVR uses an ESMM-style term so it is trained on all impressions; cancel is trained on bookings; GMV on bookings; repeat on completed bookings.
4. **Debias with PAL.** In training, click probability is split into examination (a function of the slot) times relevance. At inference the slot tower is dropped, so scores reflect relevance, not where the logging policy placed an item.
5. **Calibrate** with Platt scaling on the validation split.

*Health metrics:* AUC per head, logloss, ECE, and the Spearman check against the true P(click | examined).

### Stage 3 - Value utility

```mermaid
flowchart LR
  P["pCTR, pCVR, pCancel, pRepeat, E[GMV]"] --> NM["Net margin = E[GMV] x take rate - subsidy - fulfilment"]
  NM --> SC["Max-abs scale each term per request"]
  P --> SC
  FR["Friction: ETA, surge, seller cancel rate"] --> SC
  SC --> U["Utility = weighted sum of scaled terms - lambda x friction"]
```

1. Compute the **expected net margin** of each candidate from its predicted GMV and unit economics.
2. **Scale** every term by its maximum absolute value in the request, so a weight of 0.3 means the same thing for a \$20 order and a \$500 stay.
3. **Combine** with the five business weights (UI sliders / API `weights`) and subtract the friction penalty.
4. **Return the decomposition** per item, which the API exposes and the VLM auditor explains.

*Health metrics:* utility spread (mean, max, min), share of candidates with negative net margin, mean friction.

### Stage 4 - Constrained re-ranking

```mermaid
flowchart TD
  U[/"Utility scores"/] --> F["Fairness bonus = strength x (0.15 mu_s + 0.25 x cold-start flag)"]
  F --> L["Liquidity: bonus for stock expiring under 48h<br/>scarcity penalty for last unit of an over-quota seller"]
  L --> D["Greedy DPP slot by slot<br/>kernel from quality and similarity"]
  D --> A["GSP auction for slots 3 and 8"]
  A --> G{"Guardrail: pCVR at least 0.01<br/>and quality percentile at least 0.35"}
  G -->|pass| W["Winner pays the minimum CPC to hold its rank"]
  G -->|fail| X["Ad rejected, organic item keeps the slot"]
  W --> OUT[/"20-slot feed with badges and rank shift"/]
  X --> OUT
  OUT --> UP["Update mu_s from trailing exposure (only when update_duals is set)"]
```

1. **Fairness pacing.** Each seller has a dual multiplier `mu_s` that rises while its trailing exposure is below target and decays when met, capped at 3. Cold-start sellers receive an extra prior.
2. **Liquidity.** Inventory expiring within 48 hours gets a bonus scaled by urgency; the last unit of an over-quota seller is throttled.
3. **Diversity.** Greedy DPP picks each slot to maximise quality plus dissimilarity (category, price tier, H3 sub-zone). `diversity_lambda = 0` reproduces score order exactly.
4. **Ads.** A generalised second-price auction fills slots 3 and 8, but only for ads that pass the quality and CVR guardrail.
5. **Learn.** In simulation the duals update from realised exposure; in the API and flows they are frozen unless requested, so results are deterministic.

*Health metrics:* exposure Gini, cold-start share, distressed fill rate, diversity versus top-k by score, ads shown versus rejected, top-10 overlap with the relevance ranking.

### Side path - Qwen3-VL co-pilot

```mermaid
flowchart LR
  IMG["Listing card image + description"] --> Q["Qwen3-VL (LM Studio :1234)"]
  FEED["Ranked feed + score decomposition"] --> Q
  GOAL["PM goal in plain text"] --> Q
  Q --> T["Quality score, tags, visual issues, price tier, CTR/CVR priors"]
  Q --> EXP["Plain-language audit of boosts and throttles"]
  Q --> W["Clamped JSON weights + optional simulator dry-run"]
  Q -.->|"endpoint down (1 s probe)"| MOCK["Deterministic mock"]
```

## Mathematical formulation

**Value utility.** Each term is max-abs scaled per request, so the weights are comparable across requests.

```math
U(u,i) = w_{ctr}\, p_{CTR} + w_{margin}\, p_{CVR}\,(1 - p_{Cancel})\, NM_i + w_{gmv}\, p_{CVR}\, E[GMV_i] + w_{repeat}\, p_{Repeat} - \lambda_{eta}\, F_i
```

```math
NM_i = E[GMV_i] \cdot \mathrm{TakeRate}_i - \mathrm{Subsidy}_i - \mathrm{FulfillmentCost}_i
```

`F_i` is a friction penalty built from ETA, surge and the seller's cancellation rate (`src/utils/h3_geo.py`).

**Seller-exposure floors via Lagrangian duals.** For each seller $s$ with target exposure share $\tau_s$ and trailing share $\hat{e}_s$ (an EMA over served feeds, position-weighted), the multiplier is updated as:

```math
\mu_s \leftarrow \mathrm{clip}\left(\mu_s + \eta\,\frac{\tau_s - \hat{e}_s}{\tau_s},\; 0,\; \mu_{cap}\right)
```

and the score bonus applied in Stage 4 is:

```math
\mathrm{bonus}_s = \kappa\,\left(\beta\,\mu_s + \gamma\, \mathbf{1}[\mathrm{cold\ start}_s]\right)
```

where $\kappa$ is the `fairness_strength` slider. Under-exposed sellers' multipliers grow; sellers meeting their floor decay to 0.

**Liquidity.** `liquidity_bonus = boost * scale * urgency(hours) * 1[hours < 48 and inventory > 0]`. A scarcity penalty applies when `inventory = 1` and the seller is over its exposure quota.

**Diversity.** Fast-greedy DPP MAP (Chen et al., 2018) with kernel:

```math
L = \mathrm{diag}(q)\,\left[(1-\lambda) I + \lambda S\right]\,\mathrm{diag}(q), \qquad q_i = \exp(\gamma z_i)
```

where $S$ is the category / price-tier / H3-sub-zone similarity matrix and $z_i$ is the standardised utility. $\lambda = 0$ reduces exactly to score ordering (unit-tested). An MMR variant is included.

**Sponsored slots.** GSP auction on `bid * pCTR`, restricted to ads passing `pCVR >= floor` and a quality-percentile floor. The winner pays the minimum CPC that holds its rank. Ads fill slots 3 and 8.

**Position bias (PAL).** Training uses:

```math
P(\mathrm{click}) = \sigma(e_{slot}) \cdot \sigma(r_{user,item})
```

Only the relevance logit $r$ is used at inference, so the position tower is dropped. CVR uses an ESMM-style `pCTCVR` term plus a click-conditional term.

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

## Results and model comparison

All numbers are read from `outputs/` (seed 42): `models/metrics.json`, `reports/policy_sim.json`, `pareto.json`, `fairness.json`, `latency.json`, `flows.json` and `model_comparison.json`. Test split: 6,000 impressions (days 54 and later); train 48,000, validation 6,000. Reproduce the comparison with `python -m src.models.model_comparison`.

### Headline metrics

| Task | Metric | Value |
|---|---|---|
| pCTR (position-aware, observed) | AUC / ECE | 0.759 / 0.010 |
| pCTR (relevance only, used at inference) | AUC vs observed clicks | 0.677 |
| pCVR given click | AUC (731 rows) | 0.635 |
| pCancel given booking | AUC (159 rows) | 0.755 |
| pRepeat given completed | AUC (124 rows) | 0.724 |
| E[GMV] | R2 / MAE on log-GMV | 0.802 / 0.454 |
| Retrieval | Recall@20 / @50 / @200 | 0.160 / 0.316 / 0.688 |

Cancel and repeat are evaluated on only 159 and 124 rows, so their AUCs carry wide error bars.

### Model comparison across the flow

Every stage is compared with at least one baseline on the same test split. Best value per row is **bold**.

#### Stage 1: retrieval (731 test clicks)

| Metric | Random (geo-filtered) | Popularity | Two-tower (ours) |
|---|---|---|---|
| Recall@20 | 0.072 | 0.130 | **0.160** |
| Recall@50 | 0.180 | 0.300 | **0.316** |
| Recall@200 | 0.653 | 0.687 | **0.688** |

- **Random** is the expected recall of a uniform ranking inside the geo-filtered pool; **popularity** ranks by listing impression history; the **two-tower** is personalised.
- Clicks outside the hard geo filter (30% of them) count as misses for every model, which caps all recall numbers equally.
- At the top of the list the two-tower wins (Recall@20 0.160 vs 0.130). At Recall@200 the three are close because each metro pool is small. The advantage is real but modest on synthetic data.

#### Stage 2: ranking heads

| Task (test) | Popularity | Logistic / Ridge | PLE (position-blind) | PLE + PAL (ours) |
|---|---|---|---|---|
| pCTR (all rows) | 0.576 | **0.686** | 0.668 | 0.677 |
| pCVR (clicks) | 0.510 | **0.659** | 0.652 | 0.635 |
| pCancel (bookings) | 0.617 | 0.754 | **0.755** | **0.755** |
| pRepeat (completed) | 0.584 | 0.713 | 0.681 | **0.724** |
| log-GMV R2 (bookings) | n/a | **0.837** | 0.778 | 0.802 |
| Spearman vs true P(click given examined) | 0.095 | **0.793** | 0.723 | 0.742 |

- **Popularity** scores every task with listing impression history. **Logistic / Ridge** uses the same features (with one-hot categoricals) in independent models. The two **PLE** variants are the same network with and without the PAL position tower.
- The simple baseline is **as good or better** than the PLE on pCTR, pCVR and E[GMV], ties on pCancel, and is behind only on pRepeat. This is expected: the synthetic labels are smooth functions of the features, so a linear model captures most of the signal.
- What the PLE buys here is **one multi-task model with position debiasing** for five heads instead of five separate models. PAL beats the position-blind PLE on the debiasing check (0.742 vs 0.723), although the logistic baseline scores higher on this synthetic target.
- Popularity is a poor ranker for every task, which confirms the features carry real signal.

#### Calibration (Platt scaling on the validation split)

| Head | Eval rows | Logloss raw | Logloss calibrated | ECE raw | ECE calibrated |
|---|---|---|---|---|---|
| cvr | 731 | 0.506 | 0.507 | 0.019 | 0.023 |
| cancel | 159 | 0.466 | 0.452 | 0.088 | 0.083 |
| repeat | 124 | 0.627 | 0.612 | 0.073 | 0.057 |

Calibration lowers logloss and ECE for cancel and repeat; for CVR it is neutral. Isotonic regression was rejected because it overfit on about 100 validation positives.

#### Stages 3 and 4: ranking policies (500 sessions)

| Metric | Pure relevance | Margin-only | Balanced constrained |
|---|---|---|---|
| GMV | \$800,747 | \$759,941 | **\$824,639** |
| Net margin | \$84,702 | **\$99,738** | \$96,468 |
| Cancel rate (lower is better) | 0.279 | **0.267** | 0.269 |
| Fill rate | **0.530** | 0.287 | 0.434 |
| Distressed fill rate | **0.592** | 0.356 | 0.543 |
| Exposure Gini (lower is fairer) | **0.429** | 0.724 | 0.494 |
| Cold-start exposure share | 11.8% | **28.3%** | 28.1% |
| Ad revenue | \$0 | \$0 | **\$3,707** |
| Catalog coverage | **0.963** | 0.616 | 0.928 |

- **Pure relevance** orders by predicted click value only; **margin-only** puts all weight on net margin; **balanced** uses the full utility plus fairness, liquidity, diversity and ads.
- Balanced gives the best GMV (\$824,639, +3.0% vs relevance), +14% net margin, and 2.4x the cold-start exposure.
- It does **not** win everywhere: pure relevance has a lower exposure Gini and a higher fill rate; margin-only has the highest net margin but roughly halves fill.
- Outcomes come from the data-generating funnel (oracle), so they show relative trade-offs, not production lift.

#### Side model: Qwen3-VL vs simpler quality signals (24 listings)

| Method | Spearman vs latent quality | Latency per listing | Valid JSON |
|---|---|---|---|
| Image-quality proxy feature | 0.887 | precomputed | n/a |
| Heuristic mock | 0.491 | under 1 ms | 100% |
| Qwen3-VL live (qwen3-vl-30b-a3b-instruct) | 0.472 | 3.3 s | 100% |

The VLM does **not** rank listing quality better than a precomputed image feature or the mock on these synthetic cards. Its value is structured output (tags, issues, price tier, CTR/CVR priors) and natural-language explanation, so it is used as a co-pilot rather than a ranking feature.

#### Summary: where each model helps

| Stage | Baseline | Our model | Result |
|---|---|---|---|
| 1 Retrieval | Popularity | Two-tower + FAISS | small win at Recall@20 |
| 2 pCTR / pCVR / E[GMV] | Logistic / Ridge | PLE + PAL | baseline ahead |
| 2 pCancel | Logistic | PLE + PAL | tie |
| 2 pRepeat | Logistic | PLE + PAL | small win |
| 2 Position debiasing | Position-blind PLE | PLE + PAL | PAL ahead |
| 3-4 Policy | Pure relevance | Balanced constrained | wins GMV, margin and cold-start exposure; gives up fill and Gini |
| Side | Mock / image feature | Qwen3-VL | no quality gain; adds explanations |

### Position debiasing

Spearman of the inference-time pCTR against the true P(click given examined): PAL **0.742** vs position-blind 0.723; AUC against observed relevance 0.677 vs 0.668. The gain only became identifiable after adding 30% randomised-order exploration sessions to the logged data; with a purely biased log, PAL and the naive model were indistinguishable.

### Fairness

Exposure Gini: pure relevance 0.429, margin-only 0.724, balanced 0.494. Cold-start sellers are 20% of listings and receive 11.8% of exposure under pure relevance, 28.3% under margin-only and 28.1% under the balanced policy.

### Pareto sweep (12 presets)

| Preset | GMV | Net margin | Fill | Gini | Cold share | Pareto-optimal |
|---|---|---|---|---|---|---|
| pure_relevance | \$406,131 | \$44,552 | 0.238 | 0.585 | 8.1% | no |
| margin_only | \$472,923 | \$69,980 | 0.117 | 0.858 | 27.8% | yes |
| balanced | \$507,483 | \$66,108 | 0.186 | 0.681 | 33.4% | yes |
| balanced_no_fairness | \$528,852 | \$69,961 | 0.167 | 0.789 | 21.9% | yes |
| fairness_max | \$436,542 | \$53,978 | 0.191 | 0.558 | 44.2% | yes |
| liquidity_push | \$505,488 | \$65,567 | 0.187 | 0.688 | 32.2% | yes |
| gmv_focus | \$535,431 | \$66,031 | 0.176 | 0.736 | 30.9% | yes |
| margin_focus | \$489,844 | \$68,193 | 0.163 | 0.754 | 31.4% | yes |
| diverse | \$501,003 | \$65,296 | 0.186 | 0.680 | 33.7% | yes |
| relevance_heavy | \$455,198 | \$52,831 | 0.242 | 0.570 | 17.2% | yes |
| fair_and_liquid | \$449,200 | \$56,039 | 0.192 | 0.579 | 41.7% | yes |
| cautious_cancel | \$511,735 | \$68,140 | 0.182 | 0.705 | 32.2% | yes |

11 of 12 presets are Pareto-optimal on GMV, net margin, fill and Gini, so no single setting wins every metric; the weights are a business choice (Streamlit tab 2).

### Latency

Per request, 300 requests, `faiss-cpu` backend on this machine (an RTX 3090 shared with a running LM Studio server):

| Stage | p50 (ms) | p95 (ms) | Share of p50 |
|---|---|---|---|
| 1 Geo + ANN | 5.5 | 7.0 | 10% |
| 2 PLE ranker | 21.4 | 24.9 | 39% |
| 3 Utility | 2.1 | 3.2 | 4% |
| 4 Constrained re-rank | 16.2 | 19.9 | 30% |
| Response assembly | 8.5 | 9.6 | 16% |
| Total | 54.2 | 61.2 | 100% |

The FAISS index search alone is 0.27 ms p50. An earlier run on a quieter GPU measured about 21 ms p50, so treat absolute numbers as machine-dependent; the shape (stages 2 and 4 dominate) is stable.

## End-to-end flows (Streamlit tab 6)

Tab **6 - End-to-End Flows** pushes concrete requests through all four stages and shows the metrics measured at each one.

```mermaid
flowchart TD
  P["Pick a flow and example<br/>persona + metro + context + lever"] --> RQ["POST /api/v1/flow"]
  RQ --> RUN["Run the pipeline three times<br/>pure relevance, margin-only, balanced"]
  RUN --> ST["Collect stage_metrics for the balanced feed"]
  RUN --> OC["Oracle expected outcomes per 1,000 identical sessions"]
  ST --> V1["Funnel + stage metric tables"]
  OC --> V2["Policy outcome table + deltas vs relevance"]
  RUN --> V3["Top-5 feed with badges and rank shift"]
```

**How to read a flow, step by step**

1. **Story and lever.** Each flow isolates one business lever (`liquidity_boost`, `fairness_strength`, `w_margin` / `lambda_eta`, `diversity_lambda` plus ads) and a persona that makes it matter.
2. **Funnel (Stage 1).** Catalog, then after the geo filter, in stock, retrieved, and the 20 ranked slots. A narrow funnel means the filter, not the model, decides most of the feed.
3. **Stage metrics (Stages 1-4).** Mean and p90 of each prediction, utility spread, negative-margin share, fairness and liquidity bonuses, cold-start and distressed items in the feed, ads shown versus rejected, diversity and rank shift.
4. **Outcomes.** Expected GMV, net margin, cancel rate, distressed and cold-start bookings per 1,000 identical sessions for the three policies.
5. **Top of the feed.** The first five items with their relevance rank, so you can see what the constraints moved.

The **Overview** sub-tab has the system diagram annotated with live metrics, an overall scorecard and an index of all examples. Each **Flow** sub-tab has **two worked examples** (different persona, metro and context).

All numbers below come from `outputs/reports/flows.json` (written by `src/ranking/flows.py`; dual state frozen, so they are deterministic). They are single-request illustrations, **not** averages. Balanced does not dominate in every example: it gives up GMV or bookings for margin, cold-start exposure or distressed-inventory sales.

### Flow-level summary: balanced vs pure relevance

| Flow and example | GMV | Net margin | Bookings | Distressed bookings | Cold-start bookings |
|---|---|---|---|---|---|
| 1A Miami budget traveller, tonight | +85% | +1992% | -24% | +45% | +316% |
| 1B San Francisco luxury guest, tomorrow | -13% | +0% | -13% | +10% | +180% |
| 2A Austin mid-tier user, fairness 1.0 | -26% | +22% | -28% | +22% | +529% |
| 2B New York budget user, fairness 0.9 | +65% | +120% | -29% | -37% | +765% |
| 3A New York luxury guest, margin 0.8 + friction 0.6 | -20% | +4% | -20% | -40% | +56% |
| 3B Miami mid-tier guest, margin 0.8 | +68% | +218% | -51% | -98% | +401% |
| 4A San Francisco diner, Friday 19:00 | +157% | +218% | -29% | -41% | +535% |
| 4B Austin lunch order, 12:30 | +12% | +114% | -11% | +67% | +352% |

Cold-start bookings rise and total bookings fall in every example: the constrained feed trades some relevance and fill for exposure and margin.

### Stage-level metrics in each example (balanced policy)

| Metric | 1A | 1B | 2A | 2B | 3A | 3B | 4A | 4B |
|---|---|---|---|---|---|---|---|---|
| 1 Candidates after geo filter | 163 | 194 | 236 | 168 | 242 | 171 | 185 | 267 |
| 2 Mean pCTR | 0.384 | 0.336 | 0.346 | 0.334 | 0.385 | 0.380 | 0.338 | 0.453 |
| 2 Mean pCancel | 0.198 | 0.269 | 0.350 | 0.194 | 0.320 | 0.161 | 0.256 | 0.309 |
| 3 Mean net margin | \$50.5 | \$29.7 | \$33.4 | \$84.6 | \$28.3 | \$15.0 | \$35.8 | \$18.8 |
| 3 Negative-margin share | 18% | 13% | 20% | 5% | 18% | 37% | 11% | 30% |
| 4 Cold-start in feed | 4 | 9 | 14 | 8 | 9 | 6 | 7 | 7 |
| 4 Distressed in feed | 7 | 7 | 4 | 3 | 5 | 2 | 8 | 6 |
| 4 Ads shown / eligible | 2/24 | 2/24 | 2/28 | 2/26 | 2/31 | 2/26 | 2/30 | 2/28 |
| 4 Top-10 overlap with relevance | 0/10 | 5/10 | 4/10 | 2/10 | 5/10 | 1/10 | 5/10 | 1/10 |
| 4 Diversity (feed vs top-k) | 0.71 vs 0.69 | 0.66 vs 0.65 | 0.71 vs 0.70 | 0.72 vs 0.69 | 0.60 vs 0.58 | 0.67 vs 0.67 | 0.81 vs 0.80 | 0.71 vs 0.70 |

Per-example tables and screenshots follow.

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
| 2 PLE | mean pCTR 0.384, pCVR 0.228, pCancel 0.198 (p90 0.462), E[GMV] \$369; 25.8 ms |
| 3 Utility | mean U 0.439 (max 1.114), mean net margin \$50.5, negative-margin share 18%; 3.1 ms |
| 4 Re-rank | cold-start in feed 4, distressed 7, ads 2 (guardrail rejected 18), top-10 overlap with relevance 0/10, diversity 0.71 vs 0.69; 16.2 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | \$100,966 | \$1,250 | 0.202 | 213.3 | 47.8 | \$0 |
| Margin-only | \$132,924 | \$23,211 | 0.159 | 1.9 | 110.3 | \$0 |
| Balanced (constrained) | \$187,215 | \$26,153 | 0.207 | 309.8 | 198.8 | \$822 |

**B · San Francisco luxury guest, tomorrow** — user 24 (luxury), San Francisco, hour 17, lead 1 d, levers `{'liquidity_boost': 0.9}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 194 → in stock 194 → retrieved 194; backend `faiss-cpu`; 8.8 ms |
| 2 PLE | mean pCTR 0.336, pCVR 0.219, pCancel 0.269 (p90 0.467), E[GMV] \$266; 22.6 ms |
| 3 Utility | mean U 0.327 (max 1.224), mean net margin \$29.7, negative-margin share 13%; 1.8 ms |
| 4 Re-rank | cold-start in feed 9, distressed 7, ads 2 (guardrail rejected 18), top-10 overlap with relevance 5/10, diversity 0.66 vs 0.65; 16.2 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | \$1,037,347 | \$149,413 | 0.165 | 737.5 | 280.4 | \$0 |
| Margin-only | \$865,465 | \$161,993 | 0.162 | 506.7 | 679.5 | \$0 |
| Balanced (constrained) | \$898,670 | \$149,846 | 0.156 | 809.5 | 785.2 | \$671 |

#### Flow 2 · Cold-start seller discovery (Lagrangian fairness)
_New sellers have no interaction history. Dual multipliers mu_s plus a cold-start prior give them exposure that pure relevance never would._

**A · Austin mid-tier user, fairness 1.0** — user 7 (mid), Austin, hour 13, lead 5 d, levers `{'fairness_strength': 1.0}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 236 → in stock 236 → retrieved 200; backend `faiss-cpu`; 5.2 ms |
| 2 PLE | mean pCTR 0.346, pCVR 0.179, pCancel 0.350 (p90 0.525), E[GMV] \$275; 21.1 ms |
| 3 Utility | mean U 0.258 (max 1.191), mean net margin \$33.4, negative-margin share 20%; 4.9 ms |
| 4 Re-rank | cold-start in feed 14, distressed 4, ads 2 (guardrail rejected 17), top-10 overlap with relevance 4/10, diversity 0.71 vs 0.70; 18.3 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | \$508,749 | \$49,967 | 0.236 | 232.6 | 103.2 | \$0 |
| Margin-only | \$365,157 | \$68,133 | 0.268 | 239.3 | 589.7 | \$0 |
| Balanced (constrained) | \$378,703 | \$60,849 | 0.254 | 282.9 | 649.5 | \$705 |

**B · New York budget user, fairness 0.9** — user 3 (budget), New York, hour 21, lead 7 d, levers `{'fairness_strength': 0.9}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 168 → in stock 168 → retrieved 168; backend `faiss-cpu`; 6.2 ms |
| 2 PLE | mean pCTR 0.334, pCVR 0.209, pCancel 0.194 (p90 0.513), E[GMV] \$568; 23.8 ms |
| 3 Utility | mean U 0.360 (max 1.081), mean net margin \$84.6, negative-margin share 5%; 2.1 ms |
| 4 Re-rank | cold-start in feed 8, distressed 3, ads 2 (guardrail rejected 18), top-10 overlap with relevance 2/10, diversity 0.72 vs 0.69; 17.2 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | \$128,240 | \$16,767 | 0.227 | 537.9 | 44.6 | \$0 |
| Margin-only | \$178,941 | \$32,742 | 0.180 | 109.0 | 205.5 | \$0 |
| Balanced (constrained) | \$211,734 | \$36,863 | 0.200 | 336.9 | 385.3 | \$829 |

#### Flow 3 · Margin vs cancellation-risk trade-off
_Margin-heavy weights favour high take-rate sellers; the pCancel factor and friction penalty keep flaky sellers from taking over._

**A · New York luxury guest, margin 0.8 + friction 0.6** — user 38 (luxury), New York, hour 19, lead 10 d, levers `{'w_margin': 0.8, 'w_gmv': 0.1, 'lambda_eta': 0.6}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 242 → in stock 242 → retrieved 200; backend `faiss-cpu`; 5.7 ms |
| 2 PLE | mean pCTR 0.385, pCVR 0.228, pCancel 0.320 (p90 0.513), E[GMV] \$251; 21.3 ms |
| 3 Utility | mean U 0.119 (max 0.921), mean net margin \$28.3, negative-margin share 18%; 2.5 ms |
| 4 Re-rank | cold-start in feed 9, distressed 5, ads 2 (guardrail rejected 17), top-10 overlap with relevance 5/10, diversity 0.60 vs 0.58; 16.0 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | \$706,386 | \$78,030 | 0.374 | 330.8 | 478.1 | \$0 |
| Margin-only | \$498,383 | \$88,709 | 0.285 | 133.0 | 359.1 | \$0 |
| Balanced (constrained) | \$563,105 | \$81,035 | 0.322 | 197.7 | 747.9 | \$1,235 |

**B · Miami mid-tier guest, margin 0.8** — user 8 (mid), Miami, hour 15, lead 4 d, levers `{'w_margin': 0.8, 'w_gmv': 0.1}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 171 → in stock 171 → retrieved 171; backend `faiss-cpu`; 5.7 ms |
| 2 PLE | mean pCTR 0.380, pCVR 0.245, pCancel 0.161 (p90 0.426), E[GMV] \$179; 23.4 ms |
| 3 Utility | mean U 0.375 (max 1.344), mean net margin \$15.0, negative-margin share 37%; 2.9 ms |
| 4 Re-rank | cold-start in feed 6, distressed 2, ads 2 (guardrail rejected 14), top-10 overlap with relevance 1/10, diversity 0.67 vs 0.67; 18.1 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | \$143,621 | \$11,442 | 0.235 | 447.5 | 49.2 | \$0 |
| Margin-only | \$241,238 | \$39,563 | 0.172 | 8.0 | 152.7 | \$0 |
| Balanced (constrained) | \$241,960 | \$36,398 | 0.171 | 8.5 | 246.8 | \$683 |

#### Flow 4 · Dinner-time delivery with sponsored slots (GSP + diversity)
_Dining feeds are repetitive. DPP diversity spreads categories and price tiers, and the GSP auction fills slots 3 and 8 only with ads that pass the quality/CVR guardrail._

**A · San Francisco diner, Friday 19:00** — user 5 (mid), San Francisco, hour 19, lead 0 d, levers `{'diversity_lambda': 0.9}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 185 → in stock 185 → retrieved 185; backend `faiss-cpu`; 6.3 ms |
| 2 PLE | mean pCTR 0.338, pCVR 0.158, pCancel 0.256 (p90 0.493), E[GMV] \$306; 23.0 ms |
| 3 Utility | mean U 0.295 (max 0.989), mean net margin \$35.8, negative-margin share 11%; 2.3 ms |
| 4 Re-rank | cold-start in feed 7, distressed 8, ads 2 (guardrail rejected 15), top-10 overlap with relevance 5/10, diversity 0.81 vs 0.80; 17.9 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | \$126,208 | \$14,875 | 0.145 | 858.5 | 44.9 | \$0 |
| Margin-only | \$351,591 | \$58,703 | 0.117 | 206.6 | 233.8 | \$0 |
| Balanced (constrained) | \$324,523 | \$47,260 | 0.115 | 509.8 | 285.0 | \$675 |

**B · Austin lunch order, 12:30** — user 14 (budget), Austin, hour 12.5, lead 0 d, levers `{'diversity_lambda': 0.9}`

| Stage | Metrics (balanced policy) |
|---|---|
| 1 Geo + ANN | catalog 1200 → geo 267 → in stock 267 → retrieved 200; backend `faiss-cpu`; 10.0 ms |
| 2 PLE | mean pCTR 0.453, pCVR 0.208, pCancel 0.309 (p90 0.513), E[GMV] \$192; 25.6 ms |
| 3 Utility | mean U 0.303 (max 0.977), mean net margin \$18.8, negative-margin share 30%; 3.2 ms |
| 4 Re-rank | cold-start in feed 7, distressed 6, ads 2 (guardrail rejected 20), top-10 overlap with relevance 1/10, diversity 0.71 vs 0.70; 18.3 ms |

| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |
|---|---|---|---|---|---|---|
| Pure relevance | \$208,789 | \$12,335 | 0.121 | 298.4 | 78.4 | \$0 |
| Margin-only | \$188,839 | \$27,442 | 0.187 | 232.9 | 321.2 | \$0 |
| Balanced (constrained) | \$233,742 | \$26,383 | 0.198 | 499.0 | 354.8 | \$859 |

<!-- FLOWS:END -->

### All Streamlit tabs

![tab1](outputs/screenshots/tab1_live_feed_simulator.png)
![tab2](outputs/screenshots/tab2_pareto_tradeoff.png)
![tab3](outputs/screenshots/tab3_model_diagnostics_gpu.png)
![tab4](outputs/screenshots/tab4_liquidity_fairness.png)
![tab5](outputs/screenshots/tab5_vlm_copilot.png)

## Honest notes and limitations

- **FAISS-GPU was not exercised here.** The Windows pip ecosystem has no `faiss-gpu` wheel, so this run used `faiss-cpu`. The GPU path (`StandardGpuResources`, flat index on GPU with exhaustive-search-then-prefilter) is implemented but untested on this machine; on Linux/WSL `run_e2e.sh` tries `faiss-gpu-cu12`. The <15 ms retrieval target is met on the CPU backend (index search 0.27 ms, Stage 1 total 5.5 ms p50) because the corpus is only 1,200 listings.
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
src/models/                 two_tower.py, ple_ranker.py, train.py, calibration.py, model_comparison.py
src/ranking/                utility.py, constrained_reranker.py, pipeline.py, reports.py, flows.py
src/api/app.py              Flask + Flasgger
src/ui/streamlit_app.py     6-tab control tower
tests/                      test_pipeline.py (36 tests), verify_ui_playwright.py
presentation/               63-slide deck (pptxgenjs) + build script
outputs/                    data/, models/, plots/, reports/, screenshots/, logs/  (git-ignored)
```

`reports.py` and `flows.py` are additions to the specified layout: they produce the policy comparison, Pareto sweep, fairness / dual-convergence, latency and worked-flow artifacts that `train.py` calls at the end.
