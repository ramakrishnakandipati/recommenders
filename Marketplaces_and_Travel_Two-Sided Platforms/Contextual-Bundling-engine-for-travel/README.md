# B2B Travel Contextual Bundling & Next-Best-Action Engine

GPU-accelerated engine that assembles **Lodging × Flights × Local Activities** packages for B2B (corporate-travel) accounts and
picks the **next-best bundle archetype** with causal uplift (CATE) and a contextual bandit. The goal is to raise Net Dollar
Retention (NDR) and multi-vertical feature adoption **without ever breaching a 12 % net-margin floor**, while hiding the
discount inside one opaque package price.

**Contents:** [1 Overview](#1-overview) · [2 Architecture](#2-architecture) · [3 End-to-end flow](#3-end-to-end-flow-step-by-step) ·
[4 Stage-by-stage flows](#4-stage-by-stage-flows) · [5 Models and comparison](#5-models-and-comparison) · [6 Metrics](#6-metrics) ·
[7 Flow scenarios](#7-end-to-end-flow-scenarios-streamlit-tab-6) · [8 Run it](#8-run-everything) · [9 API](#9-api) ·
[10 Screenshots](#10-streamlit-screenshots) · [11 Presentation](#11-presentation) · [12 Notes](#12-notes--deviations-from-the-brief) · [13 Layout](#13-layout)

---

## 1. Overview

| | |
|---|---|
| **Problem** | Bundling grows revenue per account, but a blanket discount burns margin on customers who would have bought anyway. |
| **Approach** | Retrieve candidate bundles → score booking likelihood → estimate *who actually responds to an incentive* (uplift) → pick one of four actions with a bandit → price inside a guarded discount band → explain with an LLM pitch. |
| **Four actions (arms)** | `UNBUNDLED_CONTROL` (no incentive) · `ALL_INCLUSIVE_CONVENIENCE` (8 % base) · `BUDGET_SAVER_OPAQUE` (15 % base) · `FEATURE_ADOPTION_NUDGE` (10 % base) |
| **Reward** | `R = w1·NetMargin/100 + w2·1[NewFeatureAdopted] + w3·PredictedNDRLift`, defaults 1.0 / 1.5 / 20 (see `.env.example`) |
| **Hard guardrails** | net margin ≥ 12 % · discount 8–15 % or none · corporate policy tier, party capacity, budget and stay-length masks |
| **Data** | Synthetic with a **planted causal structure** (known true effects), so every estimate can be checked against ground truth |
| **Stack** | Python 3.9, PyTorch 2.8 + CUDA 12.8 (RTX 3090), XGBoost 2.1 GPU, EconML `CausalForestDML`, Flask + Flasgger, Streamlit, Playwright |

---

## 2. Architecture

### 2.1 System architecture

```mermaid
flowchart LR
    subgraph Client["Client layer"]
        UI["Streamlit command center<br/>6 tabs :8501"]
        EXT["Any HTTP client<br/>Swagger UI /apidocs"]
    end
    subgraph API["API layer (Flask :5000)"]
        R["routes.py<br/>validation, JSON logs, CORS"]
    end
    subgraph SVC["Service layer"]
        ENG["BundlingEngine<br/>orchestrates Stage 1 to 5"]
        FL["FlowRunner<br/>5 flows x 2 accounts"]
        Q["QwenClient<br/>probe + fallback"]
    end
    subgraph ML["Model layer (GPU unless noted)"]
        M1["Stage 1<br/>masks + XGB affinity + cosine"]
        M2["Stage 2<br/>DCNv2 (AMP)"]
        M3["Stage 3a<br/>CausalForestDML (CPU forest)"]
        M4["Stage 3b<br/>LinUCB / Neural-TS<br/>PosteriorBank float64"]
        M5["Stage 4<br/>opaque pricing + margin floor"]
        OPE["OPE evaluator<br/>IPS / SNIPS / DR, Qini"]
    end
    subgraph DATA["Data and artifacts"]
        D[("data/*.parquet<br/>accounts, catalog, logs")]
        FS["feature_store<br/>tier pooling, encodings"]
        A[("outputs/models<br/>outputs/metrics.json<br/>outputs/charts")]
        FB[("feedback_events.jsonl")]
    end
    LLM["Qwen3-VL endpoint<br/>(optional, OpenAI-compatible)"]

    UI --> R
    EXT --> R
    R --> ENG
    R --> FL
    FL --> ENG
    ENG --> M1 --> M2 --> M3 --> M4 --> M5
    ENG --> Q -.-> LLM
    D --> FS --> M1
    FS --> M2
    FS --> M3
    FS --> M4
    A --> ENG
    R -->|feedback| M4
    M4 --> FB
    D --> OPE --> A
```

**How to read it.** The Streamlit UI never touches a model directly; it only calls the Flask API. The API validates input and hands
the request to `BundlingEngine`, which runs the stages in order and times each one. A single shared feature schema
(`feature_store`) feeds every model so training and serving cannot drift. Offline training (`train_all`) writes models, charts and
`metrics.json` into `outputs/`; the engine loads them at start-up. Only the pitch step talks to an external LLM, and it is
optional.

| Layer | Component | Responsibility |
|---|---|---|
| Client | `src/ui/streamlit_app.py` | 6-tab UI (concierge, uplift, bandit, OPE, VLM diagnostics, end-to-end flows) |
| API | `src/api/app.py`, `routes.py` | Flask app factory, Flasgger docs, CORS, structured JSON logs, 400-level validation |
| Service | `src/services/bundling_engine.py` | Orchestrates stages, per-stage latency timers (`cuda.synchronize`), top-3 bundles, feedback persistence |
| Service | `src/services/flows.py` | Runs the 5 scenario flows on real accounts and builds the scorecard |
| Service | `src/services/qwen_client.py` | Pitch and chart audit via local VLM; never raises; deterministic fallback |
| Model | `src/models/*` | Candidate generation, DCNv2, uplift, bandit, OPE, charts, training, benchmark |
| Data | `src/data/*`, `config/settings.py` | Generator, feature store, catalog tensors, pricing rules, settings |

### 2.2 Training and evaluation architecture

```mermaid
flowchart TB
    G["synthetic_generator<br/>2,500 accounts, 3 x 500 items<br/>100k bundle sessions, 60k bandit logs"]
    G --> T1["XGB-GPU affinity x3<br/>(hotel / flight / activity)"]
    G --> T2["DCNv2 on bundle sessions<br/>(booking + margin heads)"]
    G --> T3["CausalForestDML<br/>(30k events, NDR and adoption)"]
    G --> T4["Bandit offline replay<br/>(41,882 train events)"]
    T1 & T2 & T3 & T4 --> MOD[("outputs/models")]
    G --> H["30 % held-out events"]
    MOD --> E["OPE: IPS / SNIPS / DR + bootstrap CI<br/>Qini / AUUC vs oracle<br/>regret simulation, margin audit"]
    H --> E
    E --> MJ[("metrics.json + 10 charts")]
    MJ --> UI2["API and Streamlit tabs 2 to 6"]
```

The generator stores ground-truth columns (`oracle_*`) that are **only** used to validate models, never as inputs. Training takes
about **38 s** in total on the RTX 3090 (XGB 3.1 s, DCNv2 5.6 s, uplift 7.6 s, bandit 17.4 s).

### 2.3 Data model

```mermaid
erDiagram
    ACCOUNTS ||--o{ BUNDLE_SESSIONS : books
    ACCOUNTS ||--o{ BANDIT_LOGS : receives
    HOTELS ||--o{ BUNDLE_SESSIONS : "in"
    FLIGHTS ||--o{ BUNDLE_SESSIONS : "in"
    ACTIVITIES ||--o{ BUNDLE_SESSIONS : "in"
    ACCOUNTS ||--|| ORACLE_ACCOUNTS : "ground truth"
    ACCOUNTS {
        string account_id
        string company_size
        string policy_tier
        float remaining_budget_usd
        float historical_ndr
        int adopted_mask
        float telemetry_sparsity_score
    }
    BUNDLE_SESSIONS {
        string hotel_id
        string flight_id
        string activity_id
        float discount_pct
        float retail_total
        int booked
    }
    BANDIT_LOGS {
        int arm
        float propensity
        int converted
        float net_margin
        int feature_adopted
        float ndr_lift
        float reward
    }
    HOTELS {
        string item_id
        string city
        int star
        float base_price
        float supplier_net_rate
        int rooms_available
    }
```

Flights and activities have the same shape (price, supplier net rate, capacity/seats, seasonality, policy eligibility, 32-d vector).
Catalog items cover **8 hubs** (NYC, LON, SFO, SIN, DXB, PAR, TYO, CHI).

---

## 3. End-to-end flow, step by step

```mermaid
flowchart LR
    REQ["Request<br/>account, origin, destination,<br/>nights, party, month, budget"] --> S1
    S1["Stage 1<br/>Candidates"] --> S2["Stage 2<br/>Synergy"] --> S3A["Stage 3a<br/>Uplift"] --> S3B["Stage 3b<br/>NBA bandit"] --> S4["Stage 4<br/>Opaque pricing"] --> S5["Stage 5<br/>Pitch"] --> OUT["Response<br/>top-3 bundles, arm, CATE,<br/>pitch, latency"]
    OUT -. "Stage 6 feedback" .-> S3B
```

| Step | What happens | Model / logic | Output carried forward |
|---|---|---|---|
| 0 | Request validated; account profile and shrunk telemetry loaded | `feature_store` (tier pooling) | Context vector |
| 1 | Hard masks, cosine similarity, per-vertical affinity ranking; top 12 hotels × 10 flights × 10 activities become at most 1,200 combinations | GPU masks, XGB-GPU, torch cosine | Candidate (h, f, a) set + notes |
| 2 | Each combination scored for booking likelihood and net margin | DCNv2, AMP | P(book), net margin |
| 3a | Account-level treatment effect on 90-day NDR and adoption; composite value decides if a discount helps | CausalForestDML | τ, CI, segment, "Sure Thing" gate |
| 3b | One of four arms chosen; Sure Things lose the discount arms | LinUCB or Neural-Thompson | NBA arm, UCB bounds, posterior σ |
| 4 | Discount set inside 8–15 %, clamped by the 12 % margin floor, hidden in one total | Pricing rules | Opaque price, savings, net margin |
| 5 | Business pitch written | Qwen3-VL or template | Pitch text |
| 6 | Outcome (booked, margin, adopted) becomes a reward and updates the posterior | Sherman–Morrison rank-one update | New posterior |

The latency budget is dominated by Stage 3 (about **88 %** of the 269 ms mean): CPU forest inference with confidence intervals plus
64 Thompson draws. The GPU stages (1, 2, pricing) cost about 26 ms together.

---

## 4. Stage-by-stage flows

### Stage 1 · Candidate generation (GPU)

```mermaid
flowchart TB
    IN["Request + account context"] --> MK["GPU boolean masks<br/>destination / origin, party capacity,<br/>min stay vs duration, policy tier"]
    MK --> CS["Cosine similarity<br/>account/destination vector vs item vectors"]
    CS --> AF["XGB-GPU affinity per vertical<br/>(context + item features + cosine)"]
    AF --> TK["Top-M per vertical<br/>12 hotels, 10 flights, 10 activities"]
    TK --> BR["Broadcast to bundles<br/>up to 1,200 combos"]
    BR --> BM["Bundle masks<br/>budget, policy price cap, margin floor"]
    BM --> OUT["Valid combos (about 60 to 960)"]
    BM -. "nothing fits" .-> RX["Relax with explicit note<br/>over budget / policy exception"]
    RX --> OUT
```

1. Masks remove anything impossible (wrong city, room cannot hold the party, minimum stay longer than the trip, over the tier's price cap).
2. Cosine similarity between the account/destination query vector and item vectors is computed on the GPU and fed, with the item and context features, into the XGBoost affinity models, which rank items per vertical.
3. The top items of each vertical are crossed on the GPU into at most 1,200 bundles.
4. Bundle-level masks apply budget, policy and margin-floor limits. If nothing is left, constraints are **relaxed and the relaxation is
   reported** (for example "no flight satisfies Strict policy; policy exception applied"), never silently.

Quality: affinity AUC 0.679 / 0.662 / 0.639 (hotel / flight / activity). Only ranking matters here, so these AUCs are adequate. Latency 14.1 ms.

### Stage 2 · Synergy scoring (DCNv2)

```mermaid
flowchart LR
    X["85-d input<br/>hotel + flight + activity features,<br/>account context, discount"] --> CR["3 cross layers<br/>low-rank (rank 48)"]
    X --> DP["Deep MLP<br/>256 - 128 - 64"]
    CR --> CC["Concatenate"]
    DP --> CC
    CC --> H1["Head 1: P(book)"]
    CC --> H2["Head 2: net margin"]
```

The cross network models feature interactions explicitly (for example a premium hotel combined with a business-class flight for a
large party), the MLP captures non-linear effects. Training uses mixed precision (AMP). Quality: **AUC 0.730**, log-loss 0.461, margin
MAE 0.011. Latency 7.4 ms.

### Stage 3a · Causal uplift (CATE)

```mermaid
flowchart LR
    C["Account context x"] --> CF["CausalForestDML<br/>XGB-GPU nuisance models,<br/>200 trees"]
    CF --> T1["τ_NDR(x): 90-day NDR lift"]
    CF --> T2["τ_adopt(x): feature adoption lift"]
    T1 & T2 --> V["Composite value<br/>20·τ_NDR + 1.5·τ_adopt"]
    V --> G{"value ≤ 0 ?"}
    G -- yes --> ST["Sure Thing<br/>suppress discount arms"]
    G -- no --> P{"value > 0.295 ?"}
    P -- yes --> PE["Persuadable"]
    P -- no --> LW["Lukewarm"]
```

Uplift answers "does the incentive change behaviour?" rather than "will they buy?". A **Sure Thing** would buy anyway (τ ≤ 0), so a
discount only burns margin. NDR uplift ranks accounts almost like the oracle (Spearman **0.95**, Qini **94 %** of oracle); adoption uplift
is weak (Spearman 0.10), so it is a secondary signal only.

### Stage 3b · Next-best-action bandit

```mermaid
flowchart TB
    CX["Context vector"] --> PB["PosteriorBank (float64)<br/>per-arm A⁻¹, b"]
    PB --> LU["LinUCB: mean + α·σ"]
    PB --> NT["Neural-TS: MLP embedding +<br/>Bayesian last layer, Thompson draw"]
    LU & NT --> SEL["Select arm"]
    UP["Uplift gate"] --> MSK["Arm mask<br/>Sure Thing: no discount arms"]
    MSK --> SEL
    SEL --> RES["Arm, scores, UCB bounds,<br/>selection probability (64 draws),<br/>posterior σ"]
    FBK["Stage 6 feedback"] --> SM["Sherman–Morrison<br/>rank-one update"]
    SM --> PB
```

Neural-TS is the default policy; LinUCB is available through settings. The posterior σ is surfaced in the response so a human can see
how uncertain the choice is.

### Stage 4 · Opaque pricing and margin guardrail

```mermaid
flowchart TB
    A["Arm base discount<br/>0 / 8 / 15 / 10 % by arm"] --> SC["Dynamic target<br/>base + 0.04 · (0.25 − P(book))"]
    SC --> BD["Clamp to band 8 to 15 %"]
    BD --> FL["Margin floor cap<br/>d_cap = 1 - S / (0.88 · retail)"]
    FL --> PR["Package price = retail · (1 - d)"]
    PR --> OP["Show one total only<br/>(no per-item discount)"]
    ST["Sure Thing"] -. "no discount" .-> PR
```

`S` is the supplier net cost of the bundle. A bundle with a low booking probability gets a slightly larger incentive, and Stage 2 re-scores each
bundle at the discount actually applied. The cap guarantees `net margin ≥ 12 %` for every returned bundle; when the cap is lower
than 8 % the discount is dropped (retail parity) rather than the floor breached.

### Stage 5 · Pitch

```mermaid
flowchart LR
    P["Bundle + arm + CATE + margin"] --> H{"Qwen3-VL reachable?<br/>(2 s probe, cached)"}
    H -- yes --> L["LLM pitch"]
    H -- no --> T["Deterministic template"]
    L --> O["Pitch text"]
    T --> O
```

The probe runs in the background, so the request never waits on a dead endpoint. The offline template path is the tested one; the
live VLM path was **not exercised** here (no local server).

### Stage 6 · Feedback loop

```mermaid
flowchart LR
    E["Event: booked? margin? adopted?"] --> R["Reward<br/>1.0·margin/100 + 1.5·adopted + 20·predicted NDR lift"]
    R --> U["Rank-one posterior update<br/>for the chosen arm"]
    U --> S["Persist to feedback_events.jsonl"]
    U --> N["Next request sees the new posterior"]
```

Updates need no retraining and cost under a millisecond. `POST /api/v1/bandit/reset` restores the offline posterior.

---

## 5. Models and comparison

### 5.1 Model inventory

| # | Model | Stage | Purpose | Data | Train time | Held-out quality |
|---|---|---|---|---|---|---|
| 1 | XGBoost-GPU affinity ×3 | 1 | Rank items per vertical | logged sessions | 3.1 s total | AUC 0.679 / 0.662 / 0.639 |
| 2 | Cosine similarity | 1 | Vector similarity feature for the affinity models | item vectors | none | n/a (input feature) |
| 3 | DCNv2 (AMP) | 2 | P(book), net margin | 100k sessions | 5.6 s | AUC 0.730, margin MAE 0.011 |
| 4 | CausalForestDML | 3a | τ on NDR and adoption | 30,000 events | 7.6 s | Spearman 0.95 / 0.10, Qini 94 % |
| 5 | LinUCB | 3b | Linear contextual bandit | 41,882 events | part of 17.4 s | greedy true value 2.37 |
| 6 | Neural-Thompson | 3b | Non-linear bandit (default) | 41,882 events | part of 17.4 s | greedy true value 2.22 |
| 7 | Pricing rules | 4 | Opaque discount, margin floor | n/a | none | 0 floor violations |
| 8 | Qwen3-VL (optional) | 5 | Pitch, chart audit | n/a | external | fallback tested offline |

### 5.2 Predictive models (Stage 1 and Stage 2)

| Model | Task | Held-out AUC | Notes |
|---|---|---|---|
| XGB affinity, hotel | item relevance | 0.679 | ranks hotels before cross-product |
| XGB affinity, flight | item relevance | 0.662 | |
| XGB affinity, activity | item relevance | 0.639 | weakest vertical (most heterogeneous taste) |
| DCNv2 | bundle P(book) | **0.730** | + net-margin head, MAE 0.011; loss 1.22 → 0.43 over training |

*Why they differ.* The three XGB models score single items from sparse logged signals; DCNv2 sees the whole bundle plus discount
and account context, so interactions lift AUC. Absolute AUCs of 0.64–0.73 are realistic for noisy purchase labels; the value of the
stack comes from stacking ranking, uplift and bandit, not from any single classifier.

### 5.3 Uplift model: ranking quality against the oracle

| Target | Spearman vs true τ | Qini coefficient | Qini vs oracle |
|---|---|---|---|
| 90-day NDR | **0.954** | 0.00342 | **+94 %** |
| Feature adoption | 0.103 | −0.00116 | −19 % |

| Segment | Share of accounts | Predicted value | True value |
|---|---|---|---|
| Persuadable | 40 % | 0.442 | 0.487 |
| Lukewarm | 39 % | 0.152 | 0.164 |
| Sure Thing | 21 % | −0.068 | −0.103 |

Sure Thing gate precision: **73 %** of accounts flagged τ ≤ 0 truly have τ ≤ 0. By company size the Sure Thing share is 13.9 % SMB,
21.9 % Mid-Market and 33.1 % Enterprise, so large accounts are where suppression saves the most margin.

### 5.4 Bandit policies compared

| Policy | Final cumulative regret (12k rounds) | Tail regret, sparse accounts | Tail regret, dense accounts | Greedy = oracle arm | RMSE vs true μ | True value of greedy policy |
|---|---|---|---|---|---|---|
| Random | 6,391 | 0.484 | 0.577 | n/a | n/a | n/a |
| ε-greedy | 3,421 | 0.232 | 0.222 | n/a | n/a | n/a |
| LinUCB | 4,049 | 0.219 | 0.293 | 59 % | 1.06 | **2.37** |
| Neural-TS | **3,156** | **0.213** | 0.264 | 44 % | 1.57 | 2.22 |

Tail regret is the average regret per decision in the last rounds (lower is better for every column except agreement).
**Reading the table:**

* **Neural-TS** learns fastest from a cold start (lowest cumulative regret, −51 % vs random) but its greedy choice agrees with the oracle less often.
* **LinUCB's greedy policy** has the higher true value (2.37 vs 2.22) and better oracle agreement, but its default α = 1 over-explores, which is why ε-greedy beats it on regret.
* **Sparse vs dense telemetry:** posterior widths are almost equal (≈ 0.21 vs 0.22 across arms), so in this run sparsity does not by itself drive extra exploration.

### 5.5 Off-policy evaluation of every policy

Estimates come from held-out logs (18,118 events) with bootstrap 95 % confidence intervals; the true value is computed from the planted model.

| Policy | IPS | SNIPS | DR | DR 95 % CI | True value | Effective sample size |
|---|---|---|---|---|---|---|
| Logging policy | 2.062 | 2.062 | 2.060 | 2.00–2.11 | 2.015 | 18,118 |
| Uniform random | 2.043 | 2.045 | 2.045 | 1.99–2.10 | 1.997 | 17,867 |
| Always control | 1.884 | 1.867 | 1.882 | 1.77–2.01 | 1.781 | 4,445 |
| Always all-inclusive | 2.113 | 2.111 | 2.094 | 2.00–2.21 | 2.105 | 4,514 |
| Always budget-saver | 2.096 | 2.152 | 2.149 | 2.06–2.23 | 2.112 | 4,415 |
| Always adoption-nudge | 2.080 | 2.056 | 2.057 | 1.96–2.15 | 1.991 | 4,496 |
| **LinUCB (greedy)** | 2.431 | 2.434 | **2.402** | 2.30–2.51 | 2.373 | 4,719 |
| Neural-TS | 2.212 | 2.243 | 2.229 | 2.12–2.33 | 2.223 | 4,889 |
| Oracle best arm | 2.586 | 2.565 | 2.600 | 2.50–2.72 | 2.523 | 4,727 |

The DR interval contains the true value for **9 of 9** policies. LinUCB (+16.6 % over logging by DR: 2.40 vs 2.06) and Neural-TS beat every
fixed arm and the logging policy; the oracle upper bound is 2.52. Low effective sample size for deterministic policies makes IPS noisy
for them, while DR stays tight, which is why DR is the headline estimator.

### 5.6 Per-arm outcomes in the logs

| Arm | Mean reward | Conversion | Adoption | Min / mean realised margin |
|---|---|---|---|---|
| UNBUNDLED_CONTROL | 1.81 | 24.1 % | 5.1 % | 20.0 % / 26.9 % |
| ALL_INCLUSIVE_CONVENIENCE | **2.27** | 32.9 % | 7.3 % | 13.0 % / 20.7 % |
| BUDGET_SAVER_OPAQUE | 2.14 | **52.0 %** | **11.2 %** | 12.0 % / 14.7 % |
| FEATURE_ADOPTION_NUDGE | 2.02 | 29.8 % | 10.2 % | 12.0 % / 18.9 % |

No single arm wins everywhere (Budget-Saver converts most but at the thinnest margin), which is the reason a contextual policy beats every fixed arm.

### 5.7 When to use which model

| Situation | Prefer | Why |
|---|---|---|
| Fresh deployment, little data | Neural-TS | lowest cold-start regret |
| Stable traffic, value of the greedy choice matters | LinUCB (tune α below 1) | higher true value and oracle agreement |
| Need a defensible "do not discount" decision | CausalForestDML gate | NDR uplift ranks like the oracle; adoption uplift is not reliable |
| Need calibrated booking probability | DCNv2 | AUC 0.73, but treat as ranking-grade, not calibrated |

---

## 6. Metrics

### 6.1 Overall scorecard

| Metric | Value |
|---|---|
| Policy value, best policy (DR) vs logging | **2.40 vs 2.06 (+16.6 %)**, oracle 2.52 |
| Margin-floor / discount-band violations | **0 / 0** across 180 audited bundles and 60k logged bookings |
| Uplift quality (NDR) | Spearman 0.95, Qini 94 % of oracle |
| DCNv2 | AUC 0.730, margin MAE 0.011 |
| Cold-start regret, Neural-TS vs random | 3,156 vs 6,391 (−51 %) |
| Latency (60 warm requests) | mean **269 ms**, p50 267 ms, p95 290 ms |
| End-to-end flow checks | **50 / 50** pass |
| Minimum net margin across all flows | 12.2 % (floor 12 %) |
| Policy-compliant share of engine requests | 91.7 % (rest are surfaced policy exceptions) |
| Hardware | NVIDIA GeForce RTX 3090 (24 GB), torch 2.8.0+cu128 |

### 6.2 Stage-level metrics

| Stage | Model | Quality metric (held-out) | Mean ms | p95 ms | Guardrail / check |
|---|---|---|---|---|---|
| 1 Candidates | XGB-GPU + masks | AUC 0.68 / 0.66 / 0.64 | 14.1 | 17.6 | ≤ 1,200 combos; relaxations noted |
| 2 Synergy | DCNv2 | AUC 0.730, logloss 0.461, MAE 0.011 | 7.4 | 10.5 | no NaNs in repeated fp32 runs |
| 3 Uplift + bandit | CausalForestDML + Neural-TS | Spearman 0.95 / 0.10, Qini 94 %; regret 3,156 | 237.8 | 257.3 | Sure Things never get Budget-Saver |
| 4 Pricing | Rules + cap | discount 8–15 % or none | 4.4 | 6.5 | 0 floor violations in 180 bundles |
| 5 Pitch | Qwen3-VL / template | fallback tested offline | < 1 | < 1 | probe never blocks |
| **Total** | | | **268.9** | **290.1** | mean / p95 per recommendation |

Stage 3 is one timed block covering the forest (with confidence intervals) and the bandit selection (64 draws).

### 6.3 Flow-level metrics (5 flows × 2 accounts, live through the API)

| Flow | Checks | Mean savings | Min net margin | Mean P(book) | Mean posterior σ | Mean latency |
|---|---|---|---|---|---|---|
| Cold-start | 8 / 8 | 12.5 % | 12.2 % | 0.25 | 0.085 | 373 ms |
| Persuadable | 10 / 10 | 10.8 % | 16.4 % | 0.67 | 0.162 | 392 ms |
| Sure Thing | 12 / 12 | 0.0 % | 24.2 % | 0.50 | 0.107 | 414 ms |
| Guardrails | 10 / 10 | 8.6 % | 15.0 % | 0.23 | 0.429 | 409 ms |
| Learning | 10 / 10 | 7.3 % | 13.4 % | 0.66 | 0.094 | 381 ms |

Flow runs measure about 390 ms mean (vs 269 ms in the benchmark) because ten different accounts are served through the live API while
CUDA and Chromium warm up on the same machine.

---

## 7. End-to-end flow scenarios (Streamlit tab 6, `GET /api/v1/flows`)

Five flows, **two real accounts each**, are executed live through every stage. For each account the tab shows the stage's
metrics for that request next to the offline quality of the model behind the stage, then a per-example check list and an
overall scorecard. Accounts are picked deterministically by scoring all 2,500 accounts with the trained uplift model; the
learning flow replays feedback on a private copy of the bandit, so viewing flows never changes live state. Last run: **50 / 50 checks pass**.

```mermaid
flowchart LR
    F1["1 Cold-start<br/>thin telemetry"] --> F2["2 Persuadable<br/>opaque saver"]
    F2 --> F3["3 Sure Thing<br/>suppression"]
    F3 --> F4["4 Guardrail stress<br/>strict policy, thin budget"]
    F4 --> F5["5 Online learning<br/>feedback moves posterior"]
```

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

### How each flow moves through the stages

| Flow | Stage 1 | Stage 2 | Stage 3a | Stage 3b | Stage 4 | Outcome |
|---|---|---|---|---|---|---|
| Cold-start | thin telemetry flagged; example 2 finds nothing under \$628 and returns over-budget options with a note (720 combos) | P(book) 0.43 and 0.08 | Persuadable / Lukewarm | non-control arms, σ ≈ 0.09 | 15 % clamped to 12.2 % margin | margin floor holds |
| Persuadable | 480–960 combos | P(book) 0.70 / 0.63 | gate open, +3.1 to +3.6 pts | Budget Saver / All-Inclusive | 13.6 % and 8.0 % | margins 16–20 % |
| Sure Thing | 360–600 combos | P(book) 0.56 / 0.44 | τ ≤ 0 → suppressed | 3 of 4 arms allowed | retail parity, no discount | margins 24–25 % kept |
| Guardrails | no flight meets Strict policy → **surfaced** exception | P(book) 0.26 / 0.20 | Persuadable | All-Inclusive, σ 0.32 / 0.54 | 8.5 % / 8.6 % | floor clear; flagged as uncertain |
| Learning | 480 / 960 combos | P(book) 0.74 / 0.58 | Persuadable / Sure Thing | Budget Saver / All-Inclusive | 14.5 % / none | posterior moves with feedback |

What each flow demonstrates, with the stage metrics behind it:

1. **Cold-start SMB.** Both accounts have sparsity ≥ 0.99 (almost no telemetry). The bandit still returns a non-control arm; its posterior is **not** wider than for dense accounts (mean σ 0.085, the lowest of the five flows), so telemetry sparsity does not by itself trigger extra exploration in this run. Example 2 also shows Stage 1 widening the search: no bundle fits \$628, so the engine returns over-budget options **with an explicit note** (720 valid combinations) and the 15 % discount is clamped to a 12.2 % margin.
2. **Persuadable.** Composite uplift is positive and large, the gate is open, and the applied discount stays in the 8–15 % band (8.0 % and 13.6 %). Stage 2 lifts P(book) after discounting (e.g. 0.70 for the best bundle); margins stay at 16–20 %.
3. **Sure Thing.** Composite uplift ≤ 0 → Budget-Saver arm masked (3/4 arms allowed), price at retail parity, margin 24–25 % kept instead of burnt on a hidden discount.
4. **Guardrail stress.** No flight satisfies a Strict policy for either trip, so Stage 1 applies a **surfaced** policy exception ("no flight satisfies Strict policy; policy exception applied … showing policy exceptions for approval"). Every priced bundle still clears the 12 % floor; mean posterior std is 3–5× higher than in dense flows (0.32 / 0.54 vs ≈ 0.1), so these cases are marked as uncertain.
5. **Online learning.** The booking+adoption event yields reward 7.79/event (margin + 1.5 adoption + 20 × predicted lift); after 50 replays the chosen arm's posterior mean rises 2.72 → 3.01 and its std shrinks. The decline yields reward −0.15; the mean falls 0.518 → 0.502. Std shrinkage is small (≈ 1–3 %) because the offline posterior is already built from ~42k events, which is the honest picture, not a demo artefact.

**Overall scorecard** (shown at the top of the tab): 50/50 flow checks · min net margin across all flows 12.2 % (floor 12 %) ·
best-policy DR value 2.40 vs logging 2.06 (**+16.6 %**; oracle 2.52) · 0 margin-floor / 0 discount-range violations across 180 audited bundles ·
benchmark latency mean 269 ms / p95 290 ms (flow runs through the live API ≈ 390 ms mean, see 6.3) · plus the stage-model table
(Stage 1 AUC 0.679/0.662/0.639 · DCNv2 AUC 0.73, margin MAE 0.011 · CATE Spearman 0.95 (NDR) / 0.10 (adoption) · Qini 94 % of oracle ·
cold-start regret 6,391 / 3,421 / 4,049 / 3,156 for random / ε-greedy / LinUCB / Neural-TS).

### Key findings and caveats

* The headline gain (+16.6 % policy value) is an **estimate on synthetic data**; the DR interval covers the true value for all nine policies, which is the real evidence it is trustworthy.
* LinUCB (α = 1) over-explores; tune α or prefer ε-greedy / Neural-TS for cold starts.
* Adoption uplift is weak (Spearman 0.10, negative Qini): use it as a secondary signal.
* Stage 3 is 88 % of latency; moving the forest inference to GPU or caching intervals is the obvious optimisation.
* Real-data deployment needs the offline numbers re-checked; synthetic effects are cleaner than real ones.

---

## 8. Run everything

```bash
bash run_e2e.sh          # install → data → train → pytest → Flask:5000 + Streamlit:8501 → Playwright → shutdown
SKIP_INSTALL=1 bash run_e2e.sh   # skip pip / playwright install
```
Outputs: `outputs/models/`, `outputs/metrics.json`, `outputs/charts/*.png` (10), `outputs/screenshots/*.png` (11), `outputs/logs/`.

Individual steps: `python -m src.data.synthetic_generator`, `python -m src.models.train_all`, `python -m src.api.app`,
`streamlit run src/ui/streamlit_app.py`. Swagger UI: <http://localhost:5000/apidocs/>.

| Step | Command | Result |
|---|---|---|
| 1 Data | `python -m src.data.synthetic_generator` | `data/*.parquet` (2,500 accounts, 3 × 500 items, 100k sessions, 60k logs) |
| 2 Train | `python -m src.models.train_all` | models, `metrics.json`, 10 charts (≈ 38 s on RTX 3090) |
| 3 Test | `pytest tests/test_pipeline.py` | 18 tests |
| 4 Serve | `python -m src.api.app` and `streamlit run src/ui/streamlit_app.py` | API :5000, UI :8501 |
| 5 E2E | `pytest tests/test_e2e_playwright.py` | 11 screenshots |

## 9. API

| Endpoint | Purpose |
|---|---|
| `GET /health` | CUDA/VRAM status, model load state, qwen endpoint connectivity |
| `GET /api/v1/accounts` | accounts + sparse telemetry profiles + NDR (filters: size, policy, sparse) |
| `POST /api/v1/recommend_bundle` | arm + UCB/Thompson bounds, CATE, top-3 bundles, opaque pricing, pitch, latency breakdown |
| `POST /api/v1/feedback` | online GPU bandit update (Sherman–Morrison) + persisted event |
| `GET /api/v1/ope_metrics` | IPS / SNIPS / DR with CIs, Qini AUC, per-arm reward distributions, margin audit |
| `GET /api/v1/flows` | 5 end-to-end flows × 2 real accounts: per-stage metrics, checks, overall scorecard (`?refresh=true` recomputes) |
| `GET /api/v1/analytics`, `/telemetry`, `/chart_audit`, `/charts[/name]` | UI data: uplift & bandit analytics, GPU/latency, VLM audit, chart PNGs |
| `POST /api/v1/bandit/reset` | restore the offline posterior |

## 10. Streamlit screenshots (`outputs/screenshots/`)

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

## 11. Presentation (`presentation/`)

`presentation/B2B_Contextual_Bundling_NBA_Engine.pptx` (57 slides, PDF copy alongside) covers the high-level documentation, the detailed
stage-by-stage flow, every model and a side-by-side comparison across the flows, overall / flow-level / stage-level metrics, the five
scenario stories told with the Streamlit screenshots, and an appendix (API, formulas, configuration, verification, layout) plus a glossary
with domain terms, ML terms and abbreviations. All numbers come from `outputs/metrics.json` and `GET /api/v1/flows`.

## 12. Notes & deviations from the brief

* **Python / env**: developed on Python 3.9 (code is 3.9–3.12 compatible). Streamlit is capped at 1.12 on 3.9.7 (it excludes that patch release); `st.tabs` works there.
* **FAISS-GPU** has no Windows wheel; retrieval uses PyTorch batched cosine similarity on the GPU (FAISS is auto-detected if installed).
* **CuPy** is not used; all tensor work is PyTorch.
* **Qwen endpoint**: configured via `.env` (`LLM_BASE_URL`, `LLM_MODEL`). A background probe (2 s timeout) gates calls; if unreachable, pitches use a deterministic template and chart audits a heuristic reading `metrics.json`. All tests run offline. The live VLM path was **not exercised** in this environment (no local server).
* `oracle_*` columns in `bandit_logs.parquet` are ground truth for validation only and never used as model inputs.
* Online bandit state is in memory (events are persisted to `data/feedback_events.jsonl`; `POST /api/v1/bandit/reset` restores the offline posterior).
* Mermaid diagrams render on GitHub and in most Markdown viewers; in a plain viewer they appear as code blocks.

## 13. Layout

```
config/settings.py            Pydantic settings, constants, device + XGBoost GPU param helpers
src/data/                     synthetic_generator, feature_store (tier pooling, cyclical encodings), catalog (GPU tensors), pricing_rules
src/models/                   candidate_gen, synergy_dcn, uplift_cate, contextual_bandit, ope_evaluator, charts, train_all, benchmark
src/services/                 bundling_engine (orchestrator), flows (end-to-end scenarios), qwen_client
src/api/                      app (Flask + Flasgger + CORS + JSON logs), routes
src/ui/streamlit_app.py       6-tab command center (talks only to the Flask API)
tests/                        test_pipeline.py (18 tests), test_e2e_playwright.py
presentation/                 57-slide deck (pptx + pdf)
outputs/                      models, charts (10), screenshots (11), metrics.json, logs
```
