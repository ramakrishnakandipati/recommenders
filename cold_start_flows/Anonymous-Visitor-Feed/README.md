# Anonymous Visitor Feed & Cold-Start Recommender

A GPU-accelerated feed for visitors with **zero history**. A **contextual bandit** (batched LinUCB / Thompson sampling on CUDA) serves the landing feed (t=0) from passive context only. Once clicks arrive, a **SASRec** session transformer turns the events into an intent vector, a vector index retrieves 50 candidates, and a **hybrid reranker** blends SASRec affinity with a decaying bandit exploration bonus, then applies **MMR** and a **>=3 sub-categories above the fold** guardrail. A local **qwen3-vl-30b-a3b-instruct** (OpenAI-compatible, `http://127.0.0.1:1234/v1`) tags brand-new SKUs and explains feeds; everything degrades gracefully when the LLM is offline.

> All data is **synthetic** (2,500 SKUs, 15,000 sessions, seed 42). Lifts depend on the simulator's click model, so read the comparisons as *relative* evidence, not production forecasts. See [Caveats](#12-design-notes-and-caveats).

## Contents

1. [The problem and the idea](#1-the-problem-and-the-idea)
2. [Architecture](#2-architecture)
3. [Request lifecycle, step by step](#3-request-lifecycle-step-by-step)
4. [Flow diagrams for each stage](#4-flow-diagrams-for-each-stage)
5. [Models](#5-models)
6. [End-to-end flows (5 flows x 2 examples)](#6-end-to-end-flows-5-flows-x-2-examples)
7. [Metrics](#7-metrics)
8. [Model comparison across the flows](#8-model-comparison-across-the-flows)
9. [Run it](#9-run-it)
10. [API, configuration and repository layout](#10-api-configuration-and-repository-layout)
11. [Screenshots and plots](#11-screenshots-and-plots)
12. [Design notes and caveats](#12-design-notes-and-caveats)
13. [Presentation](#13-presentation)

---

## 1. The problem and the idea

An anonymous visitor has no profile, purchases or clicks. The only information is **passive context** (campaign, referrer, device, region, hour). In the simulator 80% of first sessions bounce and only 1.5% buy, so a weak first feed wastes paid traffic. Intent then appears quickly: two or three clicks tell us what the visitor wants.

| Regime | What we know | Tool | Risk it manages |
|---|---|---|---|
| **t = 0** (zero-click) | Arrival context only | Contextual bandit (LinUCB / Thompson) | Explore vs exploit with no data |
| **t >= 1** (in-session) | Ordered events: view, dwell, add, filter | SASRec intent vector + decaying bandit bonus | Locking in too early, filter bubbles |
| **New SKU** (any t) | No interactions at all | LLM tags + neighbour embedding + exposure floor | Items that can never be discovered |

**KPIs:** bounce rate (lower), first-session CVR (higher), intent share of the feed (higher), diversity guardrail (>=3 sub-categories in the top 6), p99 latency (<30 ms model path), cold-SKU discoverability.

## 2. Architecture

### 2.1 System overview

```mermaid
flowchart LR
    V["Anonymous visitor<br/>context + events"] --> API["Flask API<br/>/recommend /feedback<br/>Swagger + validation"]
    UI["Streamlit workbench<br/>6 tabs"] --> PIPE
    API --> PIPE
    subgraph PIPE["Pipeline (src/pipeline.py)"]
        direction TB
        ENC["Context encoder<br/>32-d vector x"] --> BAN["GPU bandit<br/>LinUCB / Thompson<br/>24 arms"]
        EV["Session events"] --> SAS["SASRec<br/>intent vector u_t"]
        SAS --> IDX["Vector index<br/>top-50"]
        BAN --> RR["Hybrid reranker<br/>score + MMR + guardrail<br/>+ cold-SKU floor"]
        IDX --> RR
    end
    PIPE --> OUT["Feed: 10 items<br/>propensity, explore/exploit,<br/>stage, latency"]
    API <--> SS[("Session store<br/>TTL, thread-safe")]
    FB["Feedback<br/>shaped reward"] --> BAN
    LLM["Local LLM<br/>qwen3-vl"] -.-> PIPE
    LLM -.-> API
```

### 2.2 Components

| Component | File | Responsibility |
|---|---|---|
| Config | `config.yaml`, `src/config.py` | All hyper-parameters, reward weights, ports, LLM endpoint; device manager and bf16 helper |
| Data generator | `src/data_generator.py` | 2,500-SKU catalog (8 categories x 3 collections x 2 sub-categories), 15,000 sessions with exact logged propensities |
| Bandit | `src/models/contextual_bandit.py` | Disjoint LinUCB and linear Thompson sampling; `A [K,d,d]`, `b [K,d]` on CUDA; batched solve; online update |
| SASRec | `src/models/sasrec.py` | Causal transformer over the last 20 events; attention weights exposed for the heatmap |
| Index | `src/retrieval/faiss_index.py` | Exact inner-product search (FAISS-GPU if available, otherwise torch-CUDA), hot-add of new SKUs |
| Reranker | `src/retrieval/reranker.py` | Hybrid score, MMR, diversity guardrail, explore/exploit tagging, propensities |
| Pipeline | `src/pipeline.py` | `recommend(..., policy=...)`, `feedback`, cold-start hot-add, latency breakdown |
| LLM client | `src/llm_enricher.py` | SKU tagging and explanations with rule-based fallback |
| Session store | `src/session_store.py` | In-memory, TTL, Redis-like interface |
| API / UI | `api/app.py`, `ui/streamlit_app.py` | 6 REST endpoints with Swagger; 6-tab workbench |
| Evaluation | `src/evaluate.py`, `src/flows.py`, `src/model_comparison.py` | Ranking, OPE, regret, latency; end-to-end flows; six-policy comparison |

### 2.3 Offline lifecycle

```mermaid
flowchart LR
    A["1. Generate data<br/>catalog + sessions<br/>exact propensities"] --> B["2. Train<br/>SASRec on GPU<br/>bandit warm-start"]
    B --> C["3. Evaluate<br/>HR/NDCG, coverage, ILD<br/>IPS/SNIPS/DR, regret, latency"]
    C --> D["4. Flows<br/>5 flows x 2 examples<br/>stage + overall metrics"]
    D --> E["5. Compare<br/>6 policies x 10 journeys"]
    E --> F["6. Test<br/>pytest + Playwright<br/>13 screenshots"]
```

`run_e2e.sh` runs all steps and stops at the first failure. Everything lands in `outputs/{data,models,indices,visualizations,metrics,logs,screenshots}`.

## 3. Request lifecycle, step by step

```mermaid
sequenceDiagram
    participant C as Client / UI
    participant A as Flask API
    participant S as Session store
    participant P as Pipeline
    participant G as GPU models
    C->>A: POST /feed/recommend (session_id, context, events)
    A->>A: validate (400 on bad input)
    A->>S: load or create session
    A->>P: recommend(session, context, events)
    P->>G: encode context, bandit mu and variance per arm
    alt no events (t = 0)
        P->>P: slate from top bandit arms (alpha = alpha0)
    else events present (t >= 1)
        P->>G: SASRec(last 20 events) gives u_t
        P->>G: index.search(u_t, 50)
        P->>P: hybrid score, MMR, guardrail, cold-SKU floor
    end
    P-->>A: items, propensities, stage, alpha, latency breakdown
    A-->>C: JSON (X-Response-Time-ms)
    C->>A: POST /feed/feedback (item, action)
    A->>P: shaped reward, A += x x', b += r x
```

| Step | What happens | Output |
|---|---|---|
| 1. Request | `POST /api/v1/feed/recommend` with `session_id`, `context`, `events`, `top_k`. Pydantic validates; bad input returns 400 | Validated request |
| 2. Session | The session store loads or creates the session (TTL); events in the request replace stored events | Session state |
| 3. Encode context | One-hot source, campaign, referrer, device, geo + cyclic hour + bias gives a 32-d vector `x` | `x` |
| 4. Score | Bandit returns a mean `mu` and variance per collection (24 arms, one batched solve on CUDA). If events exist, SASRec encodes them into `u_t` | `mu`, `var`, `u_t` |
| 5. Retrieve | t=0: candidates from the top bandit arms. t>=1: top-50 by inner product with `u_t`, seen items removed | Candidates |
| 6. Rerank | Hybrid score, MMR, guardrail, cold-SKU floor | 10 ordered items |
| 7. Respond | Items with propensity, explore/exploit tag, stage name, `alpha`, sub-categories above the fold, per-component latency | JSON |
| 8. Feedback | The visitor acts; `/feedback` maps the action to a shaped reward and updates the bandit on the GPU; the event is appended to the session | Updated bandit |

## 4. Flow diagrams for each stage

### 4.1 Stage A: zero-click landing (t = 0)

```mermaid
flowchart TD
    A["Arrival context<br/>utm, referrer, device, geo, hour"] --> B["Encode to x (32-d)"]
    B --> C["Per collection: UCB = mu + alpha0 * sqrt(x' A^-1 x)<br/>alpha0 = 0.3"]
    C --> D["Take top-6 collections"]
    D --> E["Candidates = their most popular unseen items"]
    E --> F["MMR (lambda 0.7) + guardrail<br/>at least 3 sub-categories in top 6"]
    F --> G["Tag explore / exploit<br/>propensity per item"]
    G --> H["Stage: zero_click_bandit"]
```

1. **Why a bandit and not SASRec?** SASRec needs events; with none it has nothing to say. The bandit uses context to pick promising collections and its variance term deliberately tries uncertain ones, which feeds the learning loop.
2. **Why `alpha0` is large here.** With no in-session evidence, exploration is at its maximum.
3. **Explore tag.** An item is tagged *explore* when it would not be in the slate if the bandit bonus were zero.

### 4.2 Stage B: in-session hybrid (t >= 1)

```mermaid
flowchart TD
    E["Events: item, action, time delta<br/>(last 20, left-padded)"] --> S["SASRec (2 layers, 2 heads, causal)"]
    S --> U["Intent vector u_t (64-d)"]
    U --> R["Index search: top-50 unseen items"]
    R --> SC["Score each candidate:<br/>z(SASRec) + 0.5 z(mu_arm) + 0.45 * alpha(k)/alpha0 * z(sqrt var)"]
    BAN["Bandit mu and variance<br/>for the item's collection"] --> SC
    SC --> M["MMR lambda 0.7"]
    M --> G["Guardrail: at least 3 sub-categories in top 6<br/>(swap in, never duplicate)"]
    G --> C["Cold-SKU floor: matching zero-history SKU<br/>gets the last slot until 30 impressions"]
    C --> O["Stage: hybrid_sasrec_bandit"]
```

1. **Intent vector.** SASRec sums item content + ID embedding, action embedding, position and time-delta encodings and returns the hidden state at the last position.
2. **Decaying exploration.** `alpha(k) = alpha0 / sqrt(k+1)` where `k` is the number of events so far. After 3 events alpha is about 0.15; the bandit is a small nudge, SASRec leads.
3. **Guardrail.** Applied after MMR so diversity is a hard rule, not a soft preference.

### 4.3 Stage C: feedback and reward shaping

```mermaid
flowchart LR
    ACT["Visitor action"] --> MAP{"Map to reward"}
    MAP -->|"bounce"| R1["-1.0"]
    MAP -->|"click / dwell"| R2["+0.1"]
    MAP -->|"add to cart"| R3["+0.5"]
    MAP -->|"purchase"| R4["2 x margin"]
    R1 --> UPD["Arm = collection of the item<br/>A += x x', b += r x (CUDA)<br/>k += 1"]
    R2 --> UPD
    R3 --> UPD
    R4 --> UPD
    UPD --> SESS["Append event to session<br/>so SASRec sees it next time"]
```

| Visitor action | Reward | Why |
|---|---|---|
| Immediate bounce | -1.0 | The feed failed: strongest negative signal |
| Engaged click / dwell | +0.1 | Weak positive: interest, not yet value |
| Add to cart | +0.5 | Strong intent |
| First-session purchase | 2.0 x margin | Profit-weighted: a 40%-margin item gives +0.8 |

### 4.4 Stage D: cold-start SKU ingestion

```mermaid
flowchart LR
    A["POST /catalog/cold-start<br/>name, description,<br/>category, price, margin"] --> B["LLM enrichment<br/>intent tags, occasions, style<br/>(fallback: rules)"]
    B --> C["Embed<br/>sub-category neighbour mean<br/>scaled to neighbour norm<br/>+ text vector"]
    C --> D["Hot-add<br/>model table row + index row<br/>(no retraining)"]
    D --> E["Serve<br/>neutral SASRec prior (median score)<br/>+ decaying exposure bonus<br/>+ last slot until 30 impressions"]
```

SASRec scores a zero-history item arbitrarily (we measured -7.5 against 1.6 to 4.5 for known items), so the pipeline replaces its affinity with the median candidate score and adds a decaying `cold_boost`. Without the exposure floor a matching new SKU surfaced in only about 3 of 4 test runs; with it, 8 of 8.

### 4.5 Stage E: LLM usage and fallback

```mermaid
flowchart TD
    R["Request needing the LLM<br/>(SKU tags or explanation)"] --> H{"LLM online?<br/>timeout 20 s, no retries"}
    H -->|"yes"| L["qwen3-vl returns JSON tags<br/>or a short explanation"]
    H -->|"no"| F["Rule-based tags<br/>templated explanation<br/>source = fallback"]
    L --> U["Used in embedding / UI"]
    F --> U
```

The LLM is never on the ranking path, so an outage cannot hurt ranking or latency. `/health` reports LLM connectivity.

## 5. Models

| Model / policy | Role | Input | Output | Where it runs | Used when |
|---|---|---|---|---|---|
| LinUCB (disjoint) | Contextual bandit with optimism | context `x` (32-d) | `mu`, variance per arm | CUDA, batched solve | t = 0 and as a bonus at t >= 1 |
| Linear Thompson sampling | Bandit with posterior sampling | context `x` | sampled score per arm | CUDA, Cholesky | alternative explorer |
| SASRec | Session transformer | last 20 events | intent vector `u_t` (64-d) | CUDA, bf16 | t >= 1 |
| Vector retrieval | Exact inner-product search | `u_t`, item table | top-50 ids | CUDA (`torch-cuda-exact`) | t >= 1 |
| Hybrid reranker | Blend + MMR + guardrail | candidates, scores | final 10-item slate | CPU (numpy) | always |
| Popularity / Random | Baselines | catalog | top-10 / random-10 | CPU | comparison only |

**LinUCB.** One ridge regression per collection: `A_a = lambda I + sum x x'`, `b_a = sum r x`, `mu_a(x) = x' A_a^-1 b_a`, score `mu + alpha * sqrt(x' A_a^-1 x)`. State is `A [24,32,32]`, `b [24,32]` on CUDA; one `torch.linalg.solve` scores all arms; `update_batch` uses `einsum` so the offline warm-start is one GPU op. A unit test checks equality with the closed-form ridge solution.

**Thompson sampling.** Same statistics, but each arm's parameters are sampled from `N(A^-1 b, v^2 A^-1)` (`v = 0.5`) via Cholesky; exploration comes from sampling noise rather than an explicit bonus.

**SASRec.** Causal multi-head self-attention (L = 20, dim 64, 2 heads, 2 layers). Input is a frozen content-embedding projection + learned ID embedding + action embedding + sinusoidal position and time-delta encodings. Left padding with the diagonal always visible so padded rows never produce NaN. Trained with sampled BCE (128 negatives), AdamW, bf16 autocast, 60 epochs in 12 s.

**Hybrid reranker.** `score = z(SASRec) + 0.5 z(mu) + 0.45 * alpha(k)/alpha0 * z(sqrt var)`, then MMR (`lambda = 0.7`), the guardrail, and the cold-SKU floor. The cold-SKU injection and the floor apply only to the `hybrid` policy.

**Baselines.** *Random*: 10 random unseen items. *Popularity*: top-10 popular unseen items (also SASRec-only's t=0 fallback). They exist to make the gains interpretable.

## 6. End-to-end flows (5 flows x 2 examples)

Run with `python -m src.flows` or Streamlit tab 6. A scripted anonymous visitor acts on the live feed (click, dwell, add-to-cart, purchase, bounce) or, when the feed has no matching item, navigates via catalog search (counted as a *miss* in the feed-pick rate). Every action goes through the real feedback path (session state + online GPU bandit update); the bandit state is restored afterwards so runs are reproducible.

A **stage** is one feed served: stage 0 is the zero-click feed, stage *k* is after *k* actions. **Intent share** is the fraction of the 10 feed items in the visitor's intent category (the primary metric; sub-category share is capped near 0.3 by MMR by design).

```mermaid
flowchart LR
    S0["Stage 0<br/>zero-click feed<br/>(bandit)"] --> A1["Visitor action 1"]
    A1 --> S1["Stage 1<br/>hybrid feed<br/>(SASRec hand-off)"]
    S1 --> A2["Visitor action 2"]
    A2 --> S2["Stage 2 ... n<br/>alpha shrinks,<br/>intent share rises"]
    S2 --> END["Outcome<br/>purchase / add to cart /<br/>engaged click / bounce"]
    A1 -.-> FB["feedback: shaped reward<br/>+ bandit update"]
    A2 -.-> FB
```

### 6.1 Flow diagrams

**F1. Zero-click landing**: does context alone give a relevant first feed?
```mermaid
flowchart LR
    A["Land from TikTok or Google<br/>no events"] --> B["Bandit slate<br/>(stage 0)"] --> C["Visitor clicks a matching item"] --> D["Hybrid feed<br/>intent share to 100%"]
```
**F2. Intent lock-in**: does the feed lock onto a category after a few actions?
```mermaid
flowchart LR
    A["Stage 0 bandit"] --> B["click / dwell"] --> C["SASRec hand-off<br/>(stage 1)"] --> D["add to cart"] --> E["feed concentrates<br/>on intent"]
```
**F3. Cart to purchase and reward shaping**: two endings for the same funnel.
```mermaid
flowchart LR
    A["click"] --> B["dwell"] --> C["add to cart (+0.5)"]
    C --> D["purchase<br/>2 x margin"]
    C --> E["bounce (-1.0)<br/>cart abandoned"]
```
**F4. Mid-session intent shift**: how fast does the feed follow a change of mind?
```mermaid
flowchart LR
    A["3 actions in category A"] --> B["filter_click on category B"] --> C["feed re-ranks<br/>(alpha already decayed)"] --> D["category B share rises<br/>within 1 action"]
```
**F5. Cold-start SKU**: ingestion, surfacing and conversion.
```mermaid
flowchart LR
    A["Ingest new SKU<br/>LLM tags + hot-add"] --> B["Matching visitor lands"] --> C["SKU in feed from stage 0<br/>(exposure floor)"] --> D["click, add to cart,<br/>purchase"]
```

### 6.2 Overall metrics for the 10 journeys (hybrid policy)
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

**Across all 10 journeys:** mean intent-share lift **+44 pp**, 2 first-session purchases, mean stage latency **11.0 ms** (max 97.7 ms), at least **4** sub-categories above the fold in every stage.

### 6.3 Flow-level aggregates (mean of the two examples)

| Flow | Intent share t0 | Intent share end | Lift | Mean shaped reward | Mean latency ms | Min sub-cats above fold |
|---|---|---|---|---|---|---|
| F1 Zero-click landing | 0.15 | 1.00 | 0.85 | 0.10 | 7.7 | 5.0 |
| F2 Intent lock-in | 0.40 | 0.55 | 0.15 | 0.80 | 8.9 | 5.0 |
| F3 Cart to purchase | 0.15 | 0.60 | 0.45 | 0.50 | 8.6 | 4.0 |
| F4 Intent shift | 0.10 | 0.60 | 0.50 | 0.70 | 14.8 | 4.0 |
| F5 Cold-start SKU | 0.50 | 0.75 | 0.25 | 1.00 | 14.8 | 4.5 |

### 6.4 What each flow shows

| Flow | Finding |
|---|---|
| **F1** | One click moves the intent category from 10-20% of the feed to 100%. Both visitors were served directly from the feed (feed-pick rate 1.0), so context alone was enough for a relevant first feed. Exploration share and alpha fall as soon as the first event arrives. |
| **F2** | Serums starts at 0.80 intent share (context already pointed at Beauty) and locks in to 1.00. **Trail shoes is the weakest journey**: the intent category only reaches 0.10 of the feed and the visitor had to use search in 3 of 4 steps (feed-pick 0.25), because SASRec is weak on rarer sub-categories (small training set). |
| **F3** | Purchase journey earns +1.40 (profit-weighted purchase); the abandon journey ends at -0.40 after a bounce. The bandit receives the negative reward on the abandoned arm. |
| **F4** | After the shift (filter click on a new category) the new intent reaches at least 40% of the feed within one action in both examples; Road Shoes to Smartwatches ends at 0.80. Sub-category share stays low because MMR spreads the slate. |
| **F5** | Both LLM-tagged SKUs are in the feed from stage 0 (exposure floor), best rank 2 and 1, and both visitors convert (purchase, add to cart). No retraining or index rebuild. |

![flows intent match](outputs/visualizations/flows_intent_match.png)

### 6.5 Stage-level metrics for every journey

Columns: `Intent` = intent-category share of the feed, `Sub` = sub-category share, `1st rank` = rank of the first intent item, `Fold` = distinct sub-categories in the top 6, `Expl/Expt` = explore / exploit counts, `ILD` = intra-list diversity, `ms` = total latency. The last row of each table is the feed after the final action.

<details><summary><b>F1 - TikTok / iOS / 9pm</b> (engaged_click, intent share 0.20 -> 1.00, reward +0.10)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.20 | - | 4 | 5 | 2/8 | 0.30 | 0.72 | 0.10 | 6.9 |
| 1 | (end) | hybrid | 1.00 | - | 1 | 5 | 0/10 | 0.21 | 0.58 | 0.00 | 8.9 |

</details>

<details><summary><b>F1 - Google / Windows / 10am</b> (engaged_click, intent share 0.10 -> 1.00, reward +0.10)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.10 | - | 9 | 6 | 2/8 | 0.30 | 0.86 | 0.10 | 6.5 |
| 1 | (end) | hybrid | 1.00 | - | 1 | 5 | 1/9 | 0.21 | 0.61 | 0.00 | 8.5 |

</details>

<details><summary><b>F2 - Trail shoes (Google / Windows)</b> (add_to_cart, intent share 0.00 -> 0.10, reward +0.80)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.00 | 0.00 | - | 6 | 3/7 | 0.30 | 0.86 | 0.10 | 6.6 |
| 1 | dwell_10s | hybrid | 0.10 | 0.00 | - | 6 | 2/8 | 0.21 | 0.96 | 0.10 | 9.3 |
| 2 | dwell_10s | hybrid | 0.00 | 0.00 | - | 6 | 0/10 | 0.17 | 0.93 | 0.10 | 8.9 |
| 3 | add_to_cart | hybrid | 0.30 | 0.10 | 4 | 6 | 2/8 | 0.15 | 0.96 | 0.50 | 9.5 |
| 4 | (end) | hybrid | 0.10 | 0.00 | - | 6 | 1/9 | 0.13 | 0.96 | 0.00 | 10.7 |

</details>

<details><summary><b>F2 - Serums (Instagram / iOS)</b> (add_to_cart, intent share 0.80 -> 1.00, reward +0.80)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.80 | 0.30 | 2 | 5 | 3/7 | 0.30 | 0.74 | 0.10 | 6.8 |
| 1 | dwell_10s | hybrid | 1.00 | 0.30 | 2 | 5 | 0/10 | 0.21 | 0.58 | 0.10 | 9.6 |
| 2 | click | hybrid | 1.00 | 0.30 | 1 | 4 | 1/9 | 0.17 | 0.54 | 0.10 | 9.2 |
| 3 | add_to_cart | hybrid | 1.00 | 0.20 | 3 | 5 | 0/10 | 0.15 | 0.60 | 0.50 | 9.6 |
| 4 | (end) | hybrid | 1.00 | 0.30 | 1 | 4 | 0/10 | 0.13 | 0.57 | 0.00 | 8.8 |

</details>

<details><summary><b>F3 - Earbuds: purchase</b> (first_session_purchase, intent share 0.30 -> 0.60, reward +1.40)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.30 | 0.10 | 6 | 4 | 1/9 | 0.30 | 0.60 | 0.10 | 6.8 |
| 1 | dwell_10s | hybrid | 0.50 | 0.10 | 5 | 6 | 3/7 | 0.21 | 0.90 | 0.10 | 8.6 |
| 2 | add_to_cart | hybrid | 0.70 | 0.20 | 1 | 5 | 2/8 | 0.17 | 0.84 | 0.50 | 9.5 |
| 3 | purchase | hybrid | 0.70 | 0.30 | 1 | 5 | 1/9 | 0.15 | 0.79 | 0.70 | 9.2 |
| 4 | (end) | hybrid | 0.60 | 0.20 | 1 | 6 | 0/10 | 0.13 | 0.88 | 0.00 | 9.1 |

</details>

<details><summary><b>F3 - Yoga mats: cart abandon</b> (cart_abandon_bounce, intent share 0.00 -> 0.60, reward -0.40)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.00 | 0.00 | - | 4 | 5/5 | 0.30 | 0.81 | 0.10 | 7.0 |
| 1 | add_to_cart | hybrid | 0.50 | 0.10 | 4 | 6 | 1/9 | 0.21 | 0.88 | 0.50 | 9.5 |
| 2 | bounce | hybrid | 0.60 | 0.20 | 3 | 4 | 0/10 | 0.17 | 0.82 | -1.00 | 8.9 |

</details>

<details><summary><b>F4 - Road Shoes -> Smartwatches</b> (engaged_click, intent share 0.00 -> 0.80, reward +0.70)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.00 | 0.00 | - | 4 | 3/7 | 0.30 | 0.76 | 0.10 | 6.7 |
| 1 | dwell_10s | hybrid | 0.00 | 0.00 | - | 6 | 1/9 | 0.21 | 0.97 | 0.10 | 9.9 |
| 2 | dwell_10s | hybrid | 0.20 | 0.10 | 4 | 6 | 0/10 | 0.17 | 0.86 | 0.10 | 8.8 |
| 3 | filter_click | hybrid | 0.00 | 0.00 | - | 6 | 1/9 | 0.15 | 0.89 | 0.10 | 9.3 |
| 4 | dwell_10s | hybrid | 0.40 | 0.10 | 10 | 6 | 0/10 | 0.13 | 0.83 | 0.10 | 9.5 |
| 5 | click | hybrid | 0.40 | 0.00 | - | 6 | 1/9 | 0.12 | 0.92 | 0.10 | 8.5 |
| 6 | dwell_10s | hybrid | 0.40 | 0.10 | 8 | 6 | 0/10 | 0.11 | 0.92 | 0.10 | 9.7 |
| 7 | (end) | hybrid | 0.80 | 0.10 | 1 | 6 | 1/9 | 0.11 | 0.80 | 0.00 | 12.3 |

</details>

<details><summary><b>F4 - Lipstick -> Tents</b> (engaged_click, intent share 0.20 -> 0.40, reward +0.70)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.20 | 0.00 | - | 4 | 4/6 | 0.30 | 0.70 | 0.10 | 7.1 |
| 1 | dwell_10s | hybrid | 1.00 | 0.10 | 5 | 5 | 0/10 | 0.21 | 0.57 | 0.10 | 10.0 |
| 2 | dwell_10s | hybrid | 1.00 | 0.30 | 2 | 5 | 0/10 | 0.17 | 0.63 | 0.10 | 10.3 |
| 3 | filter_click | hybrid | 0.00 | 0.00 | - | 4 | 1/9 | 0.15 | 0.55 | 0.10 | 9.0 |
| 4 | dwell_10s | hybrid | 0.40 | 0.10 | 1 | 6 | 0/10 | 0.13 | 0.88 | 0.10 | 9.2 |
| 5 | click | hybrid | 0.20 | 0.00 | - | 5 | 1/9 | 0.12 | 0.63 | 0.10 | 97.7 |
| 6 | dwell_10s | hybrid | 0.60 | 0.10 | 8 | 6 | 1/9 | 0.11 | 0.80 | 0.10 | 9.9 |
| 7 | (end) | hybrid | 0.40 | 0.10 | 10 | 6 | 1/9 | 0.11 | 0.86 | 0.00 | 9.2 |

</details>

<details><summary><b>F5 - New trail runner</b> (first_session_purchase, intent share 0.20 -> 0.50, reward +1.10)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.20 | 0.10 | 2 | 5 | 4/6 | 0.30 | 0.94 | 0.10 | 9.0 |
| 1 | dwell_10s | hybrid | 0.20 | 0.10 | 4 | 6 | 2/8 | 0.21 | 0.95 | 0.10 | 24.5 |
| 2 | dwell_10s | hybrid | 0.10 | 0.10 | 4 | 6 | 1/9 | 0.17 | 0.95 | 0.10 | 27.0 |
| 3 | click | hybrid | 0.40 | 0.20 | 2 | 6 | 3/7 | 0.15 | 0.94 | 0.10 | 12.0 |
| 4 | purchase | hybrid | 0.50 | 0.30 | 2 | 6 | 1/9 | 0.13 | 0.83 | 0.70 | 10.2 |
| 5 | (end) | hybrid | 0.50 | 0.30 | 2 | 6 | 1/9 | 0.12 | 0.82 | 0.00 | 10.5 |

</details>

<details><summary><b>F5 - New vitamin-C serum</b> (add_to_cart, intent share 0.80 -> 1.00, reward +0.90)</summary>

| Stage | Action | Feed policy | Intent | Sub | 1st rank | Fold | Expl/Expt | alpha | ILD | Reward | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | click | bandit | 0.80 | 0.20 | 1 | 6 | 5/5 | 0.30 | 0.78 | 0.10 | 9.2 |
| 1 | dwell_10s | hybrid | 1.00 | 0.30 | 1 | 6 | 0/10 | 0.21 | 0.58 | 0.10 | 12.4 |
| 2 | dwell_10s | hybrid | 1.00 | 0.30 | 1 | 4 | 1/9 | 0.17 | 0.59 | 0.10 | 19.7 |
| 3 | click | hybrid | 1.00 | 0.30 | 1 | 5 | 1/9 | 0.15 | 0.61 | 0.10 | 20.7 |
| 4 | add_to_cart | hybrid | 1.00 | 0.50 | 1 | 5 | 2/8 | 0.13 | 0.51 | 0.50 | 10.0 |
| 5 | (end) | hybrid | 1.00 | 0.50 | 1 | 4 | 1/9 | 0.12 | 0.51 | 0.00 | 12.8 |

</details>

## 7. Metrics

### 7.1 Metric definitions

| Metric | Definition | Better |
|---|---|---|
| Bounce rate | Share of sessions with an immediate bounce (logged, or an OPE estimate) | lower |
| First-session CVR | Share of sessions ending in a purchase | higher |
| Intent share | Share of the 10 feed items in the visitor's intent category (sub-category share also reported) | higher |
| Feed-pick rate | Share of journey steps where the wanted item was in the feed (no search needed) | higher |
| HR@10 / NDCG@10 | Held-out next item appears in the top 10 / rank-discounted version | higher |
| Catalog coverage | Share of the catalog appearing in any evaluated slate | higher |
| Intra-list diversity (ILD) | 1 - mean pairwise cosine similarity of the 10 items | higher |
| Sub-categories above the fold | Distinct sub-categories in the top 6 slots (guardrail: at least 3) | higher |
| Cumulative regret | Sum over sessions of (best arm's expected reward - chosen arm's) | lower |
| p50 / p95 / p99 latency | Percentiles of total pipeline time in ms | lower |
| ESS | Effective sample size of OPE importance weights; low means unreliable | higher |

### 7.2 Off-policy evaluation of the t = 0 policies

OPE answers: *what would have happened if we had served this policy, using only logged data?* It uses the test split (2,250 sessions), exact logged propensities, weight clipping at 20, a per-arm ridge reward model for DR, and bootstrap CIs. "Sim. truth" is the exact expected bounce rate under the simulator's click model, a sanity check on the estimators.

```
w     = min( pi(a|x) / mu(a|x), 20 )
IPS   = mean( w * y )
SNIPS = sum( w * y ) / sum( w )
DR    = mean( sum_a pi(a|x) q(x,a) + w * (y - q(x, a_logged)) )
```

| Policy | Bounce IPS / SNIPS / **DR** | 95% CI (DR) | Sim. truth | CVR IPS / SNIPS / **DR** | ESS |
|---|---|---|---|---|---|
| Logging policy | 0.800 | - | 0.803 | 0.0169 | - |
| Uniform random | 0.856 / 0.869 / **0.870** | [0.854, 0.884] | 0.867 | 0.0126 / 0.0128 / **0.0124** | 1266 |
| Global best arm (non-contextual) | 0.743 / 0.805 / **0.812** | [0.778, 0.846] | 0.771 | 0.0083 / 0.0090 / **0.0093** | 302 |
| LinUCB bandit | 0.699 / 0.747 / **0.737** | [0.686, 0.791] | 0.733 | 0.0252 / 0.0270 / **0.0294** | 269 |
| Thompson sampling | 0.766 / 0.774 / **0.772** | [0.733, 0.817] | 0.760 | 0.0269 / 0.0272 / **0.0289** | 365 |

**Reading it.** LinUCB lowers bounce from 80.0% to about 73.7% (DR) and raises first-session CVR from 1.69% to about 2.94%. DR agrees with the simulator's truth (0.733); IPS is noisier and SNIPS shrinks toward the logging value when ESS is low (about 270 of 2,250 for the learned policies). The uniform-random policy is *worse* than logging, confirming the estimators move in the right direction. The oracle bounce rate is about 0.41, so the linear bandit leaves headroom. The logging policy mixes 45% uniform exploration so every arm has support; an earlier near-deterministic logger left rarely chosen arms unlearned and made the bandit worse than random.

### 7.3 Ranking quality, diversity and regret

| Metric | Value | Notes |
|---|---|---|
| SASRec next-item HR@10 | 6.9% | test sessions with at least 3 events (n=449); ceiling about 13% with ~52 items per sub-category |
| SASRec next-item NDCG@10 | 3.6% | popularity baseline: 0% |
| Hybrid slate HR@10 / NDCG@10 | 4.7% / 2.5% | gives accuracy back for diversity and exploration |
| Catalog coverage | 39.6% | share of catalog appearing in evaluated slates |
| Intra-list diversity | 0.70 | 1 = all different |
| Sub-categories above the fold | 5.10 mean; 100% of slates at least 3 | guardrail |
| Cumulative regret, 6,000 online sessions | LinUCB 2,132 / Thompson 2,753 / random 3,039 | lower is better |
| SASRec training | 60 epochs, 12 s | best val NDCG@10 0.0278 |

### 7.4 Latency (GPU, 300 requests per stage after warm-up, ms)

| Component | Zero-click p50 | p95 | p99 | Hybrid p50 | p95 | p99 |
|---|---|---|---|---|---|---|
| context_encode | 0.48 | 0.56 | 1.44 | 0.54 | 0.67 | 1.71 |
| bandit | 0.85 | 1.10 | 2.22 | 0.98 | 1.20 | 2.72 |
| sasrec | 0.00 | 0.00 | 0.00 | 3.03 | 4.73 | 5.91 |
| retrieve | 0.82 | 0.90 | 0.95 | 0.43 | 0.53 | 0.79 |
| rerank | 4.10 | 4.55 | 4.90 | 4.15 | 4.67 | 5.05 |
| total | 7.01 | 7.93 | 8.62 | 9.97 | 12.61 | 13.61 |

Device NVIDIA GeForce RTX 3090, torch 2.8.0+cu128, index backend `torch-cuda-exact`. Meets the <30 ms p99 target. The LLM is not on the ranking path.

## 8. Model comparison across the flows

`python -m src.model_comparison` replays the same 10 journeys with six ranking policies through `Pipeline.recommend(..., policy=...)`. Only the ranking changes; the scripted visitor, bandit restore and metrics are identical. Output: `outputs/metrics/model_comparison.json`, `model_comparison_overall.csv`, `model_comparison_stage_metrics.csv`.

| Policy | How it ranks | What it cannot do |
|---|---|---|
| Random | 10 random unseen items | Any personalisation |
| Popularity | Top-10 popular unseen items | Use context or events |
| LinUCB bandit (`bandit_only`) | Context to collections; same slate logic at every step | React to in-session behaviour |
| Thompson sampling | Same, with posterior sampling | Stable slates; follow intent |
| SASRec only | Top-10 by `u_t` once events exist; popularity at t=0 | Diversity guarantee, exploration, cold SKUs |
| **Hybrid** (production) | All components + MMR + guardrail + cold floor | Beat SASRec on raw HR@10 (trades accuracy for diversity) |

### 8.1 Overall comparison (all 10 journeys)

| Policy | Mean intent share | Final intent share | Feed-pick rate | Sub-cats above fold | ILD | HR@10 | NDCG@10 | Slates >=3 sub-cats | p99 ms (2 events) | Bounce DR (t=0) |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.10 | 0.11 | 0.22 | 5.66 | 0.96 | 0.2% | 0.1% | 100% | 2.5 | 87.0% |
| Popularity | 0.09 | 0.09 | 0.01 | 6.00 | 1.00 | 0.0% | 0.0% | 100% | 2.6 | 81.2% |
| LinUCB bandit | 0.34 | 0.42 | 0.51 | 4.48 | 0.75 | 0.9% | 0.5% | 100% | 12.5 | 73.7% |
| Thompson sampling | 0.27 | 0.40 | 0.37 | 4.01 | 0.73 | 0.9% | 0.3% | 100% | 13.5 | 77.2% |
| SASRec only | 0.50 | **0.72** | 0.40 | 4.24 | 0.71 | **6.2%** | **3.1%** | 83% | 7.9 | n/a |
| Hybrid (SASRec + bandit) | **0.52** | 0.70 | **0.73** | 5.27 | 0.76 | 4.5% | 2.2% | 100% | 14.6 | 73.7% |

Bold = best in column. Bounce DR is defined at t=0 only (the hybrid shares LinUCB's slate there; SASRec has no t=0 signal).

### 8.2 Flow-level comparison: mean intent share

| Policy | F1 Zero-click landing | F2 Intent lock-in | F3 Cart to purchase | F4 Intent shift | F5 Cold-start SKU | All 10 |
|---|---|---|---|---|---|---|
| Random | 0.10 | 0.13 | 0.09 | 0.12 | 0.08 | 0.10 |
| Popularity | 0.00 | 0.10 | 0.15 | 0.11 | 0.10 | 0.09 |
| LinUCB bandit | 0.17 | 0.46 | 0.15 | 0.29 | 0.62 | 0.34 |
| Thompson sampling | 0.03 | 0.39 | 0.11 | 0.31 | 0.52 | 0.27 |
| SASRec only | 0.50 | 0.47 | **0.64** | 0.33 | 0.55 | 0.50 |
| Hybrid (SASRec + bandit) | **0.57** | **0.53** | 0.46 | **0.38** | **0.64** | 0.52 |

### 8.3 Flow-level comparison: feed-pick rate (share of steps served directly by the feed)

| Policy | F1 Zero-click landing | F2 Intent lock-in | F3 Cart to purchase | F4 Intent shift | F5 Cold-start SKU | All 10 |
|---|---|---|---|---|---|---|
| Random | 0.50 | 0.25 | 0.00 | 0.14 | 0.20 | 0.22 |
| Popularity | 0.00 | 0.00 | 0.00 | 0.07 | 0.00 | 0.01 |
| LinUCB bandit | **1.00** | 0.50 | 0.25 | 0.21 | 0.60 | 0.51 |
| Thompson sampling | 0.50 | 0.38 | 0.25 | 0.14 | 0.60 | 0.37 |
| SASRec only | 0.00 | 0.50 | 0.71 | **0.50** | 0.30 | 0.40 |
| Hybrid (SASRec + bandit) | **1.00** | **0.62** | **0.83** | **0.50** | **0.70** | 0.73 |

### 8.4 Stage-level comparison: intent share at each stage

Two journeys, every policy, every stage (stage 0 = zero-click feed).

**F3: Earbuds: purchase**

| Policy | st 0 | st 1 | st 2 | st 3 | st 4 |
|---|---|---|---|---|---|
| Random | 0.10 | 0.10 | 0.10 | 0.10 | 0.20 |
| Popularity | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 |
| LinUCB bandit | 0.30 | 0.30 | 0.30 | 0.30 | 0.30 |
| Thompson sampling | 0.00 | 0.40 | 0.00 | 0.40 | 0.30 |
| SASRec only | 0.10 | 0.90 | 0.90 | 0.70 | 0.80 |
| Hybrid (SASRec + bandit) | 0.30 | 0.50 | 0.70 | 0.70 | 0.60 |

**F4: Road Shoes -> Smartwatches**

| Policy | st 0 | st 1 | st 2 | st 3 | st 4 | st 5 | st 6 | st 7 |
|---|---|---|---|---|---|---|---|---|
| Random | 0.10 | 0.30 | 0.10 | 0.20 | 0.00 | 0.10 | 0.10 | 0.00 |
| Popularity | 0.20 | 0.20 | 0.20 | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 |
| LinUCB bandit | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 |
| Thompson sampling | 0.00 | 0.00 | 0.00 | 0.00 | 0.40 | 0.00 | 0.70 | 0.40 |
| SASRec only | 0.20 | 0.00 | 0.10 | 0.00 | 0.20 | 0.60 | 1.00 | 0.60 |
| Hybrid (SASRec + bandit) | 0.00 | 0.00 | 0.20 | 0.00 | 0.40 | 0.40 | 0.40 | 0.80 |

### 8.5 Cold-start surfacing, diversity and learning cost

| Policy | F5: cold SKUs surfaced (of 2) | F5 mean intent share | Sub-cats above fold (all) | Slates >=3 sub-cats | Cumulative regret |
|---|---|---|---|---|---|
| Random | 0 / 2 | 0.08 | 5.66 | 100% | 3,039 |
| Popularity | 0 / 2 | 0.10 | 6.00 | 100% | n/a |
| LinUCB bandit | 0 / 2 | 0.62 | 4.48 | 100% | 2,132 |
| Thompson sampling | 2 / 2 | 0.52 | 4.01 | 100% | 2,753 |
| SASRec only | 1 / 2 | 0.55 | 4.24 | 83% | n/a |
| Hybrid (SASRec + bandit) | 2 / 2 | 0.64 | 5.27 | 100% | n/a |

### 8.6 Detailed reading

- **Hybrid** wins what the visitor feels: best mean intent share (0.52) and feed-pick rate (0.73), 100% guardrail compliance, and it is the only policy with a guaranteed exposure path for cold SKUs. It costs about 15 ms p99 and gives some HR@10 back (4.5% vs 6.2%) in exchange for diversity and exploration.
- **SASRec only** is the best pure ranker (HR@10 6.2%, NDCG@10 3.1%) and strongest on cart-to-purchase (F3). But 17% of its slates break the 3-sub-category rule, it has no t=0 signal (popularity fallback), no exploration, and it cannot surface a zero-history SKU reliably.
- **LinUCB** is best at t=0 (bounce 73.7% DR) and has the lowest regret among learners, but it is linear in context only, so after t=0 it cannot follow intent (mean intent share 0.34). That is why SASRec takes over from t=1.
- **Thompson sampling** behaves like LinUCB with randomised slates: higher regret (2,753 vs 2,132) and weaker zero-click lock-in (F1 intent share 0.03 vs 0.17). It can surface a cold SKU by chance, which is not a reliable mechanism.
- **Popularity and Random** are the floor (about 0.1 intent share). They are cheap (about 1 ms) but never follow intent, and they show that the other policies' gains are real.
- **No single model wins every axis**, which is why the production policy is a hybrid: a bandit for the first impression, a transformer for the session, a reranker for the business rules.

![model comparison](outputs/visualizations/model_comparison_flows.png)

## 9. Run it

```bash
pip install -r requirements.txt
bash run_e2e.sh                  # data -> train -> eval/OPE -> flows -> comparison -> pytest -> Playwright
python -m src.flows              # only the 5x2 flows (outputs/metrics/flows*.json/csv + plot)
python -m src.model_comparison   # six policies x 10 journeys (also re-saves flows.json from the hybrid run)
python api/app.py                # API + Swagger UI at http://127.0.0.1:5055/apidocs
streamlit run ui/streamlit_app.py --server.port 8511
```

| Step of `run_e2e.sh` | Command | Produces |
|---|---|---|
| 1 | `python -m src.data_generator` | catalog, sessions, propensities |
| 2 | `python -m src.train` | SASRec checkpoint, bandit warm-start, training curves |
| 3 | `python -m src.evaluate` | ranking, OPE, regret, latency, plots |
| 4 | `python -m src.flows` + `python -m src.model_comparison` | flow and comparison metrics |
| 5 | `pytest tests/test_models_and_api.py` | 17 unit and API tests |
| 6 | `pytest tests/test_e2e_ui.py` | Playwright: launches Flask + Streamlit, 13 screenshots |

## 10. API, configuration and repository layout

| Endpoint | Purpose | Key response fields |
|---|---|---|
| `GET /health` | GPU, CUDA device, index count and backend, LLM connectivity | `gpu`, `index_backend`, `llm_online` |
| `POST /api/v1/feed/recommend` | Ranked feed for a session | `items[]`, `stage`, `alpha`, `exploration`, `subcats_above_fold`, `latency_ms` |
| `POST /api/v1/feed/feedback` | Shaped reward + online GPU bandit update | `reward`, `arm`, `bandit_updates` |
| `POST /api/v1/catalog/cold-start` | Enrich, embed, hot-add a new SKU | `item_id`, `enrichment`, `llm_used` |
| `POST /api/v1/session/explain` | LLM explanation of the intent shift | `explanation`, `source` |
| `GET /api/v1/metrics` | Saved eval + OPE + live telemetry | `evaluation`, `ope`, `live_serving` |

Key settings in `config.yaml`: SASRec dim 64, heads 2, layers 2, max_len 20, epochs 60; bandit alpha0 0.3, ridge 3.0, ts_scale 0.5; retrieval candidates 50, top_k 10, above_fold 6, min_subcats 3, mmr_lambda 0.7, cold_boost 1.2, cold_exposure_cap 30.

```
src/data_generator.py           catalog, sessions, exact propensities
src/models/{sasrec,contextual_bandit}.py
src/retrieval/{faiss_index,reranker}.py
src/pipeline.py                 recommend(policy=...) / feedback / cold-start hot-add
src/{train,evaluate,flows,model_comparison}.py
src/{llm_enricher,session_store,config}.py
api/app.py   ui/streamlit_app.py   tests/   presentation/
config.yaml  run_e2e.sh  requirements.txt  outputs/
```

## 11. Screenshots and plots

Captured by `tests/test_e2e_ui.py` (headless Chromium) into `outputs/screenshots/`.

| | |
|---|---|
| ![swagger](outputs/screenshots/00_swagger_ui.png) Swagger UI | ![t0 feed](outputs/screenshots/01_tab1_t0_cold_start_feed.png) Tab 1: t=0 feed |
| ![lock-in](outputs/screenshots/02_tab1_after_interactions_intent_lock_in.png) Tab 1: after interactions | ![lab](outputs/screenshots/03_tab2_explore_exploit_lab.png) Tab 2: explore/exploit lab |
| ![cold](outputs/screenshots/04_tab3_cold_start_ingestion.png) Tab 3: cold-start SKU | ![ope](outputs/screenshots/05_tab4_ope_kpi.png) Tab 4: OPE / KPI |
| ![telemetry](outputs/screenshots/06_tab5_telemetry_artifacts.png) Tab 5: telemetry | ![flows](outputs/screenshots/07_tab6_flows_overview.png) Tab 6: flows overview |

Tab 6 per-flow detail: [F1](outputs/screenshots/08_tab6_flow_f1.png) · [F2](outputs/screenshots/09_tab6_flow_f2.png) · [F3](outputs/screenshots/10_tab6_flow_f3.png) · [F4](outputs/screenshots/11_tab6_flow_f4.png) · [F5](outputs/screenshots/12_tab6_flow_f5.png).

Plots in `outputs/visualizations/` (PNG + interactive HTML):

![training](outputs/visualizations/sasrec_training_curves.png)
![ope](outputs/visualizations/ope_policy_comparison.png)
![regret](outputs/visualizations/bandit_regret_and_decay.png)
![embeddings](outputs/visualizations/embedding_projections.png)
![attention](outputs/visualizations/sasrec_attention_heatmap.png)

## 12. Design notes and caveats

- **FAISS-GPU is not available on Windows via pip.** The index uses `faiss.StandardGpuResources` when present; otherwise an exact torch-CUDA inner-product kernel with a `faiss-cpu` copy for serialization. `/health` reports the active backend (`torch-cuda-exact` here). Fine at 2,500 items; use FAISS-GPU or IVF at millions.
- **Cold-start SKUs** have no learned embedding. Their table row is built from same-sub-category neighbours (scaled to the neighbours' norm), their SASRec affinity is replaced by a neutral prior, and they get a decaying exposure bonus plus a last-slot floor until `cold_exposure_cap` impressions (hybrid policy only). F5 numbers vary slightly between runs because LLM-generated tags feed the cold-item embedding.
- **"Explore" tag** means the item would not be in the slate if the bandit bonus were zero.
- **OPE covers the t=0 arm decision only.** The t>=1 hybrid is judged by next-item ranking and the scripted journeys, not by OPE.
- **Synthetic data.** Lifts depend on the simulator's click model.
- **Small SASRec training set** (about 2.7k engaged sessions, most sessions bounce): absolute ranking metrics are modest and rarer sub-categories are weak (F2 trail shoes).
- **Hybrid HR@10 is below SASRec-only** by design (diversity guardrail and exploration); SASRec-only violates the 3-sub-category rule in about 17% of slates.
- **Flows use a deterministic scripted visitor**: two examples per flow show mechanisms, not statistics.
- **Streamlit 1.12 limits:** no nested columns, `experimental_singleton`; the UI runs the pipeline in-process with no API-URL toggle.

## 13. Presentation

`presentation/Anonymous_Visitor_Feed_Presentation.pptx` (91 slides): table of contents, end-to-end documentation, all models, model comparison across flows, overall / flow-level / stage-level metrics, the Streamlit screenshots as a story, an appendix (config, data, OPE math, latency, per-journey stage tables) and a glossary of abbreviations and domain terms. Rebuild: `cd presentation && npm install && python prepare_data.py && node build_deck.js` (numbers come from `outputs/metrics`).
