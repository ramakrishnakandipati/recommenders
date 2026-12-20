STAGES = """## Stage-by-stage flows

Each stage lists what goes in, what is done, what comes out and the metric that shows its effect. Numbers are from the held-out test split
(10,622 events, 4,182 positives) unless stated.

### Stage 1 · Data generation

```mermaid
flowchart LR
    A["Seed 42<br/>9 leaf templates"] --> B["1,500 SKUs<br/>facets, price, margin, rating"]
    B --> C["Repair facets so each SKU has<br/>at least 8 compatible alternatives"]
    C --> D["Render 224x224 PNGs<br/>5-node inventory 0 / 1 / 2-50"]
    D --> E["Sample 50,000 switches from compatible,<br/>in-stock candidates + logged propensity"]
    E --> F[("catalog, inventory,<br/>session_switches, images")]
```

| | |
|---|---|
| Input | seed, leaf templates, brand tiers, colour palettes, latent similarity and acceptance model |
| Process | create SKUs; guarantee ≥ 8 facet-compatible alternatives; render images; sample switches by a hidden softmax; hold out 300 SKUs (20 %) from the logs as true cold-start |
| Output | `catalog.parquet`, `inventory.parquet`, `session_switches.parquet`, 1,500 PNGs, `data_summary.json` |
| Key numbers | 1,500 SKUs · 50,000 events · 39.2 % accepted · 300 cold SKUs · stock: 5,357 healthy / 438 low / 1,705 out-of-stock SKU-node cells |
| Why it matters | switch targets are compatible and in stock *by construction*, so later "retention" metrics are about 100 % and must be re-measured on real logs |

### Stage 2 · Multimodal embeddings and vector index

```mermaid
flowchart LR
    I["SKU image"] --> IE["CLIP image tower<br/>fp16, CUDA"]
    T["Title + specs"] --> TE["CLIP text tower"]
    IE --> N1["L2-normalise"]
    TE --> N2["L2-normalise"]
    N1 --> J["Joint = normalised mean<br/>512-d"]
    N2 --> J
    N1 -. s_visual .-> K[("ranker features")]
    N2 -. s_text .-> K
    J --> X[("FAISS index<br/>cosine top-N")]
```

| | |
|---|---|
| Input | product PNG and text of each SKU; `open_clip ViT-B-32 (laion2b_s34b_b79k)` |
| Process | encode on the GPU, normalise, average, index; keep image-only and text-only vectors for ranker features |
| Output | `multimodal_embeddings.npy` (1,500×512), `faiss_multimodal.index`, `encoder_meta.json` |
| Metrics | 8.2 s to encode 1,500 SKUs, 584 MB peak VRAM, FAISS search p50 0.36 ms (`faiss-cpu`) |

### Stage 3 · Directed co-visitation graph

```mermaid
flowchart LR
    S["Graph split<br/>23,893 events"] --> P["Pair each OOS SKU with the SKU the shopper<br/>switched to, same leaf, weight exp(-lambda dt)"]
    P --> M["Dense CUDA matrix 1,500x1,500"]
    M --> T["Row-normalise<br/>transition probability"]
    T --> PP["PPMI = max(0, log p_ij / (p_i p_j))"]
    M --> N["N_i = history count per SKU"]
    PP --> O[("covisitation_graph.pt")]
    N --> O
```

| | |
|---|---|
| Input | `graph` split only (never the test split); λ = 0.0023 /s (5-min half-life) |
| Process | decayed directed pair counts → transition probabilities → PPMI to remove popularity bias |
| Output | `covisitation_graph.pt`; `N_i` for every SKU |
| Key numbers | 24,817 decayed pairs · 1,154 SKUs with history · 346 with `N = 0` · median warm `N` = 5 · max 4,137 · built in 0.2 s |

### Stage 4 · Dynamic weighted fusion (α)

```mermaid
flowchart TB
    Q(["OOS SKU, N_i"]) --> A{"N_i = 0 ?"}
    A -- yes --> C["alpha = 0<br/>100 percent content"]
    A -- no --> B["alpha = N / (N + tau), tau = 15"]
    B --> L{"alpha"}
    L -- "above 0.62 (N at least 25)" --> G["graph-led<br/>content breaks ties"]
    L -- "0.06 to 0.62 (N 1 to 24)" --> H["blend"]
    C --> F["score = alpha x graph_norm + (1 - alpha) x content_norm"]
    G --> F
    H --> F
```

| N<sub>i</sub> | 0 | 1 | 5 | 15 | 25 | 100 | 1,000 | 4,137 |
|---|---|---|---|---|---|---|---|---|
| α | 0.000 | 0.063 | 0.250 | 0.500 | 0.625 | 0.870 | 0.985 | 0.996 |

Both signals are min-max normalised over the surviving pool before blending. `τ` and a manual `alpha_override` are request parameters and Tab 2 sliders.

### Stage 5 · Guardrails

```mermaid
flowchart LR
    P["Pool<br/>299 median"] --> L{"Same leaf<br/>category?"}
    L -- no --> R1["reject different_leaf_category"]
    L -- yes --> H{"Hard facets<br/>compatible?"}
    H -- no --> R2["reject size_mismatch, material_mismatch,<br/>waterproof_rating_lower ..."]
    H -- yes --> S{"Stock at node<br/>at least 2?"}
    S -- no --> R3["reject insufficient_stock"]
    S -- yes --> PR{"Price rise<br/>at most 60 percent?"}
    PR -- no --> R4["reject price_increase_exceeds_cap"]
    PR -- yes --> OK["Eligible set<br/>14 to 33 median"]
```

Rules per leaf: milk, coffee, sparkling water: dietary tags ⊇, unit size, pack count. Trail shoes and waterproof jackets: size, gender, waterproof rating ≥. USB-C GaN chargers: wattage ≥, connector, device. Laptop sleeves: compatible device. Insulated tumblers: capacity ±15 %, material. Air-fryer liners: dimensions, material.
Order matters: a candidate is counted against the first rule it breaks, which is exactly what the Tab 2 audit table shows.

| Stage effect (median over events) | Warm strong | Warm thin | Cold-start | Stock pressure | Not equivalent |
|---|---|---|---|---|---|
| Pool → eligible | 299 → 33 | 299 → 17 | 299 → 17 | 299 → 21 | 299 → 14 |
| Equivalence precision, pool → eligible | 21 % → 100 % | 18 % → 100 % | 16 % → 100 % | 16 % → 100 % | 12 % → 100 % |
| Targets kept after the price cap | 99.2 % | 98.4 % | 98.2 % | 97.8 % | 98.8 % |

### Stage 6 · XGBoost re-ranker

```mermaid
flowchart LR
    E["Eligible candidates"] --> FB["11 pairwise features"]
    FB --> XG["XGBoost binary:logistic<br/>device=cuda, hist, depth 5, eta 0.06"]
    XG --> PA["P(accept)"]
    PA --> RK["Sort descending, top-K"]
    XG -.-> SH["SHAP + calibration"]
```

| | |
|---|---|
| Input | `s_graph, s_visual, s_text, s_hybrid, alpha_weight, price_ratio, unit_price_ratio, margin_delta, brand_match, rating_delta, stock_depth` |
| Process | trained on `rank_train` (grouped by source SKU), early-stopped on `rank_val`; best round 161 of 202 |
| Output | `substitution_ranker_xgb.json`, learning curve, SHAP plot, calibration curve |
| Quality | test AUC 0.861 · AUCPR 0.127 (base rate 0.0125) · ECE 0.0005 · Brier 0.0115 |

Feature importance (mean absolute SHAP):

""" + shap() + """

The fusion score (`s_hybrid`) and the graph signal dominate, followed by the evidence weight `alpha_weight` and the price ratio; brand match and rating difference matter least.

### Stage 7 · Explanation and feedback

```mermaid
flowchart LR
    T["Top-K substitutes"] --> BG["Computed badges<br/>size, brand, unit price, stock"]
    BG --> Q{"rationale requested<br/>and VLM online?"}
    Q -- yes --> V["One batched Qwen3-VL call<br/>facts only"]
    V --> CK{"numbers all in<br/>the facts?"}
    CK -- yes --> OKR["rationale, source = vlm"]
    CK -- no --> TPL
    Q -- no --> TPL["template rationale<br/>source = rule_fallback"]
    OKR --> OUT["Response"]
    TPL --> OUT
    OUT --> FB[("click / cart_recovery<br/>feedback_events.jsonl")]
    FB --> K["Live CTR and cart-recovery KPIs"]
```

| | |
|---|---|
| Input | the ranked list and the computed attribute differences |
| Process | badges from data; one batched VLM call (30 s circuit breaker); numeric grounding check; template fallback |
| Output | badges, a one-sentence rationale per item, `source` label, `feedback_events.jsonl` |
| Metrics | rationale batch p50 1.29 s (p95 2.50 s); 0 tests need the VLM |
"""

MODELS = """## Model comparison

The system has five learned or served models and four ranking *policies* built from them. All policies rank the same held-out events, so the comparison is like for like.

### The models

| # | Model | Role | Technology | Trained / fitted on | Runs on |
|---|---|---|---|---|---|
| 1 | Co-visitation graph | behavioural similarity and the evidence count `N` | dense CUDA tensors, time-decayed PPMI | `graph` split (50 % of warm sessions) | CUDA |
| 2 | CLIP ViT-B-32 + FAISS | content similarity from image and text | open_clip `laion2b_s34b_b79k`, fp16 | pretrained, frozen | CUDA (encode), CPU (index) |
| 3 | α-fusion with guardrails | combine 1 and 2; enforce hard rules | rule: `α = N/(N+τ)`, τ = 15 | no training | CPU |
| 4 | XGBoost re-ranker | learn `P(accept)` from 11 features | `xgboost 2.1.4`, hist, CUDA | `rank_train`, early-stop on `rank_val` | CUDA train, CPU serve |
| 5 | Qwen3-VL-30B-A3B | read images for new SKUs; phrase rationales | LM Studio, OpenAI-compatible | pretrained, not fine-tuned | external GPU |

### The four ranking policies

| Policy | Candidate pool | Ranking signal | Facet + price guardrails | Learned | Purpose |
|---|---|---|---|---|---|
| **Graph-only** | same leaf, in stock | co-visitation score | no | no | behavioural baseline |
| **Content-only** | same leaf, in stock | CLIP cosine | no | no | content baseline (works for cold start) |
| **Hybrid** | same leaf, in stock, facets, price | `α·graph + (1−α)·content` | yes | no | the proposed fusion |
| **Hybrid + XGBoost** | same as Hybrid | XGBoost `P(accept)` | yes | yes | production configuration |

The baselines deliberately skip the facet and price guardrails: they show what each signal alone would put in front of a shopper.
Their lower attribute-equivalence precision (graph 0.861, content 0.385) is the price of having no rules. The guarded policies score 1.000 by construction.

### Capability matrix

| Capability | Graph-only | Content-only | Hybrid | Hybrid + XGB |
|---|---|---|---|---|
| Uses shopper behaviour | ✔ | ✘ | ✔ | ✔ |
| Uses image + text content | ✘ | ✔ | ✔ | ✔ |
| Works with zero history | ✘ | ✔ | ✔ | ✔ |
| Hard-attribute guardrails | ✘ | ✘ | ✔ | ✔ |
| Learns price / brand / stock effects | ✘ | ✘ | ✘ | ✔ |
| Overall Recall@5 | 0.577 | 0.186 | 0.666 | **0.689** |
| Cold-start Recall@5 | 0.030 | 0.233 | 0.587 | **0.661** |
| Attribute-equivalence precision@5 | 0.861 | 0.385 | 1.000 | 1.000 |

### Overall comparison

| Policy | R@1 | R@3 | R@5 | R@10 | NDCG@5 | MRR | AEP@5 | CTR@3 | Cart-rec.@3 |
|---|---|---|---|---|---|---|---|---|---|
| Graph-only | 0.284 | 0.480 | 0.577 | 0.670 | 0.437 | 0.416 | 0.861 | 0.270 | 0.189 |
| Content-only | 0.047 | 0.100 | 0.186 | 0.313 | 0.112 | 0.129 | 0.385 | 0.051 | 0.039 |
| Hybrid | 0.297 | 0.539 | 0.666 | 0.797 | 0.490 | 0.460 | **1.000** | 0.302 | 0.212 |
| **Hybrid + XGB** | **0.320** | **0.561** | **0.689** | **0.819** | **0.514** | **0.483** | **1.000** | **0.311** | **0.221** |

Hybrid + XGB is +19 % Recall@5 over graph-only, ×3.7 over content-only and +2.3 pt over the fusion score alone. It leads at every K; the gap to graph-only is widest at K = 3–5.

### Comparison across the five flows

Recall@5 by flow (best in bold) and the lift of the production policy over the best single signal:

""" + lift_table() + """

![flow metrics](outputs/plots/end_to_end_flow_metrics.png)

**All metrics, all four models, every flow** (best per column in bold):

""" + flow_tables() + """
**Who wins where** (winner and its margin over the runner-up, in points):

""" + winners() + """

### Comparison at each pipeline stage

Stage metrics are about the *candidate set*, not a policy, so they are identical for the four policies up to the guardrails; they diverge at the ranking stage.

| Stage | What changes | Warm strong | Warm thin | Cold-start | Stock pressure | Not equivalent |
|---|---|---|---|---|---|---|
| 1 Pool | size · equivalence precision | 299 · 21 % | 299 · 18 % | 299 · 16 % | 299 · 16 % | 299 · 12 % |
| 2 Leaf + facets | size · equivalence precision | 68 · 100 % | 34 · 100 % | 31 · 100 % | 66 · 100 % | 29 · 100 % |
| 3 Node stock | size | 40 | 21 | 19 | 34 | 17 |
| 4 Price cap | size · targets kept | 33 · 99.2 % | 17 · 98.4 % | 17 · 98.2 % | 21 · 97.8 % | 14 · 98.8 % |
| 5 Fusion ranking | Recall@5 (Hybrid) | 0.688 | 0.652 | 0.587 | 0.736 | 0.765 |
| 6 XGBoost re-rank | Recall@5 (Hybrid+XGB) | 0.697 | 0.685 | 0.661 | 0.766 | 0.775 |
| 6 gain | XGB minus fusion | +0.9 pt | +3.3 pt | +7.4 pt | +3.0 pt | +1.0 pt |

### Detailed reading

* **Graph-only** is a strong baseline where history is deep (flow 1: 0.691) and collapses at `N = 0` (0.030). It also puts a hard-attribute violation in about 14 % of its top-5 (AEP 0.861).
* **Content-only** never wins a flow but is the only unguarded signal that works with no history (0.233). Rendered flat-colour icons carry little visual information, so CLIP alone is weak; in flow 5 it reaches only 0.061 with AEP 0.118.
* **Hybrid** adds both signals and the guardrails. It equals graph-only in flow 1 (0.688 vs 0.691), so behaviour already carries the signal there, and it improves most where evidence is thin or absent (+6.6 pt in flow 2, +55.7 pt in flow 3 over graph-only).
* **Hybrid + XGBoost** is best or tied in nearly every cell of the winner table. Its gain over the fusion score is largest where evidence is thinnest (+7.4 pt cold-start) because price, brand and stock features then carry information the missing graph cannot.
* **Qwen3-VL** is not part of the ranking, so it does not move Recall; it affects *understanding* (cold-start facets) and *trust* (rationales). Its cost is latency (about 1.3 s per batched rationale call versus 3.7 ms for the whole retrieval).

### Strengths and limits

| Model | Strengths | Limits |
|---|---|---|
| Graph | real preferences, hard to fake; strongest with deep history | blind at `N = 0`; noisy when `N` is small; popularity-skewed |
| CLIP + FAISS | works with zero history; understands colour, shape, text | ignores size, wattage and behaviour; weak on flat icons |
| α-fusion + guardrails | smooth hand-over; explainable; 100 % attribute-equivalent | τ is one global constant, not learned per category |
| XGBoost | +2.3 pt Recall@5 overall; calibrated (ECE 0.0005) | learns a synthetic acceptance model; real-data gains may differ |
| Qwen3-VL | zero-shot facets; grounded phrasing; local and private | about 1 s per call, shares the GPU, needs validation (fallback is built in) |

The presentation (`presentation/`) walks through the same comparison slide by slide, including one slide per model.
"""

METRICS = """## Metrics reference

| Metric | Definition | Reading it |
|---|---|---|
| **Positive** | held-out event where the shopper switched to a SKU **and** the cart was recovered | the thing a good list should contain |
| **Recall@K** | share of positives whose switch target is in the top-K | primary quality metric; K = 1, 3, 5, 10 |
| **NDCG@K** | like Recall but earlier ranks score more (`1/log₂(rank+1)`) | rewards putting the right item first |
| **MRR** | mean of `1/rank` of the target (0 if not retrieved) | how high the first hit is |
| **AEP@K** (attribute-equivalence precision) | share of the top-K that satisfy the source's hard facets | safety; guarded policies are 1.000 by construction |
| **CTR@3 (replay)** | share of events whose clicked SKU is in the top-3 | offline stand-in for click-through |
| **Cart-recovery@3 (replay)** | share of events whose recovering SKU is in the top-3 | offline stand-in for saved carts |
| **SNIPS** | self-normalised inverse-propensity estimate using logged propensities | in the JSON, masked below 30 supporting events; not used for headlines |
| **Target retention** | share of positives still in the candidate set after a stage | catches stages that throw away the right answer |
| **Equivalence precision** | share of a candidate set that satisfies the hard facets | shows the guardrails doing their job |
| **AUC / AUCPR / ECE / Brier** | ranker quality and calibration on `test` | 0.861 / 0.127 (base 0.0125) / 0.0005 / 0.0115 |
| **p50 / p95 / p99 (ms)** | latency percentiles per stage | retrieval p50 3.7 ms, p95 20.9 ms |

Three levels of metrics are reported: **overall** (all events), **flow-level** (five populations, four models each) and **stage-level** (set size, retention and equivalence at every pipeline stage). Overall and flow metrics are in `offline_eval_summary.json` and `flow_report.json`; slices by category, node and history tier are in `offline_eval_slices.csv`.
"""

PRESENT = """## Presentation and glossary

`presentation/OOS_Substitution_Engine_Presentation.pptx` is a 113-slide deck: high-level documentation, the detailed end-to-end flow, every model and policy, overall / flow-level / stage-level metrics, ten real-screenshot scenarios told as a story, a 19-part appendix, a table of contents, and a glossary with abbreviations.
Rebuild it with `cd presentation && python prepare_data.py && node build_deck.js`.

Short glossary (the deck has the full A–Z list):

| Term | Meaning |
|---|---|
| **OOS** | out of stock: the shopper's chosen SKU is unavailable at their fulfilment node |
| **SKU** | stock-keeping unit: one sellable variant (brand, size, pack) |
| **Substitution** | offering an in-stock equivalent so the purchase can still complete |
| **Cart recovery** | the shopper accepts a substitute and completes the purchase |
| **Cold-start SKU** | a new item with no history (`N = 0`) |
| **Fulfilment node** | the store or warehouse that fills the order; stock is evaluated per node |
| **Safety stock** | minimum units required at the node (2 here) before an item may be offered |
| **Hard facet** | a non-negotiable attribute (size, wattage, dietary tag, capacity) a substitute must satisfy |
| **Leaf category** | the lowest-level product category (for example trail running shoes) |
| **Co-visitation graph** | directed graph of "shoppers who could not buy X chose Y", time-decayed |
| **PPMI** | positive pointwise mutual information: association strength with popularity removed |
| **CLIP** | model that embeds images and text in one vector space |
| **FAISS** | library for fast nearest-neighbour search over vectors |
| **α, τ** | weight on behaviour vs content, and the evidence level at which it is 0.5 |
| **VLM** | vision-language model (Qwen3-VL here) |
"""
