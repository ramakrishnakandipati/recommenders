# New SKU Merchandising & Cold-Start Discovery

GPU-accelerated system that surfaces **zero-click, zero-sale SKUs**. A new product is read by a local vision-language model
(`qwen3-vl-30b-a3b-instruct`), encoded from its pixels, text and price/margin/stock by OpenCLIP + BGE + a tabular encoder, and placed in a
collaborative user-item space by a **content-only Two-Tower** model. It is then served through dual exact-search indices, an **MMoE** ranker
and a **UCB bandit** re-ranker with stock/margin guardrails, a cold-slot quota and MMR diversity.

**Headline results** (synthetic catalog, RTX 3090): cold Recall@10 **0.563** (4.5x category popularity, 18x random);
new SKU searchable **29 ms** after upload (p95 37 ms); **87%** of zero-click SKUs discovered in 14 days vs 0% for popularity;
**57/58** end-to-end flow checks pass; 34 tests pass.

## Contents
1. [Quick start](#1-quick-start)
2. [Architecture](#2-architecture): system diagram, components, offline pipeline, request sequences, scoring
3. [Models](#3-models): inventory and per-model explanation
4. [Model comparison and metrics](#4-model-comparison-and-metrics): retrieval, ranking, exploration, alignment, model-by-flow
5. [End-to-end flows](#5-end-to-end-flows): 6 flows x 2 examples, stage-level and overall metrics
6. [Operational metrics](#6-operational-metrics)
7. [Metric definitions](#7-metric-definitions)
8. [API, UI, screenshots and presentation](#8-api-ui-screenshots-and-presentation)
9. [Caveats](#9-caveats) and [Layout](#10-layout)

## 1. Quick start
```bash
bash run_e2e.sh                                  # install -> pipeline -> pytest (34) -> live API+UI -> verify (30 checks) -> screenshots -> manifest
SKIP_INSTALL=1 SKIP_PIPELINE=1 bash run_e2e.sh   # reuse existing outputs/ (PowerShell: ./run_e2e.ps1)
python scripts/run_pipeline.py [--skip-train] [--force-data]
python src/api/app.py                            # Flask :5000, Swagger at /apidocs/
streamlit run src/ui/streamlit_app.py            # UI :8501 (talks to the API)
python presentation/build_deck.py                # rebuild the slide deck from outputs/
```
Environment: `VLM_BASE_URL` (default `http://127.0.0.1:1234`), `VLM_MODEL` (default `qwen3-vl-30b-a3b-instruct`).
If the VLM is unreachable, a deterministic image-derived fallback is used and tagged `source: fallback`.

## 2. Architecture

### 2.1 The problem and the idea
A new SKU has no views, clicks or sales, so popularity and collaborative filtering never show it, and it never earns data (a feedback loop).
The system breaks the loop in three ways: (1) **content** places the SKU in the same vector space as warm SKUs, because the item tower has *no item-ID embedding*;
(2) a **bandit** gives uncertain SKUs a bounded exposure bonus; (3) **guardrails** (stock, margin, diversity) keep that exploration safe.

### 2.2 System diagram
```mermaid
flowchart LR
  subgraph IN[New SKU input]
    IMG[Product image]
    META[Title, brand, category, price, margin, stock]
  end
  subgraph ENR[Enrichment and encoding - GPU]
    VLM[Qwen3-VL-30B-A3B<br/>tags, occasion, silhouette, persona]
    FB[Deterministic fallback]
    CLIP[OpenCLIP ViT-B/32<br/>image 512-d]
    BGE[BGE-small<br/>text 384-d]
    TAB[Tabular scaler<br/>12-d]
  end
  IT[Item Tower<br/>gated fusion<br/>128-d unit vector]
  subgraph IDX[Dual FAISS index - exact IP]
    WARM[(Warm index<br/>1,200)]
    COLD[(Cold-start index<br/>300 + hot ingested)]
  end
  subgraph SERVE[Serving]
    UT[User Tower<br/>profile + attention over last 10]
    RET[Dual retrieval<br/>top-K warm + cold]
    MM[MMoE ranker<br/>pCTR, pCVR, p buy]
    RR[UCB + guardrails + cold quota + MMR]
    OUT[Slate + p buy + UCB bonus + VLM rationale]
  end
  IMG --> VLM
  IMG -. VLM down .-> FB
  IMG --> CLIP
  META --> TAB
  VLM --> BGE
  FB --> BGE
  META --> BGE
  CLIP --> IT
  BGE --> IT
  TAB --> IT
  IT --> WARM
  IT -- hot ingest --> COLD
  UT --> RET
  WARM --> RET
  COLD --> RET
  RET --> MM --> RR --> OUT
  OUT -. impressions, clicks .-> RR
```

### 2.3 Components
| Layer | Component | Responsibility | Code |
|---|---|---|---|
| Data | Synthetic catalog | 2,000 users, 1,200 warm + 300 zero-click SKUs, 256x256 images driven by latent style, interactions from hidden affinity | `src/data/synthetic_catalog.py` |
| Features | VLM enricher | Qwen3-VL tags + rationale over an OpenAI-compatible endpoint, disk cache, JSONL audit, deterministic fallback | `src/features/vlm_enricher.py` |
| Features | Multimodal encoder | OpenCLIP image, BGE text, tabular scaler (bf16 autocast) | `src/features/multimodal_encoder.py` |
| Models | Two-Tower | Content-only item tower + user tower, symmetric InfoNCE | `src/models/two_tower.py`, `trainer.py` |
| Models | MMoE ranker | pCTR / pCVR multi-task ranker (ESMM-style) | `src/models/multitask_ranker.py` |
| Retrieval | Dual FAISS index | Warm + cold flat inner-product indices, persisted, hot ingestion | `src/retrieval/dual_faiss_index.py` |
| Retrieval | Re-ranker | UCB score, guardrails, cold quota, MMR | `src/retrieval/reranker.py` |
| Retrieval | Simulator | 14-day catalog-drop bandit simulation with hidden-affinity outcomes | `src/retrieval/simulator.py` |
| Serving | Service + API | Loads everything once, thread-safe; Flask + Swagger | `src/api/service.py`, `app.py` |
| Serving | Flow runner | 6 flows x 2 examples with stage/overall metrics and checks | `src/api/flows.py` |
| UI | Streamlit | 6 tabs, talks to the API | `src/ui/streamlit_app.py` |

### 2.4 Offline pipeline (`scripts/run_pipeline.py`, ~3 min cached, ~26 min the first time with live VLM calls)
```mermaid
flowchart LR
  A[1 Generate catalog<br/>users, SKUs, images] --> B[2 Qwen3-VL enrich<br/>1,500 SKUs, cached]
  B --> C[3 Encode<br/>CLIP + BGE + tabular]
  C --> D[4 Train Two-Tower<br/>InfoNCE, best on cold R@10]
  D --> E[5 Train MMoE<br/>pCTR, pCTCVR]
  E --> F[6 Build indices<br/>warm 1,200 / cold 300]
  F --> G[7 Evaluate<br/>recall, NDCG, CKA, ablation]
  G --> H[8 Simulate 14 days<br/>3 policies]
  H --> I[9 Plots + metrics<br/>outputs/]
```
1. **Generate** users, SKUs and images from latent style mixtures; cold SKUs are asserted to have 0 views/clicks/sales and are excluded from training and negatives.
2. **Enrich** every SKU with Qwen3-VL (tags, occasion, silhouette, persona); results are cached on disk and audited in `outputs/logs`.
3. **Encode** image (512-d), text (384-d) and tabular (12-d) features once on GPU; they are frozen, which is why training takes about 2.5 s/epoch.
4. **Train the Two-Tower** (time split: day < 150 train, day >= 150 validation) and keep the checkpoint with the best cold Recall@10 on validation users.
5. **Train the MMoE ranker** on all impressions (pCTR) and through pCTCVR = pCTR x pCVR (pCVR).
6. **Build the indices** from item embeddings (warm vs cold) and persist them with the id map.
7. **Evaluate** on 1,000 disjoint test users: recall, NDCG, baselines, modality ablation, CKA alignment.
8. **Simulate** a 14-day catalog drop for three policies.
9. **Write** plots, feature visualizations and metric files under `outputs/`.

### 2.5 Online request sequences
**`POST /api/v1/recommend`** (one feed request)
```mermaid
sequenceDiagram
  participant C as Client / Streamlit
  participant A as Flask API
  participant S as MerchandisingService
  participant I as Dual FAISS
  participant M as MMoE
  participant R as Re-ranker
  C->>A: user_id or style hint / viewed SKUs, alpha, margin floor, cold slots
  A->>S: validated request (Pydantic)
  S->>S: user vector (User Tower) or session vector
  S->>I: top-K from warm and cold index
  I-->>S: candidates + similarity
  S->>M: user + item + tabular features
  M-->>S: pCTR, pCVR, p buy
  S->>R: scores, stock, margin, impressions
  R-->>S: slate (guardrails, UCB, quota, MMR)
  S-->>A: 10 items with p buy, UCB bonus, impressions
  A-->>C: JSON (request logged to JSONL)
```
**`POST /api/v1/ingest-sku`** (hot ingestion of a new product)
```mermaid
sequenceDiagram
  participant C as Merchandiser UI
  participant A as Flask API
  participant V as Qwen3-VL
  participant E as Encoders (GPU)
  participant T as Item Tower
  participant X as Cold index
  C->>A: image + title, category, price, margin, stock
  A->>V: image (base64) -> tags, occasion, silhouette, persona
  V-->>A: attributes (or deterministic fallback)
  A->>E: CLIP image, BGE text, tabular
  E-->>A: 512 + 384 + 12 features
  A->>T: fuse
  T-->>A: 128-d unit vector
  A->>X: hot_ingest (append, persist)
  X-->>A: new size, latency
  A-->>C: sku id, nearest warm SKUs, top-10 target users, stage latencies
```

### 2.6 Scoring and guardrails
`score(i) = p_buy(i) x margin(i) + alpha x sqrt(ln T / (N_i + 1))`, with `p_buy = pCTR x pCVR` and `T` the total impressions.

| Step | Rule |
|---|---|
| 1 Guardrails | stock >= 3 and margin >= 0.30 (both adjustable per request) |
| 2 Score | UCB score above: exploitation = expected margin, exploration bonus shrinks as a SKU gets impressions |
| 3 Cold-slot quota | at least `cold_slots` zero-click SKUs; cold-only picks are forced once the remaining slots equal the unmet quota |
| 4 MMR | greedy max-marginal-relevance on visual embeddings (lambda 1.0 = relevance only) |
| 5 Slate | 10 SKUs with p(buy), UCB bonus and impressions returned for audit |

A cold SKU **graduates** after 25 clicks and is then treated as warm.

## 3. Models

### 3.1 Inventory
| Model | Type | Input -> output | Size / source | Used in flows |
|---|---|---|---|---|
| Qwen3-VL-30B-A3B-Instruct | Vision-language LLM (local, LM Studio) | image + title -> JSON tags, occasion, silhouette, persona, style; shopper rationale | 30B MoE (3B active) | 1, 6 |
| Deterministic fallback | Rule-based | image statistics -> tags / rationale (~79% style accuracy) | no weights | 1, 6 (when VLM is down) |
| OpenCLIP ViT-B/32 | Image encoder | 256x256 image -> 512-d | pretrained, frozen | 1 |
| BGE-small-en-v1.5 | Text encoder | title + brand + VLM tags -> 384-d | pretrained, frozen | 1 |
| Tabular scaler | Standardiser | price, margin, stock, month, category -> 12-d | fitted on warm SKUs | 1 |
| Item Tower | Content-only MLP + gated fusion | 512 + 384 + 12 -> 128-d unit vector | 1.12 M params | all |
| User Tower | MLP + attention pooling (shares the item tower) | 17-d profile + last-10 items -> 128-d | 0.24 M params (Two-Tower total 1.36 M) | 1, 2, 4, 5 |
| MMoE ranker | Multi-gate mixture-of-experts, ESMM | user + item + tabular -> pCTR, pCVR | 0.22 M params | 2, 3, 4, 5 |
| UCB + MMR re-ranker | Bandit + diversifier | scores, stock, margin, impressions, visual embeddings -> slate | no weights | 2-6 |
| Dual FAISS index | Exact inner-product search | 128-d query -> warm / cold top-K | 1,200 + 300 vectors | all |

### 3.2 Item Tower and User Tower (content-only Two-Tower)
```mermaid
flowchart LR
  V[Image 512-d] --> PV[Linear + LayerNorm + GELU + Dropout 0.2]
  X[Text 384-d] --> PX[Linear + LayerNorm + GELU + Dropout 0.2]
  Y[Tabular 12-d] --> PY[Linear + LayerNorm + GELU + Dropout 0.2]
  PV --> G[Gated residual fusion<br/>modality dropout 0.15]
  PX --> G
  PY --> G
  G --> N[L2 normalise<br/>128-d item vector]
  H[Last 10 purchases<br/>through the same item tower] --> ATT[Attention pooling]
  P[17-d user profile] --> MLP[User MLP]
  ATT --> MLP --> UV[128-d user vector]
  N --- DOT((dot product))
  UV --- DOT
```
- **Why no item-ID embedding:** an ID table cannot embed an unseen SKU. Here warm and cold SKUs go through the same function of content, so a SKU with zero history already sits near the shoppers who like similar products.
- **Training:** symmetric InfoNCE with learnable temperature; negatives are in-batch plus category-matched hard negatives; bf16 autocast, cosine LR with warmup, 4 persistent DataLoader workers; checkpoint selected on cold Recall@10 over validation users (best epoch 6).
- **Modality dropout** (0.15) randomly hides an input type so the model stays useful when the image or text is weak.

### 3.3 MMoE ranker (ESMM-style)
```mermaid
flowchart LR
  F[user emb + item emb + tabular] --> EX[Shared experts]
  EX --> G1[Gate + tower: CTR]
  EX --> G2[Gate + tower: CVR]
  G1 --> CTR[pCTR]
  G2 --> CVR[pCVR]
  CTR --> PB[p buy = pCTR x pCVR]
  CVR --> PB
```
Conversion is only observed after a click, which biases a stand-alone pCVR. ESMM trains pCTR on **all impressions** and pCVR through **pCTCVR = pCTR x pCVR**, removing that bias.
Validation AUC (time split): **pCTR 0.750**, **pCVR 0.702**. (pCVR was 0.50 until the synthetic conversion probability was made affinity-dependent.)

### 3.4 UCB bandit, guardrails and MMR
See [2.6](#26-scoring-and-guardrails). UCB is optimism under uncertainty: a SKU with N=0 gets the full bonus, a graduated SKU almost none. `alpha` trades discovery speed for revenue
(flow 4: alpha 0.05 costs 0.9% revenue, alpha 0.30 costs 6.6%).

### 3.5 Qwen3-VL enrichment, fallback and rationale
- OpenAI-compatible call at `http://127.0.0.1:1234` with the image as base64; JSON-schema prompt for attributes, plain prompt for a 1-2 sentence rationale.
- Latency about 1.4 s for enrichment and 0.5-0.9 s for a rationale; the only slow step in onboarding.
- Safety net: deterministic fallback (colour/edge statistics -> templates), disk cache and a JSONL audit log. The `source` field (`vlm` or `fallback`) is always returned, so the UI never hides which path ran.

### 3.6 Dual FAISS index and hot ingestion
- Two flat inner-product indices (unit vectors, so inner product = cosine): **warm** (1,200) and **cold-start** (300).
- `hot_ingest()` appends one vector to the cold index and persists it: no retraining, no rebuild.
- `faiss-gpu` has no Windows wheel, so indices persist as faiss-cpu `IndexFlatIP` and search is an exact torch-CUDA matmul/top-k (backend `faiss-cpu+torch-cuda`); `StandardGpuResources` is used automatically where available.
- A start-up warm-up pays CUDA kernel start-up once, removing the one-off 115-136 ms first-ingest outlier.

## 4. Model comparison and metrics
Protocol: per test user, **relevant = top-10 of the 300 zero-click SKUs by hidden latent affinity**; candidates = all 300; checkpoint chosen on validation users, numbers on **1,000 disjoint test users**.
The hidden affinity is never given to any model.

### 4.1 Retrieval models (cold-start test set)
| Method | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | Recall@10 vs random |
|---|---|---|---|---|---|
| **Two-Tower: visual + text + tabular (ours)** | 0.563 | 0.808 | 0.582 | 0.719 | 18.4x |
| Two-Tower: visual + text | 0.564 | 0.805 | 0.577 | 0.712 | 18.4x |
| Two-Tower: text only | 0.523 | 0.758 | 0.541 | 0.672 | 17.1x |
| Two-Tower: visual only | 0.458 | 0.677 | 0.473 | 0.595 | 15.0x |
| Two-Tower: tabular only | 0.195 | 0.338 | 0.211 | 0.289 | 6.4x |
| Category popularity (no content) | 0.126 | 0.253 | 0.122 | 0.192 | 4.1x |
| Random | 0.031 | 0.064 | 0.031 | 0.049 | 1.0x |

**How to read it**
- **Content beats popularity:** the full Two-Tower reaches Recall@10 0.563 versus 0.126 for category popularity (4.5x) and 0.031 for random (18x). Popularity cannot rank zero-click SKUs by anything but category.
- **Text is the strongest single modality** (0.523), then visual (0.458). Tabular alone is weak (0.195) because price/margin/stock say little about style.
- **Modalities are complementary:** visual + text (0.564) beats either alone by 4-11 points.
- **Tabular adds nothing measurable to retrieval** (full 0.563 vs visual + text 0.564, within noise); it is kept because the ranker and guardrails use it.
- **Recall@20 0.808:** about four of five of a user's best 10 cold SKUs are in the top 20, which is what the candidate stage needs.

### 4.2 Retrieval by shopper style
| Shopper style | Recall@10 |
|---|---|
| Minimalist | 0.566 |
| Streetwear | 0.560 |
| Outdoor/Techwear | 0.582 |
| Classic Formal | 0.535 |
| Athleisure | 0.565 |

Recall is uniform across styles (0.535 to 0.582); the model is not winning on one easy segment. Classic Formal is lowest and Outdoor/Techwear highest.

### 4.3 Embedding alignment (linear CKA, 0 to 1)
| Pair | CKA |
|---|---|
| visual vs text | 0.409 |
| visual vs fused | 0.457 |
| text vs fused | 0.414 |
| fused vs latent style (all SKUs) | 0.638 |
| fused vs latent style (cold SKUs) | **0.688** |

Visual and text spaces are only moderately aligned with each other (they carry different information, hence the ablation gain), while the fused space aligns best with the ground-truth style, and *at least as well for cold SKUs as for all SKUs*: cold items live in the same geometry as warm ones.

### 4.4 Ranker
| Head | Validation AUC | Notes |
|---|---|---|
| pCTR | 0.750 | trained on all impressions |
| pCVR | 0.702 | trained through pCTCVR = pCTR x pCVR |

### 4.5 Exploration policies (14-day simulated catalog drop, 2,000 sessions/day, day 14)
| Policy | Impression coverage | Discovery (>=1 click) | Graduation (>=25 clicks) | Sold (>=1 sale) | Median TTFS (d) | Cold impr. share | CTR | Conversions | Margin revenue |
|---|---|---|---|---|---|---|---|---|---|
| Popularity (pure exploitation) | 0% | 0% | 0% | 0% | none sold | 0% | 0.207 | 35,252 | 1.71 M |
| Two-Tower, no exploration | 75% | 73% | 55% | 72% | 3.625 | 23% | 0.426 | 94,785 | 4.75 M |
| **Two-Tower + UCB + quota + MMR** | 87% | 87% | 71% | 87% | 0.125 | 34% | 0.420 | 93,011 | 4.68 M |

**How to read it**
- **Popularity never shows a cold SKU:** 0% coverage, discovery and graduation. Its revenue (1.71 M) is the cost of ignoring content.
- **Content retrieval alone** lifts revenue 2.8x because it shows relevant items, but discovery is slow (73% after 14 days; median time-to-first-sale 3.6 d).
- **UCB + quota + MMR adds speed, not revenue:** discovery 73% -> 87%, graduation 55% -> 71%, time-to-first-sale 3.6 d -> 0.125 d, for -1.4% revenue.

### 4.6 Which model does what in each flow
Core = ●, supporting = ○, not used = -.

| Model | 1 Onboarding | 2 Known feed | 3 Anonymous | 4 Explore-exploit | 5 Guardrails | 6 VLM rationale |
|---|---|---|---|---|---|---|
| Qwen3-VL (+ fallback) | ● | - | - | - | - | ● |
| OpenCLIP + BGE + tabular | ● | - | - | - | - | - |
| Item Tower | ● | ○ | ● | ● | ○ | ○ |
| User Tower | ● | ● | ○ | ● | ● | ● |
| Dual FAISS retrieval | ● | ● | ● | ● | ● | ○ |
| MMoE ranker | - | ● | ● | ● | ● | ○ |
| UCB bonus | - | ● | ● | ● | ○ | ● |
| MMR + guardrails + cold quota | - | ● | ● | ● | ● | ○ |
| Bandit simulator | - | - | - | ● | - | - |

Flow 1 exercises the build path (VLM, encoders, Tower, index); flows 2-5 the serve path (retrieval, MMoE, UCB/MMR); flow 6 adds the language layer.

### 4.7 Visualizations
All generated by `scripts/run_pipeline.py` into `outputs/plots` and `outputs/feature_visualizations`, and shown in Streamlit tab 4.

| Cold-start Recall@K and NDCG@K (Two-Tower vs baselines) | Modality ablation |
|---|---|
| <img src="outputs/plots/cold_start_recall_at_k.png" width="460"> | <img src="outputs/plots/modality_ablation_comparison.png" width="460"> |

| Training curves | 14-day bandit: discovery, graduation, time-to-first-sale, revenue |
|---|---|
| <img src="outputs/plots/training_curves.png" width="460"> | <img src="outputs/plots/bandit_discovery_and_ttfs.png" width="460"> |

| Embedding projection (warm vs cold, by style) | Representation alignment (CKA) |
|---|---|
| <img src="outputs/feature_visualizations/multimodal_embedding_pca_umap.png" width="460"> | <img src="outputs/feature_visualizations/cka_alignment.png" width="460"> |

| Modality alignment heatmaps | Catalog feature distributions (cold vs warm) |
|---|---|
| <img src="outputs/feature_visualizations/modality_alignment_heatmap.png" width="460"> | <img src="outputs/feature_visualizations/catalog_feature_distributions.png" width="460"> |

## 5. End-to-end flows
Six flows x two examples, available in Streamlit tab 6 and via `GET /api/v1/flows`, `POST /api/v1/flows/{id}/run`, `POST /api/v1/flows/run-all` (writes `outputs/metrics/e2e_flows_metrics.json`).
Each example reports ordered **stages** (metrics + latency), **overall metrics** and pass/fail **checks**. Outcome metrics use the hidden latent affinity the models never saw.
Onboarding is a dry run (live index untouched), and flows run on a baseline snapshot of impression/stock counters (`MerchandisingService.baseline_state`), so results do not depend on traffic simulated earlier (covered by a test).
This run: **57 / 58 checks pass**.

### 5.0 Scorecard
<img src="outputs/screenshots/tab6_flows_scorecard.png" alt="Streamlit tab 6 scorecard after Run all flows" width="900">

| Flow | Example | Headline | Second metric | Checks |
|---|---|---|---|---|
| onboarding | Techwear storm shell jacket | embed->index 27.6 ms; precision@10 1.00 (4.9x random) | total 770 ms incl. VLM (vlm) | 5/5 |
| onboarding | Athleisure performance runners | embed->index 32.4 ms; precision@10 1.00 (4.7x random) | total 737 ms incl. VLM (vlm) | 5/5 |
| feed known | Streetwear shopper | purchase lift 1.51x; click lift 1.33x | 10/10 cold; recall@100 0.80; diversity 0.29; 9.5 ms | 5/5 |
| feed known | Classic Formal shopper | purchase lift 3.75x; click lift 2.67x | 9/10 cold; recall@100 0.50; diversity 0.34; 11.8 ms | 5/5 |
| feed anonymous | Style hint: Athleisure | purchase lift 2.71x; click lift 2.19x | 10/10 cold; recall@100 0.44; diversity 0.35; 8.8 ms | 5/5 |
| feed anonymous | Session: viewed 3 techwear SKUs | purchase lift 3.79x; click lift 2.68x | 7/10 cold; recall@100 0.28; diversity 0.23; 8.8 ms | 5/5 |
| bandit graduation | Balanced UCB (alpha 0.05, 3 cold slots) | discovery 86.7%; graduation 45.7% | TTFS 0.125 d; revenue -0.9% vs no-explore | 4/4 |
| bandit graduation | Aggressive UCB (alpha 0.30, 6 cold slots) | discovery 87.0%; graduation 85.7% | TTFS 0.125 d; revenue -6.6% vs no-explore | 3/4 |
| guardrails diversity | Strict stock (>=60) and margin (>=0.50) | violations 0; slate 10 | relevance retained 96.1%; diversity +0.046 | 5/5 |
| guardrails diversity | Diversity: MMR lambda 0.4 vs pure relevance | violations 0; slate 10 | relevance retained 97.1%; diversity +0.145 | 5/5 |
| vlm rationale | Streetwear shopper | 524 ms; source vlm | 26 words; 2 grounded terms | 5/5 |
| vlm rationale | Classic Formal shopper | 567 ms; source vlm | 32 words; 5 grounded terms | 5/5 |

The one failed check is deliberate evidence of a trade-off: aggressive UCB (alpha 0.30, 6 cold slots) graduates 1.9x as many SKUs but costs 6.6% revenue against a 5% budget.

### 5.1 Flow 1 - Zero-click SKU onboarding

A merchandiser uploads a new product; it must become discoverable and find its audience with no click history. Dry run: the live cold index is not modified.

```mermaid
flowchart LR
  S1[1 VLM enrichment<br/>Qwen3-VL] --> S2[2 GPU encoding<br/>CLIP + BGE + tabular]
  S2 --> S3[3 Item Tower<br/>128-d vector]
  S3 --> S4[4 Cold index insert<br/>scratch clone]
  S4 --> S5[5 Target-user discovery<br/>top-10 users]
  S5 --> OUT[precision at 10<br/>lift vs random]
```

<details><summary>Streamlit tab 6 screenshot for this flow</summary>

<img src="outputs/screenshots/tab6_flow_onboarding.png" alt="Streamlit tab 6, onboarding flow" width="900">

</details>

**Steps**

1. **VLM enrichment:** Qwen3-VL reads the image and returns tags, occasion, silhouette, persona and a predicted style (metric: style correct).
2. **GPU encoding:** OpenCLIP image (512-d) and BGE text (384-d) plus tabular features are computed in bf16.
3. **Item Tower:** the three modalities are fused into a unit 128-d vector; quality is judged by cosine to its own style cluster and margin over the best other cluster, plus nearest warm SKUs.
4. **Cold index insert:** hot-ingest into a scratch clone; the check proves the live index size is unchanged.
5. **Target-user discovery:** inner product with all user vectors; precision@10 is the share of the top-10 users whose hidden style matches the SKU, compared with the base rate.

**Example 1: Techwear storm shell jacket** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | VLM enrichment | 740.7 | qwen3-vl-30b-a3b-instruct reads the image: tags, occasion, silhouette, persona | source **vlm**; n tags **4**; predicted style **Outdoor/Techwear**; style correct **1** |
| 2 | GPU encoding | 27.2 | OpenCLIP image + BGE text (title, brand, VLM tags) + tabular, bf16 autocast |  |
| 3 | Item Tower | - | Gated multimodal fusion -> 128-d unit vector | norm **1.000**; cos to own style cluster **0.526**; cos margin vs best other **0.339**; nearest warm mean sim **0.977**; nearest same category **1.000** |
| 4 | Cold index insert | 0.4 | Hot-ingest into cold-start index, no retraining (scratch clone) | size before **311**; size after **312** |
| 5 | Target-user discovery | - | Top-10 shoppers by inner product with the new SKU vector | style precision at 10 **1.000**; base rate **0.204**; lift vs random **4.890**; top score **0.692** |

Overall metrics

| embed to index ms | total ms | target style precision at 10 | lift vs random | vlm source |
|---|---|---|---|---|
| 27.6 | 770.3 | 1.000 | 4.890 | vlm |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Embed -> index latency (ms) | 27.6 | < 100 | PASS |
| Unit-norm item vector | 1.000 | ~ 1.0 | PASS |
| Closest to its own style cluster | 0.339 | > 0 | PASS |
| Target users match style | 1.000 | >= 0.6 | PASS |
| Live index untouched | 0 | = 0 changes | PASS |

</details>

**Example 2: Athleisure performance runners** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | VLM enrichment | 702.1 | qwen3-vl-30b-a3b-instruct reads the image: tags, occasion, silhouette, persona | source **vlm**; n tags **4**; predicted style **Athleisure**; style correct **1** |
| 2 | GPU encoding | 31.9 | OpenCLIP image + BGE text (title, brand, VLM tags) + tabular, bf16 autocast |  |
| 3 | Item Tower | - | Gated multimodal fusion -> 128-d unit vector | norm **1.000**; cos to own style cluster **0.603**; cos margin vs best other **0.378**; nearest warm mean sim **0.947**; nearest same category **1.000** |
| 4 | Cold index insert | 0.5 | Hot-ingest into cold-start index, no retraining (scratch clone) | size before **311**; size after **312** |
| 5 | Target-user discovery | - | Top-10 shoppers by inner product with the new SKU vector | style precision at 10 **1.000**; base rate **0.213**; lift vs random **4.695**; top score **0.690** |

Overall metrics

| embed to index ms | total ms | target style precision at 10 | lift vs random | vlm source |
|---|---|---|---|---|
| 32.4 | 736.9 | 1.000 | 4.690 | vlm |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Embed -> index latency (ms) | 32.4 | < 100 | PASS |
| Unit-norm item vector | 1.000 | ~ 1.0 | PASS |
| Closest to its own style cluster | 0.378 | > 0 | PASS |
| Target users match style | 1.000 | >= 0.6 | PASS |
| Live index untouched | 0 | = 0 changes | PASS |

</details>
### 5.2 Flow 2 - Personalised feed for a known shopper

A returning shopper opens the feed. This is one `/recommend` call, broken into its stages.

```mermaid
flowchart LR
  S1[1 User Tower<br/>profile + last 10] --> S2[2 Dual retrieval<br/>warm + cold top-K]
  S2 --> S3[3 MMoE ranking<br/>pCTR, pCVR]
  S3 --> S4[4 UCB re-rank<br/>guardrails, quota, MMR]
  S4 --> S5[5 Expected outcome<br/>vs popularity slate]
```

<details><summary>Streamlit tab 6 screenshot for this flow</summary>

<img src="outputs/screenshots/tab6_flow_feed_known.png" alt="Streamlit tab 6, feed_known flow" width="900">

</details>

**Steps**

1. **User Tower:** a 128-d vector from the profile and attention over the last 10 purchases (metrics: norm, cosine to the user's style cluster).
2. **Dual retrieval:** top-K from the warm and cold indices; *candidate recall@100* is the share of the user's truly best SKUs that made it into the 100 candidates, the ceiling for later stages.
3. **MMoE ranking:** pCTR, pCVR; *rank correlation with truth* checks the ordering against hidden affinity.
4. **UCB re-rank:** guardrails drop ineligible SKUs, UCB adds the exploration bonus, the quota forces cold SKUs in, MMR diversifies (metrics: filtered count, cold in slate, diversity, UCB share of score).
5. **Expected outcome:** expected clicks/purchases from hidden affinity versus a popularity-only slate for the same shopper; *cost of exploration* compares with the exploit-only slate.

**Example 1: Streetwear shopper** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | User Tower | - | Profile + attention over last-10 purchases -> 128-d vector | history items **10**; norm **1.000**; cos to style cluster **0.425** |
| 2 | Dual retrieval | 0.7 | Warm top-60 + cold top-40 by inner product (exact, GPU) | candidates **100**; cold candidates **40**; candidate recall at 100 **0.800**; mean truth affinity **0.925** |
| 3 | MMoE ranking | 1.8 | pCTR, pCVR and p(buy)=pCTR*pCVR for every candidate | mean pctr **0.369**; mean pcvr **0.406**; rank corr with truth **0.747** |
| 4 | UCB re-rank | 7.1 | Guardrails, UCB bonus, cold-slot quota, MMR diversity | filtered by guardrails **8**; cold in slate **10**; diversity **0.293**; categories **3**; ucb share of score **0.525** |
| 5 | Expected outcome | - | Hidden-affinity click model vs popularity-only feed | exp clicks **2.508**; exp purchases **1.463**; popularity exp purchases **0.971**; lift vs popularity **1.506**; cost of exploration pct **5.758** |

Overall metrics

| latency ms | purchase lift vs popularity | click lift vs popularity | cold in slate | candidate recall at 100 | diversity |
|---|---|---|---|---|---|
| 9.520 | 1.506 | 1.334 | 10 | 0.800 | 0.293 |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Slate filled | 10 | = 10 | PASS |
| Cold quota met | 10 | >= 3 | PASS |
| Guardrail violations | 0 | = 0 | PASS |
| Beats popularity-only feed | 1.506 | > 1.0 | PASS |
| Serving latency (ms) | 9.520 | < 100 | PASS |

</details>

**Example 2: Classic Formal shopper** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | User Tower | - | Profile + attention over last-10 purchases -> 128-d vector | history items **10**; norm **1.000**; cos to style cluster **0.543** |
| 2 | Dual retrieval | 1.0 | Warm top-60 + cold top-40 by inner product (exact, GPU) | candidates **100**; cold candidates **40**; candidate recall at 100 **0.500**; mean truth affinity **2.117** |
| 3 | MMoE ranking | 2.2 | pCTR, pCVR and p(buy)=pCTR*pCVR for every candidate | mean pctr **0.631**; mean pcvr **0.695**; rank corr with truth **0.382** |
| 4 | UCB re-rank | 8.6 | Guardrails, UCB bonus, cold-slot quota, MMR diversity | filtered by guardrails **13**; cold in slate **9**; diversity **0.335**; categories **5**; ucb share of score **0.404** |
| 5 | Expected outcome | - | Hidden-affinity click model vs popularity-only feed | exp clicks **4.251**; exp purchases **3.335**; popularity exp purchases **0.889**; lift vs popularity **3.753**; cost of exploration pct **13.9** |

Overall metrics

| latency ms | purchase lift vs popularity | click lift vs popularity | cold in slate | candidate recall at 100 | diversity |
|---|---|---|---|---|---|
| 11.8 | 3.753 | 2.668 | 9 | 0.500 | 0.335 |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Slate filled | 10 | = 10 | PASS |
| Cold quota met | 9 | >= 3 | PASS |
| Guardrail violations | 0 | = 0 | PASS |
| Beats popularity-only feed | 3.753 | > 1.0 | PASS |
| Serving latency (ms) | 11.8 | < 100 | PASS |

</details>
### 5.3 Flow 3 - Anonymous / cold shopper

No account: a style hint or three viewed SKUs becomes a session vector built from item embeddings only. The rest of the pipeline is identical to flow 2.

```mermaid
flowchart LR
  S1[1 Session vector<br/>style hint or viewed SKUs] --> S2[2 Dual retrieval]
  S2 --> S3[3 MMoE ranking]
  S3 --> S4[4 UCB re-rank]
  S4 --> S5[5 Expected outcome<br/>vs popularity slate]
```

<details><summary>Streamlit tab 6 screenshot for this flow</summary>

<img src="outputs/screenshots/tab6_flow_feed_anonymous.png" alt="Streamlit tab 6, feed_anonymous flow" width="900">

</details>

**Steps**

1. **Session vector:** centroid of the hinted style's items or of the viewed SKUs, normalised (metrics: signals used, cosine to the group centroid).
2. **Dual retrieval, MMoE, UCB re-rank, expected outcome:** as in flow 2. Candidate recall@100 is lower because a session vector is coarser than a user vector.

**Example 1: Style hint: Athleisure** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | Session vector | - | Anonymous input -> pseudo-user vector (no account, no history) | mode **style hint**; signals **1**; norm **1.000**; cos to group centroid **1.000**; group size **426** |
| 2 | Dual retrieval | 0.6 | Warm top-60 + cold top-40 by inner product (exact, GPU) | candidates **100**; cold candidates **40**; candidate recall at 100 **0.444**; mean truth affinity **1.411** |
| 3 | MMoE ranking | 1.5 | pCTR, pCVR and p(buy)=pCTR*pCVR for every candidate | mean pctr **0.564**; mean pcvr **0.597**; rank corr with truth **0.270** |
| 4 | UCB re-rank | 6.7 | Guardrails, UCB bonus, cold-slot quota, MMR diversity | filtered by guardrails **12**; cold in slate **10**; diversity **0.351**; categories **6**; ucb share of score **0.454** |
| 5 | Expected outcome | - | Hidden-affinity click model vs popularity-only feed | exp clicks **3.062**; exp purchases **2.139**; popularity exp purchases **0.789**; lift vs popularity **2.710**; cost of exploration pct **9.634** |

Overall metrics

| latency ms | purchase lift vs popularity | click lift vs popularity | cold in slate | candidate recall at 100 | diversity | target group |
|---|---|---|---|---|---|---|
| 8.790 | 2.710 | 2.185 | 10 | 0.443 | 0.351 | Athleisure |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Slate filled | 10 | = 10 | PASS |
| Cold quota met | 10 | >= 3 | PASS |
| Guardrail violations | 0 | = 0 | PASS |
| Beats popularity-only feed | 2.710 | > 1.0 | PASS |
| Serving latency (ms) | 8.790 | < 100 | PASS |

</details>

**Example 2: Session: viewed 3 techwear SKUs** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | Session vector | - | Anonymous input -> pseudo-user vector (no account, no history) | mode **session views**; signals **3**; norm **1.000**; cos to group centroid **0.492**; group size **409** |
| 2 | Dual retrieval | 0.6 | Warm top-60 + cold top-40 by inner product (exact, GPU) | candidates **100**; cold candidates **40**; candidate recall at 100 **0.275**; mean truth affinity **1.353** |
| 3 | MMoE ranking | 1.4 | pCTR, pCVR and p(buy)=pCTR*pCVR for every candidate | mean pctr **0.780**; mean pcvr **0.807**; rank corr with truth **0.205** |
| 4 | UCB re-rank | 6.9 | Guardrails, UCB bonus, cold-slot quota, MMR diversity | filtered by guardrails **12**; cold in slate **7**; diversity **0.230**; categories **3**; ucb share of score **0.247** |
| 5 | Expected outcome | - | Hidden-affinity click model vs popularity-only feed | exp clicks **2.886**; exp purchases **1.966**; popularity exp purchases **0.518**; lift vs popularity **3.792**; cost of exploration pct **10.2** |

Overall metrics

| latency ms | purchase lift vs popularity | click lift vs popularity | cold in slate | candidate recall at 100 | diversity | target group |
|---|---|---|---|---|---|---|
| 8.830 | 3.792 | 2.677 | 7 | 0.275 | 0.229 | Outdoor/Techwear |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Slate filled | 10 | = 10 | PASS |
| Cold quota met | 7 | >= 3 | PASS |
| Guardrail violations | 0 | = 0 | PASS |
| Beats popularity-only feed | 3.792 | > 1.0 | PASS |
| Serving latency (ms) | 8.830 | < 100 | PASS |

</details>
### 5.4 Flow 4 - Explore-exploit: discovery to graduation

A 7-day simulated catalog drop (2,000 sessions/day) comparing the chosen UCB setting with no exploration and with popularity-only serving. Stages are day snapshots of one run, so their latency is the run total.

```mermaid
flowchart LR
  S1[Day 1 exposure<br/>cold slots + UCB bonus] --> S2[Day 2 first clicks]
  S2 --> S3[Day 4 first sales]
  S3 --> S4[Day 7 graduation<br/>25 clicks]
  S4 --> S5[Business impact<br/>revenue vs baselines]
```

<details><summary>Streamlit tab 6 screenshot for this flow</summary>

<img src="outputs/screenshots/tab6_flow_bandit_graduation.png" alt="Streamlit tab 6, bandit_graduation flow" width="900">

</details>

**Steps**

1. **Exposure (day 1):** the quota and UCB bonus put zero-click SKUs in front of shoppers (cold impression share, coverage).
2. **First clicks (day 2):** discovery rate = share of cold SKUs with at least one click.
3. **First sales (day 4):** sold rate and median time-to-first-sale.
4. **Graduation (day 7):** share with >= 25 clicks, enough signal to treat the SKU as warm.
5. **Business impact:** margin revenue versus no exploration and versus popularity-only serving.

**Example 1: Balanced UCB (alpha 0.05, 3 cold slots)** - 4/4 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | Day 1 - exposure | 88.8 | Cold-slot quota + UCB bonus put new SKUs in front of shoppers | cold impression share **0.463**; impression coverage **0.870** |
| 2 | Day 2 - first clicks | 88.8 | Shoppers click; zero-click SKUs get their first signal | discovery rate **0.850**; ctr **0.432** |
| 3 | Day 4 - first sales | 88.8 | Conversions start; time-to-first-sale falls | sold rate **0.843**; median ttfs days **0.125** |
| 4 | Day 7 - graduation | 88.8 | >=25 clicks: enough signal for collaborative models to take over | graduation rate **0.457**; discovery rate **0.867** |
| 5 | Business impact | - | Margin revenue vs no-exploration and popularity-only serving | margin revenue **2,517,705.2**; vs no exploration pct **-0.868**; vs popularity pct **186.3**; mean true affinity shown **2.098** |

Overall metrics

| discovery rate | graduation rate | median ttfs days | revenue vs no exploration pct | discovery vs no exploration pp |
|---|---|---|---|---|
| 0.867 | 0.457 | 0.125 | -0.870 | 35.7 |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Discovery beats no-exploration | 0.867 | > 0.510 | PASS |
| Graduation beats no-exploration | 0.457 | > 0.290 | PASS |
| Popularity-only never discovers | 0.000 | = 0 | PASS |
| Revenue cost of exploring (%) | 0.870 | < 5 | PASS |

</details>

**Example 2: Aggressive UCB (alpha 0.30, 6 cold slots)** - 3/4 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | Day 1 - exposure | 86.6 | Cold-slot quota + UCB bonus put new SKUs in front of shoppers | cold impression share **0.829**; impression coverage **0.870** |
| 2 | Day 2 - first clicks | 86.6 | Shoppers click; zero-click SKUs get their first signal | discovery rate **0.870**; ctr **0.409** |
| 3 | Day 4 - first sales | 86.6 | Conversions start; time-to-first-sale falls | sold rate **0.867**; median ttfs days **0.125** |
| 4 | Day 7 - graduation | 86.6 | >=25 clicks: enough signal for collaborative models to take over | graduation rate **0.857**; discovery rate **0.870** |
| 5 | Business impact | - | Margin revenue vs no-exploration and popularity-only serving | margin revenue **2,373,258.5**; vs no exploration pct **-6.555**; vs popularity pct **169.9**; mean true affinity shown **1.982** |

Overall metrics

| discovery rate | graduation rate | median ttfs days | revenue vs no exploration pct | discovery vs no exploration pp |
|---|---|---|---|---|
| 0.870 | 0.857 | 0.125 | -6.560 | 36.0 |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Discovery beats no-exploration | 0.870 | > 0.510 | PASS |
| Graduation beats no-exploration | 0.857 | > 0.290 | PASS |
| Popularity-only never discovers | 0.000 | = 0 | PASS |
| Revenue cost of exploring (%) | 6.560 | < 5 | **FAIL** |

</details>
### 5.5 Flow 5 - Guardrails and diversity

The same shopper and candidates are served under the default policy and a variant, to show the hard constraints hold and what diversity costs.

```mermaid
flowchart LR
  S1[1 Candidate pool<br/>identical for both] --> S2[2 Guardrail filter<br/>stock, margin]
  S2 --> S3[3 Cold-slot quota]
  S3 --> S4[4 MMR diversity]
  S4 --> S5[5 Relevance cost<br/>expected purchases]
```

<details><summary>Streamlit tab 6 screenshot for this flow</summary>

<img src="outputs/screenshots/tab6_flow_guardrails_diversity.png" alt="Streamlit tab 6, guardrails_diversity flow" width="900">

</details>

**Steps**

1. **Candidate pool:** one retrieval for both settings.
2. **Guardrail filter:** how many candidates pass the default vs the variant rules (strict example: stock >= 60 and margin >= 0.50).
3. **Cold-slot quota:** zero-click SKUs in the slate for both policies versus the quota.
4. **MMR diversity:** slate diversity and category count, default vs variant.
5. **Relevance cost:** expected purchases of the variant as a share of the default slate. It is a ratio, not a guarantee.

**Example 1: Strict stock (>=60) and margin (>=0.50)** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | Candidate pool | 0.6 | Dual retrieval output (identical for both settings) | candidates **100** |
| 2 | Guardrail filter | - | Stock and margin hard filters before selection | default pass **92**; variant pass **35**; variant dropped pct **62.0**; min stock **60**; margin floor **0.500** |
| 3 | Cold-slot quota | - | Guaranteed positions for zero-click SKUs | default cold **10**; variant cold **10**; quota **3** |
| 4 | MMR diversity | 5.3 | Penalise near-duplicate visuals in the slate | default diversity **0.293**; variant diversity **0.339**; default categories **3**; variant categories **3** |
| 5 | Relevance cost | - | Expected purchases (hidden affinity) of constrained vs default slate | default exp purchases **1.463**; variant exp purchases **1.406**; relevance retained pct **96.1**; variant mean p buy **0.235** |

Overall metrics

| stock violations | margin violations | relevance retained pct | diversity gain | slate size |
|---|---|---|---|---|
| 0 | 0 | 96.1 | 0.046 | 10 |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Stock violations | 0 | = 0 | PASS |
| Margin violations | 0 | = 0 | PASS |
| Cold quota met | 10 | >= 3 | PASS |
| Relevance retained (%) | 96.1 | >= 60 | PASS |
| Slate filled | 10 | = 10 | PASS |

</details>

**Example 2: Diversity: MMR lambda 0.4 vs pure relevance** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | Candidate pool | 0.5 | Dual retrieval output (identical for both settings) | candidates **100** |
| 2 | Guardrail filter | - | Stock and margin hard filters before selection | default pass **92**; variant pass **92**; variant dropped pct **0.000**; min stock **3**; margin floor **0.300** |
| 3 | Cold-slot quota | - | Guaranteed positions for zero-click SKUs | default cold **10**; variant cold **10**; quota **3** |
| 4 | MMR diversity | 6.1 | Penalise near-duplicate visuals in the slate | default diversity **0.151**; variant diversity **0.296**; default categories **1**; variant categories **3** |
| 5 | Relevance cost | - | Expected purchases (hidden affinity) of constrained vs default slate | default exp purchases **1.514**; variant exp purchases **1.470**; relevance retained pct **97.1**; variant mean p buy **0.274** |

Overall metrics

| stock violations | margin violations | relevance retained pct | diversity gain | slate size |
|---|---|---|---|---|
| 0 | 0 | 97.1 | 0.145 | 10 |

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Stock violations | 0 | = 0 | PASS |
| Margin violations | 0 | = 0 | PASS |
| Cold quota met | 10 | >= 3 | PASS |
| Relevance retained (%) | 97.1 | >= 60 | PASS |
| Diversity gain | 0.145 | > 0 | PASS |

</details>
### 5.6 Flow 6 - VLM shopper rationale

The system explains a placed SKU to a shopper with Qwen3-VL, with a deterministic fallback if the VLM is down.

```mermaid
flowchart LR
  S1[1 Feed placement<br/>new arrival in the feed] --> S2[2 VLM generation<br/>image + metadata + style]
  S2 --> S3[3 Rationale quality<br/>length, grounding, tone]
  S3 --> S4[4 Fallback safety net<br/>deterministic text]
```

<details><summary>Streamlit tab 6 screenshot for this flow</summary>

<img src="outputs/screenshots/tab6_flow_vlm_rationale.png" alt="Streamlit tab 6, vlm_rationale flow" width="900">

</details>

**Steps**

1. **Feed placement:** the first cold SKU of a personalised feed is chosen (rank, p(buy), UCB bonus).
2. **VLM generation:** Qwen3-VL writes two sentences from the image, metadata and the shopper's style; source and latency are recorded.
3. **Rationale quality:** word range, sentence count, grounded terms (product words found in the text) and no emoji.
4. **Fallback safety net:** the deterministic template is generated too and must mention the product title.

**Example 1: Streetwear shopper** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | Feed placement | 8.8 | New arrival surfaced by the personalised feed | rank **1**; p buy **0.362**; ucb bonus **0.178** |
| 2 | VLM generation | 524.2 | qwen3-vl-30b-a3b-instruct: image + metadata + shopper style -> 2 sentences | source **vlm** |
| 3 | Rationale quality | - | Length, product grounding, tone | words **26**; sentences **1**; grounded terms **2**; mentions **duffel, functional**; has emoji **0** |
| 4 | Fallback safety net | 0.0 | Deterministic template used when the VLM endpoint is down | fallback words **27**; fallback mentions title **1** |

Overall metrics

| latency ms | source | words | grounded terms |
|---|---|---|---|
| 524.2 | vlm | 26 | 2 |

> This duffel’s clean lines and practical design match the quiet confidence of streetwear—functional without fuss, it goes with everything from your daily grind to weekend plans.

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Length (words) | 26 | 8-60 | PASS |
| Grounded in product | 2 | >= 1 | PASS |
| No emoji | 0 | = 0 | PASS |
| Fallback available | 27 | > 0 | PASS |
| Latency (s) | 0.524 | < 30 | PASS |

</details>

**Example 2: Classic Formal shopper** - 5/5 checks

Stage-level metrics

| # | Stage | ms | What it does | Metrics |
|---|---|---|---|---|
| 1 | Feed placement | 22.1 | New arrival surfaced by the personalised feed | rank **1**; p buy **0.444**; ucb bonus **0.178** |
| 2 | VLM generation | 566.6 | qwen3-vl-30b-a3b-instruct: image + metadata + shopper style -> 2 sentences | source **vlm** |
| 3 | Rationale quality | - | Length, product grounding, tone | words **32**; sentences **2**; grounded terms **5**; mentions **classic, duffel, minimalist, neutral, striped**; has emoji **0** |
| 4 | Fallback safety net | 0.0 | Deterministic template used when the VLM endpoint is down | fallback words **28**; fallback mentions title **1** |

Overall metrics

| latency ms | source | words | grounded terms |
|---|---|---|---|
| 566.6 | vlm | 32 | 5 |

> This duffel’s classic silhouette and subtle striped pattern in neutral tones offer understated elegance that complements a timeless wardrobe. Its minimalist design ensures it remains versatile for both travel and daily use.

<details><summary>Checks</summary>

| Check | Value | Target | Result |
|---|---|---|---|
| Length (words) | 32 | 8-60 | PASS |
| Grounded in product | 5 | >= 1 | PASS |
| No emoji | 0 | = 0 | PASS |
| Fallback available | 28 | > 0 | PASS |
| Latency (s) | 0.567 | < 30 | PASS |

</details>

## 6. Operational metrics
Measured live by `scripts/verify_app.py` (`outputs/metrics/latency_benchmarks.json`, RTX 3090, API + Streamlit running).

| Operation | n | mean ms | p50 ms | p95 ms |
|---|---|---|---|---|
| /health | 20 | 12.4 | 11.5 | 13.9 |
| /recommend (known user) | 50 | 16.0 | 15.9 | 17.9 |
| /recommend (anonymous) | 30 | 13.3 | 13.1 | 14.8 |
| /simulate-traffic (2,000 sessions) | 5 | 92.5 | 91.1 | 107.3 |
| Hot ingest: GPU embed | 7 | 29.3 | 28.0 | 35.6 |
| Hot ingest: cold-index insert | 7 | 1.5 | 1.4 | 1.7 |
| Hot ingest: embed -> searchable (total) | 7 | 30.8 | 29.4 | 37.2 |

- Throughput: **72 req/s** at concurrency 8 (200/200 ok).
- Hot ingestion embed -> searchable: p50 **29.4 ms**, p95 **37.2 ms**, target < 100 ms (met). VLM enrichment adds about 1.4 s and is reported separately.
- Flow timings in section 5 are in-process wall-clock and include GPU contention with the running servers, so they exceed the API benchmarks.
- Quality gates: **30/30** live verification checks, **34** pytest tests, **57/58** flow checks.

## 7. Metric definitions
| Metric | Meaning |
|---|---|
| Recall@K | share of a user's truly best items that appear in the top K |
| NDCG@K | like recall but rewards placing relevant items higher |
| AUC | probability a positive example is scored above a negative one (0.5 = chance) |
| CKA | centered kernel alignment between two embedding spaces (0 to 1) |
| Impression coverage / discovery rate | share of cold SKUs with >= 1 impression / >= 1 click |
| Graduation rate | share of cold SKUs with >= 25 clicks |
| Sold rate / TTFS | share with >= 1 sale / days to the first sale (median over SKUs that sold) |
| Lift vs popularity | expected purchases (hidden affinity) of our slate / those of a popularity-only slate, same shopper |
| Precision@10 (onboarding) | share of the top-10 target users whose hidden style matches the SKU |
| Candidate recall@100 | share of a user's best SKUs present in the 100 retrieved candidates |
| Cost of exploration | expected-purchase loss versus an exploit-only slate |
| Relevance retained | expected purchases of the variant slate / the default slate |
| p50 / p95 | median / 95th-percentile latency |

## 8. API, UI, screenshots and presentation
**API** (Swagger at `/apidocs/`, Pydantic validation returns 422 on bad input, every request logged to JSONL)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | model, index, VLM, GPU status |
| POST | `/api/v1/recommend` | 10-slot slate for `user_id` or an anonymous style hint / viewed SKUs |
| POST | `/api/v1/rationale` | Qwen3-VL shopper rationale (fallback if VLM down) |
| POST | `/api/v1/ingest-sku` | multipart image + metadata: VLM, encode, Tower, hot-ingest (`dry_run` supported) |
| POST | `/api/v1/simulate-traffic` | simulate catalog-drop sessions with a chosen policy |
| GET | `/api/v1/sku/<id>` | SKU card with live impressions, clicks, purchases |
| GET | `/api/v1/flows` | catalog of 6 flows x 2 examples |
| POST | `/api/v1/flows/<id>/run` | run one flow (optional `example_ids`) |
| POST | `/api/v1/flows/run-all` | run all, write `e2e_flows_metrics.json` |
| GET | `/api/v1/metrics`, `/users`, `/logs`, `/artifacts/<folder>/<name>` | offline metrics, users, log tail, files from `outputs/` |

**Streamlit tabs:** 1 Live feed and explore-exploit · 2 SKU onboarding studio · 3 Discovery simulator · 4 Visualizations and metrics · 5 Architecture, logs and API · 6 End-to-end flows.

### Streamlit app screens
Live Playwright captures in `outputs/screenshots/`, regenerated by `run_e2e.sh`.

**Tab 1 - Live feed and explore-exploit.** Persona, slate size, UCB alpha, MMR lambda, stock/margin guardrails and cold-slot quota drive a live `/recommend` call; every card shows pCTR, pCVR, p(buy), the exploit vs UCB score split and an on-demand Qwen3-VL rationale.

<img src="outputs/screenshots/tab1_live_feed.png" alt="Tab 1 live feed" width="900">

**Tab 2 - SKU onboarding studio.** Upload or pick a preset, onboard in one click; shows VLM / GPU embed / index insert / embed-to-index latency, extracted attributes, nearest warm SKUs and the top-10 target users.

<img src="outputs/screenshots/tab2_onboarding_studio.png" alt="Tab 2 onboarding studio" width="900">

**Tab 3 - Discovery simulator.** Simulate catalog-drop days with a chosen policy; discovery, graduation and time-to-first-sale update live, next to the saved 14-day benchmark.

<img src="outputs/screenshots/tab3_discovery_simulator.png" alt="Tab 3 discovery simulator" width="900">

**Tab 4 - Visualizations and metrics.** Offline metric table, every plot from section 4.7 and the CKA alignment.

<details><summary>Show tab 4 screenshot</summary>

<img src="outputs/screenshots/tab4_visualizations_metrics.png" alt="Tab 4 visualizations and metrics" width="900">

</details>

**Tab 5 - Architecture, logs and API.** Architecture diagram, GPU / FAISS telemetry, live pipeline and API logs, and an API inspector.

<img src="outputs/screenshots/tab5_architecture_logs_api.png" alt="Tab 5 architecture, logs and API" width="900">

**Tab 6 - End-to-end flows.** Six flows x two examples with stage cards, overall metrics and checks (per-flow captures are in section 5; the scorecard is in 5.0).

**Swagger UI** at `/apidocs/`:

<img src="outputs/screenshots/swagger_apidocs.png" alt="Swagger UI" width="900">

**Presentation** (`presentation/`): `New_SKU_Merchandising_ColdStart_Deck.pptx` (+ `.pdf`), 61 slides: table of contents, end-to-end flow, all models and comparisons,
flow- and stage-level metrics, a screenshot scenario story, appendix and glossary. Rebuild with `python presentation/build_deck.py` (numbers are read from the metrics files).

**Plots** (`outputs/plots`, `outputs/feature_visualizations`): `cold_start_recall_at_k`, `modality_ablation_comparison`, `training_curves`, `bandit_discovery_and_ttfs`,
`multimodal_embedding_pca_umap`, `modality_alignment_heatmap`, `cka_alignment`, `catalog_feature_distributions`.

## 9. Caveats
- **Synthetic data.** Affinity is generated from a latent style model, so absolute recall is not a prediction for real catalogs; the comparisons (lift over baselines, ablations, bandit policies) are the meaningful part.
- User profile features include style-affinity values directly, which makes the user side easy; the item side must still infer style from content.
- Click/purchase outcomes in the simulator and flows come from the same hidden affinity the ground truth uses.
- Feed lift is not uniform across shoppers (see the scorecard); the lowest example is still above 1.0x.
- `faiss-gpu` has no Windows wheel: indices persist as faiss-cpu `IndexFlatIP` and search runs on CUDA (`faiss-cpu+torch-cuda`).
- UMAP is broken in this environment (NumPy 2 / numba), so the "UMAP" panel falls back to t-SNE; the file keeps its spec name.
- Fallback enrichment gets ~79% style accuracy from images; live Qwen tags are free-form and slightly noisier for the Two-Tower (cold R@10 0.563 vs 0.58 with fallback tags in an earlier run).
- `run_e2e.sh` restores the persisted indices after live verification so test SKUs do not remain; set `KEEP_VERIFY_STATE=1` to keep them.

## 10. Layout
```
config/settings.py        paths, seed, dims, VLM endpoint overrides
src/data                  synthetic catalog + studio images
src/features              VLM client, multimodal encoders
src/models                Two-Tower, MMoE ranker, trainer, evaluation
src/retrieval             dual FAISS index, UCB/MMR re-ranker, simulator
src/api                   Flask app, service, end-to-end flows
src/ui                    Streamlit app (6 tabs)
scripts                   run_pipeline.py, verify_app.py
tests                     34 tests (models, retrieval, API, flows)
presentation              slide deck (pptx, pdf) and builder
outputs/{data,models,indices,plots,feature_visualizations,metrics,screenshots,logs}
```
