# Marketplace Dynamic Feed Ranking (GPU)

A GPU-accelerated, end-to-end **dynamic feed ranker for a two-sided marketplace** (lodging, local experiences and delivery). It balances **demand-side affinity** against **supply-side constraints**: real-time inventory liquidity, H3 geography, seller exposure fairness (Lagrangian pacing + cold-start boost), cancellation risk and net margin / GMV. It ships with a Flask API, a 5-tab Streamlit control tower, and a local **Qwen3-VL** merchandising co-pilot.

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
| Orchestration | `src/ranking/pipeline.py` | per-stage CUDA-synchronised latency telemetry |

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
src/ranking/                utility.py, constrained_reranker.py, pipeline.py, reports.py
src/api/app.py              Flask + Flasgger
src/ui/streamlit_app.py     5-tab control tower
tests/                      test_pipeline.py (32 tests), verify_ui_playwright.py
outputs/                    data/, models/, plots/, reports/, screenshots/, logs/  (git-ignored)
```

`reports.py` is an addition to the specified layout: it produces the policy comparison, Pareto sweep, fairness / dual-convergence and latency artifacts that `train.py` calls at the end.
