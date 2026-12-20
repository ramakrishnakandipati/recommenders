#!/usr/bin/env bash
# One-command pipeline: data -> GPU train -> evaluate -> pytest -> Playwright UI verification.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
step() { echo; echo "==================== [$1/6] $2 ===================="; }
trap 'echo; echo "!! FAILED at line $LINENO (see outputs/logs/)"; exit 1' ERR

step 1 "Generate synthetic catalog + anonymous sessions"; $PY -m src.data_generator
step 2 "Train SASRec on GPU + warm-start bandit";          $PY -m src.train
step 3 "Offline eval, OPE (IPS/SNIPS/DR), latency, plots"; $PY -m src.evaluate
step 4 "End-to-end flows (5 flows x 2 examples, per-stage + overall metrics)"; $PY -m src.flows
$PY -m src.model_comparison   # 6 policies x 10 journeys (re-saves flows.json from the hybrid run)
step 5 "Unit + API tests (pytest)";                        $PY -m pytest tests/test_models_and_api.py -q -W ignore
step 6 "Playwright E2E (launches Flask + Streamlit)";      $PY -m playwright install chromium >/dev/null 2>&1 || true
$PY -m pytest tests/test_e2e_ui.py -q -W ignore
echo; echo "ALL STEPS PASSED. Artifacts in outputs/ (screenshots: outputs/screenshots)"
