PY ?= python
.PHONY: setup data train index flows visualize api ui test verify pipeline
setup:
	$(PY) -m pip install -r requirements.txt && $(PY) -m playwright install chromium
data:
	$(PY) scripts/run_pipeline.py --stage data
train:
	$(PY) scripts/run_pipeline.py --stage train
index:
	$(PY) scripts/run_pipeline.py --stage index
flows:
	$(PY) scripts/run_pipeline.py --stage flows
visualize:
	$(PY) scripts/run_pipeline.py --stage eval --stage flows --stage viz
api:
	$(PY) -m src.api.app
ui:
	streamlit run ui/streamlit_app.py --server.port 8511
test:
	$(PY) -m pytest tests/ -v
verify:
	$(PY) scripts/verify_e2e.py
pipeline:
	$(PY) scripts/run_pipeline.py
