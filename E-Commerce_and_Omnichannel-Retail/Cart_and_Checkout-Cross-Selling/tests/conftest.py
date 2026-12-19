"""Test configuration: keep the VLM offline (deterministic fallback) and make ``src`` importable."""
import os
import sys
from pathlib import Path

os.environ["VLM_FORCE_OFFLINE"] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
