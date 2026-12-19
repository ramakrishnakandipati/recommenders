"""Structured logging: console + rotating text log + thread-safe JSONL metric sinks."""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Union

from config import settings

_LOCK = threading.Lock()
_CONFIGURED = False


def get_logger(name: str = "nsm") -> logging.Logger:
    """Logger writing to console and outputs/logs/pipeline.log (rotating)."""
    global _CONFIGURED
    root = logging.getLogger("nsm")
    if not _CONFIGURED:
        with _LOCK:
            if not _CONFIGURED:
                root.setLevel(logging.INFO)
                fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
                fh = RotatingFileHandler(settings.F_PIPELINE_LOG, maxBytes=5_000_000,
                                         backupCount=3, encoding="utf-8")
                fh.setFormatter(fmt)
                sh = logging.StreamHandler(sys.stdout)
                sh.setFormatter(fmt)
                root.addHandler(fh)
                root.addHandler(sh)
                root.propagate = False
                _CONFIGURED = True
    return root if name == "nsm" else root.getChild(name)


def log_jsonl(path: Union[str, Path], record: Dict[str, Any]) -> None:
    """Append one JSON record (with timestamp) to a JSONL file; thread-safe."""
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    line = json.dumps(rec, default=str)
    with _LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def log_training(record: Dict[str, Any]) -> None:
    log_jsonl(settings.F_TRAIN_LOG, record)


def log_vlm(record: Dict[str, Any]) -> None:
    log_jsonl(settings.F_VLM_LOG, record)


def log_api(record: Dict[str, Any]) -> None:
    log_jsonl(settings.F_API_LOG, record)


def tail(path: Union[str, Path], n: int = 50) -> str:
    """Return the last n lines of a text file ('' if missing)."""
    p = Path(path)
    if not p.exists():
        return ""
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-n:])
