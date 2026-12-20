"""Centralised structured logging: console + rotating files under outputs/logs/."""
from __future__ import annotations

import json
import logging
import sys
from logging.handlers import RotatingFileHandler
from typing import Any, Dict

from config.settings import settings

LOG_FILES = {
    "pipeline": "pipeline_execution.log",
    "training": "training_audit.log",
    "api": "flask_api.log",
    "vlm": "vlm_inference.log",
}
_FMT = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")


def get_logger(kind: str = "pipeline", console: bool = True) -> logging.Logger:
    """Return a logger writing to outputs/logs/<file for kind>. Idempotent."""
    name = f"oos.{kind}"
    log = logging.getLogger(name)
    if getattr(log, "_oos_ready", False):
        return log
    log.setLevel(logging.INFO)
    log.propagate = False
    fh = RotatingFileHandler(settings.p("logs", LOG_FILES.get(kind, f"{kind}.log")),
                             maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(_FMT)
    log.addHandler(fh)
    if console:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(_FMT)
        log.addHandler(sh)
    log._oos_ready = True  # type: ignore[attr-defined]
    return log


def jlog(log: logging.Logger, event: str, **fields: Any) -> None:
    """Emit one structured JSON line."""
    payload: Dict[str, Any] = {"event": event, **fields}
    log.info(json.dumps(payload, default=str))
