"""Structured logging: rich console + file logs, and JSONL audit loggers."""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict

from rich.logging import RichHandler

_configured = False


def setup_logging(log_file: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure the ``omni`` logger with a rich console handler and a file handler."""
    global _configured
    logger = logging.getLogger("omni")
    logger.setLevel(level)
    if not _configured:
        logger.addHandler(RichHandler(rich_tracebacks=True, show_path=False))
        _configured = True
    resolved = str(Path(log_file).resolve())
    if not any(getattr(h, "_omni_file", None) == resolved for h in logger.handlers):
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh._omni_file = resolved  # type: ignore[attr-defined]
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(fh)
    logger.propagate = False
    return logger


class JsonlLogger:
    """Thread-safe append-only JSON-lines writer."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: Dict[str, Any]) -> None:
        """Append one record with a timestamp."""
        rec = {"ts": time.time(), **record}
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=float) + "\n")
