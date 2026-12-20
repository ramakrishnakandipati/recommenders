"""Small JSON helpers shared by training / evaluation stages."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


def update_json_section(path: Path, key: str, value: Dict[str, Any]) -> None:
    """Merge one top-level section into a JSON file (so several stages can share training_history.json)."""
    cur = read_json(path, {}) or {}
    cur[key] = value
    write_json(path, cur)
