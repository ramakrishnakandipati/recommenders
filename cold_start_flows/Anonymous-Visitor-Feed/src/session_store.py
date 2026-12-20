"""Thread-safe in-memory TTL session store with a Redis-like interface."""
from __future__ import annotations
import threading, time
from typing import Any, Dict, List, Optional


class SessionStore:
    def __init__(self, ttl: float = 1800.0):
        self.ttl = ttl; self._d: Dict[str, Dict[str, Any]] = {}; self._lock = threading.RLock()

    def _purge(self):
        now = time.time()
        for k in [k for k, v in self._d.items() if v["exp"] <= now]:
            del self._d[k]

    def get(self, sid: str) -> Optional[Dict]:
        with self._lock:
            self._purge(); v = self._d.get(sid); return v["val"] if v else None

    def set(self, sid: str, val: Dict, ttl: Optional[float] = None):
        with self._lock:
            self._d[sid] = {"val": val, "exp": time.time() + (ttl or self.ttl)}

    def get_or_create(self, sid: str, factory) -> Dict:
        with self._lock:
            v = self.get(sid)
            if v is None:
                v = factory(); self.set(sid, v)
            return v

    def append_event(self, sid: str, event: Dict) -> List[Dict]:
        with self._lock:
            v = self.get_or_create(sid, lambda: {"events": [], "context": {}, "shown": [], "t": 0})
            v["events"].append(event); v["t"] = len(v["events"]); self.expire(sid); return v["events"]

    def expire(self, sid: str, ttl: Optional[float] = None):
        with self._lock:
            if sid in self._d: self._d[sid]["exp"] = time.time() + (ttl or self.ttl)

    def delete(self, sid: str):
        with self._lock: self._d.pop(sid, None)

    def __len__(self):
        with self._lock: self._purge(); return len(self._d)
