"""Append-only JSON-lines event log with an in-memory tail for inspection."""
from __future__ import annotations

import collections
import json
import threading
import time


class EventLog:
    def __init__(self, path: str | None = None, keep: int = 5000) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.recent: collections.deque = collections.deque(maxlen=keep)

    def emit(self, kind: str, **fields) -> dict:
        event = {"ts": round(time.time(), 3), "kind": kind, **fields}
        line = json.dumps(event, ensure_ascii=False)
        with self._lock:
            self.recent.append(event)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        return event
