"""Honeypot core: shared state for all sessions, plus the tarpit timing model.

Sessions are keyed by (transport, server-observed source, client label), so a
client can never reach another client's filesystem or history, and an HTTP
client cannot address a terminal session. The registry is bounded: idle
sessions expire and the oldest are evicted when the cap is reached.
"""
from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass

from .backend import OfflineBackend, OpenAICompatibleBackend
from .bait import build_fs
from .canary import CanaryRegistry
from .logger import EventLog
from .persona import Persona, make_persona
from .session import Session


@dataclass
class Config:
    seed: str = "web-prod"
    host: str = "127.0.0.1"
    terminal_port: int = 2323
    http_port: int = 8088
    log_path: str | None = None
    llm_url: str | None = None
    llm_model: str = "llm-asm"
    llm_api_key: str | None = None
    llm_timeout: float = 6.0
    tarpit_min: float = 0.2
    tarpit_max: float = 1.5
    max_delay: float = 4.0
    max_sessions: int = 512
    session_ttl: float = 1800.0


class Honeypot:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()
        self.seed = self.config.seed
        self.persona: Persona = make_persona(self.seed)
        self.canaries = CanaryRegistry(self.seed)
        self.log = EventLog(self.config.log_path)
        self.backend = (
            OpenAICompatibleBackend(self.config.llm_url, self.config.llm_model,
                                    self.config.llm_api_key, self.config.llm_timeout)
            if self.config.llm_url else OfflineBackend()
        )
        self._rng = random.Random(f"tarpit:{self.seed}")
        self._rng_lock = threading.Lock()
        # key -> (session, last_seen_monotonic)
        self._sessions: dict[tuple[str, str, str], tuple[Session, float]] = {}
        self._lock = threading.Lock()
        # Build once so every honeytoken exists before the first request arrives.
        self.template_fs = build_fs(self.persona, self.canaries, self.seed)

    @staticmethod
    def _key(transport: str, source: str, label: str) -> tuple[str, str, str]:
        return (transport, source, label)

    def session(self, label: str, source: str, user_agent: str = "", transport: str = "tcp") -> Session:
        """Return the session for this client, creating it if needed.

        `source` must be the address the server observed, never a value the
        client supplied. `label` only distinguishes sessions from one source.
        """
        key = self._key(transport, source, label)
        now = time.monotonic()
        with self._lock:
            self._expire(now)
            entry = self._sessions.get(key)
            if entry is not None:
                # Existing session: refresh its timestamp and return it unchanged.
                session = entry[0]
            else:
                self._make_room()
                session = Session(label, self, source, user_agent)
                self.log.emit("session_open", sid=label, source=source,
                              transport=transport, user_agent=user_agent)
            self._sessions[key] = (session, now)
            return session

    def release(self, label: str, source: str, transport: str = "tcp") -> None:
        """Drop a session when its connection closes."""
        with self._lock:
            if self._sessions.pop(self._key(transport, source, label), None) is not None:
                self.log.emit("session_close", sid=label, source=source, transport=transport)

    def active_sessions(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _expire(self, now: float) -> None:
        """Drop sessions idle longer than the TTL. Caller holds self._lock."""
        ttl = self.config.session_ttl
        for key, (_, seen) in list(self._sessions.items()):
            if now - seen > ttl:
                del self._sessions[key]

    def _make_room(self) -> None:
        """Evict the least recently used sessions until one new slot is free.

        Called only when a session is being created, never for a lookup of an
        existing one. Caller holds self._lock.
        """
        overflow = len(self._sessions) - self.config.max_sessions + 1
        if overflow <= 0:
            return
        oldest = sorted(self._sessions.items(), key=lambda kv: kv[1][1])[:overflow]
        for key, _ in oldest:
            del self._sessions[key]

    def tarpit_delay(self, agent_score: float) -> float:
        """Seconds to stall before answering. Automated clients get slower replies."""
        with self._rng_lock:
            base = self._rng.uniform(self.config.tarpit_min, self.config.tarpit_max)
        return min(base * (1.0 + agent_score), self.config.max_delay)
