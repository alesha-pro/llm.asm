"""Honeypot core: shared state for all sessions, plus the tarpit timing model."""
from __future__ import annotations

import random
import threading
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
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        # Build once so every honeytoken exists before the first request arrives.
        self.template_fs = build_fs(self.persona, self.canaries, self.seed)

    def session(self, sid: str, source: str, user_agent: str = "") -> Session:
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = Session(sid, self, source, user_agent)
                self.log.emit("session_open", sid=sid, source=source, user_agent=user_agent)
            return self._sessions[sid]

    def tarpit_delay(self, agent_score: float) -> float:
        """Seconds to stall before answering. Automated clients get slower replies."""
        with self._rng_lock:
            base = self._rng.uniform(self.config.tarpit_min, self.config.tarpit_max)
        return min(base * (1.0 + agent_score), self.config.max_delay)
