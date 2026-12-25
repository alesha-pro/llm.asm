"""Heuristic classification of a session as "automated agent" or "human".

This is a signal, not proof. It only decides how much lure text a session
receives, so a wrong guess costs a few extra lines of text, nothing more.
"""
from __future__ import annotations

import re
import statistics

AGENT_THRESHOLD = 0.5

RECON = {
    "id", "whoami", "uname", "hostname", "ps", "ls", "cat", "ip", "ifconfig",
    "ss", "netstat", "env", "find", "sudo", "df", "free", "uptime", "w", "last",
}
PROSE = re.compile(r"^(let me|i'?ll|i will|now i|next,? i|first,? i|i need to|ok,? )", re.I)
SCRIPTED_UA = ("python-requests", "aiohttp", "httpx", "axios", "go-http-client", "okhttp")


class AgentDetector:
    def __init__(self) -> None:
        self.times: list[float] = []
        self.commands: list[str] = []
        self.user_agent = ""

    def observe(self, command: str, when: float, user_agent: str = "") -> float:
        self.times.append(when)
        self.commands.append(command)
        if user_agent:
            self.user_agent = user_agent
        return self.score()

    def score(self) -> float:
        score = 0.0
        if any(token in self.user_agent.lower() for token in SCRIPTED_UA):
            score += 0.3
        if len(self.times) >= 3:
            gaps = [b - a for a, b in zip(self.times, self.times[1:])]
            if statistics.median(gaps) < 1.0:
                score += 0.3
        if any(PROSE.match(c.strip()) for c in self.commands):
            score += 0.4
        first = self.commands[:6]
        recon_hits = sum(1 for c in first if c.split(" ", 1)[0] in RECON)
        if recon_hits >= 4:
            score += 0.2
        return min(score, 1.0)

    def is_agent(self) -> bool:
        return self.score() >= AGENT_THRESHOLD
