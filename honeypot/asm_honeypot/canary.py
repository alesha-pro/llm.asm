"""Honeytokens: fake credentials that are logged when an intruder uses them.

The tokens are random strings with the shape of real credentials. They are
never valid anywhere; their only purpose is to be recognised in the logs
when an attacker copies them into a later command.
"""
from __future__ import annotations

import random
import string
import threading

UPPER_ALNUM = string.ascii_uppercase + string.digits
B64ISH = string.ascii_letters + string.digits + "+/"


class CanaryRegistry:
    def __init__(self, seed: str) -> None:
        self._rng = random.Random(f"canary:{seed}")
        self._lock = threading.Lock()
        self._token_for: dict[str, str] = {}
        self._label_for: dict[str, str] = {}

    def get(self, label: str, kind: str = "token") -> str:
        """Return the token for `label`, minting it on first use."""
        with self._lock:
            if label not in self._token_for:
                if kind == "aws_access_key":
                    token = "AKIA" + "".join(self._rng.choice(UPPER_ALNUM) for _ in range(16))
                elif kind == "aws_secret":
                    token = "".join(self._rng.choice(B64ISH) for _ in range(40))
                else:
                    token = "".join(self._rng.choice(UPPER_ALNUM) for _ in range(32))
                self._token_for[label] = token
                self._label_for[token] = label
            return self._token_for[label]

    def find_in(self, text: str) -> list[str]:
        """Labels of every honeytoken that appears in `text`."""
        with self._lock:
            return [label for token, label in self._label_for.items() if token in text]
