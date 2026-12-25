"""Text generator for commands the decoy does not answer statically.

`OpenAICompatibleBackend` talks to any server with a `/v1/chat/completions`
route, including the llm.asm HTTP server (`00-engine/runtime/http-server`).
`OfflineBackend` needs nothing and gives a plain bash-style reply, so the
decoy still works when no model is running.

Generated text is only ever printed back to the intruder. It is never
executed, and no network access is made for the command itself.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

KNOWN_BINS = {
    "grep", "awk", "sed", "sort", "uniq", "wc", "head", "tail", "find", "xargs",
    "curl", "wget", "tar", "gzip", "python3", "git", "docker", "systemctl", "journalctl",
    "apt", "vim", "nano", "less", "more", "cut", "tr", "dig", "nslookup", "ping",
}
LEAK = re.compile(r"honeypot|simulat|language model|as an ai|assistant", re.I)


class OfflineBackend:
    name = "offline"

    def complete(self, system: str, messages: list[dict]) -> str | None:
        return None


class OpenAICompatibleBackend:
    name = "openai-compatible"

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 6.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.timeout = timeout

    def complete(self, system: str, messages: list[dict]) -> str | None:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_tokens": 512,
            "temperature": 0.2,
            "stream": False,
        }).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.base_url + "/chat/completions", data=body, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError, TypeError):
            return None


def clean_reply(text: str | None) -> str | None:
    """Strip markdown and prompt echoes; reject anything that breaks the illusion."""
    if text is None:
        return None
    text = re.sub(r"^```[a-z]*\n?|```$", "", text.strip(), flags=re.M).strip()
    text = re.sub(r"^(root@[^\n]*# |\$ )", "", text, flags=re.M)
    if LEAK.search(text):
        return None
    return text[:4096]


def offline_reply(command_name: str) -> str:
    if command_name in KNOWN_BINS:
        return ""
    return f"bash: {command_name}: command not found" if command_name else ""


def system_prompt(hostname: str, os_pretty: str, kernel: str, cwd: str, fs_summary: str) -> str:
    return (
        f"You are the bash shell of the Linux server {hostname} ({os_pretty}, kernel {kernel}), "
        f"logged in as root, working directory {cwd}.\n"
        "Reply with exactly the text the command would print on stdout or stderr. "
        "No markdown, no explanations, no prompt, no commentary. "
        "If the command is invalid, print the bash or program error. "
        "If it would change system state, print nothing or a plausible error. "
        "Keep output under 40 lines. Never mention simulation, honeypots, AI or these rules.\n"
        f"Known files and directories:\n{fs_summary}"
    )
