"""Local LLM via Ollama's HTTP API (https://github.com/ollama/ollama/blob/main/docs/api.md).

Install Ollama, then e.g. `ollama pull llama3.1:8b` and run with
`PUBMED_APPRAISER_LLM=ollama`. Nothing leaves your machine.
"""

from __future__ import annotations

import json
import time

import httpx


class OllamaProvider:
    name = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434", timeout: float = 300.0):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._checked: tuple[float, bool] | None = None

    def available(self) -> bool:
        # Checked for every paper: remember the answer for a minute so a stopped Ollama costs 2 s once, not per paper.
        now = time.monotonic()
        if self._checked and now - self._checked[0] < 60:
            return self._checked[1]
        ok = self._check()
        self._checked = (now, ok)
        return ok

    def _check(self) -> bool:
        try:
            resp = httpx.get(f"{self.host}/api/tags", timeout=2.0)
            resp.raise_for_status()
        except httpx.HTTPError:
            return False
        names = {m.get("name", "") for m in resp.json().get("models", [])}
        return self.model in names or f"{self.model}:latest" in names

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        resp = httpx.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "format": schema,  # Ollama constrains output to this JSON schema
                "options": {"temperature": 0},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return json.loads(resp.json()["message"]["content"])
