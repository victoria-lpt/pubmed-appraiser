from __future__ import annotations

from typing import Protocol


class LLMProvider(Protocol):
    name: str

    def available(self) -> bool: ...

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        """Return a JSON object matching `schema`."""
        ...


class NoLLM:
    name = "none"

    def available(self) -> bool:
        return False

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        raise RuntimeError("No LLM configured")
