"""Optional LLM appraisal. Off by default; only local providers are built in.

Select with the PUBMED_APPRAISER_LLM environment variable:
  none    (default) — no LLM, ML + rules only
  ollama  — a local model served by Ollama (http://localhost:11434)
"""

from __future__ import annotations

import os

from .base import LLMProvider, NoLLM
from .ollama import OllamaProvider


def get_provider(name: str | None = None) -> LLMProvider:
    name = (name or os.environ.get("PUBMED_APPRAISER_LLM", "none")).lower()
    if name == "none":
        return NoLLM()
    if name == "ollama":
        return OllamaProvider(
            model=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
            host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        )
    raise ValueError(f"Unknown LLM provider {name!r} (expected 'none' or 'ollama')")


__all__ = ["LLMProvider", "NoLLM", "OllamaProvider", "get_provider"]
