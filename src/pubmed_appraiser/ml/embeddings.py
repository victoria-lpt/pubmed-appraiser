"""Local biomedical sentence embeddings for meaning-level text matching.

Uses NeuML/pubmedbert-base-embeddings-8M: PubMedBERT distilled into a static
Model2Vec model (~30 MB, numpy only, no GPU). It is downloaded once from
Hugging Face and cached; everything then runs offline on your machine.

Set PUBMED_APPRAISER_EMBEDDINGS=off to disable; callers then fall back to
word-overlap matching.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np

MODEL_ID = os.environ.get("PUBMED_APPRAISER_EMBEDDING_MODEL", "NeuML/pubmedbert-base-embeddings-8M")


@lru_cache(maxsize=1)
def _model():
    if os.environ.get("PUBMED_APPRAISER_EMBEDDINGS", "on").lower() in {"off", "0", "false"}:
        return None
    try:
        from model2vec import StaticModel

        return StaticModel.from_pretrained(MODEL_ID)
    except Exception:  # noqa: BLE001 — no network / no cache: degrade gracefully
        return None


def available() -> bool:
    return _model() is not None


def encode(texts: list[str]) -> np.ndarray | None:
    m = _model()
    if m is None or not texts:
        return None
    v = np.asarray(m.encode(texts), dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return v / norms


def similarity(a: str, b: str) -> float | None:
    v = encode([a, b])
    return None if v is None else float(v[0] @ v[1])


def best_match(query: str, candidates: list[str]) -> tuple[int, float] | None:
    """Index and cosine similarity of the candidate closest in meaning to `query`."""
    if not candidates:
        return None
    v = encode([query, *candidates])
    if v is None:
        return None
    sims = v[1:] @ v[0]
    i = int(sims.argmax())
    return i, float(sims[i])


# --- acronyms (Schwartz & Hearst, 2003) ------------------------------------------

_PAREN = re.compile(r"\(([A-Za-z][A-Za-z0-9\-]{1,9})\)")


def _schwartz_hearst(short: str, long_text: str) -> str | None:
    """Find the shortest tail of `long_text` whose letters spell `short` (the published algorithm)."""
    s, l_ = len(short) - 1, len(long_text) - 1
    while s >= 0:
        c = short[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        while l_ >= 0 and (long_text[l_].lower() != c or (s == 0 and l_ > 0 and long_text[l_ - 1].isalnum())):
            l_ -= 1
        if l_ < 0:
            return None
        l_ -= 1
        s -= 1
    start = long_text.rfind(" ", 0, l_ + 1) + 1
    return long_text[start:].strip()


@lru_cache(maxsize=256)
def find_abbreviations(text: str) -> dict[str, str]:
    """{'PUQE': 'Pregnancy-Unique Quantification of Emesis', ...} as defined in the text itself."""
    out: dict[str, str] = {}
    for m in _PAREN.finditer(text):
        short = m.group(1)
        if not any(ch.isupper() for ch in short) or short in out:
            continue
        before = text[max(0, m.start() - 120) : m.start()].rstrip()
        words = before.split()
        window = " ".join(words[-min(len(short) + 5, len(short) * 2, len(words)) :])
        long_form = _schwartz_hearst(short, window)
        if long_form and len(long_form) > len(short) and long_form.lower() != short.lower():
            out[short] = long_form
    return out


def expand_abbreviations(text: str, abbreviations: dict[str, str]) -> str:
    for short, long_form in abbreviations.items():
        text = re.sub(rf"\b{re.escape(short)}\b", f"{long_form} ({short})", text)
    return text
