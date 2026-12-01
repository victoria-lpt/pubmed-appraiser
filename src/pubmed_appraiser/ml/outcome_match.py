"""Does the outcome a paper reports mean the same thing as the outcome its authors registered?

Matching is by meaning: acronyms are first expanded using the paper's own
definitions (Schwartz–Hearst), then both texts are embedded with a local
biomedical model and compared by cosine similarity.

The decision thresholds are *learned from data* (`pubmed-appraiser calibrate-outcomes`):
we collect real trials where both the paper and ClinicalTrials.gov state a primary
outcome, and compare similarity for true pairs (a paper and its own registration)
with random pairs (a paper and some other trial's registration). A reported
outcome only counts as a possible switch when it looks no more related to its own
registration than a random trial's outcome typically does.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import embeddings
from .design import MODEL_DIR

THRESHOLDS_PATH = MODEL_DIR / "outcome_thresholds.json"
# Used only until `calibrate-outcomes` has been run.
DEFAULT_THRESHOLDS = {"match": 0.45, "switch": 0.15, "method": "default"}


@dataclass
class OutcomeMatch:
    similarity: float
    verdict: str  # "match" | "partial"
    method: str  # "embedding" | "word overlap"
    registered: str
    reported: str


@lru_cache(maxsize=1)
def thresholds() -> dict:
    if THRESHOLDS_PATH.exists():
        return json.loads(THRESHOLDS_PATH.read_text())
    return DEFAULT_THRESHOLDS


_GENERIC = re.compile(
    r"\b(?:change|changes|from|baseline|to|at|in|of|the|a|an|and|or|score|scores|measured|by|using|with|"
    r"week|weeks|month|months|day|days|year|years|\d+|primary|outcome|end ?point)\b",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    return " ".join(_GENERIC.sub(" ", text).split()) or text


def _word_overlap(a: str, b: str) -> float:
    wa = {w[:6] for w in re.findall(r"[a-z]{4,}", _clean(a).lower())}
    wb = {w[:6] for w in re.findall(r"[a-z]{4,}", _clean(b).lower())}
    return len(wa & wb) / len(wa) if wa else 1.0


@lru_cache(maxsize=8192)
def score(registered: str, reported: str, context: str = "") -> tuple[float, str]:
    abbr = embeddings.find_abbreviations(context) if context else {}
    reg = embeddings.expand_abbreviations(registered, abbr)
    rep = embeddings.expand_abbreviations(reported, abbr)
    sim = embeddings.similarity(_clean(reg), _clean(rep))
    if sim is None:
        return _word_overlap(reg, rep), "word overlap"
    return sim, "embedding"


def compare(registered_outcomes: list[str], reported: str, context: str = "") -> OutcomeMatch | None:
    """Best match among the registered primary outcomes for the reported one."""
    if not registered_outcomes or not reported:
        return None
    scored = [(score(r, reported, context), r) for r in registered_outcomes]
    (sim, method), reg = max(scored, key=lambda t: t[0][0])
    th = thresholds() if method == "embedding" else {"match": 0.5, "switch": 0.25}
    verdict = "match" if sim >= th["match"] else "partial"  # a low score alone did not identify real switches
    return OutcomeMatch(similarity=sim, verdict=verdict, method=method, registered=reg, reported=reported)


PROMOTION_MARGIN = 0.05  # chosen on 201 expert-labelled trials (HiddenOutcomeChanges)


def secondary_promoted(primaries: list[str], secondaries: list[str], reported: str, context: str = "") -> str | None:
    """The registered secondary outcome the reported primary resembles more than any registered primary, if any."""
    if not primaries or not secondaries or not reported:
        return None
    best_p = max(score(p, reported, context)[0] for p in primaries)
    best_s, sec = max(((score(x, reported, context)[0], x) for x in secondaries), key=lambda t: t[0])
    return sec if best_s > best_p + PROMOTION_MARGIN else None


# --- calibration ---------------------------------------------------------------


def collect_pairs(n_trials: int) -> list[dict]:
    """Real (paper primary outcome, registered primary outcome) pairs from recent RCTs."""
    import httpx

    from ..checks.effects import stated_primary_outcome
    from ..pubmed import NCBIClient
    from ..registry import fetch_record

    q = '"Randomized Controlled Trial"[pt] AND "clinicaltrials.gov"[si] AND hasabstract AND ("2015"[dp] : "2025"[dp])'
    pairs = []
    with NCBIClient() as ncbi, httpx.Client(timeout=20.0, headers={"User-Agent": "pubmed-appraiser"}) as http:
        ids = ncbi.search(q, retmax=n_trials * 3, sort="pub_date")
        for paper in ncbi.fetch(ids, with_full_text=False):
            if len(pairs) >= n_trials:
                break
            reported = stated_primary_outcome(paper.abstract)
            if not reported or not paper.trial_ids:
                continue
            try:
                rec = fetch_record(paper.trial_ids[0], http)
            except Exception:  # noqa: BLE001
                continue
            if rec.primary_outcomes:
                pairs.append(
                    {
                        "pmid": paper.pmid,
                        "trial_id": rec.trial_id,
                        "reported": reported,
                        "registered": rec.primary_outcomes,
                        "context": paper.abstract,
                    }
                )
    return pairs


def calibrate(pairs: list[dict], seed: int = 11) -> dict:
    rng = random.Random(seed)
    true_sims, rand_sims = [], []
    for i, p in enumerate(pairs):
        true_sims.append(max(score(r, p["reported"], p["context"])[0] for r in p["registered"]))
        j = rng.choice([k for k in range(len(pairs)) if k != i])
        rand_sims.append(max(score(r, p["reported"], p["context"])[0] for r in pairs[j]["registered"]))
    t, r = np.array(true_sims), np.array(rand_sims)
    # "switch" = no more similar than the median unrelated outcome; "match" = above 95% of unrelated outcomes.
    th = {
        "switch": float(np.quantile(r, 0.50)),
        "match": float(np.quantile(r, 0.95)),
        "method": "embedding" if embeddings.available() else "word overlap",
        "n_pairs": len(pairs),
    }
    from sklearn.metrics import roc_auc_score

    th["auc_true_vs_random"] = float(roc_auc_score([1] * len(t) + [0] * len(r), np.concatenate([t, r])))
    th["true_pairs_flagged_as_switch"] = float(np.mean(t < th["switch"]))
    th["true_pairs_matched"] = float(np.mean(t >= th["match"]))
    th["random_pairs_matched"] = float(np.mean(r >= th["match"]))
    THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLDS_PATH.write_text(json.dumps(th, indent=2))
    thresholds.cache_clear()
    return th


def save_pairs(pairs: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(p) for p in pairs))


def load_pairs(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
