"""How well are a review's claims linked to the sentences (and citations) that back them?

There is no public gold standard for this, so the check is a hand-labelled sample:
random 2024 open-access narrative reviews, every claim the tool extracts from the
conclusion, and every review sentence it links to that claim. Each sentence is
labelled R (makes the claim's point), T (same topic, not the point) or X (off topic).
Labels live in evaluation/review_matching_labels.json.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

QUERY = (
    "review[pt] NOT systematic[sb] NOT meta-analysis[pt] AND pubmed pmc[sb] AND 2024[dp] "
    "AND (treatment OR therapy OR diet OR exercise)"
)
LABELS = Path(__file__).resolve().parents[3] / "evaluation" / "review_matching_labels.json"


def sample(n_reviews: int = 12, seed: int = 7) -> list[dict]:
    """Claims and their matched sentences for a reproducible sample of reviews."""
    from ..checks.review_evidence import match_sentences, split_claims
    from ..claims import find_claim
    from ..models import StudyDesign
    from ..pubmed import NCBIClient
    from .design import classify

    rng = random.Random(seed)
    with NCBIClient() as ncbi:
        ids = ncbi.search(QUERY, retmax=80)
        rng.shuffle(ids)
        papers = ncbi.fetch(ids[:30])
    out: list[dict] = []
    for p in papers:
        if classify(p).design is not StudyDesign.NARRATIVE_REVIEW or len(p.cited_sentences) < 20:
            continue
        texts = [s.text for s in p.cited_sentences]
        for claim, _ in split_claims(find_claim(p.abstract).text):
            idx = match_sentences(claim, texts, p.full_text or "", [s.paragraph for s in p.cited_sentences])
            out.append({"pmid": p.pmid, "claim": claim, "matches": [texts[i] for i in idx]})
        if len({o["pmid"] for o in out}) >= n_reviews:
            break
    return out


def score(path: Path = LABELS) -> dict:
    rows = json.loads(path.read_text())["rows"]
    claims = [r for r in rows if not r["not_a_claim"]]
    labels = "".join(r["labels"] for r in claims)
    n = len(labels)
    return {
        "reviews": len({r["pmid"] for r in rows}),
        "claims_extracted": len(rows),
        "not_claims": len(rows) - len(claims),
        "sentences": n,
        "relevant": labels.count("R") / n,
        "on_topic": (labels.count("R") + labels.count("T")) / n,
        "claims_with_relevant_match": sum("R" in r["labels"] for r in claims) / len(claims),
    }
