"""Checklist-based appraisal by an LLM, with quote verification.

The model judges each risk-of-bias domain for the paper's design and must quote
the sentence it relied on. Quotes that do not appear in the paper are marked
unverified, which guards against hallucinated evidence.
"""

from __future__ import annotations

import re

from ..checks.signals import OBSERVATIONAL, REVIEW, TRIAL, family
from ..models import LLMDomainJudgement, Paper, StudyDesign
from .base import LLMProvider

CHECKLISTS: dict[str, tuple[str, list[str]]] = {
    TRIAL: (
        "Cochrane RoB 2 (randomised trials)",
        [
            "Bias arising from the randomisation process",
            "Bias due to deviations from intended interventions",
            "Bias due to missing outcome data",
            "Bias in measurement of the outcome",
            "Bias in selection of the reported result",
        ],
    ),
    OBSERVATIONAL: (
        "ROBINS-E / Newcastle-Ottawa style (observational studies)",
        [
            "Bias due to confounding",
            "Bias in selection of participants",
            "Bias in classification of exposures",
            "Bias due to missing data",
            "Bias in measurement of outcomes",
            "Bias in selection of the reported result",
        ],
    ),
    REVIEW: (
        "AMSTAR 2 critical domains (systematic reviews)",
        [
            "Protocol registered before the review",
            "Adequacy of the literature search",
            "Justification for excluding studies",
            "Risk of bias of included studies assessed and considered",
            "Appropriateness of meta-analytic methods",
            "Assessment of publication bias",
        ],
    ),
}

SCHEMA = {
    "type": "object",
    "properties": {
        "domains": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string"},
                    "judgement": {"type": "string", "enum": ["low", "some_concerns", "high", "unclear"]},
                    "rationale": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["domain", "judgement", "rationale", "quote"],
            },
        }
    },
    "required": ["domains"],
}

SYSTEM = (
    "You are an experienced systematic reviewer appraising one study. Judge each listed domain as "
    "'low', 'some_concerns', 'high' or 'unclear' risk of bias, using only what the text says. "
    "If the text does not report something, say 'unclear' rather than guessing. For every domain, "
    "copy one short sentence verbatim from the text as 'quote' (empty string if none applies)."
)

MAX_CHARS = 24_000


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s).lower().strip()


def _select_text(paper: Paper) -> tuple[str, bool]:
    """Abstract plus as much of the full text as fits, methods first. Returns (text, truncated)."""
    head = f"TITLE: {paper.title}\n\nABSTRACT:\n{paper.abstract}"
    if not paper.full_text:
        return head, False
    body = paper.full_text
    m = re.search(r"\n(?:\d+\.?\s*)?(?:materials and )?methods?\b", body, re.IGNORECASE)
    if m:
        body = body[m.start() :] + "\n" + body[: m.start()]
    room = MAX_CHARS - len(head)
    return f"{head}\n\nFULL TEXT (methods first):\n{body[:room]}", len(body) > room


def appraise_with_llm(
    paper: Paper, design: StudyDesign, provider: LLMProvider
) -> tuple[list[LLMDomainJudgement], list[str]]:
    fam = family(design)
    if fam not in CHECKLISTS:
        return [], [f"No LLM checklist for design '{design.value}'."]
    tool, domains = CHECKLISTS[fam]
    text, truncated = _select_text(paper)
    user = f"Checklist: {tool}\nDomains:\n" + "\n".join(f"- {d}" for d in domains) + f"\n\nSTUDY TEXT:\n{text}"
    warnings = []
    if truncated:
        warnings.append(
            f"Full text longer than {MAX_CHARS:,} characters; the LLM saw methods first and a truncated remainder."
        )
    try:
        raw = provider.complete_json(SYSTEM, user, SCHEMA)
    except Exception as exc:  # noqa: BLE001 — a local model failing must not break the appraisal
        return [], [f"LLM appraisal failed ({provider.name}): {exc}"]

    haystack = _norm(paper.text)
    out = []
    for d in raw.get("domains", []):
        quote = (d.get("quote") or "").strip() or None
        verified = bool(quote) and len(_norm(quote)) > 15 and _norm(quote) in haystack
        judgement = d.get("judgement", "unclear")
        if judgement not in {"low", "some_concerns", "high", "unclear"}:
            judgement = "unclear"
        out.append(
            LLMDomainJudgement(
                domain=str(d.get("domain", ""))[:200],
                judgement=judgement,
                rationale=str(d.get("rationale", ""))[:1000],
                quote=quote,
                quote_verified=verified,
            )
        )
    unverified = sum(1 for j in out if j.quote and not j.quote_verified)
    if unverified:
        warnings.append(
            f"{unverified} LLM quote(s) could not be found in the paper text — treat those judgements with caution."
        )
    return out, warnings
