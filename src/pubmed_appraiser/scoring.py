"""Decide whether the study is enough evidence for the authors' own conclusion.

The logic follows GRADE (the system used by Cochrane and guideline panels):
what the study design can show sets the starting point, then missing safeguards,
small samples and statistical errors lower it. On top of that we check *claim
fit*: a design that can only show a link must not be used to claim a cause.

Verdicts:
  Supported         — design and conduct are strong enough to back the conclusion
  Mostly supported  — reasonable evidence, but weaknesses mean it could change
  Weakly supported  — limited evidence; treat the conclusion as tentative
  Not supported     — this study alone is not enough to back the conclusion
  Unreliable        — retracted, or the reported numbers have serious errors
"""

from __future__ import annotations

import re

from .checks.signals import DIAGNOSTIC, MENDELIAN, OBSERVATIONAL, REVIEW, TRIAL, family
from .models import (
    BiasDomain,
    CitationMetrics,
    Claim,
    DesignPrediction,
    Finding,
    IntegrityReport,
    LLMDomainJudgement,
    Paper,
    Signal,
    StudyDesign,
    Verdict,
)

VERDICTS = {
    4: ("supported", "Supported", "The study's design and conduct are strong enough to back its conclusion."),
    3: (
        "mostly_supported",
        "Mostly supported",
        "Reasonable evidence for the conclusion, but some weaknesses mean it could change with better studies.",
    ),
    2: (
        "weakly_supported",
        "Weakly supported",
        "The evidence is limited — treat the conclusion as tentative, not established.",
    ),
    1: ("not_supported", "Not supported", "This study on its own is not enough evidence for its conclusion."),
    -1: (
        "no_results",
        "No results yet",
        "This is a study protocol or design paper: it describes a plan, so there are no results to back a conclusion.",
    ),
    0: (
        "unreliable",
        "Unreliable",
        "Do not rely on this paper: it was retracted or its reported numbers have serious errors.",
    ),
}

DESIGN_PLAIN = {
    StudyDesign.META_ANALYSIS: (
        "a meta-analysis",
        "pools the results of many studies, the strongest kind of evidence when the included studies are good",
    ),
    StudyDesign.SYSTEMATIC_REVIEW: (
        "a systematic review",
        "systematically gathers and appraises all relevant studies on the question",
    ),
    StudyDesign.RCT: (
        "a randomised controlled trial",
        "random allocation is the most reliable single-study way to show cause and effect",
    ),
    StudyDesign.NON_RANDOMISED_TRIAL: (
        "a non-randomised trial",
        "without random allocation, the groups may differ in ways other than the treatment",
    ),
    StudyDesign.COHORT: (
        "a cohort study",
        "follows people over time; good for showing links, but cannot rule out other explanations",
    ),
    StudyDesign.CASE_CONTROL: (
        "a case-control study",
        "compares people with and without a condition; prone to recall and selection bias",
    ),
    StudyDesign.CROSS_SECTIONAL: (
        "a cross-sectional study",
        "a snapshot at one point in time; it cannot tell which came first",
    ),
    StudyDesign.MENDELIAN_RANDOMISATION: (
        "a Mendelian randomisation study",
        "uses genetic variants as a natural experiment, which can point to cause and effect, "
        "but only if the variants affect the outcome solely through the exposure",
    ),
    StudyDesign.DIAGNOSTIC_ACCURACY: (
        "a diagnostic accuracy study",
        "measures how well a test finds a condition compared with a reference standard",
    ),
    StudyDesign.CASE_REPORT: ("a case report", "describes one or a few patients; nothing general can be concluded"),
    StudyDesign.NARRATIVE_REVIEW: (
        "a narrative review",
        "summarises other studies without a systematic search or appraisal, so it reflects the authors' selection",
    ),
    StudyDesign.PRECLINICAL: (
        "a laboratory / animal study",
        "results in cells or animals often do not carry over to people",
    ),
    StudyDesign.OTHER: ("an unclassified study type", "its design could not be determined"),
}

# Safeguards whose absence is worth calling out explicitly (weight >= this).
KEY_WEIGHT = 8


_PROTOCOL_TITLE = re.compile(
    r"\b(?:study|trial|review) protocol\b|\bprotocol for\b|\bprotocol of\b|:\s*(?:a |the )?protocol\b|"
    r"rationale and design|design and rationale|statistical analysis plan",
    re.IGNORECASE,
)


def is_protocol(paper: Paper) -> bool:
    """Protocols and design papers describe a plan; they have no results to judge."""
    if "Clinical Trial Protocol" in paper.publication_types:
        return True
    if _PROTOCOL_TITLE.search(paper.title):
        return True
    # BMJ Open-style protocol abstracts: "Methods and analysis" + "Ethics and dissemination", no "Results".
    abstract = paper.abstract
    return bool(
        re.search(r"^METHODS AND ANALYSIS\s*:", abstract, re.M | re.I)
        and re.search(r"^ETHICS AND DISSEMINATION\s*:", abstract, re.M | re.I)
        and not re.search(r"^RESULTS?\s*:", abstract, re.M | re.I)
    )


def quality_score(signals: list[Signal]) -> float:
    """0-100: share of applicable positive signals present, minus warning signs."""
    possible = sum(s.weight for s in signals if s.weight > 0)
    if possible == 0:
        return 0.0
    got = sum(s.weight for s in signals if s.weight > 0 and s.present)
    penalty = sum(-s.weight for s in signals if s.weight < 0 and s.present)
    return round(max(0.0, min(100.0, 100 * (got - penalty) / possible)), 1)


def small_sample_threshold(fam: str) -> int:
    return {TRIAL: 100, OBSERVATIONAL: 200, DIAGNOSTIC: 100}.get(fam, 0)


def _lower_first(s: str) -> str:
    return s[:1].lower() + s[1:]


_ACCURACY_CLAIM = re.compile(
    r"accura|sensitiv|specific|detect|diagnos|identif|discriminat|predict|screen|rule (?:in|out)|AUC|area under",
    re.IGNORECASE,
)


def _start_level(design: StudyDesign, fam: str, claim: Claim, evidence_level: int) -> int:
    """How far this design can take this kind of claim, before looking at conduct."""
    if design in (StudyDesign.CASE_REPORT, StudyDesign.NARRATIVE_REVIEW, StudyDesign.PRECLINICAL, StudyDesign.OTHER):
        return 1
    if fam == OBSERVATIONAL:
        # Observational designs are good evidence for a *link*, weak evidence for a *cause*.
        return 3 if claim.kind in ("association", "descriptive") else 2
    if design is StudyDesign.NON_RANDOMISED_TRIAL:
        return 2
    if fam == MENDELIAN:
        # Designed to test causes, but rests on untestable assumptions about the genetic instruments.
        return 3
    if fam == DIAGNOSTIC:
        # Accuracy claims are what it measures; claims that using the test improves outcomes are not.
        return 3 if claim.kind != "effect" or _ACCURACY_CLAIM.search(claim.text) else 2
    return 4  # RCT, systematic review, meta-analysis


def verdict(
    paper: Paper,
    design: DesignPrediction,
    evidence_level: int,
    score: float,
    signals: list[Signal],
    sample_size: int | None,
    integrity: IntegrityReport,
    citations: CitationMetrics | None,
    llm: list[LLMDomainJudgement],
    text_basis: str,
    claim: Claim,
    checks: list[Finding] | None = None,
    bias_domains: list[BiasDomain] | None = None,
) -> Verdict:
    strengths: list[str] = []
    concerns: list[str] = []
    notes: list[str] = []

    def make(level: int) -> Verdict:
        key, label, summary = VERDICTS[level]
        return Verdict(
            key=key, label=label, rank=level, summary=summary, strengths=strengths, concerns=concerns, notes=notes
        )

    if paper.retracted:
        concerns.append("The paper has been retracted by the journal.")
        return make(0)

    if is_protocol(paper):
        notes.append("Check the registry or later publications for the trial's results.")
        return make(-1)

    d = design.design
    fam = family(d)
    name, why_design = DESIGN_PLAIN[d]
    level = _start_level(d, fam, claim, evidence_level)

    design_line = f"This is {name} — {why_design}."
    if fam in (TRIAL, REVIEW) and level >= 3:
        strengths.append(design_line)
    elif level <= 1:
        concerns.append(design_line)
    else:
        notes.append(design_line)
    if design.source != "publication_type" and design.confidence < 0.6:
        notes.append(
            f"The study type was inferred from the text with low confidence ({design.confidence:.0%}); check it."
        )

    # --- Does the claim fit what the design can show? ----------------------
    cue = f"“{claim.cue}”" if claim.cue else ""
    if claim.kind == "effect" and fam == OBSERVATIONAL:
        level = min(level, 2)
        if claim.hedged:
            concerns.append(
                f"The conclusion talks about an effect ({cue}) although {name} can only show a link; "
                f"the cautious wording (“{claim.hedge_cue}”) is appropriate, but cause and effect is not shown."
            )
        else:
            level = min(level, 1)
            concerns.append(
                f"Overstated conclusion: it claims an effect ({cue}), but {name} can only show that things are "
                "linked, not that one causes the other."
            )
    elif claim.kind == "effect" and d is StudyDesign.PRECLINICAL:
        concerns.append(f"The claimed effect ({cue}) was shown in cells or animals, not in people.")
    elif claim.kind in ("effect", "association") and d is StudyDesign.CASE_REPORT:
        concerns.append("A conclusion about effects or links cannot be drawn from individual cases.")
    elif claim.kind == "association" and fam == OBSERVATIONAL:
        strengths.append(f"The conclusion is framed as a link ({cue}), which matches what {name} can show.")
    elif claim.kind == "effect" and fam == MENDELIAN:
        notes.append(
            f"A causal claim ({cue}) is what Mendelian randomisation is built to test; it holds only if the "
            "genetic variants act on the outcome solely through the exposure (no pleiotropy)."
        )
    elif claim.kind == "effect" and fam == DIAGNOSTIC and not _ACCURACY_CLAIM.search(claim.text):
        concerns.append(
            f"The conclusion talks about an effect ({cue}), but {name} shows how well a test detects a condition, "
            "not whether using it improves patients' outcomes."
        )
    elif claim.kind == "effect" and fam in (TRIAL, REVIEW) and level >= 3:
        strengths.append(f"An effect claim ({cue}) is the kind of conclusion this design is built to test.")
    if claim.kind != "effect" and claim.hedged and level <= 2:
        strengths.append(f"The authors word their conclusion cautiously (“{claim.hedge_cue}”), matching the evidence.")
    if claim.source == "none":
        notes.append("No conclusion could be found in the abstract, so claim fit was not checked.")

    # --- Hard checks: the paper's own numbers, and its registry record -------
    for chk in checks or []:
        {"strength": strengths, "concern": concerns, "note": notes}[chk.polarity].append(chk.text)
        level -= chk.downgrade

    # --- Risk of bias per Cochrane domain (checks validated against Cochrane reviewers) ---
    judged_signals: set[str] = set()
    likely_biased = 0
    for b in bias_domains or []:
        judged_signals.add(b.key)
        times = round(b.validated_accuracy * 10)
        how = f"this check agrees with Cochrane reviewers about {times} times in 10"
        if b.p_low >= 0.65:
            strengths.append(f"{b.label}: likely low risk of bias ({b.p_low:.0%}; {how}).")
        elif b.p_low <= 0.35:
            likely_biased += 1
            concerns.append(
                f"{b.label}: possible high or unclear risk of bias ({b.p_low:.0%} chance of low risk; {how})."
            )

    # --- Safeguards ---------------------------------------------------------
    present = [s for s in signals if s.present and s.weight > 0]
    missing_key = [s for s in signals if not s.present and s.weight >= KEY_WEIGHT and s.key not in judged_signals]
    warnings = [s for s in signals if s.present and s.weight < 0]
    if present:
        top = sorted(present, key=lambda s: -s.weight)[:5]
        strengths.append("Reports key safeguards: " + "; ".join(_lower_first(s.label) for s in top) + ".")
    abstract_only = text_basis == "abstract_only"
    if score < 35:
        # Abstracts rarely describe safeguards, so absence there is weaker evidence of absence.
        level -= 1 if abstract_only else 2
        concerns.append(
            f"Few of the expected quality safeguards are {'mentioned in the abstract' if abstract_only else 'reported'} "
            f"({score:.0f}/100)."
        )
    elif score < 60:
        level -= 0 if abstract_only else 1
        concerns.append(
            f"Several expected quality safeguards are {'not mentioned in the abstract' if abstract_only else 'missing or not reported'} "
            f"({score:.0f}/100)."
        )
    if likely_biased >= 2 and score >= 60:
        level -= 1  # the validated domain checks see problems the safeguard score missed
    if missing_key:
        concerns.append(
            ("Not mentioned in the abstract: " if abstract_only else "Not reported: ")
            + "; ".join(_lower_first(s.label) for s in missing_key)
            + "."
        )
    for w in warnings:
        concerns.append(f"{w.label}.")

    high = [j for j in llm if j.judgement == "high"]
    if len(high) >= 2:
        level -= 1
        concerns.append(
            "The local AI review rated these areas at high risk of bias: " + "; ".join(j.domain for j in high) + "."
        )

    # --- Precision ----------------------------------------------------------
    threshold = small_sample_threshold(fam)
    if sample_size is not None and threshold and sample_size < threshold:
        level -= 1
        concerns.append(f"Small study (about {sample_size} people), so the results are imprecise and may not hold up.")
    elif sample_size is not None and threshold and sample_size >= 1000:
        strengths.append(f"Large study (about {sample_size:,} people).")
    elif sample_size is None and fam in (TRIAL, OBSERVATIONAL):
        notes.append("The number of participants could not be found in the abstract.")

    if fam == OBSERVATIONAL and claim.kind != "effect" and score >= 75 and sample_size and sample_size >= 10_000:
        level += 1
        strengths.append("Very large and well-controlled, which makes a chance or confounded finding less likely.")

    # --- Reported numbers ---------------------------------------------------
    checked = integrity.statcheck
    gross = [r for r in checked if r.gross_error]
    incons = [r for r in checked if not r.consistent]
    if gross:
        level -= 1
        concerns.append(
            f"{len(gross)} reported result(s) don't add up: the p-value does not match the test statistic, "
            "and the error changes whether the result counts as significant."
        )
    elif len(incons) >= 2:
        level -= 1
        concerns.append(f"{len(incons)} reported p-values don't match their test statistics.")
    elif checked:
        strengths.append(f"The {len(checked)} statistical result(s) we could recompute are internally consistent.")
    impossible = [g for g in integrity.grim if not g.consistent]
    if impossible:
        concerns.append(
            f"{len(impossible)} reported mean(s) look arithmetically impossible for the stated sample size "
            "(GRIM test) — worth checking, though valid if the data are not whole numbers."
        )
    if paper.has_expression_of_concern:
        level -= 1
        concerns.append("The journal has published an Expression of Concern about this paper.")

    # --- Context ------------------------------------------------------------
    if fam == REVIEW:
        notes.append("A review is only as good as the studies it includes — check its own assessment of them.")
    if text_basis == "abstract_only":
        notes.append("Only the abstract was available, so some safeguards may have been done but not mentioned there.")
    if citations and citations.relative_citation_ratio is not None:
        notes.append(
            f"Cited {citations.citation_count} times ({citations.relative_citation_ratio:.1f}× the field average). "
            "Citations show attention, not correctness, so they don't affect the verdict."
        )

    if len(gross) >= 3:
        concerns.append("Several serious statistical errors.")
        return make(0)
    return make(max(1, min(4, level)))
