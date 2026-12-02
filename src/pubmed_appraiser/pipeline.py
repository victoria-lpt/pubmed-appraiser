"""End-to-end appraisal of PubMed papers."""

from __future__ import annotations

import re

from .checks.grim import run_grim
from .checks.results_vs_claim import check_results
from .checks.signals import detect_signals, extract_sample_size, extract_study_count, family
from .checks.statcheck import run_statcheck
from .claims import find_claim
from .llm import get_provider
from .llm.appraise import appraise_with_llm
from .llm.base import LLMProvider
from .ml.bias_model import predict as predict_bias
from .ml.calibrate import predict_low_risk
from .ml.design import EVIDENCE_LEVEL, classify
from .models import Appraisal, CitationMetrics, IntegrityReport, Paper, ResultsCheck, StudyDesign
from .pubmed import NCBIClient
from .registry import run_registry_checks
from .scoring import quality_score, verdict


def appraise_paper(
    paper: Paper,
    citations: CitationMetrics | None = None,
    llm: LLMProvider | None = None,
    registry: bool = True,
    sources: bool = True,
) -> Appraisal:
    warnings: list[str] = []
    design = classify(paper)
    level = EVIDENCE_LEVEL[design.design]
    text = paper.text
    text_basis = "full_text" if paper.full_text else "abstract_only"

    signals = detect_signals(text, design.design, abstract_only=text_basis == "abstract_only")
    score = quality_score(signals)

    sample_size = extract_sample_size(paper.abstract)
    if family(design.design) == "review":
        studies = extract_study_count(paper.abstract)
        if studies:
            warnings.append(f"Review includes about {studies} studies.")
        sample_size = None  # pooled participant counts are not comparable to a single study's n

    integrity = IntegrityReport(statcheck=run_statcheck(text), grim=run_grim(text))
    for r in integrity.statcheck:
        if r.gross_error:
            integrity.flags.append(
                f"Gross p-value inconsistency: '{r.statement}' (recomputed p = {r.recomputed_p:.4g})"
            )
        elif not r.consistent:
            integrity.flags.append(f"p-value inconsistency: '{r.statement}' (recomputed p = {r.recomputed_p:.4g})")
    for g in integrity.grim:
        if not g.consistent:
            integrity.flags.append(
                f"GRIM: mean {g.mean} is impossible for n = {g.n} if the data are integers — needs a human look: '{g.statement}'"
            )
    if paper.retracted:
        integrity.flags.insert(0, "RETRACTED publication")
    if not paper.abstract:
        warnings.append("No abstract in PubMed; appraisal is based on the title only and is unreliable.")

    llm = llm or get_provider()
    judgements = []
    if llm.available():
        judgements, llm_warnings = appraise_with_llm(paper, design.design, llm)
        warnings += llm_warnings

    claim = find_claim(paper.abstract)

    # Hard checks: does the paper's main result back the conclusion, and does it match its registration?
    # Registry numbers in a trial's full text are usually its own; in other papers they are cited trials.
    if paper.full_text and family(design.design) == "trial":
        for nct in re.findall(r"\bNCT\d{8}\b", paper.full_text):
            if nct not in paper.trial_ids:
                paper.trial_ids.append(nct)
    narrative = design.design is StudyDesign.NARRATIVE_REVIEW
    # A narrative review has no results of its own to check; its claims are checked against what it cites.
    results_check = ResultsCheck() if narrative else check_results(paper, claim)
    registry_checks = (
        run_registry_checks(paper, results_check.stated_primary_outcome, sample_size, signals) if registry else []
    )
    for rc in registry_checks:
        if rc.error:
            warnings.append(f"{rc.trial_id}: {rc.error}")
    bias_domains = predict_bias(paper.text, design.design) or []
    hard = results_check.findings + [f for rc in registry_checks for f in rc.findings]
    v = verdict(
        paper,
        design,
        level,
        score,
        signals,
        sample_size,
        integrity,
        citations,
        judgements,
        text_basis,
        claim,
        hard,
        bias_domains,
    )
    review_evidence = None
    if narrative and sources and v.key not in ("unreliable", "no_results"):
        from .checks.review_evidence import analyse_review, review_verdict

        review_evidence = analyse_review(paper, claim)
        if review_evidence is not None:
            v = review_verdict(review_evidence, v)
        else:
            v.notes.append("The review's reference list wasn't available, so its sources couldn't be checked.")
    appraisal = Appraisal(
        paper=paper,
        design=design,
        evidence_level=level,
        sample_size=sample_size,
        signals=signals,
        integrity=integrity,
        citations=citations,
        llm_judgements=judgements,
        quality_score=score,
        claim=claim,
        verdict=v,
        results_check=results_check,
        registry_checks=registry_checks,
        review_evidence=review_evidence,
        bias_domains=bias_domains,
        text_basis=text_basis,
        warnings=warnings,
    )
    appraisal.calibrated_low_risk = predict_low_risk(appraisal)
    from .ml.verdict_eval import predict_risk

    risk = predict_risk(appraisal)
    if risk is not None:
        appraisal.calibrated_low_risk, auc = risk
        appraisal.verdict.notes.append(
            f"Estimated chance that Cochrane reviewers would rate this trial at low risk of bias overall: "
            f"{risk[0]:.0%} (a model of all the checks above; it ranks trials correctly about "
            f"{round(auc * 100)}% of the time, so treat it as a rough guide)."
        )
    return appraisal


def appraise_pmids(pmids: list[str], full_text: bool = True, llm: LLMProvider | None = None) -> list[Appraisal]:
    with NCBIClient() as ncbi:
        papers = ncbi.fetch(pmids, with_full_text=full_text)
        cites = ncbi.citation_metrics([p.pmid for p in papers]) if papers else {}
    return [appraise_paper(p, cites.get(p.pmid), llm) for p in papers]


def search_and_appraise(
    query: str, limit: int = 10, full_text: bool = True, llm: LLMProvider | None = None
) -> list[Appraisal]:
    with NCBIClient() as ncbi:
        pmids = ncbi.search(query, retmax=limit)
    return appraise_pmids(pmids, full_text=full_text, llm=llm) if pmids else []


def appraise_references(
    text: str, full_text: bool = True, llm: LLMProvider | None = None, max_refs: int = 50
) -> tuple[list[Appraisal], list[str]]:
    """Appraise pasted PubMed/PMC/DOI links or IDs. Returns (appraisals, problems for the user)."""
    from .refs import parse_references, resolve

    refs, not_understood = parse_references(text)
    problems = [f"Not a PubMed/PMC/DOI link or ID: {t}" for t in not_understood]
    if len(refs) > max_refs:
        problems.append(f"Only the first {max_refs} references were checked.")
        refs = refs[:max_refs]
    if not refs:
        return [], problems
    with NCBIClient() as ncbi:
        pmids, missing = resolve(refs, ncbi)
    problems += [f"Not found in PubMed: {m}" for m in missing]
    appraisals = appraise_pmids(pmids, full_text=full_text, llm=llm) if pmids else []
    found = {a.paper.pmid for a in appraisals}
    problems += [f"PubMed returned no record for PMID {p}" for p in pmids if p not in found]
    return appraisals, problems
