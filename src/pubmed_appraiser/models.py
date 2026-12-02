"""Data types shared across the pipeline."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class StudyDesign(StrEnum):
    META_ANALYSIS = "meta_analysis"
    SYSTEMATIC_REVIEW = "systematic_review"
    RCT = "rct"
    NON_RANDOMISED_TRIAL = "non_randomised_trial"
    COHORT = "cohort"
    CASE_CONTROL = "case_control"
    CROSS_SECTIONAL = "cross_sectional"
    CASE_REPORT = "case_report"
    NARRATIVE_REVIEW = "narrative_review"
    MENDELIAN_RANDOMISATION = "mendelian_randomisation"  # genetic variants as natural experiments
    DIAGNOSTIC_ACCURACY = "diagnostic_accuracy"  # how well a test detects a condition
    PRECLINICAL = "preclinical"  # animal / in vitro
    OTHER = "other"


class Reference(BaseModel):
    """One entry in a paper's reference list."""

    key: str  # the id the text uses to cite it, e.g. "B12"
    pmid: str | None = None
    label: str = ""  # e.g. "12."


class CitedSentence(BaseModel):
    """A sentence of the paper's body and the references it cites."""

    text: str
    keys: list[str]
    paragraph: int = 0  # sentences in the same paragraph usually discuss the same point


class Paper(BaseModel):
    pmid: str
    title: str = ""
    abstract: str = ""
    journal: str = ""
    year: int | None = None
    doi: str | None = None
    pmcid: str | None = None
    publication_types: list[str] = Field(default_factory=list)
    mesh_terms: list[str] = Field(default_factory=list)
    retracted: bool = False
    has_expression_of_concern: bool = False
    full_text: str | None = None  # PMC open-access body, when available
    trial_ids: list[str] = Field(default_factory=list)  # registry IDs, e.g. NCT01234567
    # What the paper cites. Kept out of the JSON output: they are inputs for the review check, not results.
    reference_pmids: list[str] = Field(default_factory=list, exclude=True)  # from PubMed's reference list
    references: list[Reference] = Field(default_factory=list, exclude=True)  # from the PMC full text
    cited_sentences: list[CitedSentence] = Field(default_factory=list, exclude=True)

    @property
    def text(self) -> str:
        """Best available text: full text if we have it, else title + abstract."""
        if self.full_text:
            return f"{self.title}\n\n{self.abstract}\n\n{self.full_text}"
        return f"{self.title}\n\n{self.abstract}"


class CitationMetrics(BaseModel):
    citation_count: int | None = None
    relative_citation_ratio: float | None = None  # NIH iCite RCR, 1.0 = field median
    nih_percentile: float | None = None
    is_clinical: bool | None = None


class DesignPrediction(BaseModel):
    design: StudyDesign
    confidence: float
    source: str  # "publication_type" | "classifier" | "rules"
    probabilities: dict[str, float] = Field(default_factory=dict)


class Signal(BaseModel):
    """One methodological quality indicator found (or not) in the text."""

    key: str
    label: str
    present: bool
    weight: float  # contribution to the quality score when present (negative = bad sign)
    evidence: str | None = None  # quoted snippet from the paper


class StatCheckResult(BaseModel):
    statement: str
    test: str
    reported_p: str
    recomputed_p: float
    consistent: bool
    gross_error: bool  # changes significance at alpha = .05


class GrimResult(BaseModel):
    statement: str
    mean: float
    n: int
    consistent: bool


class IntegrityReport(BaseModel):
    statcheck: list[StatCheckResult] = Field(default_factory=list)
    grim: list[GrimResult] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class LLMDomainJudgement(BaseModel):
    domain: str
    judgement: str  # "low" | "some_concerns" | "high" | "unclear"
    rationale: str
    quote: str | None = None
    quote_verified: bool = False


class Finding(BaseModel):
    """One checkable fact that bears on the verdict."""

    text: str
    polarity: str  # "strength" | "concern" | "note"
    downgrade: int = 0  # how many verdict levels this concern costs
    source: str = ""  # where the fact comes from, e.g. "ClinicalTrials.gov NCT01234567"


class EffectEstimate(BaseModel):
    measure: str | None  # e.g. "HR", "odds ratio", "mean difference"
    kind: str  # "ratio" (no effect = 1) | "difference" (no effect = 0) | "unknown"
    estimate: float
    ci_low: float
    ci_high: float
    significant: bool | None  # 95% CI excludes the no-effect value
    text: str  # the matched snippet
    sentence: str
    location: str  # "abstract" | "full_text"
    mentions_primary: bool = False
    position: int = 0


class ResultsCheck(BaseModel):
    """Do the paper's own numbers back its conclusion?"""

    primary: EffectEstimate | None = None
    primary_reason: str | None = None  # why this estimate was taken as the main result
    stated_primary_outcome: str | None = None
    n_estimates: int = 0
    n_significant: int = 0
    findings: list[Finding] = Field(default_factory=list)


class RegistryRecord(BaseModel):
    trial_id: str
    url: str
    title: str = ""
    study_type: str | None = None  # INTERVENTIONAL | OBSERVATIONAL
    allocation: str | None = None  # RANDOMIZED | NON_RANDOMIZED | NA
    masking: str | None = None  # NONE | SINGLE | DOUBLE | TRIPLE | QUADRUPLE
    enrollment: int | None = None
    enrollment_type: str | None = None  # ACTUAL | ESTIMATED
    start_date: str | None = None
    first_submitted: str | None = None
    primary_completion: str | None = None
    status: str | None = None
    why_stopped: str | None = None
    has_results: bool | None = None
    primary_outcomes: list[str] = Field(default_factory=list)
    secondary_outcomes: list[str] = Field(default_factory=list)


class RegistryCheck(BaseModel):
    """What the authors registered before the study, compared with what they published."""

    record: RegistryRecord | None = None
    trial_id: str
    error: str | None = None
    findings: list[Finding] = Field(default_factory=list)


class BiasDomain(BaseModel):
    """Risk of bias in one Cochrane domain, from a check validated against Cochrane reviewers."""

    key: str
    label: str
    p_low: float  # probability the domain is at low risk of bias
    method: str  # "model" | "rules"
    validated_accuracy: float  # balanced accuracy against Cochrane reviewers (cross-validated)


class Claim(BaseModel):
    """The authors' conclusion and what kind of claim it makes."""

    text: str
    kind: str  # "effect" | "no_effect" | "association" | "descriptive"
    cue: str | None = None  # the phrase that decided `kind`
    hedged: bool = False  # cautious wording ("may", "suggests", "further research")
    hedge_cue: str | None = None
    source: str = "none"  # "labelled section" | "last sentences" | "none"


class Verdict(BaseModel):
    """Is there enough evidence in this study to back the authors' conclusion?"""

    key: str  # "supported" | "mostly_supported" | "weakly_supported" | "not_supported" | "unreliable" | "no_results"
    label: str  # e.g. "Mostly supported"
    rank: int  # 4 = supported … 1 = not supported, 0 = unreliable, -1 = no results yet (for sorting)
    summary: str  # one plain-language sentence
    strengths: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CitedStudy(BaseModel):
    """A paper cited by a review, with the study type our classifier gives it."""

    pmid: str
    title: str = ""
    year: int | None = None
    design: StudyDesign
    group: str  # display group, e.g. "Randomised trials"
    pooled: str | None = None  # meta-analyses: "trials" | "observational" | None (unclear)
    retracted: bool = False


class ClaimSupport(BaseModel):
    """One claim from the review's conclusion and the cited evidence behind it."""

    claim: str
    hedged: bool = False
    strength: str  # "strong" | "moderate" | "weak" | "lab" | "none"
    summary: str  # e.g. "rests on 1 meta-analysis of trials and 2 trials"
    pmids: list[str] = Field(default_factory=list)
    sentences: list[str] = Field(default_factory=list)  # the review's own sentences making this point


class ReviewEvidence(BaseModel):
    """What a narrative review's conclusions stand on: the studies it cites."""

    source: str  # "full_text" (citations linked to sentences) | "reference_list" (list only)
    n_references: int
    n_in_pubmed: int
    groups: dict[str, int] = Field(default_factory=dict)  # display group -> count
    median_year: int | None = None
    newest_year: int | None = None
    retracted: list[CitedStudy] = Field(default_factory=list)
    claims: list[ClaimSupport] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)


class Appraisal(BaseModel):
    paper: Paper
    design: DesignPrediction
    evidence_level: int  # 1 (strongest) .. 5 (weakest), CEBM-style hierarchy
    sample_size: int | None = None
    claim: Claim
    verdict: Verdict
    results_check: ResultsCheck = Field(default_factory=ResultsCheck)
    registry_checks: list[RegistryCheck] = Field(default_factory=list)
    review_evidence: ReviewEvidence | None = None
    bias_domains: list[BiasDomain] = Field(default_factory=list)
    signals: list[Signal]
    integrity: IntegrityReport
    citations: CitationMetrics | None = None
    llm_judgements: list[LLMDomainJudgement] = Field(default_factory=list)
    quality_score: float  # 0-100, how many methodological safeguards are reported
    calibrated_low_risk: float | None = None  # P(low risk of bias), only after `calibrate`
    text_basis: str  # "full_text" | "abstract_only"
    warnings: list[str] = Field(default_factory=list)
