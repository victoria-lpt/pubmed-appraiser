"""Rule-based detection of methodological quality signals.

Each signal is a transparent regex with a quoted snippet as evidence, so a
reader can see exactly why a paper scored the way it did. Which signals count
depends on the study design family (a trial is not judged on confounder
adjustment; a systematic review is not judged on blinding).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..models import Signal, StudyDesign

TRIAL = "trial"
REVIEW = "review"
OBSERVATIONAL = "observational"
MENDELIAN = "mendelian"
DIAGNOSTIC = "diagnostic"
OTHER = "other"

FAMILY = {
    StudyDesign.RCT: TRIAL,
    StudyDesign.NON_RANDOMISED_TRIAL: TRIAL,
    StudyDesign.META_ANALYSIS: REVIEW,
    StudyDesign.SYSTEMATIC_REVIEW: REVIEW,
    StudyDesign.COHORT: OBSERVATIONAL,
    StudyDesign.CASE_CONTROL: OBSERVATIONAL,
    StudyDesign.CROSS_SECTIONAL: OBSERVATIONAL,
    StudyDesign.MENDELIAN_RANDOMISATION: MENDELIAN,
    StudyDesign.DIAGNOSTIC_ACCURACY: DIAGNOSTIC,
}


def family(design: StudyDesign) -> str:
    return FAMILY.get(design, OTHER)


@dataclass(frozen=True)
class SignalSpec:
    key: str
    label: str
    pattern: re.Pattern
    weights: dict[str, float]  # family -> weight; missing family = not applicable
    veto: re.Pattern | None = None  # if found in the matched sentence, the mention is negative


def _p(rx: str) -> re.Pattern:
    return re.compile(rx, re.IGNORECASE)


ALL = (TRIAL, REVIEW, OBSERVATIONAL, MENDELIAN, DIAGNOSTIC, OTHER)

SPECS: list[SignalSpec] = [
    # --- design & conduct -------------------------------------------------
    SignalSpec(
        "randomisation",
        "Random allocation described",
        _p(r"\brandomi[sz](?:ed|ation)\b|\brandomly (?:assigned|allocated)\b"),
        {TRIAL: 10},
    ),
    SignalSpec(
        "sequence_generation",
        "Method of random sequence generation stated",
        _p(r"computer[- ]generated|random (?:number|sequence)|block randomi[sz]|stratified randomi[sz]|permuted block"),
        {TRIAL: 8},
    ),
    SignalSpec(
        "allocation_concealment",
        "Allocation concealment",
        _p(
            r"allocation conceal|sealed,? opaque|opaque,? sealed|sealed envelopes?|central(?:ised|ized)? randomi"
            r"|web-based randomi|interactive (?:voice|web) response|concealed allocation"
        ),
        {TRIAL: 10},
    ),
    SignalSpec(
        "blinding",
        "Blinding / masking",
        _p(
            r"double[- ]blind|triple[- ]blind|single[- ]blind|blinded (?:outcome )?assess|assessor[- ]blind|\bmasked\b|placebo[- ]controlled"
        ),
        {TRIAL: 10},
        veto=_p(r"open[- ]label|not blinded|unblinded|no blinding|without blinding"),
    ),
    SignalSpec(
        "itt",
        "Intention-to-treat analysis",
        _p(r"intention[- ]to[- ]treat|\bITT\b"),
        {TRIAL: 8},
    ),
    SignalSpec(
        "attrition",
        "Loss to follow-up / dropouts reported",
        _p(
            r"lost to follow[- ]up|loss to follow[- ]up|drop[- ]?outs?|withdr[ae]w|attrition|completed the (?:study|trial)"
        ),
        {TRIAL: 5, OBSERVATIONAL: 5},
    ),
    SignalSpec(
        "registration",
        "Prospective registration / protocol",
        _p(
            r"NCT\d{8}|ISRCTN\d+|ACTRN\d+|EudraCT|ChiCTR|DRKS\d+|CRD4\d{7,}|PROSPERO|UMIN\d+"
            r"|clinicaltrials\.gov|trial registration|registered (?:at|with|in|on)|protocol (?:was )?(?:published|registered)"
        ),
        {TRIAL: 10, REVIEW: 10, OBSERVATIONAL: 3},
        veto=_p(r"not (?:prospectively )?registered|was not registered|no (?:protocol|registration)"),
    ),
    SignalSpec(
        "power_calculation",
        "Sample size / power calculation",
        _p(
            r"sample size (?:was )?(?:calculat|estimat|determin|justif)|power (?:analysis|calculation)|\b(?:80|90)\s?% power|powered to detect"
        ),
        {TRIAL: 8, OBSERVATIONAL: 4, DIAGNOSTIC: 4},
    ),
    SignalSpec(
        "confounding",
        "Confounders adjusted for",
        _p(
            r"adjust(?:ed|ing) for|multivariable|multivariate|propensity[- ]score|confounders? (?:were |was )?(?:adjusted|controlled|accounted)|inverse probability weight|instrumental variable"
        ),
        {OBSERVATIONAL: 12, TRIAL: 2},
    ),
    SignalSpec(
        "prospective",
        "Prospective data collection",
        _p(
            r"\b(?:this|a|our|the present) prospective|prospectively (?:collected|enrolled|recruited|followed|registered)|prospective (?:cohort|study|design) (?:of|was|in|including|enrolled)"
        ),
        {OBSERVATIONAL: 5, DIAGNOSTIC: 4},
    ),
    SignalSpec(
        "validated_measures",
        "Validated outcome measures",
        _p(r"validated (?:questionnaire|instrument|scale|measure|tool)|previously validated|gold standard"),
        {OBSERVATIONAL: 4, TRIAL: 2},
    ),
    # --- Mendelian randomisation (after STROBE-MR) ------------------------------
    SignalSpec(
        "instrument_strength",
        "Strength of the genetic instruments checked (F-statistic)",
        _p(r"F[- ]statistics?|\bstrong instruments?|weak[- ]instrument"),
        {MENDELIAN: 8},
    ),
    SignalSpec(
        "pleiotropy",
        "Robust methods for pleiotropy (MR-Egger, weighted median, MR-PRESSO)",
        _p(r"pleiotrop|MR[- ]Egger|MR[- ]PRESSO|weighted median|weighted mode"),
        {MENDELIAN: 12},
    ),
    SignalSpec(
        "reverse_direction",
        "Reverse direction tested (Steiger / bidirectional MR)",
        _p(r"Steiger|bidirectional|reverse (?:direction|causation|MR)"),
        {MENDELIAN: 5},
    ),
    SignalSpec(
        "population_structure",
        "Ancestry / sample overlap addressed",
        _p(r"(?:European|East Asian|African) ancestry|sample overlap|population stratification|same ancestry"),
        {MENDELIAN: 4},
    ),
    # --- diagnostic accuracy (after QUADAS-2) ---------------------------------
    SignalSpec(
        "reference_standard",
        "Compared against a reference standard",
        _p(
            r"reference (?:standard|test|method)|gold standard|criterion standard|"
            r"(?:compared|validated) (?:with|to|against) (?:[\w-]+ ){0,3}(?:CSF|PET|biops|histolog|patholog|autops|"
            r"angiograph|culture|PCR|MRI|CT\b|colonoscop|endoscop|polysomnograph)|"
            r"(?:biopsy|histolog\w*|patholog\w*|autopsy|PCR|culture|PET)[- ](?:confirmed|proven|verified)|"
            r"confirmed by (?:biopsy|histolog|patholog|PET|culture|PCR|autopsy)"
        ),
        {DIAGNOSTIC: 12},
    ),
    SignalSpec(
        "blinded_reading",
        "Test and reference read without knowing each other's result",
        _p(
            r"blind(?:ed)? to (?:the )?(?:[\w-]+ ){0,2}(?:reference|index|results?|clinical|diagnos|test)|"
            r"without knowledge of|"
            r"masked to (?:the )?(?:reference|index|results?|clinical)|independently of the reference"
        ),
        {DIAGNOSTIC: 10},
    ),
    SignalSpec(
        "consecutive_enrolment",
        "Consecutive or random patient enrolment",
        _p(
            r"consecutive(?:ly)? (?:patients|enrolled|recruited|included|adults|children)|consecutive series|random sample of patients"
        ),
        {DIAGNOSTIC: 8},
        veto=_p(r"case[- ]control|healthy (?:controls|volunteers)"),
    ),
    SignalSpec(
        "prespecified_threshold",
        "Test threshold set in advance",
        _p(
            r"pre-?specified (?:cut-?off|threshold)|predefined (?:cut-?off|threshold)|pre-?defined (?:cut-?off|threshold)"
        ),
        {DIAGNOSTIC: 5},
    ),
    # --- systematic reviews / meta-analyses -------------------------------
    SignalSpec(
        "systematic_search",
        "Systematic multi-database search",
        _p(
            r"(?:searched|search(?:es)? (?:of|in)|databases?)[^.]{0,80}(?:MEDLINE|PubMed|Embase|Cochrane|Web of Science|Scopus|CINAHL|PsycINFO)"
        ),
        {REVIEW: 12},
    ),
    SignalSpec(
        "duplicate_review",
        "Independent duplicate screening / extraction",
        _p(
            r"two (?:independent )?(?:reviewers|authors|investigators)|independently (?:screened|extracted|assessed|reviewed)|in duplicate"
        ),
        {REVIEW: 10},
    ),
    SignalSpec(
        "rob_assessed",
        "Risk of bias of included studies assessed",
        _p(
            r"risk of bias|RoB ?2|ROBINS|Newcastle[- ]Ottawa|\bGRADE\b|quality assessment|methodological quality|AMSTAR|QUADAS"
        ),
        {REVIEW: 12},
    ),
    SignalSpec(
        "heterogeneity",
        "Heterogeneity assessed",
        _p(r"heterogeneity|\bI\^?2\b|\bI²|tau[\^²2]"),
        {REVIEW: 6},
    ),
    SignalSpec(
        "publication_bias",
        "Publication bias assessed",
        _p(r"publication bias|funnel plot|Egger'?s? test|small[- ]study effects?|trim[- ]and[- ]fill"),
        {REVIEW: 6},
    ),
    # --- reporting & transparency (all designs) ---------------------------
    SignalSpec(
        "reporting_guideline",
        "Follows a reporting guideline",
        _p(r"\b(?:CONSORT|PRISMA|STROBE|STARD|ARRIVE|SPIRIT|MOOSE|TRIPOD|SQUIRE|COREQ|CHEERS)\b|CARE guidelines?"),
        {a: 5 for a in ALL},
    ),
    SignalSpec(
        "sensitivity_analysis",
        "Sensitivity analyses",
        _p(r"sensitivity analys[ie]s"),
        {TRIAL: 3, REVIEW: 5, OBSERVATIONAL: 5, MENDELIAN: 6},
    ),
    SignalSpec(
        "confidence_intervals",
        "Effect sizes with confidence intervals",
        _p(r"\b9[05]\s?%\s?(?:CI|confidence interval|credible interval)|\bCI\s?[:=]?\s?[-−]?\d"),
        {TRIAL: 4, REVIEW: 4, OBSERVATIONAL: 4, MENDELIAN: 4, DIAGNOSTIC: 6},
    ),
    SignalSpec(
        "coi",
        "Conflicts of interest declared",
        _p(r"conflicts? of interest|competing interests?|disclosures?\b"),
        {a: 3 for a in ALL},
    ),
    SignalSpec(
        "funding",
        "Funding source stated",
        _p(r"funded by|funding|grant (?:no|number)|supported by (?:a |the )?(?:grant|national|foundation)"),
        {a: 2 for a in ALL},
    ),
    SignalSpec(
        "data_availability",
        "Data / code availability",
        _p(
            r"data availability|data (?:are|is|will be) (?:publicly )?available|available (?:up)?on (?:reasonable )?request|deposited in|github\.com|osf\.io|zenodo|dryad"
        ),
        {a: 4 for a in ALL},
        veto=_p(
            r"no (?:new )?data (?:were|was) (?:created|generated|analy)|not applicable|not (?:publicly )?available"
        ),
    ),
    SignalSpec(
        "limitations",
        "Limitations discussed",
        _p(r"\blimitations?\b"),
        {a: 3 for a in ALL},
    ),
    # --- warning signs (negative weights) ---------------------------------
    SignalSpec(
        "spin_language",
        "Spin: 'trend towards' / 'marginally significant' wording",
        _p(
            r"trend(?:ed)? (?:towards?|to) (?:statistical )?significance|approach(?:ed|ing) (?:statistical )?significance|marginally significant|borderline significan|nearly significant"
        ),
        {a: -6 for a in ALL},
    ),
    SignalSpec(
        "pilot",
        "Pilot / feasibility study (not powered for effects)",
        _p(r"\bpilot (?:study|trial|randomi)|feasibility (?:study|trial)"),
        {TRIAL: -6, OBSERVATIONAL: -4},
    ),
    SignalSpec(
        "retrospective",
        "Retrospective design",
        _p(r"\bretrospective(?:ly)?\b"),
        {OBSERVATIONAL: -3},
    ),
    SignalSpec(
        "single_centre",
        "Single-centre study",
        _p(r"single[- ]cent(?:er|re)|single[- ]institution|one (?:hospital|centre|center)"),
        {TRIAL: -3, OBSERVATIONAL: -2},
    ),
    SignalSpec(
        "post_hoc",
        "Post-hoc / exploratory subgroup claims",
        _p(r"post[- ]hoc|exploratory subgroup"),
        {TRIAL: -2, OBSERVATIONAL: -2},
    ),
]


def _snippet(text: str, m: re.Match, width: int = 110) -> str:
    start = max(0, m.start() - width // 2)
    end = min(len(text), m.end() + width // 2)
    s = " ".join(text[start:end].split())
    return ("…" if start > 0 else "") + s + ("…" if end < len(text) else "")


# Statements that live in the back matter of a paper, never in an abstract.
NOT_IN_ABSTRACTS = {"coi", "funding", "data_availability", "limitations"}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _sentence(text: str, m: re.Match) -> str:
    start = max((x.end() for x in _SENTENCE_END.finditer(text, 0, m.start())), default=0)
    nxt = _SENTENCE_END.search(text, m.end())
    return text[start : nxt.start() if nxt else len(text)]


def _find(spec: SignalSpec, text: str) -> re.Match | None:
    """First mention of the signal whose sentence is not vetoed (e.g. 'not blinded')."""
    for m in spec.pattern.finditer(text):
        if spec.veto is None or not spec.veto.search(_sentence(text, m)):
            return m
    return None


def detect_signals(text: str, design: StudyDesign, abstract_only: bool = False) -> list[Signal]:
    """Signals applicable to this design. With abstract-only text, back-matter signals are not assessed."""
    fam = family(design)
    out = []
    for spec in SPECS:
        if fam not in spec.weights:
            continue
        if abstract_only and spec.key in NOT_IN_ABSTRACTS:
            continue
        m = _find(spec, text)
        out.append(
            Signal(
                key=spec.key,
                label=spec.label,
                present=m is not None,
                weight=spec.weights[fam],
                evidence=_snippet(text, m) if m else None,
            )
        )
    return out


# --- sample size ------------------------------------------------------------

_PEOPLE = (
    r"patients|participants|subjects|individuals|people|persons|women|men|adults|children|adolescents"
    r"|infants|volunteers|respondents|cases|controls|residents|students|employees|veterans|pregnancies|births"
)
_N_PATTERNS = [
    re.compile(rf"\b(\d{{1,3}}(?:[,\s]\d{{3}})+|\d+)\s+(?:\w+\s+){{0,3}}?(?:{_PEOPLE})\b", re.IGNORECASE),
    re.compile(r"\b[nN]\s*=\s*(\d{1,3}(?:,\d{3})+|\d+)\b"),
    re.compile(
        r"\b(?:enrolled|randomi[sz]ed|included|recruited|analy[sz]ed)\s+(?:a total of\s+)?(\d{1,3}(?:,\d{3})+|\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\btotal of (\d{1,3}(?:,\d{3})+|\d+)\b", re.IGNORECASE),
]
_STUDIES = re.compile(r"\b(\d{1,4})\s+(?:\w+\s+){0,2}?(?:studies|trials|RCTs|articles|cohorts)\b", re.IGNORECASE)


# People counted before the study took them in ("12,450 screened", "assessed for eligibility") are not its n.
_SCREENED = re.compile(
    r"\bscreen(?:ed|ing)\b|\bassessed for eligibility\b|\bapproached\b|\binvited\b|\bcontacted\b", re.I
)
_ENROLLED = re.compile(r"\brandomi[sz]|\benrol|\ballocated\b", re.I)


def _clause(text: str, start: int, end: int) -> str:
    """The clause around a match: up to the nearest '.', ';', ', ' or ' and ' on each side (commas inside numbers don't count)."""
    seps = (". ", "; ", ", ", " and ", " of whom ", "(", ")")
    left = max((i + len(sep) for sep in seps if (i := text.rfind(sep, 0, start)) != -1), default=0)
    right = min((i for sep in seps if (i := text.find(sep, end)) != -1), default=len(text))
    return text[left:right]


def extract_sample_size(abstract: str) -> int | None:
    """The study's participant count: the largest enrolled/randomised count if one is stated, else the largest count.

    Screening counts are skipped: "Of 12,450 patients screened, 312 were randomised" gives 312.
    """
    counts: list[tuple[bool, int]] = []
    for pat in _N_PATTERNS:
        for m in pat.finditer(abstract):
            try:
                n = int(re.sub(r"[,\s]", "", m.group(1)))
            except ValueError:
                continue
            # Skip years and implausible values.
            if 1900 <= n <= 2100 and not m.group(0).lower().startswith(("n", "total")):
                continue
            if not 1 <= n < 50_000_000:
                continue
            clause = _clause(abstract, m.start(), m.end())
            if _SCREENED.search(clause):
                continue
            counts.append((bool(_ENROLLED.search(clause)), n))
    if not counts:
        return None
    enrolled = [n for is_enrolled, n in counts if is_enrolled]
    return max(enrolled or [n for _, n in counts])


def extract_study_count(abstract: str) -> int | None:
    counts = [int(m.group(1)) for m in _STUDIES.finditer(abstract)]
    return max(counts) if counts else None
