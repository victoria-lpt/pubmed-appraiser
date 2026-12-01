import pytest

from pubmed_appraiser.checks.effects import extract_effects
from pubmed_appraiser.checks.results_vs_claim import check_results
from pubmed_appraiser.claims import find_claim
from pubmed_appraiser.models import Paper, Signal
from pubmed_appraiser.registry import check_registry, outcome_overlap, parse_record


@pytest.mark.parametrize(
    ("text", "est", "lo", "hi", "sig"),
    [
        ("HR 0.75 (95% CI 0.60-0.94)", 0.75, 0.60, 0.94, True),
        ("hazard ratio, 1.01; 95% confidence interval [CI], 0.92 to 1.11; P=0.79", 1.01, 0.92, 1.11, False),
        ("OR = 1.21, 95% CI: 0.98–1.49", 1.21, 0.98, 1.49, False),
        ("mean difference −2.1 (95% CI −3.4 to −0.8)", -2.1, -3.4, -0.8, True),
        ("β = -0.41, 95% CI: -0.50, -0.32", -0.41, -0.50, -0.32, True),
        ("RR (95% CI): 0.80 (0.70-0.91)", 0.80, 0.70, 0.91, True),
    ],
)
def test_effect_extraction(text, est, lo, hi, sig):
    (e,) = extract_effects(text, "abstract")
    assert (e.estimate, e.ci_low, e.ci_high, e.significant) == (est, lo, hi, sig)


def test_unknown_measure_is_not_judged():
    (e,) = extract_effects("0.85 (95% CI, 0.73 to 0.99)", "abstract")
    assert e.significant is None


def _paper(results: str, conclusion: str) -> Paper:
    return Paper(pmid="1", title="T", abstract=f"RESULTS: {results}\nCONCLUSIONS: {conclusion}")


def test_spin_detected_when_conclusion_claims_benefit_but_primary_is_null():
    p = _paper("The primary outcome did not differ (HR 0.91, 95% CI 0.78 to 1.06).", "Drug X reduces mortality.")
    rc = check_results(p, find_claim(p.abstract))
    (f,) = [f for f in rc.findings if f.polarity == "concern"]
    assert "goes beyond the data" in f.text and f.downgrade == 2


def test_supported_claim_and_no_effect_contradiction():
    p = _paper("Primary outcome: HR 0.75 (95% CI 0.60 to 0.94).", "Drug X reduces mortality.")
    assert check_results(p, find_claim(p.abstract)).findings[0].polarity == "strength"
    p = _paper("Primary outcome: HR 0.75 (95% CI 0.60 to 0.94).", "Drug X did not reduce mortality.")
    assert "disagree" in check_results(p, find_claim(p.abstract)).findings[0].text


def test_mixed_conclusion_uses_main_clause():
    c = find_claim("CONCLUSIONS: Aspirin did not prolong survival but led to more bleeding.")
    assert c.kind == "no_effect"


RECORD = {
    "protocolSection": {
        "identificationModule": {"briefTitle": "Trial"},
        "statusModule": {
            "overallStatus": "COMPLETED",
            "startDateStruct": {"date": "2012-01"},
            "studyFirstSubmitDate": "2014-06-01",
            "primaryCompletionDateStruct": {"date": "2016-01"},
        },
        "designModule": {
            "studyType": "INTERVENTIONAL",
            "designInfo": {"allocation": "RANDOMIZED", "maskingInfo": {"masking": "NONE"}},
            "enrollmentInfo": {"count": 500, "type": "ACTUAL"},
        },
        "outcomesModule": {
            "primaryOutcomes": [{"measure": "All-cause mortality at 12 months"}],
            "secondaryOutcomes": [{"measure": "Pain intensity on a visual analogue scale at 6 weeks"}],
        },
    },
    "hasResults": False,
}


def test_registry_red_flags():
    rec = parse_record("NCT00000001", RECORD)
    paper = Paper(pmid="1", title="A double-blind trial", abstract="Primary outcome was pain intensity.")
    signals = [Signal(key="blinding", label="Blinding", present=True, weight=10)]
    texts = " | ".join(f.text for f in check_registry(paper, rec, "pain intensity at 6 weeks", 480, signals))
    assert "Registered late" in texts
    assert "outcome switching" in texts
    assert "open label" in texts
    assert "never posted" in texts


def test_outcome_overlap():
    assert outcome_overlap("All-cause mortality at 12 months", "mortality from any cause") >= 0.5
    assert outcome_overlap("All-cause mortality at 12 months", "pain intensity") < 0.25


def test_pvalue_fallback_for_primary_outcome():
    p = _paper("The primary outcome did not differ between groups (42% vs 45%, p = 0.31).", "Drug X improves recovery.")
    rc = check_results(p, find_claim(p.abstract))
    assert rc.primary.kind == "pvalue" and rc.primary.significant is False
    assert any("goes beyond the data" in f.text for f in rc.findings)


def test_labelled_pvalues_and_missing_primary():
    p = _paper("Nausea differed (p8hours= 0.001).", "Acupressure is efficacious.")
    assert check_results(p, find_claim(p.abstract)).primary.estimate == 0.001
    p = Paper(
        pmid="1",
        title="T",
        abstract="METHODS: Primary outcome was all-cause mortality.\nRESULTS: Hair growth and skin colour improved "
        "significantly.\n"
        "CONCLUSION: The treatment is beneficial.",
    )
    rc = check_results(p, find_claim(p.abstract))
    assert any("could not find it" in f.text for f in rc.findings)


def test_late_registration_is_shown_but_not_scored():
    rec = parse_record("NCT00000001", RECORD)
    paper = Paper(pmid="1", title="A trial", abstract="Primary outcome was all-cause mortality at 12 months.")
    late = [f for f in check_registry(paper, rec, None, None, []) if f.text.startswith("Registered late")]
    assert late and late[0].polarity == "concern" and late[0].downgrade == 0
