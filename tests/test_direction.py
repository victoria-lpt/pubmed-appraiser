import pytest

from pubmed_appraiser.checks.direction import check_direction, claim_clauses, estimate_outcome, primary_matches_claim
from pubmed_appraiser.checks.effects import extract_effects
from pubmed_appraiser.ml import embeddings

needs_embeddings = pytest.mark.skipif(not embeddings.available(), reason="embedding model not downloaded")


def test_claim_clauses_split_direction_and_outcome():
    cl = claim_clauses(
        "Coffee consumption may increase the risk of central obesity but is unlikely to impact the risk of "
        "metabolic syndrome.",
        include_speculative=True,
    )
    assert [(c.direction, c.outcome) for c in cl] == [
        ("higher", "central obesity"),
        ("no effect", "metabolic syndrome"),
    ]


def test_estimate_outcome_reads_phrase_before_number():
    text = (
        "Coffee was inversely associated with metabolic syndrome (1 cup/day: odds ratio [OR]: 0.88, 95% CI: "
        "0.85-0.92; 2 cups/day: OR: 0.90, 95% CI: 0.86-0.93)."
    )
    assert [estimate_outcome(e) for e in extract_effects(text, "abstract")] == ["metabolic syndrome"] * 2
    (e,) = extract_effects("All-cause mortality was higher with drug X (HR 1.30, 95% CI 1.10 to 1.52).", "abstract")
    assert estimate_outcome(e) == "All-cause mortality"


@needs_embeddings
@pytest.mark.parametrize(
    ("conclusion", "result", "expected"),
    [
        ("Drug X reduces mortality.", "Mortality was higher with drug X (HR 1.30, 95% CI 1.10 to 1.52).", "concern"),
        ("Drug X reduces mortality.", "Mortality was lower with drug X (HR 0.80, 95% CI 0.70 to 0.91).", "strength"),
        # "improves" + a good outcome: higher is better
        ("Exercise improves quality of life.", "Quality of life was lower (OR 0.70, 95% CI 0.55 to 0.89).", "concern"),
        # "improves" + a bad outcome: lower is better
        ("Therapy improves pain.", "Pain was lower with therapy (RR 0.60, 95% CI 0.45 to 0.80).", "strength"),
    ],
)
def test_direction_check(conclusion, result, expected):
    findings = check_direction(conclusion, extract_effects(result, "abstract"), "")
    assert [f.polarity for f in findings] == [expected]


@needs_embeddings
def test_result_about_a_different_outcome_neither_backs_nor_contradicts():
    conclusion = (
        "Coffee may increase the risk of central obesity but is unlikely to impact the risk of metabolic syndrome."
    )
    results = "Coffee was inversely associated with metabolic syndrome (OR 0.88, 95% CI 0.85 to 0.92)."
    fx = extract_effects(results, "abstract")
    assert primary_matches_claim(conclusion, fx[0], results) is False
    findings = check_direction(conclusion, fx, results)
    assert [f.polarity for f in findings] == ["note"]  # "no impact" vs a significant association: worth a look
    assert not any("mismatch" in f.text for f in findings)


def test_speculative_clauses_never_raise_contradictions():
    assert claim_clauses("Interventions targeting sleep may improve postoperative pain control.") == []


@needs_embeddings
def test_survival_hazard_ratio_below_one_supports_improved_survival():
    conclusion = "Combination therapy was associated with improved overall survival."
    fx = extract_effects("Overall survival differed (adjusted hazard ratio 0.65, 95% CI 0.44 to 0.95).", "abstract")
    assert [f.polarity for f in check_direction(conclusion, fx, "")] == ["strength"]


@needs_embeddings
def test_reduced_incidence_with_hazard_ratio_below_one_is_consistent():
    conclusion = "The probiotic significantly reduced the incidence of otitis media."
    fx = extract_effects("Incidence of otitis media was lower (hazard ratio 0.55, 95% CI 0.34 to 0.89).", "abstract")
    assert "mismatch" not in " ".join(f.text for f in check_direction(conclusion, fx, ""))
