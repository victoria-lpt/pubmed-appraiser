"""Mendelian randomisation and diagnostic accuracy studies are recognised and judged on their own terms."""

from pubmed_appraiser.ml.design import classify
from pubmed_appraiser.models import Paper, StudyDesign
from pubmed_appraiser.pipeline import appraise_paper

MR = Paper(
    pmid="1",
    title="Coffee intake and type 2 diabetes: a two-sample Mendelian randomization study",
    abstract=(
        "BACKGROUND: Observational studies link coffee to diabetes. METHODS: We used 40 SNPs as instruments "
        "(F-statistic > 10) and ran inverse-variance weighted, MR-Egger and weighted median analyses in people of "
        "European ancestry. RESULTS: Genetically predicted coffee intake was not associated with diabetes "
        "(OR 0.98, 95% CI 0.90 to 1.07). CONCLUSIONS: Coffee intake does not causally reduce the risk of diabetes."
    ),
    publication_types=["Journal Article", "Observational Study"],
)
DX = Paper(
    pmid="2",
    title="Diagnostic accuracy of a blood test for Alzheimer disease pathology",
    abstract=(
        "METHODS: 500 consecutive patients had the blood test and amyloid PET, read blinded to the blood result. "
        "RESULTS: Sensitivity was 91% and specificity 88% (AUC 0.94, 95% CI 0.92-0.96) against the reference "
        "standard. CONCLUSIONS: The blood test accurately identified Alzheimer pathology."
    ),
)


def test_new_types_are_recognised():
    assert classify(MR).design is StudyDesign.MENDELIAN_RANDOMISATION
    assert classify(DX).design is StudyDesign.DIAGNOSTIC_ACCURACY
    ma = MR.model_copy(update={"publication_types": ["Meta-Analysis"]})
    assert classify(ma).design is StudyDesign.META_ANALYSIS  # a meta-analysis of MR studies stays one
    plain = Paper(pmid="3", title="Coffee and diabetes in a cohort", abstract="A prospective cohort of 10,000 adults.")
    assert classify(plain).design is not StudyDesign.MENDELIAN_RANDOMISATION


def test_mendelian_randomisation_can_make_causal_claims_with_a_caveat():
    a = appraise_paper(MR, registry=False)
    assert not any("Overstated" in c for c in a.verdict.concerns)
    assert any("pleiotropy" in s.lower() for s in a.verdict.strengths + a.verdict.notes)
    assert a.verdict.rank >= 2


def test_diagnostic_study_is_checked_for_accuracy_safeguards():
    a = appraise_paper(DX, registry=False)
    present = {s.key for s in a.signals if s.present}
    assert {"reference_standard", "blinded_reading", "consecutive_enrolment"} <= present
    assert a.verdict.rank >= 2


def test_cited_trial_numbers_are_not_a_reviews_own_registration():
    paper = Paper(
        pmid="4",
        title="Mendelian randomization of LDL and stroke",
        abstract="We performed a Mendelian randomization analysis. Mendelian randomization suggests LDL causes stroke.",
        full_text="Earlier trials (NCT01234567) lowered LDL.",
    )
    appraise_paper(paper, registry=False)
    assert paper.trial_ids == []
