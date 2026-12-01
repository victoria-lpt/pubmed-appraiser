import pytest

from pubmed_appraiser.ml import embeddings, sentence_roles
from pubmed_appraiser.ml.embeddings import expand_abbreviations, find_abbreviations


def test_abbreviation_definitions_from_text():
    ab = find_abbreviations(
        "Nausea was scored with the Pregnancy-Unique Quantification of Emesis (PUQE) and pain with a "
        "visual analogue scale (VAS)."
    )
    assert ab["PUQE"] == "Pregnancy-Unique Quantification of Emesis"
    assert ab["VAS"] == "visual analogue scale"
    assert "visual analogue scale (VAS)" in expand_abbreviations("VAS at 6 weeks", ab)


def test_sentence_order_is_never_backwards():
    import numpy as np

    probs = np.array([[0.1, 0.1, 0.7, 0.1], [0.8, 0.1, 0.05, 0.05], [0.05, 0.05, 0.1, 0.8]])
    labels = sentence_roles._viterbi(probs, sentence_roles.ROLES)
    order = [sentence_roles.ROLES.index(x) for x in labels]
    assert order == sorted(order)


@pytest.mark.skipif(not sentence_roles.available(), reason="run `pubmed-appraiser train-roles` first")
def test_roles_on_unstructured_abstract():
    from pubmed_appraiser.claims import extract_conclusion

    abstract = (
        "Chronic insomnia is common in older adults. We randomly assigned 240 adults aged over 65 years to "
        "cognitive behavioural therapy or sleep hygiene education for 8 weeks. The primary outcome was the "
        "Insomnia Severity Index at 6 months. Insomnia severity fell more with therapy than with education "
        "(mean difference -3.1, 95% CI -4.2 to -2.0). Cognitive behavioural therapy improves insomnia in older adults."
    )
    roles = [r for _, r in sentence_roles.label_sentences(abstract)]
    assert roles[0] == "background" and roles[-1] == "conclusions" and "results" in roles
    text, source = extract_conclusion(abstract)
    assert source == "sentence-role model" and text.startswith("Cognitive behavioural therapy improves")


@pytest.mark.skipif(not embeddings.available(), reason="embedding model not downloaded")
def test_outcome_match_understands_acronyms_and_synonyms():
    from pubmed_appraiser.ml.outcome_match import compare

    ctx = "Severity was measured with the Pregnancy-Unique Quantification of Emesis and Nausea (PUQE) score."
    assert (
        compare(["Degree of nausea and vomiting"], "differences in modified PUQE scores among the groups", ctx).verdict
        == "match"
    )
    assert compare(["All-cause mortality at 12 months"], "death from any cause").verdict == "match"
    assert compare(["All-cause mortality at 12 months"], "hair growth").verdict != "match"


def test_bias_domains_shape_the_verdict():
    import pubmed_appraiser.pipeline as pl
    from pubmed_appraiser.llm.base import NoLLM
    from pubmed_appraiser.models import BiasDomain, Paper, StudyDesign
    from pubmed_appraiser.pipeline import appraise_paper

    fake = [
        BiasDomain(
            key="allocation_concealment",
            label="Allocation concealment",
            p_low=0.2,
            method="model",
            validated_accuracy=0.69,
        ),
        BiasDomain(
            key="blinding",
            label="Blinding of participants, personnel and assessors",
            p_low=0.9,
            method="model",
            validated_accuracy=0.68,
        ),
    ]
    orig = pl.predict_bias
    pl.predict_bias = lambda text, design: fake if design is StudyDesign.RCT else None
    try:
        p = Paper(
            pmid="1",
            title="A trial",
            abstract="We randomly assigned 400 adults.",
            publication_types=["Randomized Controlled Trial"],
        )
        v = appraise_paper(p, llm=NoLLM(), registry=False).verdict
    finally:
        pl.predict_bias = orig
    assert any("Allocation concealment: possible high or unclear risk" in c for c in v.concerns)
    assert any("Blinding of participants" in s and "likely low risk" in s for s in v.strengths)
    assert not any("Not mentioned in the abstract: " in c and "allocation concealment" in c for c in v.concerns)
