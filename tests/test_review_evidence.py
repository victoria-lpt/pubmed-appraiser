"""Narrative reviews are judged on the studies they cite (offline: cited papers are injected)."""

import pytest

from pubmed_appraiser.checks import effects
from pubmed_appraiser.checks.review_evidence import (
    analyse_review,
    describe,
    grade,
    match_sentences,
    pooled_design,
    review_verdict,
    split_claims,
)
from pubmed_appraiser.claims import classify_claim
from pubmed_appraiser.models import (
    CitedSentence,
    CitedStudy,
    DesignPrediction,
    Paper,
    Reference,
    StudyDesign,
    Verdict,
)
from pubmed_appraiser.pubmed import parse_pmc_citations, parse_pubmed_xml

JATS = """<article><body><sec><title>Hydration</title>
<p>Coffee hydrates as well as water [<xref rid="B1" ref-type="bibr">1</xref>].
A crossover trial found no difference in total body water [<xref rid="B2" ref-type="bibr">2</xref>&#8211;<xref rid="B4" ref-type="bibr">4</xref>].
This sentence cites nothing.</p></sec></body>
<back><ref-list>
<ref id="B1"><label>1.</label><element-citation><pub-id pub-id-type="pmid">111</pub-id></element-citation></ref>
<ref id="B2"><label>2.</label><element-citation><pub-id pub-id-type="pmid">222</pub-id></element-citation></ref>
<ref id="B3"><label>3.</label><element-citation><pub-id pub-id-type="doi">10.1/x</pub-id></element-citation></ref>
<ref id="B4"><label>4.</label><element-citation><pub-id pub-id-type="pmid">444</pub-id></element-citation></ref>
</ref-list></back></article>"""

COFFEE = (
    "Beyond mortality and chronic diseases, coffee consumption affects many aspects of well-being: it supports "
    "hydration, boosts mental acuity, enhances physical performance, and may aid bowel recovery after surgery. "
    "While the field is well-studied via long-term observational cohorts, future research should focus on "
    "randomized controlled trials."
)


@pytest.fixture
def no_embeddings(monkeypatch):
    monkeypatch.setattr(effects, "_rank_by_meaning", lambda *a, **k: None)


def study(pmid, design, pooled=None):
    return CitedStudy(pmid=pmid, design=design, group="g", pooled=pooled)


def test_citations_are_linked_to_sentences_with_ranges():
    refs, sents = parse_pmc_citations(JATS)
    assert [r.pmid for r in refs] == ["111", "222", None, "444"]
    assert len(sents) == 2  # the uncited sentence is dropped
    assert sents[0].keys == ["B1"] and "[" not in sents[0].text
    assert sents[1].keys == ["B2", "B3", "B4"]  # "[2–4]" includes 3


def test_pubmed_reference_list_is_read():
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article><ArticleTitle>T</ArticleTitle>
    </Article></MedlineCitation><PubmedData><ReferenceList>
    <Reference><Citation>A</Citation><ArticleIdList><ArticleId IdType="pubmed">55</ArticleId></ArticleIdList></Reference>
    <Reference><Citation>B</Citation><ArticleIdList><ArticleId IdType="pmc">PMC9</ArticleId></ArticleIdList></Reference>
    </ReferenceList></PubmedData></PubmedArticle></PubmedArticleSet>"""
    (p,) = parse_pubmed_xml(xml)
    assert p.reference_pmids == ["55"]
    assert "reference_pmids" not in p.model_dump()  # inputs, not output


def test_conclusion_is_split_into_claims():
    claims = split_claims(COFFEE)
    assert [c for c, _ in claims] == [
        "it supports hydration",
        "boosts mental acuity",
        "enhances physical performance",
        "may aid bowel recovery after surgery",
    ]
    assert [h for _, h in claims] == [False, False, False, True]
    assert split_claims("This review aims to summarise how X improves Y.") == []
    assert split_claims("1) X reduces pain.2) However, these benefits require validation in larger trials.") == [
        ("X reduces pain", False)
    ]


def test_claim_wording_fixes():
    c = classify_claim(COFFEE)
    assert c.kind == "effect" and not c.hedged  # "may" belongs to one list item only
    assert classify_claim("These findings suggest that, in adults, exercise reduces depression.").hedged
    assert classify_claim("Treatment of HIV/AIDS patients remains challenging.").kind == "descriptive"


def test_grading_depends_on_claim_type():
    ma_obs = study("1", StudyDesign.META_ANALYSIS, "observational")
    assert grade([study("1", StudyDesign.META_ANALYSIS, "trials")], causal=True) == "strong"
    assert grade([ma_obs], causal=True) == "moderate"  # pooled cohorts can't show cause
    assert grade([ma_obs], causal=False) == "strong"
    assert grade([study("1", StudyDesign.COHORT)], causal=True) == "weak"
    assert grade([study("1", StudyDesign.PRECLINICAL)], causal=True) == "lab"
    assert grade([], causal=True) == "none"
    assert describe([study("1", StudyDesign.RCT), study("2", StudyDesign.RCT), ma_obs]) == (
        "1 meta-analysis of observational studies and 2 randomised trials"
    )
    assert pooled_design("We pooled 12 randomized controlled trials.") == "trials"
    assert pooled_design("We pooled 20 prospective cohort studies.") == "observational"


def test_matching_needs_a_shared_topic_word(no_embeddings):
    sents = [
        "The beverage hydration index of coffee is not different from water.",
        "Caffeine improves mental acuity and alertness.",
        "Coffee is popular.",
    ]
    assert match_sentences("it supports hydration", sents, "") == [0]
    assert match_sentences("boosts mental acuity", sents, "") == [1]
    assert match_sentences("protects the liver", sents, "") == []


def _review(cited_designs):
    paper = Paper(
        pmid="1",
        title="Coffee and health: a narrative review",
        abstract=f"CONCLUSIONS: {COFFEE}",
        year=2025,
        full_text="In this review we summarise the evidence. Mendelian randomization studies help with confounding.",
        references=[Reference(key=f"B{i}", pmid=str(100 + i)) for i in range(4)],
        cited_sentences=[
            CitedSentence(
                text="The hydration index of coffee matches water in trials.", keys=["B0", "B1"], paragraph=0
            ),
            CitedSentence(text="Caffeine sharpens mental acuity in lab rats.", keys=["B2"], paragraph=1),
            CitedSentence(text="Coffee reduced time to bowel recovery after surgery.", keys=["B3"], paragraph=2),
        ],
    )
    cited = [Paper(pmid=str(100 + i), title=f"S{i}", year=2020) for i in range(4)]

    def classify(p):
        return DesignPrediction(design=cited_designs[int(p.pmid) - 100], confidence=1, source="test")

    return paper, cited, classify


def test_review_is_judged_on_what_it_cites(no_embeddings):
    designs = [StudyDesign.RCT, StudyDesign.RCT, StudyDesign.PRECLINICAL, StudyDesign.META_ANALYSIS]
    paper, cited, classify = _review(designs)
    ev = analyse_review(paper, classify_claim(COFFEE), fetch=lambda ids: cited, classify=classify)
    by_claim = {c.claim: c for c in ev.claims}
    assert by_claim["it supports hydration"].strength == "strong"
    assert by_claim["it supports hydration"].pmids == ["100", "101"]
    assert by_claim["boosts mental acuity"].strength == "lab"
    assert by_claim["enhances physical performance"].strength == "none"
    assert ev.n_in_pubmed == 4 and ev.groups["Randomised trials"] == 2
    texts = [f.text for f in ev.findings]
    assert any("sets out" in t for t in texts) and any("how studies were found" in t for t in texts)

    base = Verdict(
        key="not_supported",
        label="Not supported",
        rank=1,
        summary="",
        concerns=["Few of the expected quality safeguards are reported (18/100)."],
    )
    v = review_verdict(ev, base)
    assert v.label in {"Partly backed", "Weakly backed", "Well backed"}
    assert not any("safeguards" in c for c in v.concerns)  # the trial checklist no longer applies
    assert any("lab" in c.lower() for c in v.concerns)


def test_review_without_references_is_left_alone():
    paper = Paper(pmid="1", abstract="CONCLUSIONS: X improves Y.")
    assert analyse_review(paper, classify_claim("X improves Y."), fetch=lambda ids: []) is None


def test_fetch_failure_does_not_break_the_appraisal(no_embeddings):
    paper, _, classify = _review([StudyDesign.RCT] * 4)

    def boom(ids):
        raise OSError("offline")

    assert analyse_review(paper, classify_claim(COFFEE), fetch=boom, classify=classify) is None


def test_pipeline_uses_review_verdict_for_narrative_reviews(monkeypatch, no_embeddings):
    from pubmed_appraiser.checks import review_evidence
    from pubmed_appraiser.pipeline import appraise_paper
    from pubmed_appraiser.report import to_markdown

    paper, cited, _ = _review([StudyDesign.RCT] * 4)
    paper.publication_types = ["Journal Article", "Review"]
    for c in cited:
        c.publication_types = ["Randomized Controlled Trial"]
    monkeypatch.setattr(review_evidence, "_fetch_with_ncbi", lambda ids: cited)
    a = appraise_paper(paper, registry=False)
    assert a.design.design is StudyDesign.NARRATIVE_REVIEW
    assert a.review_evidence is not None and a.results_check.primary is None
    assert a.verdict.label.endswith("backed")
    md = to_markdown(a)
    assert "What the review stands on" in md and "Safeguards reported" not in md


def test_calls_for_more_research_are_not_claims():
    assert split_claims("Further randomised controlled trials are necessary to confirm the association.") == []
    assert split_claims("Deciphering cancer biology will unravel new targets and improve outcomes.") == []


def test_review_matching_labels_score():
    from pubmed_appraiser.ml.review_eval import score

    s = score()
    assert s["sentences"] == 80 and 0.6 < s["relevant"] < 0.7
