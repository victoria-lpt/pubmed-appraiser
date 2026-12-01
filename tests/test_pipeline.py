import pytest

from pubmed_appraiser.llm.appraise import appraise_with_llm
from pubmed_appraiser.llm.base import NoLLM
from pubmed_appraiser.ml.design import classify, from_rules
from pubmed_appraiser.models import Paper, StudyDesign
from pubmed_appraiser.pipeline import appraise_paper
from pubmed_appraiser.pubmed import parse_pmc_body, parse_pubmed_xml
from pubmed_appraiser.report import to_markdown

PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
 <PubmedArticle>
  <MedlineCitation>
   <PMID>12345</PMID>
   <Article>
    <Journal><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue><Title>Test Journal</Title></Journal>
    <ArticleTitle>A randomised trial of <i>X</i> versus placebo</ArticleTitle>
    <Abstract>
     <AbstractText Label="METHODS">We randomly assigned 300 patients in a double-blind design.</AbstractText>
     <AbstractText Label="RESULTS">X reduced pain, t(298) = 3.10, p = .002.</AbstractText>
    </Abstract>
    <PublicationTypeList>
     <PublicationType>Journal Article</PublicationType>
     <PublicationType>Randomized Controlled Trial</PublicationType>
    </PublicationTypeList>
   </Article>
   <MeshHeadingList><MeshHeading><DescriptorName>Humans</DescriptorName></MeshHeading></MeshHeadingList>
   <CommentsCorrectionsList><CommentsCorrections RefType="RetractionIn"><PMID>999</PMID></CommentsCorrections></CommentsCorrectionsList>
  </MedlineCitation>
  <PubmedData><ArticleIdList>
   <ArticleId IdType="doi">10.1/abc</ArticleId><ArticleId IdType="pmc">PMC777</ArticleId>
  </ArticleIdList></PubmedData>
 </PubmedArticle>
</PubmedArticleSet>"""


def test_parse_pubmed_xml():
    (p,) = parse_pubmed_xml(PUBMED_XML)
    assert p.pmid == "12345" and p.year == 2020 and p.journal == "Test Journal"
    assert p.title == "A randomised trial of X versus placebo"
    assert p.abstract.startswith("METHODS: We randomly")
    assert p.doi == "10.1/abc" and p.pmcid == "PMC777"
    assert "Randomized Controlled Trial" in p.publication_types
    assert p.retracted


def test_parse_pmc_body_skips_references():
    xml = (
        "<article><body><sec><title>Methods</title><p>Allocation was concealed.</p></sec></body>"
        "<back><ref-list><ref>Smith 2001</ref></ref-list><sec><title>Funding</title><p>Funded by NIH.</p></sec></back></article>"
    )
    body = parse_pmc_body(xml)
    assert "Allocation was concealed." in body and "Funded by NIH." in body
    assert "Smith 2001" not in body


def test_design_from_publication_types_and_rules():
    p = Paper(pmid="1", publication_types=["Observational Study"], mesh_terms=["Case-Control Studies"])
    assert classify(p).design is StudyDesign.CASE_CONTROL
    assert from_rules("A systematic review and meta-analysis of statins") is StudyDesign.META_ANALYSIS
    assert from_rules("We report a case of a 45-year-old woman") is StudyDesign.CASE_REPORT


def _rct(**kw) -> Paper:
    base = dict(
        pmid="1",
        title="Drug X for pain: a randomised trial",
        abstract=(
            "In this multicentre double-blind placebo-controlled trial we randomly assigned 600 adults "
            "using a computer-generated sequence with central randomisation. Analysis was intention-to-treat; "
            "registered NCT01234567. Sample size was calculated for 90% power. 95% CI 0.6 to 0.9. "
            "Conflicts of interest: none. Funding: national grant. Data are available on request. "
            "Ten were lost to follow-up. Limitations are discussed."
        ),
        publication_types=["Randomized Controlled Trial"],
    )
    base.update(kw)
    return Paper(**base)


def test_good_rct_is_supported():
    a = appraise_paper(_rct(), llm=NoLLM())
    assert a.design.design is StudyDesign.RCT
    assert a.quality_score >= 60
    assert a.verdict.key == "supported", a.verdict
    assert "Verdict: Supported" in to_markdown(a)


def test_retracted_is_e():
    a = appraise_paper(_rct(retracted=True), llm=NoLLM())
    assert a.verdict.key == "unreliable"


def test_weak_case_report_is_low():
    p = Paper(
        pmid="2",
        title="Unusual rash",
        abstract="We report a case of a 30-year-old man with a rash.",
        publication_types=["Case Reports"],
    )
    a = appraise_paper(p, llm=NoLLM())
    assert a.verdict.key == "not_supported" and a.evidence_level == 5


def test_gross_statistical_error_downgrades():
    clean = appraise_paper(_rct(), llm=NoLLM())
    bad = appraise_paper(_rct(abstract=_rct().abstract + " Pain fell, t(598) = 1.10, p = .01."), llm=NoLLM())
    assert bad.integrity.statcheck and bad.integrity.statcheck[0].gross_error
    assert bad.verdict.rank < clean.verdict.rank


class FakeLLM:
    name = "fake"

    def available(self):
        return True

    def complete_json(self, system, user, schema):
        return {
            "domains": [
                {
                    "domain": "Randomisation",
                    "judgement": "low",
                    "rationale": "Computer-generated.",
                    "quote": "using a computer-generated sequence with central randomisation",
                },
                {
                    "domain": "Missing data",
                    "judgement": "low",
                    "rationale": "Few lost.",
                    "quote": "This sentence was invented by the model and is not in the paper",
                },
            ]
        }


def test_llm_quotes_are_verified():
    judgements, warnings = appraise_with_llm(_rct(), StudyDesign.RCT, FakeLLM())
    assert [j.quote_verified for j in judgements] == [True, False]
    assert any("could not be found" in w for w in warnings)


@pytest.mark.network
def test_live_pubmed_roundtrip():
    from pubmed_appraiser.pipeline import search_and_appraise

    res = search_and_appraise("aspirin primary prevention randomized", limit=2, full_text=False, llm=NoLLM())
    assert res and all(0 <= a.verdict.rank <= 4 for a in res)


def test_observational_overclaim_is_not_supported():
    p = Paper(
        pmid="9",
        title="Coffee and memory",
        abstract="METHODS: A cross-sectional survey of 5,000 adults.\nCONCLUSIONS: Coffee improves memory in adults.",
        publication_types=["Observational Study"],
        mesh_terms=["Cross-Sectional Studies"],
    )
    a = appraise_paper(p, llm=NoLLM())
    assert a.claim.kind == "effect" and a.verdict.key == "not_supported"
    assert any("Overstated" in c for c in a.verdict.concerns)


def test_claim_classification():
    from pubmed_appraiser.claims import classify_claim

    assert classify_claim("X is associated with lower risk of Y.").kind == "association"
    assert classify_claim("X did not reduce mortality.").kind == "no_effect"
    c = classify_claim("X may improve outcomes; larger trials are warranted.")
    assert c.kind == "effect" and c.hedged


def test_review_titled_systematic_is_not_narrative():
    p = Paper(pmid="5", title="Coffee and obesity: a systematic review", publication_types=["Review"])
    assert classify(p).design is StudyDesign.SYSTEMATIC_REVIEW


def test_pmc_tables_become_readable_effect_sentences():
    from pubmed_appraiser.checks.effects import extract_effects

    xml = (
        "<article><body><table-wrap><label>Table 2</label><caption><p>Outcomes</p></caption><table>"
        "<thead><tr><th>Outcome</th><th>Drug</th><th>Placebo</th><th>HR</th></tr>"
        "<tr><th></th><th></th><th></th><th>(95% CI)</th></tr></thead><tbody>"
        "<tr><td>All-cause mortality</td><td>20</td><td>35</td><td>0.56 (0.32–0.97)</td></tr>"
        "<tr><td>Hospitalisation</td><td>40</td><td>44</td><td>0.91 [0.60, 1.38]</td></tr>"
        "</tbody></table></table-wrap></body></article>"
    )
    body = parse_pmc_body(xml)
    assert "All-cause mortality (Table 2): HR (95% CI): 0.56 (0.32–0.97)." in body
    fx = extract_effects(body, "full_text")
    assert [(e.estimate, e.significant) for e in fx] == [(0.56, True), (0.91, False)]
    assert fx[0].sentence.startswith("All-cause mortality")


def test_tables_with_split_ci_and_p_value_columns():
    xml = (
        "<article><body><table-wrap><label>Table 3</label><caption><p>Outcomes</p></caption><table>"
        "<thead><tr><th>Outcome</th><th>Drug</th><th>Placebo</th><th>OR</th><th>95% CI</th><th>P value</th></tr>"
        "</thead><tbody>"
        "<tr><td>Disease relapse</td><td>12</td><td>25</td><td>0.45</td><td>0.21 to 0.97</td><td>0.04</td></tr>"
        "</tbody></table></table-wrap></body></article>"
    )
    body = parse_pmc_body(xml)
    assert "Disease relapse (Table 3): OR (95% CI): 0.45 (0.21 to 0.97)." in body
    assert "Disease relapse (Table 3): p = 0.04." in body


def test_protocols_get_no_results_verdict():
    p = Paper(
        pmid="7",
        title="Aspirin for acute pneumonia in the elderly: protocol of a multicentre randomised trial",
        abstract="INTRODUCTION: Pneumonia is common.\nMETHODS AND ANALYSIS: We will randomise 1000 patients.\n"
        "ETHICS AND DISSEMINATION: Approved.",
        publication_types=["Randomized Controlled Trial"],
    )
    a = appraise_paper(p, llm=NoLLM(), registry=False)
    assert a.verdict.key == "no_results" and a.verdict.label == "No results yet"
