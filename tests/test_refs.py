import pytest

from pubmed_appraiser.refs import parse_reference, parse_references


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("https://pubmed.ncbi.nlm.nih.gov/31043513/", "pmid", "31043513"),
        ("https://pubmed.ncbi.nlm.nih.gov/31043513/?utm_source=x", "pmid", "31043513"),
        ("https://www.ncbi.nlm.nih.gov/pubmed/31043513", "pmid", "31043513"),
        ("https://europepmc.org/article/MED/31043513", "pmid", "31043513"),
        ("https://pmc.ncbi.nlm.nih.gov/articles/PMC6521546/", "pmcid", "PMC6521546"),
        ("https://www.ncbi.nlm.nih.gov/pmc/articles/pmc6521546/", "pmcid", "PMC6521546"),
        ("https://doi.org/10.1056/NEJMoa1800722", "doi", "10.1056/NEJMoa1800722"),
        ("https://www.nejm.org/doi/full/10.1056/NEJMoa1800722", "doi", "10.1056/NEJMoa1800722"),
        ("doi:10.1016/S0140-6736(20)30183-5", "doi", "10.1016/S0140-6736(20)30183-5"),
        ("10.1371/journal.pone.0123456.", "doi", "10.1371/journal.pone.0123456"),
        ("31043513", "pmid", "31043513"),
        ("PMID:31043513", "pmid", "31043513"),
        ("PMC6521546", "pmcid", "PMC6521546"),
    ],
)
def test_parse_reference(text, kind, value):
    ref = parse_reference(text)
    assert ref is not None and (ref.kind, ref.value) == (kind, value)


def test_parse_many_and_report_unknown():
    refs, bad = parse_references("https://pubmed.ncbi.nlm.nih.gov/1/\nPMID: 2, PMC3 https://example.com/page vitamin")
    assert [(r.kind, r.value) for r in refs] == [("pmid", "1"), ("pmid", "2"), ("pmcid", "PMC3")]
    assert bad == ["https://example.com/page", "vitamin"]


def test_citation_numbers_are_not_pmids():
    refs, bad = parse_references("Smith J, et al. Lancet 2018;392:1015-26")
    assert refs == [] and "2018" in bad
    refs, _ = parse_references("PMID: 2, PMID:31043513; 30221596")
    assert [r.value for r in refs] == ["2", "31043513", "30221596"]


@pytest.mark.parametrize(
    "doi",
    [
        "10.1002/(SICI)1097-0258(19980430)17:8<857::AID-SIM777>3.0.CO;2-E",
        "10.1016/S0140-6736(20)30183-5",
    ],
)
def test_dois_with_semicolons_and_brackets_stay_whole(doi):
    refs, bad = parse_references(f"({doi}) 31043513")
    assert [(r.kind, r.value) for r in refs] == [("doi", doi), ("pmid", "31043513")] and bad == []
