"""The web API sends verdicts, not the papers' full texts."""

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from pubmed_appraiser.llm.base import NoLLM  # noqa: E402
from pubmed_appraiser.models import Paper  # noqa: E402
from pubmed_appraiser.pipeline import appraise_paper  # noqa: E402
from pubmed_appraiser.web import app as web  # noqa: E402


def test_api_leaves_out_full_text(monkeypatch):
    paper = Paper(
        pmid="12345",
        title="Drug X for pain: a randomised trial",
        abstract="We randomly assigned 600 adults to drug X or placebo. Pain fell (95% CI 0.6 to 0.9).",
        full_text="A very long body. " * 5000,
        publication_types=["Randomized Controlled Trial"],
    )
    appraisal = appraise_paper(paper, llm=NoLLM())
    monkeypatch.setattr(web, "appraise_references", lambda refs, full_text: ([appraisal], []))
    monkeypatch.setattr(web, "search_and_appraise", lambda q, limit, full_text: [appraisal])
    client = TestClient(web.app)

    body = client.get("/api/appraise", params={"refs": "12345"}).json()
    assert body["results"][0]["paper"]["pmid"] == "12345"
    assert "full_text" not in body["results"][0]["paper"]
    assert "full_text" not in client.get("/api/search", params={"q": "drug x"}).json()[0]["paper"]
    assert appraisal.paper.full_text  # the appraisal itself keeps it
