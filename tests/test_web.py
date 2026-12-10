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
    monkeypatch.setattr(web, "appraise_references", lambda refs, full_text, max_refs: ([appraisal], []))
    monkeypatch.setattr(web, "search_and_appraise", lambda q, limit, full_text: [appraisal])
    client = TestClient(web.app)

    body = client.get("/api/appraise", params={"refs": "12345"}).json()
    assert body["results"][0]["paper"]["pmid"] == "12345"
    assert "full_text" not in body["results"][0]["paper"]
    assert "full_text" not in client.get("/api/search", params={"q": "drug x"}).json()[0]["paper"]
    assert appraisal.paper.full_text  # the appraisal itself keeps it


@pytest.fixture
def client(monkeypatch):
    calls = {}

    def fake_refs(refs, full_text, max_refs):
        calls["max_refs"] = max_refs
        return [], ["Not found in PubMed: x"]

    monkeypatch.setattr(web, "appraise_references", fake_refs)
    monkeypatch.setattr(web, "search_and_appraise", lambda q, limit, full_text: calls.update(limit=limit) or [])
    monkeypatch.setattr(web, "LIMITS", web.Limits(max_papers=5, per_minute=0, concurrent=0))
    monkeypatch.setattr(web, "_rate", web.RateLimiter(0))
    c = TestClient(web.app)
    c.calls = calls
    return c


def test_limits_cap_papers_per_request(client):
    client.get("/api/search", params={"q": "aspirin", "limit": 50})
    client.get("/api/appraise", params={"refs": "12345"})
    assert client.calls == {"limit": 5, "max_refs": 5}
    assert client.get("/api/limits").json() == {"max_papers": 5}
    assert client.get("/api/search", params={"q": "   "}).status_code == 400


def test_other_websites_are_refused_but_extension_and_own_page_are_not(client):
    def status(**headers):
        return client.get("/api/search", params={"q": "aspirin"}, headers=headers).status_code

    assert status(**{"sec-fetch-site": "cross-site"}) == 403
    assert status(**{"sec-fetch-site": "same-site"}) == 403
    assert status(**{"sec-fetch-site": "same-origin"}) == 200
    assert status(**{"sec-fetch-site": "none", "origin": "chrome-extension://abc"}) == 200
    assert status(**{"sec-fetch-site": "cross-site", "origin": "chrome-extension://abc"}) == 200
    assert status() == 200  # curl, scripts
    assert (
        client.get("/", headers={"sec-fetch-site": "cross-site"}).status_code == 200
    )  # the bookmarklet opens the page


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(web, "_rate", web.RateLimiter(2))
    codes = [client.get("/api/search", params={"q": "aspirin"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_pubmed_failures_are_readable(client, monkeypatch):
    import httpx

    def boom(*a, **k):
        raise httpx.ConnectTimeout("slow")

    monkeypatch.setattr(web, "search_and_appraise", boom)
    resp = client.get("/api/search", params={"q": "aspirin"})
    assert resp.status_code == 502 and "try again" in resp.json()["detail"]


def test_busy_server_answers_503(client, monkeypatch):
    import threading

    slots = threading.BoundedSemaphore(1)
    slots.acquire()  # someone else holds the only slot
    monkeypatch.setattr(web, "_slots", slots)
    monkeypatch.setattr(threading.BoundedSemaphore, "acquire", lambda self, timeout=None: False)
    assert client.get("/api/search", params={"q": "aspirin"}).status_code == 503
