"""NCBI client: retries, the shared rate limit, and malformed replies (no network)."""

import threading
import time

import httpx
import pytest

from pubmed_appraiser import pubmed
from pubmed_appraiser.pubmed import NCBIClient, Throttle


@pytest.fixture
def make_client(monkeypatch):
    monkeypatch.setenv("PUBMED_APPRAISER_CACHE", "off")
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    monkeypatch.setattr(pubmed.time, "sleep", lambda s: None)
    monkeypatch.setattr(pubmed, "NCBI_THROTTLE", Throttle(0))

    def make(responses):
        seen = []

        def handler(request):
            seen.append(request)
            status, body = responses[min(len(seen), len(responses)) - 1]
            return httpx.Response(status, text=body)

        c = NCBIClient()
        c._http = httpx.Client(transport=httpx.MockTransport(handler))
        c.seen = seen
        return c

    return make


def test_transient_errors_are_retried(make_client):
    c = make_client([(500, ""), (429, ""), (200, '{"esearchresult": {"idlist": ["1"]}}')])
    assert c.search("aspirin") == ["1"] and len(c.seen) == 3


def test_a_400_is_retried_only_once(make_client):
    c = make_client([(400, "bad"), (400, "bad"), (200, "{}")])
    with pytest.raises(httpx.HTTPStatusError):
        c.search("aspirin")
    assert len(c.seen) == 2


def test_error_reply_without_idlist_is_no_results(make_client):
    c = make_client([(200, '{"esearchresult": {"ERROR": "Empty term and query_key"}}')])
    assert c.search("  ") == []


def test_contact_email_is_sent_when_set(make_client, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "someone@example.org")
    c = make_client([(200, '{"esearchresult": {"idlist": []}}')])
    c.search("aspirin")
    assert c.seen[0].url.params["email"] == "someone@example.org"
    assert c.seen[0].url.params["tool"] == "pubmed-appraiser"


def test_throttle_is_shared_across_threads():
    t = Throttle(0.05)
    start = time.monotonic()
    threads = [threading.Thread(target=t.wait) for _ in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert time.monotonic() - start >= 0.19  # 5 calls, at least 4 gaps of 0.05 s
