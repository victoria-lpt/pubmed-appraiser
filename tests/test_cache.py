"""The on-disk cache answers repeat requests without touching the network."""

import httpx

from pubmed_appraiser import cache as http_cache
from pubmed_appraiser.pubmed import NCBIClient

ESEARCH = '{"esearchresult": {"idlist": ["1", "2"]}}'


def _client(tmp_path, calls):
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, text=ESEARCH)

    c = NCBIClient(cache=http_cache.HttpCache(tmp_path / "c.sqlite3"))
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    c._min_interval = 0
    return c


def test_repeat_request_is_served_from_cache(tmp_path):
    calls = []
    with _client(tmp_path, calls) as c:
        assert c.search("coffee") == ["1", "2"]
        assert c.search("coffee") == ["1", "2"]
        assert c.search("tea") == ["1", "2"]
    assert len(calls) == 2  # "coffee" once, "tea" once
    with _client(tmp_path, calls) as c:  # survives a restart
        c.search("coffee")
    assert len(calls) == 2


def test_entries_expire_and_keys_ignore_secrets(tmp_path, monkeypatch):
    cache = http_cache.HttpCache(tmp_path / "c.sqlite3")
    cache.put("k", "body", ttl=10)
    assert cache.get("k") == "body"
    now = http_cache.time.time()
    monkeypatch.setattr(http_cache.time, "time", lambda: now + 11)
    assert cache.get("k") is None
    a = http_cache.make_key("u", {"id": "1", "api_key": "secret", "tool": "x"})
    assert a == http_cache.make_key("u", {"id": "1"})
    assert http_cache.ttl_for("x/esearch.fcgi", {}) == http_cache.DAY
    assert http_cache.ttl_for("x/efetch.fcgi", {"db": "pmc"}) == 30 * http_cache.DAY


def test_unwritable_cache_falls_back_to_network(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    cache = http_cache.HttpCache(blocker / "sub" / "c.sqlite3")  # parent is a file: can't create
    assert cache.get("k") is None
    cache.put("k", "v", 10)  # no error


def test_cache_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("PUBMED_APPRAISER_CACHE", "off")
    with NCBIClient() as c:
        assert c._cache is None
