"""A small on-disk cache for PubMed, PMC and iCite responses.

A review now fetches its ~100 cited papers, and the browser extension re-checks
pages you have already seen. Caching makes repeat lookups instant and keeps the
load on NCBI's free service low.

Entries expire, because records change: PubMed records gain retraction notices
and citation counts grow. Searches expire after a day.

Stored in ~/.cache/pubmed-appraiser/http.sqlite3 (or $XDG_CACHE_HOME).
Set PUBMED_APPRAISER_CACHE=off to disable, PUBMED_APPRAISER_CACHE_DIR to move it,
PUBMED_APPRAISER_CACHE_MAX to cap the number of entries.
Only public data is stored; API keys are never part of the cache key.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

DAY = 86_400
# Roughly 1 GB at the most for full texts, usually far less. Lower it where disk is memory (Cloud Run).
MAX_ENTRIES = int(os.environ.get("PUBMED_APPRAISER_CACHE_MAX", 50_000))


def enabled() -> bool:
    return os.environ.get("PUBMED_APPRAISER_CACHE", "on").lower() not in {"off", "0", "false"}


def cache_dir() -> Path:
    if d := os.environ.get("PUBMED_APPRAISER_CACHE_DIR"):
        return Path(d)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "pubmed-appraiser"


def make_key(url: str, params: dict) -> str:
    clean = {k: v for k, v in params.items() if k not in {"api_key", "tool", "email"}}
    raw = url + "?" + json.dumps(clean, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


class HttpCache:
    def __init__(self, path: Path | None = None):
        self.path = path or cache_dir() / "http.sqlite3"
        self._db: sqlite3.Connection | None = None

    def _conn(self) -> sqlite3.Connection | None:
        if self._db is None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._db = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS http (key TEXT PRIMARY KEY, stored REAL, ttl REAL, body TEXT)"
                )
            except (OSError, sqlite3.Error):
                return None  # read-only home, full disk…: just don't cache
        return self._db

    def get(self, key: str) -> str | None:
        db = self._conn()
        if db is None:
            return None
        try:
            row = db.execute("SELECT stored, ttl, body FROM http WHERE key = ?", (key,)).fetchone()
        except sqlite3.Error:
            return None
        if row is None or time.time() - row[0] > row[1]:
            return None
        return row[2]

    def put(self, key: str, body: str, ttl: float) -> None:
        db = self._conn()
        if db is None:
            return
        try:
            with db:
                db.execute("INSERT OR REPLACE INTO http VALUES (?, ?, ?, ?)", (key, time.time(), ttl, body))
                (n,) = db.execute("SELECT COUNT(*) FROM http").fetchone()
                if n > MAX_ENTRIES:
                    db.execute(
                        "DELETE FROM http WHERE key IN (SELECT key FROM http ORDER BY stored LIMIT ?)",
                        (n - MAX_ENTRIES + MAX_ENTRIES // 10,),
                    )
        except sqlite3.Error:
            pass

    def clear(self) -> int:
        db = self._conn()
        if db is None:
            return 0
        with db:
            n = db.execute("DELETE FROM http").rowcount
        return n

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None


def ttl_for(url: str, params: dict) -> float:
    """How long a response stays fresh."""
    if url.endswith("esearch.fcgi"):
        return DAY  # new papers appear daily
    if params.get("db") == "pmc":
        return 30 * DAY  # full texts rarely change
    if "icite" in url:
        return 7 * DAY
    return 7 * DAY  # PubMed records: retraction notices and corrections get added
