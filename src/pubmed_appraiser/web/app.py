"""Small FastAPI app: search PubMed or paste links/PMIDs, see verdicts.

Running it for other people (``PUBMED_APPRAISER_PUBLIC=1``) turns on limits that keep one visitor from
using up the server or its NCBI quota: fewer papers per request, a per-IP request rate, and a cap on
how many appraisals run at once. Each limit can also be set on its own (see ``Limits``).
"""

from __future__ import annotations

import os
import threading
import time
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from ..pipeline import appraise_references, search_and_appraise

STATIC = Path(__file__).parent / "static"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Limits:
    max_papers: int  # per request, for searches and pasted references
    per_minute: int  # requests per IP per minute; 0 = unlimited
    concurrent: int  # appraisals running at once; 0 = unlimited

    @classmethod
    def from_env(cls) -> Limits:
        public = os.environ.get("PUBMED_APPRAISER_PUBLIC", "").lower() in {"1", "true", "on", "yes"}
        return cls(
            max_papers=_env_int("PUBMED_APPRAISER_MAX_PAPERS", 20 if public else 50),
            per_minute=_env_int("PUBMED_APPRAISER_RATE_LIMIT", 20 if public else 0),
            concurrent=_env_int("PUBMED_APPRAISER_CONCURRENCY", 4 if public else 0),
        )


class RateLimiter:
    """Sliding one-minute window per client IP, in memory (one server process)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, ip: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits[ip]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:  # forget idle clients
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True


def _warm_up() -> None:
    """Load the embedding model now, not on the first visitor's request (it may download ~30 MB)."""
    from ..ml import embeddings

    try:
        embeddings.available()
    except Exception:  # noqa: BLE001 — a failed warm-up only means the first request is slower
        pass


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="pubmed-appraiser", lifespan=_lifespan)
LIMITS = Limits.from_env()
_rate = RateLimiter(LIMITS.per_minute)
_slots = threading.BoundedSemaphore(LIMITS.concurrent) if LIMITS.concurrent > 0 else None

# The paper's full text is an input, often hundreds of KB: browsers only need the verdict and its reasons.
_PUBLIC = {"paper": {"full_text"}}


def _public(appraisal) -> dict:
    return appraisal.model_dump(mode="json", exclude=_PUBLIC)


def _from_other_site(request: Request) -> bool:
    """A browser request made by some other website (it could spend this server's NCBI quota).

    Allowed: this server's own page, the browser extension, and non-browser clients (curl, scripts),
    which send no Sec-Fetch-Site header.
    """
    origin = request.headers.get("origin", "")
    if origin.startswith(("chrome-extension://", "moz-extension://")):
        return False
    return request.headers.get("sec-fetch-site", "none") not in {"same-origin", "none"}


@app.middleware("http")
async def _guard(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        if _from_other_site(request):
            return JSONResponse({"detail": "Requests from other websites are not accepted."}, status_code=403)
        ip = request.client.host if request.client else "unknown"
        if not _rate.allow(ip):
            return JSONResponse(
                {"detail": "Too many requests. Please wait a minute and try again."},
                status_code=429,
                headers={"Retry-After": "60"},
            )
    return await call_next(request)


@app.exception_handler(httpx.HTTPError)
async def _upstream_failed(_request: Request, exc: httpx.HTTPError):
    status = getattr(getattr(exc, "response", None), "status_code", None)
    what = f"answered {status}" if status else "did not answer in time"
    return JSONResponse({"detail": f"PubMed {what}. Please try again in a minute."}, status_code=502)


@app.exception_handler(ET.ParseError)
async def _bad_record(_request: Request, _exc: ET.ParseError):
    return JSONResponse({"detail": "PubMed sent a record that could not be read. Please try again."}, status_code=502)


class _Slot:
    """Hold one of the limited appraisal slots, or answer 503 straight away when all are busy."""

    def __enter__(self):
        if _slots is not None and not _slots.acquire(timeout=30):
            raise HTTPException(503, "The server is busy. Please try again in a minute.", {"Retry-After": "30"})

    def __exit__(self, *exc):
        if _slots is not None:
            _slots.release()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/limits")
def api_limits() -> dict:
    return {"max_papers": LIMITS.max_papers}


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=2, max_length=1000), limit: int = Query(10, ge=1), full_text: bool = True
):
    if not q.strip():
        raise HTTPException(400, "Type something to search for.")
    with _Slot():
        results = search_and_appraise(q, limit=min(limit, LIMITS.max_papers), full_text=full_text)
    results.sort(key=lambda a: (-a.verdict.rank, -a.quality_score))
    return [_public(a) for a in results]


@app.get("/api/appraise")
def api_appraise(refs: str = Query(..., min_length=1, max_length=20_000), full_text: bool = True):
    """Appraise pasted PubMed / PMC / DOI links or PMIDs."""
    with _Slot():
        results, problems = appraise_references(refs, full_text=full_text, max_refs=LIMITS.max_papers)
    if not results and problems:
        raise HTTPException(400, " · ".join(problems))
    return {"results": [_public(a) for a in results], "problems": problems}
