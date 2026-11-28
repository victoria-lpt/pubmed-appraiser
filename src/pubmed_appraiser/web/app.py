"""Small FastAPI app: search PubMed or paste links/PMIDs, see verdicts."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from ..pipeline import appraise_references, search_and_appraise

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="pubmed-appraiser")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/search")
def api_search(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=50), full_text: bool = True):
    results = search_and_appraise(q, limit=limit, full_text=full_text)
    results.sort(key=lambda a: (-a.verdict.rank, -a.quality_score))
    return [a.model_dump(mode="json") for a in results]


@app.get("/api/appraise")
def api_appraise(refs: str = Query(..., min_length=1, max_length=20_000), full_text: bool = True):
    """Appraise pasted PubMed / PMC / DOI links or PMIDs."""
    results, problems = appraise_references(refs, full_text=full_text)
    if not results and problems:
        raise HTTPException(400, " · ".join(problems))
    return {"results": [a.model_dump(mode="json") for a in results], "problems": problems}
