"""Clients for NCBI E-utilities (PubMed + PMC) and NIH iCite.

All endpoints are free. NCBI allows 3 requests/s without an API key (10/s with
one); set NCBI_API_KEY in the environment to use a key. No personal data is sent.
"""

from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable

import httpx

from .models import CitationMetrics, Paper

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ICITE = "https://icite.od.nih.gov/api/pubs"
TOOL_NAME = "pubmed-appraiser"


class NCBIClient:
    def __init__(self, timeout: float = 30.0, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("NCBI_API_KEY")
        self._min_interval = 0.11 if self.api_key else 0.35
        self._last = 0.0
        self._http = httpx.Client(timeout=timeout, headers={"User-Agent": TOOL_NAME})

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> NCBIClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- low level -----------------------------------------------------------
    def _get(self, url: str, params: dict) -> httpx.Response:
        params = {**params, "tool": TOOL_NAME}
        if self.api_key:
            params["api_key"] = self.api_key
        for attempt in range(4):
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            resp = self._http.get(url, params=params)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        resp.raise_for_status()
        return resp

    # -- PubMed --------------------------------------------------------------
    def search(self, query: str, retmax: int = 20, sort: str = "relevance") -> list[str]:
        """PMIDs for a query; sort is "relevance" (best match) or "pub_date" (newest)."""
        resp = self._get(
            f"{EUTILS}/esearch.fcgi",
            {"db": "pubmed", "term": query, "retmax": retmax, "retmode": "json", "sort": sort},
        )
        return resp.json()["esearchresult"]["idlist"]

    def fetch(self, pmids: Iterable[str], with_full_text: bool = True) -> list[Paper]:
        pmids = [p.strip() for p in pmids if p.strip()]
        papers: list[Paper] = []
        for i in range(0, len(pmids), 200):
            chunk = pmids[i : i + 200]
            resp = self._get(
                f"{EUTILS}/efetch.fcgi",
                {"db": "pubmed", "id": ",".join(chunk), "retmode": "xml"},
            )
            papers.extend(parse_pubmed_xml(resp.text))
        if with_full_text:
            for paper in papers:
                if paper.pmcid:
                    paper.full_text = self.fetch_pmc_body(paper.pmcid)
        return papers

    def fetch_pmc_body(self, pmcid: str) -> str | None:
        """Open-access full text from PMC (JATS XML). Returns None if unavailable."""
        try:
            resp = self._get(
                f"{EUTILS}/efetch.fcgi",
                {"db": "pmc", "id": pmcid.removeprefix("PMC"), "retmode": "xml"},
            )
        except httpx.HTTPError:
            return None
        return parse_pmc_body(resp.text)

    # -- iCite ---------------------------------------------------------------
    def citation_metrics(self, pmids: list[str]) -> dict[str, CitationMetrics]:
        try:
            resp = self._http.get(ICITE, params={"pmids": ",".join(pmids)})
            resp.raise_for_status()
        except httpx.HTTPError:
            return {}
        out: dict[str, CitationMetrics] = {}
        for row in resp.json().get("data", []):
            out[str(row.get("pmid"))] = CitationMetrics(
                citation_count=row.get("citation_count"),
                relative_citation_ratio=row.get("relative_citation_ratio"),
                nih_percentile=row.get("nih_percentile"),
                is_clinical=row.get("is_clinical"),
            )
        return out


# -- XML parsing (pure functions, unit-tested against fixtures) ---------------


def _text(el: ET.Element | None) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def parse_pubmed_xml(xml: str) -> list[Paper]:
    root = ET.fromstring(xml)
    papers = []
    for art in root.iter("PubmedArticle"):
        cit = art.find("MedlineCitation")
        if cit is None:
            continue
        pmid = _text(cit.find("PMID"))
        article = cit.find("Article")
        title = _text(article.find("ArticleTitle")) if article is not None else ""

        parts = []
        if article is not None:
            for ab in article.findall("Abstract/AbstractText"):
                label = ab.get("Label")
                body = _text(ab)
                parts.append(f"{label}: {body}" if label else body)
        abstract = "\n".join(parts)

        journal = _text(article.find("Journal/Title")) if article is not None else ""
        year = None
        if article is not None:
            y = _text(article.find("Journal/JournalIssue/PubDate/Year")) or _text(
                article.find("Journal/JournalIssue/PubDate/MedlineDate")
            )
            m = re.search(r"\d{4}", y)
            year = int(m.group()) if m else None

        pub_types = (
            [_text(pt) for pt in article.findall("PublicationTypeList/PublicationType")] if article is not None else []
        )
        mesh = [_text(d) for d in cit.findall("MeshHeadingList/MeshHeading/DescriptorName")]

        doi = pmcid = None
        for aid in art.findall("PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = _text(aid)
            elif aid.get("IdType") == "pmc":
                pmcid = _text(aid)

        trial_ids = [
            _text(acc)
            for bank in (article.findall("DataBankList/DataBank") if article is not None else [])
            if _text(bank.find("DataBankName")) == "ClinicalTrials.gov"
            for acc in bank.findall("AccessionNumberList/AccessionNumber")
        ]
        for nct in re.findall(r"\bNCT\d{8}\b", abstract):
            if nct not in trial_ids:
                trial_ids.append(nct)

        ref_types = {cc.get("RefType") for cc in cit.findall("CommentsCorrectionsList/CommentsCorrections")}
        retracted = "Retracted Publication" in pub_types or "RetractionIn" in ref_types
        concern = "ExpressionOfConcernIn" in ref_types

        papers.append(
            Paper(
                pmid=pmid,
                title=title,
                abstract=abstract,
                journal=journal,
                year=year,
                doi=doi,
                pmcid=pmcid,
                publication_types=pub_types,
                mesh_terms=mesh,
                retracted=retracted,
                has_expression_of_concern=concern,
                trial_ids=trial_ids,
            )
        )
    return papers


_SKIP_SECTIONS = {"ref-list", "ack", "fn-group", "app-group"}


def parse_pmc_body(xml: str) -> str | None:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return None
    body = root.find(".//body")
    if body is None:
        return None
    chunks: list[str] = []

    def walk(el: ET.Element) -> None:
        if el.tag in _SKIP_SECTIONS:
            return
        if el.tag in {"p", "title", "caption"}:
            txt = " ".join(_text(el).split())
            if txt:
                chunks.append(txt)
            return
        for child in el:
            walk(child)

    walk(body)
    # Funding / COI / data availability often live in <back> but outside the ref list.
    back = root.find(".//back")
    if back is not None:
        for child in back:
            walk(child)
    return "\n".join(chunks) or None
