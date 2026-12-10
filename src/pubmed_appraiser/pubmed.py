"""Clients for NCBI E-utilities (PubMed + PMC) and NIH iCite.

All endpoints are free. NCBI allows 3 requests/s without an API key (10/s with
one); set NCBI_API_KEY in the environment to use a key. The limit is shared by every
client in the process, so a server answering several users at once stays within it.
NCBI asks tools to send a contact email: set NCBI_EMAIL to send one. No other
personal data is sent.
"""

from __future__ import annotations

import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable

import httpx

from . import cache as http_cache
from .models import CitationMetrics, CitedSentence, Paper, Reference

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ICITE = "https://icite.od.nih.gov/api/pubs"
TOOL_NAME = "pubmed-appraiser"


class Throttle:
    """At most one request per `interval` seconds across all threads (NCBI's limit is per IP, not per client)."""

    def __init__(self, interval: float):
        self.interval = interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self, interval: float | None = None) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + (self.interval if interval is None else interval)
        if start > now:
            time.sleep(start - now)


NCBI_THROTTLE = Throttle(0.35)
ICITE_THROTTLE = Throttle(0.2)


class NCBIClient:
    def __init__(self, timeout: float = 30.0, api_key: str | None = None, cache: http_cache.HttpCache | None = None):
        self.api_key = api_key or os.environ.get("NCBI_API_KEY")
        self._cache = cache if cache is not None else (http_cache.HttpCache() if http_cache.enabled() else None)
        self._min_interval = 0.11 if self.api_key else 0.35
        self.email = os.environ.get("NCBI_EMAIL")
        self._http = httpx.Client(timeout=timeout, headers={"User-Agent": TOOL_NAME})

    def close(self) -> None:
        self._http.close()
        if self._cache is not None:
            self._cache.close()

    def _cached(self, url: str, params: dict) -> tuple[str | None, httpx.Response | None]:
        if self._cache is None:
            return None, None
        key = http_cache.make_key(url, params)
        body = self._cache.get(key)
        if body is None:
            return key, None
        return key, httpx.Response(200, text=body, request=httpx.Request("GET", url))

    def _store(self, key: str | None, url: str, params: dict, resp: httpx.Response) -> None:
        if key is not None and self._cache is not None and resp.status_code == 200:
            self._cache.put(key, resp.text, http_cache.ttl_for(url, params))

    def __enter__(self) -> NCBIClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- low level -----------------------------------------------------------
    def _get(self, url: str, params: dict) -> httpx.Response:
        key, hit = self._cached(url, params)
        if hit is not None:
            return hit
        params = {**params, "tool": TOOL_NAME}
        if self.api_key:
            params["api_key"] = self.api_key
        if self.email:
            params["email"] = self.email
        for attempt in range(4):
            NCBI_THROTTLE.wait(self._min_interval)
            resp = self._http.get(url, params=params)
            # NCBI sometimes answers 400 under load ("backend failed"), so a 400 is retried once; a second is real.
            transient = resp.status_code == 429 or resp.status_code >= 500 or (resp.status_code == 400 and attempt == 0)
            if transient and attempt < 3:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            self._store(key, url, params, resp)
            return resp
        raise AssertionError("unreachable")  # the last attempt returns or raises

    # -- PubMed --------------------------------------------------------------
    def search(self, query: str, retmax: int = 20, sort: str = "relevance") -> list[str]:
        """PMIDs for a query; sort is "relevance" (best match) or "pub_date" (newest)."""
        resp = self._get(
            f"{EUTILS}/esearch.fcgi",
            {"db": "pubmed", "term": query, "retmax": retmax, "retmode": "json", "sort": sort},
        )
        # A malformed query gets an "ERROR" reply without an idlist: that's no results, not a crash.
        return resp.json().get("esearchresult", {}).get("idlist", [])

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
                    xml = self.fetch_pmc_xml(paper.pmcid)
                    if xml:
                        paper.full_text = parse_pmc_body(xml)
                        paper.references, paper.cited_sentences = parse_pmc_citations(xml)
        return papers

    def fetch_pmc_xml(self, pmcid: str) -> str | None:
        """Open-access full text from PMC (JATS XML). Returns None if unavailable."""
        try:
            resp = self._get(
                f"{EUTILS}/efetch.fcgi",
                {"db": "pmc", "id": pmcid.removeprefix("PMC"), "retmode": "xml"},
            )
        except httpx.HTTPError:
            return None
        return resp.text

    def fetch_pmc_body(self, pmcid: str) -> str | None:
        xml = self.fetch_pmc_xml(pmcid)
        return parse_pmc_body(xml) if xml else None

    # -- iCite ---------------------------------------------------------------
    def citation_metrics(self, pmids: list[str]) -> dict[str, CitationMetrics]:
        params = {"pmids": ",".join(pmids)}
        key, resp = self._cached(ICITE, params)
        if resp is None:
            try:
                ICITE_THROTTLE.wait()
                resp = self._http.get(ICITE, params=params)
                resp.raise_for_status()
            except httpx.HTTPError:
                return {}
            self._store(key, ICITE, params, resp)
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

        reference_pmids = [
            _text(aid)
            for aid in art.findall("PubmedData/ReferenceList/Reference/ArticleIdList/ArticleId")
            if aid.get("IdType") == "pubmed" and _text(aid)
        ]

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
                reference_pmids=list(dict.fromkeys(reference_pmids)),
            )
        )
    return papers


_EFFECT_HEADER = re.compile(
    r"\b(?:a?HR|a?OR|a?RR|IRR|MD|SMD|RD|hazard|odds|risk|rate ratio|ratio|difference|effect|estimate|β|beta|"
    r"95\s?%\s?CI|confidence)\b",
    re.IGNORECASE,
)
_CI_IN_HEADER = re.compile(r"95\s?%\s?(?:CI|confidence interval|CrI)", re.IGNORECASE)


def _cells(row: ET.Element) -> list[str]:
    out = []
    for c in row:
        if c.tag in {"td", "th"}:
            span = int(c.get("colspan", "1") or 1)
            out += [" ".join(_text(c).split())] * max(span, 1)
    return out


def table_lines(wrap: ET.Element) -> list[str]:
    """Turn a JATS table into one readable sentence per effect cell, e.g.
    'All-cause mortality (Table 2): HR (95% CI): 0.75 (0.60-0.94).' so the effect extractor can read it."""
    label = " ".join(_text(wrap.find("label")).split()) or "Table"
    caption = " ".join(_text(wrap.find("caption")).split())
    lines = [f"{label}. {caption.rstrip('.')}."] if caption else []
    table = wrap.find(".//table")
    if table is None:
        return lines
    head_rows = table.findall("./thead/tr")
    body_rows = table.findall("./tbody/tr") or table.findall("./tr")
    if not head_rows and body_rows:
        head_rows, body_rows = body_rows[:1], body_rows[1:]
    if not head_rows:
        return lines
    # Join multi-row headers column by column ("HR" over "(95% CI)" -> "HR (95% CI)").
    headers: list[str] = []
    for hr in head_rows:
        for i, h in enumerate(_cells(hr)):
            if i >= len(headers):
                headers.append(h)
            elif h and h not in headers[i]:
                headers[i] = f"{headers[i]} {h}".strip()
    effect_cols = [i for i, h in enumerate(headers) if i > 0 and _EFFECT_HEADER.search(h)]
    # An estimate column immediately followed by its own "95% CI" column: read them as one ("2.2" + "0.87 to 5.72").
    ci_partner = {
        i: i + 1
        for i in effect_cols
        if i + 1 < len(headers) and _CI_IN_HEADER.search(headers[i + 1]) and not _CI_IN_HEADER.search(headers[i])
    }
    effect_cols = [i for i in effect_cols if i not in ci_partner.values()]
    p_cols = [
        i for i, h in enumerate(headers) if i > 0 and re.fullmatch(r"\s*[pP](?:[ -]?values?)?\s*[a-z*†‡§]?\s*", h)
    ]
    primary_table = bool(re.search(r"primary (?:outcome|end ?point)", caption, re.IGNORECASE))
    for row in body_rows:
        cells = _cells(row)
        if len(cells) < 2 or not cells[0]:
            continue
        name = cells[0].rstrip(":")
        tag = f"primary outcome, {label}" if primary_table and row is body_rows[0] else label
        for i in p_cols:
            if i < len(cells) and re.fullmatch(r"\s*[<>≤=]?\s*0?\.\d+\s*[a-z*†‡§]?\s*", cells[i]):
                v = cells[i].strip().rstrip("*†‡§abcdefg ")
                op = "" if v[:1] in "<>≤=" else "= "
                lines.append(f"{name} ({tag}): p {op}{v}.")
        for i in effect_cols:
            if i >= len(cells) or not re.search(r"\d", cells[i]):
                continue
            cell = cells[i]
            if i in ci_partner and ci_partner[i] < len(cells) and re.search(r"\d", cells[ci_partner[i]]):
                cell = f"{cell} ({cells[ci_partner[i]].strip('()[] ')})"
            header = headers[i]
            if not _CI_IN_HEADER.search(header) and not _CI_IN_HEADER.search(cells[i]):
                header = f"{header} (95% CI)"  # most effect columns report 95% CIs; the extractor needs the cue
            lines.append(f"{name} ({tag}): {header}: {cell}.")
    return lines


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
        if el.tag == "table-wrap":
            chunks.extend(table_lines(el))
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


# -- citations: which sentence cites which reference ---------------------------------

_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_MARK = "\u0000{}\u0000"  # placeholder for a citation inside paragraph text
_RANGE = re.compile(r"^\s*[\u2013\u2014-]\s*$")


def parse_pmc_citations(xml: str) -> tuple[list[Reference], list[CitedSentence]]:
    """The reference list (with PMIDs where given) and every body sentence that cites something.

    Citation ranges like "[3–7]" are two links with a dash between them; the references in
    between are filled in from the reference-list order.
    """
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return [], []
    refs: list[Reference] = []
    for ref in root.iter("ref"):
        key = ref.get("id")
        if not key:
            continue
        pmid = None
        for pid in ref.iter("pub-id"):
            if pid.get("pub-id-type") == "pmid" and _text(pid).isdigit():
                pmid = _text(pid)
                break
        refs.append(Reference(key=key, pmid=pmid, label=_text(ref.find("label"))))
    order = {r.key: i for i, r in enumerate(refs)}

    body = root.find(".//body")
    if body is None or not refs:
        return refs, []
    sentences: list[CitedSentence] = []
    for para, p in enumerate(body.iter("p")):
        if any(p is t for t in p.iter("table-wrap")):
            continue
        parts: list[str] = []
        cites: list[list[str]] = []

        def walk(el: ET.Element, parts: list[str] = parts, cites: list[list[str]] = cites) -> None:
            if el.text:
                parts.append(el.text)
            for child in el:
                if child.tag == "xref" and child.get("ref-type") == "bibr":
                    keys = (child.get("rid") or "").split()
                    # "[3–7]": a dash between this link and the previous one means a range.
                    if cites and parts and _RANGE.match(parts[-1].split(_MARK.format(len(cites) - 1))[-1]):
                        a, b = order.get(cites[-1][-1]), order.get(keys[0]) if keys else None
                        if a is not None and b is not None and b > a + 1:
                            keys = [r.key for r in refs[a + 1 : b]] + keys
                    parts.append(_MARK.format(len(cites)))
                    cites.append(keys)
                elif child.tag in {"table-wrap", "fig", "disp-formula"}:
                    pass
                else:
                    walk(child)
                if child.tail:
                    parts.append(child.tail)

        walk(p)
        text = " ".join("".join(parts).split())
        for sent in _SENT_END.split(text):
            found = [int(i) for i in re.findall("\u0000(\\d+)\u0000", sent)]
            keys = list(dict.fromkeys(k for i in found for k in cites[i] if k in order))
            clean = re.sub("\u0000\\d+\u0000", "", sent)
            clean = re.sub(r"\s*[\[(][\s,;\u2013\u2014-]*[\])]", "", clean)  # empty "[ , ]" left by citations
            clean = " ".join(clean.split())
            if keys and len(clean) > 20:
                sentences.append(CitedSentence(text=clean, keys=keys, paragraph=para))
    return refs, sentences
