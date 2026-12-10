"""Turn whatever the user pastes into PubMed IDs.

Accepted, one or many (separated by spaces, commas or new lines):
  https://pubmed.ncbi.nlm.nih.gov/31043513/       PubMed link
  https://www.ncbi.nlm.nih.gov/pubmed/31043513     old PubMed link
  https://pmc.ncbi.nlm.nih.gov/articles/PMC6521546/  PMC link (also /pmc/articles/ and Europe PMC)
  https://doi.org/10.1056/NEJMoa1800722            DOI link, or a bare DOI
  31043513, PMID: 31043513, PMC6521546
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import unquote

from .pubmed import NCBIClient


@dataclass(frozen=True)
class Ref:
    kind: str  # "pmid" | "pmcid" | "doi"
    value: str
    raw: str


_PMID_URL = re.compile(
    r"(?:pubmed\.ncbi\.nlm\.nih\.gov/|ncbi\.nlm\.nih\.gov/pubmed/|europepmc\.org/(?:abstract|article)/MED/)(\d{1,9})",
    re.IGNORECASE,
)
_PMC = re.compile(r"\b(PMC\d{1,9})\b", re.IGNORECASE)
# Old-style (SICI) DOIs contain ';' and '<>', e.g. 10.1002/(SICI)1097-0258(19980430)17:8<857::AID-SIM777>3.0.CO;2-E
_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"]+)", re.IGNORECASE)
# A bare number is a PMID only from 5 digits up: shorter ones in a pasted citation are years, volumes or pages
# ("Lancet 2018;392:1015-26"). Any length works with the "PMID" label.
_PMID = re.compile(r"^(?:PMID:?\s*(\d{1,9})|(\d{5,9}))$", re.IGNORECASE)


def parse_reference(token: str) -> Ref | None:
    raw = token.strip().strip(".,;()[]<>\"'")
    if not raw:
        return None
    if m := _PMID_URL.search(raw):
        return Ref("pmid", m.group(1), raw)
    if m := _PMC.search(raw):
        return Ref("pmcid", m.group(1).upper(), raw)
    if m := _DOI.search(unquote(raw)):
        doi = m.group(1).rstrip(".,;/>")
        if doi.endswith(")") and doi.count(")") > doi.count("("):
            doi = doi[:-1]
        doi = re.sub(r"/(?:full|abstract|pdf|epdf)$", "", doi, flags=re.IGNORECASE)
        return Ref("doi", doi, raw)
    if m := _PMID.match(raw):
        return Ref("pmid", m.group(1) or m.group(2), raw)
    return None


def split_references(text: str) -> list[str]:
    # "PMID: 123" should stay one token.
    text = re.sub(r"(?i)\bPMID:\s+", "PMID:", text)
    tokens = []
    for chunk in text.split():
        # A DOI may contain ';' (SICI DOIs), so it is split on whitespace only.
        tokens += [chunk] if _DOI.search(unquote(chunk)) else re.split(r"[,;]+", chunk)
    return [t for t in tokens if t]


def parse_references(text: str) -> tuple[list[Ref], list[str]]:
    """(recognised references, tokens that were not understood)."""
    refs, bad = [], []
    for tok in split_references(text):
        ref = parse_reference(tok)
        (refs.append(ref) if ref else bad.append(tok))
    return refs, bad


def resolve(refs: list[Ref], ncbi: NCBIClient) -> tuple[list[str], list[str]]:
    """PMIDs in input order (deduplicated), plus references PubMed could not find."""
    pmids: list[str] = []
    missing: list[str] = []
    for ref in refs:
        if ref.kind == "pmid":
            found = [ref.value]
        elif ref.kind == "pmcid":
            found = ncbi.search(f"{ref.value}[pmcid]", retmax=1)
        else:
            found = ncbi.search(f'"{ref.value}"[doi]', retmax=1)
        if not found:
            missing.append(ref.raw)
        elif found[0] not in pmids:
            pmids.append(found[0])
    return pmids, missing
