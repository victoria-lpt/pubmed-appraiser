"""What does a narrative review's conclusion stand on?

A narrative review has no results of its own: each claim is only as strong as the
studies cited for it. So instead of scoring the review like a trial we:

1. take its reference list (PubMed IDs from the PMC full text, or PubMed's own
   reference list when there is no free full text);
2. fetch the cited papers and run each through the study-type classifier, so we
   can say what the review stands on (meta-analyses, trials, cohorts, lab work);
3. split the conclusion into separate claims ("supports hydration", "boosts mental
   acuity", …), find the review's own sentences that make each point (closest in
   meaning, with the local biomedical embeddings) and collect what *those*
   sentences cite;
4. grade each claim by the best evidence behind it, and the review by its claims.

On top of that, a few checks adapted from SANRA (Baethge et al., 2019), a published
scale for the quality of narrative reviews: stated aims, a described literature
search, discussion of the level of evidence, and how up to date the sources are.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Callable

from ..claims import _ASSOCIATION, _EFFECT, _HEDGE, _NO_EFFECT
from ..models import (
    CitedStudy,
    Claim,
    ClaimSupport,
    Finding,
    Paper,
    ReviewEvidence,
    StudyDesign,
    Verdict,
)

GROUPS = {
    StudyDesign.META_ANALYSIS: "Meta-analyses & systematic reviews",
    StudyDesign.SYSTEMATIC_REVIEW: "Meta-analyses & systematic reviews",
    StudyDesign.RCT: "Randomised trials",
    StudyDesign.NON_RANDOMISED_TRIAL: "Non-randomised trials",
    StudyDesign.COHORT: "Cohort & case-control studies",
    StudyDesign.CASE_CONTROL: "Cohort & case-control studies",
    StudyDesign.CROSS_SECTIONAL: "Cross-sectional studies",
    StudyDesign.MENDELIAN_RANDOMISATION: "Mendelian randomisation studies",
    StudyDesign.DIAGNOSTIC_ACCURACY: "Diagnostic accuracy studies",
    StudyDesign.CASE_REPORT: "Case reports",
    StudyDesign.NARRATIVE_REVIEW: "Other reviews & opinion",
    StudyDesign.PRECLINICAL: "Lab & animal studies",
    StudyDesign.OTHER: "Other / unclassified",
}
GROUP_ORDER = list(dict.fromkeys(GROUPS.values()))

STRENGTH_LABEL = {
    "strong": "Strong",
    "moderate": "Moderate",
    "weak": "Weak",
    "lab": "Lab / animal only",
    "none": "No cited study found",
}
_TIER = {"strong": 3, "moderate": 2, "weak": 1, "lab": 0, "none": 0}

# A review sentence's match score for a claim: cosine similarity (static PubMedBERT embeddings)
# plus WORD_BONUS per shared distinctive word (up to 3). Short claims get low cosines with static
# embeddings, so the shared words carry them; MATCH_MARGIN keeps only sentences close to the best.
# Set by reading the matches on six open-access narrative reviews (see tests/test_review_evidence.py).
MATCH_SCORE = 0.5
WORD_BONUS = 0.15
MATCH_MARGIN = 0.15
MAX_SENTENCES_PER_CLAIM = 3
MAX_CITED = int(os.environ.get("PUBMED_APPRAISER_MAX_CITED", 400))  # cited papers fetched per review

_TRIALS = re.compile(r"randomi[sz]ed (?:controlled |clinical )?trials?|\bRCTs?\b", re.IGNORECASE)
_OBSERVATIONAL = re.compile(
    r"\bcohort|observational|case[- ]control|prospective (?:studies|cohort)|cross[- ]sectional|"
    r"population[- ]based studies",
    re.IGNORECASE,
)
_FUTURE = re.compile(
    r"\b(?:future|further|more|additional|larger) (?:research|studies|trials|work|investigation)|"
    r"\bshould focus\b|\bare needed\b|\bis needed\b|\b(?:are|is) necessary\b|\bwarrant|"
    r"\bwill (?:unravel|help|enable|allow|lead|improve|provide)\b|\brequires? (?:validation|confirmation|further)|"
    r"\bremains? (?:to be|unclear|unknown)",
    re.IGNORECASE,
)
_ABOUT_REVIEW = re.compile(
    r"\b(?:this|the present|our|the current) (?:narrative |comprehensive )?(?:review|article|paper|work)\b|"
    r"\b(?:intention|aim|purpose|objective) of\b|\bin this review\b",
    re.IGNORECASE,
)
_CLAIM_CUE = re.compile("|".join(f"(?:{rx.pattern})" for rx in (_NO_EFFECT, _ASSOCIATION, _EFFECT)), re.IGNORECASE)


def pooled_design(abstract: str) -> str | None:
    """Does a meta-analysis pool trials or observational studies? Matters for cause-and-effect claims."""
    trials, obs = bool(_TRIALS.search(abstract)), bool(_OBSERVATIONAL.search(abstract))
    if trials and not obs:
        return "trials"
    if obs and not trials:
        return "observational"
    return None


def profile_studies(papers: list[Paper], classify: Callable) -> dict[str, CitedStudy]:
    out = {}
    for p in papers:
        d = classify(p).design
        out[p.pmid] = CitedStudy(
            pmid=p.pmid,
            title=p.title,
            year=p.year,
            design=d,
            group=GROUPS[d],
            pooled=pooled_design(p.abstract)
            if d in (StudyDesign.META_ANALYSIS, StudyDesign.SYSTEMATIC_REVIEW)
            else None,
            retracted=p.retracted,
        )
    return out


# -- claims -------------------------------------------------------------------------


def split_claims(conclusion: str) -> list[tuple[str, bool]]:
    """Separate claims in a conclusion, each with whether it is worded cautiously.

    "Coffee affects well-being: it supports hydration, boosts mental acuity, and may aid
    recovery" -> [("supports hydration", False), ("boosts mental acuity", False),
    ("may aid recovery", True)]. Pieces without a claim word are joined to the one before;
    calls for future research are dropped.
    """
    claims: list[tuple[str, bool]] = []
    # Sentences, and numbered points ("…live cells.10) Preclinical…"; not "1.2–3.4) and").
    for sentence in re.split(
        r"(?<=[.!?;])\s+|(?<=[a-z\]][.;])\s*\d{1,2}\)\s*|^\d{1,2}\)\s*", " ".join(conclusion.split())
    ):
        if not sentence or _ABOUT_REVIEW.search(sentence):
            continue
        if _FUTURE.search(sentence) and not _CLAIM_CUE.search(sentence.split(",")[0]):
            continue
        head, sep, tail = sentence.partition(":")
        pieces = [head] if not sep else ([head] if _CLAIM_CUE.search(head) and not tail else [])
        if sep:
            pieces += re.split(r",\s*(?:and |or )?|;\s*|\s+and (?=\w+s\b|may\b|might\b|could\b|can\b)", tail)
        else:
            pieces = re.split(r",\s*(?:and |or )?(?=(?:it |they |this )?(?:may |might |could |can )?\w+s\b)", head)
        merged: list[str] = []
        for piece in (p.strip(" .,;") for p in pieces):
            if not piece:
                continue
            if merged and not _CLAIM_CUE.search(piece):
                merged[-1] = f"{merged[-1]}, {piece}"
            else:
                merged.append(piece)
        for piece in merged:
            if _CLAIM_CUE.search(piece) and not _FUTURE.search(piece) and len(piece) > 8:
                claims.append((piece, bool(_HEDGE.search(piece))))
    return claims[:8]


_STOP = {"which", "their", "these", "there", "about", "while", "other", "found", "shown", "study", "studies"}


def _words(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]{4,}", text.lower())} - _STOP


def match_sentences(claim: str, sentences: list[str], context: str, paragraphs: list[int] | None = None) -> list[int]:
    """Indices of the review sentences that make the same point as `claim`.

    Each sentence scores its closeness in meaning plus a bonus for every distinctive word it
    shares with the claim ("hydration", "acuity"; not the review's topic word, which is
    everywhere, nor claim verbs like "enhances"). Only sentences sharing a word and scoring
    near the best one are kept, at most three. Their immediate neighbours in the same
    paragraph come along: reviews often state a point and cite the trial in the next sentence.
    """
    from .effects import _rank_by_meaning

    if not sentences:
        return []
    bags = [_words(s) for s in sentences]
    df = Counter(w for b in bags for w in b)
    common = {w for w, n in df.items() if n > max(3, 0.15 * len(sentences))}
    key_words = _words(_CLAIM_CUE.sub(" ", _HEDGE.sub(" ", claim))) - common
    if not key_words:
        return []
    ranked = _rank_by_meaning(claim, sentences, context)
    sims = dict(ranked) if ranked is not None else {}

    def score(i: int) -> float:
        shared = len(key_words & bags[i])
        if not sims:  # no embeddings: share of the claim's topic words
            return shared / len(key_words) if shared >= min(2, len(key_words)) else 0.0
        return sims[i] + WORD_BONUS * min(shared, 3) if shared else 0.0

    scores = {i: score(i) for i in range(len(sentences))}
    best = max(scores.values())
    if best < MATCH_SCORE:
        return []
    hits = sorted(
        (i for i, v in scores.items() if v >= max(MATCH_SCORE, best - MATCH_MARGIN)), key=lambda i: -scores[i]
    )
    hits = hits[:MAX_SENTENCES_PER_CLAIM]
    if paragraphs:
        for i in list(hits[:2]):
            for j in (i - 1, i + 1):
                if 0 <= j < len(sentences) and paragraphs[j] == paragraphs[i] and j not in hits:
                    hits.append(j)
    return hits  # best match first, neighbours last


def _count_phrase(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def describe(studies: list[CitedStudy]) -> str:
    """'1 meta-analysis of trials, 2 randomised trials and 3 cohort studies'."""
    c = Counter()
    for s in studies:
        if s.design in (StudyDesign.META_ANALYSIS, StudyDesign.SYSTEMATIC_REVIEW):
            key = {"trials": "ma_trials", "observational": "ma_obs"}.get(s.pooled or "", "ma")
        else:
            key = s.design.value
        c[key] += 1
    names = {
        "ma_trials": ("meta-analysis of trials", "meta-analyses of trials"),
        "ma_obs": ("meta-analysis of observational studies", "meta-analyses of observational studies"),
        "ma": ("meta-analysis or systematic review", "meta-analyses or systematic reviews"),
        "rct": ("randomised trial", "randomised trials"),
        "non_randomised_trial": ("non-randomised trial", "non-randomised trials"),
        "cohort": ("cohort study", "cohort studies"),
        "case_control": ("case-control study", "case-control studies"),
        "cross_sectional": ("cross-sectional study", "cross-sectional studies"),
        "case_report": ("case report", "case reports"),
        "mendelian_randomisation": ("Mendelian randomisation study", "Mendelian randomisation studies"),
        "diagnostic_accuracy": ("diagnostic accuracy study", "diagnostic accuracy studies"),
        "narrative_review": ("other review", "other reviews"),
        "preclinical": ("lab or animal study", "lab or animal studies"),
        "other": ("other paper", "other papers"),
    }
    parts = [_count_phrase(c[k], *names[k]) for k in names if c[k]]
    if not parts:
        return "nothing we could identify"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def grade(studies: list[CitedStudy], causal: bool) -> str:
    """The best evidence behind one claim. For cause-and-effect claims, only trials (or
    meta-analyses of trials) count as strong; for links, good observational evidence does."""
    if not studies:
        return "none"
    d = Counter(s.design for s in studies if not s.retracted)
    ma = [s for s in studies if s.design in (StudyDesign.META_ANALYSIS, StudyDesign.SYSTEMATIC_REVIEW)]
    trials = d[StudyDesign.RCT]
    if causal:
        if any(s.pooled == "trials" for s in ma) or trials >= 2:
            return "strong"
        if ma or trials or d[StudyDesign.NON_RANDOMISED_TRIAL] or d[StudyDesign.MENDELIAN_RANDOMISATION]:
            return "moderate"
    else:
        if ma or trials >= 2 or d[StudyDesign.COHORT] >= 2:
            return "strong"
        if (
            trials
            or d[StudyDesign.COHORT]
            or d[StudyDesign.CASE_CONTROL]
            or d[StudyDesign.NON_RANDOMISED_TRIAL]
            or d[StudyDesign.MENDELIAN_RANDOMISATION]
            or d[StudyDesign.DIAGNOSTIC_ACCURACY]
        ):
            return "moderate"
    human = sum(n for k, n in d.items() if k not in (StudyDesign.PRECLINICAL,))
    return "weak" if human else "lab"


def _claim_is_causal(text: str) -> bool:
    return bool(_EFFECT.search(text)) and not _ASSOCIATION.search(text)


# -- SANRA-style reporting checks --------------------------------------------------

_AIMS = re.compile(
    r"\b(?:this|the present|our|the current) (?:narrative |comprehensive |brief )?review "
    r"(?:aims?|seeks?|sets? out|summari[sz]es|examines|explores|discusses|provides|focuses|describes|highlights)|"
    r"\b(?:aim|objective|purpose|goal)s? of (?:this|the present|our) (?:narrative )?review\b|"
    r"\bin this (?:narrative )?review,? we\b|\bwe (?:review|summari[sz]e)\b",
    re.IGNORECASE,
)
_SEARCH = re.compile(
    r"(?:searched|search(?:es)? (?:of|in|was|were)|literature search|databases?)[^.]{0,100}"
    r"(?:MEDLINE|PubMed|Embase|Cochrane|Web of Science|Scopus|CINAHL|PsycINFO|Google Scholar)|"
    r"search (?:terms|strategy|string)|keywords? (?:used|included)",
    re.IGNORECASE,
)
_EVIDENCE_TALK = re.compile(
    r"level of evidence|quality of (?:the )?evidence|certainty of (?:the )?evidence|"
    r"observational (?:nature|design|studies (?:cannot|can ?not|do not))|(?:residual |unmeasured )?confounding|"
    r"reverse causation|causal(?:ity| relationship| inference)|Mendelian randomi[sz]ation|"
    r"randomi[sz]ed (?:controlled )?trials? (?:are|is) (?:needed|lacking|limited|scarce)",
    re.IGNORECASE,
)


def reporting_findings(paper: Paper, years: list[int]) -> list[Finding]:
    text = f"{paper.abstract}\n{paper.full_text or ''}"
    out = []
    if _AIMS.search(text):
        out.append(Finding(text="States what the review sets out to cover.", polarity="strength", source="SANRA"))
    if m := _SEARCH.search(text):
        out.append(
            Finding(
                text=f"Describes how it searched for studies (“{m.group(0)[:80]}”).",
                polarity="strength",
                source="SANRA",
            )
        )
    else:
        out.append(
            Finding(
                text="Doesn't say how studies were found, so the authors may have chosen ones that fit their view.",
                polarity="concern",
                source="SANRA",
            )
        )
    if m := _EVIDENCE_TALK.search(text):
        out.append(
            Finding(text=f"Discusses how strong the evidence is (“{m.group(0)}”).", polarity="strength", source="SANRA")
        )
    else:
        out.append(
            Finding(
                text="Doesn't discuss how strong the cited evidence is (e.g. observational links vs trials).",
                polarity="concern",
                source="SANRA",
            )
        )
    if years and paper.year:
        recent = sum(1 for y in years if paper.year - y <= 10) / len(years)
        if recent < 0.5:
            out.append(
                Finding(
                    text=f"Most cited studies are more than 10 years old (only {recent:.0%} are newer).",
                    polarity="concern",
                    source="SANRA",
                )
            )
    return out


# -- putting it together ---------------------------------------------------------------


def _fetch_with_ncbi(pmids: list[str]) -> list[Paper]:
    from ..pubmed import NCBIClient

    with NCBIClient() as ncbi:
        return ncbi.fetch(pmids, with_full_text=False)


def analyse_review(
    paper: Paper,
    claim: Claim,
    fetch: Callable[[list[str]], list[Paper]] | None = None,
    classify: Callable | None = None,
) -> ReviewEvidence | None:
    """None when there is no reference list to work with."""
    if classify is None:
        from ..ml.design import classify
    fetch = fetch or _fetch_with_ncbi

    key_to_pmid = {r.key: r.pmid for r in paper.references if r.pmid}
    if paper.references:
        source, n_refs = "full_text", len(paper.references)
        pmids = list(dict.fromkeys(key_to_pmid.values()))
        if not pmids and paper.reference_pmids:  # PMC lists no PMIDs: use PubMed's list (no sentence links)
            source, pmids = "reference_list", paper.reference_pmids
    elif paper.reference_pmids:
        source, n_refs, pmids = "reference_list", len(paper.reference_pmids), paper.reference_pmids
    else:
        return None
    if not pmids:
        return None
    try:
        cited = fetch(pmids[:MAX_CITED])
    except Exception:  # noqa: BLE001 — the rest of the appraisal must still work offline
        return None
    studies = profile_studies(cited, classify)
    years = sorted(s.year for s in studies.values() if s.year)
    groups = Counter(s.group for s in studies.values())

    ev = ReviewEvidence(
        source=source,
        n_references=max(n_refs, len(pmids)),
        n_in_pubmed=len(studies),
        groups={g: groups[g] for g in GROUP_ORDER if groups[g]},
        median_year=years[len(years) // 2] if years else None,
        newest_year=years[-1] if years else None,
        retracted=[s for s in studies.values() if s.retracted],
    )

    sentences = [s for s in paper.cited_sentences if source == "full_text"]
    if sentences:
        texts = [s.text for s in sentences]
        for text, hedged in split_claims(claim.text):
            idx = match_sentences(text, texts, paper.full_text or "", [s.paragraph for s in sentences])
            backing = list(dict.fromkeys(key_to_pmid[k] for i in idx for k in sentences[i].keys if k in key_to_pmid))
            behind = [studies[p] for p in backing if p in studies]
            strength = grade(behind, _claim_is_causal(text))
            summary = (
                f"rests on {describe(behind)}"
                if behind
                else "we couldn't find where the review backs this up with a cited study"
            )
            ev.claims.append(
                ClaimSupport(
                    claim=text,
                    hedged=hedged,
                    strength=strength,
                    summary=summary,
                    pmids=[s.pmid for s in behind],
                    sentences=[texts[i] for i in idx],
                )
            )
    ev.findings = reporting_findings(paper, years)
    return ev


# -- the review's verdict --------------------------------------------------------------

REVIEW_VERDICTS = {
    3: (
        "supported",
        "Well backed",
        "Its main claims rest on strong studies that it cites. It is still the authors' own pick of studies, "
        "not a systematic search, so it may not show the whole picture.",
    ),
    2: (
        "weakly_supported",
        "Partly backed",
        "Some claims rest on strong studies, others on weaker evidence or on nothing we could trace.",
    ),
    1: (
        "not_supported",
        "Weakly backed",
        "Most claims rest on weak evidence (observational links, lab work or other reviews) or on no cited study "
        "we could trace.",
    ),
}
_RANK = {"supported": 4, "weakly_supported": 2, "not_supported": 1}


def review_verdict(ev: ReviewEvidence, base: Verdict) -> Verdict:
    """Replace the generic verdict of a narrative review with one based on what it cites."""
    # Keep what the generic verdict found about the paper itself (errors, retraction notices),
    # drop what only makes sense for a study with its own data (trial safeguards, design ceiling).
    drop = (
        "This is a narrative review",
        "Few of the expected",
        "Several expected",
        "Not reported:",
        "Not mentioned in the abstract",
        "Reports key safeguards",
        "The authors word their conclusion cautiously",
        "A review is only as good",
        "No conclusion could be found",
        "Only the abstract was available",
    )
    strengths = [s for s in base.strengths if not s.startswith(drop)]
    concerns = [s for s in base.concerns if not s.startswith(drop)]
    notes = [n for n in base.notes if not n.startswith(drop)]

    total = sum(ev.groups.values())
    if total:
        strengths_share = (
            ev.groups.get("Meta-analyses & systematic reviews", 0) + ev.groups.get("Randomised trials", 0)
        ) / total
        if strengths_share >= 0.4:
            strengths.append(
                f"{strengths_share:.0%} of the cited studies are meta-analyses, systematic reviews or randomised trials."
            )
        else:
            notes.append(
                f"Only {strengths_share:.0%} of the cited studies are meta-analyses, systematic reviews or "
                "randomised trials; the rest are observational, lab or opinion pieces."
            )
    if ev.median_year:
        notes.append(f"Half of the cited studies were published in {ev.median_year} or later.")
    if ev.retracted:
        concerns.append(
            f"Cites {_count_phrase(len(ev.retracted), 'retracted paper', 'retracted papers')}: "
            + "; ".join(f"PMID {s.pmid}" for s in ev.retracted[:5])
            + "."
        )

    for c in ev.claims:
        label = STRENGTH_LABEL[c.strength].lower()
        line = f"“{c.claim}” — {label} backing: {c.summary}."
        if c.strength == "strong":
            strengths.append(line)
        elif c.strength == "moderate" or (c.hedged and c.strength == "weak"):
            notes.append(line + (" Worded cautiously, which fits." if c.hedged else ""))
        else:
            concerns.append(line)

    for f in ev.findings:
        {"strength": strengths, "concern": concerns, "note": notes}[f.polarity].append(f.text)

    if ev.claims:
        # Cautious wording earns one tier: "may aid recovery" needs less than "aids recovery".
        tiers = [min(3, _TIER[c.strength] + (1 if c.hedged and c.strength != "none" else 0)) for c in ev.claims]
        mean = sum(tiers) / len(tiers)
        level = 3 if mean >= 2.5 else 2 if mean >= 1.5 else 1
    else:
        level = 1 if not total else 2 if strengths_share >= 0.4 else 1
        notes.append(
            "The claims couldn't be linked to individual citations (the full text wasn't read or isn't free), "
            "so this rests on the reference list as a whole."
        )
    if len(ev.retracted) >= 2:
        level = max(1, level - 1)
    notes.append(
        "A narrative review picks its own sources. The check above shows what it cites, not what it may have left out."
    )
    key, label, summary = REVIEW_VERDICTS[level]
    return Verdict(
        key=key,
        label=label,
        rank=_RANK[key],
        summary=summary,
        strengths=strengths,
        concerns=concerns,
        notes=notes,
    )
