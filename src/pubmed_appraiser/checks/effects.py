"""Extract effect estimates with confidence intervals, and find the primary result.

Recognises the common reporting styles, e.g.

    HR 0.75 (95% CI 0.60-0.94)          hazard ratio 0.75; 95% CI, 0.60 to 0.94
    OR = 1.21, 95% CI: 0.98–1.49        mean difference −2.1 (95% CI −3.4 to −0.8)
    β = -0.41, 95% CI: -0.50, -0.32     RR (95% CI): 0.80 (0.70-0.91)

Ratios (HR, OR, RR …) show no effect at 1; differences (MD, β, RD …) at 0. A
result is statistically significant at the 5% level when its 95% CI excludes
that value — this is arithmetic, not interpretation.
"""

from __future__ import annotations

import re

from ..models import EffectEstimate

_RATIO = (
    r"a?HRs?|a?ORs?|a?RRs?|IRRs?|sHRs?|SHRs?|PRs?|"
    r"(?:adjusted |pooled |summary )?(?:hazard|odds|risk|rate|incidence rate|prevalence|subdistribution hazard) ratios?|"
    r"relative risks?"
)
_DIFF = (
    r"MDs?|SMDs?|WMDs?|RDs?|ARR|ARI|β|beta|B|"
    r"(?:adjusted |pooled |weighted |standardi[sz]ed )?mean differences?|"
    r"(?:absolute )?risk differences?|differences?|coefficients?|regression coefficients?|"
    r"absolute risk (?:reduction|increase)"
)
_NUM = r"[-−–]?\s?\d+(?:\.\d+)?"
_CI = r"(?:95\s?%\s?(?:CI|CrI|confidence interval|credible interval|UI)s?(?:\s*[\[(](?:CI|CrI)[\])])?)"
_SEP = r"\s*(?:to|,|;|–|—|-(?=\s*[-−]?\s?\d)|−(?=\s*\d))\s*"

# measure  est  (95% CI lo–hi)   — the dominant style
_STYLE_A = re.compile(
    rf"(?:\b(?P<measure>{_RATIO}|{_DIFF})\b[^0-9\-−–(]{{0,25}}?)?"
    rf"(?P<est>{_NUM})\s*(?:%\s*)?[\[(,;]?\s*{_CI}\s*[,:=]?\s*\(?\s*"
    rf"(?P<lo>{_NUM})\s*%?{_SEP}(?P<hi>{_NUM})",
    re.IGNORECASE,
)
# measure (95% CI): est (lo–hi)
_STYLE_B = re.compile(
    rf"\b(?P<measure>{_RATIO}|{_DIFF})\b\s*[(\[]\s*{_CI}\s*[)\]]\s*[,:=]?\s*"
    rf"(?P<est>{_NUM})\s*[(\[]\s*(?P<lo>{_NUM}){_SEP}(?P<hi>{_NUM})",
    re.IGNORECASE,
)
_RATIO_RX = re.compile(rf"^(?:{_RATIO})$", re.IGNORECASE)
_LOOKBACK_RATIO = re.compile(rf"\b(?:{_RATIO})\b", re.IGNORECASE)
_LOOKBACK_DIFF = re.compile(rf"\b(?:{_DIFF})\b", re.IGNORECASE)
_PRIMARY = re.compile(r"\bprimary (?:efficacy )?(?:outcome|end ?point|composite|analysis)", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _num(s: str) -> float:
    return float(s.replace("−", "-").replace("–", "-").replace(" ", ""))


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    s = max((m.end() for m in _SENTENCE_END.finditer(text, 0, start)), default=0)
    nxt = _SENTENCE_END.search(text, end)
    return s, (nxt.start() if nxt else len(text))


def _kind(measure: str | None, text: str, start: int) -> tuple[str, str | None]:
    if measure:
        return ("ratio" if _RATIO_RX.match(measure.strip()) else "difference"), measure
    window = text[max(0, start - 90) : start]
    r = list(_LOOKBACK_RATIO.finditer(window))
    d = list(_LOOKBACK_DIFF.finditer(window))
    last_r = r[-1].end() if r else -1
    last_d = d[-1].end() if d else -1
    if last_r < 0 and last_d < 0:
        return "unknown", None
    return ("ratio", r[-1].group(0)) if last_r > last_d else ("difference", d[-1].group(0))


def extract_effects(text: str, location: str) -> list[EffectEstimate]:
    text = text.replace(" ", " ").replace("\xa0", " ")
    out: list[EffectEstimate] = []
    taken: list[tuple[int, int]] = []
    for rx in (_STYLE_B, _STYLE_A):
        for m in rx.finditer(text):
            if any(a <= m.start() < b or a < m.end() <= b for a, b in taken):
                continue
            try:
                est, lo, hi = _num(m.group("est")), _num(m.group("lo")), _num(m.group("hi"))
            except ValueError:
                continue
            if lo > hi:
                lo, hi = hi, lo
            kind, measure = _kind(m.group("measure"), text, m.start())
            if kind == "ratio" and (lo <= 0 or est <= 0):
                continue  # not a plausible ratio
            if not (lo - 1e-9 <= est <= hi + 1e-9):
                continue  # point estimate outside its CI: mis-parse, skip
            null = 1.0 if kind == "ratio" else 0.0
            significant = None if kind == "unknown" else not (lo <= null <= hi)
            s, e = _sentence_bounds(text, m.start(), m.end())
            sentence = " ".join(text[s:e].split())
            taken.append(m.span())
            out.append(
                EffectEstimate(
                    measure=measure,
                    kind=kind,
                    estimate=est,
                    ci_low=lo,
                    ci_high=hi,
                    significant=significant,
                    text=" ".join(m.group(0).split()),
                    sentence=sentence[:500],
                    location=location,
                    mentions_primary=bool(_PRIMARY.search(sentence)),
                    position=m.start(),
                )
            )
    out.sort(key=lambda e: e.position)
    return out


def _results_section(abstract: str) -> tuple[str, str | None]:
    """(results text, how it was found). Uses section headings, else the trained sentence-role model."""
    lines = [ln for ln in abstract.splitlines() if re.match(r"^(?:RESULTS?|FINDINGS|MAIN RESULTS?)\s*:", ln, re.I)]
    if lines:
        return "\n".join(lines), "headings"
    from ..ml.sentence_roles import label_sentences

    labelled = label_sentences(abstract)
    if labelled:
        res = [sent for sent, role in labelled if role == "results"]
        if res:
            return " ".join(res), "sentence-role model"
    return abstract, None


_PVAL = re.compile(
    r"\b[pP](?:[ _]?\d{1,3}\s?(?:h|hours?|weeks?|wk|days?|months?|mo))?\s*(?P<op>[<>=≤≥])\s*(?P<p>0?\.\d+|1(?:\.0+)?|\d\.\d+[eE]-?\d+)"
)


def _pvalue_primary(abstract: str) -> EffectEstimate | None:
    """Fallback when no CI is reported: the p-value in the sentence about the primary outcome."""
    results, _ = _results_section(abstract)
    sentences = _SENTENCE_END.split(" ".join(results.split()))
    candidates = [s for s in sentences if _PRIMARY.search(s)] + sentences
    for sent in candidates:
        m = _PVAL.search(sent)
        if not m:
            continue
        p = float(m.group("p"))
        op = {"≤": "<", "≥": ">"}.get(m.group("op"), m.group("op"))
        significant = (p <= 0.05) if op == "<" else (False if op == ">" else p < 0.05)
        return EffectEstimate(
            measure="p-value",
            kind="pvalue",
            estimate=p,
            ci_low=p,
            ci_high=p,
            significant=significant,
            text=m.group(0),
            sentence=sent[:500],
            location="abstract",
            mentions_primary=bool(_PRIMARY.search(sent)),
        )
    return None


_SIG_WORDS = re.compile(r"\bsignificant(?:ly)?\b|\bsuperior\b|\bimproved\b|\breduced\b", re.IGNORECASE)
_NONSIG_WORDS = re.compile(
    r"\bno (?:statistically )?significant|\bnot (?:statistically )?significant|\bdid not (?:differ|reach)|"
    r"\bno (?:difference|differences)\b|\bsimilar\b|\bcomparable\b",
    re.IGNORECASE,
)


_BASELINE = re.compile(r"\bbaseline (?:characteristics|differences|demographics)|at baseline\b", re.IGNORECASE)


def _words_primary(abstract: str, stated_primary: str | None = None) -> EffectEstimate | None:
    """Last resort: a results sentence that states significance in words."""
    results, how = _results_section(abstract)
    if how is None:  # cannot tell which sentences are results: too risky to guess
        return None
    sentences = _SENTENCE_END.split(" ".join(results.split()))
    ordered = [s for s in sentences if _PRIMARY.search(s)]
    if stated_primary:
        ranked = _rank_by_meaning(stated_primary, sentences)
        ordered += [sentences[i] for i, sim in ranked or [] if sim >= _match_threshold()]
    ordered += sentences
    for sent in ordered:
        if _BASELINE.search(sent):
            continue  # baseline comparisons are not results
        if _NONSIG_WORDS.search(sent):
            sig = False
        elif _SIG_WORDS.search(sent):
            sig = True
        else:
            continue
        return EffectEstimate(
            measure="reported in words",
            kind="words",
            estimate=0.0,
            ci_low=0.0,
            ci_high=0.0,
            significant=sig,
            text=sent[:200],
            sentence=sent[:500],
            location="abstract",
            mentions_primary=bool(_PRIMARY.search(sent)),
        )
    return None


def primary_missing_from_results(abstract: str, stated_primary: str | None) -> bool:
    """True when the abstract names a primary outcome that no results sentence is about."""
    results, how = _results_section(abstract)
    if not stated_primary or how is None:
        return False
    sentences = _SENTENCE_END.split(" ".join(results.split()))
    ranked = _rank_by_meaning(stated_primary, sentences, context=abstract)
    if ranked is not None:
        return max(sim for _, sim in ranked) < _switch_threshold()
    stop = {"the", "and", "with", "from", "change", "baseline", "score", "scores", "measured", "between", "groups"}
    terms = {w[:5] for w in re.findall(r"[a-z]{4,}", stated_primary.lower()) if w not in stop}
    found = {w[:5] for w in re.findall(r"[a-z]{4,}", results.lower())}
    return bool(terms) and not terms & found


def _rank_by_meaning(query: str, sentences: list[str], context: str = "") -> list[tuple[int, float]] | None:
    """Sentences ranked by similarity in meaning to `query` (acronyms expanded), or None without embeddings."""
    from ..ml import embeddings

    if not sentences or not embeddings.available():
        return None
    abbr = embeddings.find_abbreviations(context or " ".join(sentences))
    vecs = embeddings.encode([embeddings.expand_abbreviations(t, abbr) for t in [query, *sentences]])
    sims = vecs[1:] @ vecs[0]
    return sorted(((i, float(v)) for i, v in enumerate(sims)), key=lambda t: -t[1])


def _match_threshold() -> float:
    from ..ml.outcome_match import thresholds

    return thresholds()["match"]


def _switch_threshold() -> float:
    from ..ml.outcome_match import thresholds

    return thresholds()["switch"]


# Lines generated from table cells: "All-cause mortality (Table 2): HR (95% CI): 0.56 (0.32-0.97)."
_TABLE_LINE = re.compile(r"^[^()]{2,120} \((?:primary outcome, )?Table [^)]{1,12}\): ")


def _table_pvalue_primary(full_text: str, stated_primary: str | None, abstract: str) -> EffectEstimate | None:
    """The p-value in the table row closest in meaning to the stated primary outcome."""
    if not stated_primary or not full_text:
        return None
    rows = [ln for ln in full_text.splitlines() if _TABLE_LINE.match(ln) and re.search(r"\): p [<>≤=]", ln)]
    if not rows:
        return None
    names = [ln.split(" (", 1)[0] for ln in rows]
    ranked = _rank_by_meaning(stated_primary, names, context=abstract)
    if not ranked or ranked[0][1] < _match_threshold():
        return None
    line = rows[ranked[0][0]]
    m = _PVAL.search(line)
    if not m:
        return None
    p = float(m.group("p"))
    op = {"≤": "<", "≥": ">"}.get(m.group("op"), m.group("op"))
    sig = (p <= 0.05) if op == "<" else (False if op == ">" else p < 0.05)
    return EffectEstimate(
        measure="p-value",
        kind="pvalue",
        estimate=p,
        ci_low=p,
        ci_high=p,
        significant=sig,
        text=line.rstrip("."),
        sentence=line,
        location="full_text",
        mentions_primary=True,
    )


def find_primary(
    abstract_effects: list[EffectEstimate],
    body_effects: list[EffectEstimate],
    abstract: str,
    stated_primary: str | None = None,
    full_text: str = "",
):
    """Pick the main result.

    1. a result whose sentence says "primary outcome"
    2. the result closest in meaning to the stated primary outcome (embedding model)
    3. the first result in the results section (found by headings or the sentence-role model)
    4. a p-value, then a significance statement in words
    """
    for pool in (abstract_effects, body_effects):
        for e in pool:
            if e.mentions_primary and e.significant is not None:
                return e, "labelled as the primary outcome"
    known = [e for e in abstract_effects if e.significant is not None]
    if stated_primary and known:
        ranked = _rank_by_meaning(stated_primary, [e.sentence for e in known], context=abstract)
        if ranked and ranked[0][1] >= _match_threshold():
            return known[ranked[0][0]], "closest in meaning to the stated primary outcome"
    tables = [e for e in body_effects if e.significant is not None and _TABLE_LINE.match(e.sentence)]
    if stated_primary and tables:
        ranked = _rank_by_meaning(stated_primary, [e.sentence for e in tables], context=abstract)
        if ranked and ranked[0][1] >= _match_threshold():
            return tables[ranked[0][0]], "from a results table, closest in meaning to the stated primary outcome"
    results, how = _results_section(abstract)
    flat = " ".join(results.split())
    for e in known:
        if how and e.sentence[:60] in flat:
            return e, "first result in the results section"
    if known:
        return known[0], "first result reported in the abstract"
    pv = _pvalue_primary(abstract)
    if pv is not None and pv.mentions_primary:
        return pv, "p-value for the primary outcome"
    # A table row that matches the stated primary outcome beats "the first p-value in the abstract".
    tp = _table_pvalue_primary(full_text, stated_primary, abstract)
    if tp is not None:
        return tp, "p-value from a results table row matching the stated primary outcome"
    if pv is not None:
        return pv, "first p-value in the results"
    wd = _words_primary(abstract, stated_primary)
    if wd is not None:
        return wd, "described in words only (no numbers in the abstract)"
    return None, None


_PRIMARY_DEF = re.compile(
    r"(?:the )?primary (?:efficacy )?(?:outcome|end ?point)s?(?: measure)?\s*(?:was|were|is|included|:)\s*(?P<what>[^.;]{5,200})",
    re.IGNORECASE,
)


def stated_primary_outcome(text: str) -> str | None:
    """What the paper says its primary outcome was, e.g. 'The primary outcome was death from any cause'."""
    m = _PRIMARY_DEF.search(text)
    return " ".join(m.group("what").split()) if m else None
