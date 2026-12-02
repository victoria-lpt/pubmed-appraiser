"""Find what the authors conclude, and what kind of claim it is.

The verdict is about whether *this* claim is backed by *this* study. A survey can
legitimately show that two things are linked; it cannot show that one causes the
other. So we classify the conclusion as:

  effect       — "X reduces / improves / prevents Y", "X is effective", "should be used"
  no_effect    — "X did not reduce Y", "no significant difference"
  association  — "X is associated with / linked to / predicts Y"
  descriptive  — prevalence, description of a case, a summary of the literature
"""

from __future__ import annotations

import re

from .models import Claim

_CONCLUSION_LABELS = re.compile(
    r"^(?:CONCLUSIONS?(?: AND (?:RELEVANCE|IMPLICATIONS?))?|INTERPRETATIONS?|IMPLICATIONS?|SIGNIFICANCE|"
    r"MAIN CONCLUSIONS?|AUTHORS'? CONCLUSIONS?|DISCUSSION)\s*:\s*",
    re.IGNORECASE,
)
_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")

_EFFECT = re.compile(
    r"\b(?:reduc\w*|improv\w*|increas\w*|decreas\w*|prevent\w*|caus(?:e|es|ed|ing)|leads? to|led to|"
    r"effective(?:ness)?|efficac(?:y|ious)|beneficial|benefits?|protects?|protective|lower(?:s|ed|ing)?|"
    r"alleviat\w*|attenuat\w*|boost\w*|enhanc\w*|(?-i:aids?|aided)|affects?|affected|"
    r"supports? (?!the |our |this |these |that |a |an |previous |earlier |findings|evidence)|should be (?:used|recommended|considered|offered|implemented)|recommend(?:ed)?)\b",
    re.IGNORECASE,
)
_ASSOCIATION = re.compile(
    r"\b(?:associat(?:ed|ion|ions)|correlat(?:ed|es|ion|ions)|linked|link between|relationship|"
    r"risk factors?|predict(?:s|ed|or|ors|ive)|related to|higher (?:risk|odds|prevalence|likelihood)|"
    r"lower (?:risk|odds|prevalence|likelihood))\b",
    re.IGNORECASE,
)
_NO_EFFECT = re.compile(
    r"\b(?:no (?:significant |clinically meaningful |meaningful )?(?:effect|difference|association|benefit|"
    r"improvement|reduction|evidence)|did not (?:significantly )?(?:reduce|improve|differ|affect|prevent|change|"
    r"lower|increase)|(?:was|were) not (?:significantly )?(?:associated|effective|different)|"
    r"not significantly|failed to|(?:did|does|do) not (?:\w+ )?(?:prolong|extend|alter|influence|modify|lead|result|show|demonstrate|reduce|improve|prevent|lower|increase|decrease|affect|change))\b",
    re.IGNORECASE,
)
_HEDGE = re.compile(
    r"\b(?:may|might|could|suggests?|suggested|possibl[ey]|potential(?:ly)?|appears? to|seems? to|"
    r"further (?:research|studies|trials|investigation)|warrant\w*|preliminary|hypothes\w+|"
    r"needs? (?:to be )?confirm\w*|larger (?:studies|trials))\b",
    re.IGNORECASE,
)


_CAUTION = re.compile(
    r"\b(?:causality|causation|causal (?:relationship|inference)) (?:cannot|could not|can ?not) be (?:established|inferred|determined)|"
    r"\bimprecise\b|\binconclusive\b|\bshould be interpreted with caution\b|\bcannot be ruled out\b",
    re.IGNORECASE,
)


def extract_conclusion(abstract: str) -> tuple[str, str]:
    """(conclusion text, source: 'labelled section' | 'sentence-role model' | 'last sentences' | 'none')."""
    if not abstract.strip():
        return "", "none"
    for line in abstract.splitlines():
        m = _CONCLUSION_LABELS.match(line.strip())
        if m:
            return line.strip()[m.end() :].strip(), "labelled section"
    from .ml.sentence_roles import label_sentences

    labelled = label_sentences(abstract)
    if labelled:
        concl = [sent for sent, role in labelled if role == "conclusions"]
        if concl:
            return " ".join(concl), "sentence-role model"
    sentences = [s.strip() for s in _SENTENCES.split(" ".join(abstract.split())) if s.strip()]
    return " ".join(sentences[-2:]), "last sentences"


def classify_claim(conclusion: str) -> Claim:
    """Classify the main claim: the first sentence, and within it the part before 'but/whereas'."""
    full = conclusion
    main = _SENTENCES.split(" ".join(conclusion.split()))[0] if conclusion else ""
    main = re.split(r"\b(?:but|whereas|although|however)\b", main, maxsplit=1)[0]
    conclusion = main or full

    def first(rx: re.Pattern) -> str | None:
        m = rx.search(conclusion)
        return m.group(0) if m else None

    no_effect, assoc, effect = first(_NO_EFFECT), first(_ASSOCIATION), first(_EFFECT)
    if no_effect:
        kind, cue = "no_effect", no_effect
    elif assoc:  # "associated with reduced risk" is an association, not an effect
        kind, cue = "association", assoc
    elif effect:
        kind, cue = "effect", effect
    else:
        kind, cue = "descriptive", None
    hedge = _hedge_for(full, conclusion, cue)
    return Claim(text=full, kind=kind, cue=cue, hedged=hedge is not None, hedge_cue=hedge)


def _hedge_for(full: str, main: str, cue: str | None) -> str | None:
    """Cautious wording that applies to the main claim.

    In the main sentence a hedge counts if it comes before the claim word or in the same clause
    ("may reduce", "suggest that, in adults, X reduces"); a "may" in a later list item
    ("it supports A, boosts B, and may aid C") hedges only that item. Explicit caution anywhere
    ("causality cannot be established") and hedges in later sentences still count.
    """
    if m := _CAUTION.search(full):
        return m.group(0)
    first = _SENTENCES.split(" ".join(full.split()))[0] if full else ""
    rest = " ".join(full.split())[len(first) :]
    if m := _HEDGE.search(rest):
        return m.group(0)
    at = main.find(cue) if cue else len(main)
    if m := _HEDGE.search(main[: max(at, 0)]):
        return m.group(0)
    if cue:
        clause = re.split(r"[,;:]", main[at:], maxsplit=1)[0]
        if m := _HEDGE.search(clause):
            return m.group(0)
        return None
    m = _HEDGE.search(first)
    return m.group(0) if m else None


def find_claim(abstract: str) -> Claim:
    text, source = extract_conclusion(abstract)
    claim = classify_claim(text)
    claim.source = source
    return claim
