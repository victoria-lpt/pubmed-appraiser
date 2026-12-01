"""Does each claim in the conclusion point the same way as the result for *that* outcome?

A conclusion often makes several claims about different outcomes ("coffee may
increase central obesity but is unlikely to affect metabolic syndrome"). So we:

1. split the conclusion into clauses and read each one's direction and outcome
   ("increase" + "central obesity", "no effect" + "metabolic syndrome");
2. read the outcome each effect estimate is about, from the words just before it
   ("inversely associated with metabolic syndrome (OR 0.88 …)");
3. pair clauses and estimates whose outcomes mean the same thing (the calibrated
   outcome-matching model), and compare directions.

Ratios are compared directly (below 1 = lower, above 1 = higher). Differences are
only reported as notes, because papers subtract groups in either order.
"Improves / benefits" claims are translated into up or down using whether the
outcome is something bad (mortality, pain) or good (survival, quality of life).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..models import EffectEstimate, Finding

_NULL = re.compile(
    r"\bunlikely to (?:\w+ )?(?:impact|affect|influence|change|alter|reduce|increase)|"
    r"\bno (?:significant |clear |meaningful )?(?:effect|impact|association|difference|benefit|reduction|increase)s?\b|"
    r"\b(?:did|does|do) not (?:\w+ )?(?:reduce|increase|improve|affect|change|alter|prolong|lower|raise)|"
    r"\bnot (?:significantly )?associated\b",
    re.IGNORECASE,
)
_UP = re.compile(
    r"\b(?:increas\w*|higher|rais(?:e|es|ed|ing)|elevat\w*|greater|more likely|excess|"
    r"positively associated|positive association)\b",
    re.IGNORECASE,
)
_DOWN = re.compile(
    r"\b(?:reduc(?:e|es|ed|ing|tion)|decreas(?:e|es|ed|ing)|lower(?:s|ed|ing)?|less likely|fewer|prevent(?:s|ed|ing)?|protect(?:s|ed|ive)|attenuat\w*|"
    r"alleviat\w*|declin\w*|inversely associated|negatively associated|inverse association|negative association)\b",
    re.IGNORECASE,
)
_BETTER = re.compile(r"\b(?:improv\w*|benefi\w*|effective|efficac\w*|better)\b", re.IGNORECASE)
_WORSE = re.compile(r"\b(?:worsen\w*|harm\w*|deteriorat\w*)\b", re.IGNORECASE)

_BAD = re.compile(
    r"mortality|death|risk|incidence|disease|obesity|syndrome|pain|depress|anxiety|nausea|vomit|emesis|infection|"
    r"complication|recurrence|relapse|failure|hospitali[sz]|fracture|stroke|infarction|cancer|adverse|symptom|"
    r"severity|disability|readmission|bleeding|hemorrhage|haemorrhage|toxicity|dementia|frailty|fatigue|insomnia",
    re.IGNORECASE,
)
_GOOD = re.compile(
    r"survival|remission|recovery|quality of life|function|response|cure|adherence|healing|wellbeing|well-being|"
    r"cognition|cognitive performance|bone density|independence",
    re.IGNORECASE,
)
_STRIP_HEAD = re.compile(
    r"^(?:(?:the|a|an)\s+)?(?:(?:risk|odds|incidence|rates?|levels?|prevalence|likelihood|chance|severity|"
    r"burden|occurrence)\s+of\s+)?(?:(?:the|a|an)\s+)?",
    re.IGNORECASE,
)
_STOP_TAIL = re.compile(
    r"\s+(?:in|among|amongst|compared|than|for|with|by|at|over|during|after|when|who|which|among)\b.*$", re.IGNORECASE
)
_LINK = re.compile(
    r"\b(?:associated with|association with|associations? between \S+(?: \S+){0,4} and|risk of|odds of|incidence of|"
    r"rates? of|prevalence of|for|in|on)\s+(?P<o>[^()\[\]:;]{3,90})$",
    re.IGNORECASE,
)

_SPECULATIVE = re.compile(
    r"\b(?:may|might|could|should|would|promise|potential(?:ly)?|future|warrant\w*|suggest\w*|"
    r"recommend\w*|consider\w*|need(?:s|ed)?|hypothes\w*)\b",
    re.IGNORECASE,
)
_SURVIVAL = re.compile(r"surviv|\bOS\b|\bPFS\b|\bDFS\b|\bEFS\b|event-free", re.IGNORECASE)
MIN_PAIR_SIMILARITY = 0.5
CLEAR_MARGIN = 0.3  # how much closer another claim must be before a result is reassigned to it  # stricter than registry matching: a wrong pairing creates a false contradiction

UP, DOWN, NULL = "higher", "lower", "no effect"


@dataclass
class ClaimClause:
    text: str
    direction: str  # "higher" | "lower" | "no effect" | "better" | "worse"
    cue: str
    outcome: str


def _outcome_after(clause: str, end: int) -> str:
    tail = clause[end:].strip(" ,.:")
    tail = re.sub(r"^(?:the )?(?:risk|odds|chances?|likelihood) of\b", "", tail, flags=re.I).strip()
    tail = re.sub(r"^(?:with|to|in|on|of)\s+", "", tail, flags=re.I)
    tail = _STRIP_HEAD.sub("", tail)
    tail = _STOP_TAIL.sub("", tail)
    return " ".join(tail.split()[:8])


def claim_clauses(conclusion: str, include_speculative: bool = False) -> list[ClaimClause]:
    """Clauses with a direction and an outcome. Speculative ones ("may", "should") only when asked:
    they tell us what the claim is about, but are too soft to count as a contradiction."""
    out = []
    for clause in re.split(r"[;.]\s+|\bbut\b|\bwhereas\b|\bwhile\b|\bhowever\b", conclusion):
        clause = clause.strip()
        if not clause or (not include_speculative and _SPECULATIVE.search(clause)):
            continue
        for rx, direction in ((_NULL, NULL), (_UP, UP), (_DOWN, DOWN), (_BETTER, "better"), (_WORSE, "worse")):
            m = rx.search(clause)
            if m:
                outcome = _outcome_after(clause, m.end())
                if len(outcome) >= 4:
                    out.append(ClaimClause(clause, direction, m.group(0), outcome))
                break
    return out


def _drop_closed_brackets(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", text)
    return text


_SUBJECT = re.compile(r"^(?P<o>.{3,90}?)\s+(?:was|were|is|are|did|had)\b", re.IGNORECASE)


def estimate_outcome(e: EffectEstimate) -> str | None:
    """The outcome an estimate is about: the phrase just before it in its sentence."""
    i = e.sentence.find(e.text[:12])
    prefix = e.sentence[: i if i > 0 else len(e.sentence)]
    prefix = _drop_closed_brackets(prefix)
    cut = max(prefix.rfind("("), prefix.rfind("["))  # an unclosed bracket: we are inside it
    if cut > 0:
        prefix = prefix[:cut]
    prefix = re.sub(r"^(?:RESULTS?|FINDINGS)\s*:\s*", "", " ".join(prefix.split()).strip(" ,;:"), flags=re.I)
    m = _LINK.search(prefix)
    if m:
        phrase = m.group("o")
    elif sm := _SUBJECT.match(prefix):
        phrase = sm.group("o")  # "All-cause mortality was higher with X" -> "All-cause mortality"
    else:
        phrase = " ".join(prefix.split()[-8:])
    phrase = _STRIP_HEAD.sub("", phrase.strip(" ,;:"))
    return phrase if _is_clean_outcome(phrase) else None


_NOT_OUTCOME = re.compile(
    r"\d|\b(?:was|were|is|are|revealed|showed|shows|our|we|group|arm|participants?|patients?|subjects|"
    r"contrast|compared|versus|vs)\b",
    re.IGNORECASE,
)


def _is_clean_outcome(phrase: str) -> bool:
    """Short noun phrase without numbers or verbs: 'metabolic syndrome', not '131 of 576 participants'."""
    words = phrase.split()
    return 1 <= len(words) <= 7 and len(phrase) >= 3 and not _NOT_OUTCOME.search(phrase)


def _result_direction(e: EffectEstimate) -> str | None:
    if not e.significant:
        return NULL if e.significant is False else None
    if e.kind == "ratio":
        return DOWN if e.estimate < 1 else UP
    if e.kind == "difference":
        return DOWN if e.estimate < 0 else UP
    return None


def _as_up_down(c: ClaimClause, outcome_text: str, e: EffectEstimate | None = None) -> str | None:
    """Expected direction of the *ratio or difference*, given the claim."""
    if c.direction == NULL:
        return NULL
    hazard = e is not None and e.kind == "ratio" and re.search(r"hazard|\bHR\b|\baHR\b", e.measure or "", re.I)
    if hazard and _SURVIVAL.search(c.outcome):  # the *claim* is about survival, not just the result's wording
        # A hazard ratio for survival is the hazard of death/progression: better survival = HR below 1.
        good_direction = c.direction in (UP, "better")
        return DOWN if good_direction else UP
    if c.direction in (UP, DOWN):
        return c.direction
    bad, good = bool(_BAD.search(outcome_text)), bool(_GOOD.search(outcome_text))
    if bad == good:
        return None  # polarity unknown: cannot translate "improves" into a direction
    better_is_down = bad
    if c.direction == "better":
        return DOWN if better_is_down else UP
    return UP if better_is_down else DOWN


def _fmt(e: EffectEstimate) -> str:
    return f"{e.measure or 'estimate'} {e.estimate:g} (95% CI {e.ci_low:g} to {e.ci_high:g})"


@dataclass
class Pairing:
    clause: ClaimClause
    estimate: EffectEstimate
    outcome: str
    similarity: float


def pair_claims_with_results(
    conclusion: str, estimates: list[EffectEstimate], context: str
) -> tuple[list[ClaimClause], list[Pairing]]:
    from ..ml.outcome_match import score, thresholds

    clauses = claim_clauses(conclusion)
    usable = [(e, estimate_outcome(e)) for e in estimates if e.kind in ("ratio", "difference")]
    usable = [(e, o) for e, o in usable if o]
    if not clauses or not usable:
        return clauses, []
    th = max(thresholds()["match"], MIN_PAIR_SIMILARITY)
    sims = [[score(c.outcome, o, context)[0] for _, o in usable] for c in clauses]
    pairs: list[Pairing] = []
    for ci, c in enumerate(clauses):
        ej = max(range(len(usable)), key=lambda j: sims[ci][j])
        # Mutual best match: this result is also closer to this clause than to any other claim.
        best_clause = max(range(len(clauses)), key=lambda k: sims[k][ej])
        if sims[ci][ej] >= th and best_clause == ci:
            e, o = usable[ej]
            pairs.append(Pairing(c, e, o, sims[ci][ej]))
    return clauses, pairs


def check_direction(conclusion: str, estimates: list[EffectEstimate], context: str) -> list[Finding]:
    """Findings comparing each claim's direction with the result for the same outcome."""
    _, pairs = pair_claims_with_results(conclusion, estimates, context)
    findings: list[Finding] = []
    for p in pairs:
        claimed = _as_up_down(p.clause, p.outcome + " " + p.clause.outcome, p.estimate)
        found = _result_direction(p.estimate)
        if claimed is None or found is None:
            continue
        say = f"“{p.clause.cue} … {p.clause.outcome}”"
        result = f"{_fmt(p.estimate)} for {p.outcome}"
        if claimed == found:
            if found != NULL:
                findings.append(
                    Finding(
                        text=f"The direction matches: the conclusion says {say}, and the result points the same way — {result}.",
                        polarity="strength",
                        source=p.estimate.location,
                    )
                )
            continue
        if claimed == NULL:
            findings.append(
                Finding(
                    text=f"The conclusion says there is no effect on {p.clause.outcome} ({say}), but the result for that "
                    f"outcome is statistically significant — {result}. Check how the authors justify this (for example a "
                    "separate causal analysis).",
                    polarity="note",
                    source=p.estimate.location,
                )
            )
        elif found == NULL:
            continue  # claimed an effect, result not significant: results_vs_claim reports this
        elif p.estimate.kind == "ratio":
            findings.append(
                Finding(
                    text=f"Direction mismatch: the conclusion says {say} ({claimed}), but the result for that outcome "
                    f"points the other way ({found}) — {result}.",
                    polarity="concern",
                    downgrade=1,
                    source=p.estimate.location,
                )
            )
        else:
            findings.append(
                Finding(
                    text=f"The conclusion says {say} ({claimed}), but the reported difference for that outcome is "
                    f"{'negative' if found == DOWN else 'positive'} — {result}. Check which group was subtracted "
                    "from which before reading this as a contradiction.",
                    polarity="note",
                    source=p.estimate.location,
                )
            )
    return findings


def primary_matches_claim(conclusion: str, primary: EffectEstimate, context: str) -> bool | None:
    """Is the main result about the outcome of the conclusion's *main* claim? None when it can't be told.

    With several claims, the result belongs to whichever claim's outcome is closest in meaning, so
    "OR 0.88 for metabolic syndrome" does not back "may increase central obesity" even though the
    two outcomes are related.
    """
    from ..ml.outcome_match import score, thresholds

    clauses = claim_clauses(conclusion, include_speculative=True)
    outcome = estimate_outcome(primary) if primary.kind in ("ratio", "difference") else None
    if not clauses or not outcome:
        return None
    sims = [score(c.outcome, outcome, context)[0] for c in clauses]
    strong = max(thresholds()["match"], MIN_PAIR_SIMILARITY)
    best = max(range(len(sims)), key=sims.__getitem__)
    if len(clauses) > 1 and best != 0 and sims[best] >= strong and sims[best] - sims[0] >= CLEAR_MARGIN:
        return False  # clearly about another claim's outcome (e.g. 1.00 vs 0.31), not the main one
    if sims[0] >= thresholds()["match"]:
        return True
    return None
