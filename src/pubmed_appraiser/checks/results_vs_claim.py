"""Do the paper's own numbers back what its conclusion says?

The check compares the *kind* of claim in the conclusion (effect / link / no
effect) with the main result's 95% confidence interval:

* claims an effect or a link, but the main result's CI includes "no effect"
  → the conclusion goes beyond the main result (a classic form of "spin")
* claims no effect, but the main result's CI excludes "no effect"
  → the conclusion contradicts the main result
* very wide CI → the size of the effect is highly uncertain
"""

from __future__ import annotations

from ..models import Claim, EffectEstimate, Finding, Paper, ResultsCheck
from .direction import check_direction, estimate_outcome, primary_matches_claim
from .effects import extract_effects, find_primary, primary_missing_from_results, stated_primary_outcome


def _fmt(e: EffectEstimate) -> str:
    if e.kind == "pvalue":
        return e.text
    if e.kind == "words":
        return f"“{e.text}”"
    name = e.measure or "estimate"
    return f"{name} {e.estimate:g} (95% CI {e.ci_low:g} to {e.ci_high:g})"


def _no_effect(e: EffectEstimate) -> str:
    return "1" if e.kind == "ratio" else "0"


def _null_phrase(e: EffectEstimate) -> str:
    if e.kind in ("pvalue", "words"):
        return "is not statistically significant"
    return f"includes {_no_effect(e)} (no difference)"


def _very_imprecise(e: EffectEstimate) -> bool:
    if e.kind == "ratio":
        return e.ci_low > 0 and e.ci_high / e.ci_low >= 4
    return False


def _barely(e: EffectEstimate) -> bool:
    """CI edge within ~2% of the no-effect value: significance hangs on a thread."""
    if not e.significant:
        return False
    if e.kind == "words":
        return False
    if e.kind == "pvalue":
        return 0.04 <= e.estimate <= 0.05
    if e.kind == "ratio":
        edge = e.ci_high if e.ci_high < 1 else e.ci_low
        return abs(edge - 1) <= 0.02
    span = abs(e.ci_high - e.ci_low) or 1
    edge = e.ci_high if e.ci_high < 0 else e.ci_low
    return abs(edge) <= 0.03 * span


def check_results(paper: Paper, claim: Claim) -> ResultsCheck:
    abstract_fx = extract_effects(paper.abstract, "abstract")
    body_fx = extract_effects(paper.full_text, "full_text") if paper.full_text else []
    stated = stated_primary_outcome(paper.abstract) or stated_primary_outcome(paper.full_text or "")
    primary, reason = find_primary(abstract_fx, body_fx, paper.abstract, stated, paper.full_text or "")
    known = [e for e in abstract_fx + body_fx if e.significant is not None]
    rc = ResultsCheck(
        primary=primary,
        primary_reason=reason,
        stated_primary_outcome=stated,
        n_estimates=len(known),
        n_significant=sum(bool(e.significant) for e in known),
    )
    f = rc.findings

    if primary_missing_from_results(paper.abstract, rc.stated_primary_outcome):
        f.append(
            Finding(
                text=f"The abstract names a primary outcome (“{rc.stated_primary_outcome}”) but we could not find it "
                "in the results — only other outcomes appear there. Leaving out the main result is a common sign of an unfavourable "
                "finding.",
                polarity="concern",
                downgrade=0,  # word-matching heuristic: flag it, but don't let it move the verdict
                source="abstract",
            )
        )
        if primary is not None and not primary.mentions_primary:
            primary = rc.primary = None  # whatever we found is not the primary result
            rc.primary_reason = None

    if primary is None:
        if claim.kind in ("effect", "association", "no_effect"):
            f.append(
                Finding(
                    text="No effect size with a 95% confidence interval was found, so the conclusion could not be "
                    "checked against the numbers.",
                    polarity="note",
                )
            )
        return rc

    where = "the main result" if reason == "labelled as the primary outcome" else "the first reported result"
    shown = _fmt(primary)
    zero = _no_effect(primary)
    others_sig = [e for e in known if e is not primary and e.significant]
    aligned = primary_matches_claim(claim.text, primary, paper.abstract)

    if aligned is False:
        about = estimate_outcome(primary)
        f.append(
            Finding(
                text=f"{where[0].upper() + where[1:]} — {shown}"
                + (f", for {about}" if about else "")
                + " — is about a different outcome from the conclusion's main claim, so it can neither back nor "
                "contradict it. The abstract gives no matching number for the claimed outcome.",
                polarity="note",
                source=primary.location,
            )
        )
    elif claim.kind in ("effect", "association") and primary.significant is False:
        extra = (
            f" The conclusion seems to rest on other, secondary results ({len(others_sig)} significant)."
            if others_sig
            else ""
        )
        if claim.hedged:
            f.append(
                Finding(
                    text=f"The conclusion points to a {'benefit/effect' if claim.kind == 'effect' else 'link'}, but "
                    f"{where} — {shown} — {_null_phrase(primary)}. The cautious wording "
                    f"(“{claim.hedge_cue}”) softens this, but the main result does not show it.{extra}",
                    polarity="concern",
                    downgrade=1,
                    source=primary.location,
                )
            )
        else:
            f.append(
                Finding(
                    text=f"The conclusion goes beyond the data: it claims "
                    f"{'an effect' if claim.kind == 'effect' else 'a link'} (“{claim.cue}”), but {where} — "
                    f"{shown} — {_null_phrase(primary)} — compatible with no effect at all.{extra}",
                    polarity="concern",
                    downgrade=2,
                    source=primary.location,
                )
            )
    elif claim.kind == "no_effect" and primary.significant:
        f.append(
            Finding(
                text=f"The conclusion says there was no effect, but {where} — {shown} — is statistically significant. The conclusion and the result disagree.",
                polarity="concern",
                downgrade=1,
                source=primary.location,
            )
        )
    elif claim.kind == "no_effect" and primary.significant is False:
        wide = _very_imprecise(primary)
        f.append(
            Finding(
                text=f"The 'no effect' conclusion matches {where} — {shown}."
                + (
                    " But the interval is very wide, so a meaningful effect cannot be ruled out "
                    "('no evidence of effect' is not 'evidence of no effect')."
                    if wide
                    else ""
                ),
                polarity="concern" if wide else "strength",
                downgrade=0,
                source=primary.location,
            )
        )
    elif claim.kind in ("effect", "association") and primary.significant:
        f.append(
            Finding(
                text=f"The conclusion is backed by {where}: {shown}, which is statistically significant.",
                polarity="strength",
                source=primary.location,
            )
        )

    # Each claim vs the result for the same outcome (direction of effect).
    for d in check_direction(claim.text, abstract_fx, paper.abstract):
        if d.polarity == "strength" and _fmt(primary) in d.text and any("backed by" in x.text for x in f):
            continue  # already said
        f.append(d)

    if primary.kind == "words":
        # Picking the main result from prose is unreliable: report what we saw, but don't move the verdict.
        for fnd in f:
            fnd.downgrade = 0
        f.append(
            Finding(
                text="The abstract gives its results in words without numbers, so this comparison is approximate.",
                polarity="note",
            )
        )

    if primary.significant and _barely(primary):
        f.append(
            Finding(
                text=f"The main result only just reaches significance (interval edge close to {zero}), "
                "so it is fragile and may not replicate.",
                polarity="concern",
                source=primary.location,
            )
        )
    elif _very_imprecise(primary) and claim.kind != "no_effect":
        f.append(
            Finding(
                text=f"The confidence interval is very wide ({primary.ci_low:g} to {primary.ci_high:g}), so the true "
                "size of the effect is highly uncertain.",
                polarity="concern",
                source=primary.location,
            )
        )
    return rc
