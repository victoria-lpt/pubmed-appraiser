"""Human-readable Markdown report for an appraisal."""

from __future__ import annotations

from .checks.review_evidence import STRENGTH_LABEL
from .models import Appraisal

STRENGTH_ICON = {"strong": "🟢", "moderate": "🟡", "weak": "🟠", "lab": "🔴", "none": "🔴"}

ICON = {
    "supported": "🟢",
    "mostly_supported": "🟡",
    "weakly_supported": "🟠",
    "not_supported": "🔴",
    "unreliable": "⛔",
    "no_results": "⚪",
}
CLAIM_PLAIN = {
    "effect": "claims an effect (X changes Y)",
    "no_effect": "claims no effect",
    "association": "claims a link (X is associated with Y)",
    "descriptive": "describes / summarises",
}


def to_markdown(a: Appraisal) -> str:
    p, v, c = a.paper, a.verdict, a.claim
    lines = [
        f"## {p.title or '(no title)'}",
        f"{p.journal} {p.year or ''} · https://pubmed.ncbi.nlm.nih.gov/{p.pmid}/",
        "",
        f"### {ICON[v.key]} Verdict: {v.label}",
        v.summary,
        "",
    ]
    if c.text:
        lines += [f"**What the authors conclude** ({CLAIM_PLAIN[c.kind]}):", f"> {c.text}", ""]

    rc = a.results_check
    facts = []
    if rc.primary:
        e = rc.primary
        sig = (
            "reported in words only"
            if e.kind == "words"
            else "statistically significant"
            if e.significant
            else "not statistically significant"
        )
        shown = (
            e.text
            if e.kind in ("pvalue", "words")
            else f"{e.measure or 'estimate'} {e.estimate:g} (95% CI {e.ci_low:g} to {e.ci_high:g})"
        )
        facts.append(f"Main result ({rc.primary_reason}): {shown} — {sig}")
    for r in a.registry_checks:
        if r.record:
            facts.append(f"Registry: [{r.trial_id}]({r.record.url}) — {r.record.title}")
    if facts:
        lines += ["**Checked against**"] + [f"- {x}" for x in facts] + [""]

    ev = a.review_evidence
    claim_lines = tuple(f"“{c.claim}”" for c in ev.claims) if ev else ()
    if ev:
        lines += [
            "**What the review stands on**",
            f"{ev.n_in_pubmed} of its {ev.n_references} sources are in PubMed: "
            + ", ".join(f"{n} {g.lower()}" for g, n in ev.groups.items())
            + ".",
            "",
        ]
        if ev.claims:
            lines += ["**Each claim and the evidence cited for it**"]
            for cs in ev.claims:
                hedge = " _(worded cautiously)_" if cs.hedged else ""
                lines.append(
                    f"- {STRENGTH_ICON[cs.strength]} “{cs.claim}”{hedge} — **{STRENGTH_LABEL[cs.strength]}**: {cs.summary}"
                )
            lines.append("")

    strengths = [s for s in v.strengths if not s.startswith(claim_lines)] if claim_lines else v.strengths
    concerns = [s for s in v.concerns if not s.startswith(claim_lines)] if claim_lines else v.concerns
    if strengths:
        lines += ["**Why it holds up**"] + [f"- ✔ {s}" for s in strengths] + [""]
    if concerns:
        lines += ["**Why to be careful**"] + [f"- ✘ {s}" for s in concerns] + [""]

    if a.llm_judgements:
        lines += ["**Local AI risk-of-bias review**"]
        for j in a.llm_judgements:
            q = ""
            if j.quote:
                q = f" — “{j.quote}”" + ("" if j.quote_verified else " (quote NOT found in the paper)")
            lines.append(f"- {j.domain}: **{j.judgement.replace('_', ' ')}** — {j.rationale}{q}")
        lines.append("")

    details = [
        f"{ev.n_in_pubmed} cited papers checked" if ev else f"Safeguards reported: {a.quality_score:.0f}/100",
        f"based on {a.text_basis.replace('_', ' ')}",
    ]
    if a.sample_size:
        details.append(f"n ≈ {a.sample_size:,}")
    if a.calibrated_low_risk is not None:
        details.append(f"calibrated chance of low risk of bias {a.calibrated_low_risk:.0%}")
    lines.append("_" + " · ".join(details) + "_")

    notes = [n for n in v.notes if not (claim_lines and n.startswith(claim_lines))] + a.warnings
    if notes:
        lines += ["", "Notes:"] + [f"- {n}" for n in notes]

    evidence = [s for s in a.signals if s.present and s.evidence]
    if evidence:
        lines += ["", "<details><summary>Evidence quoted from the paper</summary>", ""]
        lines += [f"- {s.label}: “{s.evidence}”" for s in evidence]
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


CSV_COLUMNS = [
    "pmid", "title", "journal", "year", "study_type", "verdict", "claim_type", "conclusion",
    "main_result", "main_result_significant", "why_it_holds_up", "why_to_be_careful", "notes", "pubmed_url",
]  # fmt: skip


def to_csv_row(a: Appraisal) -> dict[str, str]:
    """One spreadsheet row per paper, for literature reviews."""
    e = a.results_check.primary
    main = ""
    if e is not None:
        main = (
            e.text
            if e.kind in ("pvalue", "words")
            else f"{e.measure or 'estimate'} {e.estimate:g} (95% CI {e.ci_low:g} to {e.ci_high:g})"
        )
    return {
        "pmid": a.paper.pmid,
        "title": a.paper.title,
        "journal": a.paper.journal,
        "year": str(a.paper.year or ""),
        "study_type": a.design.design.value.replace("_", " "),
        "verdict": a.verdict.label,
        "claim_type": a.claim.kind.replace("_", " "),
        "conclusion": a.claim.text,
        "main_result": main,
        "main_result_significant": "" if e is None or e.significant is None else ("yes" if e.significant else "no"),
        "why_it_holds_up": " | ".join(a.verdict.strengths),
        "why_to_be_careful": " | ".join(a.verdict.concerns),
        "notes": " | ".join(a.verdict.notes + a.warnings),
        "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{a.paper.pmid}/",
    }
