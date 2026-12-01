"""Compare a published trial with what its authors registered beforehand.

Uses the free ClinicalTrials.gov API v2 (https://clinicaltrials.gov/data-api/api).
Registration is a public, time-stamped promise made *before* results are known,
so differences between the registry and the paper are factual red flags:

* registered after the study started  → outcomes could be chosen after seeing data
* primary outcome not the one registered → possible outcome switching
* paper says blinded / randomised, registry says not
* far fewer participants than planned, trial stopped early, results never posted
"""

from __future__ import annotations

import re
from datetime import date

import httpx

from .models import Finding, Paper, RegistryCheck, RegistryRecord, Signal

CTGOV = "https://clinicaltrials.gov/api/v2/studies"
_FIELDS = ",".join(
    [
        "protocolSection.identificationModule.briefTitle",
        "protocolSection.statusModule",
        "protocolSection.designModule",
        "protocolSection.outcomesModule",
        "hasResults",
    ]
)

# Words that appear in almost every outcome description and carry no meaning for matching.
_GENERIC = set(
    """the and for with from that this were was are will been have has into over than then their there these those
    which while within without after before during between among each other such more most less least number
    proportion percentage rate rates change changes baseline measured measure measures assessed assessment
    participants patients subjects people group groups arm arms score scores scale level levels time point points
    week weeks month months year years day days primary outcome outcomes endpoint end defined define total mean
    using based follow followup up any all including include includes occurrence incidence first per study
    trial randomization randomisation visit visits evaluated evaluate evaluation via also reported""".split()
)

# Plain-language names for registry design codes.
_MASKING = {"NONE": "no blinding (open label)", "SINGLE": "single-blind", "DOUBLE": "double-blind",
            "TRIPLE": "triple-blind", "QUADRUPLE": "quadruple-blind"}  # fmt: skip
_SECONDARY = re.compile(
    r"secondary analys[ie]s|post[- ]hoc analys[ie]s|ancillary|sub-?stud(?:y|ies)|exploratory analys[ie]s|"
    r"pre-?specified secondary|follow-?up (?:study|analysis) of|long-term follow-?up|extension study|"
    r"cost-?effectiveness|protocol for|study protocol|rationale and design",
    re.IGNORECASE,
)


def fetch_record(trial_id: str, client: httpx.Client | None = None) -> RegistryRecord:
    own = client is None
    client = client or httpx.Client(timeout=20.0, headers={"User-Agent": "pubmed-appraiser"})
    try:
        resp = client.get(f"{CTGOV}/{trial_id}", params={"fields": _FIELDS})
        resp.raise_for_status()
        data = resp.json()
    finally:
        if own:
            client.close()
    return parse_record(trial_id, data)


def parse_record(trial_id: str, data: dict) -> RegistryRecord:
    ps = data.get("protocolSection", {})
    status = ps.get("statusModule", {})
    design = ps.get("designModule", {})
    info = design.get("designInfo", {})
    enrol = design.get("enrollmentInfo", {})
    return RegistryRecord(
        trial_id=trial_id,
        url=f"https://clinicaltrials.gov/study/{trial_id}",
        title=ps.get("identificationModule", {}).get("briefTitle", ""),
        study_type=design.get("studyType"),
        allocation=info.get("allocation"),
        masking=(info.get("maskingInfo") or {}).get("masking"),
        enrollment=enrol.get("count"),
        enrollment_type=enrol.get("type"),
        start_date=(status.get("startDateStruct") or {}).get("date"),
        first_submitted=status.get("studyFirstSubmitDate"),
        primary_completion=(status.get("primaryCompletionDateStruct") or {}).get("date"),
        status=status.get("overallStatus"),
        why_stopped=status.get("whyStopped"),
        has_results=data.get("hasResults"),
        primary_outcomes=[o.get("measure", "") for o in ps.get("outcomesModule", {}).get("primaryOutcomes", [])],
        secondary_outcomes=[o.get("measure", "") for o in ps.get("outcomesModule", {}).get("secondaryOutcomes", [])],
    )


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    parts = [int(p) for p in s.split("-")]
    if len(parts) == 2:  # month precision: assume the last day so we never flag on rounding
        y, m = parts
        nxt = date(y + (m == 12), m % 12 + 1, 1)
        return date.fromordinal(nxt.toordinal() - 1)
    return date(*parts[:3])


def _stems(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9\-]{2,}", text.lower())
    return {w[:6] for w in words if w not in _GENERIC and len(w) > 3}


def outcome_overlap(registered: str, reported: str) -> float:
    """Share of the registered outcome's key terms that also appear in the reported text (0-1)."""
    reg = _stems(registered)
    if not reg:
        return 1.0
    return len(reg & _stems(reported)) / len(reg)


def check_registry(
    paper: Paper,
    record: RegistryRecord,
    stated_primary: str | None,
    sample_size: int | None,
    signals: list[Signal],
) -> list[Finding]:
    src = f"ClinicalTrials.gov {record.trial_id}"
    f: list[Finding] = []
    is_secondary_report = bool(_SECONDARY.search(f"{paper.title} {paper.abstract[:600]}"))
    if is_secondary_report:
        f.append(
            Finding(
                text="This paper appears to be a secondary or follow-up report of the registered study, so its "
                "outcomes and sample size are not expected to match the registry exactly.",
                polarity="note",
                source=src,
            )
        )

    # 1. Registered before the study started?
    start, submitted = _parse_date(record.start_date), _parse_date(record.first_submitted)
    if start and submitted:
        late_days = (submitted - start).days
        if late_days > 60:
            f.append(
                Finding(
                    text=f"Registered late: the study started {record.start_date} but was only registered on "
                    f"{record.first_submitted} (~{late_days // 30} months later), so the outcomes could have been "
                    "chosen after data were already coming in.",
                    polarity="concern",
                    # Shown, but not scored: Cochrane reviewers did not rate late-registered trials as
                    # more biased (72% low risk vs 78%; RoBBR, see README), so it doesn't lower the verdict.
                    downgrade=0,
                    source=src,
                )
            )
        else:
            f.append(
                Finding(
                    text=f"Registered before the study began ({record.first_submitted}, start {record.start_date}), "
                    "so the plan was public before any results.",
                    polarity="strength",
                    source=src,
                )
            )

    # 2. Same primary outcome as registered?
    # Validated on 201 expert-checked trials (HiddenOutcomeChanges, see README): a weak meaning match on its own
    # did not identify real switches, but "the reported primary looks like a registered *secondary*" did
    # (catches 79% of primary-from-secondary switches; right 46% of the time when it fires, vs a 24% base rate).
    if record.primary_outcomes and not is_secondary_report:
        from .ml.outcome_match import compare, secondary_promoted

        reported = stated_primary or paper.abstract
        m = compare(record.primary_outcomes, reported, context=paper.text)
        reg = m.registered
        reg_short = reg if len(reg) <= 160 else reg[:157] + "…"
        how = f"similarity {m.similarity:.2f}"
        promoted = (
            secondary_promoted(record.primary_outcomes, record.secondary_outcomes, stated_primary, paper.text)
            if stated_primary
            else None
        )
        if promoted:
            sec = promoted if len(promoted) <= 160 else promoted[:157] + "…"
            f.append(
                Finding(
                    text=f"Possible outcome switching: the paper's primary outcome (“{stated_primary}”) looks more like "
                    f"a registered *secondary* outcome (“{sec}”) than the registered primary (“{reg_short}”). In "
                    "expert-checked trials this pattern was a real switch about half the time, so check it.",
                    polarity="concern",
                    downgrade=0,
                    source=src,
                )
            )
        elif m.verdict == "match":
            f.append(
                Finding(
                    text=f"The paper's primary outcome matches the registered one (“{reg_short}”; {how}).",
                    polarity="strength",
                    source=src,
                )
            )
        else:
            f.append(
                Finding(
                    text=f"The reported primary outcome only partly matches the registered one (“{reg_short}”; {how}) "
                    "— worth comparing the two.",
                    polarity="note",
                    source=src,
                )
            )

    # 3. Design claims vs registry.
    present = {s.key for s in signals if s.present}
    if "blinding" in present and record.masking == "NONE":
        f.append(
            Finding(
                text="The paper describes blinding, but the registry records the trial as open label (no masking).",
                polarity="concern",
                downgrade=1,
                source=src,
            )
        )
    elif record.masking in ("DOUBLE", "TRIPLE", "QUADRUPLE"):
        f.append(
            Finding(
                text=f"Registry confirms the trial was {_MASKING[record.masking]}.", polarity="strength", source=src
            )
        )
    if "randomisation" in present and record.allocation == "NON_RANDOMIZED":
        f.append(
            Finding(
                text="The paper describes randomisation, but the registry records the allocation as non-randomised.",
                polarity="concern",
                downgrade=1,
                source=src,
            )
        )

    # 4. Size and completion.
    if record.enrollment and sample_size and not is_secondary_report:
        ratio = sample_size / record.enrollment
        if record.enrollment_type == "ESTIMATED" and ratio < 0.8:
            f.append(
                Finding(
                    text=f"Recruited fewer than planned: about {sample_size:,} people vs {record.enrollment:,} "
                    "planned, so the study may be underpowered.",
                    polarity="concern",
                    source=src,
                )
            )
        elif record.enrollment_type == "ACTUAL" and not 0.8 <= ratio <= 1.25:
            f.append(
                Finding(
                    text=f"The paper reports about {sample_size:,} participants but the registry records "
                    f"{record.enrollment:,} enrolled — check who was excluded from the analysis.",
                    polarity="note",
                    source=src,
                )
            )
    if record.status in ("TERMINATED", "SUSPENDED", "WITHDRAWN"):
        why = f" Reason given: “{record.why_stopped}”." if record.why_stopped else ""
        f.append(
            Finding(
                text=f"The registry lists the trial as {record.status.lower()}.{why} Results from trials stopped early "
                "tend to overestimate effects.",
                polarity="concern",
                downgrade=1
                if record.why_stopped and re.search(r"benefit|efficacy|interim", record.why_stopped, re.I)
                else 0,
                source=src,
            )
        )
    completion = _parse_date(record.primary_completion)
    if (
        record.study_type == "INTERVENTIONAL"
        and record.has_results is False
        and completion
        and (date.today() - completion).days > 2 * 365
    ):
        f.append(
            Finding(
                text="Results were never posted to the registry, although the trial finished over two years ago.",
                polarity="note",
                source=src,
            )
        )
    return f


def run_registry_checks(
    paper: Paper, stated_primary: str | None, sample_size: int | None, signals: list[Signal], max_trials: int = 3
) -> list[RegistryCheck]:
    checks: list[RegistryCheck] = []
    if not paper.trial_ids:
        return checks
    with httpx.Client(timeout=20.0, headers={"User-Agent": "pubmed-appraiser"}) as client:
        for tid in paper.trial_ids[:max_trials]:
            try:
                rec = fetch_record(tid, client)
            except (httpx.HTTPError, ValueError) as exc:
                checks.append(RegistryCheck(trial_id=tid, error=f"Could not read registry record: {exc}"))
                continue
            checks.append(
                RegistryCheck(
                    trial_id=tid, record=rec, findings=check_registry(paper, rec, stated_primary, sample_size, signals)
                )
            )
    return checks
