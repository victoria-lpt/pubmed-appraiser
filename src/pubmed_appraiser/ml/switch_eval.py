"""Validate outcome-switching detection on expert-labelled trials.

Uses the HiddenOutcomeChanges reference set (Holst et al., PLoS Medicine 2023;
github.com/Martin-R-H/HiddenOutcomeChanges): for each trial, reviewers compared the
registered primary and secondary outcomes with the publication and recorded the type
of change. The file carries the registry and publication outcome text, so detection
can be tested without network calls.

"Major switch" = a new primary, a primary taken from a secondary, a primary dropped
or demoted, or a changed measurement. Timing and aggregation changes are excluded:
they are too fine for a meaning match.

The file has no stated licence, so it is used locally only and never committed.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .outcome_match import PROMOTION_MARGIN, score

MAJOR = ["new_primary", "primary_from_secondary", "primary_omitted", "primary_to_secondary", "change_measurement"]


def _items(s: str) -> list[str]:
    s = re.sub(r"[\[\]]", " ", s)
    parts = [" ".join(x.split()) for x in re.split(r'"{2,}|";\s*"|\n', s)]
    return [x.strip(' ",;') for x in parts if len(x.strip(' ",;')) > 6]


def evaluate(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding="cp1252"), delimiter="\t"))
    data = []
    for r in rows:
        unchanged = r["pub_outcome_change_no_change"] == "1"
        major = any(r[f"pub_outcome_change_{k}"] == "1" for k in MAJOR)
        if not (unchanged or major):
            continue
        prim, sec = _items(r["p_outcome_final"]), _items(r["s_outcome_final"])
        pub = " ".join(r["pub_outcome_phrasing"].split())
        if not prim or len(pub) < 5:
            continue
        bp = max(score(p, pub)[0] for p in prim)
        bs = max((score(s, pub)[0] for s in sec), default=-1.0)
        data.append((major, r["pub_outcome_change_primary_from_secondary"] == "1", bp, bs, bool(sec)))
    y = np.array([d[0] for d in data])
    from_sec = np.array([d[1] for d in data])
    bp = np.array([d[2] for d in data])
    bs = np.array([d[3] for d in data])
    has_sec = np.array([d[4] for d in data])
    flag = has_sec & (bs > bp + PROMOTION_MARGIN)
    return {
        "trials": int(len(y)),
        "major_switches": int(y.sum()),
        "primary_from_secondary": int(from_sec.sum()),
        "auc_similarity_alone": float(roc_auc_score(y, -bp)),
        "secondary_promotion_rule": {
            "margin": PROMOTION_MARGIN,
            "flagged": int(flag.sum()),
            "precision": float(y[flag].mean()) if flag.any() else None,
            "base_rate": float(y.mean()),
            "catches_primary_from_secondary": float(flag[from_sec].mean()) if from_sec.any() else None,
            "catches_any_major_switch": float(flag[y].mean()),
            "false_alarm_rate": float(flag[~y].mean()),
        },
    }
