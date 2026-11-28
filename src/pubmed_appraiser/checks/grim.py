"""GRIM test (Brown & Heathers, 2016): is a reported mean arithmetically possible?

For integer-valued data (Likert items, counts) with sample size n, every possible
mean is k/n for some integer k. A mean reported to d decimals that no k/n rounds
to is impossible. The test is only informative when n < 10**d.

Extraction is deliberately conservative: only explicit ``M = x.xx ... n = N``
pairs inside one sentence fragment are tested, and results are reported as
"needs a human look", never as proof of misconduct (the data may not be integer).
"""

from __future__ import annotations

import math
import re

from ..models import GrimResult


def grim_consistent(mean: float, n: int, decimals: int, items: int = 1) -> bool:
    """True if some integer total over n*items observations rounds to `mean`."""
    if n <= 0:
        return True
    denom = n * items
    if denom >= 10**decimals:
        return True  # test has no power here
    target = round(mean, decimals)
    k = mean * denom
    for cand in (math.floor(k), math.ceil(k)):
        for c in (cand - 1, cand, cand + 1):
            # Accept either rounding convention (half-up or banker's).
            v = c / denom
            if round(v, decimals) == target or math.floor(v * 10**decimals + 0.5) / 10**decimals == target:
                return True
    return False


_PAIR = re.compile(
    r"\b(?:M|mean)\s*=\s*(?P<mean>\d+\.(?P<dec>\d{2,3}))\b(?:[^.;()]|\.(?=\d)){0,60}?\b[nN]\s*=\s*(?P<n>\d{1,3})\b"
    r"|\b[nN]\s*=\s*(?P<n2>\d{1,3})\b(?:[^.;()]|\.(?=\d)){0,60}?\b(?:M|mean)\s*=\s*(?P<mean2>\d+\.(?P<dec2>\d{2,3}))\b"
)


def run_grim(text: str) -> list[GrimResult]:
    out = []
    for m in _PAIR.finditer(text):
        if m.group("mean"):
            mean_s, n_s = m.group("mean"), m.group("n")
        else:
            mean_s, n_s = m.group("mean2"), m.group("n2")
        decimals = len(mean_s.split(".")[1])
        n = int(n_s)
        if n >= 10**decimals or n < 2:
            continue
        out.append(
            GrimResult(
                statement=m.group(0),
                mean=float(mean_s),
                n=n,
                consistent=grim_consistent(float(mean_s), n, decimals),
            )
        )
    return out
