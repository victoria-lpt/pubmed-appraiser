"""Recompute p-values from reported test statistics (in the spirit of R's `statcheck`).

Finds APA-style results such as ``t(28) = 2.20, p = .036`` or
``F(2, 57) = 3.45, p < .05`` and checks that the reported p-value is consistent
with the test statistic and degrees of freedom. Rounding of the reported
statistic is taken into account, so only genuine mismatches are flagged.
"""

from __future__ import annotations

import math
import re

from scipy import stats

from ..models import StatCheckResult

_NUM = r"-?\d*\.?\d+"
_P = r"[pP]\s*(?P<op>[<>=≤≥])\s*(?P<p>0?\.\d+|1\.0+|\d\.\d+(?:\s*[x×]\s*10\s*[-−]\s*\d+)?)"
_SEP = r"\s*[,;]\s*"

PATTERNS = {
    "t": re.compile(rf"\bt\s*\(\s*(?P<df1>\d+\.?\d*)\s*\)\s*=\s*(?P<stat>{_NUM}){_SEP}{_P}"),
    "F": re.compile(rf"\bF\s*\(\s*(?P<df1>\d+\.?\d*)\s*,\s*(?P<df2>\d+\.?\d*)\s*\)\s*=\s*(?P<stat>{_NUM}){_SEP}{_P}"),
    "r": re.compile(rf"\br\s*\(\s*(?P<df1>\d+)\s*\)\s*=\s*(?P<stat>-?0?\.\d+){_SEP}{_P}"),
    "chi2": re.compile(
        rf"(?:χ2|χ²|chi2|chi-square|chi-squared|X2)\s*\(\s*(?P<df1>\d+)(?:\s*,\s*[nN]\s*=\s*\d+)?\s*\)"
        rf"\s*=\s*(?P<stat>{_NUM}){_SEP}{_P}",
        re.IGNORECASE,
    ),
    "z": re.compile(rf"\b[zZ]\s*=\s*(?P<stat>{_NUM}){_SEP}{_P}"),
}


def _normalise(text: str) -> str:
    return text.replace("−", "-").replace("–", "-").replace(" ", " ").replace("\xa0", " ")


def _p_value(test: str, stat: float, df1: float | None, df2: float | None) -> float:
    if test == "t":
        return float(2 * stats.t.sf(abs(stat), df1))
    if test == "F":
        return float(stats.f.sf(stat, df1, df2))
    if test == "r":
        r = max(min(stat, 0.999999), -0.999999)
        t = r * math.sqrt(df1 / (1 - r * r))
        return float(2 * stats.t.sf(abs(t), df1))
    if test == "chi2":
        return float(stats.chi2.sf(stat, df1))
    if test == "z":
        return float(2 * stats.norm.sf(abs(stat)))
    raise ValueError(test)


def _decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def _parse_p(raw: str) -> float:
    raw = raw.replace(" ", "").replace("×", "x").replace("−", "-")
    if "x10" in raw:
        mant, exp = raw.split("x10")
        return float(mant) * 10 ** float(exp)
    return float(raw)


def check_statement(test: str, m: re.Match) -> StatCheckResult | None:
    stat_s = m.group("stat")
    stat = float(stat_s)
    df1 = float(m.group("df1")) if "df1" in m.groupdict() and m.group("df1") else None
    df2 = float(m.group("df2")) if "df2" in m.groupdict() and m.group("df2") else None
    if test in {"t", "F", "r", "chi2"} and (df1 is None or df1 <= 0):
        return None
    if test == "F" and (df2 is None or df2 <= 0):
        return None

    op = {"≤": "<", "≥": ">"}.get(m.group("op"), m.group("op"))
    p_raw = m.group("p")
    p_rep = _parse_p(p_raw)

    # The statistic was rounded when reported: evaluate p at both ends of its rounding interval.
    half = 0.5 * 10 ** -_decimals(stat_s)
    lo_stat, hi_stat = abs(stat) - half, abs(stat) + half
    if test == "r":
        lo_stat, hi_stat = max(lo_stat, 0.0), min(hi_stat, 0.999999)
    lo_stat = max(lo_stat, 0.0)
    p_vals = [_p_value(test, s, df1, df2) for s in (lo_stat, hi_stat)]
    p_min, p_max = min(p_vals), max(p_vals)
    p_mid = _p_value(test, abs(stat), df1, df2)

    if op == "=":
        d = _decimals(p_raw) if "x10" not in p_raw.replace(" ", "") else None
        if d:
            tol = 0.5 * 10**-d
            consistent = (p_min - tol) <= p_rep <= (p_max + tol)
        else:
            consistent = p_min * 0.95 <= p_rep <= p_max * 1.05
    elif op == "<":
        consistent = p_min < p_rep
    else:  # ">"
        consistent = p_max > p_rep

    alpha = 0.05
    if op == "=":
        reported_sig = p_rep < alpha
    elif op == "<":
        reported_sig = p_rep <= alpha
    else:
        reported_sig = False
    computed_sig = p_mid < alpha
    gross = (not consistent) and (reported_sig != computed_sig)

    return StatCheckResult(
        statement=m.group(0),
        test=test,
        reported_p=f"{op} {p_raw}",
        recomputed_p=round(p_mid, 6),
        consistent=consistent,
        gross_error=gross,
    )


def run_statcheck(text: str) -> list[StatCheckResult]:
    text = _normalise(text)
    results: list[StatCheckResult] = []
    seen: set[tuple[int, int]] = set()
    for test, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            span = m.span()
            if any(s <= span[0] < e for s, e in seen):  # z-pattern can overlap others
                continue
            seen.add(span)
            try:
                res = check_statement(test, m)
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            if res is not None:
                results.append(res)
    return results
