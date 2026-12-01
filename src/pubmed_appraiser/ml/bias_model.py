"""Risk-of-bias model trained on Cochrane reviewers' judgements (the RoBBR benchmark).

For the five standard Cochrane domains of a trial, Cochrane reviewers rated each
paper's risk of bias as low, high or unclear. We use those expert labels to:

1. **measure** how well the tool's existing rules agree with the experts, and
2. **train** one small model per domain that reads the sentences relevant to that
   domain and predicts P(low risk), then compare it with the rules on unseen papers.

Data: https://huggingface.co/datasets/RoBBR-Benchmark/RoBBR (CC BY-NC 4.0, non-commercial).
The data and the trained model stay local (git-ignored); only the code and the
measured accuracy are published.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline

from ..checks.signals import SPECS
from ..models import BiasDomain, StudyDesign
from .design import MODEL_DIR
from .sentence_roles import split_sentences

BIAS_MODEL_PATH = MODEL_DIR / "bias_domains.joblib"
MIN_USEFUL = 0.60  # balanced accuracy below this is too close to chance (0.50) to show users


@dataclass(frozen=True)
class Domain:
    key: str
    label: str
    match: re.Pattern  # how RoBBR names this domain
    signals: tuple[str, ...]  # existing rule signals that indicate low risk
    relevant: re.Pattern  # sentences worth reading for this domain


def _rx(s: str) -> re.Pattern:
    return re.compile(s, re.IGNORECASE)


DOMAINS = [
    Domain(
        "sequence_generation",
        "Random sequence generation",
        _rx(r"^random sequence generation"),
        ("sequence_generation",),
        _rx(r"random|allocat|sequence|block|stratif|computer|envelope|lottery|coin|table of random"),
    ),
    Domain(
        "allocation_concealment",
        "Allocation concealment",
        _rx(r"^allocation concealment"),
        ("allocation_concealment",),
        _rx(r"conceal|envelope|opaque|sealed|central|pharmacy|allocat|sequential|telephone|web-based|independent"),
    ),
    Domain(
        "blinding",
        "Blinding of participants, personnel and assessors",
        _rx(r"^blinding"),
        ("blinding",),
        _rx(r"blind|mask|placebo|open[- ]label|identical|unaware|sham|double|single|assessor"),
    ),
    Domain(
        "incomplete_outcome_data",
        "Incomplete outcome data",
        _rx(r"^incomplete outcome data"),
        ("attrition", "itt"),
        _rx(
            r"lost to|loss to|drop|withdr|follow-up|followed|intention|itt|per[- ]protocol|missing|exclud|complet|analy[sz]ed"
        ),
    ),
    Domain(
        "selective_reporting",
        "Selective reporting",
        _rx(r"^selective (?:outcome )?reporting"),
        ("registration",),
        _rx(r"regist|protocol|primary outcome|secondary outcome|prespecified|pre-specified|nct\d|isrctn|outcome"),
    ),
]
_SIGNAL = {s.key: s for s in SPECS}


def domain_of(bias_name: str) -> Domain | None:
    for d in DOMAINS:
        if d.match.search(bias_name.strip()):
            return d
    return None


# --- data ---------------------------------------------------------------------------


def load_robbr(path: Path) -> list[dict]:
    """Rows of {doi, domain, label, text}; only the five standard domains, one row per paper and domain."""
    raw = json.loads(path.read_text())
    rows, seen = [], set()
    for r in raw.values() if isinstance(raw, dict) else raw:
        d = domain_of(r["bias"])
        key = (r["paper_doi"].lower(), d.key if d else None)
        if d is None or key in seen:
            continue  # e.g. both "blinding of participants" and "of assessors": keep the first
        seen.add(key)
        rows.append({"doi": key[0], "domain": d.key, "label": r["label"], "text": r["full_paper"]})
    return rows


def relevant_text(text: str, domain: Domain, max_sentences: int = 40) -> str:
    sents = [s for s in split_sentences(text.replace("\n", " ")) if domain.relevant.search(s)]
    return " ".join(sents[:max_sentences]) or "__none__"


# --- the existing rules as a predictor ------------------------------------------------


def rules_predict_low(text: str, domain: Domain) -> bool:
    """What the hand-written safeguard rules say: low risk if any linked signal is found (and not vetoed)."""
    from ..checks.signals import _find

    return any(_find(_SIGNAL[k], text) is not None for k in domain.signals)


# --- model ------------------------------------------------------------------------------


def _pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30_000)),
            ("clf", LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")),
        ]
    )


def _hybrid_text(text: str, domain: Domain) -> str:
    """Domain-relevant sentences plus the rule's answer as a token, so the model learns when to trust the rule."""
    rule = rules_predict_low(text, domain)
    return relevant_text(text, domain) + (" __rule_low__ __rule_low__" if rule else " __rule_notlow__")


def dedupe(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        k = (r["doi"], r["domain"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def cross_validate_and_train(
    rows: list[dict], path: Path = BIAS_MODEL_PATH, folds: int = 5, extra_rows: list[dict] | None = None
) -> dict:
    """`rows` are cross-validated (the test set); `extra_rows` (other papers) only ever add training data."""
    """Paper-grouped cross-validation of rules vs model per domain; ship whichever agrees better with experts."""
    from sklearn.model_selection import GroupKFold

    rows = dedupe(rows)
    test_dois = {r["doi"] for r in rows}
    extra = [r for r in dedupe(extra_rows or []) if r["doi"] not in test_dois]
    report: dict = {
        "n_papers": len(test_dois),
        "n_judgements": len(rows),
        "n_extra_training_papers": len({r["doi"] for r in extra}),
        "n_extra_training_judgements": len(extra),
        "domains": {},
    }
    bundle: dict = {"models": {}, "method": {}, "rule_rates": {}, "report": report}
    all_y, all_rules, all_used = [], [], []
    for d in DOMAINS:
        rs = [r for r in rows if r["domain"] == d.key]
        y = np.array([r["label"] == "low" for r in rs])
        groups = [r["doi"] for r in rs]
        rule = np.array([rules_predict_low(r["text"], d) for r in rs])
        feats = [_hybrid_text(r["text"], d) for r in rs]
        ex = [r for r in extra if r["domain"] == d.key]
        ex_feats = [_hybrid_text(r["text"], d) for r in ex]
        ex_y = [r["label"] == "low" for r in ex]
        p = np.zeros(len(rs))
        for tr, te in GroupKFold(n_splits=folds).split(feats, y, groups):
            fit_x = [feats[i] for i in tr] + ex_feats
            fit_y = list(y[tr]) + ex_y
            p[te] = _pipeline().fit(fit_x, fit_y).predict_proba([feats[i] for i in te])[:, 1]
        rules_bal = balanced_accuracy_score(y, rule)
        model_bal = balanced_accuracy_score(y, p >= 0.5)
        # Pick per domain; neither counts if it is close to chance (selective reporting needs the registry check).
        best = max(rules_bal, model_bal)
        method = "none" if best < MIN_USEFUL else ("model" if model_bal > rules_bal else "rules")
        # What the rule's answer is worth, measured: P(expert says low | rule says low / not low).
        rates = {
            "if_rule_low": float(y[rule].mean()) if rule.any() else 0.5,
            "if_rule_not_low": float(y[~rule].mean()) if (~rule).any() else 0.5,
        }
        report["domains"][d.key] = {
            "n": len(rs),
            "n_extra_training": len(ex),
            "share_low": float(y.mean()),
            "rules_balanced_accuracy": float(rules_bal),
            "model_balanced_accuracy": float(model_bal),
            "model_auc": float(roc_auc_score(y, p)),
            "used": method,
            **rates,
        }
        bundle["method"][d.key] = method
        bundle["rule_rates"][d.key] = rates
        if method == "model":
            bundle["models"][d.key] = _pipeline().fit(feats + ex_feats, list(y) + ex_y)
        if method != "none":
            all_y += list(y)
            all_rules += list(rule)
            all_used += list(p >= 0.5) if method == "model" else list(rule)
    y = np.array(all_y)
    report["overall_used_domains"] = {
        "rules_accuracy": float(accuracy_score(y, all_rules)),
        "rules_balanced_accuracy": float(balanced_accuracy_score(y, all_rules)),
        "shipped_accuracy": float(accuracy_score(y, all_used)),
        "shipped_balanced_accuracy": float(balanced_accuracy_score(y, all_used)),
        "n_judgements": int(len(y)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    _load.cache_clear()
    return report


@lru_cache(maxsize=1)
def _load(path: str = str(BIAS_MODEL_PATH)):
    p = Path(path)
    return joblib.load(p) if p.exists() else None


def available() -> bool:
    return _load() is not None


def predict(text: str, design: StudyDesign) -> list[BiasDomain] | None:
    """Per Cochrane domain: P(low risk of bias) and how it was judged. Randomised trials only (the training data)."""
    bundle = _load()
    if bundle is None or design is not StudyDesign.RCT or not text:
        return None
    out = []
    for d in DOMAINS:
        method = bundle["method"].get(d.key, "none")
        if method == "none":
            continue
        if method == "model":
            p = float(bundle["models"][d.key].predict_proba([_hybrid_text(text, d)])[0, 1])
        else:
            rates = bundle["rule_rates"][d.key]
            p = rates["if_rule_low"] if rules_predict_low(text, d) else rates["if_rule_not_low"]
        acc = bundle["report"]["domains"][d.key][f"{'model' if method == 'model' else 'rules'}_balanced_accuracy"]
        out.append(BiasDomain(key=d.key, label=d.label, p_low=p, method=method, validated_accuracy=acc))
    return out


def domain_label(key: str) -> str:
    return next(d.label for d in DOMAINS if d.key == key)
