"""Does the final verdict agree with Cochrane reviewers' overall view of a trial?

RoBBR gives Cochrane's risk-of-bias rating per domain for 202 trials. We derive the
usual overall rating — high if any domain is high, low if all are low, otherwise
unclear — and run the full appraisal on each paper.

The bias model was trained on these same papers, so the evaluation uses
*out-of-fold* domain predictions: each paper's domains are judged by models trained
only on the other papers. Results are also reported with no bias model at all.

Caveat: the verdict asks "does this study back its conclusion?", which includes
claim fit and the paper's numbers; Cochrane's rating is about bias only. Agreement
is therefore expected to be partial — the question is whether it goes the right way.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ..models import BiasDomain, Paper
from ..pubmed import NCBIClient
from . import bias_model as bm


def overall_labels(rows: list[dict]) -> dict[str, str]:
    by_doi: dict[str, list[str]] = {}
    for r in rows:
        by_doi.setdefault(r["doi"], []).append(r["label"])
    out = {}
    for doi, labels in by_doi.items():
        if len(labels) < 3:
            continue  # too few domains rated to say anything overall
        out[doi] = "high" if "high" in labels else "low" if all(x == "low" for x in labels) else "unclear"
    return out


def fetch_papers(dois: list[str], texts: dict[str, str], cache: Path) -> dict[str, Paper]:
    if cache.exists():
        return {d: Paper(**json.loads(v)) for d, v in json.loads(cache.read_text()).items()}
    papers: dict[str, Paper] = {}
    with NCBIClient() as ncbi:
        for doi in dois:
            ids = ncbi.search(f'"{doi}"[doi]', retmax=1)
            p = ncbi.fetch(ids, with_full_text=False)[0] if ids else Paper(pmid="", title="")
            p.full_text = texts[doi]
            papers[doi] = p
    cache.write_text(json.dumps({d: p.model_dump_json() for d, p in papers.items()}))
    return papers


def out_of_fold_bias(rows: list[dict], folds: int = 5) -> dict[str, list[BiasDomain]]:
    """Per paper text hash: domain judgements from models that never saw that paper."""
    rows = bm.dedupe(rows)
    full = joblib_load_report()
    out: dict[str, list[BiasDomain]] = {}
    for d in bm.DOMAINS:
        method = full["method"].get(d.key, "none")
        if method == "none":
            continue
        rs = [r for r in rows if r["domain"] == d.key]
        y = np.array([r["label"] == "low" for r in rs])
        groups = [r["doi"] for r in rs]
        acc = full["report"]["domains"][d.key][f"{method}_balanced_accuracy"]
        for tr, te in GroupKFold(n_splits=folds).split(rs, y, groups):
            if method == "model":
                feats = [bm._hybrid_text(r["text"], d) for r in rs]
                pipe = bm._pipeline().fit([feats[i] for i in tr], y[tr])
                probs = pipe.predict_proba([feats[i] for i in te])[:, 1]
            else:
                rule = np.array([bm.rules_predict_low(r["text"], d) for r in rs])
                low_if = y[tr][rule[tr]].mean() if rule[tr].any() else 0.5
                low_if_not = y[tr][~rule[tr]].mean() if (~rule[tr]).any() else 0.5
                probs = np.where(rule[te], low_if, low_if_not)
            for i, p in zip(te, probs, strict=True):
                key = _key(rs[i]["text"])
                out.setdefault(key, []).append(
                    BiasDomain(key=d.key, label=d.label, p_low=float(p), method=method, validated_accuracy=acc)
                )
    return out


def joblib_load_report() -> dict:
    bundle = bm._load()
    if bundle is None:
        raise RuntimeError("Run `pubmed-appraiser train-bias` first.")
    return bundle


def _key(text: str) -> str:
    return hashlib.sha1(text[:5000].encode()).hexdigest()


def evaluate(robbr_dir: Path, registry: bool = True) -> dict:
    import pubmed_appraiser.pipeline as pl

    from ..llm.base import NoLLM

    rows = bm.dedupe([r for f in sorted(robbr_dir.glob("Main_task_Cochrane_*.json")) for r in bm.load_robbr(f)])
    labels = overall_labels(rows)
    texts = {r["doi"]: r["text"] for r in rows}
    papers = fetch_papers(sorted(labels), texts, robbr_dir / "papers_cache.json")
    oof = out_of_fold_bias(rows)

    results = {}
    original = pl.predict_bias
    try:
        text_for_key: dict[str, str] = {}  # appraisal text -> RoBBR text, to look up out-of-fold judgements

        def oof_predict(text: str, design, _map=text_for_key) -> list[BiasDomain] | None:
            raw = _map.get(text)
            return oof.get(_key(raw)) if raw else None

        for variant in ("no_bias_model", "with_bias_model"):
            pl.predict_bias = (lambda text, design: None) if variant == "no_bias_model" else oof_predict
            ranks, scores, y = [], [], []
            for doi, lab in labels.items():
                p = papers[doi].model_copy(deep=True)
                # Make sure the trial is judged as a trial (all RoBBR papers are trials from Cochrane reviews).
                if "Randomized Controlled Trial" not in p.publication_types:
                    p.publication_types = [*p.publication_types, "Randomized Controlled Trial"]
                text_for_key[p.text] = texts[doi]
                a = pl.appraise_paper(p, llm=NoLLM(), registry=registry)
                ranks.append(a.verdict.rank)
                scores.append(a.quality_score)
                y.append(lab)
            results[variant] = _summarise(np.array(ranks), np.array(scores), y)
    finally:
        pl.predict_bias = original
    results["n_papers"] = len(labels)
    results["overall_labels"] = {
        k: int(v) for k, v in zip(*np.unique(list(labels.values()), return_counts=True), strict=True)
    }
    return results


_ORDER = {"high": 0, "unclear": 1, "low": 2}
_VERDICTS = {4: "Supported", 3: "Mostly supported", 2: "Weakly supported", 1: "Not supported", 0: "Unreliable"}


def _summarise(ranks: np.ndarray, scores: np.ndarray, y: list[str]) -> dict:
    yo = np.array([_ORDER[v] for v in y])
    low = yo == 2
    table = {}
    for r in sorted(set(ranks.tolist()), reverse=True):
        m = ranks == r
        table[_VERDICTS[r]] = {
            "papers": int(m.sum()),
            "cochrane_low": float((yo[m] == 2).mean()),
            "cochrane_unclear": float((yo[m] == 1).mean()),
            "cochrane_high": float((yo[m] == 0).mean()),
        }
    return {
        "spearman_verdict_vs_cochrane": float(spearmanr(ranks, yo).statistic),
        "auc_verdict_for_low_risk": float(roc_auc_score(low, ranks)) if 0 < low.mean() < 1 else None,
        "auc_verdict_for_not_high_risk": float(roc_auc_score(yo > 0, ranks)) if 0 < (yo > 0).mean() < 1 else None,
        "auc_safeguard_score_for_low_risk": float(roc_auc_score(low, scores)) if 0 < low.mean() < 1 else None,
        "by_verdict": table,
    }


# --- learning how to combine the checks ------------------------------------------------------

_CLAIMS = ["effect", "no_effect", "association", "descriptive"]
_DOMAIN_KEYS = [d.key for d in bm.DOMAINS]


def combined_features(a) -> np.ndarray:
    """Everything the appraisal knows, as numbers: the original calibration features plus claim fit,
    main-result significance, per-check findings and the domain judgements."""
    from .calibrate import features as base_features

    v = list(base_features(a))
    v += [float(a.claim.kind == k) for k in _CLAIMS] + [float(a.claim.hedged)]
    prim = a.results_check.primary
    v += [
        np.nan if prim is None or prim.significant is None else float(prim.significant),
        float(a.results_check.n_estimates),
        float(a.results_check.n_significant),
    ]
    p_low = {b.key: b.p_low for b in a.bias_domains}
    v += [p_low.get(k, np.nan) for k in _DOMAIN_KEYS]
    v += [
        float(len(a.verdict.strengths)),
        float(len(a.verdict.concerns)),
        float(a.verdict.rank),
        float(sum(f.downgrade for f in a.results_check.findings)),
        float(sum(f.polarity == "concern" for c in a.registry_checks for f in c.findings)),
        float(any(c.record for c in a.registry_checks)),
    ]
    return np.array(v, dtype=float)


def appraise_all(robbr_dir: Path, registry: bool = True) -> tuple[list, list[str]]:
    """Appraise every labelled RoBBR trial with out-of-fold domain judgements."""
    import pubmed_appraiser.pipeline as pl

    from ..llm.base import NoLLM

    rows = bm.dedupe([r for f in sorted(robbr_dir.glob("Main_task_Cochrane_*.json")) for r in bm.load_robbr(f)])
    labels = overall_labels(rows)
    texts = {r["doi"]: r["text"] for r in rows}
    papers = fetch_papers(sorted(labels), texts, robbr_dir / "papers_cache.json")
    oof = out_of_fold_bias(rows)
    text_for_key: dict[str, str] = {}

    def oof_predict(text: str, design, _map=text_for_key) -> list[BiasDomain] | None:
        raw = _map.get(text)
        return oof.get(_key(raw)) if raw else None

    original, pl.predict_bias = pl.predict_bias, oof_predict
    appraisals, y = [], []
    try:
        for doi, lab in labels.items():
            p = papers[doi].model_copy(deep=True)
            if "Randomized Controlled Trial" not in p.publication_types:
                p.publication_types = [*p.publication_types, "Randomized Controlled Trial"]
            text_for_key[p.text] = texts[doi]
            appraisals.append(pl.appraise_paper(p, llm=NoLLM(), registry=registry))
            y.append(lab)
    finally:
        pl.predict_bias = original
    return appraisals, y


def learned_vs_rules(appraisals: list, y: list[str], repeats: int = 10, seed: int = 0) -> dict:
    """Repeated 5-fold CV: does a learned combination of the checks beat the hand-set verdict?"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x_all = np.vstack([combined_features(a) for a in appraisals])
    # Drop inputs that are empty or constant on this data (e.g. signals that never apply to trials).
    keep = [j for j in range(x_all.shape[1]) if np.unique(x_all[~np.isnan(x_all[:, j]), j]).size > 1]
    x = x_all[:, keep]
    low = np.array([v == "low" for v in y])
    not_high = np.array([v != "high" for v in y])
    ranks = np.array([a.verdict.rank for a in appraisals], dtype=float)
    models = {
        "logistic": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)
        ),
        "boosting": lambda: HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=150),
    }
    out: dict = {"n": int(len(y)), "n_low": int(low.sum()), "n_not_high": int(not_high.sum())}
    for target_name, target in (("low_risk", low), ("not_high_risk", not_high)):
        res = {"rules_verdict_auc": float(roc_auc_score(target, ranks))}
        for name, make in models.items():
            aucs = []
            for r in range(repeats):
                pred = np.zeros(len(target))
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(x, target):
                    pred[te] = make().fit(x[tr], target[tr]).predict_proba(x[te])[:, 1]
                aucs.append(roc_auc_score(target, pred))
            res[f"{name}_auc_mean"] = float(np.mean(aucs))
            res[f"{name}_auc_sd"] = float(np.std(aucs))
        out[target_name] = res
    # Which inputs the (scaled) logistic model leans on, fitted on everything, for interpretation only.
    lr = models["logistic"]().fit(x, low)
    names = [feature_names()[j] for j in keep]
    coefs = lr[-1].coef_[0]
    order = np.argsort(-np.abs(coefs))[:10]
    out["top_inputs_for_low_risk"] = [(names[i], round(float(coefs[i]), 3)) for i in order]
    return out


def feature_names() -> list[str]:
    from .calibrate import FEATURE_NAMES

    return [
        *FEATURE_NAMES,
        *[f"claim:{k}" for k in _CLAIMS],
        "claim_hedged",
        "primary_significant",
        "n_estimates",
        "n_significant",
        *[f"p_low:{k}" for k in _DOMAIN_KEYS],
        "n_strengths",
        "n_concerns",
        "verdict_rank",
        "results_downgrades",
        "registry_concerns",
        "has_registry_record",
    ]


RISK_MODEL_PATH = bm.MODEL_DIR / "risk_estimate.joblib"


def train_risk_model(
    appraisals: list, y: list[str], cv_auc: float, learner: str = "logistic", path: Path = RISK_MODEL_PATH
) -> None:
    """Fit the learned combination on all trials and save it with its cross-validated AUC.

    It predicts P(Cochrane reviewers rate the trial low risk of bias overall). Trained on RoBBR
    (CC BY-NC 4.0), so it stays local like the bias model."""
    import joblib
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier

    x_all = np.vstack([combined_features(a) for a in appraisals])
    keep = [j for j in range(x_all.shape[1]) if np.unique(x_all[~np.isnan(x_all[:, j]), j]).size > 1]
    low = np.array([v == "low" for v in y])
    if learner == "boosting":
        base = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=150)
    else:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        base = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)
        )
    model = CalibratedClassifierCV(base, method="sigmoid", cv=5).fit(x_all[:, keep], low)
    joblib.dump(
        {"model": model, "keep": keep, "n_features": x_all.shape[1], "cv_auc": cv_auc, "learner": learner}, path
    )
    _risk_model.cache_clear()


@lru_cache(maxsize=1)
def _risk_model():
    import joblib

    return joblib.load(RISK_MODEL_PATH) if RISK_MODEL_PATH.exists() else None


def predict_risk(appraisal) -> tuple[float, float] | None:
    """(P(low risk of bias overall, Cochrane-style), validated AUC) for randomised trials, if the model exists."""
    from ..models import StudyDesign

    bundle = _risk_model()
    if bundle is None or appraisal.design.design is not StudyDesign.RCT:
        return None
    x = combined_features(appraisal)
    if x.shape[0] != bundle["n_features"]:
        return None  # features changed since training: retrain rather than guess
    p = float(bundle["model"].predict_proba(x[bundle["keep"]].reshape(1, -1))[0, 1])
    return p, float(bundle["cv_auc"])
