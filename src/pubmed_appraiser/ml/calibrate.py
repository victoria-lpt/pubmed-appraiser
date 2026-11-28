"""Learn how the appraisal features map onto expert quality ratings.

The default verdict uses transparent hand-set weights. If you have expert labels
(e.g. Cochrane risk-of-bias judgements from the RoBBR benchmark, or your own
ratings), `pubmed-appraiser calibrate labels.csv` fits a gradient-boosted model
on the same features, reports cross-validated AUC, and from then on every
appraisal also shows a *calibrated probability of low risk of bias*.

labels.csv needs two columns: ``pmid`` and ``label`` where label is 1 for
low risk of bias / good quality and 0 for high risk / poor quality.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ..checks.signals import SPECS
from ..models import Appraisal, StudyDesign
from .design import MODEL_DIR

CALIBRATOR_PATH = MODEL_DIR / "quality_calibrator.joblib"

FEATURE_NAMES: list[str] = (
    [f"signal:{s.key}" for s in SPECS]
    + [f"design:{d.value}" for d in StudyDesign]
    + [
        "evidence_level",
        "log_sample_size",
        "sample_size_missing",
        "full_text",
        "statcheck_n",
        "statcheck_inconsistent",
        "statcheck_gross",
        "grim_inconsistent",
        "retracted",
        "log_rcr",
        "rule_quality_score",
    ]
)


def features(a: Appraisal) -> np.ndarray:
    present = {s.key: s.present for s in a.signals}
    v: list[float] = []
    # Signal not applicable to this design → NaN (gradient boosting handles missing natively).
    v += [float(present[s.key]) if s.key in present else math.nan for s in SPECS]
    v += [float(a.design.design == d) for d in StudyDesign]
    v += [
        float(a.evidence_level),
        math.log10(a.sample_size) if a.sample_size else math.nan,
        float(a.sample_size is None),
        float(a.text_basis == "full_text"),
        float(len(a.integrity.statcheck)),
        float(sum(not r.consistent for r in a.integrity.statcheck)),
        float(sum(r.gross_error for r in a.integrity.statcheck)),
        float(sum(not g.consistent for g in a.integrity.grim)),
        float(a.paper.retracted),
        math.log10(a.citations.relative_citation_ratio)
        if a.citations and a.citations.relative_citation_ratio
        else math.nan,
        a.quality_score,
    ]
    return np.array(v, dtype=float)


def read_labels(path: Path) -> dict[str, int]:
    with path.open() as f:
        return {row["pmid"].strip(): int(row["label"]) for row in csv.DictReader(f)}


def fit(appraisals: list[Appraisal], labels: list[int], path: Path = CALIBRATOR_PATH) -> dict:
    x = np.vstack([features(a) for a in appraisals])
    y = np.array(labels)
    if len(set(y)) < 2 or min(np.bincount(y)) < 5:
        raise ValueError("Need at least 5 examples of each label to calibrate.")
    base = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0)
    folds = StratifiedKFold(n_splits=min(5, int(min(np.bincount(y)))), shuffle=True, random_state=13)
    oof = cross_val_predict(base, x, y, cv=folds, method="predict_proba")[:, 1]
    baseline = roc_auc_score(y, x[:, FEATURE_NAMES.index("rule_quality_score")])
    metrics = {
        "n": int(len(y)),
        "cv_auc": float(roc_auc_score(y, oof)),
        "cv_brier": float(brier_score_loss(y, oof)),
        "rule_score_auc": float(baseline),
    }
    model = CalibratedClassifierCV(base, method="isotonic" if len(y) >= 200 else "sigmoid", cv=folds)
    model.fit(x, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_NAMES, "metrics": metrics}, path)
    return metrics


_cache: dict[str, object] = {}


def predict_low_risk(a: Appraisal, path: Path = CALIBRATOR_PATH) -> float | None:
    key = str(path)
    if key not in _cache:
        _cache[key] = joblib.load(path) if path.exists() else None
    bundle = _cache[key]
    if bundle is None or bundle["features"] != FEATURE_NAMES:
        return None
    return float(bundle["model"].predict_proba(features(a).reshape(1, -1))[0, 1])
