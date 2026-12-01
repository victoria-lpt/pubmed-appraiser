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
