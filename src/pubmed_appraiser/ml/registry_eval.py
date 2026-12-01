"""Does the registry check agree with Cochrane reviewers on *selective reporting*?

Neither the safeguard rules nor a text model could judge the selective-reporting
domain (near chance). That domain asks whether the authors reported what they
planned, which is what the registry check tests against ClinicalTrials.gov.

For every RoBBR trial with a selective-reporting judgement we find its PubMed
record and registry entry, run the registry checks, and compare:

  registered on time and primary outcome matches  -> predicts low risk
  registered late or possible outcome switching  -> predicts not low
  no ClinicalTrials.gov entry found               -> predicts not low (no public plan)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from ..checks.effects import stated_primary_outcome
from ..checks.signals import detect_signals, extract_sample_size
from ..models import Paper, StudyDesign
from ..pubmed import NCBIClient
from ..registry import run_registry_checks
from .bias_model import dedupe, load_robbr

_NCT = re.compile(r"\bNCT\s?0?\d{7,8}\b")


def _norm_nct(s: str) -> str:
    digits = re.sub(r"\D", "", s)
    return "NCT" + digits.zfill(8)


def collect(robbr_dir: Path, cache: Path) -> list[dict]:
    """One row per paper with a selective-reporting label: label, trial IDs, registry findings."""
    if cache.exists():
        return [json.loads(x) for x in cache.read_text().splitlines() if x.strip()]
    rows = dedupe([r for f in sorted(robbr_dir.glob("Main_task_Cochrane_*.json")) for r in load_robbr(f)])
    rows = [r for r in rows if r["domain"] == "selective_reporting"]
    out = []
    with NCBIClient() as ncbi:
        for i, r in enumerate(rows, 1):
            ids = ncbi.search(f'"{r["doi"]}"[doi]', retmax=1)
            paper = ncbi.fetch(ids, with_full_text=False)[0] if ids else Paper(pmid="", title="")
            paper.full_text = r["text"]
            trials = list(dict.fromkeys(paper.trial_ids + [_norm_nct(m) for m in _NCT.findall(r["text"])]))
            paper.trial_ids = trials
            text = paper.text
            signals = detect_signals(text, StudyDesign.RCT)
            checks = run_registry_checks(
                paper,
                stated_primary_outcome(paper.abstract) or stated_primary_outcome(text),
                extract_sample_size(paper.abstract),
                signals,
            )
            findings = [f.model_dump() for c in checks for f in c.findings]
            out.append(
                {
                    "doi": r["doi"],
                    "pmid": paper.pmid,
                    "year": paper.year,
                    "label": r["label"],
                    "trial_ids": trials,
                    "registry_found": any(c.record for c in checks),
                    "findings": findings,
                }
            )
            if i % 25 == 0:
                print(f"  {i}/{len(rows)} papers")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(json.dumps(x) for x in out))
    return out


def _flags(row: dict) -> dict:
    texts = [f["text"] for f in row["findings"]]
    return {
        "late": any(t.startswith("Registered late") for t in texts),
        "on_time": any(t.startswith("Registered before the study began") for t in texts),
        "switch": any(t.startswith("Possible outcome switching") for t in texts),
        "match": any(t.startswith("The paper's primary outcome matches") for t in texts),
    }


def evaluate(rows: list[dict]) -> dict:
    y = np.array([r["label"] == "low" for r in rows])
    reg = np.array([r["registry_found"] for r in rows])
    fl = [_flags(r) for r in rows]
    clean = np.array([r["registry_found"] and not f["late"] and not f["switch"] for r, f in zip(rows, fl, strict=True)])
    strict = np.array([f["on_time"] and f["match"] for f in fl])

    def score(pred: np.ndarray, mask: np.ndarray | None = None) -> dict:
        m = np.ones(len(y), bool) if mask is None else mask
        if m.sum() == 0 or len(set(y[m])) < 2:
            return {"n": int(m.sum())}
        tn, fp, fn, tp = confusion_matrix(y[m], pred[m], labels=[False, True]).ravel()
        return {
            "n": int(m.sum()),
            "balanced_accuracy": float(balanced_accuracy_score(y[m], pred[m])),
            "accuracy": float((pred[m] == y[m]).mean()),
            "low_when_predicted_low": float(tp / (tp + fp)) if tp + fp else None,
            "not_low_when_predicted_not_low": float(tn / (tn + fn)) if tn + fn else None,
        }

    late = np.array([f["late"] for f in fl])
    return {
        "papers": len(rows),
        "share_low": float(y.mean()),
        "with_registry_record": int(reg.sum()),
        "share_low_if_registered": float(y[reg].mean()) if reg.any() else None,
        "share_low_if_not_registered": float(y[~reg].mean()) if (~reg).any() else None,
        "share_low_if_registered_late": float(y[late].mean()) if late.any() else None,
        "n_registered_late": int(late.sum()),
        "n_possible_switch": int(sum(f["switch"] for f in fl)),
        "predict_low_if_registered": score(reg),
        "predict_low_if_registered_and_clean": score(clean),
        "predict_low_if_on_time_and_outcome_matches": score(strict),
        "among_registered_only_clean": score(clean, reg),
    }
