"""Train the study-design classifier from PubMed itself (weak supervision).

Labels come from NLM-assigned publication types and MeSH study-design headings:
we query PubMed per class, take title+abstract as features, and *hide* the
indexing from the model so it learns to recognise designs from text alone —
which is what is needed for new papers that are not indexed yet.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ..models import StudyDesign
from ..pubmed import NCBIClient
from .design import DESIGN_MODEL_PATH

_BASE = 'AND hasabstract AND english[la] AND ("2012"[dp] : "2025"[dp])'
_NOT_SYN = 'NOT "Meta-Analysis"[pt] NOT "Systematic Review"[pt]'
_NOT_TRIAL = 'NOT "Clinical Trial"[pt] NOT "Review"[pt]'

QUERIES: dict[StudyDesign, str] = {
    StudyDesign.META_ANALYSIS: '"Meta-Analysis"[pt]',
    StudyDesign.SYSTEMATIC_REVIEW: '"Systematic Review"[pt] NOT "Meta-Analysis"[pt]',
    StudyDesign.RCT: f'"Randomized Controlled Trial"[pt] {_NOT_SYN}',
    StudyDesign.NON_RANDOMISED_TRIAL: (
        f'("Clinical Trial"[pt] OR "Controlled Clinical Trial"[pt]) NOT "Randomized Controlled Trial"[pt] {_NOT_SYN}'
    ),
    StudyDesign.COHORT: (
        f'"Cohort Studies"[mh] {_NOT_TRIAL} NOT "Case-Control Studies"[mh] NOT "Cross-Sectional Studies"[mh]'
    ),
    StudyDesign.CASE_CONTROL: f'"Case-Control Studies"[mh] {_NOT_TRIAL} NOT "Cross-Sectional Studies"[mh]',
    StudyDesign.CROSS_SECTIONAL: f'"Cross-Sectional Studies"[mh] {_NOT_TRIAL} NOT "Cohort Studies"[mh]',
    StudyDesign.CASE_REPORT: '"Case Reports"[pt]',
    StudyDesign.NARRATIVE_REVIEW: f'"Review"[pt] {_NOT_SYN}',
    StudyDesign.PRECLINICAL: '("Animals"[mh] NOT "Humans"[mh]) NOT "Review"[pt] NOT "Clinical Trial"[pt]',
}


def build_dataset(per_class: int, out_path: Path, seed: int = 13) -> list[dict]:
    rows: list[dict] = []
    with NCBIClient() as ncbi:
        for design, q in QUERIES.items():
            # Pull a larger pool and sample, so we are not just taking the newest papers.
            pool = ncbi.search(f"({q}) {_BASE}", retmax=per_class * 3)
            random.Random(seed).shuffle(pool)
            ids = pool[:per_class]
            papers = ncbi.fetch(ids, with_full_text=False)
            for p in papers:
                if len(p.abstract) < 200:
                    continue
                rows.append({"pmid": p.pmid, "label": design.value, "text": f"{p.title}\n{p.abstract}"})
            print(f"  {design.value:<22} {sum(r['label'] == design.value for r in rows):>5} abstracts")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def load_dataset(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.9,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=3000, C=8.0, class_weight="balanced")),
        ]
    )


def train(rows: list[dict], model_path: Path = DESIGN_MODEL_PATH, seed: int = 13) -> dict:
    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]
    x_tr, x_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.2, stratify=labels, random_state=seed)
    pipe = make_pipeline()
    pipe.fit(x_tr, y_tr)
    pred = pipe.predict(x_te)
    report = classification_report(y_te, pred, output_dict=True, zero_division=0)
    text_report = classification_report(y_te, pred, zero_division=0)
    cm = confusion_matrix(y_te, pred, labels=list(pipe.classes_)).tolist()

    # Refit on all data for the shipped model; the held-out numbers above are the honest estimate.
    final = make_pipeline().fit(texts, labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": final,
            "n_train": len(rows),
            "heldout_accuracy": report["accuracy"],
            "heldout_macro_f1": report["macro avg"]["f1-score"],
        },
        model_path,
    )
    return {"report": text_report, "accuracy": report["accuracy"], "classes": list(pipe.classes_), "confusion": cm}
