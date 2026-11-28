"""Study-design classification.

Three layers, most reliable first:
1. PubMed publication types / MeSH assigned by NLM indexers (authoritative when present).
2. A TF-IDF + logistic-regression classifier trained on title+abstract
   (`pubmed-appraiser train-design`), for papers not yet indexed.
3. Keyword rules, so the tool still works before any model is trained.
"""

from __future__ import annotations

import re
from pathlib import Path

import joblib

from ..models import DesignPrediction, Paper, StudyDesign

MODEL_DIR = Path(__file__).resolve().parents[3] / "models"
DESIGN_MODEL_PATH = MODEL_DIR / "design_classifier.joblib"

# Ordered: the first match wins, so stronger designs come first.
_PT_MAP: list[tuple[str, StudyDesign]] = [
    ("Meta-Analysis", StudyDesign.META_ANALYSIS),
    ("Systematic Review", StudyDesign.SYSTEMATIC_REVIEW),
    ("Randomized Controlled Trial", StudyDesign.RCT),
    ("Equivalence Trial", StudyDesign.RCT),
    ("Pragmatic Clinical Trial", StudyDesign.RCT),
    ("Controlled Clinical Trial", StudyDesign.NON_RANDOMISED_TRIAL),
    ("Clinical Trial, Phase I", StudyDesign.NON_RANDOMISED_TRIAL),
    ("Clinical Trial, Phase II", StudyDesign.NON_RANDOMISED_TRIAL),
    ("Clinical Trial", StudyDesign.NON_RANDOMISED_TRIAL),
    ("Observational Study", StudyDesign.COHORT),  # refined by MeSH below
    ("Case Reports", StudyDesign.CASE_REPORT),
    ("Review", StudyDesign.NARRATIVE_REVIEW),
]
_MESH_MAP: list[tuple[str, StudyDesign]] = [
    ("Case-Control Studies", StudyDesign.CASE_CONTROL),
    ("Cross-Sectional Studies", StudyDesign.CROSS_SECTIONAL),
    ("Cohort Studies", StudyDesign.COHORT),
    ("Prospective Studies", StudyDesign.COHORT),
    ("Retrospective Studies", StudyDesign.COHORT),
    ("Longitudinal Studies", StudyDesign.COHORT),
]


def from_publication_types(paper: Paper) -> StudyDesign | None:
    pts = set(paper.publication_types)
    mesh = set(paper.mesh_terms)
    for pt, design in _PT_MAP:
        if pt in pts:
            if design is StudyDesign.NARRATIVE_REVIEW:
                # Many systematic reviews are indexed only as "Review"; trust the title when it says so.
                if re.search(r"meta-analys[ie]s", paper.title, re.I):
                    return StudyDesign.META_ANALYSIS
                if re.search(r"systematic review|scoping review", paper.title, re.I):
                    return StudyDesign.SYSTEMATIC_REVIEW
            if design is StudyDesign.COHORT:  # "Observational Study": refine with MeSH
                for term, d in _MESH_MAP:
                    if term in mesh:
                        return d
            return design
    for term, d in _MESH_MAP:
        if term in mesh:
            return d
    if "Animals" in mesh and "Humans" not in mesh:
        return StudyDesign.PRECLINICAL
    return None


_RULES: list[tuple[re.Pattern, StudyDesign]] = [
    (
        re.compile(r"meta-analys[ie]s|meta-analytic|pooled analysis of (?:randomi|trials)", re.I),
        StudyDesign.META_ANALYSIS,
    ),
    (re.compile(r"systematic(?:ally)? review|scoping review|PRISMA", re.I), StudyDesign.SYSTEMATIC_REVIEW),
    (
        re.compile(
            r"randomi[sz]ed (?:controlled |clinical |placebo-controlled )?trial|randomly (?:assigned|allocated)", re.I
        ),
        StudyDesign.RCT,
    ),
    (re.compile(r"case[- ]control", re.I), StudyDesign.CASE_CONTROL),
    (re.compile(r"cross[- ]sectional|survey of", re.I), StudyDesign.CROSS_SECTIONAL),
    (
        re.compile(
            r"\bcohort\b|longitudinal|prospective(?:ly)? (?:followed|study)|retrospective(?:ly)? (?:review|analys)",
            re.I,
        ),
        StudyDesign.COHORT,
    ),
    (
        re.compile(r"single[- ]arm|open[- ]label|phase (?:I|1|II|2)\b|non[- ]randomi[sz]ed (?:trial|study)", re.I),
        StudyDesign.NON_RANDOMISED_TRIAL,
    ),
    (
        re.compile(
            r"\bwe (?:report|present|describe) (?:a|an|the) (?:case|patient)|case report|year-old (?:man|woman|male|female|boy|girl)",
            re.I,
        ),
        StudyDesign.CASE_REPORT,
    ),
    (
        re.compile(r"\b(?:mice|mouse|rats?|murine|zebrafish|in vitro|cell lines?|cultured cells)\b", re.I),
        StudyDesign.PRECLINICAL,
    ),
    (
        re.compile(r"\b(?:this|we) review|narrative review|overview of|we summari[sz]e", re.I),
        StudyDesign.NARRATIVE_REVIEW,
    ),
]


def from_rules(text: str) -> StudyDesign:
    for rx, design in _RULES:
        if rx.search(text):
            return design
    return StudyDesign.OTHER


_model_cache: dict[str, object] = {}


def load_classifier(path: Path = DESIGN_MODEL_PATH):
    key = str(path)
    if key not in _model_cache:
        _model_cache[key] = joblib.load(path) if path.exists() else None
    return _model_cache[key]


def classify(paper: Paper, use_publication_types: bool = True) -> DesignPrediction:
    if use_publication_types:
        d = from_publication_types(paper)
        if d is not None:
            return DesignPrediction(design=d, confidence=0.95, source="publication_type")

    bundle = load_classifier()
    text = f"{paper.title}\n{paper.abstract}"
    if bundle is not None and paper.abstract:
        pipe = bundle["pipeline"]
        probs = pipe.predict_proba([text])[0]
        classes = list(pipe.classes_)
        best = int(probs.argmax())
        return DesignPrediction(
            design=StudyDesign(classes[best]),
            confidence=float(probs[best]),
            source="classifier",
            probabilities={c: round(float(p), 4) for c, p in zip(classes, probs, strict=True)},
        )

    return DesignPrediction(design=from_rules(text), confidence=0.5, source="rules")


# Oxford CEBM-style hierarchy for questions of treatment effect: 1 = strongest.
EVIDENCE_LEVEL = {
    StudyDesign.META_ANALYSIS: 1,
    StudyDesign.SYSTEMATIC_REVIEW: 1,
    StudyDesign.RCT: 2,
    StudyDesign.NON_RANDOMISED_TRIAL: 3,
    StudyDesign.COHORT: 3,
    StudyDesign.CASE_CONTROL: 4,
    StudyDesign.CROSS_SECTIONAL: 4,
    StudyDesign.CASE_REPORT: 5,
    StudyDesign.NARRATIVE_REVIEW: 5,
    StudyDesign.PRECLINICAL: 5,
    StudyDesign.OTHER: 5,
}
