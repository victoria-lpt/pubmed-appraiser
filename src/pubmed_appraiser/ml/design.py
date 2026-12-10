"""Study-design classification.

Three layers, most reliable first:
1. PubMed publication types / MeSH assigned by NLM indexers (authoritative when present).
2. A TF-IDF + logistic-regression classifier trained on title+abstract
   (`pubmed-appraiser train-design`), for papers not yet indexed.
3. Keyword rules, so the tool still works before any model is trained.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import joblib

from ..models import DesignPrediction, Paper, StudyDesign


def _model_dir() -> Path:
    """$PUBMED_APPRAISER_MODEL_DIR, else the repository's models/ (a source checkout), else a per-user data folder."""
    if d := os.environ.get("PUBMED_APPRAISER_MODEL_DIR"):
        return Path(d).expanduser()
    repo = Path(__file__).resolve().parents[3]
    if (repo / "pyproject.toml").exists():
        return repo / "models"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "pubmed-appraiser" / "models"


MODEL_DIR = _model_dir()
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


_MR = re.compile(r"mendelian randomi[sz]ation|\bMR (?:analys[ie]s|study)\b", re.I)
_DIAGNOSTIC_TITLE = re.compile(
    r"diagnostic (?:accuracy|performance|value|utility|yield)|"
    r"\b(?:accuracy|sensitivity and specificity|performance) of [^.:]{2,80}\b(?:for|in) (?:the )?(?:diagnos|detect|identif|screen)",
    re.I,
)
_SENS = re.compile(r"\bsensitivity\b[^.]{0,60}\d", re.I)
_SPEC = re.compile(r"\bspecificity\b[^.]{0,60}\d", re.I)
_AUC = re.compile(r"\b(?:AUC|AUROC|area under the (?:receiver operating characteristic )?curve)\b", re.I)
_REFERENCE = re.compile(r"reference standard|gold standard|criterion standard", re.I)
# Designs a special type must not override: a meta-analysis of MR studies is still a meta-analysis.
_KEEP = {
    StudyDesign.META_ANALYSIS,
    StudyDesign.SYSTEMATIC_REVIEW,
    StudyDesign.NARRATIVE_REVIEW,
    StudyDesign.RCT,
    StudyDesign.CASE_REPORT,
    StudyDesign.PRECLINICAL,
}


def special_design(paper: Paper) -> StudyDesign | None:
    """Designs our classifier wasn't trained on, recognised by their unmistakable wording.

    Mendelian randomisation: uses genetic variants as a natural experiment, so it is indexed
    as an observational study but can say more about cause. Diagnostic accuracy: measures how
    well a test finds a condition (sensitivity, specificity), not whether a treatment works.
    """
    title, text = paper.title, f"{paper.title}\n{paper.abstract}"
    if _MR.search(title) or "Mendelian Randomization Analysis" in paper.mesh_terms or len(_MR.findall(text)) >= 2:
        return StudyDesign.MENDELIAN_RANDOMISATION
    accuracy_numbers = _SENS.search(text) and _SPEC.search(text) or _AUC.search(text)
    if (
        _DIAGNOSTIC_TITLE.search(title)
        or (_DIAGNOSTIC_TITLE.search(text) and (accuracy_numbers or _SENS.search(text) or _SPEC.search(text)))
        or (accuracy_numbers and _REFERENCE.search(text))
    ):
        return StudyDesign.DIAGNOSTIC_ACCURACY
    return None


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
    d = from_publication_types(paper) if use_publication_types else None
    if d not in _KEEP:
        special = special_design(paper)
        if special is not None:
            return DesignPrediction(design=special, confidence=0.9, source="rules")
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
    StudyDesign.MENDELIAN_RANDOMISATION: 3,
    StudyDesign.DIAGNOSTIC_ACCURACY: 2,  # CEBM level 2 for diagnosis: a good cross-sectional accuracy study
    StudyDesign.CASE_REPORT: 5,
    StudyDesign.NARRATIVE_REVIEW: 5,
    StudyDesign.PRECLINICAL: 5,
    StudyDesign.OTHER: 5,
}
