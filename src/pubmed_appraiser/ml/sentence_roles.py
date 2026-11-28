"""Sentence-role model: label each abstract sentence as background / methods / results / conclusions.

Training data is free and large: PubMed's structured abstracts carry NLM-assigned
section categories (the ``NlmCategory`` attribute). We split those sections into
sentences, train a TF-IDF + logistic-regression classifier with position
features, and decode a whole abstract with a small Viterbi pass that enforces
the natural order (background → methods → results → conclusions), so one
odd sentence cannot jump back and forth.

The trained model lets the appraiser find the results and the conclusion in
*unstructured* abstracts, where heading-based parsing fails.
"""

from __future__ import annotations

import json
import random
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from .design import MODEL_DIR

ROLE_MODEL_PATH = MODEL_DIR / "sentence_roles.joblib"
ROLES = ["background", "methods", "results", "conclusions"]
_CATEGORY = {
    "BACKGROUND": "background",
    "OBJECTIVE": "background",
    "METHODS": "methods",
    "RESULTS": "results",
    "CONCLUSIONS": "conclusions",
}
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    # Don't split inside common abbreviations.
    protected = re.sub(r"\b(e\.g|i\.e|et al|vs|approx|Fig|no)\.\s", lambda m: m.group(0).replace(". ", "._ "), text)
    return [s.replace("._ ", ". ") for s in _SENT.split(protected) if s.strip()]


def featurise(sentences: list[str]) -> list[str]:
    """Sentence text with numbers normalised, plus position tokens the vectoriser can learn from."""
    n = len(sentences)
    out = []
    for i, s in enumerate(sentences):
        rel = i / max(n - 1, 1)
        pos = f"__pos{int(rel * 9)}__" + (" __first__" if i == 0 else "") + (" __last__" if i == n - 1 else "")
        out.append(f"{pos} {_NUM.sub(' __num__ ', s)}")
    return out


# --- data -------------------------------------------------------------------------


_HEADING = [
    (
        re.compile(r"^(?:background|introduction|context|aims?|objectives?|purpose|rationale|importance)", re.I),
        "background",
    ),
    (
        re.compile(
            r"^(?:methods?|design|setting|participants|patients|interventions?|measurements?|materials|study design|data sources|eligibility)",
            re.I,
        ),
        "methods",
    ),
    (re.compile(r"^(?:results?|findings|main results|outcomes)$", re.I), "results"),
    (
        re.compile(r"^(?:conclusions?|interpretation|discussion|implications|significance|relevance)", re.I),
        "conclusions",
    ),
]


def _role_of(part: ET.Element) -> str | None:
    cat = part.get("NlmCategory")
    if cat in _CATEGORY:
        return _CATEGORY[cat]
    label = (part.get("Label") or "").strip()
    for rx, role in _HEADING:
        if rx.match(label):
            return role
    return None


def parse_structured(xml: str) -> list[dict]:
    """Sentence-level rows from structured abstracts that use only the five standard categories."""
    rows = []
    for art in ET.fromstring(xml).iter("PubmedArticle"):
        pmid = (art.findtext("MedlineCitation/PMID") or "").strip()
        parts = art.findall("MedlineCitation/Article/Abstract/AbstractText")
        # Use NLM's category, else map the section heading; drop extras such as "Trial registration".
        labelled = [(p, _role_of(p)) for p in parts]
        labelled = [(p, r) for p, r in labelled if r]
        if len(labelled) < 3:
            continue
        sents, labels = [], []
        for p, role in labelled:
            for s in split_sentences("".join(p.itertext())):
                sents.append(s)
                labels.append(role)
        if len(set(labels)) >= 3:
            rows.append({"pmid": pmid, "sentences": sents, "labels": labels})
    return rows


def build_dataset(n_abstracts: int, out_path: Path, seed: int = 7) -> list[dict]:
    from ..pubmed import NCBIClient
    from .train_design import _BASE, QUERIES

    per_query = n_abstracts // len(QUERIES) * 2  # about half of abstracts are structured
    rows: list[dict] = []
    with NCBIClient() as ncbi:
        for design, q in QUERIES.items():
            # Newest-first: recent journals mostly use structured abstracts (relevance order skews unstructured).
            pool = ncbi.search(f"({q}) {_BASE}", retmax=per_query * 3, sort="pub_date")
            random.Random(seed).shuffle(pool)
            ids = pool[:per_query]
            got = 0
            for i in range(0, len(ids), 200):
                resp = ncbi._get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                    {"db": "pubmed", "id": ",".join(ids[i : i + 200]), "retmode": "xml"},
                )
                new = parse_structured(resp.text)
                rows.extend(new)
                got += len(new)
            print(f"  {design.value:<22} {got:>5} structured abstracts")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def load_dataset(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


# --- model ------------------------------------------------------------------------


def _pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True, max_features=200_000),
            ),
            ("clf", LogisticRegression(max_iter=2000, C=4.0)),
        ]
    )


def _flatten(rows: list[dict]) -> tuple[list[str], list[str], list[str]]:
    x, y, g = [], [], []
    for r in rows:
        x += featurise(r["sentences"])
        y += r["labels"]
        g += [r["pmid"]] * len(r["labels"])
    return x, y, g


def train(rows: list[dict], path: Path = ROLE_MODEL_PATH, seed: int = 7) -> dict:
    x, y, groups = _flatten(rows)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr, te = next(split.split(x, y, groups))
    pipe = _pipeline().fit([x[i] for i in tr], [y[i] for i in tr])

    # Evaluate whole abstracts with ordered decoding, as used in production.
    test_pmids = {groups[i] for i in te}
    test_rows = [r for r in rows if r["pmid"] in test_pmids]
    gold, raw_pred, dec_pred = [], [], []
    for r in test_rows:
        probs = pipe.predict_proba(featurise(r["sentences"]))
        classes = list(pipe.classes_)
        raw_pred += [classes[i] for i in probs.argmax(1)]
        dec_pred += _viterbi(probs, classes)
        gold += r["labels"]
    report = classification_report(gold, dec_pred, labels=ROLES, zero_division=0)
    raw_acc = float(np.mean([a == b for a, b in zip(gold, raw_pred, strict=True)]))
    dec_acc = float(np.mean([a == b for a, b in zip(gold, dec_pred, strict=True)]))

    final = _pipeline().fit(x, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "heldout_accuracy": dec_acc, "n_abstracts": len(rows)}, path)
    _load.cache_clear()
    return {"report": report, "accuracy_raw": raw_acc, "accuracy_ordered": dec_acc, "n_test_abstracts": len(test_rows)}


def _viterbi(probs: np.ndarray, classes: list[str]) -> list[str]:
    """Most likely label sequence that never goes backwards in ROLES order."""
    order = [ROLES.index(c) for c in classes]
    logp = np.log(probs + 1e-9)
    n, k = logp.shape
    score = np.full((n, k), -np.inf)
    back = np.zeros((n, k), dtype=int)
    score[0] = logp[0]
    for t in range(1, n):
        for j in range(k):
            allowed = [i for i in range(k) if order[i] <= order[j]]
            best = max(allowed, key=lambda i: score[t - 1, i])
            score[t, j] = score[t - 1, best] + logp[t, j]
            back[t, j] = best
    path = [int(score[-1].argmax())]
    for t in range(n - 1, 0, -1):
        path.append(back[t, path[-1]])
    return [classes[i] for i in reversed(path)]


@lru_cache(maxsize=1)
def _load(path: str = str(ROLE_MODEL_PATH)):
    p = Path(path)
    return joblib.load(p) if p.exists() else None


def available() -> bool:
    return _load() is not None


def label_sentences(abstract: str) -> list[tuple[str, str]] | None:
    """[(sentence, role), …] for an abstract, or None if the model is not trained."""
    bundle = _load()
    sentences = split_sentences(abstract)
    if bundle is None or not sentences:
        return None
    pipe = bundle["pipeline"]
    probs = pipe.predict_proba(featurise(sentences))
    return list(zip(sentences, _viterbi(probs, list(pipe.classes_)), strict=True))
