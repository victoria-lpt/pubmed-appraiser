"""Download the pre-trained models published as a GitHub release.

Only models trained on freely usable data are published (study type, sentence
roles, outcome-matching thresholds). The risk-of-bias model is trained on
CC BY-NC data and has to be built locally with `train-bias`.

Model files are verified against fixed SHA-256 checksums before they are saved,
because joblib files can execute code when loaded.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx

from .design import MODEL_DIR

RELEASE_TAG = "models-v1"
RELEASE_URL = f"https://github.com/victoria-lpt/pubmed-appraiser/releases/download/{RELEASE_TAG}"
FILES = {
    "design_classifier.joblib": "24c5200cff4ca0e3b351911f6faf9507d2de2158bf4734b1ffcad6a5c433fab5",
    "sentence_roles.joblib": "736fd3cfdd7112ffe50b098a3ce8adc0d81d0f7a011f309c5b9a2c3876c7af97",
    "outcome_thresholds.json": "6defb087eefe8ff26a3fe8e8428041725dc4745f720e47cdeb1407f8cc0df332",
}


def download_models(target: Path = MODEL_DIR, overwrite: bool = False) -> list[str]:
    target.mkdir(parents=True, exist_ok=True)
    done = []
    with httpx.Client(timeout=120.0, follow_redirects=True, headers={"User-Agent": "pubmed-appraiser"}) as http:
        for name, sha in FILES.items():
            path = target / name
            if path.exists() and not overwrite:
                continue
            resp = http.get(f"{RELEASE_URL}/{name}")
            resp.raise_for_status()
            got = hashlib.sha256(resp.content).hexdigest()
            if got != sha:
                raise RuntimeError(f"Checksum mismatch for {name}: expected {sha[:12]}…, got {got[:12]}…")
            path.write_bytes(resp.content)
            done.append(name)
    return done
