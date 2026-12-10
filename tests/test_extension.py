"""The Chrome extension's package: what the store and Chrome check before running any code."""

import json
from pathlib import Path

EXT = Path(__file__).resolve().parents[1] / "extension"
MANIFEST = json.loads((EXT / "manifest.json").read_text())


def test_every_file_the_manifest_names_exists():
    files = [*MANIFEST["icons"].values(), *MANIFEST["action"]["default_icon"].values()]
    files += [MANIFEST["background"]["service_worker"], MANIFEST["options_page"]]
    for cs in MANIFEST["content_scripts"]:
        files += cs["js"] + cs["css"]
    missing = [f for f in files if not (EXT / f).is_file()]
    assert not missing


def test_store_requirements():
    assert MANIFEST["manifest_version"] == 3
    assert len(MANIFEST["description"]) <= 132  # the store's limit
    assert set(MANIFEST["icons"]) >= {"16", "48", "128"}
    assert MANIFEST["permissions"] == ["storage"]  # anything more needs a justification in the listing


def test_plain_http_only_for_this_computer():
    hosts = MANIFEST["host_permissions"] + MANIFEST["optional_host_permissions"]
    for h in hosts:
        assert h.startswith("https://") or h.startswith(("http://127.0.0.1", "http://localhost")), h
    assert MANIFEST["content_scripts"][0]["matches"] == ["https://pubmed.ncbi.nlm.nih.gov/*"]


def test_page_text_is_never_inserted_as_html():
    for js in EXT.glob("*.js"):
        assert "innerHTML" not in js.read_text(), js.name
