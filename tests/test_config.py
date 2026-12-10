"""Settings that matter when the appraiser runs outside a source checkout or on a server."""

import importlib

from pubmed_appraiser.llm.ollama import OllamaProvider


def test_model_dir_can_be_set(monkeypatch, tmp_path):
    from pubmed_appraiser.ml import design

    monkeypatch.setenv("PUBMED_APPRAISER_MODEL_DIR", str(tmp_path))
    assert design._model_dir() == tmp_path
    monkeypatch.delenv("PUBMED_APPRAISER_MODEL_DIR")
    assert design._model_dir().name == "models"
    importlib.reload(design)


def test_ollama_availability_is_remembered(monkeypatch):
    p = OllamaProvider("llama3.1:8b")
    calls = []
    monkeypatch.setattr(p, "_check", lambda: calls.append(1) or False)
    assert [p.available() for _ in range(5)] == [False] * 5
    assert len(calls) == 1
