"""Translation step: NLLB loading failures must say what to do about it."""

import sys
import types

import pytest

from subtitler import translate
from subtitler.config import TRANSLATION_MODEL
from subtitler.transcribe import Segment


@pytest.fixture(autouse=True)
def no_cached_pipeline():
    translate._PIPE = None
    yield
    translate._PIPE = None


def _stub_pipeline(monkeypatch, factory):
    """transformers.pipeline is a factory: it returns the callable that does the work."""
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=factory))


def test_translation_keeps_timings_and_replaces_text(monkeypatch):
    def factory(task, model=None, device=None):
        assert (task, model) == ("translation", TRANSLATION_MODEL)

        def run(texts, src_lang=None, tgt_lang=None, batch_size=None):
            assert (src_lang, tgt_lang) == ("eng_Latn", "fra_Latn")
            return [{"translation_text": t.upper()} for t in texts]

        return run

    _stub_pipeline(monkeypatch, factory)
    out = translate.translate([Segment(0.0, 1.5, "hello"), Segment(1.5, 3.0, "world")], "en", "fr")
    assert [(s.start, s.end, s.text) for s in out] == [(0.0, 1.5, "HELLO"), (1.5, 3.0, "WORLD")]


def test_same_language_is_a_no_op(monkeypatch):
    _stub_pipeline(monkeypatch, lambda *a, **k: pytest.fail("must not load a model"))
    segs = [Segment(0, 1, "bonjour")]
    assert translate.translate(segs, "fr", "fr") == segs


def test_unsupported_target_language(monkeypatch):
    _stub_pipeline(monkeypatch, lambda *a, **k: [])
    with pytest.raises(ValueError, match="unsupported subtitle language"):
        translate.translate([Segment(0, 1, "hi")], "en", "de")


def test_model_load_failure_names_the_model_and_the_proxy(monkeypatch):
    def boom(*a, **k):
        raise OSError("[Errno -2] Cannot connect to huggingface.co")

    _stub_pipeline(monkeypatch, boom)
    with pytest.raises(RuntimeError, match="facebook/nllb-200-distilled-600M") as exc:
        translate.translate([Segment(0, 1, "hello")], "en", "fr")

    message = str(exc.value)
    assert "Cannot connect to huggingface.co" in message, "the original error must survive"
    assert "HTTP_PROXY" in message and "./models" in message


def test_missing_transformers_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError, match="transformers"):
        translate.translate([Segment(0, 1, "hello")], "en", "fr")
