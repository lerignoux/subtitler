"""Translation step: NLLB is driven by hand (transformers v5 has no translation pipeline).

What these tests guard:
  * the source language is applied as tokenizer state and the target language as
    forced_bos_token_id, otherwise the model translates from the wrong language,
  * every NLLB_LANG code must exist in the model vocabulary,
  * batching must not shift segments (timings stay attached to their own text),
  * load failures say what to do about it.
"""

import sys
import types

import pytest

from subtitler import translate
from subtitler.config import NLLB_LANG, TRANSLATION_MODEL
from subtitler.transcribe import Segment

# token ids of the languages subtitler exposes, same shape as the real nllb vocab
LANG_IDS = {"eng_Latn": 256047, "fra_Latn": 256057, "zho_Hans": 256100,
            "jpn_Jpan": 256079, "spa_Latn": 256111}


class FakeInputs(dict):
    def to(self, device):
        self["device"] = device
        return self


class FakeTok:
    unk_token_id = 3

    def __init__(self):
        self.src_lang = "eng_Latn"
        self.calls = []          # (texts, src_lang at call time, kwargs)

    def convert_tokens_to_ids(self, code):
        return LANG_IDS.get(code, self.unk_token_id)

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), self.src_lang, kwargs))
        return FakeInputs(input_ids=list(texts))

    def batch_decode(self, generated, skip_special_tokens=True):
        return [f"{text} [bos={bos}]" for text, bos in generated]


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.generate_kwargs = []

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def generate(self, *, forced_bos_token_id, max_new_tokens, **inputs):
        self.generate_kwargs.append((forced_bos_token_id, max_new_tokens))
        return [(text, forced_bos_token_id) for text in inputs["input_ids"]]


@pytest.fixture(autouse=True)
def no_cached_model():
    translate._TOK = None
    translate._MODEL = None
    yield
    translate._TOK = None
    translate._MODEL = None


def _stub(monkeypatch, tok=None, model=None, on_tokenizer=None, on_model=None):
    """Replace the transformers import inside translate._load()."""
    tok = tok or FakeTok()
    model = model or FakeModel()

    def from_pretrained(name, *a, **kw):
        if on_tokenizer is not None:
            return on_tokenizer(name, kw)
        return tok

    def from_pretrained_model(name, *a, **kw):
        if on_model is not None:
            return on_model(name, kw)
        return model

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=from_pretrained),
        AutoModelForSeq2SeqLM=types.SimpleNamespace(from_pretrained=from_pretrained_model),
    ))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        float16="float16", float32="float32",
    ))
    return tok, model


def test_source_and_target_languages_are_applied(monkeypatch):
    tok, model = _stub(monkeypatch)
    out = translate.translate([Segment(0.0, 1.5, "hello"), Segment(1.5, 3.0, "world")], "en", "fr")

    assert [s.text for s in out] == ["hello [bos=256057]", "world [bos=256057]"]
    assert tok.calls[0][1] == "eng_Latn", "src_lang must be set before tokenizing"
    assert model.generate_kwargs == [(LANG_IDS["fra_Latn"], translate.MAX_NEW_TOKENS)]


def test_timings_stay_with_their_own_segment_across_batches(monkeypatch):
    _stub(monkeypatch)
    n = translate.BATCH_SIZE + 5
    segs = [Segment(float(i), float(i) + 1, f"line {i}") for i in range(n)]
    out = translate.translate(segs, "en", "fr")

    assert len(out) == n
    assert [(s.start, s.end) for s in out] == [(s.start, s.end) for s in segs]
    assert [s.text for s in out] == [f"line {i} [bos=256057]" for i in range(n)]


def test_every_exposed_language_has_a_real_nllb_code(monkeypatch):
    """A code missing from the vocabulary becomes <unk> and mistranslates silently."""
    _stub(monkeypatch)
    for lang, code in NLLB_LANG.items():
        assert code in LANG_IDS, f"{lang} -> {code} is not an nllb language code"


def test_unknown_language_code_is_an_error(monkeypatch):
    monkeypatch.setitem(NLLB_LANG, "fr", "fra_French")
    _stub(monkeypatch)
    with pytest.raises(ValueError, match="fra_French"):
        translate.translate([Segment(0, 1, "hello")], "en", "fr")


def test_same_language_is_a_no_op(monkeypatch):
    _stub(monkeypatch, on_tokenizer=lambda name, kw: pytest.fail("must not load a model"))
    segs = [Segment(0, 1, "bonjour")]
    assert translate.translate(segs, "fr", "fr") == segs


def test_unsupported_target_language(monkeypatch):
    _stub(monkeypatch)
    with pytest.raises(ValueError, match="unsupported subtitle language"):
        translate.translate([Segment(0, 1, "hi")], "en", "de")


def test_model_load_failure_names_the_model_and_the_proxy(monkeypatch):
    def boom(name, kw):
        raise OSError("[Errno -2] Cannot connect to huggingface.co")

    _stub(monkeypatch, on_model=boom)
    with pytest.raises(RuntimeError, match=TRANSLATION_MODEL) as exc:
        translate.translate([Segment(0, 1, "hello")], "en", "fr")

    message = str(exc.value)
    assert "Cannot connect to huggingface.co" in message, "the original error must survive"
    assert "HTTP_PROXY" in message and "./models" in message


def test_missing_transformers_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="transformers"):
        translate.translate([Segment(0, 1, "hello")], "en", "fr")
