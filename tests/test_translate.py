"""Translation step: cues go through a chat model, each with its neighbours.

What these tests guard:
  * one model call per cue, and the answer mapped back onto that same cue
    (a shifted answer silently retimes the whole rest of the file),
  * the prompt carries the target language, the source language and the cues
    before/after — that context is the reason the chat model replaced NLLB,
  * an empty reply fails the job instead of producing an empty subtitle,
  * load failures say what to do about it.
"""

import sys
import types

import pytest

from subtitler import translate
from subtitler.config import (
    AUDIO_LANGS, MODEL_DOWNLOAD_HINT, MT_CONTEXT_CUES, SUB_LANGS,
)
from subtitler.transcribe import Segment


class FakeIds:
    def __init__(self, n):
        self.n = n
        self.shape = (1, n)

    def __getitem__(self, key):
        return list(range(self.n))[key]


class FakeInputs(dict):
    def __init__(self, prompt: str):
        super().__init__(input_ids=FakeIds(len(prompt)))

    def to(self, device):
        return FakeInputs("")     # the tensor moved; nothing else travels


class FakeTok:
    eos_token_id = 0

    def __init__(self, reply="traduction"):
        self.reply = reply
        self.prompts = []          # user prompt of every model call
        self.system = []
        self.loaded = 0

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        assert add_generation_prompt, "the model must be prompted for an answer"
        assert not tokenize, "translate() tokenizes itself, after the template"
        self.system.append(messages[0]["content"])
        self.prompts.append(messages[-1]["content"])
        return "\x1f".join(m["content"] for m in messages)

    def __call__(self, text, return_tensors="pt"):
        return FakeInputs(text)

    def decode(self, ids, skip_special_tokens=True):
        return self.reply


class FakeModel:
    device = "cpu"

    def __init__(self, tok):
        self.tok = tok
        self.generate_kwargs = []

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        self.generate_kwargs.append(kwargs)
        n = kwargs["input_ids"].n
        return [FakeIds(n + 3)]


@pytest.fixture(autouse=True)
def no_cached_model():
    translate._TOK = None
    translate._MODEL = None
    yield
    translate._TOK = None
    translate._MODEL = None


def _stub(monkeypatch, tok=None, model=None, on_model=None):
    """Replace the transformers/torch imports inside translate._load()."""
    tok = tok or FakeTok()
    model = model or FakeModel(tok)

    def load_tokenizer(name, **kw):
        tok.loaded += 1
        return tok

    def load_model(name, **kw):
        return on_model(name, kw) if on_model else model

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=load_model),
    ))

    class _NoGrad:
        def __enter__(self): return self
        def __exit__(self, *exc): return False

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
        bfloat16="bfloat16", float32="float32",
        no_grad=lambda: _NoGrad(),
    ))
    return tok, model


def _segs(n):
    return [Segment(float(i), float(i) + 0.9, f"line {i}") for i in range(n)]


def test_timings_stay_on_their_own_cue(monkeypatch):
    _stub(monkeypatch)
    segs = _segs(3)
    out = translate.translate(segs, "en", "fr")

    assert len(out) == 3
    assert [(s.start, s.end) for s in out] == [(0.0, 0.9), (1.0, 1.9), (2.0, 2.9)]
    assert [s.text for s in out] == ["traduction"] * 3


def test_one_call_per_cue_in_order(monkeypatch):
    tok, _ = _stub(monkeypatch)
    translate.translate(_segs(4), "en", "fr")

    assert len(tok.prompts) == 4
    assert [p.splitlines()[-1] for p in tok.prompts] == [f"line {i}" for i in range(4)]


def test_context_comes_from_both_sides(monkeypatch):
    tok, _ = _stub(monkeypatch)
    segs = _segs(2 * MT_CONTEXT_CUES + 5)
    mid = MT_CONTEXT_CUES + 1
    translate.translate(segs, "en", "fr")

    prompt = tok.prompts[mid]
    for j in range(mid - MT_CONTEXT_CUES, mid + MT_CONTEXT_CUES + 1):
        assert f"line {j}" in prompt
    outside = [f"line {j}" for j in range(len(segs))
               if abs(j - mid) > MT_CONTEXT_CUES]
    assert all(o not in prompt for o in outside), "window must not swallow the file"


def test_languages_are_named_in_the_prompt(monkeypatch):
    tok, _ = _stub(monkeypatch)
    translate.translate([Segment(0, 1, "hello")], "zh", "fr")

    assert "French" in tok.prompts[0]
    assert "Chinese" in tok.prompts[0]


def test_decoding_is_greedy_and_uses_the_chat_template(monkeypatch):
    tok, model = _stub(monkeypatch)
    translate.translate([Segment(0, 1, "hello")], "en", "fr")

    kwargs = model.generate_kwargs[0]
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == translate.MAX_NEW_TOKENS
    assert "subtitles" in tok.system[0].lower()


def test_empty_reply_fails_the_job_instead_of_losing_the_cue(monkeypatch):
    tok = FakeTok(reply="   ")
    _stub(monkeypatch, tok=tok)
    with pytest.raises(RuntimeError, match="cue 1"):
        translate.translate(_segs(2), "en", "fr")


def test_blank_cue_is_handed_through_untouched(monkeypatch):
    tok, model = _stub(monkeypatch)
    out = translate.translate([Segment(0, 1, "  ")], "en", "fr")

    assert out[0].text == "  "
    assert tok.prompts == [] and model.generate_kwargs == []


def test_same_language_never_loads_a_model(monkeypatch):
    _stub(monkeypatch)
    segs = _segs(2)
    assert translate.translate(segs, "fr", "fr") == segs


def test_unsupported_subtitle_language(monkeypatch):
    _stub(monkeypatch)
    with pytest.raises(ValueError, match="unsupported subtitle language"):
        translate.translate(_segs(1), "en", "de")


def test_prompt_languages_cover_everything_the_ui_offers():
    from subtitler.config import LANG_NAMES

    missing = [lang for lang in SUB_LANGS + AUDIO_LANGS if lang != "auto"
               and lang not in LANG_NAMES]
    assert not missing, f"{missing} would be translated with a guessed language name"


def test_load_failure_names_the_model_and_the_fix(monkeypatch):
    def boom(name, kw):
        raise OSError("no network")

    _stub(monkeypatch, on_model=boom)
    with pytest.raises(RuntimeError) as exc:
        translate.translate(_segs(1), "en", "fr")
    assert MODEL_DOWNLOAD_HINT in str(exc.value)


def test_model_is_loaded_once_for_the_whole_file(monkeypatch):
    tok, _ = _stub(monkeypatch)
    translate.translate(_segs(3), "en", "fr")
    assert tok.loaded == 1


def test_release_forgets_the_model_so_the_stages_take_turns(monkeypatch):
    tok, _ = _stub(monkeypatch)
    translate.translate(_segs(1), "en", "fr")
    translate.release()
    assert translate._MODEL is None
    translate.translate(_segs(1), "en", "fr")
    assert tok.loaded == 2


def test_configure_switches_model_and_context_without_reusing_weights(monkeypatch):
    tok, _ = _stub(monkeypatch)
    segs = _segs(2 * MT_CONTEXT_CUES + 3)

    translate.configure("Qwen/Qwen3-1.7B", 1)
    translate.translate(segs, "en", "fr")
    assert tok.loaded == 1
    narrow = tok.prompts[MT_CONTEXT_CUES + 1]
    assert "line 1" not in narrow              # context narrowed to one cue
    assert "line 2" in narrow

    # the next job does not ask: it gets the config default, not the leftover
    translate.configure(None, None)
    translate.translate(segs, "en", "fr")
    assert tok.loaded == 2
    wide = tok.prompts[-len(segs) + MT_CONTEXT_CUES + 1]
    assert "line 1" in wide and "line 5" in wide
