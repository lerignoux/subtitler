"""Translation step: cues go through a chat model, each with its neighbours.

What these tests guard:
  * one model call per cue, and the answer mapped back onto that same cue
    (a shifted answer silently retimes the whole rest of the file),
  * the prompt carries the target language, the source language and the cues
    before/after — that context is the reason the chat model replaced NLLB,
  * an empty reply fails the job instead of producing an empty subtitle,
  * load failures say what to do about it.
"""

import json
import re
import sys
import types

import pytest

from subtitler import translate
from subtitler.config import (
    AUDIO_LANGS, MODEL_DOWNLOAD_HINT, MT_CONTEXT_CUES, MT_SERVER_HINT, SUB_LANGS,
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
def no_cached_translator():
    """No translator (in-process or served) survives a test: switching translator
    drops the weights, and a job that asks for nothing gets the config default."""
    state = {k: getattr(translate, k) for k in ("_TOK", "_MODEL", "_SERVER",
                                                "_SERVER_NAME", "_MODEL_ID", "_CONTEXT")}
    yield
    for k, v in state.items():
        setattr(translate, k, v)
    translate._TOK = translate._MODEL = None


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


# --- a translator served by another process (llama.cpp / vLLM / SGLang) -------
# tencent/Hy-MT3-30B-A3B: a model built for translation, too big for the GPU this
# container runs Whisper on, so it answers over HTTP instead of being loaded here.
# What these tests guard:
#   * the prompt is Hy-MT3's own task instruction — paraphrasing it makes the
#     smaller sizes translate the whole prompt instead of the one cue,
#   * the neighbours reach it as "background information", still only the ones in
#     the window,
#   * one request per cue, and the answer mapped back onto that same cue,
#   * a translator that is down says so, with the fix.


class ServedHttp:
    """Stand-in for /v1/models, /health and /v1/chat/completions."""

    def __init__(self, reply="Bonjour tout le monde"):
        self.reply = reply
        self.requests = []          # (url, payload) of every chat call

    def urlopen(self, req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        payload = json.loads(req.data) if getattr(req, "data", None) else {}
        self.requests.append((url, payload))
        if url.endswith("/v1/models"):
            return _json({"data": [{"id": "/models/Hy-MT3-30B-A3B-IQ2.gguf"}]})
        if url.endswith("/health"):
            return _json({"status": "ok"})
        if url.endswith("/v1/chat/completions"):
            return _json({"choices": [{"message": {"content": self.reply}}]})
        raise AssertionError(f"unexpected request to {url}")

    def chats(self):
        return [(u, p) for u, p in self.requests if u.endswith("/v1/chat/completions")]


class _JsonResponse:
    def __init__(self, payload):
        self.body = json.dumps(payload).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _json(payload):
    return _JsonResponse(payload)


def _serve(monkeypatch, url="http://hy-mt3:8080", reply="Bonjour tout le monde"):
    http = ServedHttp(reply)
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(server=url)
    return http


def test_served_prompt_is_hymt3s_own_instruction(monkeypatch):
    segs = [Segment(0, 1, "hello"), Segment(1, 2, "bonjour le monde")]
    served_prompt = translate.served_prompt(segs, 1, "en", "fr")

    assert "Please translate the following text into `French`" in served_prompt
    assert served_prompt.splitlines()[-1] == "bonjour le monde"
    assert "background information" in served_prompt


def test_served_prompt_never_wraps_the_cue_in_delimiters(monkeypatch):
    """Hy-MT3's card says "retain the delimiters", and it obeys: quote the cue and
    the quotes turn up in the subtitle. The cue is the last line, bare."""
    segs = [Segment(0, 1, "hello"), Segment(1, 2, "bonjour"), Segment(2, 3, "monde")]
    served_prompt = translate.served_prompt(segs, 1, "en", "fr")

    assert served_prompt.splitlines()[-1] == "bonjour"
    assert not re.search(r"[\u201c\"']\s*bonjour", served_prompt)
    assert "*[Source Text]*" not in served_prompt


def test_served_prompt_carries_the_neighbouring_cues(monkeypatch):
    segs = _segs(2 * MT_CONTEXT_CUES + 5)
    mid = MT_CONTEXT_CUES + 1
    served_prompt = translate.served_prompt(segs, mid, "en", "fr")

    background = served_prompt.splitlines()[0]
    assert background.startswith("Background information: ")
    for j in range(mid - MT_CONTEXT_CUES, mid + MT_CONTEXT_CUES + 1):
        if j != mid:
            assert f"line {j}" in background
    outside = [f"line {j}" for j in range(len(segs)) if abs(j - mid) > MT_CONTEXT_CUES]
    assert all(o not in background for o in outside), "window must not swallow the file"


def test_served_prompt_never_asks_for_the_source_language(monkeypatch):
    """Hy-MT3 reads the source language out of the text; naming it made the small
    sizes echo the prompt back, so the audio language is left out."""
    served_prompt = translate.served_prompt([Segment(0, 1, "hello")], 0, "zh", "fr")

    assert "Chinese" not in served_prompt
    assert "French" in served_prompt


def test_a_cue_with_no_neighbours_still_gets_an_instruction(monkeypatch):
    served_prompt = translate.served_prompt([Segment(0, 1, "hello")], 0, "en", "zh")

    assert "Background" not in served_prompt
    assert served_prompt.splitlines()[-1] == "hello"
    assert "Chinese" in served_prompt


def test_served_one_request_per_cue_in_order(monkeypatch):
    http = _serve(monkeypatch)
    out = translate.translate(_segs(4), "en", "fr")

    assert [s.text for s in out] == ["Bonjour tout le monde"] * 4
    assert [(s.start, s.end) for s in out] == [(0.0, 0.9), (1.0, 1.9), (2.0, 2.9), (3.0, 3.9)]
    cues = [p["messages"][0]["content"].splitlines()[-1]
            for u, p in http.chats()]
    assert cues == [f"line {i}" for i in range(4)]
    assert all(len(p["messages"]) == 1 for _, p in http.chats()), \
        "a translation model has no system prompt to obey"


def test_served_is_greedy_short_and_names_the_model(monkeypatch):
    http = _serve(monkeypatch)
    translate.translate([Segment(0, 1, "hello")], "en", "fr")

    payload = http.chats()[0][1]
    assert payload["temperature"] == 0
    assert payload["max_tokens"] == translate.MAX_NEW_TOKENS
    assert payload["model"] == "Hy-MT3-30B-A3B-IQ2.gguf"
    assert translate.model_id() == "Hy-MT3-30B-A3B-IQ2.gguf"


def test_served_asked_once_about_itself(monkeypatch):
    """The name comes from /v1/models once per job, so /api/health and the job log
    say Hy-MT3 instead of a URL."""
    http = _serve(monkeypatch)
    translate.translate(_segs(3), "en", "fr")

    asked = [u for u, _ in http.requests if u.endswith("/v1/models")]
    assert len(asked) == 1


def test_served_markdown_and_newlines_never_reach_the_cue(monkeypatch):
    """The smaller sizes echo the asterisks of the template back."""
    _serve(monkeypatch, reply="*Bienvenue de retour.*\n")
    out = translate.translate([Segment(0, 1, "欢迎回来")], "zh", "fr")

    assert out[0].text == "Bienvenue de retour."


def test_a_leaked_cue_is_asked_again_without_context(monkeypatch):
    """When the translator answers for its neighbours instead of the cue, the retry
    with no context at all is the shape every size obeys."""
    replies = iter(["*Pourquoi partir ?*\n*Le patron, c'est moi.*", "Le patron, c'est moi."])
    calls = []

    def chatty(prompt_text, lang=None):
        calls.append(prompt_text)
        return next(replies)

    monkeypatch.setattr(translate, "_chat", chatty)
    translate.configure(server="http://hy-mt3:8080")
    out = translate.translate([Segment(0, 1, "老板就是我")], "zh", "fr")

    assert out[0].text == "Le patron, c'est moi."
    assert len(calls) == 2
    assert "Background information" not in calls[1]
    assert calls[1].splitlines()[-1] == "老板就是我"


def test_a_leaked_cue_keeps_the_shorter_answer(monkeypatch):
    """Both attempts were bad: the shorter one is the one that stayed closest to the
    cue, and neither is an empty subtitle."""
    replies = iter(["".join(["x" * 300]), "y" * 50])
    monkeypatch.setattr(translate, "_chat", lambda p, lang=None: next(replies))
    translate.configure(server="http://hy-mt3:8080")
    out = translate.translate([Segment(0, 1, "你好")], "zh", "fr")

    assert out[0].text == "y" * 50


def test_a_clean_cue_is_not_asked_twice(monkeypatch):
    calls = []
    monkeypatch.setattr(translate, "_chat", lambda p, lang=None: (calls.append(p), "Bonjour")[1])
    translate.configure(server="http://hy-mt3:8080")
    translate.translate([Segment(0, 1, "你好")], "zh", "fr")

    assert len(calls) == 1


def test_a_translator_echoing_its_instruction_says_so(monkeypatch):
    _serve(monkeypatch, reply="Voici la traduction en français :")
    with pytest.raises(RuntimeError):
        translate.translate([Segment(0, 1, "x" * 400)], "en", "fr")


def test_served_empty_reply_fails_the_job(monkeypatch):
    _serve(monkeypatch, reply="  ")
    with pytest.raises(RuntimeError, match="cue 1"):
        translate.translate(_segs(1), "en", "fr")


def test_served_blank_cue_is_handed_through_untouched(monkeypatch):
    http = _serve(monkeypatch)
    out = translate.translate([Segment(0, 1, "  ")], "en", "fr")

    assert out[0].text == "  "
    assert http.requests == []


def test_served_down_says_how_to_turn_it_off(monkeypatch):
    import urllib.error

    def refuse(req, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(translate, "_urlopen", refuse)
    translate.configure(server="http://hy-mt3:8080")
    with pytest.raises(RuntimeError) as exc:
        translate.translate([Segment(0, 1, "hello")], "en", "fr")

    assert "http://hy-mt3:8080" in str(exc.value)
    assert MT_SERVER_HINT in str(exc.value)


def test_served_health_says_whether_the_translator_is_up(monkeypatch):
    _serve(monkeypatch)
    assert translate.ready() is True
    assert translate.is_served() is True

    import urllib.error

    def refuse(req, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(translate, "_urlopen", refuse)
    assert translate.ready() is False


def test_switching_to_a_server_forgets_the_in_process_weights(monkeypatch):
    tok, _ = _stub(monkeypatch)
    translate.translate([Segment(0, 1, "hello")], "en", "fr")
    assert tok.loaded == 1

    _serve(monkeypatch)
    assert translate._MODEL is None
    translate.translate([Segment(0, 1, "hello")], "en", "fr")
    assert tok.loaded == 1, "the chat model must not be loaded for a served run"

    translate.configure(server="")        # back to the in-process default
    translate.translate([Segment(0, 1, "hello")], "en", "fr")
    assert tok.loaded == 2, "the in-process translator loads again"


# --- Hy-MT3's "Terminology" instruction: names the smaller sizes hear as syllables
# (英伟达 → Nvidia). The glossary is a file of `term<TAB>translation` lines, and only
# the terms a cue contains go into its prompt.

GLOSS = "英伟达\tNvidia\n简硬\tJian-Rou\n老板\tle patron\n"


def _gloss(tmp_path, text=GLOSS):
    path = tmp_path / "terms.tsv"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_terms_come_from_a_file_one_term_per_line(tmp_path, monkeypatch):
    translate.configure(server="http://hy-mt3:8080", glossary=_gloss(tmp_path))

    assert translate._terms("英伟达的股票") == ["英伟达 translates to Nvidia"]
    assert translate._terms("nothing to see") == []


def test_an_absent_glossary_says_so(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="terms.tsv"):
        translate.configure(server="http://hy-mt3:8080",
                            glossary=str(tmp_path / "terms.tsv"))


def test_the_glossary_hands_the_cue_to_the_instruction_it_self_wrote(tmp_path, monkeypatch):
    """The card's own wording, not a paraphrase: `{term} translates to {translation}`
    lines above the usual instruction."""
    translate.configure(server="http://hy-mt3:8080", glossary=_gloss(tmp_path))
    segs = [Segment(0, 1, "老板就是我"), Segment(1, 2, "英伟达的股票"),
            Segment(2, 3, "今天很好")]
    prompt = translate.served_prompt(segs, 1, "zh", "fr")

    assert "英伟达 translates to Nvidia" in prompt
    assert "老板 translates to le patron" not in prompt
    assert prompt.splitlines()[-1] == "英伟达的股票"
    assert "Reference the following translations:" in prompt
    assert "Translate the following text into `French`" in prompt


def test_the_glossary_survives_the_retry_for_a_leaked_cue(tmp_path, monkeypatch):
    """The cue went wrong because of the term; dropping the term from the second
    attempt would fix nothing."""
    calls = []

    def chatty(prompt_text, lang=None):
        calls.append(prompt_text)
        return "Traduction en français :" if len(calls) == 1 else "Jian-Rou."

    monkeypatch.setattr(translate, "_chat", chatty)
    translate.configure(server="http://hy-mt3:8080", glossary=_gloss(tmp_path))
    out = translate.translate([Segment(0, 1, "简硬会用吗")], "zh", "fr")

    assert out[0].text == "Jian-Rou."
    assert len(calls) == 2
    assert "简硬 translates to Jian-Rou" in calls[0]
    assert "简硬 translates to Jian-Rou" in calls[1]


def test_the_in_process_prompt_gets_the_terms_too(tmp_path, monkeypatch):
    tok, _ = _stub(monkeypatch)
    translate.configure(glossary=_gloss(tmp_path))
    prompt = translate.prompt([Segment(0, 1, "英伟达的股票")], 0, "zh", "fr")

    assert "英伟达 translates to Nvidia" in prompt


def test_no_glossary_means_no_reference_block(tmp_path, monkeypatch):
    translate.configure(server="http://hy-mt3:8080")

    assert translate._terms("英伟达的股票") == []
    prompt = translate.served_prompt([Segment(0, 1, "英伟达")], 0, "zh", "fr")
    assert "Reference the following translations" not in prompt


def test_the_proxy_env_never_reaches_the_translator_call(tmp_path):
    """The container sets HTTP_PROXY for pypi and huggingface, and urllib honours it
    at import — so a call to http://hy-mt3:8080 would ask the proxy, which has never
    resolved that name, and come back 503 with an empty body. The translator is a
    peer service: the request goes out directly, proxy env or not."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Translator(BaseHTTPRequestHandler):
        def do_POST(self, *a):
            body = json.dumps({"choices": [{"message": {"content": "salut"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Translator)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
    code = (f"import subtitler.translate as t; print(t._post({url!r}, {{'messages': []}})"
            "['choices'][0]['message']['content'])")
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root),
           "http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9",
           "no_proxy": "", "NO_PROXY": ""}
    try:
        out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                             capture_output=True, text=True, timeout=30)
    finally:
        srv.shutdown()
    assert out.stdout.strip() == "salut", out.stderr[-400:]
