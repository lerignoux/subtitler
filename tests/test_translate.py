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
from pathlib import Path

import pytest

import subtitler.gguf as gguf
from subtitler import translate
from subtitler.config import (
    AUDIO_LANGS, MT_CONTEXT_CUES, BACKEND_HINT, SUB_LANGS,
)
from subtitler.transcribe import Segment










@pytest.fixture(autouse=True)
def no_cached_translator():
    """No translator is left over between tests: a job that asks for nothing gets the
    config default, and pointing at another server does not keep the old one's name."""
    state = {k: getattr(translate, k) for k in ("_BACKEND", "_BACKEND_NAME", "_MODEL",
                                                "_CONTEXT", "_GLOSSARY")}
    yield
    for k, v in state.items():
        setattr(translate, k, v)




def _segs(n):
    return [Segment(float(i), float(i) + 0.9, f"line {i}") for i in range(n)]


















def test_unsupported_subtitle_language(monkeypatch):
    with pytest.raises(ValueError, match="unsupported subtitle language"):
        translate.translate(_segs(1), "en", "de")


def test_prompt_languages_cover_everything_the_ui_offers():
    from subtitler.config import LANG_NAMES

    missing = [lang for lang in SUB_LANGS + AUDIO_LANGS if lang != "auto"
               and lang not in LANG_NAMES]
    assert not missing, f"{missing} would be translated with a guessed language name"










# --- the translator, served by another process (llama.cpp) ---------------------
# what these guard: the prompt is Hy-MT3's own instruction, one request per cue, the
# answer mapped back onto that cue, and a translator that is down says so with the fix.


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


class RouterHttp(ServedHttp):
    """A translator in router mode: it lists what it *could* load at /models, and its
    OpenAI list stays empty until one of them answers."""

    TWO = {"data": [{"id": "Hy-MT3-30B-A3B-Q4_K_M", "status": {"value": "unloaded"}},
                    {"id": "Hy-MT3-7B-Q4_K_M", "status": {"value": "unloaded"}}]}

    def __init__(self, reply="Bonjour tout le monde", models=None):
        super().__init__(reply)
        self.models = self.TWO if models is None else models

    def urlopen(self, req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        if url.endswith("/v1/models"):        # checked first: "/models" is a suffix
            return _json({"data": []})
        if url.endswith("/models"):
            return _json(self.models)
        return super().urlopen(req, timeout)


def test_a_name_found_late_is_not_lost_to_an_early_no(monkeypatch):
    """The translator answers empty at start, and the first thing the app does is log
    its name. An empty answer cached there is what every cue later carried: `model name
    is missing from the request`, at the end of an hour of translation. What is not
    found once is asked for again."""
    class Starting:
        """A router that is still coming up: the first listing is empty, and the
        answer after it is what the request has to carry."""

        def __init__(self):
            self.listings = 0

        def urlopen(self, req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else req
            if url.endswith("/v1/chat/completions"):
                return _json({"choices": [{"message": {"content": "Bonjour"}}]})
            if url.endswith("/v1/models"):
                return _json({"data": []})
            if url.endswith("/models"):
                self.listings += 1
                if self.listings == 1:
                    return _json({"data": []})
                return _json({"data": [{"id": "Hy-MT3-7B-Q4_K_M",
                                        "status": {"value": "loaded"}}]})
            raise AssertionError(f"unexpected request to {url}")

    http = Starting()
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend="http://llama:9931")
    assert translate.model_id() == "unknown"          # nothing found, nothing kept
    assert translate.translate([Segment(0, 1, "Hello")], "en", "fr")[0].text == "Bonjour"


def test_no_model_to_name_says_the_folder_is_empty(monkeypatch):
    """The router's own 400 says `model name is missing`, which is not our problem:
    the GGUF folder is, and it has to be said in words that can be acted on."""
    http = RouterHttp("Bonjour", models={"data": []})
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend="http://llama:9931")
    with pytest.raises(RuntimeError, match="SUBTITLER_GGUF_DIR"):
        translate.translate([Segment(0, 1, "Hello")], "en", "fr")


def test_a_router_names_its_model_before_it_is_loaded(monkeypatch):
    """`model 'http://llama:9931' not found`: the app asked /v1/models, found nothing
    loaded, and sent the address as the name. A router names its models at /models, and
    the request has to carry that name for the autoload to load the right thing."""
    http = RouterHttp("Bonjour")
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend="http://llama:9931")
    translate._BACKEND_NAME = None
    assert translate.translate([Segment(0, 1, "Hello")], "en", "fr")[0].text == "Bonjour"
    assert http.chats()[0][1]["model"] == "Hy-MT3-30B-A3B-Q4_K_M"


def test_the_address_is_never_offered_as_a_model_name(monkeypatch):
    """A URL is not a model: the router answers 400 for it, three minutes and a
    transcription deep. Better to send nothing and let the router say what is wrong."""
    class Empty:
        def urlopen(self, req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else req
            if url.endswith("/models"):
                return _json({"data": []})
            if url.endswith("/v1/models"):
                return _json({"data": []})
            if url.endswith("/v1/chat/completions"):
                return _json({"choices": [{"message": {"content": "Bonjour"}}]})
            raise AssertionError(f"unexpected request to {url}")

    monkeypatch.setattr(translate, "_urlopen", Empty().urlopen)
    translate.configure(backend="http://llama:9931")
    assert translate.model_id() == "unknown"
    reply = translate.translate([Segment(0, 1, "Hello")], "en", "fr")
    assert reply[0].text == "Bonjour"


def test_the_router_tells_us_whether_its_model_is_resident(monkeypatch):
    """The memory a transcription needs is whether the translator left any room, and
    `translator_ready` on its own has always said yes without meaning it."""
    http = RouterHttp("Bonjour")
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend="http://llama:9931")
    translate._BACKEND_NAME = None
    assert translate.loaded() is False
    http2 = ServedHttp("Bonjour")            # no /models route: too old to know
    monkeypatch.setattr(translate, "_urlopen", http2.urlopen)
    translate.configure(backend="http://llama:9931")
    translate._BACKEND_NAME = None
    assert translate.loaded() is None


def test_the_default_names_this_project_s_translator_whatever_the_folder_orders(monkeypatch):
    """Two GGUFs, and the 30B is the one worth asking for: the folder's listing is a file
    listing, not a decision, so the default is named rather than taken from the top."""
    seven_first = {"data": [{"id": "Hy-MT3-7B-Q4_K_M", "status": {"value": "unloaded"}},
                            {"id": "Hy-MT3-30B-A3B-Q4_K_M", "status": {"value": "unloaded"}}]}
    http = RouterHttp("Bonjour", models=seven_first)
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend="http://llama:9931")
    translate._BACKEND_NAME = None
    assert translate.model_id() == "Hy-MT3-30B-A3B-Q4_K_M"
    translate.translate([Segment(0, 1, "Hello")], "en", "fr")
    assert http.chats()[0][1]["model"] == "Hy-MT3-30B-A3B-Q4_K_M"


def test_no_30B_in_the_folder_and_the_folder_s_order_decides(monkeypatch):
    """The name is a wish, not a requirement: a folder holding only the 7B gets the 7B,
    and a job that asks for what is not there is answered by `unknown_model`."""
    only_7b = {"data": [{"id": "Hy-MT3-7B-Q4_K_M", "status": {"value": "unloaded"}}]}
    http = RouterHttp("Bonjour", models=only_7b)
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend="http://llama:9931")
    translate._BACKEND_NAME = None
    assert translate.model_id() == "Hy-MT3-7B-Q4_K_M"


def test_another_quantisation_of_the_30B_is_not_the_default(monkeypatch):
    """`30B` by substring would pick the IQ2 the catalogue also offers, and that is a
    different file with a different answer: the default is one name, exactly."""
    iq2 = {"data": [{"id": "Hy-MT3-7B-Q4_K_M", "status": {"value": "unloaded"}},
                    {"id": "Hy-MT3-30B-A3B-IQ2", "status": {"value": "unloaded"}}]}
    http = RouterHttp("Bonjour", models=iq2)
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend="http://llama:9931")
    translate._BACKEND_NAME = None
    assert translate.model_id() == "Hy-MT3-7B-Q4_K_M"


def test_the_default_is_the_GGUF_get_model_sh_30b_downloads():
    """The default name and the download script's `30b` entry are the same file, and one
    of them drifting is how a job asks for a GGUF nobody downloaded."""
    stem = gguf.MODELS["30b"].file.split(".gguf")[0]
    assert translate.DEFAULT_TRANSLATOR == stem


def test_configuring_a_model_names_that_one(monkeypatch):
    """Two GGUFs in the router's folder: a run says which answers, and the request
    carries that name rather than whichever the router happens to list first."""
    http = RouterHttp("Bonjour")
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend="http://llama:9931", model="Hy-MT3-7B-Q4_K_M")
    assert translate.model_id() == "Hy-MT3-7B-Q4_K_M"
    translate.translate([Segment(0, 1, "Hello")], "en", "fr")
    assert http.chats()[0][1]["model"] == "Hy-MT3-7B-Q4_K_M"


def test_an_unknown_translator_model_says_what_is(monkeypatch):
    """The names it has to offer, in the same line as the name that was wrong: the
    400 arrives an hour of transcription later otherwise."""
    http = RouterHttp("Bonjour")
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend="http://llama:9931")
    assert translate.unknown_model("Hy-MT3-30B-A3B-Q4_K_M") == ""
    why = translate.unknown_model("nope")
    assert "Hy-MT3-30B-A3B-Q4_K_M" in why and "Hy-MT3-7B-Q4_K_M" in why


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


def _serve(monkeypatch, url="http://llama:8080", reply="Bonjour tout le monde"):
    http = ServedHttp(reply)
    monkeypatch.setattr(translate, "_urlopen", http.urlopen)
    translate.configure(backend=url)
    return http


def test_served_prompt_is_hymt3s_own_instruction(monkeypatch):
    segs = [Segment(0, 1, "hello"), Segment(1, 2, "bonjour le monde")]
    prompt = translate.prompt(segs, 1, "en", "fr")

    assert "Please translate the following text into `French`" in prompt
    assert prompt.splitlines()[-1] == "bonjour le monde"
    assert "background information" in prompt


def test_served_prompt_never_wraps_the_cue_in_delimiters(monkeypatch):
    """Hy-MT3's card says "retain the delimiters", and it obeys: quote the cue and
    the quotes turn up in the subtitle. The cue is the last line, bare."""
    segs = [Segment(0, 1, "hello"), Segment(1, 2, "bonjour"), Segment(2, 3, "monde")]
    prompt = translate.prompt(segs, 1, "en", "fr")

    assert prompt.splitlines()[-1] == "bonjour"
    assert not re.search(r"[\u201c\"']\s*bonjour", prompt)
    assert "*[Source Text]*" not in prompt


def test_served_prompt_carries_the_neighbouring_cues(monkeypatch):
    segs = _segs(2 * MT_CONTEXT_CUES + 5)
    mid = MT_CONTEXT_CUES + 1
    prompt = translate.prompt(segs, mid, "en", "fr")

    background = prompt.splitlines()[0]
    assert background.startswith("Background information: ")
    for j in range(mid - MT_CONTEXT_CUES, mid + MT_CONTEXT_CUES + 1):
        if j != mid:
            assert f"line {j}" in background
    outside = [f"line {j}" for j in range(len(segs)) if abs(j - mid) > MT_CONTEXT_CUES]
    assert all(o not in background for o in outside), "window must not swallow the file"


def test_served_prompt_never_asks_for_the_source_language(monkeypatch):
    """Hy-MT3 reads the source language out of the text; naming it made the small
    sizes echo the prompt back, so the audio language is left out."""
    prompt = translate.prompt([Segment(0, 1, "hello")], 0, "zh", "fr")

    assert "Chinese" not in prompt
    assert "French" in prompt


def test_a_cue_with_no_neighbours_still_gets_an_instruction(monkeypatch):
    prompt = translate.prompt([Segment(0, 1, "hello")], 0, "en", "zh")

    assert "Background" not in prompt
    assert prompt.splitlines()[-1] == "hello"
    assert "Chinese" in prompt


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
    translate.configure(backend="http://llama:8080")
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
    translate.configure(backend="http://llama:8080")
    out = translate.translate([Segment(0, 1, "你好")], "zh", "fr")

    assert out[0].text == "y" * 50


def test_a_clean_cue_is_not_asked_twice(monkeypatch):
    calls = []
    monkeypatch.setattr(translate, "_chat", lambda p, lang=None: (calls.append(p), "Bonjour")[1])
    translate.configure(backend="http://llama:8080")
    translate.translate([Segment(0, 1, "你好")], "zh", "fr")

    assert len(calls) == 1


def test_a_translation_reports_the_source_it_generated(monkeypatch):
    """Half the source through the generator is half the bar. Cue count would do, and is
    a worse guess: a 2 s cue and a 12 s cue are not the same generation."""
    monkeypatch.setattr(translate, "_chat", lambda p, lang=None: "oui")
    translate.configure(backend="http://llama:8080")
    seen = []
    segs = [Segment(0, 1, "bonjour"), Segment(1, 2, "bonjour monde"),
            Segment(2, 3, "x" * 11)]
    translate.translate(segs, "en", "fr", progress=lambda done, total: seen.append((done, total)))
    assert seen == [(7, 31), (20, 31), (31, 31)]


def test_a_translation_stops_at_the_next_cue_when_asked(monkeypatch):
    """The page has a Cancel next to the progress bar, and a 2 h movie is hundreds of
    cues: the ask has to be heard at the next one, not at the end of the run."""
    from subtitler.cancel import Asked, Cancelled

    asked = Asked()
    calls = []

    def chatty(prompt_text, lang=None):
        calls.append(prompt_text)
        asked.ask()                      # the page pressed Cancel during cue 1
        return "Bonjour le monde."

    monkeypatch.setattr(translate, "_chat", chatty)
    translate.configure(backend="http://llama:8080")
    segs = [Segment(0, 1, "Hello there"), Segment(1, 2, "General Kenobi")]
    with pytest.raises(Cancelled):
        translate.translate(segs, "en", "fr", cancel=asked)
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
    translate.configure(backend="http://llama:8080")
    with pytest.raises(RuntimeError) as exc:
        translate.translate([Segment(0, 1, "hello")], "en", "fr")

    assert "http://llama:8080" in str(exc.value)
    assert BACKEND_HINT in str(exc.value)


def test_served_health_says_whether_the_translator_is_up(monkeypatch):
    _serve(monkeypatch)
    assert translate.ready() is True
    assert translate.backend() == "http://llama:8080"

    import urllib.error

    def refuse(req, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(translate, "_urlopen", refuse)
    assert translate.ready() is False




# --- Hy-MT3's "Terminology" instruction: the names smaller models guess at

GLOSS = "英伟达\tNvidia\n简硬\tJian-Rou\n老板\tle patron\n"


def _gloss(tmp_path, text=GLOSS):
    path = tmp_path / "terms.tsv"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_terms_come_from_a_file_one_term_per_line(tmp_path, monkeypatch):
    translate.configure(backend="http://llama:8080", glossary=_gloss(tmp_path))

    assert translate._terms("英伟达的股票") == ["英伟达 translates to Nvidia"]
    assert translate._terms("nothing to see") == []


def test_an_absent_glossary_says_so(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="terms.tsv"):
        translate.configure(backend="http://llama:8080",
                            glossary=str(tmp_path / "terms.tsv"))


def test_the_glossary_hands_the_cue_to_the_instruction_it_self_wrote(tmp_path, monkeypatch):
    """The card's own wording, not a paraphrase: `{term} translates to {translation}`
    lines above the usual instruction."""
    translate.configure(backend="http://llama:8080", glossary=_gloss(tmp_path))
    segs = [Segment(0, 1, "老板就是我"), Segment(1, 2, "英伟达的股票"),
            Segment(2, 3, "今天很好")]
    prompt = translate.prompt(segs, 1, "zh", "fr")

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
    translate.configure(backend="http://llama:8080", glossary=_gloss(tmp_path))
    out = translate.translate([Segment(0, 1, "简硬会用吗")], "zh", "fr")

    assert out[0].text == "Jian-Rou."
    assert len(calls) == 2
    assert "简硬 translates to Jian-Rou" in calls[0]
    assert "简硬 translates to Jian-Rou" in calls[1]




def test_no_glossary_means_no_reference_block(tmp_path, monkeypatch):
    translate.configure(backend="http://llama:8080")

    assert translate._terms("英伟达的股票") == []
    prompt = translate.prompt([Segment(0, 1, "英伟达")], 0, "zh", "fr")
    assert "Reference the following translations" not in prompt


def test_the_proxy_env_never_reaches_the_translator_call(tmp_path):
    """The container sets HTTP_PROXY for pypi and huggingface, and urllib honours it
    at import — so a call to http://llama:8080 would ask the proxy, which has never
    resolved that name, and come back 503 with an empty body. The translator is a
    peer service: the request goes out directly, proxy env or not."""
    import json
    import os
    import subprocess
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


def test_the_translator_is_never_loaded_into_this_process(tmp_path):
    """The whole point of BACKEND_URL: the weights are llama.cpp's, so this process
    imports no torch for a translated run — the STT weights keep their GPU to themselves."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import json
    import os
    import subprocess
    import threading

    class Translator(BaseHTTPRequestHandler):
        def do_POST(self):
            body = {"choices": [{"message": {"content": "bonjour"}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data": [{"id": "Hy-MT3-30B-A3B"}]}')

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Translator)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; import subtitler.translate as t\n"
        f"t.configure(backend='http://127.0.0.1:{port}')\n"
        "from subtitler.transcribe import Segment\n"
        "out = t.translate([Segment(0, 1, 'hello')], 'en', 'fr')\n"
        "print(out[0].text, 'torch' in sys.modules, 'transformers' in sys.modules)"
    )
    try:
        out = subprocess.run([sys.executable, "-c", code], cwd=root,
                             env={**os.environ, "PYTHONPATH": str(root)},
                             capture_output=True, text=True, timeout=60)
    finally:
        srv.shutdown()
    assert out.stdout.strip() == "bonjour False False", out.stderr[-400:]
