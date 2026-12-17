"""Translate cues into fr / zh / en, cue by cue, with the neighbouring cues.

NLLB was dropped: it translated every cue as an isolated fragment, with no audio
and no surrounding lines, and 600M parameters is not enough for conversational
speech — on a Chinese interview it wrote "Envie de voir" for 英伟达 (Nvidia)
because it read the syllables instead of the word. Every cue now comes with the
cues before and after it, which is what fixes word choice, ellipsis and the
speaker's register.

The translator is always served over HTTP by llama.cpp: `/v1/chat/completions` on
BACKEND_URL (default http://llama:9931, the compose service). Nothing is loaded in
this container, so the weights never want the GPU the transcriber is on and the
model can be bigger than that GPU. That is how tencent/Hy-MT3-30B-A3B — a model
built for translation, 102 languages, 3B active parameters — translates here.

The prompt is Hy-MT3's own task instruction, verbatim: it is the wording the model
was trained on, and paraphrasing it makes the smaller sizes translate the whole
prompt instead of the one cue.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

from .config import (
    BACKEND_URL,
    LANG_NAMES,
    MT_CONTEXT_CUES,
    MT_GLOSSARY,
    BACKEND_HINT,
    MT_TEMPERATURE,
)
from .transcribe import Segment

#: The translator a job asks for when it asks for none: the 30B this project was built
#: for. The stem of `gguf.MODELS["30b"]`, which is the file `tools/get-model.sh 30b`
#: downloads, and the name the router answers to.
DEFAULT_TRANSLATOR = "Hy-MT3-30B-A3B-Q4_K_M"

_BACKEND = BACKEND_URL
_BACKEND_NAME = None            # what the translator reports as its own name
_MODEL = None                   # which model a request names, None = the router chooses
_CONTEXT = None                # configure()d context window, None = config default
_GLOSSARY = None               # configure()d term list, None = the config default

MAX_NEW_TOKENS = 256          # one cue is at most ~30s of speech
# Hy-MT3's own task instructions, quoted verbatim: with and without background cues
DEFAULT_MT = ("Translate the following text into `{lang}`. Note that you should only "
              "output the translated result without any additional explanation:")
MT_WITH_CONTEXT = ("Please translate the following text into `{lang}`, taking the provided "
                   "background information into consideration.")
# the Terminology one: Hy-MT3 obeys these lines, it does not obey a glossary it is
# merely asked to "keep in mind"
MT_TERMS = ("Reference the following translations:\n{terms}\n\n"
            "Translate the following text into `{lang}`. Note that you must only output "
            "the translated result without any additional explanation:")
# a translator that loses the plot answers with its own prompt: these words give it away
LEAKY = re.compile(r"\b(background|context\w*|traduction|traduis\w*|translation|"
                   r"consigne|source text|texte source)\b", re.I)
# only at the start of the reply: "la traduction" is a French word too
LEAD = re.compile(r"^\W{0,6}(background|context\w*|traduction|traduis\w*|translation|"
                  r"consigne|voici|here|note que)", re.I)
# "En français :" — the instruction, echoed
ECHO_LABEL = re.compile(r"^\s*\*{0,2}[^:\n]{0,40}\*{0,2}\s*[:：]\s*")


def backend() -> str:
    """Where the translator answers, for /api/health and the start-up log: an old
    image and an unreachable translator both look the same from the outside."""
    return _BACKEND


def model_id() -> str:
    """Which translator this process uses — /api/health and the job log show it,
    because "the translation did not change" usually means old code is running.
    `unknown` rather than the address: the address was never the model's name, and
    showing it is what made a 400 look like a working configuration."""
    return backend_name() or "unknown"


def unload() -> bool:
    """Ask the translator server to put its model down: the 19.5 GB is worth more
    free than kept, and the next request loads it again (the server runs in router
    mode, where a named model is loaded on demand and `POST /models/unload` drops it).

    Returns whether the server understood, because an older llama.cpp without the
    router endpoints 404s and the translation has still finished by then.
    """
    try:
        _post(f"{_BACKEND}/models/unload", {"model": _name_or_explain()}, timeout=30)
        return True
    except Exception:
        return False


def loaded() -> bool | None:
    """Is a model resident in the translator right now? None when the server did not
    say: an answer of True/False comes from the router's own model list, which is also
    how /api/health tells "the translator is up" from "the translator is loaded"."""
    models = _router_list()
    if not models:
        return None
    want = backend_name()
    for m in models:
        if m.get("id", "").rsplit("/")[-1] == want:
            value = (m.get("status") or {}).get("value")
            return value == "loaded" if value else None
    return None


def ready() -> bool:
    """Can the translator be reached? A translator that is still loading its weights
    answers 503, which is the difference between "the model is bad" and "the model is
    not up yet"."""
    try:
        _get(f"{_BACKEND}/health", timeout=5)
        return True
    except Exception:
        return False


def configure(context: int | None = None, backend: str | None = None,
              glossary: str | None = None, model: str | None = None):
    """Where the translator answers and how much context each cue gets
    (--backend-url / --mt-context / --mt-glossary / mt_model=). None means "the config
    default", so a job that does not ask is not affected by the job before it.

    `model` is one the router was given by its folder: Hy-MT3-7B-Q4_K_M answers a 5 GB
    question, Hy-MT3-30B-A3B-Q4_K_M a 19.5 GB one. Which of them exist is the folder's
    business, and `model_names()` is how a caller finds out.
    """
    global _CONTEXT, _BACKEND, _BACKEND_NAME, _GLOSSARY, _MODEL
    if backend is not None and backend != _BACKEND:
        _BACKEND_NAME = None
        _BACKEND = backend
    if model != _MODEL:
        _BACKEND_NAME = None      # the answer depends on the choice being resolved again
        _MODEL = model
    _CONTEXT = MT_CONTEXT_CUES if context is None else context
    _GLOSSARY = _read_glossary(glossary if glossary is not None else MT_GLOSSARY)


def _context() -> int:
    return _CONTEXT if _CONTEXT is not None else MT_CONTEXT_CUES


def _read_glossary(spec: str | None) -> list[tuple[str, str]] | None:
    """`term` and its translation, one per line, `tab` (or `=`) between them.

    None is "no glossary set": the config default. A path that is not there is an
    error, because a glossary that silently stopped existing is a run where the
    names went back to being syllables.
    """
    if spec is None:
        spec = MT_GLOSSARY
    if not spec:
        return []
    path = Path(spec).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"translator glossary {path} is not a file "
                                "(SUBTITLER_MT_GLOSSARY / --mt-glossary)")
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sep = "\t" if "\t" in line else "=" if "=" in line else None
        if sep is None:
            continue
        src, _, tgt = line.partition(sep)
        if src.strip() and tgt.strip():
            terms.append((src.strip(), tgt.strip()))
    return terms


def _terms(cue: str) -> list[str]:
    """The glossary lines worth showing: only the terms this cue contains.

    Dumpting the whole list in the prompt makes the 1.8B answer with the list.
    """
    return [f"{src} translates to {tgt}" for src, tgt in (_GLOSSARY or [])
            if src in cue]


def _language(code: str) -> str:
    """Language name for the prompt; a code we do not name is still a hint."""
    return LANG_NAMES.get(code, f"{code} (ISO 639-1)")


def _neighbours(segments: list[Segment], i: int) -> tuple[list[str], list[str]]:
    """The cues before and after cue i, in the order they were spoken."""
    n = _context()
    before = [segments[j].text.strip() for j in range(max(0, i - n), i)]
    after = [segments[j].text.strip()
             for j in range(i + 1, min(len(segments), i + n + 1))]
    return before, after


def prompt(segments: list[Segment], i: int, src: str, tgt: str) -> str:
    """One cue, with the cues around it, for a translator in another process.

    Hy-MT3 names the target language and nothing else: it knows 102 languages and
    reads the source out of the text, so the audio language never appears in the
    prompt. Saying it out loud ("the subtitles are in Chinese") made the smaller
    sizes echo the prompt back instead of translating.

    The neighbours go in as one line of background, not as the markdown block in the
    model card: the same words, laid out as `*[Background Information]* … lines …
    *[Source Text]* … line`, made the 1.8B translate the whole block over and over.
    Wrapping the cue in quotes is worse still — the card's "retain delimiters" is
    literal, and the quotes end up in the cue.
    """
    before, after = _neighbours(segments, i)
    cue = segments[i].text.strip()
    lang = LANG_NAMES[tgt]
    terms = _terms(cue)
    terms = MT_TERMS.format(terms="\n".join(terms), lang=lang) + "\n\n" if terms else ""
    if not (before or after):
        return terms + DEFAULT_MT.format(lang=lang) + "\n\n" + cue
    return (terms + "Background information: " + " ".join(before + after) + "\n\n"
            + MT_WITH_CONTEXT.format(lang=lang) + "\n\n" + cue)


def bare_prompt(tgt: str, cue: str = "") -> str:
    """The smallest prompt there is: what a cue that came out wrong is retried with.

    The glossary goes on the retry too — a cue was mistranslated because of the
    term, so dropping the term from the second attempt fixes nothing. The cue itself
    is what the caller appends.
    """
    base = DEFAULT_MT.format(lang=LANG_NAMES[tgt])
    terms = _terms(cue)
    if not terms:
        return base
    return MT_TERMS.format(terms="\n".join(terms), lang=LANG_NAMES[tgt])


# the translator is a compose hostname, and urllib honours the proxy the container
# sets for pypi and huggingface: a proxy that cannot resolve it answers 503
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req, timeout):
    return _OPENER.open(req, timeout=timeout)


def _get(url: str, timeout: float = 300) -> dict:
    try:
        with _urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except (urllib.error.URLError, ValueError) as e:
        raise RuntimeError(f"{url} -> {e} — {BACKEND_HINT}") from e


def _post(url: str, payload: dict, timeout: float = 300) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with _urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"{url} -> {e.code}: {detail} — {BACKEND_HINT}") from e
    except (urllib.error.URLError, ValueError) as e:
        raise RuntimeError(f"{url} -> {e} — {BACKEND_HINT}") from e


def _offerings() -> list[dict]:
    """Every model the translator would answer to, and whether it is resident: the
    router lists the models in its folder, and a single-model server has exactly one.
    Empty when the server is not up to say, which is the one case where a name cannot
    be checked."""
    if router := _router_list():
        return [{"model": m["id"].rsplit("/")[-1],
                 "loaded": (m.get("status") or {}).get("value") == "loaded"}
                for m in router if m.get("id")]
    try:
        name = _get(f"{_BACKEND}/v1/models", timeout=5)["data"][0]["id"].rsplit("/")[-1]
        return [{"model": name, "loaded": True}]
    except Exception:
        return []


def preferred_name() -> str:
    """The model a job gets when it names none: this project's translator, and the
    folder's first model when that GGUF is not in the folder.

    The one name, not a family: `Hy-MT3-30B-A3B-Q4_K_M` is the GGUF `tools/get-model.sh
    30b` downloads, and an IQ2 or a Q6 of the same model is a different file with a
    different answer. If it is not there, the folder's own order decides.
    """
    names = model_names()
    if DEFAULT_TRANSLATOR in names:
        return DEFAULT_TRANSLATOR
    return names[0] if names else ""


def model_names() -> list:
    """Every name the translator would answer to: what `mt_model=` may name."""
    return [m["model"] for m in _offerings()]


def model_details() -> list[dict]:
    """The same list, with whether each model's weights are resident: the page's
    translator picker needs the name and the answer to "is it loaded" together."""
    return _offerings()


def unknown_model(name: str) -> str:
    """Why `name` is not one of the translator's models, in the same breath as the
    names that are. Empty when it is known, or when the server will not say what it
    has: then the request has to be what tells us.

    Worth asking before a transcription that costs an hour: a job that cannot translate
    is only found out at the end otherwise."""
    known = model_names()
    if not known or name in known:
        return ""
    return (f"{name!r} is not a translator model: {' or '.join(known)} answer on "
            f"{_BACKEND}. Which of them is worth using is the folder's business: "
            f"tools/get-model.sh prints the names it can download")


def backend_name() -> str:
    """What a request has to name: the model configured for this run, or the one this
    project prefers, or the folder's first.

    The router's list comes first, not /v1/models: a router answers empty there until a
    model is loaded, and the app loads its model on the first request that names it —
    so asking the OpenAI list first gets an empty list, and a name made of the server's
    address is a 400 the router answers with `model 'http://llama:9931' not found`.
    That is how a translated movie died on 2026-12-17, one cue from the end.

    An answer of "" is not remembered, because the translator answers empty at start:
    the start-up log asked while the router was still coming up, the empty answer was
    kept, and every cue after it carried `"model": ""` — `model name is missing from
    the request`, at the end of a translation. Only a name found is worth caching."""
    global _BACKEND_NAME
    if _BACKEND_NAME is not None:
        return _BACKEND_NAME
    name = _MODEL or preferred_name()
    if name:
        _BACKEND_NAME = name
    return name


def _router_list() -> list:
    """The router's own model list: every model it could load, loaded or not, each with
    a `status.value`. An empty list means the server has none, or is too old to have
    the route at all."""
    try:
        return _get(f"{_BACKEND}/models", timeout=5).get("data", [])
    except Exception:
        return []


def _clean(reply: str, lang: str | None = None) -> str:
    """One line, no wrapping: a cue is one cue. The asterisks matter because the
    served model sometimes echoes the markdown of its own template, and so does a
    translated copy of the instruction ("En français :")."""
    reply = " ".join(reply.split()).strip().strip("*\"'")
    head, sep, tail = reply.partition(":")
    if sep and len(head) <= 40 and (LEAKY.search(head)
                                    or (lang and lang.lower() in head.lower())):
        reply = tail.strip().strip("*\"'")
    return reply


def _leaked(reply: str, cue: str) -> bool:
    """Did the translator answer this cue, or re-write its way through it?

    markdown (the template echoing through), more than one line (it answered for the
    neighbours too), the prompt's own words, and an answer far longer than the cue
    could be are the four shapes this model degrades into. Any of them is worth a
    second attempt: the retry costs 0.8s, a subtitle line of instructions costs the
    whole file's credibility.
    """
    return ("*" in reply or "\n" in reply or bool(LEAD.search(reply))
            or len(reply) > 4.5 * len(cue) + 40)


def _name_or_explain() -> str:
    """The name a request carries, or the reason there is none.

    An empty name is a 400 whose text says `model name is missing from the request`,
    which is the router's problem, not ours: the folder is empty, or the router was
    started without `--models-dir`. Say that instead, before the cue is sent."""
    if not (name := backend_name()):
        if not ready():
            return ""      # the request will fail on the connection, which says more
        raise RuntimeError(
            f"{_BACKEND} names no model to ask for: its /models list is empty. Fill "
            f"SUBTITLER_GGUF_DIR (tools/get-model.sh NAME) or give the translator "
            f"--models-dir /models — the router loads a model on the request that "
            f"names one, so it has to know the names")
    return name


def _chat(prompt_text: str, lang: str | None = None) -> str:
    body = {
        "model": _name_or_explain(),   # required by a router, ignored by a single-model server
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": MT_TEMPERATURE,
        "max_tokens": MAX_NEW_TOKENS,
    }
    return _clean(_post(f"{_BACKEND}/v1/chat/completions", body)["choices"][0]["message"]["content"], lang)


def translate(segments: list[Segment], src: str, tgt: str, cancel=None,
              progress=None) -> list[Segment]:
    """Translate in place, cue by cue, timings preserved.

    Cue by cue because the answer must line up with the cue: batching a window
    and asking for a numbered list is faster, but a dropped line shifts every
    timing after it, and that is not a failure the user sees.

    `cancel` asks the job to stop, and a cue is the checkpoint: the translation of a
    2 h movie is hundreds of calls, so a stop is noticed in a second rather than at the
    end of the run.

    `progress` reports the characters of the source handled out of the total, which is
    the honest proxy for how much generating is left: the answer is about as long as the
    cue. Cue count would be the same shape and a worse guess, because a 2 s cue and a
    12 s cue do not cost the same generation.
    """
    if not segments or src == tgt:
        return segments
    if tgt not in LANG_NAMES:
        raise ValueError(f"unsupported subtitle language: {tgt}")

    total = sum(len(seg.text) for seg in segments)
    done = 0
    out: list[Segment] = []
    for i, seg in enumerate(segments):
        if cancel:
            # one cue of asking for nothing: the cues already translated are in the
            # caller's hands, and are thrown away with the rest
            cancel.check(f"after cue {i} of {len(segments)}")
        if not seg.text.strip():
            out.append(seg)
            done += len(seg.text)
            continue
        text = translate_cue(segments, i, src, tgt)
        if not text:
            raise RuntimeError(
                f"{model_id()} returned no translation for cue {i + 1} ({seg.text!r})"
            )
        out.append(Segment(seg.start, seg.end, text))
        done += len(seg.text)
        if progress:
            progress(done, total)
    return out


def translate_cue(segments: list[Segment], i: int, src: str, tgt: str) -> str:
    """One cue from a translator in another process.

    The background shape that makes word choice and register work is also the shape
    the smaller sizes (1.8B, and probably 3B active parameters) lose the plot on: the
    answer comes back translating the neighbours, or the instruction, or both. So the
    cue goes back on its own, with no context at all, when that happens — the one
    prompt every size obeys — and the shorter of the two answers wins.
    """
    cue = segments[i].text.strip()
    lang = LANG_NAMES[tgt]
    reply = _chat(prompt(segments, i, src, tgt), lang)
    if not _leaked(reply, cue):
        return reply
    retry = _chat(bare_prompt(tgt, cue) + "\n\n" + cue, lang)
    return retry if not _leaked(retry, cue) or len(retry) < len(reply) else reply
