"""Translate cues into fr / zh / en, cue by cue, with the neighbouring cues.

NLLB was dropped: it translated every cue as an isolated fragment, with no audio
and no surrounding lines, and 600M parameters is not enough for conversational
speech — on a Chinese interview it wrote "Envie de voir" for 英伟达 (Nvidia)
because it read the syllables instead of the word. Every cue now comes with the
cues before and after it, which is what fixes word choice, ellipsis and the
speaker's register.

Two ways to reach the translator, sharing everything but the loading:

* in-process: transformers + torch, weights in this container (Qwen3-4B, ~8GB
  in bf16). Nothing else to run, but the image carries torch and the weights
  want the GPU the transcriber is using.
* served: `SUBTITLER_MT_SERVER` points at any OpenAI-compatible
  `/v1/chat/completions` (llama.cpp's llama-server, vLLM, SGLang). The weights
  live in another process or another machine, so the model can be much bigger
  than this container's GPU. That is how tencent/Hy-MT3-30B-A3B — a model built
  for translation, 102 languages, 3B active parameters — translates here.

The served prompt is Hy-MT3's own task instruction, verbatim: it is the wording
the model was trained on, and paraphrasing it makes the smaller sizes translate
the whole prompt instead of the one cue.
"""

from __future__ import annotations

import inspect
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

from .config import (
    LANG_NAMES,
    MODEL_DOWNLOAD_HINT,
    MT_CONTEXT_CUES,
    MT_GLOSSARY,
    MT_MODEL,
    MT_SERVER,
    MT_SERVER_HINT,
    MT_TEMPERATURE,
)
from .transcribe import Segment

_TOK = None
_MODEL = None
_MODEL_ID = None               # configure()d model, None = config default
_CONTEXT = None                # configure()d context window, None = config default
_SERVER = MT_SERVER            # configure()d endpoint, "" = the in-process model
_SERVER_NAME = None            # name the served translator reports
_GLOSSARY = None               # configure()d term list, None = the config default

MAX_NEW_TOKENS = 256          # one cue is at most ~30s of speech
SYSTEM = (
    "You translate movie subtitles. Answer with the translation of the last line "
    "only: no notes, no alternatives, no quotes around it."
)
# tencent/Hy-MT3's documented instructions: the "Default Translation" one with no
# neighbouring cues, the "Background Information" one with them.
DEFAULT_MT = ("Translate the following text into `{lang}`. Note that you should only "
              "output the translated result without any additional explanation:")
MT_WITH_CONTEXT = ("Please translate the following text into `{lang}`, taking the provided "
                   "background information into consideration.")
# ... and the "Terminology" one, which comes first: the same instruction with a few
# `{term} translates to {translation}` lines above it. Hy-MT3 obeys those lines; it
# does not obey a glossary we asked it to "keep in mind".
MT_TERMS = ("Reference the following translations:\n{terms}\n\n"
            "Translate the following text into `{lang}`. Note that you must only output "
            "the translated result without any additional explanation:")
# A served translator that loses the plot rewrites its own prompt, answers for its
# neighbours, or wraps the cue in markdown. All of those carry the prompt's words.
LEAKY = re.compile(r"\b(background|context\w*|traduction|traduis\w*|translation|"
                   r"consigne|source text|texte source)\b", re.I)
# ... and only at the start of the reply: "la traduction" is a French word too.
LEAD = re.compile(r"^\W{0,6}(background|context\w*|traduction|traduis\w*|translation|"
                  r"consigne|voici|here|note que)", re.I)
# "En français :" / "Traduction en français :" — the instruction, echoed
ECHO_LABEL = re.compile(r"^\s*\*{0,2}[^:\n]{0,40}\*{0,2}\s*[:：]\s*")


def model_id() -> str:
    """Which translator this process would use — /api/health and the job log show it,
    because "the translation did not change" usually means old code is running."""
    return _served_name() if _SERVER else (_MODEL_ID or MT_MODEL)


def is_served() -> bool:
    """True when the translator answers in another process: nothing to load here,
    and its weights are not this container's problem."""
    return bool(_SERVER)


def ready() -> bool:
    """Can the translator be reached? The served one answers /health, the
    in-process one needs its weights in the HF cache — a fr/zh job that never
    downloaded them did not use the translator, which is the difference between
    "the model is bad" and "the image is stale"."""
    if _SERVER:
        try:
            _get(f"{_SERVER}/health", timeout=5)
            return True
        except Exception:
            return False
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return False
    try:
        return any(r.repo_id == model_id() for r in scan_cache_dir().repos)
    except Exception:
        return False


def configure(model: str | None = None, context: int | None = None,
              server: str | None = None, glossary: str | None = None):
    """Which translator this run uses (--mt-model / --mt-context / --mt-server /
    --mt-glossary).

    None means "the config default", so a job that does not ask is not affected by
    the job before it. Switching translator drops the loaded weights: only one
    translator is ever resident.
    """
    global _MODEL_ID, _CONTEXT, _TOK, _MODEL, _SERVER, _SERVER_NAME, _GLOSSARY
    url = server if server is not None else _SERVER
    wanted = model or (None if url else MT_MODEL)
    if url != _SERVER or (wanted or None) != (_MODEL_ID or None):
        _TOK = _MODEL = None
        _SERVER_NAME = None
    _SERVER = url
    _MODEL_ID = wanted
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


def _load():
    """Load tokenizer + model once per process (Qwen3-4B-Instruct, ~8GB in bf16)."""
    global _TOK, _MODEL
    if _MODEL is not None:
        return _TOK, _MODEL
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise RuntimeError(
            "translation needs transformers+torch: pip install transformers torch"
        ) from None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    # transformers renamed torch_dtype -> dtype in 5.x
    kw = (
        {"dtype": dtype}
        if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
        else {"torch_dtype": dtype}
    )
    try:
        _TOK = AutoTokenizer.from_pretrained(model_id())
        _MODEL = AutoModelForCausalLM.from_pretrained(model_id(), **kw).to(device).eval()
    except Exception as e:
        raise RuntimeError(f"could not load {model_id()}: {e} — {MODEL_DOWNLOAD_HINT}") from e
    return _TOK, _MODEL


def release():
    """Forget the loaded model, so the STT weights can share one GPU."""
    global _TOK, _MODEL
    _TOK = None
    _MODEL = None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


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
    """One cue, wrapped in the cues around it so the context is not guessed."""
    before, after = _neighbours(segments, i)
    parts = [f"The subtitles are {_language(src)} subtitles.",
             f"Translate the last line into {LANG_NAMES[tgt]}.",
             "Keep names, numbers and register as they are."]
    terms = _terms(segments[i].text)
    if terms:
        parts.append("Use these translations of names and terms:")
        parts += terms
    if before:
        parts.append("Spoken just before:")
        parts += before
    if after:
        parts.append("Spoken just after:")
        parts += after
    parts.append("Now translate:")
    parts.append(segments[i].text.strip())
    return "\n".join(parts)


def served_prompt(segments: list[Segment], i: int, src: str, tgt: str) -> str:
    """The same cue for a translator served by another process.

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


def served_default(tgt: str, cue: str = "") -> str:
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


# The Served Translator is a peer service, usually on a compose hostname
# (http://llama:8080), and a proxy has never resolved one. urllib honours the
# proxy environment the container sets for pypi and huggingface, and a proxy that
# cannot reach the translator answers 503 with an empty body — so every request here goes
# past the proxy. A SUBTITLER_MT_SERVER on another LAN machine is still a local
# route, not something a filtering proxy is asked to reach.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req, timeout):
    return _OPENER.open(req, timeout=timeout)


def _get(url: str, timeout: float = 300) -> dict:
    try:
        with _urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except (urllib.error.URLError, ValueError) as e:
        raise RuntimeError(f"{url} -> {e} — {MT_SERVER_HINT}") from e


def _post(url: str, payload: dict, timeout: float = 300) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with _urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"{url} -> {e.code}: {detail} — {MT_SERVER_HINT}") from e
    except (urllib.error.URLError, ValueError) as e:
        raise RuntimeError(f"{url} -> {e} — {MT_SERVER_HINT}") from e


def _served_name() -> str:
    """What the served translator calls itself (/v1/models), so /api/health and the
    job log say Hy-MT3-30B-A3B rather than a URL. The URL when it will not say."""
    global _SERVER_NAME
    if _SERVER_NAME is None:
        try:
            _SERVER_NAME = (_get(f"{_SERVER}/v1/models", timeout=5)["data"][0]["id"]
                            .rsplit("/")[-1])
        except Exception:
            _SERVER_NAME = ""
    return _SERVER_NAME or _SERVER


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


def _chat(prompt_text: str, lang: str | None = None) -> str:
    body = {
        "model": _MODEL_ID or _served_name(),
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": MT_TEMPERATURE,
        "max_tokens": MAX_NEW_TOKENS,
    }
    return _clean(_post(f"{_SERVER}/v1/chat/completions", body)["choices"][0]["message"]["content"], lang)


def _generate(messages: list[dict]) -> str:
    import torch

    tok, model = _load()
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,          # subtitles want a stable reading, not a fresh one
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return _clean(tok.decode(new_tokens, skip_special_tokens=True))


def translate(segments: list[Segment], src: str, tgt: str) -> list[Segment]:
    """Translate in place, cue by cue, timings preserved.

    Cue by cue because the answer must line up with the cue: batching a window
    and asking for a numbered list is faster, but a dropped line shifts every
    timing after it, and that is not a failure the user sees.
    """
    if not segments or src == tgt:
        return segments
    if tgt not in LANG_NAMES:
        raise ValueError(f"unsupported subtitle language: {tgt}")

    out: list[Segment] = []
    for i, seg in enumerate(segments):
        if not seg.text.strip():
            out.append(seg)
            continue
        if is_served():
            text = _served_cue(segments, i, src, tgt)
        else:
            text = _generate([
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt(segments, i, src, tgt)},
            ])
        if not text:
            raise RuntimeError(
                f"{model_id()} returned no translation for cue {i + 1} ({seg.text!r})"
            )
        out.append(Segment(seg.start, seg.end, text))
    return out


def _served_cue(segments: list[Segment], i: int, src: str, tgt: str) -> str:
    """One cue from a translator in another process.

    The background shape that makes word choice and register work is also the shape
    the smaller sizes (1.8B, and probably 3B active parameters) lose the plot on: the
    answer comes back translating the neighbours, or the instruction, or both. So the
    cue goes back on its own, with no context at all, when that happens — the one
    prompt every size obeys — and the shorter of the two answers wins.
    """
    cue = segments[i].text.strip()
    lang = LANG_NAMES[tgt]
    reply = _chat(served_prompt(segments, i, src, tgt), lang)
    if not _leaked(reply, cue):
        return reply
    retry = _chat(served_default(tgt, cue) + "\n\n" + cue, lang)
    return retry if not _leaked(retry, cue) or len(retry) < len(reply) else reply
