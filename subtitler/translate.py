"""Translate cues into fr / zh with a chat model, using the neighbouring cues.

NLLB was dropped: it translated every cue as an isolated fragment, with no audio
and no surrounding lines, and 600M parameters is not enough for conversational
speech — on a Chinese interview it wrote "Envie de voir" for 英伟达 (Nvidia)
because it read the syllables instead of the word. A chat model is given the two
cues before and after each line, which is what fixes word choice, ellipsis and
the speaker's register.

transformers 4.57 (the pin `qwen-asr` forces on the qwen3-asr branch) calls the
dtype argument `torch_dtype`, transformers 5 calls it `dtype`, so the load is
written for both instead of pinning one of them.
"""

from __future__ import annotations

import inspect

from .config import LANG_NAMES, MODEL_DOWNLOAD_HINT, MT_CONTEXT_CUES, MT_MODEL
from .transcribe import Segment

_TOK = None
_MODEL = None
_MODEL_ID = None               # configure()d model, None = config default
_CONTEXT = None                # configure()d context window, None = config default

MAX_NEW_TOKENS = 256          # one cue is at most ~30s of speech
SYSTEM = (
    "You translate movie subtitles. Answer with the translation of the last line "
    "only: no notes, no alternatives, no quotes around it."
)


def model_id() -> str:
    """Which translator this process would use — /api/health and the job log show it,
    because "the translation did not change" usually means old code is running."""
    return _MODEL_ID or MT_MODEL


def weights_are_cached() -> bool:
    """True when the translator weights are already in the HF cache.

    A fr/zh job that never downloaded them did not use the translator, which is the
    difference between "the model is bad" and "the image is stale".
    """
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return False
    try:
        return any(r.repo_id == model_id() for r in scan_cache_dir().repos)
    except Exception:
        return False


def configure(model: str | None = None, context: int | None = None):
    """Which translator this run uses (--mt-model / --mt-context).

    None means "the config default", so a job that does not ask is not affected by
    the job before it. Switching model drops the loaded weights: only one
    translator is ever resident.
    """
    global _MODEL_ID, _CONTEXT, _TOK, _MODEL
    wanted = model or MT_MODEL
    if wanted != _MODEL_ID:
        _TOK = _MODEL = None
    _MODEL_ID = wanted
    _CONTEXT = MT_CONTEXT_CUES if context is None else context


def _context() -> int:
    return _CONTEXT if _CONTEXT is not None else MT_CONTEXT_CUES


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


def prompt(segments: list[Segment], i: int, src: str, tgt: str) -> str:
    """One cue, wrapped in the cues around it so the context is not guessed."""
    before = [segments[j].text.strip()
              for j in range(max(0, i - _context()), i)]
    after = [segments[j].text.strip()
             for j in range(i + 1, min(len(segments), i + _context() + 1))]

    parts = [f"The subtitles are {_language(src)} subtitles.",
             f"Translate the last line into {LANG_NAMES[tgt]}.",
             "Keep names, numbers and register as they are."]
    if before:
        parts.append("Spoken just before:")
        parts += before
    if after:
        parts.append("Spoken just after:")
        parts += after
    parts.append("Now translate:")
    parts.append(segments[i].text.strip())
    return "\n".join(parts)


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
    reply = tok.decode(new_tokens, skip_special_tokens=True)
    return " ".join(reply.split()).strip().strip('"')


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
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt(segments, i, src, tgt)},
        ]
        text = _generate(messages)
        if not text:
            raise RuntimeError(
                f"{model_id()} returned no translation for cue {i + 1} ({seg.text!r})"
            )
        out.append(Segment(seg.start, seg.end, text))
    return out
