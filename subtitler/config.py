"""Models, languages and defaults."""

from __future__ import annotations

import os
from pathlib import Path

# The STT model: Cohere Transcribe 2 (apache-2.0, 14 languages, word-level timestamps
# at 10 ms), loaded with transformers. It is also the forced aligner, so a transcript
# can be timed against audio it already has.
STT_MODELS = {
    "cohere-transcribe-2.0": "2B parameters, best accuracy (~9GB of RAM in bf16)",
    "cohere-transcribe-2.0-nano": "~1B parameters, the CPU-friendly one (~2GB of RAM)",
}
DEFAULT_MODEL = "cohere-transcribe-2.0"


def stt_models() -> list[dict]:
    """Every STT model on offer, with the engine that loads it and the line the UI
    shows under the name."""
    return [{"model": m, "engine": "cohere", "why": why} for m, why in STT_MODELS.items()]


def stt_model(name: str | None) -> str:
    """The STT model to run, or a clear error naming the ones there are.

    Whisper used to be the default here, and `--model large-v3` is in scripts and saved
    URLs: "no such model" with no idea of what to write instead is how those break.
    """
    if not name or name == "auto":
        return DEFAULT_MODEL
    if name in STT_MODELS:
        return name
    raise RuntimeError(
        f"no such STT model: {name} — whisper was removed from this app, pick one of "
        f"{', '.join(STT_MODELS)}")

# Upload limit for the web API. Bigger files go through the CLI with --server,
# which extracts the audio locally instead of shipping the whole video.
MAX_UPLOAD_BYTES = int(os.environ.get("SUBTITLER_MAX_UPLOAD", 1024 ** 3))

# Folders a job may be pointed at by path= instead of uploading the file: the way a
# curl client (or an agent with no docker socket) reaches a 40 GB recording without
# shipping it. os.pathsep (":" on Linux) separated; the jobs dir is always allowed,
# and nothing outside these roots is ever read. A path= outside them is refused.
INPUT_DIRS = [Path(p).expanduser() for p in
              os.environ.get("SUBTITLER_INPUT_DIRS", "").split(":") if p.strip()]

# How long a piece of audio goes to the transcriber at a time, in minutes. One batch
# for a 2 h recording is how the GPU runs out of memory; the cut is made at a silence,
# so a part boundary is never a cut word. 0 sends the whole recording in one batch.
CHUNK_MINS = float(os.environ.get("SUBTITLER_CHUNK_MINS", 30))

# Audio languages we care about (Cohere Transcribe 2 knows 14, we expose these + auto)
AUDIO_LANGS = ["auto", "fr", "zh", "en", "ja", "es"]

# Subtitle output languages
SUB_LANGS = ["fr", "zh", "en"]

# The translator: a chat model, not an NMT model, because it is given the cues
# around each cue (see subtitler/translate.py). In-process model, ~8GB in bf16.
MT_MODEL = os.environ.get("SUBTITLER_MT_MODEL") or "Qwen/Qwen3-4B-Instruct-2507"
MT_CONTEXT_CUES = int(os.environ.get("SUBTITLER_MT_CONTEXT", 2))   # cues before/after

# Hy-MT3's "Terminology" instruction: `term<TAB>translation` lines, one per line,
# copied into the prompt of the cues that contain them. Names (Jansen, Nvidia) are
# what the small sizes hear as syllables without them. Empty = no glossary.
MT_GLOSSARY = os.environ.get("SUBTITLER_MT_GLOSSARY", "")

# A translator served by another process: any OpenAI-compatible endpoint
# (llama.cpp's llama-server, vLLM, SGLang). Set this and the weights leave this
# container, which is what makes a model too big for its GPU usable.
MT_SERVER = (os.environ.get("SUBTITLER_MT_SERVER") or "").rstrip("/")

# …or name the backend instead of its address, which is what the compose stack
# does (MT_BACKEND in .env): `hy-mt3` is the llama.cpp service docker-compose.yml
# starts, `qwen` loads the model installed in this image. An address typed out in
# SUBTITLER_MT_SERVER wins, for a server on another machine or port. Empty means
# the same as qwen: nothing is served, so nothing is configured.
MT_BACKEND = (os.environ.get("SUBTITLER_MT_BACKEND") or "").strip().lower()
MT_BACKENDS = {"hy-mt3": "http://hy-mt3:8080", "qwen": ""}
if MT_BACKEND and MT_BACKEND not in MT_BACKENDS:
    raise ValueError(f"SUBTITLER_MT_BACKEND={MT_BACKEND!r} is not one of "
                     f"{', '.join(sorted(MT_BACKENDS))}")
MT_SERVER = MT_SERVER or MT_BACKENDS.get(MT_BACKEND, "")

# Subtitles want one stable reading of a cue, not a fresh one every run, so the
# served translator runs greedy. Hy-MT3's own card suggests temperature 0.7,
# top_p 1.0, top_k -1 for the 30B-A3B model; 0 is allowed and reproducible.
MT_TEMPERATURE = float(os.environ.get("SUBTITLER_MT_TEMPERATURE", 0))

MT_SERVER_HINT = (
    "the translator is served outside this container: start it (docker compose up -d "
    "hy-mt3, or MT_BACKEND in .env), or set MT_BACKEND=qwen to translate with the "
    "model installed in the image"
)

# Prompt language names: the subtitle targets above, plus the audio languages
# a transcript can arrive in
LANG_NAMES = {"en": "English", "fr": "French", "zh": "Chinese",
              "ja": "Japanese", "es": "Spanish"}

# Model weights are fetched from huggingface on first use, from inside
# the container. When that fails the raw error is a connection stack trace, so
# every model-loading failure ends with this.
MODEL_DOWNLOAD_HINT = (
    "if the weights are not cached yet this is usually the container having no direct "
    "internet: set HTTP_PROXY/HTTPS_PROXY in docker-compose.override.yml, or pre-download "
    "the model on the host into the mounted ./models dir (HF_HOME=/app/models hf download <repo>)"
)

# ffmpeg subtitles filter style (libass ForceStyle)
BURN_STYLE = (
    "FontName=DejaVu Sans"
    ",FontSize=18"
    ",PrimaryColour=&H00FFFFFF&"
    ",OutlineColour=&H80000000&"
    ",BorderStyle=1"
    ",Outline=1"
    ",Shadow=0"
    ",Alignment=2"
    ",MarginV=20"
)

MAX_CHARS_PER_LINE = 42

# Fonts the browser can load into ffmpeg.wasm (it has no fontconfig, so the
# font file must be written in the wasm FS and passed with fontsdir=).
FONT_CANDIDATES = {
    "latin": [
        ("DejaVu Sans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ("Liberation Sans", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ],
    "cjk": [
        ("Noto Sans CJK SC", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        ("WenQuanYi Zen Hei", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        ("AR PL UMing CN", "/usr/share/fonts/truetype/arphic/uming.ttc"),
    ],
}

CJK_LANGS = {"zh", "ja"}


def font_for(lang: str) -> dict | None:
    """First installed font able to render `lang` -> {family, path, size}."""
    for family, path in FONT_CANDIDATES["cjk" if lang in CJK_LANGS else "latin"]:
        p = Path(path)
        if p.exists():
            return {"family": family, "path": str(p), "size": p.stat().st_size}
    return None


# A GPU the container can see is not necessarily one torch can use: the driver is
# injected by the runtime and cuBLAS 12 is a library a slim image has no idea about.
CUDA_LIBS = ("libcuda.so.1", "libcublas.so.12")


def cuda_libs_ok() -> str:
    """First CUDA library that cannot be loaded, '' when all load."""
    import ctypes

    for lib in CUDA_LIBS:
        try:
            ctypes.CDLL(lib)
        except OSError:
            return lib
    return ""


def cuda_status() -> tuple[bool, str]:
    """(usable, why not) for GPU STT. A visible GPU is not enough, cuBLAS must load too."""
    try:
        import torch
    except ImportError:
        return False, "torch is not installed"
    try:
        if not torch.cuda.is_available():
            return False, "no GPU visible in the container"
    except Exception:
        return False, "no GPU visible in the container"

    missing = cuda_libs_ok()
    if missing:
        return False, (f"GPU visible but {missing} cannot be loaded "
                       "(the CUDA build of torch needs its nvidia libraries, or mount the "
                       "host CUDA libs)")
    return True, ""


def detect_device() -> str:
    """Where the STT weights go: cuda when torch can use the GPU, cpu otherwise."""
    usable, _ = cuda_status()
    return "cuda" if usable else "cpu"
