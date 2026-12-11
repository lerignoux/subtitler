"""Models, languages and defaults."""

from __future__ import annotations

import os
from pathlib import Path

# STT models (faster-whisper / CTranslate2 names)
MODELS = {
    "large-v3": "best multilingual accuracy, needs ~5GB VRAM in fp16",
    "large-v3-turbo": "~6x faster, slightly less accurate, ~3GB VRAM",
    "medium": "CPU-friendly fallback",
    "small": "fast, low quality",
}
DEFAULT_MODEL = "large-v3"

# STT models that are not whisper: loaded with transformers instead of CTranslate2.
# Cohere Transcribe 2 (apache-2.0, 14 languages, word-level timestamps at 10ms) is
# what to reach for when whisper mishears the audio — it is also the forced aligner,
# so a transcript can be timed against audio it already has.
# STT models that are not whisper: loaded with transformers instead of CTranslate2.
# Cohere Transcribe 2 (apache-2.0, 14 languages, word-level timestamps at 10ms) is
# what to reach for when whisper mishears the audio — it is also the forced aligner,
# so a transcript can be timed against audio it already has.
COHERE_MODELS = {
    "cohere-transcribe-2.0": "2B parameters, best accuracy (~9GB of RAM in bf16)",
    "cohere-transcribe-2.0-nano": "~1B parameters, the CPU-friendly one (~2GB of RAM)",
}


def stt_models() -> list[dict]:
    """Every STT model on offer, the recommended ones first, with the engine that
    loads it and the line the UI shows under the name. Whisper names next to
    Cohere names is how a picker ends up looking like four sizes of the same thing.
    """
    return [{"model": m, "engine": "cohere", "why": why}
            for m, why in COHERE_MODELS.items()] + [
        {"model": m, "engine": "whisper", "why": why} for m, why in MODELS.items()]


def stt_is_cohere(model: str) -> bool:
    """Which STT backend a model name asks for."""
    return model in COHERE_MODELS or model.startswith("cohere-transcribe")

# Upload limit for the web API. Bigger files go through the CLI with --server,
# which extracts the audio locally instead of shipping the whole video.
MAX_UPLOAD_BYTES = int(os.environ.get("SUBTITLER_MAX_UPLOAD", 1024 ** 3))

# How long a piece of audio goes to the transcriber at a time, in minutes. One batch
# for a 2 h recording is how the GPU runs out of memory; the cut is made at a silence,
# so a part boundary is never a cut word. 0 sends the whole recording in one batch.
CHUNK_MINS = float(os.environ.get("SUBTITLER_CHUNK_MINS", 30))

# Audio languages we care about (whisper supports ~100, we expose these + auto)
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

# Whisper and translation weights are fetched from huggingface on first use, from inside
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


# ctranslate2 dlopen()s these when device="cuda": the driver (injected by the
# container runtime) and cuBLAS 12 (which a slim image has no idea about).
CUDA_LIBS = ("libcuda.so.1", "libcublas.so.12")


def cuda_libs_ok() -> str:
    """First CUDA library ctranslate2 needs that cannot be loaded, '' when all load."""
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
        import ctranslate2
    except ImportError:
        return False, "ctranslate2 is not installed"
    try:
        if ctranslate2.get_cuda_device_count() < 1:
            return False, "no GPU visible in the container"
    except Exception:
        return False, "no GPU visible in the container"

    missing = cuda_libs_ok()
    if missing:
        return False, (f"GPU visible but {missing} cannot be loaded "
                       "(nvidia-cublas-cu12 is in requirements.txt, or mount the host CUDA libs)")
    return True, ""


def detect_device() -> tuple[str, str]:
    """Return (device, compute_type) for faster-whisper."""
    usable, _ = cuda_status()
    if usable:
        return "cuda", "float16"
    return "cpu", "int8"
