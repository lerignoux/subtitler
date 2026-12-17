"""Models, languages and defaults."""

from __future__ import annotations

import os
from pathlib import Path

# Cohere Transcribe 2 is also the forced aligner, so a transcript can be timed
# against audio it already has.
STT_MODELS = {
    # `ram` is what the weights and one batch want at once, in GB: a job that cannot
    # have it is refused before the model is loaded, not OOM-killed halfway through
    "cohere-transcribe-2.0": {"why": "2B parameters, best accuracy", "ram": 9},
    "cohere-transcribe-2.0-nano": {"why": "~1B parameters, the CPU-friendly one", "ram": 2},
}
DEFAULT_MODEL = "cohere-transcribe-2.0"


def stt_models() -> list[dict]:
    """Every STT model on offer, with the engine that loads it and the line the UI
    shows under the name."""
    return [{"model": m, "engine": "cohere", "why": v["why"], "ram": v["ram"]}
            for m, v in STT_MODELS.items()]


def stt_ram(model_size: str) -> int:
    """GB a job needs to hold `model_size` and one batch. 0 for an unknown name, which
    is `stt_model`'s error to give, not this function's."""
    return STT_MODELS.get(model_size, {}).get("ram", 0)


def mem_available_gb() -> float | None:
    """GB of RAM the kernel would give a new allocation, or None when it will not say.

    MemAvailable, not MemFree: it discounts what the page cache gives back under
    pressure, which is the number that matters when the question is "can this model
    load". /proc/meminfo is Linux, so a mac or a windows box answers None and the
    caller runs the job without a preflight.
    """
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        return None
    return None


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

# bigger files go through the CLI with --server, which extracts audio locally
MAX_UPLOAD_BYTES = int(os.environ.get("SUBTITLER_MAX_UPLOAD", 1024 ** 3))

# what a `path=` job may read; the jobs dir is always allowed, nothing outside is
INPUT_DIRS = [Path(p).expanduser() for p in
              os.environ.get("SUBTITLER_INPUT_DIRS", "").split(":") if p.strip()]

# one batch for a 2 h recording is how the GPU runs out of memory; cut at a silence
CHUNK_MINS = float(os.environ.get("SUBTITLER_CHUNK_MINS", 30))

AUDIO_LANGS = ["auto", "fr", "zh", "en", "ja", "es"]
SUB_LANGS = ["fr", "zh", "en"]

# cues of background given to the translator either side of each one
MT_CONTEXT_CUES = int(os.environ.get("SUBTITLER_MT_CONTEXT", 2))

# `term<TAB>translation` lines, fed to Hy-MT3's Terminology instruction: without them
# it hears names (Jansen, Nvidia) as syllables
MT_GLOSSARY = os.environ.get("SUBTITLER_MT_GLOSSARY", "")

# any OpenAI-compatible endpoint; the default names the compose service
BACKEND_URL = (os.environ.get("BACKEND_URL") or "http://llama:9931").rstrip("/")

# greedy, so the same cue answers the same way twice; Hy-MT3's card allows 0
MT_TEMPERATURE = float(os.environ.get("SUBTITLER_MT_TEMPERATURE", 0))

BACKEND_HINT = (
    "the translator answers over HTTP and did not answer: start it "
    "(docker compose up -d), wait for its 19.5 GB to load (docker compose logs llama), "
    "or put the address of one that is running in BACKEND_URL"
)

LANG_NAMES = {"en": "English", "fr": "French", "zh": "Chinese",
              "ja": "Japanese", "es": "Spanish"}

# the raw failure of a weight download is a connection stack trace
MODEL_DOWNLOAD_HINT = (
    "if the weights are not cached yet this is usually the container having no direct "
    "internet: set HTTP_PROXY/HTTPS_PROXY in docker-compose.override.yml, or pre-download "
    "the model on the host into the mounted ./models dir (HF_HOME=/app/models hf download <repo>)"
)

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

# ffmpeg.wasm has no fontconfig: the font file goes into the wasm FS and comes back
# through fontsdir=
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


# a GPU the runtime injects is not one torch can use: a slim image has no cuBLAS
CUDA_LIBS = ("libcuda.so.1", "libcublas.so.12")


def cuda_libs_ok() -> str:
    """First CUDA library that cannot be loaded, '' when all load.

    A diagnostic, not the gate: a `pip install torch` wheel carries its own libcublas
    inside `torch/lib`, reached by the rpath torch was linked with, and `ctypes` does
    not search that path. So this says nothing about whether torch can use the GPU."""
    import ctypes

    for lib in CUDA_LIBS:
        try:
            ctypes.CDLL(lib)
        except OSError:
            return lib
    return ""


def cuda_status() -> tuple[bool, str]:
    """(usable, why not) for GPU STT. A visible GPU is not enough: cuBLAS must load too."""
    try:
        import torch
    except ImportError:
        return False, "torch is not installed"
    try:
        if not torch.cuda.is_available():
            return False, "no GPU visible in the container"
    except Exception:
        return False, "no GPU visible in the container"

    try:
        # the only question worth asking: can torch run a cuBLAS op on this GPU. The
        # loader paths cannot answer it — a wheel's own libcublas is reached by torch's
        # rpath, which ctypes does not search — so a driver and a library that are both
        # there used to be called broken, and the job ran on the CPU for an hour.
        torch.nn.functional.linear(torch.zeros(2, 2, device="cuda"),
                                   torch.zeros(2, 2, device="cuda"))
    except Exception as e:
        missing = cuda_libs_ok()
        hint = (f" {missing} cannot be loaded (the CUDA build of torch needs its nvidia "
                "libraries, or mount the host CUDA libs)") if missing else ""
        return False, f"torch cannot use the GPU: {e}{hint}"
    return True, ""


def detect_device() -> str:
    """Where the STT weights go: cuda when torch can use the GPU, cpu otherwise."""
    usable, _ = cuda_status()
    return "cuda" if usable else "cpu"
