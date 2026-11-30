"""Local STT with faster-whisper (CTranslate2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_MODEL, MODEL_DOWNLOAD_HINT, detect_device

_MODEL_CACHE: dict[tuple[str, str, str], object] = {}
# requested (model, device, compute_type) -> (used device, used compute_type, note)
_DEVICE: dict[tuple[str, str, str], tuple[str, str, str]] = {}


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    language: str
    language_probability: float
    duration: float
    segments: list[Segment]
    model: str
    device: str


def load_model(model_size: str = DEFAULT_MODEL, device: str | None = None,
               compute_type: str | None = None):
    """Return (model, device, compute_type, note).

    A GPU the container can see is not a GPU ctranslate2 can use: without cuBLAS it
    raises "Library libcublas.so.12 is not found or cannot be loaded". That is an
    image problem, so fall back to cpu/int8 and say so instead of failing the job.
    """
    from faster_whisper import WhisperModel

    dev, ct = detect_device()
    device = device or dev
    compute_type = compute_type or ct
    key = (model_size, device, compute_type)
    if key in _DEVICE:
        device, compute_type, note = _DEVICE[key]
        return _MODEL_CACHE[(model_size, device, compute_type)], device, compute_type, note

    note = ""
    try:
        try:
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except (RuntimeError, ValueError) as e:
            if device != "cuda":
                raise
            device, compute_type = "cpu", "int8"
            note = str(e)
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as e:
        raise RuntimeError(f"could not load Systran/faster-whisper-{model_size}: {e} — "
                           f"{MODEL_DOWNLOAD_HINT}") from e

    _MODEL_CACHE[(model_size, device, compute_type)] = model
    _DEVICE[key] = (device, compute_type, note)
    return model, device, compute_type, note


def release():
    # Drop the cached STT model so the translation model can have the GPU: a 4B
    # chat model plus whisper large-v3 does not fit the 12GB card, so the stages
    # take turns. Weights stay in the HF cache, so the next job reloads them.
    _MODEL_CACHE.clear()
    _DEVICE.clear()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def av_version() -> str:
    try:
        import av
        return getattr(av, "__version__", "unknown")
    except ImportError:
        return "not installed"


def model_is_cached(model_size: str) -> bool:
    """True when the faster-whisper weights are already in the HF cache."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return False
    try:
        return any(r.repo_id == f"Systran/faster-whisper-{model_size}"
                   for r in scan_cache_dir().repos)
    except Exception:
        return False


def transcribe(audio: Path, model_size: str = DEFAULT_MODEL, language: str = "auto",
               task: str = "transcribe", device: str | None = None,
               compute_type: str | None = None, beam_size: int = 5, vad: bool = True,
               progress=None) -> Transcript:
    """Run STT on a wav file.

    `language`: ISO code or 'auto'. `task`: 'transcribe' or 'translate' (whisper
    translate always outputs English).
    """
    model, device, compute_type, note = load_model(model_size, device, compute_type)

    kwargs = dict(
        language=None if language in (None, "auto") else language,
        task=task,
        beam_size=beam_size,
        vad_filter=vad,
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    try:
        segments_iter, info = model.transcribe(str(audio), **kwargs)

        segments: list[Segment] = []
        for s in segments_iter:
            segments.append(Segment(round(s.start, 3), round(s.end, 3), s.text.strip()))
            if progress:
                progress(s.end, info.duration or 0)
    except TypeError as e:
        # faster-whisper 1.2 only works with av >= 12.3 and < 19 (see requirements.txt)
        if "metadata_errors" in str(e):
            raise RuntimeError(
                "incompatible av/faster-whisper pair: faster-whisper 1.2 calls "
                "av.open(metadata_errors=...), which needs 12.3 <= av < 19 "
                f"(av 19 removed it), installed av is {av_version()}. "
                "Rebuild with the pinned requirements.txt"
            ) from e
        raise

    return Transcript(
        language=info.language,
        language_probability=round(info.language_probability, 3),
        duration=round(info.duration or 0, 3),
        segments=segments,
        model=model_size,
        device=f"{device}/{compute_type}" + (f" (fallback: {note})" if note else ""),
    )
