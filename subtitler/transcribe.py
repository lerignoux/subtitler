"""Local STT with faster-whisper (CTranslate2), or Cohere Transcribe 2 (transformers)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import (CHUNK_MINS, COHERE_MODELS, DEFAULT_MODEL, MODEL_DOWNLOAD_HINT,
                     detect_device, stt_is_cohere)
from .media import (audio_duration, energy_profile, part_path, quiet_cuts, slice_audio)

_MODEL_CACHE: dict[tuple[str, str, str], object] = {}
# requested (model, device, compute_type) -> (used device, used compute_type, note)
_DEVICE: dict[tuple[str, str, str], tuple[str, str, str]] = {}
_COHERE_CACHE: dict[tuple[str, str], tuple] = {}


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
                           f"weights dir: {weights_dir()}. {MODEL_DOWNLOAD_HINT}") from e

    _MODEL_CACHE[(model_size, device, compute_type)] = model
    _DEVICE[key] = (device, compute_type, note)
    return model, device, compute_type, note


def release():
    # Drop the cached STT model so the translation model can have the GPU: a 4B
    # chat model plus whisper large-v3 does not fit the 12GB card, so the stages
    # take turns. Weights stay in the HF cache, so the next job reloads them.
    _MODEL_CACHE.clear()
    _DEVICE.clear()
    _COHERE_CACHE.clear()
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


def weights_dir() -> str:
    """Where STT and translation weights land: $HF_HOME, else huggingface_hub's default.

    In the image HF_HOME is /app/models, which the compose files mount from the host,
    so a download on the host is the download the container sees."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return HF_HUB_CACHE
    except ImportError:
        return "unset"


def model_is_cached(model_size: str) -> bool:
    """True when the faster-whisper weights are already in the HF cache."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return False
    try:
        if stt_is_cohere(model_size):
            repo = model_size if "/" in model_size else f"CohereLabs/{model_size}"
            return any(r.repo_id == repo for r in scan_cache_dir().repos)
        return any(r.repo_id == f"Systran/faster-whisper-{model_size}"
                   for r in scan_cache_dir().repos)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Cohere Transcribe 2: the ASR model that hears what whisper mishears, and that
# times every word in the same pass (10ms). config.COHERE_MODELS names them.
# ---------------------------------------------------------------------------

def cohere_id(model_size: str) -> str:
    """The hub repo for a short name like 'cohere-transcribe-2.0-nano'."""
    return model_size if "/" in model_size else f"CohereLabs/{model_size}"


# The model type transformers dispatches on for Cohere Transcribe 2. It lives on
# transformers main only: a release answers `from_pretrained` for the repo but has
# no such model, which reads as a download that never finishes.
_COHERE_TYPE = "cohere_asr_v2"
_COHERE_READY: bool | None = None


def cohere_ready() -> bool:
    """Can this install load the Cohere STT models? Asked once per process, because
    it imports transformers.

    The model has to be *registered*, not merely present as a module: a transformers
    that has the file but no entry in MODEL_MAPPING_NAMES cannot `from_pretrained` it.
    MODEL_MAPPING_NAMES is keyed by model type and valued by class name — asking its
    values is how a good install reports False and the picker blames the release.
    """
    global _COHERE_READY
    if _COHERE_READY is None:
        try:
            import importlib.util

            if importlib.util.find_spec(f"transformers.models.{_COHERE_TYPE}") is None:
                _COHERE_READY = False
            else:
                from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

                _COHERE_READY = _COHERE_TYPE in MODEL_MAPPING_NAMES
        except Exception:  # no transformers at all, or one too old to have the mapping
            _COHERE_READY = False
    return _COHERE_READY


def default_model() -> str:
    """What the UI preselects and `--model` uses when told nothing: the smaller
    Cohere when this install can run it, whisper otherwise. First key of
    config.COHERE_MODELS is the one offered as the default, by design CPU-friendly.
    """
    return next(iter(COHERE_MODELS)) if cohere_ready() else DEFAULT_MODEL


def stt_backend_status() -> tuple[bool, str]:
    """(ok, one-line version list or why not) for what a job needs beyond python:

    * torchaudio's native library, which the Cohere word timestamps are made of. It is
      dlopened only when the aligner runs, so a torchaudio built for a different CUDA
      line than its torch fails there, not here, and that is the one failure worth
      naming — "Could not load this library: .../libtorchaudio.so".
    * soundfile and soxr, which decode the audio file itself. transformers does not
      declare them and says "pip install transformers[audio]" — an extra that would
      pull an unpinned torchaudio and undo the exact pair pin above.
    """
    versions: list[str] = []
    try:
        import torchaudio
        from torchaudio.functional import forced_align, merge_tokens  # noqa: F401
        versions.append(f"torchaudio {getattr(torchaudio, '__version__', '?')}")
    except Exception as e:
        return False, f"torchaudio: {type(e).__name__}: {e}"
    for mod, name in (("soundfile", "soundfile"), ("soxr", "soxr")):
        try:
            m = __import__(mod)
            versions.append(f"{name} {getattr(m, '__version__', '?')}")
        except Exception as e:
            return False, (f"{mod}: {type(e).__name__}: {e} — the audio file has to be "
                           "decoded by these; the image installs them from "
                           "requirements.txt (not `transformers[audio]`, which would "
                           "replace the pinned torchaudio))")
    return True, ", ".join(versions)


def same_device(a: str, b: str) -> bool:
    """Do these two torch device names mean the same place to run? `cuda` and `cuda:0`
    do — that is the same GPU, and `.to("cuda")` reports the second. An index on one
    side is a question about that one GPU (cpu has none), so `cuda` matches `cuda:1`
    unless both name an index and they disagree."""
    def split(name):
        kind, _, index = str(name).partition(":")
        return kind.lower(), (int(index) if index.isdigit() else None)

    ka, ia = split(a)
    kb, ib = split(b)
    if ka != kb:
        return False
    return ia is None or ib is None or ia == ib


def transformers_version() -> str:
    """What the cohere readiness error and `subtitler info` report, because the two
    failures look alike and mean different things: a version says which transformers
    is installed, an import error says it is there but broken (an image that installed
    it with --no-deps has no regex, tokenizers or safetensors)."""
    try:
        import transformers

        return getattr(transformers, "__version__", "unknown")
    except Exception as e:
        return f"{e} (installed but not importable)"


def load_cohere(model_size: str, device: str | None = None, compute_type: str | None = None):
    """Return (model, processor, device, dtype_note). CPU by default: the nano runs
    87s of audio in under 30s on 8 cores, and the GPU is Whisper's to use."""
    if not cohere_ready():
        raise RuntimeError(
            f"the {model_size} STT model is not in transformers {transformers_version()}: "
            "the cohere_asr_v2 model type landed in the 5.27 release, so update it "
            "(pip install 'transformers>=5.27,<6'; in the image, rebuild it with "
            "--no-cache). Only a Cohere engine newer than that release needs "
            "--build-arg WITH_COHERE_MAIN=1"
        )
    ok, why = stt_backend_status()
    if not ok:
        raise RuntimeError(
            f"the {model_size} Engine cannot run here: {why}. torch and torchaudio "
            "must be the same version and come from one index (the image sets "
            "TORCH_INDEX/TORCH_VERSION for that); `subtitler info` prints the same "
            "answer"
        )

    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as e:
        raise RuntimeError(
            f"the {model_size} STT model is a transformers model: pip install -r "
            "requirements.txt (torch, torchaudio and transformers, which is pinned to "
            "the release that has cohere_asr_v2)"
        ) from e

    dev, _ = detect_device()
    device = device or dev
    key = (model_size, device)
    if key in _COHERE_CACHE:
        # the device the weights are actually on, not the one that was asked for: a
        # model that fell back to CPU must not be handed back as if it were on cuda
        model, processor, used = _COHERE_CACHE[key]
        return model, processor, used, "cached"

    repo = cohere_id(model_size)
    # same_device, not ==: `cuda:0` is a request for the GPU too
    dtype = torch.bfloat16 if same_device(device, "cuda") else torch.float32

    def load(dtype, device):
        """`from_pretrained` reads `dtype` but not the device: whatever the device is,
        the weights land on CPU, and the first layer answers

            Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type)
            should be the same

        the moment the inputs (which transcribe_cohere does move) reach them. Ask
        after loading, before anything is run."""
        model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, dtype=dtype)
        model.to(device)
        return model.eval()

    try:
        model = load(dtype, device)
        processor = AutoProcessor.from_pretrained(repo)
    except Exception as e:
        if not same_device(device, "cuda"):
            raise RuntimeError(f"could not load {repo}: {e} — {MODEL_DOWNLOAD_HINT}") from e
        device, dtype = "cpu", torch.float32
        note = str(e)
        model = load(dtype, device)
        processor = AutoProcessor.from_pretrained(repo)
    else:
        note = ""

    # Ask the weights where they are instead of trusting what was asked for: an image
    # built without `load()`'s `.to(device)` answers CPUBFloat16Type to CUDA inputs and
    # the failure looks like a torch bug. This makes it say which image to rebuild.
    #
    # And compare the way torch names a device, not string to string: `.to("cuda")`
    # places the weights on `cuda:0`, which is the same device said two ways. The first
    # version of this check called that a mismatch and failed a run that was working.
    placed = str(next(model.parameters()).device)
    if not same_device(placed, device):
        raise RuntimeError(
            f"{repo} left its weights on {placed} while the inputs go to {device} "
            f"(device note: {note or 'none'}). "
            "If those are the same GPU said twice, the running image predates the "
            "device check: prove it with "
            "`docker compose exec subtitler grep -c same_device "
            "/app/subtitler/transcribe.py` (no match means an old image), then "
            "`docker compose up -d --force-recreate` — compose leaves a running "
            "container alone even after the image behind it is rebuilt. If the "
            "weights really are on the host's memory rather than the GPU, this "
            "image loads the model without moving it."
        )
    device = placed          # the inputs follow the weights, not the other way round

    _COHERE_CACHE[key] = (model, processor, device)
    return model, processor, device, note


# A cue should be readable while it is on screen: that is what these cap.
# The Chinese the nano aligns is one character per word, so CJK gets a lower count.
MAX_CHARS = 42
MAX_CJK_CHARS = 22
MAX_SECS = 5.0        # a cue this long is a second cue already
GAP_SECS = 0.55       # longer pause than this is a new cue
SENTENCE_END = tuple("。！？.!?")


def _cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff" or "\uac00" <= ch <= "\ud7af"


def char_timings(text: str, chunks: list[dict]) -> list[tuple[int, int, float, float]]:
    """One timed span per character of the transcript.

    The aligner's own `text` is not the transcript: it drops characters that merged
    during alignment (伟 in 英伟达), so the text comes from the transcript and only the
    timing comes from the chunks, matched forward in order. A character no chunk
    matched takes the time of the one before it: the transcript must come out whole.
    """
    when: list[tuple[float, float] | None] = [None] * len(text)
    pos = 0
    for c in chunks:
        word = c["text"]
        if not word:
            continue
        start = text.find(word, pos)
        if start < 0:
            start = text.find(word[0], pos)      # the chunk lost the rest of the word
            if start < 0:
                continue
            word = word[0]
        stamp = (float(c["timestamp"][0]), float(c["timestamp"][1]))
        for i in range(start, min(start + len(word), len(text))):
            when[i] = stamp
        pos = start + len(word)

    # A character no chunk matched sits in the gap between its timed neighbours. It
    # used to inherit the previous word's window whole, which is how two cues came to
    # share seconds: an unaligned 圣诞树 next to an aligned 谁 took over 2.00->2.48 and
    # showed up beside it.
    # A character no chunk matched sits in the gap between its timed neighbours. It
    # used to inherit the previous word's window whole, which is how two cues came to
    # share seconds: an unaligned 圣诞树 next to an aligned 谁 took over 2.00->2.48 and
    # showed up beside it. A run of them gets the gap spread across it instead.
    stamps: list[tuple[float, float]] = [None] * len(when)   # type: ignore[assignment]
    prev_end, i = 0.0, 0
    while i < len(when):
        if when[i] is not None:
            stamps[i] = when[i]
            prev_end = when[i][1]
            i += 1
            continue
        # punctuation is not a word: it closes where the word before it closed, rather
        # than drifting towards the next one
        if not text[i].isalnum():
            stamps[i] = (prev_end, prev_end)
            i += 1
            continue
        j = i
        while j < len(when) and when[j] is None:
            j += 1
        following = next((when[k] for k in range(j, len(when)) if when[k]), None)
        end = following[0] if following else prev_end + 0.4 * (j - i)
        step = max((end - prev_end) / (j - i), 0.4) if following else 0.4
        for k in range(i, j):
            stamps[k] = (prev_end + step * (k - i), prev_end + step * (k - i + 1))
        prev_end = stamps[j - 1][1]
        i = j
    return [(i, i + 1, s[0], s[1]) for i, s in enumerate(stamps)]


def cues_from_alignment(text: str, chunks: list[dict]) -> list[Segment]:
    """Word timestamps (10ms) into cues: cut on a pause, a sentence end, or when the
    cue is too long to read. Whisper segments arrive pre-split; the aligner does not."""
    cues: list[Segment] = []
    span = [0, 0, 0.0, 0.0]        # char start, char end, t start, t end of the cue
    started = False

    def close() -> None:
        nonlocal started
        if not started:
            return
        body = text[span[0]:span[1]].strip()
        if body:
            cues.append(Segment(round(span[2], 3), round(span[3], 3), body))
        started = False

    for c0, c1, t0, t1 in char_timings(text, chunks):
        if started:
            gap = t0 - span[3]
            chars = len(text[span[0]:span[1]])
            body = text[span[0]:span[1]]
            limit = limit_for(body)
            if (gap > GAP_SECS or t1 - span[2] > MAX_SECS or chars + (c1 - c0) > limit
                    or body.rstrip().endswith(SENTENCE_END)):
                close()
        if not started:
            span[0], span[2] = c0, t0
            started = True
        span[1], span[3] = c1, t1
    close()
    return readable_order(merge_fragments(cues))


def readable_order(cues: list[Segment]) -> list[Segment]:
    """Two cues must never want the same second of the screen. The aligner's timings
    are monotonic but the characters it skipped are not, so a cue can still be handed a
    window that runs into the next one: cut the first one short."""
    for i in range(len(cues) - 1):
        if cues[i].end > cues[i + 1].start:
            cues[i] = Segment(cues[i].start, max(cues[i].start, cues[i + 1].start), cues[i].text)
    return cues


def limit_for(text: str) -> int:
    """Chinese characters carry more per character, so a CJK cue is shorter."""
    return MAX_CJK_CHARS if any(_cjk(c) for c in text) else MAX_CHARS


def merge_fragments(cues: list[Segment]) -> list[Segment]:
    """A one-character cue is a glitch of the aligner, not a cue: fold it back. (The
    transcript has the word, the chunk only had a piece of it.)"""
    out: list[Segment] = []
    for cue in cues:
        prev = out[-1] if out else None
        if prev and len(cue.text) < 3 and len(prev.text) + len(cue.text) <= limit_for(prev.text):
            joined = prev.text + ("" if _cjk(prev.text[-1]) or _cjk(cue.text[0]) else " ") + cue.text
            out[-1] = Segment(prev.start, max(prev.end, cue.end), joined)
        else:
            out.append(cue)
    return out



def _join_chunks(parts: list[str]) -> str:
    """One transcript out of the chunks long audio is processed in.

    The processor splits audio longer than 35 s at quiet points and rejoins the result
    through `audio_chunk_index`; a boundary mid-word wants a space, a CJK boundary
    does not. Chinese aligns per character, so joining those with a space would put
    spaces inside every cue."""
    out = ""
    for part in parts:
        part = (part or "").strip()
        if not part:
            continue
        if out and not (_cjk(out[-1]) or _cjk(part[0])):
            out += " "
        out += part
    return out


def moved_to_dtype(inputs, dtype):
    """Put the batch on the model's dtype, and only the tensors that carry numbers.

    `attention_mask` is an int: casting it to bf16 alongside the features is how a
    batch ends up attending to nothing, and `input_features` is float32 while the
    weights are bf16, which is the type error this is here to avoid."""
    for name in list(inputs):
        value = inputs[name]
        if hasattr(value, "is_floating_point") and value.is_floating_point():
            inputs[name] = value.to(dtype=dtype)
    return inputs


def transcribe_cohere(audio: Path, model_size: str, language: str = "auto",
                      device: str | None = None, compute_type: str | None = None,
                      progress=None) -> Transcript:
    model, processor, device, note = load_cohere(model_size, device, compute_type)
    import torch

    lang = None if language in (None, "auto") else language
    # Ask the model what it is rather than comparing the device to a string. This asked
    # `device == "cuda"`, and load_cohere hands back the name torch gave the weights
    # (`cuda:0`), so the answer was False and the inputs went out float32 while the
    # weights were bf16:

    #     Input type (float) and bias type (c10::BFloat16) should be the same

    # The weights also know when they fell back to CPU fp32, which is the other half of
    # why the dtype must not be guessed from the request.
    dtype = next(model.parameters()).dtype
    inputs = processor.apply_transcription_request(str(audio), language=lang)
    inputs = moved_to_dtype(inputs.to(device), dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, return_alignment_logits=True)
    texts = processor.decode(out.sequences, skip_special_tokens=True)
    # one text per chunk of the audio, one alignment per audio (absolute times).
    # The logits stay where the model put them: they are frames x vocab (~1 GB for a
    # long chunk), and torchaudio's forced_align, which align_word_timestamps ends up
    # calling, has a CUDA kernel.
    aligned = processor.align_word_timestamps(
        texts, out.alignment_logits, inputs["attention_mask"],
        language=lang, audio_chunk_index=inputs["audio_chunk_index"])

    segments = cues_from_alignment(_join_chunks(texts), aligned[0]["chunks"])
    duration = max((s.end for s in segments), default=0.0)
    if progress:
        progress(duration, duration)
    return Transcript(
        # the model detects the language but does not report which one it picked
        language=lang or "auto",
        language_probability=1.0 if lang else 0.0,
        duration=round(duration, 3),
        segments=segments,
        model=model_size,
        device=device + (f" (fallback: {note})" if note else ""),
    )



def transcribe(audio: Path, model_size: str = DEFAULT_MODEL, language: str = "auto",
               task: str = "transcribe", device: str | None = None,
               compute_type: str | None = None, beam_size: int = 5, vad: bool = True,
               progress=None) -> Transcript:
    """Run STT on a wav file, one sitting at a time when it is short enough.

    `language`: ISO code or 'auto'. `task`: 'transcribe' or 'translate' (whisper
    translate always outputs English).

    A long recording is cut at a silence and gone through part by part, then joined
    back together: `transcribe_in_parts`.
    """
    def engine(part: Path, part_progress=None) -> Transcript:
        # Cohere's transcript is always verbatim in the audio's own language: there is
        # no translate task, the cues go to the Translator like any other language.
        if stt_is_cohere(model_size):
            return transcribe_cohere(part, model_size, language, device, compute_type,
                                     part_progress)
        return transcribe_whisper(part, model_size, language, task, device, compute_type,
                                  beam_size, vad, part_progress)

    if CHUNK_MINS > 0:
        total = audio_duration(audio)
        block_secs, levels = energy_profile(audio)
        cuts = quiet_cuts(total, levels, block_secs, CHUNK_MINS * 60)
        if cuts:
            return transcribe_in_parts(audio, total, cuts, engine, progress)
    return engine(audio, progress)


def transcribe_in_parts(audio: Path, total: float, cuts: list[float], engine,
                        progress=None) -> Transcript:
    """One part at a time, each cut made in a silence, and the clock put back after.

    The parts are cut from the wav with ffmpeg rather than in memory so the machine
    never holds the whole recording, the engine, and one part's worth of activations
    at once; and each part is deleted as soon as its cues are in, so the disk stays
    the only place a 2 h recording exists.
    """
    bounds = [0.0] + list(cuts) + [float(total)]
    parts = []
    for n in range(len(bounds) - 1):
        start, end = bounds[n], bounds[n + 1]
        part = part_path(audio, n)
        slice_audio(audio, start, end, part)
        try:
            def at(done: float, _total: float, start=start) -> None:
                if progress:
                    progress(start + done, total)
            parts.append((start, engine(part, at)))
        finally:
            part.unlink(missing_ok=True)
        if progress:
            progress(end, total)
    return merge_parts(parts)


def merge_parts(parts: list[tuple[float, Transcript]]) -> Transcript:
    """One Transcript out of the parts: the cues move back to where their part sits in
    the recording, and the language is whatever most of the parts agreed it was."""
    from collections import Counter

    segments: list[Segment] = []
    for offset, part in parts:
        for s in part.segments:
            segments.append(Segment(round(s.start + offset, 3), round(s.end + offset, 3), s.text))
    languages = [p.language for _, p in parts if p.language not in ("", "auto", None)]
    if not languages:
        languages = [parts[0][1].language]
    language = Counter(languages).most_common(1)[0][0] if languages else parts[0].language
    return Transcript(
        language=language,
        language_probability=round(sum(p.language_probability for _, p in parts) / len(parts), 3),
        duration=round(max((s.end for s in segments), default=total_duration(parts)), 3),
        segments=sorted(segments, key=lambda s: (s.start, s.end)),
        model=parts[0][1].model,
        device=parts[0][1].device + f" ({len(parts)} parts)",
    )


def total_duration(parts: list[tuple[float, Transcript]]) -> float:
    return max((offset + p.duration for offset, p in parts), default=0.0)


def transcribe_whisper(audio: Path, model_size: str, language: str = "auto",
                       task: str = "transcribe", device: str | None = None,
                       compute_type: str | None = None, beam_size: int = 5,
                       vad: bool = True, progress=None) -> Transcript:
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
