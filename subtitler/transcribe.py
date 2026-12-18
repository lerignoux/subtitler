"""Local STT: Cohere Transcribe 2 (transformers), with torchaudio for the word timings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import (CHUNK_MINS, DEFAULT_MODEL, MODEL_DOWNLOAD_HINT, detect_device,
                     mem_available_gb, stt_model, stt_ram)
from .media import (audio_duration, energy_profile, part_path, quiet_cuts, slice_audio)

# (model, device) -> (model, processor, device the weights are actually on)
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
    """True when the STT weights are already in the HF cache.

    The stage message is the difference between "loading and transcribing" and
    "downloading first", and a wrong answer there looks like a stalled download."""
    try:
        from huggingface_hub import scan_cache_dir

        repo = cohere_id(model_size)
        return any(r.repo_id == repo for r in scan_cache_dir().repos)
    except Exception:
        return False


def cohere_id(model_size: str) -> str:
    """The hub repo for a short name like 'cohere-transcribe-2.0-nano'."""
    return model_size if "/" in model_size else f"CohereLabs/{model_size}"


# transformers answers `from_pretrained` for the repo before it has the model type,
# which reads as a download that never finishes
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


def release() -> None:
    """Put the loaded STT models down.

    The translator is a separate process holding 19.5 GB, and the transcriber holds
    9 GB of its own: the machine has never been able to run both at once, so the job
    hands its memory back before the translation starts. The next transcription pays
    the load again, which is the cheaper half of the trade.
    """
    _COHERE_CACHE.clear()
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def default_model() -> str:
    """What the UI preselects and what `--model` uses when told nothing. There is one
    engine now, so it is the first name in config.STT_MODELS, by design the one that
    runs anywhere."""
    return stt_model(DEFAULT_MODEL)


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


# what torch and the allocator say when RAM or VRAM is gone, against every one
_OOM = ("out of memory", "bad_alloc", "cannot allocate", "DefaultCPUAllocator")


STT_NAMES = ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano")


class OutOfMemory(RuntimeError):
    """The device said no, in words worth acting on.

    Its own type because a load-time refusal and a too-long part are both "out of
    memory" to a caller, and they want opposite answers: one is the wrong model for the
    card, the other is the wrong part length. `part_secs` is the second shape only.
    """

    def __init__(self, message: str, part_secs: float | None = None):
        super().__init__(message)
        self.part_secs = part_secs


def is_out_of_memory(e: BaseException) -> bool:
    """Did this exception run out of memory, in the way that kills a worker?

    torch raises `torch.cuda.OutOfMemoryError` for VRAM, which is a subclass of
    RuntimeError, and the CPU allocator dies as a bare `MemoryError` or a C++
    `bad_alloc` that arrives as an Exception with one of these words in it.
    """
    if isinstance(e, OutOfMemory):
        return True                       # ours, already translated into advice
    if isinstance(e, MemoryError):
        return True                       # the allocator said no, in as many words
    text = f"{type(e).__name__}: {e}".lower()
    return any(w in text for w in _OOM)


def vram_free_gb() -> float | None:
    """GB of the card torch is not using, or None when there is no card to ask.

    torch only, because the card lies no other way: the machine's RAM says nothing
    about a 12 GB GPU that is 97% full. `mem_get_info` asks the driver, so it counts
    what another process is holding — the translator container, or the transcription
    this process loaded a minute ago and has not let go of yet.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, _total = torch.cuda.mem_get_info()
        return free / 1024 ** 3
    except Exception:
        return None


def out_of_memory(model_size: str, device: str, already: bool = False,
                  part_secs: float | None = None) -> str:
    """Why the job will not fit, said far enough to act on.

    Which memory is asked of matters: a 12 GB card that is 97% full is not the
    machine's RAM being short, and the machine's free RAM says nothing about a
    transcription that OOMs on the GPU. The two refusals want different answers — a
    model too big for the card is the wrong `model=`, a part too big is the wrong
    `SUBTITLER_CHUNK_MINS` — so the message says which one happened.
    """
    need = stt_ram(model_size)
    smaller = ", ".join(m for m in STT_NAMES if m != model_size) or "none smaller to offer"
    if same_device(device, "cuda"):
        free = vram_free_gb()
        here = f", {free:.1f} GB of the card is free right now" if free is not None else ""
        if part_secs:
            why = (f"the part it was working on was {part_secs / 60:.0f} min long, and "
                   f"its activations are what did not fit: SUBTITLER_CHUNK_MINS (now "
                   f"{CHUNK_MINS:g}) cuts the recording into shorter parts")
        else:
            why = ("the weights themselves did not fit on the card: something else is "
                   "holding it — the translator container while a translation runs, or "
                   "a transcription this process cached and has not let go of")
        return (f"{model_size} ran out of the GPU: {cohere_id(model_size)} wants about "
                f"{need} GB{here}. {why}; a smaller model is {smaller} "
                f"(model= on the API)")
    free = mem_available_gb()
    have = f", and the machine has {free:.1f} GB free" if free is not None else ""
    spent = "ran out of" if already else "wants"
    hint = (f" — the part it was working on was {part_secs / 60:.0f} min long, and "
            f"SUBTITLER_CHUNK_MINS (now {CHUNK_MINS:g}) cuts the recording into shorter "
            f"parts") if part_secs else ""
    return (f"{model_size} {spent} RAM: {cohere_id(model_size)} wants about {need} GB"
            f"{have}. The translator container, when a translation is running, holds "
            f"about 20 GB of it. The recording is processed in parts so that its "
            f"activations stay small{hint}; a smaller model is {smaller} "
            f"(model= on the API)")


def preflight(model_size: str, device: str) -> None:
    """Refuse a model the machine plainly cannot hold, before the load starts.

    Both devices are asked about their own memory: system RAM for the CPU path, and the
    card for the GPU one, because a 12 GB card that someone else has filled is what
    killed the 2026-12-17 movie — the weights never reached the card, and the only
    advice that came out was about the length of a part.

    Better a job that says no in one line than a container the OOM killer stops halfway
    through: a killed worker drops the websocket the page is watching and every running
    job with it (2026-12-17, on a full-length movie)."""
    need, free = stt_ram(model_size), mem_available_gb()
    if same_device(device, "cuda"):
        vram = vram_free_gb()
        if need and vram is not None and vram < need:
            raise OutOfMemory(out_of_memory(model_size, device)
                              + " — asked before the weights were loaded, so nothing "
                                "was spent: free the card (the translator, or the "
                                "transcription before this one) and try again")
        return
    if free is None or need == 0 or free >= need:
        return
    raise OutOfMemory(out_of_memory(model_size, "cpu")
                      + " — asked before the model was loaded, so nothing was spent")


def load_cohere(model_size: str, device: str | None = None):
    """Return (model, processor, device, dtype_note). CPU by default: the nano runs
    87s of audio in under 30s on 8 cores, and the GPU is worth its RAM elsewhere."""
    if not cohere_ready():
        raise RuntimeError(
            f"the {model_size} STT model is not in transformers {transformers_version()}: "
            "cohere_asr_v2 arrived in the 5.27 release, so update it "
            "(pip install 'transformers>=5.27,<6'), and in the image rebuild with "
            "--no-cache: the requirements pin is what installs it, and the image never "
            "builds transformers from source"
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

    dev = detect_device()
    device = device or dev
    key = (model_size, device)
    if key in _COHERE_CACHE:
        # third value is the device the weights are actually on, not the one asked for
        model, processor, used = _COHERE_CACHE[key]
        return model, processor, used, "cached"
    if _COHERE_CACHE:
        # another size is resident: two STT models on a 12 GB card is one too many, and
        # the one that is not being asked for has nowhere to go but down
        release()

    repo = cohere_id(model_size)
    preflight(model_size, device)
    # same_device, not ==: `cuda:0` is a request for the GPU too
    dtype = torch.bfloat16 if same_device(device, "cuda") else torch.float32

    def load(dtype, device):
        """`from_pretrained` reads `dtype` but not the device: the weights land on CPU
        and the first layer answers

            Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type)
            should be the same

        so the model moves after loading, before anything is run."""
        model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, dtype=dtype)
        model.to(device)
        return model.eval()

    try:
        model = load(dtype, device)
        processor = AutoProcessor.from_pretrained(repo)
    except MemoryError as e:
        raise OutOfMemory(out_of_memory(model_size, device, True)) from e
    except Exception as e:
        if is_out_of_memory(e):
            # the card, not the recording: the weights never arrived, so a part that was
            # too long would be the wrong thing to blame. torch's own line is kept, as it
            # is the one that names how much VRAM was left
            raise OutOfMemory(f"{out_of_memory(model_size, device)} — torch: {e}") from e
        if not same_device(device, "cuda"):
            raise RuntimeError(f"could not load {repo}: {e} — {MODEL_DOWNLOAD_HINT}") from e
        device, dtype = "cpu", torch.float32
        note = str(e)
        model = load(dtype, device)
        processor = AutoProcessor.from_pretrained(repo)
    else:
        note = ""

    # where the weights really are: an image that forgot `.to(device)` fails as a
    # torch bug instead. `same_device`, because `cuda:0` names the same GPU as `cuda`.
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

    # a character no chunk matched sits in the gap between its timed neighbours, and
    # used to inherit the previous word's window whole: two cues shared seconds. A run
    # of them gets the gap spread across it instead.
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
    cue is too long to read. An engine that hands back whole sentences does not."""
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
                      device: str | None = None, progress=None) -> Transcript:
    model, processor, device, note = load_cohere(model_size, device)
    import torch

    lang = None if language in (None, "auto") else language
    # what the weights actually are, not what was asked for: the inputs must match it,
    # and they are not when an image fell back to CPU fp32
    dtype = next(model.parameters()).dtype
    inputs = processor.apply_transcription_request(str(audio), language=lang)
    inputs = moved_to_dtype(inputs.to(device), dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, return_alignment_logits=True)
    texts = processor.decode(out.sequences, skip_special_tokens=True)
    # one text per chunk of audio, one alignment per audio (absolute times): the
    # logits stay frames x vocab, ~1 GB for a long chunk, and torchaudio's
    # forced_align has a CUDA kernel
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
               device: str | None = None, progress=None, cancel=None) -> Transcript:
    """Run STT on a wav file, one sitting at a time when it is short enough.

    `language`: ISO code or 'auto'; the transcript is always verbatim in the audio's
    own language, so a job that wants another one puts the cues through the Translator.

    A long recording is cut at a silence and gone through part by part, then joined
    back together: `transcribe_in_parts`.

    `cancel` asks the job to stop between two parts: a part in `generate()` is not
    interruptible, which is how the parts came to be the size they are.
    """
    model = stt_model(model_size)      # a whisper name is an error that says what to use

    def engine(part: Path, part_progress=None) -> Transcript:
        return transcribe_cohere(part, model, language, device, part_progress)
    engine.model_size, engine.device = model, device or detect_device()

    if CHUNK_MINS > 0:
        total = audio_duration(audio)
        block_secs, levels = energy_profile(audio)
        cuts = quiet_cuts(total, levels, block_secs, CHUNK_MINS * 60)
        if cuts:
            return transcribe_in_parts(audio, total, cuts, engine, progress, cancel)
    return engine(audio, progress)


def transcribe_in_parts(audio: Path, total: float, cuts: list[float], engine,
                        progress=None, cancel=None) -> Transcript:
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
        if cancel:
            # the one place a running transcription can be stopped: nothing of this part
            # is started, and what was done before it is what gets thrown away
            cancel.check(f"before part {n + 1} of {len(bounds) - 1}")
        # say so before the part starts, not only when it is over: a 30 minute part of
        # a 2 h movie is minutes of silence at 0%, which is how a full-length job looked
        # stuck (2026-12-17)
        if progress:
            progress(start, total)
        parts.extend(run_part(audio, n, start, end, engine, progress, total,
                              cancel=cancel))
        if progress:
            progress(end, total)
    return merge_parts(parts)


MAX_PART_HALVES = 3


def run_part(audio: Path, n: int, start: float, end: float, engine, progress,
             total: float, depth: int = 0, cancel=None) -> list[tuple[float, Transcript]]:
    """One part, cut in half and retried if the device could not hold it.

    The length of a part is what its activations are made of, so an out-of-memory is
    not the end of a run: the part is cut in half where it stands and each half is
    tried again, which is what a 2 h recording on a 12 GB card needs (2026-12-17). The
    silence cuts chosen up front are a guess at the length; the machine is the one that
    says when the guess was wrong.
    """
    part = part_path(audio, n)
    slice_audio(audio, start, end, part, cancel=cancel)
    try:
        def at(done: float, _total: float, start=start) -> None:
            if progress:
                progress(start + done, total)
        return [(start, engine(part, at))]
    except Exception as e:
        if isinstance(e, OutOfMemory) and e.part_secs is None:
            # a refusal that already explains itself — the weights did not fit, or the
            # card was full before the load — is the wrong model for the card, not a
            # part that was too long: cutting it in half would only delay the answer
            raise
        if not is_out_of_memory(e):
            raise
        if depth >= MAX_PART_HALVES or end - start < 60:
            if isinstance(e, OutOfMemory):
                raise
            raise OutOfMemory(out_of_memory(model_of(engine), device_of(engine), True,
                                            end - start), end - start) from e
        mid = (start + end) / 2
        return (run_part(audio, n, start, mid, engine, progress, total, depth + 1, cancel)
                + run_part(audio, n, mid, end, engine, progress, total, depth + 1, cancel))
    finally:
        part.unlink(missing_ok=True)


def model_of(engine) -> str:
    """The model name to blame in an error message, when the engine is a closure."""
    return getattr(engine, "model_size", DEFAULT_MODEL)


def device_of(engine) -> str:
    """Where the part was being run, for the same reason."""
    return getattr(engine, "device", "cpu")


def merge_parts(parts: list[tuple[float, Transcript]]) -> Transcript:
    """One Transcript out of the parts: the cues move back to where their part sits in
    the recording, and the language is whatever most of the parts agreed it was."""
    from collections import Counter

    segments: list[Segment] = []
    for offset, part in parts:
        for s in part.segments:
            segments.append(Segment(round(s.start + offset, 3), round(s.end + offset, 3), s.text))
    languages = [p.language for _, p in parts if p.language not in ("", "auto", None)]
    language = Counter(languages).most_common(1)[0][0] if languages else parts[0][1].language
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
