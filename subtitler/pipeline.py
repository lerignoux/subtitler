"""End-to-end pipeline shared by the CLI and the API."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from . import burn as burn_mod
from . import corrections as corr_mod
from . import subtitles as sub_mod
from . import translate as tr_mod
from .cancel import Cancelled, Asked
from .config import DEFAULT_MODEL
from .media import extract_audio, mux_subtitles, probe, subtitle_output_ext
from .transcribe import Transcript, model_is_cached, release as release_stt, transcribe


@dataclass
class Result:
    source: Path
    out_dir: Path
    language: str
    language_probability: float
    subtitle_language: str
    duration: float
    model: str
    device: str
    files: dict[str, Path] = field(default_factory=dict)
    burned: Path | None = None
    muxed: Path | None = None
    elapsed: float = 0.0
    #: what the Corrections pass touched: {"rules": n, "changed": n, "dropped": n}
    corrections: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "source": str(self.source),
            "language": self.language,
            "language_probability": self.language_probability,
            "subtitle_language": self.subtitle_language,
            "duration": self.duration,
            "model": self.model,
            "device": self.device,
            "elapsed": round(self.elapsed, 2),
            "files": {k: str(v) for k, v in self.files.items()},
            "burned": str(self.burned) if self.burned else None,
            "muxed": str(self.muxed) if self.muxed else None,
            "corrections": self.corrections,
        }


def run(source: Path, out_dir: Path | None = None, model: str = DEFAULT_MODEL,
        audio_lang: str = "auto", sub_lang: str | None = None,
        formats: list[str] | None = None, burn_in: bool = False, mux: bool = False,
        device: str | None = None, keep_audio: bool = False,
        backend_url: str | None = None, translate_context: int | None = None,
        translate_glossary: str | None = None, translate_model: str | None = None,
        corrections: list | None = None,
        progress=None, stage=None, phase=None, cancel: Asked | None = None) -> Result:
    """source -> wav -> transcribe -> (optional translate) -> srt/vtt/json -> (optional burn).

    sub_lang: None = same language as the audio. Any other target is the Translator's
    doing (BACKEND_URL, or --backend-url for one run): the transcriber only ever says
    what it heard, in the audio's own language.

    `cancel` asks the job to stop: `Cancelled` is raised at the next checkpoint and the
    memory the job took is handed back on the way out, which is the part that matters
    on a card both the transcriber and the translator want.

    `progress(done, total)` counts within the phase `phase(name)` last named: seconds of
    audio for "stt", characters of source for "translate". The bar of a job is the sum
    of its phases, and a phase that reports nothing still gets its slice: a translation
    that outlasts the transcription it follows used to park a bar at 99% (the
    transcription's own ceiling) while the generator ran for an hour (2026-12-17).

    `corrections` are the parsed Rules that rewrite the transcript before anything else
    is done with it. Before the translation, because a cue the recogniser hedged or
    misheard is the translator's problem too, and it costs nothing to fix it once rather
    than in three languages.
    """
    t0 = time.time()
    stage = stage or (lambda msg: None)
    phase = phase or (lambda name: None)
    source = Path(source).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)

    # always configure: a job that does not ask for a translator must not inherit
    # the one the job before it chose
    tr_mod.configure(translate_context, backend_url, translate_glossary,
                     model=translate_model)

    out_dir = Path(out_dir or source.parent).resolve()
    formats = formats or ["srt"]
    info = probe(source)
    if not info["has_video"] and source.suffix.lower() not in (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".m4b"):
        # still fine, ffmpeg will try
        pass

    wav = out_dir / f".{source.stem}.audio.wav"
    if cancel:
        cancel.check("before reading the file")
    stage("extracting audio")
    phase("extract")
    extract_audio(source, wav, cancel=cancel)

    stage(f"loading {model} + transcribing"
          if model_is_cached(model) else
          f"downloading {model} weights, first run only")
    phase("stt")
    try:
        tr: Transcript = transcribe(
            wav, model_size=model, language=audio_lang, device=device, progress=progress,
            cancel=cancel,
        )
    except Cancelled:
        # a cancelled job that stops between two parts of a long recording leaves the
        # weights on the card, and the next job's weights OOM before they load: the 9 GB
        # goes back before anything else is said about why the job stopped
        release_stt()
        raise
    # the card is handed back the moment the transcript is in, translated or not: the
    # translator wants the same 12 GB (9 GB of STT weights plus a 30B translation does
    # not fit on any card here), and a job that transcribes without translating used to
    # keep those 9 GB until the container restarted — which is how the next job's
    # weights found a full card and OOMed before loading (2026-12-17)
    release_stt()

    detected = tr.language
    target = sub_lang or detected

    # the transcript first, the translator second: "uh," and the em dash are the
    # recogniser's, and the name it mishears is what a whole subtitle track inherits
    if corrections is None:
        corrections = corr_mod.default_rules()
    fixed, seen = corr_mod.apply(tr.segments, corrections)
    tr.segments = fixed
    corrections_seen = {"rules": len(corrections), **seen}
    if seen["changed"] or seen["dropped"]:
        stage(f"corrected {seen['changed']} cues"
              + (f", dropped {seen['dropped']} that were only a hesitation"
                 if seen["dropped"] else ""))

    segments = tr.segments

    def translate(detected: str, target: str) -> list:
        stage(f"translating {detected} -> {target} with {tr_mod.model_id()}")
        phase("translate")
        try:
            return tr_mod.translate(segments, detected, target, cancel=cancel,
                                    progress=progress)
        finally:
            # the translation is over: the translator may keep its weights no longer
            # than the transcription did
            tr_mod.unload()

    if target != detected:
        segments = translate(detected, target)

    tr.segments = segments
    if cancel:
        cancel.check("before writing the files")
    suffix = f".{target}" if target != detected else ""
    stage("writing " + ", ".join(formats))
    phase("write")
    files = sub_mod.write(tr, out_dir, source.stem, formats, suffix=suffix)

    burned = None
    if burn_in:
        if not info["has_video"]:
            raise RuntimeError("burn-in needs a video input")
        srt = files.get("srt") or sub_mod.write(tr, out_dir, source.stem, ["srt"], suffix=suffix)["srt"]
        stage("burning subtitles")
        phase("video")
        burned = burn_mod.burn(source, srt, out_dir / f"{source.stem}.subbed.mkv",
                               style=burn_mod.style_for(target), cancel=cancel)

    muxed = None
    if mux:
        if not info["has_video"]:
            raise RuntimeError("muxing needs a video input")
        srt = files.get("srt") or sub_mod.write(tr, out_dir, source.stem, ["srt"], suffix=suffix)["srt"]
        stage("muxing subtitles")
        phase("video")
        muxed = mux_subtitles(source, srt,
                              out_dir / f"{source.stem}.subbed{subtitle_output_ext(source)}",
                              cancel=cancel)

    if not keep_audio and wav.exists():
        wav.unlink()

    return Result(
        source=source, out_dir=out_dir, language=detected,
        language_probability=tr.language_probability, subtitle_language=target,
        duration=tr.duration, model=tr.model, device=tr.device, files=files,
        burned=burned, muxed=muxed, elapsed=time.time() - t0,
        corrections=corrections_seen,
    )
