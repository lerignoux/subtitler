"""End-to-end pipeline shared by the CLI and the API."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from . import burn as burn_mod
from . import subtitles as sub_mod
from . import translate as tr_mod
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
        }


def run(source: Path, out_dir: Path | None = None, model: str = DEFAULT_MODEL,
        audio_lang: str = "auto", sub_lang: str | None = None,
        formats: list[str] | None = None, burn_in: bool = False, mux: bool = False,
        device: str | None = None, keep_audio: bool = False,
        translate_model: str | None = None, translate_context: int | None = None,
        translate_server: str | None = None, translate_glossary: str | None = None,
        progress=None, stage=None) -> Result:
    """source -> wav -> transcribe -> (optional translate) -> srt/vtt/json -> (optional burn).

    sub_lang: None = same language as the audio. Any other target is the Translator's
    doing (in-process --mt-model, or served with --mt-server / MT_SERVER): the
    transcriber only ever says what it heard, in the audio's own language.
    """
    t0 = time.time()
    stage = stage or (lambda msg: None)
    source = Path(source).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)

    # always configure: a job that does not ask for a translator must not inherit
    # the one the job before it chose
    tr_mod.configure(translate_model, translate_context, translate_server,
                     translate_glossary)
    served = tr_mod.is_served()

    out_dir = Path(out_dir or source.parent).resolve()
    formats = formats or ["srt"]
    info = probe(source)
    if not info["has_video"] and source.suffix.lower() not in (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".m4b"):
        # still fine, ffmpeg will try
        pass

    wav = out_dir / f".{source.stem}.audio.wav"
    stage("extracting audio")
    extract_audio(source, wav)

    stage(f"loading {model} + transcribing"
          if model_is_cached(model) else
          f"downloading {model} weights, first run only")
    tr: Transcript = transcribe(
        wav, model_size=model, language=audio_lang, device=device, progress=progress,
    )

    detected = tr.language
    target = sub_lang or detected
    segments = tr.segments

    def translate(detected: str, target: str) -> list:
        # the in-process translator needs the GPU for itself (a 4B chat model and a
        # 2B transcriber do not fit a 12GB card together); a served one does not
        # touch it, so the transcriber stays loaded
        if not served:
            release_stt()
        stage(f"translating {detected} -> {target} with {tr_mod.model_id()}")
        return tr_mod.translate(segments, detected, target)

    if target != detected:
        segments = translate(detected, target)

    tr.segments = segments
    suffix = f".{target}" if target != detected else ""
    stage("writing " + ", ".join(formats))
    files = sub_mod.write(tr, out_dir, source.stem, formats, suffix=suffix)

    burned = None
    if burn_in:
        if not info["has_video"]:
            raise RuntimeError("burn-in needs a video input")
        srt = files.get("srt") or sub_mod.write(tr, out_dir, source.stem, ["srt"], suffix=suffix)["srt"]
        stage("burning subtitles")
        burned = burn_mod.burn(source, srt, out_dir / f"{source.stem}.subbed.mkv",
                               style=burn_mod.style_for(target))

    muxed = None
    if mux:
        if not info["has_video"]:
            raise RuntimeError("muxing needs a video input")
        srt = files.get("srt") or sub_mod.write(tr, out_dir, source.stem, ["srt"], suffix=suffix)["srt"]
        stage("muxing subtitles")
        muxed = mux_subtitles(source, srt,
                              out_dir / f"{source.stem}.subbed{subtitle_output_ext(source)}")

    if not keep_audio and wav.exists():
        wav.unlink()

    return Result(
        source=source, out_dir=out_dir, language=detected,
        language_probability=tr.language_probability, subtitle_language=target,
        duration=tr.duration, model=tr.model, device=tr.device, files=files,
        burned=burned, muxed=muxed, elapsed=time.time() - t0,
    )
