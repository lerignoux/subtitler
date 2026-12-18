import subprocess
from pathlib import Path

import pytest

import subtitler.corrections as corr_mod
import subtitler.pipeline as pipeline
from subtitler.transcribe import Segment, Transcript, model_is_cached
from subtitler.media import extract_audio, probe
from tests.conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


def _transcript(language="fr"):
    return Transcript(
        language=language, language_probability=0.95, duration=2.0,
        segments=[Segment(0.5, 1.5, "Bonjour le monde")],
        model="cohere-transcribe-2.0-nano", device="cpu",
    )


@pytest.fixture
def stubs(monkeypatch):
    """Replace STT + translation; ffmpeg and file writing stay real."""
    calls = {"transcribe": {}, "translate": None, "_monkeypatch": monkeypatch}

    def fake_transcribe(audio, model_size="cohere-transcribe-2.0", language="auto",
                        progress=None, **kwargs):
        calls["transcribe"] = {"language": language,
                               "model": model_size, "audio": Path(audio).name}
        tr = _transcript()
        if progress:
            for seg in tr.segments:
                progress(seg.end, tr.duration)
        return tr

    def fake_translate(segments, src, tgt, cancel=None, progress=None):
        calls["translate"] = (src, tgt)
        return [Segment(s.start, s.end, s.text.upper()) for s in segments]

    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(pipeline.tr_mod, "translate", fake_translate)
    monkeypatch.setattr(pipeline, "release_stt", lambda: calls.setdefault("release", []))
    monkeypatch.setattr(pipeline.tr_mod, "unload", lambda: calls.setdefault("unload", []))
    return calls


def test_run_writes_requested_formats(sample_video, tmp_path, stubs):
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                       formats=["srt", "vtt", "json"])
    assert {f.name for f in res.files.values()} == {"sample.srt", "sample.vtt", "sample.json"}
    assert "Bonjour le monde" in res.files["srt"].read_text(encoding="utf-8")
    assert res.language == "fr"
    assert res.subtitle_language == "fr"
    assert res.burned is None


def test_run_extracts_audio_then_cleans_it_up(sample_video, tmp_path, stubs):
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano")
    wav = tmp_path / f".{sample_video.stem}.audio.wav"
    assert not wav.exists()
    assert stubs["transcribe"]["audio"] == wav.name


def test_run_keep_audio_leaves_the_wav(sample_video, tmp_path, stubs):
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", keep_audio=True)
    assert (tmp_path / f".{sample_video.stem}.audio.wav").exists()


def test_run_translates_to_a_different_subtitle_language(sample_video, tmp_path, stubs):
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                       sub_lang="zh", formats=["srt"])
    assert stubs["translate"] == ("fr", "zh")
    assert res.subtitle_language == "zh"
    assert res.files["srt"].name == "sample.zh.srt"


def test_an_english_target_goes_to_the_translator_like_any_other(sample_video, tmp_path, stubs):
    """Whisper used to answer English with its own `translate` task, an ASR shortcut
    rather than a translation. The engine only ever writes down what it heard, in the
    audio's own language, so every other target is the Translator's doing."""
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                       sub_lang="en", formats=["srt"])
    assert stubs["translate"] == ("fr", "en")
    assert res.subtitle_language == "en"


def test_the_transcript_is_corrected_before_anything_else_sees_it(sample_video, tmp_path,
                                                                  stubs, monkeypatch):
    """A cue the recogniser hedged or misheard is the translator's problem too, and the
    subtitle files inherit it: the one pass that fixes it runs before both."""
    seen = {}

    def capture(segments, src, tgt, cancel=None, progress=None):
        seen["text"] = [s.text for s in segments]
        return [Segment(s.start, s.end, s.text.upper()) for s in segments]

    monkeypatch.setattr(pipeline.tr_mod, "translate", capture)
    rules = corr_mod.parse('[{"find": "monde", "replace": "MONDE"}]')
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                       sub_lang="zh", corrections=rules)
    assert "Bonjour le MONDE" in seen["text"]
    assert res.corrections["changed"] == 1


def test_the_rules_a_job_says_nothing_about_are_the_ones_the_image_ships(sample_video,
                                                                        tmp_path, stubs):
    """The default lives in the image, not in the browser: a curl with no opinion about
    corrections still gets the hesitations removed."""
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano")
    assert res.corrections["rules"] == len(corr_mod.default_rules())


def test_a_job_may_ask_for_no_rules_at_all(sample_video, tmp_path, stubs):
    """The shipped file is a default, not a law: `[]` means the transcript is left as it
    was heard."""
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                       corrections=[])
    assert res.corrections == {"rules": 0, "changed": 0, "dropped": 0}


def test_run_same_language_skips_translation(sample_video, tmp_path, stubs):
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="fr")
    assert stubs["translate"] is None


def test_the_translator_and_the_transcriber_never_hold_the_machine_at_once(
        sample_video, tmp_path, stubs):
    """The box has room for one of them: 9 GB of STT weights and 19.5 GB of translator
    do not coexist (2026-12-17: the transcription died loading cohere with the
    translator already resident). So the transcriber steps out before the translation
    starts, and the translator is told to put its model down when it is over."""
    order = []
    monkeypatch = stubs.pop("_monkeypatch")
    monkeypatch.setattr(pipeline, "release_stt", lambda: order.append("release"))
    monkeypatch.setattr(pipeline.tr_mod, "unload", lambda: order.append("unload"))
    monkeypatch.setattr(pipeline.tr_mod, "translate",
                        lambda *a, **kw: order.append("translate") or [])
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="zh")
    assert order == ["release", "translate", "unload"], order


def test_the_card_is_handed_back_when_the_transcript_is_in(
        sample_video, tmp_path, stubs):
    """Even a same-language run: 9 GB of STT weights on a 12 GB card is 9 GB the
    translator cannot have, and the next job's weights OOM before they load if the card
    is never handed back (2026-12-17). Paying the reload again is the cheaper half."""
    order = []
    stubs.pop("_monkeypatch").setattr(pipeline, "release_stt", lambda: order.append("release"))
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="fr")
    assert order == ["release"]


def test_a_cancelled_run_hands_the_weights_back(sample_video, tmp_path, stubs, monkeypatch):
    """The page has a Cancel next to the progress bar, and a job stopped between two
    parts of a recording still holds its 9 GB on a 12 GB card: the next job's weights
    would OOM loading them (2026-12-17). So the stop cleans up before it reports."""
    from subtitler.cancel import Asked, Cancelled

    def stopped(audio, **kwargs):
        raise Cancelled("cancelled before part 3 of 8")

    monkeypatch.setattr(pipeline, "transcribe", stopped)
    with pytest.raises(Cancelled):
        pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                     cancel=Asked())
    assert "release" in stubs, "the transcriber was not freed"


def test_a_job_asked_to_stop_earlier_does_not_read_the_file(sample_video, tmp_path, stubs):
    """The earliest checkpoint there is: a job that was already cancelled never extracts
    audio, never loads weights, and never writes a thing."""
    from subtitler.cancel import Asked, Cancelled

    asked = Asked()
    asked.ask()
    with pytest.raises(Cancelled):
        pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                     cancel=asked)
    assert stubs["transcribe"] == {}, "the run got further than it was asked to"
    assert list(tmp_path.glob("*.srt")) == []


def test_a_translation_reports_how_much_of_it_generated(sample_video, tmp_path, stubs,
                                                        monkeypatch):
    """The transcription says what it did in seconds; the translation has no seconds, so
    it reports the source it has generated. Without that the bar sits at the end of the
    transcription while a 2 h movie's cues go through the generator one at a time."""
    seen = []

    def counted(segments, src, tgt, cancel=None, progress=None):
        assert progress, "the translation cannot report without someone to report to"
        progress(6, 12)
        progress(12, 12)
        return [Segment(s.start, s.end, s.text.upper()) for s in segments]

    monkeypatch.setattr(pipeline.tr_mod, "translate", counted)
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                 sub_lang="zh", progress=lambda done, total: seen.append((done, total)))
    assert seen[-2:] == [(6, 12), (12, 12)]


def test_the_phases_a_bar_is_made_of(sample_video, tmp_path, stubs, monkeypatch):
    """The pipeline names the phase its progress numbers belong to: seconds of audio for
    the transcription, characters for the translation, and the page can only tell those
    apart if it is told which is which."""
    seen = []

    def counted(segments, src, tgt, cancel=None, progress=None):
        progress(12, 12)
        return [Segment(s.start, s.end, s.text.upper()) for s in segments]

    monkeypatch.setattr(pipeline.tr_mod, "translate", counted)
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                 sub_lang="zh", phase=seen.append, progress=lambda d, t: seen.append((d, t)))
    assert seen == ["extract", "stt", (1.5, 2.0), "translate", (12, 12), "write"]


def test_run_reports_progress(sample_video, tmp_path, stubs):
    seen = []
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano",
                 progress=lambda done, total: seen.append((done, total)))
    assert seen == [(1.5, 2.0)]


def test_run_reports_stages(sample_video, tmp_path, stubs):
    seen = []
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", stage=seen.append)
    assert seen[0] == "extracting audio"
    assert "cohere-transcribe-2.0-nano" in seen[1]
    assert seen[-1] == "writing srt"


def test_run_reports_burn_stage(sample_video, tmp_path, stubs, monkeypatch):
    monkeypatch.setattr(pipeline.burn_mod, "burn",
                        lambda video, srt, out, style=None, cancel=None: out)
    seen = []
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", burn_in=True, stage=seen.append)
    assert "burning subtitles" in seen


def test_run_burns_when_asked(sample_video, tmp_path, stubs, monkeypatch):
    monkeypatch.setattr(pipeline.burn_mod, "burn",
                        lambda video, srt, out, style=None, cancel=None: out)
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", burn_in=True)
    assert res.burned == tmp_path / "sample.subbed.mkv"


def test_run_burn_needs_video_input(sample_video, tmp_path, stubs, monkeypatch):
    wav = extract_audio(sample_video, tmp_path / "voice.wav")
    out_dir = tmp_path / "out"
    monkeypatch.setattr(pipeline.burn_mod, "burn", lambda *a, **kw: a[2])
    with pytest.raises(RuntimeError, match="burn-in needs a video input"):
        pipeline.run(wav, out_dir=out_dir, model="cohere-transcribe-2.0-nano", burn_in=True)


def test_run_muxes_when_asked(sample_video, tmp_path, stubs):
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", mux=True)
    assert res.muxed == tmp_path / "sample.subbed.mp4"
    types = [s["codec_type"] for s in probe(res.muxed)["raw"]["streams"]]
    assert types.count("subtitle") == 1
    assert res.as_dict()["muxed"].endswith("sample.subbed.mp4")


def test_run_mux_needs_video_input(sample_video, tmp_path, stubs):
    wav = extract_audio(sample_video, tmp_path / "voice.wav")
    with pytest.raises(RuntimeError, match="muxing needs a video input"):
        pipeline.run(wav, out_dir=tmp_path / "out", model="cohere-transcribe-2.0-nano", mux=True)


def test_run_missing_input_raises(tmp_path, stubs):
    with pytest.raises(FileNotFoundError):
        pipeline.run(tmp_path / "absent.mkv", out_dir=tmp_path)


def test_result_as_dict_is_json_friendly(sample_video, tmp_path, stubs):
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano")
    data = res.as_dict()
    assert data["model"] == "cohere-transcribe-2.0-nano"
    assert data["burned"] is None
    assert all(isinstance(v, str) for v in data["files"].values())
    assert data["elapsed"] >= 0


def test_model_is_cached_is_false_for_a_model_that_is_not_local():
    assert model_is_cached("definitely-not-a-model") is False


@pytest.fixture
def opus_upload(sample_video, tmp_path):
    """What the browser sends when it extracts the audio locally."""
    out = tmp_path / "voice.opus"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(sample_video),
                    "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "48k", str(out)],
                   check=True)
    return out


def test_run_accepts_the_compressed_audio_upload(opus_upload, tmp_path, stubs):
    res = pipeline.run(opus_upload, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", keep_audio=True)
    wav = tmp_path / ".voice.audio.wav"
    info = probe(wav)
    assert info["has_video"] is False
    assert info["raw"]["streams"][0]["sample_rate"] == "16000"
    assert res.files["srt"].exists()






def test_a_served_translator_translates_english_itself(sample_video, tmp_path, stubs, monkeypatch):
    """Whisper's `translate` task only ever emits English and is an ASR shortcut,
    not machine translation. With a real translation model on tap — Hy-MT3 — every
    target goes through it, English included, and the verbatim transcript stays
    re-usable."""
    monkeypatch.setattr(pipeline.tr_mod, "_BACKEND", "http://llama:8080")
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="en")

    assert stubs["transcribe"]["model"] == "cohere-transcribe-2.0-nano"
    assert stubs["translate"] == ("fr", "en")
    assert res.subtitle_language == "en"




def test_the_job_log_names_a_served_translator(sample_video, tmp_path, stubs, monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline.tr_mod, "_BACKEND", "http://llama:8080")
    monkeypatch.setattr(pipeline.tr_mod, "_BACKEND_NAME", "Hy-MT3-30B-A3B-IQ2.gguf")
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="zh",
                 stage=seen.append)

    assert "translating fr -> zh with Hy-MT3-30B-A3B-IQ2.gguf" in seen
