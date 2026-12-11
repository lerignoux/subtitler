import subprocess
from pathlib import Path

import pytest

import subtitler.pipeline as pipeline
from subtitler.config import MT_MODEL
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
    calls = {"transcribe": {}, "translate": None}

    def fake_transcribe(audio, model_size="cohere-transcribe-2.0", language="auto",
                        progress=None, **kwargs):
        calls["transcribe"] = {"language": language,
                               "model": model_size, "audio": Path(audio).name}
        tr = _transcript()
        if progress:
            for seg in tr.segments:
                progress(seg.end, tr.duration)
        return tr

    def fake_translate(segments, src, tgt):
        calls["translate"] = (src, tgt)
        return [Segment(s.start, s.end, s.text.upper()) for s in segments]

    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(pipeline.tr_mod, "translate", fake_translate)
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


def test_run_same_language_skips_translation(sample_video, tmp_path, stubs):
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="fr")
    assert stubs["translate"] is None


def test_stt_weights_are_freed_for_the_translator(sample_video, tmp_path, stubs, monkeypatch):
    """A 2B transcriber and a 4B translator do not share a 12GB card, so the stages take turns."""
    freed = []
    monkeypatch.setattr(pipeline, "release_stt", lambda: freed.append(True))
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="zh")
    assert freed == [True]


def test_stt_weights_stay_loaded_when_nothing_translates(sample_video, tmp_path, stubs, monkeypatch):
    freed = []
    monkeypatch.setattr(pipeline, "release_stt", lambda: freed.append(True))
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="fr")
    assert freed == []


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
    monkeypatch.setattr(pipeline.burn_mod, "burn", lambda video, srt, out, style=None: out)
    seen = []
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", burn_in=True, stage=seen.append)
    assert "burning subtitles" in seen


def test_run_burns_when_asked(sample_video, tmp_path, stubs, monkeypatch):
    monkeypatch.setattr(pipeline.burn_mod, "burn",
                        lambda video, srt, out, style=None: out)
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


def test_the_job_log_names_the_translator_it_used(sample_video, tmp_path, stubs):
    """A bad translation and a stale image look the same in the output; the job log
    is what tells them apart."""
    seen = []
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="zh",
                 stage=seen.append)
    assert [m for m in seen if m.startswith("translating") and MT_MODEL in m] == [
        f"translating fr -> zh with {MT_MODEL}"]


def test_a_job_that_asks_for_nothing_uses_the_default_translator(sample_video, tmp_path, stubs):
    """--mt-model must not leak into the next job."""
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="zh",
                 translate_model="Qwen/Qwen3-1.7B")
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="zh")
    assert pipeline.tr_mod.model_id() == MT_MODEL


def test_a_served_translator_translates_english_itself(sample_video, tmp_path, stubs, monkeypatch):
    """Whisper's `translate` task only ever emits English and is an ASR shortcut,
    not machine translation. With a real translation model on tap — Hy-MT3 — every
    target goes through it, English included, and the verbatim transcript stays
    re-usable."""
    monkeypatch.setattr(pipeline.tr_mod, "_SERVER", "http://hy-mt3:8080")
    res = pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="en")

    assert stubs["transcribe"]["model"] == "cohere-transcribe-2.0-nano"
    assert stubs["translate"] == ("fr", "en")
    assert res.subtitle_language == "en"


def test_a_served_translator_does_not_free_the_stt_weights(sample_video, tmp_path, stubs, monkeypatch):
    """Nothing needs the GPU back: the translator answers in another process."""
    freed = []
    monkeypatch.setattr(pipeline.tr_mod, "_SERVER", "http://hy-mt3:8080")
    monkeypatch.setattr(pipeline, "release_stt", lambda: freed.append(True))
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="zh")

    assert freed == []


def test_the_job_log_names_a_served_translator(sample_video, tmp_path, stubs, monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline.tr_mod, "_SERVER", "http://hy-mt3:8080")
    monkeypatch.setattr(pipeline.tr_mod, "_SERVER_NAME", "Hy-MT3-30B-A3B-IQ2.gguf")
    pipeline.run(sample_video, out_dir=tmp_path, model="cohere-transcribe-2.0-nano", sub_lang="zh",
                 stage=seen.append)

    assert f"translating fr -> zh with Hy-MT3-30B-A3B-IQ2.gguf" in seen
