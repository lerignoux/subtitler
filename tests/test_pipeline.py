from pathlib import Path

import pytest

import subtitler.pipeline as pipeline
from subtitler.transcribe import Segment, Transcript, model_is_cached
from subtitler.media import extract_audio
from tests.conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


def _transcript(language="fr"):
    return Transcript(
        language=language, language_probability=0.95, duration=2.0,
        segments=[Segment(0.5, 1.5, "Bonjour le monde")],
        model="small", device="cpu/int8",
    )


@pytest.fixture
def stubs(monkeypatch):
    """Replace STT + translation; ffmpeg and file writing stay real."""
    calls = {"transcribe": {}, "translate": None}

    def fake_transcribe(audio, model_size="small", language="auto",
                        task="transcribe", progress=None, **kwargs):
        calls["transcribe"] = {"language": language, "task": task,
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
    res = pipeline.run(sample_video, out_dir=tmp_path, model="small",
                       formats=["srt", "vtt", "json"])
    assert {f.name for f in res.files.values()} == {"sample.srt", "sample.vtt", "sample.json"}
    assert "Bonjour le monde" in res.files["srt"].read_text(encoding="utf-8")
    assert res.language == "fr"
    assert res.subtitle_language == "fr"
    assert res.burned is None


def test_run_extracts_audio_then_cleans_it_up(sample_video, tmp_path, stubs):
    pipeline.run(sample_video, out_dir=tmp_path, model="small")
    wav = tmp_path / f".{sample_video.stem}.audio.wav"
    assert not wav.exists()
    assert stubs["transcribe"]["audio"] == wav.name


def test_run_keep_audio_leaves_the_wav(sample_video, tmp_path, stubs):
    pipeline.run(sample_video, out_dir=tmp_path, model="small", keep_audio=True)
    assert (tmp_path / f".{sample_video.stem}.audio.wav").exists()


def test_run_translates_to_a_different_subtitle_language(sample_video, tmp_path, stubs):
    res = pipeline.run(sample_video, out_dir=tmp_path, model="small",
                       sub_lang="zh", formats=["srt"])
    assert stubs["translate"] == ("fr", "zh")
    assert res.subtitle_language == "zh"
    assert res.files["srt"].name == "sample.zh.srt"


def test_run_english_target_uses_whisper_translate_not_nllb(sample_video, tmp_path, stubs):
    res = pipeline.run(sample_video, out_dir=tmp_path, model="small",
                       sub_lang="en", formats=["srt"])
    assert stubs["transcribe"]["task"] == "translate"
    assert stubs["translate"] is None
    assert res.subtitle_language == "en"


def test_run_same_language_skips_translation(sample_video, tmp_path, stubs):
    pipeline.run(sample_video, out_dir=tmp_path, model="small", sub_lang="fr")
    assert stubs["translate"] is None


def test_run_reports_progress(sample_video, tmp_path, stubs):
    seen = []
    pipeline.run(sample_video, out_dir=tmp_path, model="small",
                 progress=lambda done, total: seen.append((done, total)))
    assert seen == [(1.5, 2.0)]


def test_run_reports_stages(sample_video, tmp_path, stubs):
    seen = []
    pipeline.run(sample_video, out_dir=tmp_path, model="small", stage=seen.append)
    assert seen[0] == "extracting audio"
    assert "small" in seen[1]
    assert seen[-1] == "writing srt"


def test_run_reports_burn_stage(sample_video, tmp_path, stubs, monkeypatch):
    monkeypatch.setattr(pipeline.burn_mod, "burn", lambda video, srt, out, style=None: out)
    seen = []
    pipeline.run(sample_video, out_dir=tmp_path, model="small", burn_in=True, stage=seen.append)
    assert "burning subtitles" in seen


def test_run_burns_when_asked(sample_video, tmp_path, stubs, monkeypatch):
    monkeypatch.setattr(pipeline.burn_mod, "burn",
                        lambda video, srt, out, style=None: out)
    res = pipeline.run(sample_video, out_dir=tmp_path, model="small", burn_in=True)
    assert res.burned == tmp_path / "sample.subbed.mkv"


def test_run_burn_needs_video_input(sample_video, tmp_path, stubs, monkeypatch):
    wav = extract_audio(sample_video, tmp_path / "voice.wav")
    out_dir = tmp_path / "out"
    monkeypatch.setattr(pipeline.burn_mod, "burn", lambda *a, **kw: a[2])
    with pytest.raises(RuntimeError, match="burn-in needs a video input"):
        pipeline.run(wav, out_dir=out_dir, model="small", burn_in=True)


def test_run_missing_input_raises(tmp_path, stubs):
    with pytest.raises(FileNotFoundError):
        pipeline.run(tmp_path / "absent.mkv", out_dir=tmp_path)


def test_result_as_dict_is_json_friendly(sample_video, tmp_path, stubs):
    res = pipeline.run(sample_video, out_dir=tmp_path, model="small")
    data = res.as_dict()
    assert data["model"] == "small"
    assert data["burned"] is None
    assert all(isinstance(v, str) for v in data["files"].values())
    assert data["elapsed"] >= 0


def test_model_is_cached_is_false_for_a_model_that_is_not_local():
    assert model_is_cached("definitely-not-a-model") is False
