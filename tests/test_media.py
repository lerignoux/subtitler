import pytest

import subtitler.media as media
from subtitler.media import check_ffmpeg, check_tools, extract_audio, output_path_for, probe
from tests.conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


def test_probe_reports_video_and_duration(sample_video):
    info = probe(sample_video)
    assert info["has_video"] is True
    assert info["duration"] == pytest.approx(2.0, abs=0.2)


def test_probe_audio_only_has_no_video(sample_video, tmp_path):
    wav = tmp_path / "voice.wav"
    extract_audio(sample_video, wav)
    assert probe(wav)["has_video"] is False


def test_probe_rejects_non_media(tmp_path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"definitely not a video")
    with pytest.raises(RuntimeError, match="ffprobe failed"):
        probe(bad)


def test_extract_audio_is_16khz_mono_pcm(sample_video, tmp_path):
    wav = extract_audio(sample_video, tmp_path / "audio.wav")
    stream = probe(wav)["raw"]["streams"][0]
    assert stream["codec_name"] == "pcm_s16le"
    assert stream["sample_rate"] == "16000"
    assert stream["channels"] == 1
    assert wav.stat().st_size > 0


def test_extract_audio_fails_on_junk(tmp_path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"definitely not a video")
    with pytest.raises(RuntimeError, match="audio extraction failed"):
        extract_audio(bad, tmp_path / "out.wav")


def test_output_path_for_creates_dir(tmp_path):
    out = output_path_for(tmp_path / "movie.mkv", tmp_path / "nested", ".subbed", ".mkv")
    assert out == tmp_path / "nested" / "movie.subbed.mkv"
    assert out.parent.is_dir()


def test_check_ffmpeg_ok():
    check_ffmpeg()


def test_check_tools_ok():
    ok, message = check_tools()
    assert ok is True
    assert message == ""


def test_check_tools_reports_a_binary_that_cannot_start(monkeypatch):
    """Stands in for `ffprobe: error while loading shared libraries: libquadmath.so.0`."""
    monkeypatch.setattr(media, "FFMPEG", "/usr/bin/false")
    ok, message = check_tools()
    assert ok is False
    assert "/usr/bin/false" in message
