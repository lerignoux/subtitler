import subprocess
from pathlib import Path

import pytest

import subtitler.media as media
from subtitler.media import (check_ffmpeg, check_tools, extract_audio, extract_compressed,
                             mux_subtitles, output_path_for, probe, subtitle_output_ext)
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


def test_subtitle_output_ext_keeps_mp4_and_rewrites_the_rest():
    assert subtitle_output_ext(Path("movie.mp4")) == ".mp4"
    assert subtitle_output_ext(Path("movie.MOV")) == ".mov"
    assert subtitle_output_ext(Path("movie.mkv")) == ".mkv"
    assert subtitle_output_ext(Path("movie.avi")) == ".mkv"


def test_extract_compressed_is_mono_opus_and_much_smaller_than_wav(sample_video, tmp_path):
    wav = extract_audio(sample_video, tmp_path / "a.wav")
    opus = extract_compressed(sample_video, tmp_path / "a.opus")

    stream = probe(opus)["raw"]["streams"][0]
    assert (stream["codec_name"], stream["channels"]) == ("opus", 1)
    assert opus.stat().st_size * 3 < wav.stat().st_size


def test_extract_compressed_rejects_a_file_without_audio(tmp_path):
    silent = tmp_path / "no-audio.mkv"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "color=c=black:s=64x64:d=1", "-an", silent], check=True)
    with pytest.raises(RuntimeError, match="audio extraction failed"):
        extract_compressed(silent, tmp_path / "out.opus")


def test_mux_subtitles_adds_a_track_without_re_encoding(sample_video, tmp_path):
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:01,500\nBonjour\n", encoding="utf-8")
    out = mux_subtitles(sample_video, srt, tmp_path / f"out{subtitle_output_ext(sample_video)}")

    types = [s["codec_type"] for s in probe(out)["raw"]["streams"]]
    assert types.count("subtitle") == 1
    assert types.count("video") == 1
    assert out.stat().st_size < sample_video.stat().st_size + 10_000


def test_a_cancelled_job_kills_the_ffmpeg_it_started(tmp_path):
    """The one part of a job that can be stopped outright: a burn re-encodes for an hour
    after the page stopped caring, and holds the CPU and the output file the whole time.
    `subprocess.run` has no opinion about being stopped, so the long calls are polled."""
    from subtitler.cancel import Asked, Cancelled

    asked = Asked()
    asked.ask()
    out = tmp_path / "out.wav"
    with pytest.raises(Cancelled) as exc:
        media._run([media.FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=120", str(out)], cancel=asked)
    assert out.name in str(exc.value)
    assert not out.exists(), "the child was left writing into its output"


def test_a_child_that_is_not_being_cancelled_finishes(tmp_path):
    """No `cancel=` means the ordinary `subprocess.run`: ffprobe's JSON goes down a pipe,
    and a pipe nobody reads deadlocks the child."""
    p = media._run([media.FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=0.2", str(tmp_path / "ok.wav")])
    assert p.returncode == 0
    assert (tmp_path / "ok.wav").exists()
