"""subtitler.remote: local ffmpeg + remote STT, tested against a real uvicorn."""

import threading
import time

import pytest
import uvicorn

import subtitler.api as api
from subtitler.media import probe, subtitle_output_ext
from subtitler.pipeline import Result
from subtitler.remote import RemoteError, process
from tests.conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


@pytest.fixture
def server(tmp_path, monkeypatch):
    """The real app on a random port, with the STT step replaced by a stub."""
    monkeypatch.setattr(api, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(api, "JOBS", {})
    uploads = []

    def fake_run(src, out_dir=None, formats=("srt",), **kwargs):
        uploads.append((src.name, src.stat().st_size))
        out_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for fmt in formats:
            path = out_dir / f"{src.stem}.{fmt}"
            if fmt == "srt":
                path.write_text("1\n00:00:00,500 --> 00:00:01,500\nBonjour le monde\n", encoding="utf-8")
            elif fmt == "vtt":
                path.write_text("WEBVTT\n\n00:00:00.500 --> 00:00:01.500\nBonjour le monde\n", encoding="utf-8")
            else:
                path.write_text('{"segments": []}', encoding="utf-8")
            files[fmt] = path
        return Result(source=src, out_dir=out_dir, language="fr", language_probability=0.9,
                      subtitle_language="fr", duration=2.0, model=kwargs.get("model", "cohere-transcribe-2.0"),
                      device="cpu", files=files, elapsed=1.0)

    monkeypatch.setattr(api, "run", fake_run)

    srv = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(200):
        if srv.started:
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("test server did not start")

    yield f"http://127.0.0.1:{srv.servers[0].sockets[0].getsockname()[1]}", uploads

    srv.should_exit = True
    thread.join(timeout=10)


def test_only_the_extracted_opus_is_uploaded(sample_video, tmp_path, server):
    url, uploads = server
    process(sample_video, server=url, out_dir=tmp_path, model="cohere-transcribe-2.0", formats=["srt"])

    name, size = uploads[0]
    assert name.endswith(".opus"), name
    assert size < sample_video.stat().st_size


def test_the_temporary_opus_is_cleaned_up(sample_video, tmp_path, server):
    url, _ = server
    process(sample_video, server=url, out_dir=tmp_path, model="cohere-transcribe-2.0", formats=["srt"])
    assert list(tmp_path.glob("*.opus")) == []


def test_subtitles_come_back_and_mux_locally(sample_video, tmp_path, server):
    url, _ = server
    res = process(sample_video, server=url, out_dir=tmp_path, model="cohere-transcribe-2.0",
                  formats=["srt", "vtt"], mux=True)

    assert "Bonjour le monde" in res.files["srt"].read_text(encoding="utf-8")
    assert res.files["vtt"].exists()
    assert res.muxed == tmp_path / f"{sample_video.stem}.subbed{subtitle_output_ext(sample_video)}"

    types = [s["codec_type"] for s in probe(res.muxed)["raw"]["streams"]]
    assert types.count("subtitle") == 1
    assert types.count("video") == 1
    assert res.device.endswith("(server)")


def test_burn_is_done_with_the_local_ffmpeg(sample_video, tmp_path, server, monkeypatch):
    import subtitler.remote as remote

    monkeypatch.setattr(remote, "mux_subtitles", lambda *a: a[2])
    calls = []
    monkeypatch.setattr(remote.burn_mod, "burn",
                        lambda video, srt, out, style=None: calls.append((video, srt, out)) or out)

    url, _ = server
    res = process(sample_video, server=url, out_dir=tmp_path, model="cohere-transcribe-2.0", burn_in=True)
    assert res.burned == tmp_path / f"{sample_video.stem}.subbed.mkv"
    assert calls == [(sample_video.resolve(), res.files["srt"], res.burned)]


def test_server_side_failure_becomes_a_remote_error(sample_video, tmp_path, server, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("no audio stream")

    monkeypatch.setattr(api, "run", boom)
    url, _ = server
    with pytest.raises(RemoteError, match="no audio stream"):
        process(sample_video, server=url, out_dir=tmp_path, model="cohere-transcribe-2.0")


def test_server_must_be_a_full_url(sample_video, tmp_path):
    with pytest.raises(RemoteError, match="full URL"):
        process(sample_video, server="127.0.0.1:8765", out_dir=tmp_path)


def test_unreachable_server_reports_the_url(sample_video, tmp_path):
    with pytest.raises(RemoteError, match="127.0.0.1:1"):
        process(sample_video, server="http://127.0.0.1:1", out_dir=tmp_path)


def test_mux_always_requests_an_srt(sample_video, tmp_path, server):
    url, _ = server
    res = process(sample_video, server=url, out_dir=tmp_path, model="cohere-transcribe-2.0",
                  formats=["vtt"], mux=True)
    assert res.files["srt"].exists()
