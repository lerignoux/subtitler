import json

import pytest

import subtitler.cli as cli
import subtitler.pipeline as pipeline
from subtitler.pipeline import Result


@pytest.fixture
def movie(tmp_path):
    src = tmp_path / "movie.mkv"
    src.write_bytes(b"fake")
    return src


@pytest.fixture
def result(movie, tmp_path):
    srt = tmp_path / "movie.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:02,000\nBonjour\n", encoding="utf-8")
    return Result(source=movie, out_dir=tmp_path, language="fr", language_probability=0.9,
                  subtitle_language="fr", duration=2.0, model="cohere-transcribe-2.0-nano", device="cpu",
                  files={"srt": srt}, elapsed=1.0)


def test_info_prints_device_and_models(capsys, monkeypatch):
    monkeypatch.setattr(cli, "detect_device", lambda: "cpu")
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "device: cpu" in out
    assert "cohere-transcribe-2.0" in out
    assert "gpu:" in out, "a GPU the container cannot use is the common case"
    assert "subtitle languages" in out


def test_no_input_prints_help(capsys):
    assert cli.main([]) == 1
    assert "usage" in capsys.readouterr().out


def test_missing_input_file_fails(tmp_path, capsys):
    assert cli.main([str(tmp_path / "absent.mkv")]) == 1
    assert "not found" in capsys.readouterr().err


def test_run_prints_generated_files(movie, result, capsys, monkeypatch):
    monkeypatch.setattr(pipeline, "run", lambda *args, **kwargs: result)
    assert cli.main([str(movie), "-m", "cohere-transcribe-2.0-nano", "-f", "srt"]) == 0
    out = capsys.readouterr().out
    assert "audio: fr" in out
    assert "movie.srt" in out


def test_json_flag_prints_parseable_json(movie, result, capsys, monkeypatch):
    monkeypatch.setattr(pipeline, "run", lambda *args, **kwargs: result)
    assert cli.main([str(movie), "--json", "-m", "cohere-transcribe-2.0-nano"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["subtitle_language"] == "fr"
    assert data["files"]["srt"].endswith("movie.srt")


def test_pipeline_error_exits_nonzero(movie, capsys, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("no audio stream")

    monkeypatch.setattr(pipeline, "run", boom)
    assert cli.main([str(movie)]) == 1
    assert "no audio stream" in capsys.readouterr().err


def test_multiple_inputs_continue_after_failure(movie, tmp_path, result, capsys, monkeypatch):
    other = tmp_path / "second.mkv"
    other.write_bytes(b"fake")
    calls = []

    def run(src, **kwargs):
        calls.append(src)
        if src == other:
            raise RuntimeError("bad file")
        return result

    monkeypatch.setattr(pipeline, "run", run)
    assert cli.main([str(movie), str(other)]) == 1
    assert len(calls) == 2


def test_serve_parser_defaults():
    args = cli.serve_parser().parse_args([])
    assert (args.host, args.port) == ("127.0.0.1", 8765)


def test_build_parser_accepts_the_documented_flags():
    args = cli.build_parser().parse_args(
        ["a.mkv", "-o", "out", "-m", "cohere-transcribe-2.0-nano", "-l", "zh", "-s", "fr",
         "-f", "srt,vtt", "--burn", "--mux", "--device", "cuda"])
    assert args.inputs == ["a.mkv"]
    assert (args.model, args.language, args.sub_lang) == (
        "cohere-transcribe-2.0-nano", "zh", "fr")
    assert args.format == "srt,vtt"
    assert args.burn is True and args.mux is True


def test_build_parser_server_flag():
    args = cli.build_parser().parse_args(["a.mkv", "--server", "http://127.0.0.1:8765", "--mux"])
    assert args.server == "http://127.0.0.1:8765"
    assert args.mux is True


def test_server_mode_calls_remote_not_local_pipeline(movie, result, capsys, monkeypatch):
    seen = {}

    def remote_process(src, server=None, **kwargs):
        seen["server"] = server
        return result

    import subtitler.remote as remote

    monkeypatch.setattr(remote, "process", remote_process)
    assert cli.main([str(movie), "--server", "http://host:8765", "--mux"]) == 0
    assert seen["server"] == "http://host:8765"
    assert "muxed" not in capsys.readouterr().out  # result has no muxed file


def test_the_cli_refuses_a_whisper_name(capsys):
    """The picker lists two names, so `-m large-v3` never reaches the pipeline with a
    model nothing can load."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["a.mkv", "-m", "large-v3"])
    err = capsys.readouterr().err
    assert "invalid choice" in err
    assert "cohere-transcribe-2.0-nano" in err, "the error lists what can be picked"
