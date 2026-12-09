"""Choosing the translator model: names, not paths."""

import subprocess

import pytest

import subtitler.mt as mt


def test_the_named_models_are_the_ggufs_worth_naming():
    assert set(mt.MODELS) == {"7b", "30b", "30b-iq2"}
    assert mt.get("30b").repo == "tencent/Hy-MT3-30B-A3B-GGUF"
    assert mt.get("7b").file == "Hy-MT3-7B-Q4_K_M.gguf"


def test_every_model_points_at_the_file_it_will_download(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBTITLER_MT_MODELS_DIR", str(tmp_path))
    for name, m in mt.MODELS.items():
        cmd = mt.download(name, tmp_path)
        assert cmd[cmd.index("download") + 1] == m.repo
        assert m.file in cmd, "the file has to be named, not the whole repo"
        assert cmd[-1] == str(tmp_path / m.file) or cmd[-2:] == ["--local-dir", str(tmp_path)]


def test_an_unknown_name_says_what_the_choices_are():
    with pytest.raises(KeyError) as e:
        mt.get("13b")
    assert "choose 7b, 30b, 30b-iq2" in e.value.args[0]


def test_serving_keeps_every_layer_on_the_cpu(monkeypatch, tmp_path):
    """No GPU in the container: `-ngl 0` is the difference between serving and crashing."""
    monkeypatch.setenv("SUBTITLER_MT_MODELS_DIR", str(tmp_path))
    cmd = mt.serve("7b", port=8083, threads=8)
    assert cmd[cmd.index("-ngl") + 1] == "0"
    assert cmd[cmd.index("-m") + 1] == str(tmp_path / "Hy-MT3-7B-Q4_K_M.gguf")
    assert "--jinja" in cmd, "the pipeline's prompt assumes the chat template is rendered"
    assert cmd[cmd.index("--port") + 1] == "8083"
    assert cmd[cmd.index("-t") + 1] == "8" == cmd[cmd.index("--threads-batch") + 1]


def test_the_gpu_build_offloads_all_layers(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBTITLER_MT_MODELS_DIR", str(tmp_path))
    cmd = mt.serve("30b", gpu=True)
    assert cmd[cmd.index("-ngl") + 1] == "999"


def test_context_is_what_the_model_card_states():
    assert mt.CTX == 8192


def test_a_model_is_present_only_when_the_gguf_is_there(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBTITLER_MT_MODELS_DIR", str(tmp_path))
    assert not mt.present("30b")
    (tmp_path / "Hy-MT3-30B-A3B-Q4_K_M.gguf").write_bytes(b"gguf")
    assert mt.present("30b")
    assert "on disk" in mt.summary("30b")


def test_the_downloader_is_the_one_next_to_this_venv(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBTITLER_MT_MODELS_DIR", str(tmp_path))
    assert mt.download("7b")[0].endswith("hf")


def test_mt_list_reports_what_is_on_disk(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("SUBTITLER_MT_MODELS_DIR", str(tmp_path))
    import subtitler.cli as cli

    assert cli.main(["mt", "list"]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path) in out
    assert "30b" in out and "19.5GB" in out
    assert "not downloaded" in out


def test_mt_serve_without_the_weights_says_get_them_first(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("SUBTITLER_MT_MODELS_DIR", str(tmp_path))
    import subtitler.cli as cli

    assert cli.main(["mt", "serve", "30b"]) == 1
    assert "subtitler mt get 30b" in capsys.readouterr().err


def test_mt_serve_prints_the_command_it_would_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SUBTITLER_MT_MODELS_DIR", str(tmp_path))
    import subtitler.cli as cli

    assert cli.main(["mt", "serve", "7b", "--print"]) == 0
    assert "-ngl 0" in capsys.readouterr().out
