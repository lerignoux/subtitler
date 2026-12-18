"""The GGUFs the translator service can be told to run: names, not paths."""

import pytest

import subtitler.gguf as gguf


def test_the_named_models_are_the_ggufs_worth_naming():
    assert set(gguf.MODELS) == {"7b", "30b", "30b-iq2"}
    assert gguf.get("30b").repo == "tencent/Hy-MT3-30B-A3B-GGUF"
    assert gguf.get("7b").file == "Hy-MT3-7B-Q4_K_M.gguf"


def test_every_model_points_at_the_file_it_will_download(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBTITLER_GGUF_DIR", str(tmp_path))
    for name, m in gguf.MODELS.items():
        cmd = gguf.download(name, tmp_path)
        assert cmd[cmd.index("download") + 1] == m.repo
        assert m.file in cmd, "the file has to be named, not the whole repo"
        assert cmd[-2:] == ["--local-dir", str(tmp_path)]


def test_an_unknown_name_says_what_the_choices_are():
    with pytest.raises(KeyError) as e:
        gguf.get("13b")
    assert "choose 7b, 30b, 30b-iq2" in e.value.args[0]


def test_a_model_is_present_only_when_the_gguf_is_there(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBTITLER_GGUF_DIR", str(tmp_path))
    assert not gguf.present("30b")
    (tmp_path / "Hy-MT3-30B-A3B-Q4_K_M.gguf").write_bytes(b"gguf")
    assert gguf.present("30b")
    assert "on disk" in gguf.summary("30b")


def test_the_downloader_is_the_one_next_to_this_venv(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBTITLER_GGUF_DIR", str(tmp_path))
    assert gguf.download("7b")[0].endswith("hf")


def test_the_health_catalog_says_which_gguf_is_on_disk(tmp_path, monkeypatch):
    """A client with no shell asks `GET /api/health` whether the model the compose file
    names is really there; that is this list."""
    monkeypatch.setenv("SUBTITLER_GGUF_DIR", str(tmp_path))
    by_name = {m["name"]: m for m in gguf.catalog()}
    assert set(by_name) == set(gguf.MODELS)
    assert not by_name["30b"]["present"]
    (tmp_path / "Hy-MT3-30B-A3B-Q4_K_M.gguf").write_bytes(b"gguf")
    again = {m["name"]: m for m in gguf.catalog()}
    assert again["30b"]["present"] and not again["7b"]["present"]
    assert by_name["30b"]["gb"] == 19.5 and by_name["30b"]["ram"]
