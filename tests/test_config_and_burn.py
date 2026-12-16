import sys
import types

from subtitler import burn, config
from subtitler.config import (BURN_STYLE, cuda_libs_ok, cuda_status,
                              detect_device, font_for)
from tests.conftest import needs_ffmpeg


class _Proc:
    def __init__(self, returncode=0, stderr=""):
        self.returncode = returncode
        self.stderr = stderr


@needs_ffmpeg
def test_burn_uses_libass_filter_and_copies_audio(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return _Proc()

    monkeypatch.setattr(burn.subprocess, "run", fake_run)
    out = burn.burn(tmp_path / "in.mkv", tmp_path / "subs.srt", tmp_path / "out.mkv")

    cmd = seen["cmd"]
    vf = cmd[cmd.index("-vf") + 1]
    assert vf.startswith("subtitles='")
    assert "force_style=" in vf
    assert cmd[cmd.index("-c:a") + 1] == "copy"
    assert cmd[-1] == str(out)


@needs_ffmpeg
def test_burn_raises_on_ffmpeg_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(burn.subprocess, "run", lambda cmd, **kw: _Proc(1, "no fonts found"))
    try:
        burn.burn(tmp_path / "in.mkv", tmp_path / "subs.srt", tmp_path / "out.mkv")
    except RuntimeError as e:
        assert "burn-in failed" in str(e)
        assert "no fonts found" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_style_for_picks_cjk_font_for_chinese():
    assert "Noto Sans CJK" in burn.style_for("zh")


def test_style_for_keeps_dejavu_for_latin():
    assert "DejaVu Sans" in burn.style_for("fr")


def test_style_for_honours_explicit_font():
    assert "Arial" in burn.style_for("en", font="Arial")


def test_font_for_returns_existing_file(tmp_path, monkeypatch):
    font = tmp_path / "Fancy.ttf"
    font.write_bytes(b"ttf")
    monkeypatch.setattr("subtitler.config.FONT_CANDIDATES",
                        {"latin": [("Missing", str(tmp_path / "nope.ttf")), ("Fancy", str(font))],
                         "cjk": []})
    found = font_for("fr")
    assert found == {"family": "Fancy", "path": str(font), "size": 3}


def test_font_for_returns_none_when_nothing_installed(tmp_path, monkeypatch):
    monkeypatch.setattr("subtitler.config.FONT_CANDIDATES", {"latin": [], "cjk": []})
    assert font_for("en") is None


def test_font_for_uses_cjk_candidates_for_japanese(tmp_path, monkeypatch):
    cjk = tmp_path / "cjk.ttc"
    cjk.write_bytes(b"ttc")
    monkeypatch.setattr("subtitler.config.FONT_CANDIDATES",
                        {"latin": [("DejaVu", "/nope.ttf")], "cjk": [("Noto CJK", str(cjk))]})
    assert font_for("ja")["family"] == "Noto CJK"


def test_detect_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr("subtitler.config.cuda_status",
                        lambda: (False, "no GPU visible in the container"))
    assert detect_device() == "cpu"


def test_detect_device_uses_cuda_only_when_cuda_status_agrees(monkeypatch):
    monkeypatch.setattr("subtitler.config.cuda_status", lambda: (True, ""))
    assert detect_device() == "cuda"


def _fake_torch(monkeypatch, *, available=True, cublas_ok=True, missing=""):
    """A torch small enough to import in a test: `is_available` for the driver, and a
    `linear` on cuda tensors for cuBLAS. The loader's path is not what matters here:
    a wheel's own libcublas is reached by torch's rpath, which ctypes does not search."""
    def zeros(*a, **kw):
        if not cublas_ok:
            raise RuntimeError("libcublas.so.12: cannot open shared object file")
        return None

    def linear(*a, **kw):
        return None

    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: available),
        zeros=zeros,
        nn=types.SimpleNamespace(functional=types.SimpleNamespace(linear=linear)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr("subtitler.config.cuda_libs_ok", lambda: missing)


def test_cuda_status_needs_both_the_driver_and_cublas(monkeypatch):
    _fake_torch(monkeypatch, available=True, cublas_ok=False, missing="libcublas.so.12")

    ok, reason = cuda_status()
    assert ok is False
    assert "libcublas.so.12" in reason and "cannot use the GPU" in reason


def test_cuda_status_ok_when_a_gpu_and_libs_are_there(monkeypatch):
    _fake_torch(monkeypatch, available=True)
    assert cuda_status() == (True, "")


def test_a_wheel_libcublas_the_loader_cannot_see_is_still_a_gpu(monkeypatch):
    """The 2026-12 bug this replaced: ctypes could not find libcublas, so the app said
    cpu and a full movie ran on the CPU for an hour while the GPU sat idle."""
    _fake_torch(monkeypatch, available=True, missing="libcublas.so.12")
    assert cuda_status() == (True, "")


def test_cuda_status_without_a_gpu(monkeypatch):
    _fake_torch(monkeypatch, available=False)
    ok, reason = cuda_status()
    assert ok is False and reason == "no GPU visible in the container"


def test_cuda_libs_ok_names_the_first_missing_one():
    # this container has no GPU at all
    assert cuda_libs_ok() in config.CUDA_LIBS


def test_burn_style_is_libass_force_style():
    assert "FontName=" in BURN_STYLE
    assert "Alignment=2" in BURN_STYLE
