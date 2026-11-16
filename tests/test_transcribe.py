"""STT layer: dependency mismatch reporting and GPU fallback."""

import re
import sys
import types
from pathlib import Path

import pytest

from subtitler import transcribe

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def empty_model_cache():
    transcribe._MODEL_CACHE.clear()
    transcribe._DEVICE.clear()
    yield
    transcribe._MODEL_CACHE.clear()
    transcribe._DEVICE.clear()


class _FakeModel:
    def __init__(self, error):
        self._error = error

    def transcribe(self, path, **kwargs):
        raise self._error


def _stub(monkeypatch, error):
    monkeypatch.setattr(transcribe, "load_model",
                        lambda *a, **k: (_FakeModel(error), "cpu", "int8", ""))


def test_av_metadata_errors_mismatch_is_explained(tmp_path, monkeypatch):
    error = TypeError("open() got an unexpected keyword argument 'metadata_errors'")
    _stub(monkeypatch, error)
    monkeypatch.setattr(transcribe, "av_version", lambda: "19.0.2")

    with pytest.raises(RuntimeError, match="12.3 <= av < 19") as exc:
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    assert "installed av is 19.0.2" in str(exc.value)


def test_other_typeerrors_are_left_alone(tmp_path, monkeypatch):
    _stub(monkeypatch, TypeError("some other problem"))
    with pytest.raises(TypeError, match="some other problem"):
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")


def _fake_whisper(monkeypatch, built, fail_on="cuda"):
    class FakeWhisper:
        def __init__(self, size, device="cpu", compute_type="int8"):
            built.append(device)
            if device == fail_on:
                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
            self.device = device

        def transcribe(self, path, **kwargs):
            info = types.SimpleNamespace(language="fr", language_probability=0.9, duration=3.0)
            return iter([]), info

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(transcribe, "detect_device", lambda: ("cuda", "float16"))


def test_gpu_without_cublas_falls_back_to_cpu(tmp_path, monkeypatch):
    built = []
    _fake_whisper(monkeypatch, built)

    tr = transcribe.transcribe(tmp_path / "a.wav", model_size="small")

    assert built == ["cuda", "cpu"]
    assert tr.device.startswith("cpu/int8")
    assert "libcublas.so.12" in tr.device


def test_a_broken_gpu_is_not_retried_on_the_next_job(tmp_path, monkeypatch):
    built = []
    _fake_whisper(monkeypatch, built)

    transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    second = transcribe.transcribe(tmp_path / "b.wav", model_size="small")

    assert built == ["cuda", "cpu"], "the cuda attempt must happen once, not per job"
    assert "libcublas.so.12" in second.device


def test_cpu_failure_is_not_swallowed(tmp_path, monkeypatch):
    built = []
    _fake_whisper(monkeypatch, built, fail_on="cpu")
    monkeypatch.setattr(transcribe, "detect_device", lambda: ("cpu", "int8"))

    with pytest.raises(RuntimeError, match="libcublas"):
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    assert built == ["cpu"]


def test_whisper_weight_download_failure_is_explained(tmp_path, monkeypatch):
    class FakeWhisper:
        def __init__(self, *args, **kwargs):
            raise OSError("[Errno -2] Cannot connect to huggingface.co")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(transcribe, "detect_device", lambda: ("cpu", "int8"))

    with pytest.raises(RuntimeError, match="Systran/faster-whisper-small") as exc:
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    assert "HTTP_PROXY" in str(exc.value)


def test_requirements_pin_av_inside_the_faster_whisper_window():
    """faster-whisper 1.2 calls av.open(metadata_errors=...): added in av 12.3, removed in av 19."""
    pin = re.search(r"^av>=([\d.]+)(?:,<([\d.]+))?", (ROOT / "requirements.txt").read_text(), re.M)
    assert pin, "av must be pinned explicitly or an incompatible one slips in"
    assert tuple(int(x) for x in pin.group(1).split(".")) <= (12, 3), "metadata_errors landed in av 12.3"
    assert pin.group(2), "av 19 removed metadata_errors, an upper bound is mandatory"
    assert tuple(int(x) for x in pin.group(2).split(".")) <= (19,)


def test_requirements_pin_cublas_to_the_cuda_line_ctranslate2_loads():
    """ctranslate2 dlopen()s libcublas.so.12 by name, torch no longer ships it."""
    pin = re.search(r"^nvidia-cublas-cu12>=(\d+)", (ROOT / "requirements-gpu.txt").read_text(), re.M)
    assert pin, "GPU STT needs cuBLAS 12 installed on purpose"
    assert pin.group(1) == "12"
