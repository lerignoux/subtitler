"""STT layer: dependency mismatch reporting."""

import re
from pathlib import Path

import pytest

from subtitler import transcribe

ROOT = Path(__file__).resolve().parents[1]


class _FakeModel:
    def __init__(self, error):
        self._error = error

    def transcribe(self, path, **kwargs):
        raise self._error


def _stub(monkeypatch, error):
    monkeypatch.setattr(transcribe, "load_model",
                        lambda *a, **k: (_FakeModel(error), "cpu", "int8"))


def test_av_metadata_errors_mismatch_is_explained(tmp_path, monkeypatch):
    error = TypeError("open() got an unexpected keyword argument 'metadata_errors'")
    _stub(monkeypatch, error)
    monkeypatch.setattr(transcribe, "av_version", lambda: "11.0.0")

    with pytest.raises(RuntimeError, match="needs av>=12.3") as exc:
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    assert "av is 11.0.0" in str(exc.value)


def test_other_typeerrors_are_left_alone(tmp_path, monkeypatch):
    _stub(monkeypatch, TypeError("some other problem"))
    with pytest.raises(TypeError, match="some other problem"):
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")


def test_requirements_pin_av_high_enough_for_faster_whisper():
    """faster-whisper 1.2 calls av.open(metadata_errors=...) but only pins av>=11."""
    pin = re.search(r"^av>=(\d+)\.(\d+)", (ROOT / "requirements.txt").read_text(), re.M)
    assert pin, "av must be pinned explicitly or an old one slips in"
    assert (int(pin.group(1)), int(pin.group(2))) >= (12, 3)
