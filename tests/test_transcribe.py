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
    monkeypatch.setattr(transcribe, "av_version", lambda: "19.0.2")

    with pytest.raises(RuntimeError, match="12.3 <= av < 19") as exc:
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    assert "installed av is 19.0.2" in str(exc.value)


def test_other_typeerrors_are_left_alone(tmp_path, monkeypatch):
    _stub(monkeypatch, TypeError("some other problem"))
    with pytest.raises(TypeError, match="some other problem"):
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")


def test_requirements_pin_av_inside_the_faster_whisper_window():
    """faster-whisper 1.2 calls av.open(metadata_errors=...): added in av 12.3, removed in av 19."""
    pin = re.search(r"^av>=([\d.]+)(?:,<([\d.]+))?", (ROOT / "requirements.txt").read_text(), re.M)
    assert pin, "av must be pinned explicitly or an incompatible one slips in"
    low = tuple(int(x) for x in pin.group(1).split("."))
    assert low <= (12, 3), "faster-whisper 1.2 needs metadata_errors, added in av 12.3"
    assert pin.group(2), "av 19 removed metadata_errors, an upper bound is mandatory"
    high = tuple(int(x) for x in pin.group(2).split("."))
    assert high <= (19,), f"av<{pin.group(2)} is the safe window"
