"""config reads the environment once, at import: check what the compose stack sets."""

import os
import subprocess
import sys

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
READ = "import subtitler.config as c; print(repr(c.BACKEND_URL))"


def _config(**env):
    child = {**os.environ, "PYTHONPATH": str(ROOT), **env}
    out = subprocess.run([sys.executable, "-c", READ], cwd=ROOT, env=child,
                       capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return eval(out.stdout.strip())


def test_the_translator_is_the_compose_service_by_name():
    """Nothing chooses a backend: the app calls the llama service by name, on
    llama.cpp's own port. A default that works needs no .env at all."""
    assert _config() == "http://llama:9931"


def test_backend_url_is_the_one_override_for_a_translator_elsewhere():
    assert _config(BACKEND_URL="http://192.168.2.9:9931/") == "http://192.168.2.9:9931"
    # docker-compose.yml passes BACKEND_URL through, empty when .env does not set it
    assert _config(BACKEND_URL="") == "http://llama:9931"


def test_a_whisper_name_says_the_engine_was_removed():
    """`-m large-v3` is in saved shell histories and bookmarks. The answer has to name
    the models there are rather than say "unknown model" or load nothing."""
    from subtitler.config import DEFAULT_MODEL, stt_model

    assert stt_model(None) == DEFAULT_MODEL
    assert stt_model("cohere-transcribe-2.0-nano") == "cohere-transcribe-2.0-nano"
    with pytest.raises(RuntimeError) as exc:
        stt_model("large-v3")
    assert "removed" in str(exc.value)
    assert "cohere-transcribe-2.0" in str(exc.value), "names what to use instead"
