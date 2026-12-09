"""config reads the environment once, at import: check what the compose stack sets."""

import os
import subprocess
import sys

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
READ = "import subtitler.config as c; print(repr((c.MT_BACKEND, c.MT_SERVER)))"


def _config(**env):
    child = {**os.environ, "PYTHONPATH": str(ROOT), **env}
    out = subprocess.run([sys.executable, "-c", READ], cwd=ROOT, env=child,
                       capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return eval(out.stdout.strip())


def test_a_backend_name_resolves_to_the_compose_service():
    assert _config(SUBTITLER_MT_BACKEND="hy-mt3") == ("hy-mt3", "http://hy-mt3:8080")
    assert _config(SUBTITLER_MT_BACKEND="qwen") == ("qwen", "")


def test_an_endpoint_of_your_own_beats_the_name():
    assert _config(SUBTITLER_MT_BACKEND="hy-mt3",
                   SUBTITLER_MT_SERVER="http://192.168.2.9:8080/") == (
        "hy-mt3", "http://192.168.2.9:8080")


def test_no_backend_means_the_model_in_the_image():
    assert _config() == ("", "")


def test_a_typo_in_the_backend_name_fails_at_startup_not_at_the_first_job():
    child = {**os.environ, "PYTHONPATH": str(ROOT), "SUBTITLER_MT_BACKEND": "hymt3"}
    out = subprocess.run([sys.executable, "-c", READ], cwd=ROOT, env=child,
                         capture_output=True, text=True)
    assert out.returncode != 0
    assert "hy-mt3, qwen" in out.stderr, "the choices must be named in the error"
