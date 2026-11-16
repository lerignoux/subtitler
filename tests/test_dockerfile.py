"""The image and the compose files must be usable out of the box."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text()


def test_ld_library_path_points_at_the_nvidia_wheel_not_torch():
    assert "nvidia/cublas/lib" in DOCKERFILE
    assert "torch/lib" not in DOCKERFILE, "torch >= 2.15 ships libcublas.so.13, the wrong soname"


def test_gpu_requirements_are_installed_behind_a_build_arg():
    assert "COPY requirements.txt requirements-gpu.txt" in DOCKERFILE
    assert "ARG WITH_GPU=1" in DOCKERFILE
    assert "uv pip install -r requirements-gpu.txt" in DOCKERFILE


def test_translate_build_arg_is_still_there():
    assert "ARG WITH_TRANSLATE=1" in DOCKERFILE


def test_override_template_leaves_the_runtime_proxy_active():
    """The container downloads whisper + NLLB weights at run time, not build time."""
    tpl = (ROOT / "docker-compose.override.yml.tpl").read_text()
    env = tpl.split("environment:", 1)[1].split("volumes:", 1)[0]
    active = [line for line in env.splitlines() if not line.strip().startswith("#")]
    assert any("HTTP_PROXY=" in line for line in active), \
        "a commented-out proxy is how fr/zh jobs end up failing on model downloads"
