"""The image must actually provide what ctranslate2 loads at runtime."""

from pathlib import Path

DOCKERFILE = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text()


def test_ld_library_path_points_at_the_nvidia_wheel_not_torch():
    assert "nvidia/cublas/lib" in DOCKERFILE
    assert "torch/lib" not in DOCKERFILE, "torch >= 2.15 ships libcublas.so.13, the wrong soname"


def test_gpu_requirements_are_installed_behind_a_build_arg():
    assert "COPY requirements.txt requirements-gpu.txt" in DOCKERFILE
    assert "ARG WITH_GPU=1" in DOCKERFILE
    assert "uv pip install -r requirements-gpu.txt" in DOCKERFILE


def test_translate_build_arg_is_still_there():
    assert "ARG WITH_TRANSLATE=1" in DOCKERFILE
