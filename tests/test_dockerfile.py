"""The image and the compose files must be usable out of the box."""

import re
from pathlib import Path

import yaml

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


def test_a_gpu_free_build_does_not_pull_the_cuda_torch():
    """PyPI's linux torch is the CUDA build: ~6GB unpacked once the nvidia cu13 deps
    come with it, which filled the disk of a 4GB-free machine mid-build ("Failed to
    copy ... No space left on device"). WITH_GPU=0 means no GPU, so torch comes from
    the CPU index (~780MB)."""
    assert "https://download.pytorch.org/whl/cpu" in DOCKERFILE
    assert "torch torchaudio" in DOCKERFILE, "the Cohere aligner needs torchaudio too"
    assert DOCKERFILE.count("requirements-translate.txt") >= 2, \
        "the CPU build must still install transformers and jinja2"


def test_torch_and_torchaudio_are_pinned_to_the_same_version():
    """torchaudio compiles against one torch; and it stopped having releases past 2.11,
    so torch must not float past it either ("A matching torchaudio was never built")."""
    reqs = (ROOT / "requirements-translate.txt").read_text()
    pins = dict(re.findall(r"^(torch|torchaudio)>=(\d+\.\d+),<", reqs, re.M))
    assert set(pins) == {"torch", "torchaudio"}, "both must be pinned"
    assert pins["torch"] == pins["torchaudio"], "a mismatched pair fails to load the ops"


def test_transformers_is_installed_with_its_dependencies_somewhere_first():
    """--no-deps on the git-main install is only safe because a release transformers
    already pulled regex/tokenizers/safetensors. Without that line the git install
    ships bare Python and the first import dies on "No module named 'regex'"."""
    req = (ROOT / "requirements-translate.txt").read_text()
    assert "transformers>=" in req, "the deps of transformers come from a release install"


def test_the_build_proves_cohere_asr_v2_is_importable():
    """A build that produces a broken environment is worse than one that fails: this
    probe turns 'the picker blamed the release' back into a build error."""
    assert "python -c \"import transformers" in DOCKERFILE, \
        "the build must import what it just installed"
    assert "assert 'cohere_asr_v2' in M" in DOCKERFILE, \
        "the build must ask transformers whether it really has cohere_asr_v2"


def test_cohere_needs_a_transformers_build_and_says_so():
    """cohere_asr_v2 is on transformers main only, so the image has to build it from
    git — and --no-deps there is what keeps main from pulling its own torch over the
    pinned torch/torchaudio pair."""
    line = [ln for ln in DOCKERFILE.splitlines() if "git+https://github.com/huggingface" in ln]
    assert line, "WITH_COHERE_MAIN must install transformers from git"
    assert "--no-deps" in line[0], "transformers from main must not replace torch"


def test_the_override_template_offers_the_cohere_build():
    """A template nobody copies is how the Cohere Engines stay unreachable: the build
    arg has to be in the file people start from, spelled as the Dockerfile reads it."""
    tpl = (ROOT / "docker-compose.override.tpl.yml").read_text()
    assert "- WITH_COHERE_MAIN=1" in tpl


def test_the_served_model_and_backend_are_variables():
    """Choosing 7b over 30b, and served over in-process, is a word in .env — not an
    edit to the compose file."""
    compose = (ROOT / "docker-compose.yml").read_text()
    assert "${HY_MT3_FILE:-Hy-MT3-30B-A3B-Q4_K_M.gguf}" in compose
    assert "subtitler mt list" in compose, "the download names and the file names are the same list"
    assert "SUBTITLER_MT_BACKEND=${MT_BACKEND:-" in compose
    assert 'profiles: ["hy-mt3"]' in compose, "so `docker compose up` starts it by default"


def test_the_weights_dir_is_a_variable_in_every_chain():
    """The models dir is a host path in .env, never one baked into a compose file —
    and never another machine's home either."""
    base = (ROOT / "docker-compose.yml").read_text()
    assert "${SUBTITLER_HF_MODELS_DIR:-~/models/subtitler}/hf:/app/models" in base
    assert "${SUBTITLER_MT_MODELS_DIR:-~/models/subtitler/hy-mt3}:/app/subtitler/models/hy-mt3:ro" in base
    tpl = (ROOT / ".env.tpl").read_text()
    for var in ("SUBTITLER_HF_MODELS_DIR", "SUBTITLER_MT_MODELS_DIR", "HY_MT3_FILE",
                "MT_BACKEND", "COMPOSE_PROFILES"):
        assert var in tpl, f"{var} must be spelled out somewhere to copy from"
    assert tpl.split("MT_BACKEND=")[1].splitlines()[0].strip() == \
        tpl.split("COMPOSE_PROFILES=")[1].splitlines()[0].strip(), \
        "the profile that starts the translator service must match the backend name"
    assert not any(p in base for p in ("/home/laurent", "/home/paseo")), \
        "a host path in a committed compose file is how the next machine stops working"
    # `~` is what compose leaves alone and podman expands: an uncommented absolute
    # path in .env.tpl would be some other machine's home (statfs: no such file)
    uncommented = [ln for ln in tpl.splitlines()
                   if re.match(r"\s*SUBTITLER_(HF|MT)_MODELS_DIR=", ln)]
    assert not uncommented, f"{uncommented} hardcodes one machine's home"


def test_the_llama_service_command_starts_at_the_flags():
    """ghcr.io/ggml-org/llama.cpp:server has llama-server as its entrypoint, so
    repeating it is `error: invalid argument: llama-server` and an exited container."""
    base = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    cmd = base["services"]["hy-mt3"]["command"]
    assert cmd[0].startswith("-"), f"{cmd[0]!r} would be passed as an argument"
    assert not any(k in base["services"]["hy-mt3"] for k in ("healthcheck",)), \
        "the image has no curl: that healthcheck only reports false trouble"


def test_no_volume_is_interpolated_from_the_service_environment():
    """Compose substitutes a service's own `environment:` keys into its volumes, so
    naming a volume var like an env var mounts the container path instead: that is
    `/models:/models:ro`, an empty dir, and a translator that reports no files."""
    base = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    app = base["services"]["subtitler"]
    env_keys = {e.split("=")[0] for e in app["environment"]}
    volumes = "\n".join(app["volumes"])
    overlap = {v for v in re.findall(r"\$\{?(\w+)", volumes) if v in env_keys}
    assert not overlap, f"{overlap} would be replaced by the container path"
    # mt.py's default is package-relative: wherever the image puts the package, that
    # is where the GGUFs have to be. Hardcoding a mount path here is how an image that
    # "has" the weights reports none of them.
    workdir = [ln.split()[-1] for ln in DOCKERFILE.splitlines() if ln.startswith("WORKDIR ")]
    assert workdir, "the image installs the package under a known WORKDIR"
    target = f"{workdir[0]}/models/hy-mt3"
    assert any(v.endswith(f":{target}:ro") for v in app["volumes"]), \
        f"the GGUFs must mount at {target}, where mt.py looks by default"


def test_override_template_leaves_the_runtime_proxy_active():
    """The container downloads whisper + NLLB weights at run time, not build time."""
    tpl = (ROOT / "docker-compose.override.tpl.yml").read_text()
    env = tpl.split("environment:", 1)[1].split("volumes:", 1)[0]
    active = [line for line in env.splitlines() if not line.strip().startswith("#")]
    assert any("HTTP_PROXY=" in line for line in active), \
        "a commented-out proxy is how fr/zh jobs end up failing on model downloads"
