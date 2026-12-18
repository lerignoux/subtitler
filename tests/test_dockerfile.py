"""The image and the compose files must be usable out of the box."""

import re
import tomllib
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text()


def test_the_rules_the_image_ships_are_the_file_the_code_reads():
    """`subtitler/corrections.json` beside the module: the Dockerfile COPYs the whole
    package, so the image gets it without being told, but a real install (not the
    editable one the tests run against) needs the file named as package data or the code
    arrives with no rules to read and silently transcribes nothing better."""
    assert (ROOT / "subtitler" / "corrections.json").exists()
    shipped = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert shipped["tool"]["setuptools"]["package-data"]["subtitler"] == ["corrections.json"]
    assert re.search(r"^COPY subtitler/", DOCKERFILE, re.M), "the image stops copying the package"


def test_ld_library_path_names_a_cublas_the_pinned_torch_actually_ships():
    """The loader path is one decision with the torch pin: which directory holds a
    libcublas.so.12 depends on which wheel is installed. The venv's `nvidia/cublas/lib`
    covers a wheel that declares the nvidia packages; `torch/lib` covers the one that
    bundles them, and its soname is only right while the pin is on the CUDA 12 line
    (torch >= 2.15 would carry libcublas.so.13 and this path would be a lie)."""
    assert "nvidia/cublas/lib" in DOCKERFILE and "torch/lib" in DOCKERFILE
    pin = re.search(r"ARG TORCH_VERSION=(\S+)", DOCKERFILE).group(1)
    major_minor = tuple(int(x) for x in pin.split(".")[:2])
    assert major_minor < (2, 15), f"torch {pin} ships libcublas.so.13, not the .12 named here"
    assert "/usr/local/cuda/lib64" in DOCKERFILE, "the host CUDA toolkit, bind mounted"


def test_the_dockerfile_is_the_whole_build_no_base_image_to_pull():
    """The image used to be `lerignoux/base-ai-service`, an image of mine this repo does
    not ship: `FROM ${BASE_IMAGE}` with a comment saying to use that one. Open source
    means the repo builds on its own, so the base image's apt line, its uv venv and its
    pip now live here, and the one file is the whole build."""
    assert re.search(r"^FROM python:3\.12", DOCKERFILE, re.M), "a public base image"
    assert "BASE_IMAGE" not in DOCKERFILE, "no image I have to build first"
    assert "base-ai-service" not in DOCKERFILE
    for what in ("ffmpeg", "libquadmath0", "fonts-noto-cjk", "uv venv", "uv pip install"):
        assert what in DOCKERFILE, f"the base image used to bring {what}"


def test_the_build_imports_the_app_it_installed():
    """requirements.txt names the dependencies; only importing the app proves it named
    all of them. fastapi, uvicorn and huggingface_hub are imported by subtitler/ by
    name, and a missing one used to be an ImportError three steps into a job."""
    assert "COPY subtitler/ ./subtitler/" in DOCKERFILE, "the code, after the deps"
    assert 'python -c "import subtitler.api' in DOCKERFILE, "the app, imported at build time"


def test_there_is_no_command_line_left_to_run():
    """One way in: the HTTP API. A `subtitler` command would be a second front door that
    drifts — it used to be the only way to mux, burn or ask what device is in use, and the
    API answers all three now."""
    for gone in ("cli.py", "remote.py"):
        assert not (ROOT / "subtitler" / gone).exists(), f"{gone} is back: run it through the API"
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "scripts" not in pyproject["project"], "the package would install a console script"
    smoke = (ROOT / "tests/smoke.sh").read_text()
    assert "subtitler.cli" not in smoke, \
        "the smoke test would ask the container to run a command that no longer exists"


def test_requirements_name_everything_the_app_imports():
    """The one place a dependency can be missed: a module subtitler/ imports that
    requirements.txt does not name is installed by accident of something else depending
    on it, and the next version of that drops it."""
    import ast
    import sys

    reqs = (ROOT / "requirements.txt").read_text()
    def norm(name: str) -> str:
        return name.lower().replace("_", "-")

    declared = set()
    for line in reqs.splitlines():
        line = line.split("#")[0].strip()          # a comment cannot satisfy anything
        found = re.match(r"([A-Za-z0-9_.+-]+)\s*(?:[=<>!~\[]|$)", line)
        if found:
            declared.add(norm(found.group(1)))
    assert declared, "a requirements file with nothing in it is not a dependency list"

    imported = set()
    for path in (ROOT / "subtitler").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imported.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                imported.add(node.module.split(".")[0])

    third_party = imported - set(sys.stdlib_module_names) - {"subtitler"}
    # the import spelling of a distribution whose pip name is not its module name
    spelling = {"multipart": "python-multipart"}
    for mod in sorted(third_party):
        assert norm(spelling.get(mod, mod)) in declared, \
            f"{mod} is imported by subtitler/ and named nowhere in requirements.txt"


def test_the_dependency_set_is_one_file_and_a_gpu_is_not_optional():
    """There used to be a CPU variant of the whole dependency chain (a second
    requirements file, a WITH_GPU=0 build that pulled torch from the CPU index). It is
    gone: a CPU whisper is not accurate enough for the languages this project exists
    for, and three requirement files is how an image ends up missing one of them."""
    assert "COPY requirements.txt pyproject.toml" in DOCKERFILE
    assert "uv pip install -r requirements.txt" in DOCKERFILE.replace("--no-build ", "")
    assert "download.pytorch.org/whl/cpu" not in DOCKERFILE, "no CPU torch any more"
    assert "requirements-gpu.txt" not in DOCKERFILE
    assert "requirements-translate.txt" not in DOCKERFILE


def test_the_version_is_written_once_and_read_from_the_package():
    """The banner and /api/health answer `is this container stale?`, so the number they
    print must be the one pip installed, not a constant in a module that can outlive the
    image it was copied into."""
    import subtitler

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert subtitler.__version__ == pyproject["version"]
    assert "importlib.metadata" in (ROOT / "subtitler/__init__.py").read_text()
    api_src = (ROOT / "subtitler/api.py").read_text()
    assert "version=\"0" not in api_src and f'"{pyproject["version"]}"' not in api_src, \
        "api.py reads it from the package, it does not write it"""


def test_the_service_dependencies_are_pinned_the_same_way_in_both_files():
    """Two install paths, one promise: `pip install -e .` reads pyproject.toml, the image
    reads requirements.txt. The web-service lines are written in both on purpose (one
    file cannot carry the torch pair), so what is shared must be identical: the suite
    runs against pyproject's numbers and the container against requirements', and a
    fastapi that differs between them is a bug that only shows in production."""
    reqs = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        name, spec = re.match(r"([A-Za-z0-9_.-]+)(.*)", line).groups()
        reqs[name] = spec
    for dep in tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]:
        name, spec = re.match(r"([A-Za-z0-9_.-]+)(.*)", dep).groups()
        assert name in reqs, f"{dep} is a dependency the image would not install"
        assert reqs[name] == spec, f"requirements.txt has {name}{reqs[name]}, pyproject has {dep}"


def test_the_package_does_not_promise_a_torch_pair_it_cannot_install():
    """The torch pair stays out of pyproject on purpose: the image installs it from one
    PyTorch index (TORCH_INDEX) so the two CUDA lines agree, and `pip install -e .` on
    a machine that has no index set would take whatever PyPI offers and break the
    aligner. The pyproject comment says so in prose; this keeps it true."""
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    assert not [d for d in deps if d.split("[")[0] in {"torch", "torchaudio", "transformers"}], \
        "the STT engine belongs to requirements.txt, where the pins can name an index"


def test_the_test_deps_are_a_build_arg_not_a_requirements_file():
    """DEBUG=1 puts pytest, httpx and pyyaml in the image so the suite runs inside it
    (podman compose exec subtitler python -m pytest tests). pyyaml is not optional:
    the tests read docker-compose.yml."""
    assert "ARG DEBUG=0" in DOCKERFILE
    block = DOCKERFILE.split('if [ "$DEBUG" = "1" ]; then')[1].split("fi")[0]
    assert '-e ".[test]"' in block, "the deps are the package extra, not a list here"
    extra = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["test"]
    for dep in ("pytest", "httpx", "pyyaml"):
        assert any(d.startswith(dep) for d in extra), f"the suite imports {dep}"
    assert not (ROOT / "requirements-dev.txt").exists(), "one file, or DEBUG in the image"


def test_torch_and_torchaudio_are_pinned_to_the_same_exact_version():
    """torchaudio compiles its ops against one torch, and PyPI's torchaudio 2.11.1 is
    not a patch of 2.11.0: it is built against a torch that was never published to
    PyPI. A range pin happily picks it next to torch 2.11.0, and then the Cohere word
    aligner dies at dlopen with 'undefined symbol: torch_exception_get_what_without_backtrace'.
    Exact pins, identical for both, are the only thing that cannot do that."""
    reqs = (ROOT / "requirements.txt").read_text()
    pins = dict(re.findall(r"^(torch|torchaudio)==([\w.+)\]]*)$", reqs, re.M))
    assert set(pins) == {"torch", "torchaudio"}, "both must be pinned"
    assert pins["torch"] == pins["torchaudio"], "a mismatched pair fails to load the ops"
    assert pins["torch"][0].isdigit() and "." in pins["torch"], "an exact version, not a range"


def test_the_image_installs_the_same_pair_the_requirements_declare():
    """Two sources for the pair's version is how they drift: the ARG must be the pin
    requirements.txt names, or the index install and the file disagree."""
    arg = re.search(r"^ARG TORCH_VERSION=(\S+)$", DOCKERFILE, re.M)
    assert arg, "the image installs the pair by version"
    reqs = (ROOT / "requirements.txt").read_text()
    pins = dict(re.findall(r"^(torch|torchaudio)==([\w.+)]+)$", reqs, re.M))
    assert arg.group(1) == pins["torch"] == pins["torchaudio"], \
        f"TORCH_VERSION={arg.group(1)} vs requirements {pins}"


def test_the_torch_pair_is_installed_from_one_index():
    """PyPI's torchaudio declares no torch, so a resolver happily pairs a torch built
    for one CUDA line with a torchaudio built for another. The pair then dies at call
    time — "Could not load this library: .../torchaudio/lib/libtorchaudio.so" — which
    is the Cohere word aligner, several gigabytes into a job."""
    assert "ARG TORCH_INDEX=" in DOCKERFILE
    pair = [ln for ln in DOCKERFILE.splitlines() if "--index-url ${TORCH_INDEX}" in ln]
    assert pair, "torch and torchaudio must be installed from one index"
    assert "torch==${TORCH_VERSION}" in pair[0] and "torchaudio==${TORCH_VERSION}" in pair[0], \
        "the pair, in one command, at the same version"
    assert "/whl/cu1" in DOCKERFILE, "a CUDA line: this project has no CPU build"


def test_every_build_arg_the_readme_documents():
    """An arg that only exists in the Dockerfile is a machine-specific build the next
    person cannot copy: the proxy, the mirror and the CUDA line have to be written down
    somewhere a human reads them."""
    undocumented = {"DEBIAN_FRONTEND"}
    args = set(re.findall(r"^ARG (\w+)(?:=(\S*))?$", DOCKERFILE, re.M))
    readme = (ROOT / "README.md").read_text()
    for name, _ in sorted(args):
        if name in undocumented:
            continue
        assert f"`{name}`" in readme, f"{name} is a build arg and the README has not heard of it"


def test_the_build_names_the_versions_before_it_asks_for_the_ops():
    """A failing probe should say what it installed. importlib.metadata does not
    dlopen, so it still prints when libtorchaudio.so is the broken thing."""
    assert "m.version('torch')" in DOCKERFILE and "m.version('torchaudio')" in DOCKERFILE


def test_the_build_proves_the_audio_decoders_load():
    """soundfile and soxr are what decode the file a job is given; a missing one is the
    same class of bug as a missing aligner, so the probe imports them too."""
    assert "import torch, torchaudio, soundfile, soxr" in DOCKERFILE, "the decoders, at build time"
    assert "m.version('soxr')" in DOCKERFILE, "and names their versions in the log"


def test_every_run_instruction_is_a_command_the_shell_can_parse():
    """A probe written by editing the Dockerfile from a script is how an unterminated
    quote ships: the shell answers `Syntax error: ")" unexpected` twenty steps into the
    build. Joined the way Docker joins them (backslash-newline removed, the next line
    kept as it is), every RUN must be one shlex-clean command and every `python -c`
    body must be python that compiles."""
    raw, instructions, i = DOCKERFILE.splitlines(), [], 0
    while i < len(raw):
        if raw[i].strip().startswith("RUN "):
            cmd = raw[i].strip()[4:]
            while cmd.rstrip().endswith("\\"):
                cmd = cmd.rstrip()[:-1] + raw[i + 1]
                i += 1
            instructions.append(cmd)
        i += 1
    assert len(instructions) > 3, "the image installs what it runs"
    for cmd in instructions:
        try:
            shlex.split(cmd)
        except ValueError as e:
            raise AssertionError(f"unclosed quote in RUN: {cmd}") from e
        for python_c in re.findall(r'python3? -c ("[^"]*")', cmd):
            try:
                compile(shlex.split(python_c)[0], "<probe>", "exec")
            except SyntaxError as e:
                raise AssertionError(f"python -c would not parse: {python_c}: {e}") from e


def test_the_build_proves_torchaudio_loads():
    """libtorchaudio.so is dlopened when the aligner runs, not at import. The build
    asks for the symbols the Cohere processor imports instead of finding out later."""
    assert "from torchaudio.functional import forced_align" in DOCKERFILE, \
        "forced_align and merge_tokens are what align_word_timestamps calls"


def test_transformers_is_installed_with_its_dependencies_somewhere_first():
    """--no-deps on the git-main install is only safe because a release transformers
    already pulled regex/tokenizers/safetensors. Without that line the git install
    ships bare Python and the first import dies on "No module named 'regex'"."""
    req = (ROOT / "requirements.txt").read_text()
    assert "transformers>=" in req, "the deps of transformers come from a release install"


def test_the_build_proves_cohere_asr_v2_is_importable():
    """A build that produces a broken environment is worse than one that fails: this
    probe turns 'the picker blamed the release' back into a build error."""
    assert "python -c \"import transformers" in DOCKERFILE, \
        "the build must import what it just installed"
    assert "assert 'cohere_asr_v2' in M" in DOCKERFILE, \
        "the build must ask transformers whether it really has cohere_asr_v2"


def test_the_stt_engine_is_the_release_and_nothing_installs_git():
    """cohere_asr_v2 shipped in transformers 5.27, the release the requirements pin
    needs: the git-main opt-in existed before that release did, and its layer spent its
    build apt-installing a package this image's network cannot reach. Nothing here
    builds transformers from source, and nothing needs git to try."""
    assert "WITH_COHERE_MAIN" not in DOCKERFILE, "the opt-in is gone with the install"
    assert "git+" not in DOCKERFILE and "apt-get install -y --no-install-recommends git" not in DOCKERFILE
    assert "git" not in [ln for ln in DOCKERFILE.splitlines()
                     if "apt-get install" in ln], "no git package for a build that has no use for it"


def test_the_model_type_probe_asks_transformers_directly():
    """No build arg decides any more whether the STT engine is in the image: the build
    simply asks transformers whether the model class is really there, so an image that
    lists Cohere Engines but cannot build one fails here."""
    assert re.search(r'RUN python -c "import transformers', DOCKERFILE), \
        "the probe is a RUN of its own, not the tail of an if"
    probe = DOCKERFILE[DOCKERFILE.index('RUN python -c "import transformers'):]
    assert "cohere_asr_v2" in probe and "MODEL_MAPPING_NAMES" in probe
    assert "ARG" not in probe.split("\n")[1], "nothing conditions it"


def test_requirements_pin_the_transformers_that_has_the_model_type():
    """The release pin is what makes the release the Cohere build: below 5.27 there is
    no cohere_asr_v2 in MODEL_MAPPING_NAMES at all."""
    req = (ROOT / "requirements.txt").read_text()
    assert re.search(r"^transformers>=5\.27", req, re.M), req


def test_the_translator_starts_empty_and_the_address_is_a_variable():
    """The translator container must not hold its 19.5 GB while the app loads 9 GB of
    STT weights — that is how a transcription died of no memory left (2026-12-17) — so
    it runs as a router: it is up at start, and the model arrives on the first request
    naming it. Which GGUF is decided by the folder it is mounted from, and where it
    answers is a word in .env, not an edit to the compose file."""
    compose = (ROOT / "docker-compose.yml").read_text()
    llama = compose[compose.index("llama:"):]
    assert "--models-dir" in llama and "- /models" in llama, \
        "the router has to be told where the GGUFs are"
    assert "\n      - -m\n" not in llama and "--model\n" not in llama, \
        "`-m` loads the model at start: the whole point is that it does not"
    assert "--models-max" in llama, "one translator at a time, whatever else is in the dir"
    assert "BACKEND_URL=${BACKEND_URL:-}" in compose, \
        "empty keeps the default in config.py: one default, not two"
    assert "MT_BACKEND" not in compose, \
        "there is nothing to choose: the app always calls the translator over HTTP"
    assert 'profiles:' not in compose, \
        "the translator is not optional, so compose does not need a profile to start it"


def test_the_weights_dir_is_a_variable_in_every_chain():
    """The models dir is a host path in .env, never one baked into a compose file —
    and never another machine's home either."""
    base = (ROOT / "docker-compose.yml").read_text()
    assert "${SUBTITLER_HF_MODELS_DIR:-~/models/subtitler}/hf:/app/models" in base
    assert "${SUBTITLER_GGUF_DIR:-~/models/subtitler/hy-mt3}:/app/subtitler/models/hy-mt3:ro" in base
    assert "${SUBTITLER_DOWNLOADS_DIR:-~/downloads}:/root/downloads" in base, \
        "the downloads dir is a host path too, and the container side is /root " \
        "because compose leaves ~ alone on the right-hand side of a mount"
    tpl = (ROOT / ".env.tpl").read_text()
    for var in ("SUBTITLER_HF_MODELS_DIR", "SUBTITLER_GGUF_DIR",
                "SUBTITLER_DOWNLOADS_DIR", "BACKEND_URL"):
        assert var in tpl, f"{var} must be spelled out somewhere to copy from"
    # .env picks settings, not compose files or compose profiles
    for var in ("COMPOSE_PROFILES", "COMPOSE_FILE", "COMPOSE_PROJECT_NAME"):
        assert var not in tpl, f"{var} would make .env a compose launcher, not a setting"
    assert len([ln for ln in tpl.splitlines() if ln.strip()]) <= 16, \
        "an env file that needs a essay per setting is a README in disguise"
    assert not any(p in base for p in ("/home/laurent", "/home/paseo")), \
        "a host path in a committed compose file is how the next machine stops working"
    # an uncommented absolute path would be some other machine's home
    uncommented = [ln for ln in tpl.splitlines()
                   if re.match(r"\s*SUBTITLER_(HF_MODELS_DIR|GGUF_DIR)=", ln)]
    assert not uncommented, f"{uncommented} hardcodes one machine's home"


def test_the_llama_service_command_starts_at_the_flags():
    """ghcr.io/ggml-org/llama.cpp:server has llama-server as its entrypoint, so
    repeating it is `error: invalid argument: llama-server` and an exited container."""
    base = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    cmd = base["services"]["llama"]["command"]
    assert cmd[0].startswith("-"), f"{cmd[0]!r} would be passed as an argument"
    assert not any(k in base["services"]["llama"] for k in ("healthcheck",)), \
        "the image has no curl: that healthcheck only reports false trouble"


def test_the_translator_address_is_the_compose_service():
    """config.py's default has to be the service docker-compose.yml names, or a plain
    `docker compose up` reaches nothing."""

    from subtitler.config import BACKEND_URL

    base = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    host, _, port = BACKEND_URL.rsplit("//", 1)[-1].partition(":")
    assert host in base["services"], f"{BACKEND_URL} names no service"
    published = base["services"][host]["ports"][0]
    assert published.split(":")[1] == port, f"{published} does not listen on :{port}"
    assert BACKEND_URL == "http://llama:9931", "llama.cpp's own default port"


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
    # gguf.py's default is package-relative: wherever the image puts the package is
    # where the GGUFs have to be, so hardcoding a mount path here breaks an image
    # that "has" the weights but reports none of them.
    workdir = [ln.split()[-1] for ln in DOCKERFILE.splitlines() if ln.startswith("WORKDIR ")]
    assert workdir, "the image installs the package under a known WORKDIR"
    target = f"{workdir[0]}/models/hy-mt3"
    assert any(v.endswith(f":{target}:ro") for v in app["volumes"]), \
        f"the GGUFs must mount at {target}, where gguf.py looks by default"


def test_override_template_leaves_the_runtime_proxy_active():
    """The container downloads whisper + NLLB weights at run time, not build time."""
    tpl = (ROOT / "docker-compose.override.tpl.yml").read_text()
    env = tpl.split("environment:", 1)[1].split("volumes:", 1)[0]
    active = [line for line in env.splitlines() if not line.strip().startswith("#")]
    assert any("HTTP_PROXY=" in line for line in active), \
        "a commented-out proxy is how fr/zh jobs end up failing on model downloads"


def test_the_image_never_builds_a_package_from_source():
    """Everything in requirements.txt ships a manylinux wheel, so uv dropping to an
    sdist means something is wrong (a UV_EXCLUDE_NEWER older than the pins is the usual
    cause) and the meson/gcc that follows wastes ten minutes blaming Python.h.
    --no-build makes uv name the package that has no wheel instead."""
    assert "uv pip install --no-build -r requirements.txt" in DOCKERFILE, \
        "a wheel-only image, and a fast failure if a dep has none"


def test_the_override_template_does_not_free_the_package_dates():
    """A UV_EXCLUDE_NEWER older than the pins (transformers 5.27 was uploaded
    2026-12-07) makes the dependency set unsatisfiable: uv answers
    `only transformers<=5.13.0 is available`, or falls back to an sdist and dies in
    meson. The template must not set it, and must say what to use instead."""
    tpl = (ROOT / "docker-compose.override.tpl.yml").read_text()
    assert "UV_EXCLUDE_NEWER=" not in tpl, "a cutoff older than the pins breaks the build"
    assert "UV_EXCLUDE_NEWER_PACKAGE" in tpl, "the per-package escape hatch, documented"
