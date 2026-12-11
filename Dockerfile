# subtitler: this one file is the whole build. No base image to pull, no second
# requirements file: everything the service runs on is installed below, in the order a
# rebuild wants them.
#
#   docker compose up -d --build      # the app and the Hy-MT3 translator
#   docker build -t lerignoux/subtitler .        # just this image
#   docker compose build --no-cache subtitler    # a dependency changed
#   docker compose up -d --force-recreate        # the new image is not the running one
#
# Build args are listed in docker-compose.override.tpl.yml, and are all optional:
#
#   HTTP_PROXY / HTTPS_PROXY   the network to build through: apt, pip and the wasm
#                              download all need it on this machine
#   UV_DEFAULT_INDEX           a PyPI mirror, when PyPI itself is slower or blocked
#   TORCH_INDEX                the CUDA line the torch/torchaudio pair comes from
#   TORCH_VERSION              that pair's version: it must equal the pin in
#                              requirements.txt, and a test says whether it does
#   WITH_COHERE_MAIN=1         transformers from git main, for an STT engine newer than
#                              the 5.27 release that has the one this app runs
#   DEBUG=1                    pytest, httpx and pyyaml, so the suite runs in here:
#                              docker compose exec subtitler python -m pytest tests
#
# Every `python -c` below is a question the UI asked once, three steps into a job,
# because the build had not asked it. They are the reason a broken image fails here
# instead of reporting success and then nothing. Read the log before reaching for
# --no-cache:
#
#   docker compose build --no-cache subtitler 2>&1 | tail -40

FROM python:3.12-slim
LABEL authors="Laurent Erignoux lerignoux@gmail.com"

ARG DEBIAN_FRONTEND=noninteractive
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG UV_DEFAULT_INDEX
# Hard links, not copies: uv's default is wasteful on an overlay filesystem, and
# `Failed to copy ... No space left on device` is what it runs into.
ENV UV_LINK_MODE=copy

# What apt is for:
#   ffmpeg          the server's own ffmpeg: probes a file, extracts 16 kHz mono audio
#                   for a --server job, and burns or muxes for the CLI. The browser has
#                   its own ffmpeg.wasm, but the server still needs these for its own.
#   libquadmath0    ffmpeg's libraries are linked against it and the slim image has
#                   none: ffprobe: error while loading shared libraries:
#                   libquadmath.so.0 — every job dies at the first ffprobe.
#   fonts-dejavu,
#   fonts-noto-cjk  --burn draws captions with libass, which asks fontconfig for a font
#                   that can spell the language. Noto CJK is what zh/ja/ko need; without
#                   it the burn "succeeds" with empty boxes.
#   curl            tools/fetch_wasm.sh, and nothing else.
#
# No compiler and no cmake: the python dependencies below install from wheels only
# (--no-build), so a source build here is a symptom — a UV_EXCLUDE_NEWER older than the
# pins, usually — and gcc would only spend ten minutes failing to explain it.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg curl libquadmath0 fonts-dejavu-core fonts-noto-cjk \
 && rm -rf /var/lib/apt/lists/*

# The venv the service runs in, and uv to build it: uv is what honours
# UV_DEFAULT_INDEX, resolves in seconds, and reports a missing wheel clearly.
RUN python -m pip install --no-cache-dir --upgrade pip uv
RUN mkdir -p /app && uv venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH

WORKDIR /app/subtitler

# Only the dependency files first: editing subtitler/ must not rebuild the 6 GB of
# torch underneath it. Requirements are the only layer that changes with them.
COPY requirements.txt pyproject.toml README.md ./

# The torch/torchaudio pair has to come from ONE index, and not from PyPI: torchaudio on
# PyPI declares no torch at all, so a resolver pairs wheels built for different CUDA
# lines. torch 2.11 on PyPI is the cu130 build, and a torchaudio built for another line
# dies at call time with
#   Could not load this library: .../torchaudio/lib/libtorchaudio.so
# which is the STT engine's word aligner — several gigabytes into a job.
#
# cu128 is the line these machines run on. Another one: --build-arg
# TORCH_INDEX=https://download.pytorch.org/whl/cu130, and keep TORCH_VERSION identical
# to the torch/torchaudio pins in requirements.txt.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
ARG TORCH_VERSION=2.11.0
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --index-url ${TORCH_INDEX} "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}"

# The rest, from the one requirements.txt. --no-build: every dependency ships a
# manylinux wheel, so uv dropping to an sdist means something is wrong, and it fails
# here naming the package instead of building one all night.
#
# This is also the STT engine: the model type transformers dispatches on is
# `cohere_asr_v2`, transformers 5.27.0 is the release that has it (it was on git main
# when this project started, and it has since shipped), and the translator, the Qwen
# chat model, is in the same file. There is no CPU-only variant to install: the image
# always gets the CUDA build of torch.
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-build -r requirements.txt

# What the image used to discover at click time. torchaudio's native library is only
# dlopened when the aligner runs, and the audio decoders are only loaded when a file is
# handed to them — so the build asks, and names what it installed first, because the
# version line is the useful part when one of them cannot be loaded at all.
RUN python -c "import importlib.metadata as m; print('torch', m.version('torch'), '| torchaudio', m.version('torchaudio'), '| soundfile', m.version('soundfile'), '| soxr', m.version('soxr'))" && \
    python -c "import torch, torchaudio, soundfile, soxr; from torchaudio.functional import forced_align, merge_tokens; print('stt deps: torch', torch.__version__, '+ torchaudio', torchaudio.__version__, '+ the aligner and both decoders load')"

# WITH_COHERE_MAIN=1 is the opt-in for an STT model newer than that 5.27 release. Its
# steps are chained with && on purpose: a build that cannot get git must fail, not
# quietly keep the release the way the layer that `;`-separated these did.
#
# The probe after it runs either way: it asks transformers whether the model class is
# really there, so an image that lists Cohere Engines but cannot build one fails the
# build instead of surfacing three steps later in the UI.
ARG WITH_COHERE_MAIN=0
RUN --mount=type=cache,target=/root/.cache/uv set -e; \
    if [ "$WITH_COHERE_MAIN" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends git ca-certificates && \
      uv pip install --no-deps "transformers @ git+https://github.com/huggingface/transformers"; \
      apt-get purge -y git; rm -rf /var/lib/apt/lists/*; \
    fi; \
    python -c "import transformers; \
from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES as M; \
assert 'cohere_asr_v2' in M, M; print('stt engine cohere_asr_v2 on transformers', transformers.__version__)"

# DEBUG=1 puts the suite's own imports in the image, so the tests can run inside it:
#   docker compose exec subtitler python -m pytest tests
# pyyaml is not optional: the suite reads docker-compose.yml.
ARG DEBUG=0
RUN --mount=type=cache,target=/root/.cache/uv if [ "$DEBUG" = "1" ]; then \
      uv pip install pytest httpx pyyaml; \
    fi

# The code, once the dependencies are in place: --no-deps because the app's own
# requirements are already installed, and `-e` because this is the copy the service
# runs from. Then the one check a requirements file cannot make for itself: the app
# importing every third-party name it has — fastapi, uvicorn, huggingface_hub, torch,
# torchaudio, transformers. A missing one is an ImportError at click time otherwise.
COPY subtitler/ ./subtitler/
COPY tests/ ./tests/
COPY web/ ./web/
COPY tools/ ./tools/
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps -e . && \
    python -c "import subtitler.api, subtitler.cli, subtitler.mt, subtitler.pipeline, subtitler.transcribe, subtitler.translate; print('the app imports: every dependency requirements.txt names')"

# ffmpeg.wasm for the browser (31MB), served from here so the app needs no CDN. Skipped
# when web/vendor is already on disk, which is what a checkout has.
RUN if [ ! -f web/vendor/ffmpeg/core/dist/esm/ffmpeg-core.wasm ]; then ./tools/fetch_wasm.sh; fi

# Where uv put the nvidia wheels: torch's own CUDA libraries, which a venv install does
# not add to the loader path on its own. The cublas directory, not the torch one: a
# torch >= 2.15 wheel carries libcublas.so.13, and this image's torch is CUDA 12.
ENV LD_LIBRARY_PATH=/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib
ENV HF_HOME=/app/models \
    SUBTITLER_HOST=0.0.0.0 \
    SUBTITLER_PORT=80 \
    SUBTITLER_JOBS_DIR=/app/jobs

EXPOSE 80
CMD ["uvicorn", "subtitler.api:app", "--host", "0.0.0.0", "--port", "80"]
