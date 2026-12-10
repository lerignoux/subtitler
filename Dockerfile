# subtitler service image, same layout as the family-ai services.
#
# The `base` stage mirrors the family-ai base image. Reuse that one instead:
#   docker build --build-arg BASE_IMAGE=lerignoux/base-ai-service -t subtitler .
# Build it standalone:
#   docker build -t lerignoux/subtitler .

ARG BASE_IMAGE=python:3.12-slim

FROM ${BASE_IMAGE} AS base
LABEL authors="Laurent Erignoux lerignoux@gmail.com"

ARG DEBIAN_FRONTEND=noninteractive
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG UV_DEFAULT_INDEX
ENV UV_LINK_MODE=copy

# No BuildKit cache mounts: `sharing=` is docker-only and podman chokes on it.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg curl libquadmath0 fonts-dejavu-core fonts-noto-cjk \
 && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip uv wheel
RUN mkdir /app && uv venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH

FROM base AS subtitler

WORKDIR /app/subtitler

COPY requirements.txt pyproject.toml README.md ./
COPY subtitler/ ./subtitler/
COPY tests/ ./tests/

# One requirements.txt: STT, torch/cuBLAS and the translator are all in, because a CPU
# whisper is not accurate enough for the languages this project exists for.

# The Cohere Transcribe 2 STT models need the model type `cohere_asr_v2`, and
# transformers 5.27.0 is the release that has it: it was on git main when this project
# started, and it has since shipped, so the release install in requirements.txt *is*
# the Cohere build. No git (this image's network cannot even apt-install it:
# "Unable to locate package git"), no --no-deps, no second transformers to fight with
# the first.
#
# WITH_COHERE_MAIN=1 is the opt-in for a Cohere model that has not been released yet.
# Its steps are chained with && on purpose: a build that cannot get git must fail, not
# quietly keep the release the way the layer that `;`-separated these did.
#
# The probe at the bottom of this layer runs either way: it asks transformers whether
# the model class is really there, so an image that lists Cohere Engines but cannot
# build one fails the build instead of surfacing three steps later in the UI.
#
# DEBUG=1 adds the test dependencies (pytest, httpx and pyyaml, which the tests import
# to read the compose file), so the suite runs inside the image:
#   docker compose exec subtitler python -m pytest tests
ARG WITH_COHERE_MAIN=0
ARG DEBUG=0
# The torch/torchaudio pair has to come from ONE index, and not from PyPI: torchaudio
# on PyPI declares no torch at all, so a resolver pairs wheels built for different CUDA
# lines. torch 2.11 on PyPI is the cu130 build, and a torchaudio built for another line
# dies at call time with
#   Could not load this library: .../torchaudio/lib/libtorchaudio.so
# which is the Cohere Engines' word aligner -- several GB into a job.
#
# cu128 is the variant here because ctranslate2 loads libcublas.so.12 by name (see the
# LD_LIBRARY_PATH at the bottom). Another CUDA line: --build-arg
# TORCH_INDEX=https://download.pytorch.org/whl/cu130, and keep TORCH_VERSION
# identical to the torch/torchaudio pins in requirements.txt.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
ARG TORCH_VERSION=2.11.0
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --index-url ${TORCH_INDEX} "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}"
# --no-build: everything here ships a wheel, and a source build is what a stale
# UV_EXCLUDE_NEWER turns this into (uv cannot find the wheel it wants and falls back to
# an sdist, then meson and gcc spend ten minutes failing). A wheel-only image fails
# fast instead, with uv naming the package that has no wheel.
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-build -r requirements.txt

# What the image used to discover at click time: torchaudio's native library is only
# dlopened when the aligner runs. A broken environment is worse than a failing build.
RUN python -c "import importlib.metadata as m; print('torch', m.version('torch'), '| torchaudio', m.version('torchaudio'), '| soundfile', m.version('soundfile'), '| soxr', m.version('soxr'))" && \
    python -c "import torch, torchaudio, soundfile, soxr; from torchaudio.functional import forced_align, merge_tokens; print('stt deps: torch', torch.__version__, '+ torchaudio', torchaudio.__version__, '+ the aligner and both decoders load')"
RUN --mount=type=cache,target=/root/.cache/uv set -e; \
    if [ "$WITH_COHERE_MAIN" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends git ca-certificates && \
      uv pip install --no-deps "transformers @ git+https://github.com/huggingface/transformers"; \
      apt-get purge -y git; rm -rf /var/lib/apt/lists/*; \
    fi; \
    python -c "import transformers; \
from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES as M; \
assert 'cohere_asr_v2' in M, M; print('cohere_asr_v2 on transformers', transformers.__version__)"

RUN --mount=type=cache,target=/root/.cache/uv if [ "$DEBUG" = "1" ]; then \
      uv pip install pytest httpx pyyaml; \
    fi
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps -e .

COPY web/ ./web/
COPY tools/ ./tools/

# ffmpeg.wasm for the browser (31MB). Skipped when web/vendor is already on disk.
RUN if [ ! -f web/vendor/ffmpeg/core/dist/esm/ffmpeg-core.wasm ]; then ./tools/fetch_wasm.sh; fi

# Where uv pip put the nvidia wheels. torch >= 2.15 ships CUDA 13 (libcublas.so.13),
# the wrong soname for ctranslate2, so cuBLAS 12 comes from requirements.txt.
ENV LD_LIBRARY_PATH=/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib
ENV HF_HOME=/app/models \
    SUBTITLER_HOST=0.0.0.0 \
    SUBTITLER_PORT=80 \
    SUBTITLER_JOBS_DIR=/app/jobs

EXPOSE 80
CMD ["uvicorn", "subtitler.api:app", "--host", "0.0.0.0", "--port", "80"]
