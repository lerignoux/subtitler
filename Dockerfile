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

# STT deps first (fast layer), then the optional fr/zh translation deps (torch is heavy).
COPY requirements.txt requirements-gpu.txt requirements-translate.txt pyproject.toml README.md ./
COPY subtitler/ ./subtitler/

# WITH_GPU=1 installs cuBLAS 12 (~600MB wheel): ctranslate2 dlopen()s libcublas.so.12
# for CUDA STT and a slim image has nothing providing it.
ARG WITH_GPU=1
ARG WITH_TRANSLATE=1
# The Cohere Transcribe 2 STT models load with transformers, and cohere_asr_v2 exists
# on transformers main only — no release has it, so main is what gets installed here.
# --no-deps is what keeps main from pulling its own torch over the pinned
# torch/torchaudio pair; git is needed for this layer only (the base image ships none)
# and is removed again. WITH_COHERE_MAIN=0 stays on the release build, which lists the
# Cohere Engines but answers with what to install when asked to run one.
ARG WITH_COHERE_MAIN=1
RUN --mount=type=cache,target=/root/.cache/uv uv pip install -r requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv if [ "$WITH_GPU" = "1" ]; then \
      uv pip install -r requirements-gpu.txt; \
    fi
RUN --mount=type=cache,target=/root/.cache/uv if [ "$WITH_TRANSLATE" = "1" ]; then \
      if [ "$WITH_GPU" = "1" ]; then \
        uv pip install -r requirements-translate.txt; \
      else \
        uv pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio; \
        uv pip install -r requirements-translate.txt; \
      fi; \
      if [ "$WITH_COHERE_MAIN" = "1" ]; then \
        apt-get update && apt-get install -y --no-install-recommends git ca-certificates; \
        uv pip install --no-deps "transformers @ git+https://github.com/huggingface/transformers"; \
        apt-get purge -y git && rm -rf /var/lib/apt/lists/*; \
        python -c "import transformers; \
from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES as M; \
assert 'cohere_asr_v2' in M, M; print('cohere_asr_v2 on transformers', transformers.__version__)"; \
      fi; \
    fi
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps -e .

COPY web/ ./web/
COPY tools/ ./tools/

# ffmpeg.wasm for the browser (31MB). Skipped when web/vendor is already on disk.
RUN if [ ! -f web/vendor/ffmpeg/core/dist/esm/ffmpeg-core.wasm ]; then ./tools/fetch_wasm.sh; fi

# Where uv pip put the nvidia wheels. torch >= 2.15 ships CUDA 13 (libcublas.so.13),
# the wrong soname for ctranslate2, so cuBLAS 12 must come from requirements-gpu.txt.
ENV LD_LIBRARY_PATH=/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib
ENV HF_HOME=/app/models \
    SUBTITLER_HOST=0.0.0.0 \
    SUBTITLER_PORT=80 \
    SUBTITLER_JOBS_DIR=/app/jobs

EXPOSE 80
CMD ["uvicorn", "subtitler.api:app", "--host", "0.0.0.0", "--port", "80"]
