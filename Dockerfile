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
COPY requirements.txt requirements-translate.txt pyproject.toml README.md ./
COPY subtitler/ ./subtitler/

ARG WITH_TRANSLATE=1
RUN --mount=type=cache,target=/root/.cache/uv uv pip install -r requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv if [ "$WITH_TRANSLATE" = "1" ]; then \
      uv pip install -r requirements-translate.txt; \
    fi
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps -e .

COPY web/ ./web/
COPY tools/ ./tools/

# ffmpeg.wasm for the browser (31MB). Skipped when web/vendor is already on disk.
RUN if [ ! -f web/vendor/ffmpeg/core/dist/esm/ffmpeg-core.wasm ]; then ./tools/fetch_wasm.sh; fi

# torch ships the libcudnn / libcublas that ctranslate2 needs for CUDA STT.
ENV LD_LIBRARY_PATH=/app/.venv/lib/python3.12/site-packages/torch/lib
ENV HF_HOME=/app/models \
    SUBTITLER_HOST=0.0.0.0 \
    SUBTITLER_PORT=80 \
    SUBTITLER_JOBS_DIR=/app/jobs

EXPOSE 80
CMD ["uvicorn", "subtitler.api:app", "--host", "0.0.0.0", "--port", "80"]
