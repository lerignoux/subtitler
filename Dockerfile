FROM python:3.12-slim
LABEL authors="Laurent Erignoux lerignoux@gmail.com"

#   docker build -t lerignoux/subtitler .
#   docker compose build --no-cache subtitler    # a dependency changed
#
# Build args are all optional and listed in docker-compose.override.tpl.yml.

ARG DEBIAN_FRONTEND=noninteractive
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG UV_DEFAULT_INDEX
# uv's default link mode fills the overlay filesystem
ENV UV_LINK_MODE=copy

# ffmpeg        the server's own: probe, extract audio, burn, mux
# libquadmath0  ffmpeg is linked against it; without it ffprobe dies at once
# fonts-noto-cjk  libass asks fontconfig for a font that can spell zh/ja/ko
# curl          tools/fetch_wasm.sh
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg curl libquadmath0 fonts-dejavu-core fonts-noto-cjk \
 && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir --upgrade pip uv
RUN mkdir -p /app && uv venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH

WORKDIR /app/subtitler

# dependencies first: editing subtitler/ must not rebuild the 6 GB of torch
COPY requirements.txt pyproject.toml README.md ./

# torch and torchaudio come from ONE index, not PyPI: torchaudio on PyPI declares no
# torch, so a resolver pairs wheels built for different CUDA lines, and
# libtorchaudio.so fails to load several gigabytes into a job.
# Another GPU line: --build-arg TORCH_INDEX=.../whl/cu130, TORCH_VERSION matching
# the pins in requirements.txt.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
ARG TORCH_VERSION=2.11.0
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --index-url ${TORCH_INDEX} "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}"

# --no-build: every dependency ships a manylinux wheel, so uv dropping to an sdist
# means something is wrong (a UV_EXCLUDE_NEWER older than the pins, usually).
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-build -r requirements.txt

# What the image used to discover at click time: torchaudio's native library is only
# dlopened when the aligner runs, and the decoders only when a file reaches them.
RUN python -c "import importlib.metadata as m; print('torch', m.version('torch'), '| torchaudio', m.version('torchaudio'), '| soundfile', m.version('soundfile'), '| soxr', m.version('soxr'))" && \
    python -c "import torch, torchaudio, soundfile, soxr; from torchaudio.functional import forced_align, merge_tokens; print('stt deps: torch', torch.__version__, '+ torchaudio', torchaudio.__version__, '+ the aligner and both decoders load')"

# the model type transformers dispatches on has to be in the image, not merely in the
# README: a listed engine that cannot run fails here instead of three steps into a job
RUN python -c "import transformers; \
from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES as M; \
assert 'cohere_asr_v2' in M, M; print('stt engine cohere_asr_v2 on transformers', transformers.__version__)"

# DEBUG=1: pytest, httpx and pyyaml, so the suite runs in the image
#   docker compose exec subtitler python -m pytest tests
ARG DEBUG=0
RUN --mount=type=cache,target=/root/.cache/uv if [ "$DEBUG" = "1" ]; then \
      uv pip install -e ".[test]"; \
    fi

COPY subtitler/ ./subtitler/
COPY tests/ ./tests/
COPY app/ ./app/
COPY tools/ ./tools/
# --no-deps: requirements.txt is installed already. The import is the one check a
# requirements file cannot make for itself.
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps -e . && \
    python -c "import subtitler.api, subtitler.gguf, subtitler.pipeline, subtitler.transcribe, subtitler.translate; print('the app imports: every dependency requirements.txt names')"

# the browser fetches ffmpeg.wasm from a CDN at run time; this local copy is only for
# offline runs. WITH_FFMPEG=0 skips it.
ARG WITH_FFMPEG=1
RUN if [ "$WITH_FFMPEG" = "1" ] && [ ! -f app/vendor/ffmpeg/core/dist/esm/ffmpeg-core.wasm ]; then \
      ./tools/fetch_wasm.sh; \
    fi

# torch's CUDA build ships the nvidia libraries itself, inside the wheel it installs
# into; the loader only sees them if the directory is on its path. Both layouts in one
# line: the manylinux `nvidia/` tree, and the .so files a torch/lib wheel carries.
# /usr/local/cuda/lib64 is the host's own CUDA toolkit, bind mounted by the compose
# file (see README: a GPU without a cuBLAS runs the STT on the CPU).
ENV LD_LIBRARY_PATH=/app/.venv/lib64/python3.12/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.12/site-packages/torch/lib:/usr/local/cuda/lib64
ENV HF_HOME=/app/models \
    SUBTITLER_JOBS_DIR=/app/jobs

EXPOSE 80
CMD ["uvicorn", "subtitler.api:app", "--host", "0.0.0.0", "--port", "80"]
