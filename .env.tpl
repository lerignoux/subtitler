# Host paths the containers mount, and nothing else belongs in here: copy this
# file to .env (gitignored) and edit the two paths. `docker compose` reads .env
# from this directory for its own variable interpolation, so the same file feeds
# docker-compose.yml, docker-compose.override.yml and docker-compose.mt.yml. The
# CLI on the host does not read it: export the same two names (see README).
# (This file used to be `HOST=http://localhost` for the nginx/api/app stack that
# docker-compose.yml no longer describes.)
#
# Both directories are created on first use; the weights in them are downloaded
# by the container (or by `subtitler mt get` on the host), never baked into the
# image. `subtitler info` on the host prints the same two paths.

# The Hy-MT3 GGUFs the llama.cpp container serves (subtitler mt get 7b|30b).
# Mounted read-only into that container as /models.
SUBTITLER_MT_MODELS_DIR=/home/paseo/models/subtitler/hy-mt3

# HF_HOME inside the app container: whisper and Cohere Transcribe weights, and
# the in-process Qwen translator. Writable, so a first run can download.
SUBTITLER_HF_MODELS_DIR=/home/paseo/models/subtitler/hf

# Which GGUF file that service loads, from the names `subtitler mt list` prints:
# Hy-MT3-7B-Q4_K_M.gguf (5.1 GB) or Hy-MT3-30B-A3B-Q4_K_M.gguf (19.5 GB).
HY_MT3_FILE=Hy-MT3-30B-A3B-Q4_K_M.gguf
