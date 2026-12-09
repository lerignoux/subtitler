# Copy to .env (gitignored) and edit. `docker compose` reads .env from this
# directory, so one file says what the containers mount and which translator the
# pipeline uses. The CLI on the host does not read it: export the same names
# (see README "Run without Docker").

# Which translator backend the app container uses:
#   hy-mt3  llama.cpp serving a Hy-MT3 GGUF, started by `docker compose up`
#   qwen    the chat model installed in the image, no extra container
# COMPOSE_PROFILES below must say the same word as the backend to start its
# service; leave it empty to never start a translator container.
MT_BACKEND=hy-mt3
COMPOSE_PROFILES=hy-mt3

# Which GGUF that container loads, as `subtitler mt list` prints them:
#   Hy-MT3-7B-Q4_K_M.gguf (5.1 GB) | Hy-MT3-30B-A3B-Q4_K_M.gguf (19.5 GB)
HY_MT3_FILE=Hy-MT3-30B-A3B-Q4_K_M.gguf

# Where the weights live on THIS machine, mounted into the containers:
#   ~/models/subtitler/hf       whisper + Cohere Transcribe weights, and the in-process Qwen (HF_HOME)
#   ~/models/subtitler/hy-mt3   the Hy-MT3 GGUFs (subtitler mt get 7b|30b)
# Both lines are commented out to use those defaults, which use ~ — the home of
# whoever runs compose. Uncomment only to put them somewhere else, and then use an
# absolute path or a ~-prefixed one: a path copied from another machine
# (/home/someone/…) makes every container fail with `statfs … no such file`.
# SUBTITLER_HF_MODELS_DIR=~/models/subtitler/hf
# SUBTITLER_MT_MODELS_DIR=~/models/subtitler/hy-mt3

# An endpoint of your own wins over MT_BACKEND: another machine, another port, or
# vLLM. Leave empty to use the backend name.
# SUBTITLER_MT_SERVER=http://192.168.2.9:8080
