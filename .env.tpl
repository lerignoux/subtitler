# Copy to .env and edit: docker compose reads it, and the CLI on the host does not
# (export the same names, see README "Run without Docker").

# The translator: hy-mt3 (a llama.cpp container compose starts) or qwen (in the app,
# no extra container). MT_BACKEND alone decides whether that container starts.
MT_BACKEND=hy-mt3

# Which GGUF that container loads: `subtitler mt list` prints the names, and the same
# names work in `subtitler mt get 30b`.
HY_MT3_FILE=Hy-MT3-30B-A3B-Q4_K_M.gguf

# Where the weights live on this machine, if not ~/models/subtitler. Use an absolute
# path or ~/something — never another machine's /home/<name>.
#SUBTITLER_HF_MODELS_DIR=~/models/subtitler/hf
#SUBTITLER_MT_MODELS_DIR=~/models/subtitler/hy-mt3
#SUBTITLER_DOWNLOADS_DIR=~/downloads/ai   # the folder the container sees as ~/downloads

# An endpoint of your own instead of the container compose starts: another machine,
# another port, or vLLM.
#SUBTITLER_MT_SERVER=http://192.168.2.9:8080
