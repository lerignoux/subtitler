# Copy to .env and edit: docker compose reads it, and the CLI on the host does not
# (export the same names, see README "Run without Docker").

# Which GGUF the translator container loads: `subtitler mt list` prints the names, and
# the same names work in `subtitler mt get 30b`.
LLAMA_MODEL=Hy-MT3-30B-A3B-Q4_K_M.gguf

# Where the weights live on this machine, if not ~/models/subtitler. Use an absolute
# path or ~/something — never another machine's /home/<name>.
#SUBTITLER_HF_MODELS_DIR=~/models/subtitler/hf
#SUBTITLER_MT_MODELS_DIR=~/models/subtitler/hy-mt3
#SUBTITLER_DOWNLOADS_DIR=~/downloads/ai   # the folder the container sees as ~/downloads

# The app calls the translator over HTTP; the default is the container in
# docker-compose.yml, at http://llama:9931. Set this only for a llama.cpp somewhere
# else: another machine, another port.
#BACKEND_URL=http://192.168.2.9:9931
