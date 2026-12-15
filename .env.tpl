# Copy to .env and edit: docker compose reads it, the CLI on the host does not
# (export the same names, see README "Run without Docker").

# Which GGUF the translator container loads: `subtitler mt list` prints the names.
LLAMA_MODEL=Hy-MT3-30B-A3B-Q4_K_M.gguf

# Where the weights live, if not ~/models/subtitler. Use ~ or an absolute path,
# never another machine's /home/<name>.
#SUBTITLER_HF_MODELS_DIR=~/models/subtitler/hf
#SUBTITLER_MT_MODELS_DIR=~/models/subtitler/hy-mt3
#SUBTITLER_DOWNLOADS_DIR=~/downloads/ai   # the folder the container sees as ~/downloads

# Set only for a translator somewhere other than the llama service in
# docker-compose.yml: another machine, another port.
#BACKEND_URL=http://192.168.2.9:9931
