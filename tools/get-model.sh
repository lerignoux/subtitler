#!/usr/bin/env bash
# Fetch a translator GGUF into the folder the llama service mounts.
#
# The names and the file come from subtitler/gguf.py, which is what keeps this in step
# with the LLAMA_MODEL the compose file starts.
#
#   ./tools/get-model.sh 30b
#   ./tools/get-model.sh 7b /tmp/trial
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || PY=python3

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  "$PY" - <<'EOF'
import subtitler.gguf as g
print("usage: tools/get-model.sh NAME [DEST]")
print("names:")
for name in g.MODELS:
    print(" ", g.summary(name))
print("into:", g.models_dir(), "(SUBTITLER_GGUF_DIR)")
EOF
  exit 0
fi

# the command is printed before it runs: the download is 20 GB and goes through a proxy
cmd=$("$PY" -c 'import sys, pathlib, subtitler.gguf as g; print(" ".join(g.download(sys.argv[1], pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None)))' "$@")
echo "$cmd"
exec $cmd
