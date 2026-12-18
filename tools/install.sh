#!/usr/bin/env bash
# Install subtitler: ffmpeg + fonts + python venv + deps. One dependency list, and it
# needs a GPU: the STT engine is only accurate enough in bf16 on one.
set -euo pipefail
# paths below are relative to the repo: run it as ./tools/install.sh from anywhere
cd "$(dirname "$0")/.."

SUDO=""
if [[ $EUID -ne 0 ]] && command -v sudo >/dev/null; then SUDO="sudo"; fi

echo "==> system packages (ffmpeg + CJK fonts)"
if command -v apt-get >/dev/null; then
  $SUDO apt-get update -qq
  $SUDO apt-get install -y ffmpeg fonts-dejavu-core fonts-noto-cjk
elif command -v dnf >/dev/null; then
  $SUDO dnf install -y ffmpeg dejavu-sans-fonts google-noto-sans-cjk-fonts
elif command -v brew >/dev/null; then
  brew install ffmpeg
else
  echo "!! install ffmpeg manually, then re-run"
fi

echo "==> python venv"
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -q --upgrade pip

echo "==> subtitler"
pip install -r requirements.txt
pip install -e .

echo "==> GPU check"
if command -v nvidia-smi >/dev/null; then nvidia-smi -L || true; else echo "no nvidia-smi: this project needs a GPU"; fi

echo "==> ffmpeg.wasm (browser side)"
./tools/fetch_wasm.sh

cat <<'EOF'

done. usage:
  source .venv/bin/activate
  subtitler info
  subtitler video.mp4 -s en -f srt,vtt
  subtitler video.mkv --burn -s zh
  subtitler serve --port 8765      # web UI on http://127.0.0.1:8765
  ./tests/run.sh                   # test suites
EOF
