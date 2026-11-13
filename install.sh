#!/usr/bin/env bash
# Install subtitler: ffmpeg + fonts + python venv + deps.
#   ./install.sh            # STT only (fr/zh/en subtitles when audio is fr/zh/en)
#   ./install.sh --translate# also install NLLB translation (fr<->zh<->en, ja/es -> fr/zh/en)
set -euo pipefail

WITH_TRANSLATE=0
[[ "${1:-}" == "--translate" ]] && WITH_TRANSLATE=1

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
if [[ $WITH_TRANSLATE == 1 ]]; then
  pip install -e ".[translate]"
else
  pip install -e .
fi

echo "==> GPU check"
if command -v nvidia-smi >/dev/null; then nvidia-smi -L || true; else echo "no nvidia-smi (will fall back to CPU/int8)"; fi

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
