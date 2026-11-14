#!/usr/bin/env bash
# Docker smoke test: build the image, start it, check the endpoints a browser needs.
# Set SMOKE_TRANSCRIBE=1 to also run a real transcription (downloads a whisper model).
set -euo pipefail
cd "$(dirname "$0")/.."

COMPOSE=${COMPOSE:-"docker compose"}
PORT=${PORT:-8765}
URL=http://127.0.0.1:$PORT

echo "==> build"
$COMPOSE build

echo "==> up"
$COMPOSE up -d

cleanup() { $COMPOSE down; }
trap cleanup EXIT

echo "==> wait for /api/health"
for _ in $(seq 1 30); do
  curl -fsS "$URL/api/health" >/dev/null 2>&1 && break
  sleep 2
done
curl -fsS "$URL/api/health" | python3 -c '
import json, sys
h = json.load(sys.stdin)
print("device:", h["device"], "| wasm:", h["wasm"], "| fonts:", h["fonts"])
if not h["ffmpeg"]["ok"]:
    sys.exit("ffmpeg broken in the image: " + h["ffmpeg"]["error"])
cuda = h.get("cuda", {"ok": True, "reason": ""})
if not cuda["ok"]:
    print("  cuda off:", cuda["reason"])
'

echo "==> static assets"
for path in / /app.js /ffmpeg-ops.js /ffmpeg-client.js /style.css \
            /vendor/ffmpeg/core/dist/esm/ffmpeg-core.js \
            /vendor/ffmpeg/core/dist/esm/ffmpeg-core.wasm \
            /vendor/ffmpeg/ffmpeg/dist/esm/worker.js; do
  code=$(curl -fsS -o /dev/null -w '%{http_code}' "$URL$path")
  echo "  $code $path"
  [ "$code" = 200 ] || exit 1
done

echo "==> font endpoint"
code=$(curl -fsS -o /dev/null -w '%{http_code}' "$URL/api/font?lang=zh")
echo "  $code /api/font?lang=zh (200 = a CJK font is installed)"

if [ "${SMOKE_TRANSCRIBE:-0}" = 1 ]; then
  echo "==> transcription (model ${SMOKE_MODEL:-small}, downloads weights on first run)"
  ffmpeg -y -loglevel error -f lavfi -i "sine=frequency=440:duration=3" /tmp/subtitler-smoke.wav
  job=$(curl -fsS -F "file=@/tmp/subtitler-smoke.wav" -F "model=${SMOKE_MODEL:-small}" \
        -F "formats=srt" "$URL/api/transcribe" | python3 -c 'import json,sys; print(json.load(sys.stdin)["job_id"])')
  for _ in $(seq 1 120); do
    status=$(curl -fsS "$URL/api/jobs/$job" | python3 -c 'import json,sys; print(json.load(sys.stdin)["status"])')
    [ "$status" = done ] && break
    [ "$status" = error ] && { curl -fsS "$URL/api/jobs/$job"; exit 1; }
    sleep 2
  done
  curl -fsS "$URL/api/jobs/$job" | python3 -c 'import json,sys; print(json.load(sys.stdin)["download"])'
  echo "==> srt"
  curl -fsS "$URL/api/jobs/$job/file/srt" | head -5
fi

echo "==> smoke ok"
