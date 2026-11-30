# 🎬 Subtitler

Local video/audio → subtitles. Upload to your own server for speech-to-text,
then do the video work **in the browser** with FFmpeg.wasm.

```
┌──────────────────────────┐   opus  ┌────────────────────────┐
│ Browser                  │ ──────▶ │ FastAPI + faster-whisper│
│  FFmpeg.wasm             │ ◀────── │  STT (Whisper, GPU ok)  │
│   · extract audio        │   srt   │  → SRT / VTT / JSON     │
│   · add subtitle track   │         │  → translation (Qwen3)  │
│   · burn into video      │         └────────────────────────┘
└──────────────────────────┘
   only a 16 kHz mono opus track is uploaded (~360 KB/min)
   the video is never re-encoded on the server
```

## What you get

| Output | Where | How |
|---|---|---|
| `.srt` | server | download link, always produced |
| subtitle track inside `.mkv` / `.mp4` | browser | `-c copy` mux, no re-encode — **default** |
| burned-in captions | browser | libass `subtitles` filter + libx264 |
| `.vtt` / `.json` | server | API and CLI only (`-f srt,vtt,json`), not in the UI |

The web UI asks for nothing beyond the file: one dropdown for the video output
(**embed subtitle track** / **burn into video** / **nothing**), embed being the
default. Audio-only inputs say so and skip that step.

Before the upload, ffmpeg.wasm always strips the audio track (`-vn -ac 1 -ar 16000
-c:a libopus -b:a 48k`) so the server gets ~360 KB/min instead of the whole file.
Extraction is skipped only when the file is over 1 GB (ffmpeg.wasm holds the input
in memory) or the wasm core is unavailable; then the file is uploaded as-is when
the API limit allows it.

Languages: audio `auto / fr / zh / en / ja / es`, subtitles in `fr / zh / en`
(English targets use Whisper's own translation, fr/zh go through a chat translator,
`Qwen/Qwen3-4B-Instruct`, which gets the cues around each cue as context.)

The translator is ~8 GB of weights in bf16, so the STT weights are freed before it
loads — transcription and translation take turns on the GPU. Another model, or a
wider context window, without a rebuild: `SUBTITLER_MT_MODEL=…`/`SUBTITLER_MT_CONTEXT=…`
in the override file, or `--mt-model`/`--mt-context` on the CLI.

## Run with Docker

```bash
docker compose up --build -d      # web UI on http://localhost:8765
```

Podman works too, the image uses no BuildKit-only features:

```bash
podman-compose up --build -d      # or: COMPOSE="podman-compose" ./tests/smoke.sh
```

- `docker-compose.override.yml` is local (gitignored): copy `docker-compose.override.yml.tpl`
  for the build proxy, the NVIDIA GPU block and the host model cache.

- `./models` holds the Whisper weights so they survive rebuilds.
- The image vendors `@ffmpeg/core` (~31MB) at build time; `tools/fetch_wasm.sh`
  does the download when it is not already on disk.

### GPU

`WITH_GPU=1` (the default) installs cuBLAS 12: ctranslate2 loads `libcublas.so.12`
by name, a slim image has none, and torch ≥ 2.15 ships CUDA 13 (`libcublas.so.13`)
so it no longer provides it. That wheel is ~600MB — use `--build-arg WITH_GPU=0`
for a slim CPU-only image, or mount the host's CUDA 12 libraries instead (the
override template shows both).

`/api/health` reports `cuda: {ok, reason}`. A GPU that cannot load cuBLAS is
reported as `cpu`, and a job that hits it falls back to `cpu/int8` and says so in
its result instead of dying.

### Network and model weights

Whisper and translation weights are downloaded **inside the container** on first use,
into `HF_HOME=/app/models` (mounted from the host by the override file). The
build proxy does not help there — the running container needs it too:

```yaml
environment:
  - HTTP_PROXY=http://192.168.2.3:6665
  - HTTPS_PROXY=http://192.168.2.3:6665
  - NO_PROXY=localhost,127.0.0.1
```

`docker-compose.override.yml.tpl` ships with this enabled. socks5 is fine for
curl but python needs `pysocks`, so use the http proxy.

Or skip the download altogether by fetching on the host into the mounted dir:

```bash
HF_HOME=/home/laurent/app/models/huggingface hf download Systran/faster-whisper-large-v3
HF_HOME=/home/laurent/app/models/huggingface hf download Qwen/Qwen3-4B-Instruct-2507   # fr/zh output
```

(`huggingface-cli download` on older huggingface_hub). A failed load now names
the model and points at both fixes.

## Run without Docker

```bash
./install.sh                # ffmpeg + fonts + venv + deps + ffmpeg.wasm
source .venv/bin/activate
subtitler serve --port 8765
```

## CLI

```bash
subtitler info                                  # device, models, languages
subtitler video.mp4 -s en -f srt,vtt            # subtitles next to the file
subtitler video.mkv --mux                       # subtitles + muxed copy, all local
subtitler video.mkv --burn -s zh                # burn server-side (needs CJK font)
subtitler *.mkv -m large-v3-turbo --json
```

## Big files (over 1 GB)

The browser refuses them: ffmpeg.wasm holds the whole input in memory, and the
API rejects uploads over `SUBTITLER_MAX_UPLOAD` (default 1 GB). Use the CLI
against the same server instead — it extracts the audio with your local ffmpeg,
uploads only that (~360 KB/min), and re-integrates locally:

```bash
subtitler big.mkv --server http://localhost:8765 --mux    # no re-encode, fast
subtitler big.mkv --server http://localhost:8765 --burn   # re-encodes locally
```

The server never sees the video, only the opus track. `--server` works with any
number of files in one call and prints the same progress bar as the web UI.

## Tests

```bash
pip install -r requirements-dev.txt   # pytest + httpx
./tests/run.sh          # pytest + node --test (unit + ffmpeg.wasm integration)
./tests/smoke.sh        # docker build + endpoint checks
SMOKE_TRANSCRIBE=1 ./tests/smoke.sh   # + a real transcription end to end
```

The wasm test is the important one: it burns a caption in ffmpeg.wasm and
measures the pixels, because the wasm core has **no fontconfig** — without
`fontsdir=/fonts` plus a font file written into the wasm filesystem it silently
re-encodes the video with no text at all.

## Limits

- Browser processing keeps input and output in wasm memory: stay under 1 GB per
  file, and expect a single-threaded libx264 encode. Above that use the CLI with
  `--server`.
- Burning CJK captions downloads a CJK font (~20MB) once per session.
- Embedded tracks: `.mkv` (srt) and `.mp4/.mov` (mov_text). WebM tracks are not
  supported by the wasm core.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ffprobe: error while loading shared libraries: libquadmath.so.0` | partial apt install in the image; rebuild with `--no-cache`. `/api/health` reports it under `ffmpeg.error` |
| `open() got an unexpected keyword argument 'metadata_errors'` | faster-whisper 1.2 needs `12.3 <= av < 19` (av 19 removed the kwarg, faster-whisper has no newer release). Rebuild with `--no-cache`; check with `podman-compose exec subtitler python3 -c "import av,faster_whisper;print(av.__version__, faster_whisper.__version__)"` |
| `WARNING: Invalid HTTP request received` | something is speaking TLS to the plain HTTP port; open `http://127.0.0.1:8765` explicitly, or point your proxy at `proxy_pass http://127.0.0.1:8765;` |
| `Library libcublas.so.12 is not found or cannot be loaded` | the container sees the GPU but the image has no cuBLAS 12. Rebuild with `--build-arg WITH_GPU=1` (default) or mount the host libs; `subtitler info` prints why cuda is off |
| `could not load Qwen/Qwen3-4B-Instruct-2507` or a job stuck at 0% "downloading … weights" | the container has no direct internet: runtime proxy in `docker-compose.override.yml` (see Network and model weights) or pre-download into `./models` |
| `The task translation has been removed from transformers` | an old image built against `transformers>=4.44`. Rebuild (`docker compose build --no-cache`): the translator is a chat model driven by `subtitler/translate.py`, no `translation` pipeline involved |
