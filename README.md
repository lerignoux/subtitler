# 🎬 Subtitler

Local video/audio → subtitles. Upload to your own server for speech-to-text,
then do the video work **in the browser** with FFmpeg.wasm.

```
┌──────────────────────────┐   opus  ┌────────────────────────┐
│ Browser                  │ ──────▶ │ FastAPI + transformers  │
│  FFmpeg.wasm             │ ◀────── │  STT (Cohere, on GPU)   │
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

Languages: audio `auto / fr / zh / en / ja / es`, subtitles in `fr / zh / en`.
Every target that is not the Audio language goes through a Translator: the
transcriber writes down what it heard, in the language of the audio, and nothing else.

Two of them, and one flag picks between them:

* **in-process** — `Qwen/Qwen3-4B-Instruct` (~8 GB of bf16 weights) loaded into the
  container. Nothing else to run, but the STT weights are freed before it loads:
  transcription and translation take turns on the GPU. `--mt-model`/`SUBTITLER_MT_MODEL`
  changes which model, `--mt-context`/`SUBTITLER_MT_CONTEXT` how many neighbouring
  cues it sees.
* **served** — `--mt-server URL` / `SUBTITLER_MT_SERVER` for any OpenAI-compatible
  endpoint (llama.cpp's `llama-server`, vLLM, SGLang). This is how
  `tencent/Hy-MT3-30B-A3B` translates here: a model built for translation, 102
  languages, too big for the GPU the transcriber is on. See Serving the translator below.

Whichever one ran is what `GET /api/health` and `python -m subtitler.cli info`
report, because "the translation did not change" usually means old code is running.

Both are fed Hy-MT3's own task instructions, and `--mt-glossary FILE` /
`SUBTITLER_MT_GLOSSARY` feeds its **Terminology** one: a file of
`term<TAB>translation` lines, of which only the ones a cue contains go into that
cue's prompt. That is where the names live — Nvidia, Jansen — which the smaller
sizes otherwise hear as syllables (英伟达 became "je", 简硬 became "Jian-Rou").

## Run with Docker

```bash
docker compose up --build -d      # web UI on http://localhost:8765
```

Podman works too, the image uses no BuildKit-only features:

```bash
podman-compose up --build -d      # or: COMPOSE="podman-compose" ./tests/smoke.sh
```

- `docker-compose.override.yml` is local (gitignored): copy `docker-compose.override.tpl.yml`
  for the build proxy, the NVIDIA GPU block and the host model cache.

## After changing the code

```bash
docker compose build subtitler          # a code edit: the deps are a separate layer
docker compose up -d --force-recreate
```

`--no-cache` is for when `requirements.txt` or a build arg changed, or when a cached
layer is the thing that is wrong; it rebuilds 6 GB of torch, so reach for it last.

Compose leaves a running container alone, so a rebuilt image is not the image being
run until the container is recreated. The error text that results reads like a torch
bug (`Input type (float) and bias type (c10::BFloat16)`), so the container says which
code it is running:

```bash
docker compose exec subtitler grep -c "next(model.parameters" /app/subtitler/transcribe.py
```

One means the running image has the current device handling. Zero or "no such file"
means you are debugging an image you already fixed.

## Serving the translator (Hy-MT3)

`docker-compose.yml` starts both services: the app, and `hy-mt3` (llama.cpp
serving the translator), so the app container never sees its weights. `.env` says
which backend to use:

```bash
cp .env.tpl .env            # MT_BACKEND, HY_MT3_FILE and the two model dirs
subtitler mt get 30b        # hf download, but the name is the model
docker compose up -d
docker compose exec subtitler python -m subtitler.cli info   # translator: Hy-MT3-30B-A3B-Q4_K_M.gguf (served and reachable)
```

`MT_BACKEND=qwen` in `.env` translates with the model in the image instead: the backend
name is also the `hy-mt3` service's profile, so no translator container starts. It is
the one word that decides both halves; the `.env` file selects no compose files or
profiles of its own.

On the host, one command for the server and one flag for the run:

```bash
subtitler mt serve 30b --port 8080
subtitler interview.opus -s fr --mt-server http://127.0.0.1:8080
```

`subtitler mt list` prints the names, sizes and which are on disk; `subtitler mt serve NAME --print` prints the `llama-server` command it would run (`-ngl 0` keeps every layer on the CPU, `--jinja` renders Hy-MT3's chat template, `-c 8192` is what the model card states) instead of running it, and `--gpu` offloads them instead.

And when the interview is full of names, tell the translator what they become:

```bash
printf '英伟达\tNvidia\n简硬\tJian-Rou\n' > terms.tsv
subtitler interview.opus -s fr --mt-server http://127.0.0.1:8080 --mt-glossary terms.tsv
```

Sizes, and what they cost (30B-A3B has ~3B active parameters, so CPU-only is
usable: ~10 tokens/s, ~3 s per cue):

| build | RAM | note |
|---|---|---|
| `30b` (Hy-MT3-30B-A3B-Q4_K_M) | 19.5 GB | what to run if you have it: correct names, numbers, idioms |
| `30b-iq2` (Hy-MT3-30B-A3B-IQ2) | 13 GB | saves 6 GB and starts losing words — not worth it |
| `7b` (Hy-MT3-7B-Q4_K_M) | 5.1 GB | the one to run on a small machine, still a real translator |
| (Hy-MT3-1.8B-Q4_K_M) | 1.4 GB | fast, and needs the leak guard below to behave |

**Where the weights live.** Nothing is downloaded into the image: the weights
mount in from the host, so one download serves the host CLI and the container
alike. By default that is `~/models/subtitler/{hf,hy-mt3}` under whoever runs
compose (`~`, expanded by compose itself, never a hardcoded `/home/<name>` — a path
copied from another machine is why every container dies with
`statfs … no such file or directory`). `.env` overrides both dirs; the CLI on the
host needs the same paths exported, since it does not read `.env`.

| what | where | get it with |
|---|---|---|
| Hy-MT3 GGUFs | `~/models/subtitler/hy-mt3/`, or `SUBTITLER_MT_MODELS_DIR` in `.env` | `subtitler mt get 30b` |
| the `llama-server` binary | not downloaded: the `hy-mt3` service pulls `ghcr.io/ggml-org/llama.cpp:server-b13016`; to build llama.cpp yourself, set `SUBTITLER_LLAMA_SERVER` to it and run `subtitler mt serve` | see `docker-compose.yml` |
| the STT weights | `$HF_HOME`, mounted in the container from `SUBTITLER_HF_MODELS_DIR` | downloaded on first run, or `hf download CohereLabs/cohere-transcribe-2.0` |
| the in-process Qwen | same `$HF_HOME` | `hf download Qwen/Qwen3-4B-Instruct-2507` |

### Speech to text

One engine: **Cohere Transcribe 2** (apache-2.0, 14 languages). It writes down what it
hears, in the audio's own language, and times every word in the same pass (10 ms),
which the cue splitter uses to cut cues on pauses and sentence ends instead of
trusting whole-sentence segments.

| model | parameters | what it is for |
|---|---|---|
| `cohere-transcribe-2.0` | 2B | best accuracy, ~9 GB RAM in bf16 — **the default** |
| `cohere-transcribe-2.0-nano` | 1B | ~2 GB RAM, the CPU-friendly one: ~30 s for 87 s of audio on 8 cores |

Whisper used to be here, and it is what `-m large-v3` asks for: the CLI refuses that
name and says so. On the Chinese interview that started this branch, whisper `small`
wrote "Envie de voir" for 英伟达 while the nano checkpoint wrote the whole dialogue,
so the older engine had nothing left to contribute.

`subtitler info` prints the whole list and which one it would pick by default.

Two things to know before using it:

- `cohere_asr_v2` is the model type transformers dispatches on, and **5.27.0 is the
  release that has it**: it was on git main when this project started, and it has since
  shipped, so `requirements.txt` installs the release and nothing in the image builds
  transformers from source. The build asks the installed transformers whether the model
  type is really there, so an engine that is not in it fails the build, not a job.
- `align_word_timestamps` is a torchaudio op, and torchaudio compiles its ops against
  one torch. `requirements.txt` pins `torch` and `torchaudio` to the **same exact
  version** — 2.11.0 — because torch moved to 2.15 while torchaudio stopped at 2.11.x,
  and PyPI's `torchaudio` 2.11.1 was built against a torch that was never published to
  PyPI: a range pin picks it next to torch 2.11.0 and the aligner dies at `dlopen` with
  `undefined symbol: torch_exception_get_what_without_backtrace`. The image also installs
  the pair from one PyTorch index (`TORCH_INDEX`, `cu128`, `TORCH_VERSION`), because
  torchaudio on PyPI declares no torch at all.
- The audio file itself is decoded by `soundfile` and `soxr`, which transformers does
  not declare and does not name an extra for. Both are pinned here; do not switch to
  `transformers[audio]`, whose unpinned torchaudio re-breaks the pair above. Both ship
  wheels with libsndfile bundled, so the image needs no apt and no compiler for them.

#### Long recordings

A 2 h recording does not go through in one batch: the transcriber holds the whole
recording's activations at once and the GPU runs out of memory. The recording is cut
into ~30 min parts, each one is transcribed on its own, and the cues are put back where
they sit in the recording.

The cut is made at a **silence**: an energy profile of the audio picks the quietest
whole second within a couple of minutes of each target, so a part boundary falls in a
pause rather than between two words of one sentence. Parts are cut with ffmpeg, not in
memory, and each is deleted as soon as its cues are in.

`SUBTITLER_CHUNK_MINS` sets the part length (default 30, `0` sends the whole recording
in one batch); `subtitler info` prints the value a job would use.

What the served prompt looks like is not a free choice: it is the instruction the
model was trained on, copied out of its model card. The small sizes (1.8B, and
30B-A3B on a bad day) answer with a translation of that instruction instead of the
cue, so `translate()` checks the answer looks like a cue and asks again with no
Background information when it does. Wrapping the cue in quotes is worse than not
doing it: the model card's "retain the delimiters" is literal, and the quotes end up
in the subtitle.

- `~/models/subtitler/hf` (mounted at `/app/models`) holds the STT and translator weights so they survive rebuilds.
- The image vendors `@ffmpeg/core` (~31MB) at build time; `tools/fetch_wasm.sh`
  does the download when it is not already on disk.

### The image, and the one requirements.txt

`Dockerfile` is the whole build: a public `python:3.12-slim`, the apt packages ffmpeg
and libass need, one venv, and one requirements file. There is no base image of mine to
pull and no CPU variant to install — the image always gets the CUDA build of torch, and
torch's own CUDA libraries come from its `nvidia-*` wheels.

The layers are ordered so a code edit does not rebuild 6 GB of torch: `requirements.txt`
is copied and installed first, the code last, and the `python -c` probes between them
are the questions a broken environment used to ask at click time instead.

The build args all default to what you want:

| arg | default | what it does |
|---|---|---|
| `TORCH_INDEX` | `https://download.pytorch.org/whl/cu128` | the index the torch/torchaudio pair is installed from. One index, because torchaudio declares no torch at all; use `cu130` only if your driver needs CUDA 13 |
| `TORCH_VERSION` | `2.11.0` | the pair's version, installed from `TORCH_INDEX`. It must equal the pin in `requirements.txt` (a test says so) |
| `WITH_FFMPEG` | `1` | `0` skips the 31 MB ffmpeg.wasm download: the browser fetches it from the CDN at run time anyway, so the copy in the image is only for an offline network |
| `DEBUG` | `0` | adds pytest, httpx and pyyaml so the suite runs inside the image: `docker compose exec subtitler python -m pytest tests` |
| `HTTP_PROXY`, `HTTPS_PROXY` | none | the network to build through: `apt`, `pip` and `tools/fetch_wasm.sh` all need it here |
| `UV_DEFAULT_INDEX` | PyPI | a mirror to install from. A mirror that lacks the pins is how a build says "no version satisfying requirements" |

Nothing in the image builds from source: `uv pip install --no-build` fails the build
naming the package that has no wheel, which is what a `UV_EXCLUDE_NEWER` older than the
pins turns into. So no compiler and no cmake are installed.

A GPU that needs no CUDA of its own: the `LD_LIBRARY_PATH` in the image points at the
`nvidia/cublas/lib` of the wheel, because a torch >= 2.15 one is the wrong soname.

`/api/health` reports `cuda: {ok, reason}`, and `device:` is the same answer. A GPU
whose cuBLAS will not load is reported as `cpu`, and a load that fails on it falls
back to the CPU and says so in the job's result instead of dying.

### Network and model weights

Model weights are downloaded **inside the container** on first use,
into `HF_HOME=/app/models` (mounted from `~/models/subtitler/hf` by default). The
build proxy does not help there — the running container needs it too:

```yaml
environment:
  - HTTP_PROXY=http://192.168.2.3:6665
  - HTTPS_PROXY=http://192.168.2.3:6665
  - NO_PROXY=localhost,127.0.0.1,hy-mt3
```

`docker-compose.override.tpl.yml` ships with this enabled. socks5 is fine for
curl but python needs `pysocks`, so use the http proxy.

Or skip the download altogether by fetching on the host into the mounted dir:

```bash
HF_HOME=~/models/subtitler/hf hf download CohereLabs/cohere-transcribe-2.0-nano
HF_HOME=~/models/subtitler/hf hf download Qwen/Qwen3-4B-Instruct-2507                  # fr/zh output
```

(`huggingface-cli download` on older huggingface_hub). A failed load now names
the model and points at both fixes.

### Watching a job

A running job is followed over a websocket, `WS /ws/jobs/<id>`: one connection that
sends the same body as `GET /api/jobs/<id>` every time the state changes, and closes
when the job reaches done or error. The browser still tries the polling endpoint too,
and stops the moment the socket proves itself alive — so a page against an old image,
or a proxy that never negotiated the upgrade, keeps working by polling.

nginx has to be told to let the upgrade through:

    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";

Without those lines nothing is broken, just noisier: the UI polls `/api/jobs/<id>`
every 1.5 s, which is what it used to do (at 800 ms) before the socket existed.

## Run without Docker

```bash
./install.sh                # ffmpeg + fonts + venv + deps + ffmpeg.wasm
source .venv/bin/activate
subtitler serve --port 8765
```

The two `.env` paths are what the containers mount, so point the host at the same
 directories to share one set of weights (`.env` is read by docker compose, not by
the CLI):

```bash
export SUBTITLER_MT_MODELS_DIR=$HOME/models/subtitler/hy-mt3
export HF_HOME=$HOME/models/subtitler/hf
subtitler info            # prints both, and which GGUFs are on disk
```

## CLI

```bash
subtitler info                                  # device, models, languages
subtitler video.mp4 -s en -f srt,vtt            # subtitles next to the file
subtitler video.mkv --mux                       # subtitles + muxed copy, all local
subtitler video.mkv --burn -s zh                # burn server-side (needs CJK font)
subtitler interview.opus -s fr --mt-server http://127.0.0.1:8080   # Hy-MT3 over llama.cpp
subtitler *.mkv -m cohere-transcribe-2.0-nano --json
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

### The CLI inside the container

The other way round: run the CLI where ffmpeg, CUDA, the weights and the
translator already are. It only sees what the compose file mounts, and the
target of a mount is written out, not `~` — compose expands `~` on the left of a
mount and leaves it alone on the right, and the image runs as root, so `~` there
is `/root`:

| your machine | in the container |
|---|---|
| `./jobs` | `/app/jobs` |
| `SUBTITLER_DOWNLOADS_DIR` (default `~/downloads`, set to `~/downloads/ai` here) | `/root/downloads` |

```bash
docker compose exec subtitler subtitler /root/downloads/input/interview.mkv -s fr -f srt,vtt
```

The `.srt` lands back on the host next to the file, and `--mux`/`--burn` work
there too (the image has ffmpeg and the CJK fonts). Add `:ro` to that mount if
the container should never write into your downloads.

## curl (no docker socket needed)

The API is the entry point for anything that can only make an HTTP request — a
cron job, another container, an agent. No websocket required: `POST`, then poll,
then download.

```bash
BASE=http://192.168.2.10:8765

# what is running, and is the translator reachable
curl -s $BASE/api/health | jq '.device, .translator, .translator_ready'

# hand it the media: upload it…
curl -s -X POST -F file=@interview.mkv -F sub_lang=fr -F formats=srt,vtt $BASE/api/transcribe
# …or name a file the server can already read (no upload, no 1 GB limit):
curl -s -X POST -F path=interview.mkv -F sub_lang=fr $BASE/api/transcribe          # in ./jobs
# curl -s -X POST -F path=/root/downloads/interview.mkv -F sub_lang=fr $BASE/api/transcribe

JOB=<job_id from the answer>
curl -s $BASE/api/jobs/$JOB                    # status, progress, message, download URLs
curl -s -OJ $BASE/api/jobs/$JOB/file/srt
curl -s $BASE/api/jobs                         # lost the id? newest jobs first
```

Form fields: `file` or `path` (exactly one), `model`, `language`, `sub_lang`,
`formats`, and the translator's own: `mt_server`, `mt_model`, `mt_context`,
`mt_glossary` (a server-side path, like `path`). A `path` outside the jobs dir
or the `SUBTITLER_INPUT_DIRS` mounts is refused, and so is a glossary: that is
the only thing standing between an HTTP client and your filesystem.

Burn-in and track muxing are deliberately not in the API — they re-encode video,
which is the browser's and the CLI's job. An over-long upload answers 413 with
either of those answers in its message.

## Tests

```bash
pip install -e ".[test]"     # what the suite imports (DEBUG=1 puts the same in the image)
npm ci                       # eslint, for the browser app
npm run lint                 # the app/ modules: no build step, so the linter is the check
npm run test:js              # node --test, the modules app.js imports
./tests/run.sh               # pytest + node --test (unit + ffmpeg.wasm integration)
./tests/smoke.sh             # docker build + endpoint checks
SMOKE_TRANSCRIBE=1 ./tests/smoke.sh   # + a real transcription end to end
```

CI (`.github/workflows/ci.yml`) runs `npm run lint`, `npm run test:js` and pytest on
every push and pull request. It does not build the image — that is 6 GB of torch, and
the image's own `python -c` probes are what prove `requirements.txt` — but it does ask
whether the dependency set still resolves.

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
| `-m large-v3` answers `no such STT model` | whisper was removed: pick `cohere-transcribe-2.0` or its `-nano` |
| a long job dies with `CUDA out of memory`, or the transcriber is killed by the OOM killer | one batch held too much of the recording: `SUBTITLER_CHUNK_MINS` sets the part length (default 30 min), `0` disables the cutting altogether — leave it alone unless you are sure the recording fits |
| `Failed to copy ... No space left on device` while installing torch | the CUDA torch is ~6GB unpacked once the `nvidia-*-cu13` deps come with it, and the `--mount=type=cache,target=/root/.cache/uv` layer cache lives on the same disk. Prune it (`podman image prune`, `buildah rm`) and build on a filesystem with room |
| `Input type (float) and bias type (c10::BFloat16)`, or a device note naming the same GPU twice | the running container predates the device and dtype fixes: grep the container as above, then `up -d --force-recreate` |
| `WARNING: Invalid HTTP request received` | something is speaking TLS to the plain HTTP port; open `http://127.0.0.1:8765` explicitly, or point your proxy at `proxy_pass http://127.0.0.1:8765;` |
| `load_audio requires soundfile and soxr, which were not found` | the image predates those two being in requirements.txt — `transformers` does not declare them. Rebuild; `subtitler info` prints an `stt deps:` line naming every one |
| `Could not load this library: .../torchaudio/lib/libtorchaudio.so` | torch and torchaudio are not the same build. `subtitler info` prints an `stt deps:` line naming it. Rebuild: the Dockerfile installs the pair from one index (`TORCH_INDEX`) |
| `Library libcublas.so.12 is not found or cannot be loaded` | the container sees the GPU but torch's CUDA libraries are not where the loader looks: `LD_LIBRARY_PATH` points at the venv's `nvidia/cublas/lib`. Rebuild with `--no-cache`, or mount the host libs; `subtitler info` prints why cuda is off |
| a job dies at the translation step with `-> 503:` and no body | the container's HTTP_PROXY was aimed at the translator: `NO_PROXY` must list `localhost,127.0.0.1,hy-mt3`. The code ignores the proxy for that call anyway, so this is an image from before the fix — rebuild it |
| `could not load Qwen/Qwen3-4B-Instruct-2507` or a job stuck at 0% "downloading … weights" | the container has no direct internet: runtime proxy in `docker-compose.override.yml` (see Network and model weights) or pre-download into `~/models/subtitler/hf` |
| `The task translation has been removed from transformers` | an old image built against `transformers>=4.44`. Rebuild (`docker compose build --no-cache`): the translator is a chat model driven by `subtitler/translate.py`, no `translation` pipeline involved |
| `No solution found when resolving dependencies` / `only transformers<=5.13.0 is available`, or uv source-building numpy until meson blames `Python.h` | a `UV_EXCLUDE_NEWER` in the build args older than the pins: transformers 5.27 and the torch/torchaudio 2.11.0 pair were uploaded after that date, so uv filters them out. Remove the arg (per package: `UV_EXCLUDE_NEWER_PACKAGE`); the image installs wheels only (`--no-build`) |
| a fr/zh job dies on `http://hy-mt3:8080 -> ...` | the llama.cpp container is not up, or still loading its 19.5 GB (`docker compose logs hy-mt3` waits for "listening on"); `subtitler info` shows which endpoint the app container is actually asking |
| the translated text contains `Traduction en français :` or `**` | an old image without the leak guard, or a translator too small for the prompt shape. The cue is retried with no background information since this branch; check `translator=` in `/api/health` |
| `-m cohere-*` dies on `cohere_asr_v2` (`KeyError`, or `unsupported model type`) | the installed transformers is older than 5.27, the release that added the model type: `subtitler info` prints the version, and `docker compose build --no-cache subtitler` installs the pinned one |
| `ImportError: align_word_timestamps requires the torchaudio library` | torchaudio is missing, or torch and torchaudio are not the same build (its ops are compiled against one torch, and loaded from one index). Same fix as the row above |
| the transcript is missing syllables, or a Cue is a single letter | an old image that built cue text from the Aligner's words instead of the Transcript. Only the timings come from the Aligner — a Glossary stops matching when 英伟达 becomes 英达 |
