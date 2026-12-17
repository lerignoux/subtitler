# 🎬 Subtitler

Local video/audio → subtitles. Upload to your own server for speech-to-text,
then do the video work **in the browser** with FFmpeg.wasm.

Created with Qwen 3.8 flash next. The code, the docs and the troubleshooting notes
were written with it, under a person who read them; the page's footer says the same.

```
┌──────────────────────────┐   opus  ┌────────────────────────┐
│ Browser                  │ ──────▶ │ FastAPI + transformers  │
│  FFmpeg.wasm             │ ◀────── │  STT (Cohere, on GPU)   │
│   · extract audio        │   srt   │  → SRT / VTT / JSON     │
│   · add subtitle track   │         │  → translation (Hy-MT3)  │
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
| `.vtt` / `.json` | server | `formats=srt,vtt,json` only, not in the UI |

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

There is one translator, and it answers over HTTP: llama.cpp, at `BACKEND_URL`
(default `http://llama:9931`, the service `docker-compose.yml` starts). Nothing is
loaded into the app container, so the model can be as big as its own process needs
— which is how `tencent/Hy-MT3-30B-A3B`, a model built for translation, 102
languages, 3B active parameters, translates here. See *Serving the translator* below.

`--mt-context` / `SUBTITLER_MT_CONTEXT` says how many neighbouring cues each cue is
given; `GET /api/health` answers which translator answered and
whether it was reachable, because "the translation did not change" usually means old
code is running.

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

`docker-compose.yml` starts both services: the app, and `llama` (llama.cpp loading
the GGUF), which the app calls at `http://llama:9931`. The app container never sees
the weights.

```bash
cp .env.tpl .env            # the model dirs; BACKEND_URL is optional
./tools/get-model.sh 30b    # the name is the model; hf download does the rest
docker compose up -d
curl -s localhost:8765/api/health | grep -E '"version"|translator|gguf' -A3
```

The translator container starts as a **router**: it reads no GGUF at start, and the
first request that names a model loads it. It runs on the GPU (`:server-cuda` plus the
`devices:` line): the CPU build answers at a few tokens a second, which is not a
translated-movie speed (`tools/get-model.sh 30b` puts one in the GGUF
folder, and that folder is what says which model answers). When the translation is over
the app asks for `POST /models/unload`, so the 19.5 GB goes back: the machine has never
had room for that and the 9 GB of STT weights at once. `BACKEND_URL` in `.env` only
matters for a llama.cpp somewhere else: another machine, another port.

`./tools/get-model.sh` with no argument prints the names, their sizes and which are on
disk. To run the translator somewhere the compose file does not manage, start
`llama-server` yourself with the flags that file passes: `-ngl 0` keeps every layer on
the CPU, `--jinja` renders Hy-MT3's chat template, `-c 8192` is what the model card
states. Then point `BACKEND_URL` at it.

And when the interview is full of names, tell the translator what they become:

```bash
printf '英伟达\tNvidia\n简硬\tJian-Rou\n' > terms.tsv
curl -F "path=/root/downloads/interview.mkv" -F "sub_lang=fr" -F "mt_glossary=@terms.tsv" \
  http://localhost:8765/api/transcribe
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
mount in from the host, so one download serves the app and the translator alike. By
default that is `~/models/subtitler/{hf,hy-mt3}` under whoever runs compose (`~`,
expanded by compose itself, never a hardcoded `/home/<name>` — a path copied from
another machine is why every container dies with
`statfs … no such file or directory`). `.env` overrides both dirs.

| what | where | get it with |
|---|---|---|
| Hy-MT3 GGUFs | `~/models/subtitler/hy-mt3/`, or `SUBTITLER_GGUF_DIR` in `.env` | `./tools/get-model.sh 30b` |
| the `llama-server` binary | not downloaded: the `llama` service pulls `ghcr.io/ggml-org/llama.cpp:server-b13016` | see `docker-compose.yml` |
| the STT weights | `$HF_HOME`, mounted in the container from `SUBTITLER_HF_MODELS_DIR` | downloaded on first run, or `hf download CohereLabs/cohere-transcribe-2.0` |

### Speech to text

One engine: **Cohere Transcribe 2** (apache-2.0, 14 languages). It writes down what it
hears, in the audio's own language, and times every word in the same pass (10 ms),
which the cue splitter uses to cut cues on pauses and sentence ends instead of
trusting whole-sentence segments.

| model | parameters | what it is for |
|---|---|---|
| `cohere-transcribe-2.0` | 2B | best accuracy, ~9 GB RAM in bf16 — **the default** |
| `cohere-transcribe-2.0-nano` | 1B | ~2 GB RAM, the CPU-friendly one: ~30 s for 87 s of audio on 8 cores |

Whisper used to be here, and it is what `model=large-v3` asks for: that name is refused
and says why. On the Chinese interview that started this branch, whisper `small`
wrote "Envie de voir" for 英伟达 while the nano checkpoint wrote the whole dialogue,
so the older engine had nothing left to contribute.

`GET /api/health` answers the whole list (`stt_models`) and the one a run picks by default (`default_model`).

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
in one batch); `GET /api/health` answers it as `stt.chunk_mins`.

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

A GPU that needs no CUDA of its own: the `LD_LIBRARY_PATH` in the image names both
places a torch wheel keeps its `libcublas` — the `nvidia/cublas/lib` of the venv and
`torch/lib` — plus `/usr/local/cuda/lib64`, which the compose file can bind from the
host. The soname has to match the torch build, so a torch >= 2.15 one is the wrong one.

`/api/health` reports `cuda: {ok, reason}`, and `device:` is the same answer. The answer
comes from torch running a cuBLAS op on a cuda tensor, not from the loader looking for a
soname: a wheel that carries its own `libcublas` reaches it by rpath, and a probe based
on `ctypes` called that GPU unusable and ran a full movie on the CPU (2026-12-17). A GPU
that really cannot be used is reported as `cpu`, and a load that fails on it falls back
to the CPU and says so in the job's result instead of dying.

### Network and model weights

Model weights are downloaded **inside the container** on first use,
into `HF_HOME=/app/models` (mounted from `~/models/subtitler/hf` by default). The
build proxy does not help there — the running container needs it too:

```yaml
environment:
  - HTTP_PROXY=http://192.168.2.3:6665
  - HTTPS_PROXY=http://192.168.2.3:6665
  - NO_PROXY=localhost,127.0.0.1,llama
```

`docker-compose.override.tpl.yml` ships with this enabled. socks5 is fine for
curl but python needs `pysocks`, so use the http proxy.

Or skip the download altogether by fetching on the host into the mounted dir:

```bash
HF_HOME=~/models/subtitler/hf hf download CohereLabs/cohere-transcribe-2.0-nano
./tools/get-model.sh 30b                         # the translator's GGUF, fr/zh output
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

### What the bar is

A job is five phases, and the bar is the sum of them, not the last one to report:

| phase | slice | what it counts |
| --- | --- | --- |
| `extract` | 0 - 5% | seconds of the file being read |
| `stt` | 5 - 60% | seconds of audio transcribed |
| `translate` | 60 - 92% | characters of source generated |
| `write` | 92 - 95% | the subtitle files |
| `video` | 95 - 99% | the burn or mux |

Half the cues' worth of source through the generator is half the bar. Cue count would
move too, and is a worse guess: a 2 s cue and a 12 s cue are not the same generation,
and neither is a movie where the translation outlasts its transcription. Before this,
the transcription's own 99% was the whole bar, and the page sat there for an hour while
the model worked.

A job that needs no translation gets the `translate` slice back: `stt` then runs 5 - 92%
so the bar has no hole in it. The bar only ever moves up.

The bar is on the page from the start of the page, not of a job: empty until something
ran, and keeping the height a finished job reached. There is no result block above it.
What a run was (`done in 41 s`, which model, which device, which languages) is one line
under the bar, on the line that carried its progress messages.

### The font a burn needs

A burn into the picture draws the glyphs, so it needs the target script's font, and a CJK
face is ~20 MB. The page fetches it the moment you pick **burn into video**, and again if
you then pick a different target language, into the message beside the video output
control, which counts the bytes in as they arrive. `subtitler/api.py` answers `/api/font?lang=` with the installed
face, and the browser keeps the bytes per language: picking burn twice is one download.

A two hour transcription that had to download the font afterwards spent two minutes on
it. This way the font is usually already there when the cues are.

### Stopping a job

`POST /api/jobs/<id>/cancel` asks a running job to stop, and the page posts it from a red
cross at the right end of the progress bar. A job is asked, not killed: a part being
transcribed is inside `generate()` and no part of a transcription can be interrupted
mid-word, so the stop lands at the next checkpoint — the next part of a recording, the
next cue of a translation — and the status goes `cancelling` then `cancelled`.

The one thing that *can* be interrupted is an ffmpeg child process, and it is killed
there and then: a burn of a 2 h movie would otherwise re-encode for an hour after
anyone stopped caring about it.

What the ask is really for is the memory. The 9 GB of STT weights go back to the card
before anything else is said, and the translator's model is unloaded, which is the only
reason a card that holds one of them can be used again while a job is half-done. Ask
after the job finished and you get its final status back rather than an error: a page
cannot tell a job it lost from one that finished a moment ago.

### Correcting the transcript

Two things come back from the recogniser that are not the recording: the hesitations it
faithfully writes down (`uh`, `uh,`), and the names it mishears because nobody told them.
A **correction** is a find/replace pair run over every cue of the transcript, before the
translation and before the files are written, so the SRT, the burned-in copy and the
translated cues all say the same thing.

The rules are a JSON document, `subtitler/corrections.json`, and it ships in the image:

```json
{
  "rules": [
    {"note": "an em dash, spaces or not", "find": "[ \\t]*—[ \\t]*", "replace": ", ", "regex": true},
    {"note": "hesitations", "find": "(?i)\\buh\\b[,;.]*\\s*", "replace": "", "regex": true},
    {"find": "\\s+([,;.!?])", "replace": "$1", "regex": true},
    {"find": "\\s{2,}", "replace": " ", "regex": true}
  ]
}
```

- `find` is literal unless `"regex": true`. A literal never escapes and never backtracks,
  which is what makes the name of something you know a one-line rule.
- `$1` and `\1` both mean group 1: the browser writes `$1`, the pipeline `\1`, and the
  person editing a textarea should not have to know which is which.
- The rules run in order, over each cue, and a cue the rules leave with nothing is
  dropped rather than kept as an empty subtitle. `Result.corrections` reports how many
  cues changed and how many went away.
- The order matters: a removed `uh` leaves a space in front of the punctuation it was
  attached to, and the rules that tidy that are the last ones in the file.

**The page's editor.** Under *Transcript fixes* is the document, with **Save**, **Back to
the shipped rules**, **Download corrections.json** and **Upload**. The server's file is a
default and is never written to: what you save lives in the browser (localStorage), goes
out with every job you start from that browser, and is what a rebuild does not overwrite.
Download is how one browser's edits become another's, and the way to keep them when you
clear the cache; a browser that refuses storage still runs the job in front of it.

The same field over curl:

```bash
curl -F "file=@interview.mkv" \
     -F 'corrections=[{"find":"LuoHeng","replace":"Laurent"}]' \
     -F language=zh -F sub_lang=fr \
     http://localhost:8765/api/transcribe
```

A document that is not JSON, or a regex that does not compile, is answered with a 400
naming which rule, before the job starts: an hour of transcription is a cruel place to
find out about a missing bracket. `GET /api/health` answers the count of rules the image
ships, which is how a rebuild is checked.

## Run without Docker

```bash
./tools/install.sh          # ffmpeg + fonts + venv + deps + ffmpeg.wasm
source .venv/bin/activate
uvicorn subtitler.api:app --port 8765
```

The two `.env` paths are what the containers mount, so point the host at the same
directories to share one set of weights (`.env` is read by docker compose):

```bash
export SUBTITLER_GGUF_DIR=$HOME/models/subtitler/hy-mt3
export HF_HOME=$HOME/models/subtitler/hf
./tools/get-model.sh        # prints the GGUF names and which are on disk
```

## One way in: the HTTP API

Everything the old `subtitler` command did sits behind one API: `POST /api/transcribe`
with a file or a `path=`, then poll `GET /api/jobs/{id}`, then download what it made.
The browser uses the same routes, over a websocket it opens itself.

| field | |
|---|---|
| `model`, `language`, `sub_lang`, `formats` | what to run, what to write |
| `file=` | upload the media (what the browser does), under `SUBTITLER_MAX_UPLOAD` |
| `path=` | name a file the server can already read: no upload, no size limit |
| `out_dir=` | write the job's files in a folder the container may write in, instead of in the job's own folder under the jobs dir |
| `mux=1` | answer with a copy of the video that carries the subtitle track, no re-encode |
| `burn=1` | answer with a copy whose pictures have the cues baked in (needs the target script's font) |
| `backend_url`, `mt_context`, `mt_glossary` | the translator: an address other than `BACKEND_URL`, the cue window, a TSV |
| `corrections=…` | the JSON document of find/replace rules that rewrite the transcript; empty means the rules that ship with the image (`GET /api/corrections` returns them) |
| `mt_model=Hy-MT3-7B-Q4_K_M` | which of the translator's models answers. `GET /api/health` lists the names under `mt_models`; the translator container starts empty and loads the one asked for, so the 5 GB and the 19.5 GB question is a per-job choice. Say nothing and you get `Hy-MT3-30B-A3B-Q4_K_M` when that GGUF is in the folder, and the folder's first model when it is not. The page's **translator model** picker is that default plus the models that are not it, each with its size |

A `path` outside the jobs dir or the `SUBTITLER_INPUT_DIRS` mounts is refused, and so is
a glossary: that is the only thing standing between an HTTP client and your filesystem.

`GET /api/health` answers the device, the STT engine's deps and warnings, the GGUFs and
which are on disk, the translator's address and whether it answers, the models the
translator can be asked for with their sizes under `mt_models`, how many corrections the
image ships, the version the app was built with, and the upload limit. `GET /api/jobs` lists recent jobs, newest first.

## Big files (over 1 GB)

The browser refuses them: ffmpeg.wasm holds the whole input in memory, and the API
rejects uploads over `SUBTITLER_MAX_UPLOAD` (default 1 GB). A `path=` has no such limit:
the file works where it is, 10-second chunks of PCM at a time into the STT model, and
`mux=1` / `burn=1` produce the finished video on the server, which is where the video
already is.

```bash
BASE=http://192.168.2.10:8765
curl -F path=/root/downloads/big.mkv -F sub_lang=fr -F mux=1 $BASE/api/transcribe
JOB=<job_id from the answer>
curl -s $BASE/api/jobs/$JOB | jq '.download'   # srt, vtt, json, and muxed or burned
curl -OJ $BASE/api/jobs/$JOB/file/muxed
```

### The container's own folders

What a job may read is what the compose file mounts, and the target of a mount is
written out, not `~` — compose expands `~` on the left of a mount and leaves it alone on
the right, and the image runs as root, so `~` there is `/root`:

| your machine | in the container |
|---|---|
| `./jobs` | `/app/jobs` |
| `SUBTITLER_DOWNLOADS_DIR` (default `~/downloads`, set to `~/downloads/ai` here) | `/root/downloads` |

Anything under either is a `path=` a job may read, and what it writes lands back next to
the file that was named.
## Tests

```bash
pip install -e ".[test]"     # what the suite imports, and ruff (DEBUG=1: same in the image)
ruff check subtitler tests tools     # the python linter, [tool.ruff] in pyproject.toml
npm ci                       # eslint, for the browser app
npm run lint                 # the app/ modules: no build step, so the linter is the check
npm run test:js              # node --test, the modules app.js imports
./tests/run.sh               # all four: ruff, eslint, pytest, node --test
./tests/smoke.sh             # docker build + endpoint checks
SMOKE_TRANSCRIBE=1 ./tests/smoke.sh   # + a real transcription end to end
```

CI (`.github/workflows/ci.yml`) runs both linters and both test suites on every push and
pull request: `npm run lint` + `npm run test:js` for the browser, `ruff check` + pytest
for the service. `tests/run.sh` is the same four commands locally. It does not build the image — that is 6 GB of torch, and
the image's own `python -c` probes are what prove `requirements.txt` — but it does ask
whether the dependency set still resolves.

The wasm test is the important one: it burns a caption in ffmpeg.wasm and
measures the pixels, because the wasm core has **no fontconfig** — without
`fontsdir=/fonts` plus a font file written into the wasm filesystem it silently
re-encodes the video with no text at all.

## Limits

- The browser's own ffmpeg keeps input and output in wasm memory: stay under 1 GB
  per file, and expect a single-threaded libx264 encode. Above that post a `path=` and
  let the server `mux=1` or `burn=1` the video where it already is.
- Burning CJK captions downloads a CJK font (~20MB) once per session, into the row under
  the video output control from the moment burn is picked.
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
| `load_audio requires soundfile and soxr, which were not found` | the image predates those two being in requirements.txt — `transformers` does not declare them. Rebuild; `GET /api/health` answers `stt.deps` naming every one |
| `Could not load this library: .../torchaudio/lib/libtorchaudio.so` | torch and torchaudio are not the same build. `GET /api/health` answers `stt.deps` naming it. Rebuild: the Dockerfile installs the pair from one index (`TORCH_INDEX`) |
| `Library libcublas.so.12 is not found or cannot be loaded` | the container sees the GPU but torch cannot reach a cuBLAS: rebuild with `--no-cache` (the image names `nvidia/cublas/lib` *and* `torch/lib` on `LD_LIBRARY_PATH`), or mount the host libs; `GET /api/health` answers `cuda.reason` and it quotes what torch itself said |
| a job dies at the translation step with `-> 503:` and no body | the container's HTTP_PROXY was aimed at the translator: `NO_PROXY` must list `localhost,127.0.0.1,llama`. The code ignores the proxy for that call anyway, so this is an image from before the fix — rebuild it |
| the browser logs `NS_ERROR_WEBSOCKET_CONNECTION_REFUSED`, and the container log is one `GET /api/jobs/...` after another | the image has no websocket library: uvicorn answers the `Upgrade` with 404 (`No supported WebSocket library detected`) and the page falls back to polling. `requirements.txt` names `websockets` now; rebuild. `tests/test_websocket.py` runs the real `uvicorn` command so this cannot come back |
| a 2 h film sits at 0% "loading … + transcribing" for many minutes | a part is 30 min of audio (`SUBTITLER_CHUNK_MINS`) and the bar used to move only at part ends; it now moves as each part starts. If `device` is `cpu` on a box with a GPU, that is the row above this one |
| `ffmpeg.wasm` writes the file, then `Aborted()`, on a full-length movie | wasm holds the whole input in memory. The page now sends `mux=1` / `burn=1` and the server's ffmpeg does the video step; a file over `max_upload` is refused with the `path=` message instead of a dead browser |
| a job dies with `ran out of RAM` (or the page says `the server stopped answering while the job ran`) | the machine had no room for the STT weights: `GET /api/health` answers `memory.available_gb`, `stt_models` answers what each model wants. The app refuses a model it cannot hold before loading it, and stops its own container after an out-of-memory job — the restart policy brings a clean one back |
| a job stuck at 0% "downloading … weights" | the container has no direct internet: runtime proxy in `docker-compose.override.yml` (see Network and model weights) or pre-download into `~/models/subtitler/hf` |
| `The task translation has been removed from transformers` | an old image built against `transformers>=4.44`. Rebuild (`docker compose build --no-cache`): the translator is a chat model driven by `subtitler/translate.py`, no `translation` pipeline involved |
| `No solution found when resolving dependencies` / `only transformers<=5.13.0 is available`, or uv source-building numpy until meson blames `Python.h` | a `UV_EXCLUDE_NEWER` in the build args older than the pins: transformers 5.27 and the torch/torchaudio 2.11.0 pair were uploaded after that date, so uv filters them out. Remove the arg (per package: `UV_EXCLUDE_NEWER_PACKAGE`); the image installs wheels only (`--no-build`) |
| a transcription dies with `ran out of the GPU` | the card is someone else's: `GET /api/health` → `cuda.free_gb` says how much is left, and `nvidia-smi` who has it. The pipeline hands the 9 GB back as soon as the transcript is in, so a job that transcribed before this one cannot be the one holding it any more; a translator that was never unloaded is (`translator_loaded` in the same health answer) |
| `model name is missing from the request` | a name was never found and the empty answer was kept. The translator's `/models` list was empty when it was asked (it answers before its folder is scanned), and the router has no model to load: `GET /api/health` → `mt_models` says what it has now |
| `model 'http://llama:9931' not found` | the request named a model the router does not have, and the address is not a name. `GET /api/health` → `mt_models` lists what it has; a `mt_model=` typo is answered there before the job starts |
| a fr/zh job dies on `http://llama:9931 -> ...` | the llama.cpp container is not up, or still loading its 19.5 GB (`docker compose logs llama` waits for "listening on"); `GET /api/health` answers the address the app container asks (`backend_url`) and whether it is up (`translator_ready`) |
| the translated text contains `Traduction en français :` or `**` | an old image without the leak guard, or a translator too small for the prompt shape. The cue is retried with no background information since this branch; check `translator=` in `/api/health` |
| `-m cohere-*` dies on `cohere_asr_v2` (`KeyError`, or `unsupported model type`) | the installed transformers is older than 5.27, the release that added the model type: `GET /api/health` answers `version`, and `docker compose build --no-cache subtitler` installs the pinned one |
| `ImportError: align_word_timestamps requires the torchaudio library` | torchaudio is missing, or torch and torchaudio are not the same build (its ops are compiled against one torch, and loaded from one index). Same fix as the row above |
| the transcript is missing syllables, or a Cue is a single letter | an old image that built cue text from the Aligner's words instead of the Transcript. Only the timings come from the Aligner — a Glossary stops matching when 英伟达 becomes 英达 |
