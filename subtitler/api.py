"""FastAPI app: JSON API + static web UI.

The API is also the curl entry point, for a client with no docker socket: post a
file or a `path=` to /api/transcribe, poll GET /api/jobs/{id}, download
/api/jobs/{id}/file/{srt,vtt,json,muxed,burned}. The websocket is the browser's
convenience; curl never needs it.

The browser still burns and muxes its own copies with ffmpeg.wasm
(app/ffmpeg-client.js), which needs no server round trip. `mux=1` / `burn=1` do the
same job with the server's ffmpeg: that is how a client that only posted a `path=`
gets a finished video back, since it has no copy to write into.
"""

from __future__ import annotations

import os
import time
import uuid
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (
    BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile,
    WebSocket, WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from . import corrections as corr_mod
from . import gguf
from .cancel import Asked, Cancelled
from .config import (AUDIO_LANGS, CHUNK_MINS, INPUT_DIRS,
                     MAX_UPLOAD_BYTES, SUB_LANGS,
                     cuda_status, detect_device, font_for, mem_available_gb, stt_model,
                     stt_models)
from .media import check_tools
from .pipeline import run
from .transcribe import (cohere_ready, default_model, stt_backend_status,
                         transformers_version, vram_free_gb, weights_dir)
# the module, not the names: a job asks the translator through one door, and the tests
# (and a stubbed-out translator) replace what happens behind it
from . import translate as tr_mod

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "app"
WASM_CORE = STATIC / "vendor/ffmpeg/core/dist/esm/ffmpeg-core.wasm"


# checked once at import: a broken ffmpeg shows up in /api/health instead of as a job error
ffmpeg_ok, ffmpeg_error = check_tools()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ffmpeg_ok:
        print(f"warning: ffmpeg toolchain unusable -> {ffmpeg_error}", flush=True)
    # which code the container really started: the image copies it at build time
    print(f"subtitler {app.version}: translator={tr_mod.model_id()} "
          f"({'reachable' if tr_mod.ready() else 'NOT reachable'} "
          f"at {tr_mod.backend()}) model={tr_mod.loaded()} "
          f"source={Path(__file__).resolve().parent}", flush=True)
    yield


app = FastAPI(title="subtitler", version=__version__, lifespan=lifespan)

JOBS: dict[str, dict] = {}

# The cancel flag of each running job, kept out of the job entry on purpose: that one is
# what the API hands to clients, and a threading.Event is not JSON.
_ASKED: dict[str, Asked] = {}
JOBS_DIR = Path(os.environ.get("SUBTITLER_JOBS_DIR", ROOT / "jobs"))
# the two video outputs a job can produce, named the way `download` names them
VIDEO_KINDS = ("muxed", "burned")


@app.get("/api/health")
def health():
    dev = detect_device()
    gpu_ok, gpu_reason = cuda_status()
    stt_ok, stt_why = stt_backend_status()
    warnings = [] if gpu_ok else [f"gpu: {gpu_reason}"]
    if not cohere_ready():
        warnings.append(
            f"no cohere_asr_v2 in transformers {transformers_version()}: the cohere "
            "engines are listed but cannot run (5.27 has the model type; this image "
            "has an older transformers, or one that cannot be imported)")
    return {"ok": True, "version": __version__, "device": dev,
            "ffmpeg": {"ok": ffmpeg_ok, "error": ffmpeg_error},
            # what a job would have to fit into: the STT models answer their own needs
            # in `stt_models[].ram`, and this is the machine's answer right now
            "memory": {"available_gb": mem_available_gb()},
            "cuda": {"ok": gpu_ok, "reason": gpu_reason,
                     # the number the OOM message needed: who has the card, and how much
                     # is left for the weights. None when there is no card to ask
                     "free_gb": vram_free_gb()},
            "models": [m["model"] for m in stt_models()],
            "stt_models": stt_models(),
            "default_model": default_model(), "audio_languages": AUDIO_LANGS,
            "subtitle_languages": SUB_LANGS,
            # the STT engine's own health: `subtitler info` used to be the only way to
            # see these, and an agent has no shell in the container to run it
            "stt": {"deps_ok": stt_ok, "deps": stt_why, "warnings": warnings,
                    "weights": weights_dir(), "chunk_mins": CHUNK_MINS,
                    "transformers": transformers_version()},
            "translator": tr_mod.model_id(),
            "backend_url": tr_mod.backend(),
            "translator_ready": tr_mod.ready(),
            # a router answers empty: this says whether its weights are resident, and
            # None when the server did not tell us (an old llama.cpp without the list)
            "translator_loaded": tr_mod.loaded(),
            # what `mt_model=` may name: the router's own list, loaded or not, with the
            # size and the note from the GGUF catalogue. The page's picker is built from
            # these, so the 5 GB and the 19.5 GB question is legible before it runs.
            "mt_models": _mt_models(),
            "translator_models": gguf.catalog(),
            "source": str(Path(__file__).resolve().parent),
            "wasm": WASM_CORE.exists(),
            "max_upload": MAX_UPLOAD_BYTES,
            # the rules the image ships: the number is how a rebuild is checked, and the
            # page's editor starts from `GET /api/corrections` rather than from here
            "corrections": len(corr_mod.default_rules()),
            "fonts": {lang: (font_for(lang) or {}).get("family") for lang in SUB_LANGS}}


def _mt_models() -> list[dict]:
    """The translator's models as the page sees them: the names the router answers to,
    with the download size and the note of the GGUF that has the same stem.

    The catalogue is what a caller choosing between them needs (`tools/get-model.sh`
    lists the same), and the router's answer to "is it loaded" says why waiting for the
    next request may take a minute.
    """
    known = {Path(m["file"]).stem: m for m in gguf.catalog()}
    return [{**m, "gb": known.get(m["model"], {}).get("gb"),
             "ram": known.get(m["model"], {}).get("ram"),
             "note": known.get(m["model"], {}).get("note")}
            for m in tr_mod.model_details()]


@app.get("/api/corrections")
def corrections_endpoint():
    """The rules the image ships, in the text the page's editor edits.

    The page puts this in a textarea, and what the visitor types back is what the next job
    runs with, kept in the browser rather than here: the server's own file is a default,
    not a place a visitor's edits land. Download/upload is how one browser's edits become
    another's, without a database behind them.
    """
    text = corr_mod.default_text()
    try:
        rules = corr_mod.parse(text)
    except ValueError as exc:
        raise HTTPException(500, f"the image ships a broken corrections file: {exc}")
    return {"text": text, "rules": len(rules)}


@app.post("/api/transcribe")
def transcribe_endpoint(
    background: BackgroundTasks,
    file: UploadFile | None = File(None),
    path: str = Form(""),
    model: str = Form(default_model()),
    language: str = Form("auto"),
    sub_lang: str = Form(""),
    formats: str = Form("srt,vtt,json"),
    backend_url: str = Form(""),
    mt_context: int = Form(0),
    mt_glossary: str = Form(""),
    mt_model: str = Form(""),
    corrections: str = Form(""),
    mux: bool = Form(False),
    burn: bool = Form(False),
    out_dir: str = Form(""),
):
    """Start a job and answer with its id: curl all the way down.

    Two ways to hand over the media: `file=` uploads it (what the browser does, under
    MAX_UPLOAD_BYTES), `path=` names a file that is already on the server, in the jobs
    dir or an INPUT_DIRS mount. The second one is how a client with no docker socket
    processes a 40 GB recording: put the file where the container can see it, and post
    the path. `backend_url` is the one place a run asks for a translator somewhere
    other than BACKEND_URL; the mt_* fields are the CLI's --mt-* flags. `mt_model=`
    names which of the translator's models answers: `/api/health` lists them under
    `mt_models`, and a job that asks for the 7B and the next for the 30B is why the
    translator container starts empty and loads the one asked for.

    `mux=1` adds the subtitle track to a copy of the video (no re-encode), `burn=1`
    bakes the cues into the picture: both need a video input, and both answer in the
    job's `download` map as `muxed` / `burned`.

    `out_dir=` moves the whole output elsewhere: by default a job writes in its own
    folder under the jobs dir, and `out_dir=` names a folder the container may write
    in (the same allow-list as `path=`), which is how a `path=` job puts the finished
    video back beside the one it read.

    `corrections=` is the JSON of rules that rewrite the transcript — see `GET
    /api/corrections` for the document and the defaults. Send nothing and the job uses
    the rules that ship with the image; send your own and they replace them, which is
    what the page's editor does from what it kept in the browser. It is answered here
    rather than at the first corrected cue: a rule with a missing bracket is a whole
    movie's worth of transcription wasted.
    """
    if not ffmpeg_ok:
        raise HTTPException(503, f"ffmpeg toolchain unusable: {ffmpeg_error}")
    if bool(file) == bool(path):
        raise HTTPException(400, "send exactly one of file= or path=")
    try:
        stt_model(model)      # a whisper name is answered with the models there are
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    if mt_model and (why := tr_mod.unknown_model(mt_model)):
        # asked now rather than after the transcription: the translator answers 400 for
        # a name it does not know, and that was one cue from the end of a 2 h movie
        raise HTTPException(400, why)
    try:
        rules = corr_mod.parse(corrections) if corrections else corr_mod.default_rules()
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    where = _server_dir(out_dir) if out_dir else job_dir

    if path:
        src = _on_server(path)
    else:
        src = job_dir / Path(file.filename or "input").name
        written = 0
        with src.open("wb") as f:
            while chunk := file.file.read(1 << 20):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    f.close()
                    src.unlink(missing_ok=True)
                    raise HTTPException(
                        413,
                        f"upload over {MAX_UPLOAD_BYTES // 1024 ** 2} MB: put the file in "
                        f"{JOBS_DIR} (or an input dir the container mounts) and post it as "
                        "path=, then poll the job: the server reads the file where it is",
                    )
                f.write(chunk)

    JOBS[job_id] = {"status": "queued", "progress": 0.0, "message": "queued",
                    "source": src.name, "model": model, "started": time.time()}
    _ASKED[job_id] = Asked()
    background.add_task(
        _execute, job_id, src, where, model, language or "auto", sub_lang or None,
        [x.strip() for x in formats.split(",") if x.strip()],
        {"backend_url": backend_url or None,
         "translate_context": mt_context or None,
         "translate_glossary": _on_server(mt_glossary) if mt_glossary else None,
         "translate_model": mt_model or None,
         "corrections": rules,
         "mux": mux, "burn_in": burn},
    )
    return {"job_id": job_id}


def _server_dir(raw: str) -> Path:
    """A folder the job may write in, on the same short list of roots as `path=`.

    Without it a job writes in its own folder under the jobs dir, which on the host is
    a folder of the app's choosing; `out_dir=` is how a run says "put the finished
    video back where the input is", and it is checked for the same reason `path=` is:
    an HTTP client must not get to name anywhere on the filesystem.
    """
    p = Path(raw)
    if not p.is_absolute():
        p = JOBS_DIR / p
    p = p.resolve()
    roots = [JOBS_DIR.resolve()] + [r.resolve() for r in INPUT_DIRS]
    if not any(p == r or p.is_relative_to(r) for r in roots):
        raise HTTPException(
            400,
            f"out_dir={raw} is not inside {JOBS_DIR} or an input dir "
            f"({', '.join(str(r) for r in INPUT_DIRS)})",
        )
    p.mkdir(parents=True, exist_ok=True)
    return p


def _on_server(raw: str) -> Path:
    """A path the caller names instead of uploading: allowed roots only.

    This is a read of the server's filesystem by an unauthenticated client, so the
    roots are the whole policy — no config file, no /etc/passwd, no other job's audio.
    """
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = JOBS_DIR / p            # relative to the jobs dir, which is where uploads land
    p = p.resolve()
    roots = [JOBS_DIR.resolve()] + [r.resolve() for r in INPUT_DIRS]
    if not any(p.is_relative_to(r) for r in roots):
        raise HTTPException(400, f"path must be inside {' or '.join(map(str, roots))}")
    if not p.is_file():
        raise HTTPException(404, f"no such file on the server: {raw}")
    return p


def _execute(job_id: str, src: Path, out_dir: Path, model: str, language: str,
             sub_lang: str | None, formats: list[str], mt: dict) -> None:
    job = JOBS[job_id]
    job["status"] = "running"
    phases = _phases(bool(sub_lang) and sub_lang != (language or "auto"))
    try:
        res = run(src, out_dir=out_dir, model=model, audio_lang=language,
                  sub_lang=sub_lang, formats=formats,
                  progress=_progress_cb(job_id, phases), stage=_stage_cb(job_id),
                  phase=_phase_cb(job_id), cancel=_ASKED.get(job_id), **mt)
    except Cancelled as e:
        # the page asked for this, and it is not a failure: the pipeline already handed
        # the weights back on the way out, which is the part worth saying on a 12 GB
        # card, and where the stop landed is what the checkpoint put in the exception
        job["status"] = "cancelled"
        job["message"] = (f"{e}: nothing was written, and the GPU was freed for the "
                          "next job that wants it")
        return
    except Exception as e:
        job.update(status="error", message=str(e))
        if _oom(job_id, e):
            _stop_container()
        return
    job.update(status="done", progress=100.0, message="done", result=res.as_dict())


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    """Ask a running job to stop, and hand back what it was holding.

    Nothing can be stopped mid-word: a part being transcribed is inside `generate()`, and
    the page that asked has to be told that. So the job is *asked*, and stops at its next
    checkpoint — the next part of a recording, the next cue of a translation — while the
    one thing that can be interrupted outright, an ffmpeg child process, is killed there
    and then.

    The memory is why the endpoint exists at all: the 9 GB of STT weights and the
    translator's model belong to a job that stopped caring, and on this card there is
    room for one of them.
    """
    entry = JOBS.get(job_id)
    if not entry:
        raise HTTPException(404, "unknown job")
    if entry["status"] in ("done", "error", "cancelled", "cancelling"):
        # asked too late rather than refused: the page cannot tell a job it lost from
        # one that finished a moment ago
        return {"job_id": job_id, "status": entry["status"], "message": entry["message"]}
    _ASKED.setdefault(job_id, Asked()).ask()
    entry.update(status="cancelling", message="cancelling: stopping at the next checkpoint")
    return {"job_id": job_id, "status": entry["status"], "message": entry["message"]}


def _oom(job_id: str, e: BaseException) -> bool:
    """Should this exception be read as the machine running out of memory?

    The message is rewritten when it is: what the allocator says (`DefaultCPUAllocator:
    can't allocate memory`) is true but not something to act on, and the number one
    thing a person needs is which process is holding the RAM — the translator container,
    20 GB of it, on a box that also wants it for the STT weights.

    An `OutOfMemory` carries its own advice already (which device, how much was free,
    which model to ask for instead), so it is kept rather than replaced.
    """
    from .transcribe import (OutOfMemory, is_out_of_memory, out_of_memory)
    if not is_out_of_memory(e):
        return False
    if not isinstance(e, OutOfMemory):
        JOBS[job_id]["message"] = out_of_memory(
            JOBS[job_id].get("model") or default_model(), detect_device())
    return True


# the page polls the job, so it has to be given the answer before the exit lands
EXIT_AFTER_OOM = 3.0


def _stop_container() -> None:
    """Stop this process after an out-of-memory job.

    An allocator that said no once leaves torch holding what it can, and the next job on
    the same process digs deeper: the container that OOM-killed halfway through a
    transcription took the job, the websocket and the queue with it (2026-12-17). The
    compose restart policy is what turns this into a clean container instead.
    """
    import signal
    import threading
    threading.Timer(EXIT_AFTER_OOM, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()


def _stage_cb(job_id: str):
    def stage(message: str) -> None:
        JOBS[job_id]["message"] = message
    return stage


# The bar of a job is its phases, not one phase's: `progress(done, total)` counts within
# whatever `phase(name)` last named, and each phase gets its slice of the bar. The slice
# is the whole reason the page's bar moved again: a transcription that reaches 99% of its
# own phase left the bar at 99 while the translator generated for an hour, which looked
# like a hung job to anyone watching a 2 h movie (2026-12-17).
#
# "translate" is only asked for when the subtitle language differs from the audio's, so
# its slice goes back to the transcription rather than leaving a hole in the bar.
PHASES = {"extract": (0.0, 5.0), "stt": (5.0, 60.0), "translate": (60.0, 92.0),
          "write": (92.0, 95.0), "video": (95.0, 99.0)}

# what the numbers a phase reports are, for the line under the bar
PHASE_UNITS = {"extract": ("extracting", "s"), "stt": ("transcribing", "s of audio"),
               "translate": ("translating", "characters of source"),
               "write": ("writing", "files"), "video": ("the video", "s")}


def _phases(translating: bool) -> dict[str, tuple[float, float]]:
    """The slices, with the transcription's ending where the translation would begin."""
    if translating:
        return PHASES
    return {**{k: v for k, v in PHASES.items() if k != "translate"},
            "stt": (5.0, 92.0)}


def _phase_cb(job_id: str):
    def phase(name: str) -> None:
        JOBS[job_id]["phase"] = name
    return phase


def _progress_cb(job_id: str, phases: dict[str, tuple[float, float]]):
    def progress(done: float, total: float) -> None:
        if total <= 0:
            return
        job = JOBS[job_id]
        name = job.get("phase") or "stt"
        lo, hi = phases.get(name, (job["progress"], 99.0))
        # a bar that only goes forward is the difference between a job that looks busy
        # and one that looks like it restarted
        job["progress"] = round(max(job["progress"], lo + (hi - lo) * min(1.0, done / total)), 1)
        label, unit = PHASE_UNITS.get(name, (name, ""))
        job["message"] = f"{label} {done:.0f} / {total:.0f} {unit}".strip()
    return progress


def _snapshot(job_id: str) -> dict:
    """One job, the same shape over both ways of watching it."""
    entry = JOBS.get(job_id)
    if not entry:
        return {}
    out = {k: entry[k] for k in ("status", "progress", "message", "source")}
    out["phase"] = entry.get("phase")
    out["job_id"] = job_id
    if entry.get("result"):
        out["result"] = entry["result"]
        out["download"] = {
            fmt: f"/api/jobs/{job_id}/file/{fmt}"
            for fmt in ("srt", "vtt", "json") if fmt in entry["result"]["files"]
        }
        # the finished video a mux=1 / burn=1 run produced, when it produced one
        out["download"].update({
            kind: f"/api/jobs/{job_id}/file/{kind}"
            for kind in VIDEO_KINDS if entry["result"].get(kind)
        })
    return out


@app.get("/api/jobs")
def jobs(limit: int = 20):
    """Recent jobs, newest first: what a client that posted a job polls to find it.

    Nothing here is needed for the happy path — the POST answers with the id — but an
    agent that lost that answer (a proxy cut the connection) still has one call left.
    """
    recent = sorted(JOBS.items(), key=lambda kv: kv[1].get("started", 0), reverse=True)
    return [{"job_id": jid, **{k: e[k] for k in
             ("status", "progress", "message", "source", "started")}}
            for jid, e in recent[:max(0, min(limit, 200))]]


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    return _snapshot(job_id)


@app.websocket("/ws/jobs/{job_id}")
async def job_ws(websocket: WebSocket, job_id: str) -> None:
    """Watch a job the way the browser actually wants to: one connection that answers
    when the state changes, instead of an HTTP request every 800ms until the job ends.

    The shape of the message is exactly the `GET /api/jobs/{id}` body, so the client
    falls back to that endpoint (and does, on a proxy that never negotiated the
    Upgrade: a websocket that cannot connect is an ordinary close)."""
    await websocket.accept()
    try:
        while True:
            if job_id not in JOBS:
                await websocket.send_json({"status": "error", "job_id": job_id,
                                           "message": "unknown job"})
                return
            snap = _snapshot(job_id)
            await websocket.send_json(snap)
            if snap["status"] in ("done", "error", "cancelled"):
                return
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


@app.get("/api/jobs/{job_id}/file/{kind}")
def job_file(job_id: str, kind: str):
    entry = JOBS.get(job_id)
    result = (entry or {}).get("result") or {}
    path = result.get("files", {}).get(kind)
    if not path and kind in VIDEO_KINDS:
        path = result.get(kind)
    if not path or not Path(path).exists():
        raise HTTPException(404, f"no {kind} file for job {job_id}")
    return FileResponse(path, filename=Path(path).name)


@app.get("/api/font")
def font(lang: str = "en"):
    """Font file the browser must load into ffmpeg.wasm to burn `lang`."""
    found = font_for(lang)
    if not found:
        raise HTTPException(404, f"no font installed for {lang}")
    return FileResponse(found["path"], media_type="font/ttf", filename=Path(found["path"]).name)


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")


