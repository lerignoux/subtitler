"""FastAPI app: JSON API + static web UI.

The server only does STT + subtitle files. Video output (burn-in, subtitle
track muxing) happens in the browser with ffmpeg.wasm, see app/ffmpeg-client.js.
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

from .config import (AUDIO_LANGS, MAX_UPLOAD_BYTES, MT_SERVER, SUB_LANGS,
                     cuda_status, detect_device, font_for, stt_model, stt_models)
from .media import check_tools
from .pipeline import run
from .transcribe import default_model
from .translate import is_served as translator_served
from .translate import model_id as translator_id
from .translate import ready as translator_ready

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "app"
WASM_CORE = STATIC / "vendor/ffmpeg/core/dist/esm/ffmpeg-core.wasm"

DEFAULT_HOST = os.environ.get("SUBTITLER_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("SUBTITLER_PORT", "8765"))

# checked once at import: a broken ffmpeg shows up in /api/health instead of as a job error
ffmpeg_ok, ffmpeg_error = check_tools()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ffmpeg_ok:
        print(f"warning: ffmpeg toolchain unusable -> {ffmpeg_error}", flush=True)
    # the image copies the package at build time, so this is the only way to see from
    # `docker compose logs` which code the container really started
    print(f"subtitler {app.version}: translator={translator_id()} "
          f"({'served' if translator_served() else 'in process'}, "
          f"{'reachable' if translator_ready() else 'not reachable'}) "
          f"source={Path(__file__).resolve().parent}", flush=True)
    yield


app = FastAPI(title="subtitler", version="0.1.0", lifespan=lifespan)

JOBS: dict[str, dict] = {}
JOBS_DIR = Path(os.environ.get("SUBTITLER_JOBS_DIR", ROOT / "jobs"))


@app.get("/api/health")
def health():
    dev = detect_device()
    gpu_ok, gpu_reason = cuda_status()
    return {"ok": True, "device": dev, "ffmpeg": {"ok": ffmpeg_ok, "error": ffmpeg_error},
            "cuda": {"ok": gpu_ok, "reason": gpu_reason},
            "models": [m["model"] for m in stt_models()],
            "stt_models": stt_models(),
            "default_model": default_model(), "audio_languages": AUDIO_LANGS,
            "subtitle_languages": SUB_LANGS,
            "translator": translator_id(),
            "translator_server": MT_SERVER or None,
            "translator_ready": translator_ready(),
            "source": str(Path(__file__).resolve().parent),
            "wasm": WASM_CORE.exists(),
            "max_upload": MAX_UPLOAD_BYTES,
            "fonts": {lang: (font_for(lang) or {}).get("family") for lang in SUB_LANGS}}


@app.post("/api/transcribe")
def transcribe_endpoint(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    model: str = Form(default_model()),
    language: str = Form("auto"),
    sub_lang: str = Form(""),
    formats: str = Form("srt,vtt,json"),
):
    if not ffmpeg_ok:
        raise HTTPException(503, f"ffmpeg toolchain unusable: {ffmpeg_error}")
    try:
        stt_model(model)      # a whisper name is answered with the models there are
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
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
                    f"upload over {MAX_UPLOAD_BYTES // 1024 ** 2} MB: run "
                    f"`subtitler <file> --server http://{DEFAULT_HOST}:{DEFAULT_PORT}` "
                    "instead, it extracts the audio locally and only uploads that",
                )
            f.write(chunk)

    JOBS[job_id] = {"status": "queued", "progress": 0.0, "message": "queued",
                    "source": src.name, "started": time.time()}
    background.add_task(
        _execute, job_id, src, model, language or "auto", sub_lang or None,
        [x.strip() for x in formats.split(",") if x.strip()],
    )
    return {"job_id": job_id}


def _execute(job_id: str, src: Path, model: str, language: str,
             sub_lang: str | None, formats: list[str]) -> None:
    job = JOBS[job_id]
    job["status"] = "running"
    try:
        res = run(src, out_dir=src.parent, model=model, audio_lang=language,
                  sub_lang=sub_lang, formats=formats,
                  progress=_progress_cb(job_id), stage=_stage_cb(job_id))
    except Exception as e:
        job.update(status="error", message=str(e))
        return
    job.update(status="done", progress=100.0, message="done", result=res.as_dict())


def _stage_cb(job_id: str):
    def stage(message: str) -> None:
        JOBS[job_id]["message"] = message
    return stage


def _progress_cb(job_id: str):
    def progress(done: float, total: float) -> None:
        if total > 0:
            job = JOBS[job_id]
            job["progress"] = round(min(99.0, 100.0 * done / total), 1)
            job["message"] = f"transcribing {done:.0f} / {total:.0f} s"
    return progress


def _snapshot(job_id: str) -> dict:
    """One job, the same shape over both ways of watching it."""
    entry = JOBS.get(job_id)
    if not entry:
        return {}
    out = {k: entry[k] for k in ("status", "progress", "message", "source")}
    out["job_id"] = job_id
    if entry.get("result"):
        out["result"] = entry["result"]
        out["download"] = {
            fmt: f"/api/jobs/{job_id}/file/{fmt}"
            for fmt in ("srt", "vtt", "json") if fmt in entry["result"]["files"]
        }
    return out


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
            if snap["status"] in ("done", "error"):
                return
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


@app.get("/api/jobs/{job_id}/file/{kind}")
def job_file(job_id: str, kind: str):
    entry = JOBS.get(job_id)
    path = ((entry or {}).get("result") or {}).get("files", {}).get(kind)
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


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, jobs_dir: str = "jobs") -> None:
    import uvicorn

    global JOBS_DIR
    JOBS_DIR = Path(jobs_dir).resolve()
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    uvicorn.run(app, host=host, port=port)
