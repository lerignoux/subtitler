"""
Subtitler API — FastAPI backend for video subtitle generation.

Handles video upload, audio extraction, Whisper transcription,
subtitle file generation, and WebSocket status streaming.
"""

import asyncio
import os
import shutil
import uuid
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import aiofiles
from fastapi import (
    FastAPI,
    File,
    Form,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    HTTPException,
    BackgroundTasks,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ─── Configuration ───────────────────────────────────────────────────────────

OUTPUT_DIR = Path("/app/api/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CLEANUP_AGE_HOURS = 24

# Supported languages (ISO 639-1)
SUPPORTED_LANGUAGES = {
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "zh": "Chinese",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
}

# ─── Models ──────────────────────────────────────────────────────────────────

class TaskInfo(BaseModel):
    task_id: str
    status: str  # "queued" | "processing" | "completed" | "failed"
    progress: int  # 0-100
    message: str
    file_url: Optional[str] = None
    language: str
    format: str  # "srt" | "embed" | "burn"
    created_at: str
    video_name: str


class TaskSummary(BaseModel):
    task_id: str
    status: str
    progress: int
    message: str
    file_url: Optional[str]
    language: str
    format: str
    created_at: str
    video_name: str


class UploadResponse(BaseModel):
    task_id: str
    status: str
    message: str


# ─── Task Store ──────────────────────────────────────────────────────────────

class TaskStore:
    """In-memory task store with automatic cleanup."""

    def __init__(self):
        self._tasks: dict[str, dict] = {}
        self._websocket_clients: dict[str, list[WebSocket]] = {}

    def create_task(
        self,
        task_id: str,
        video_name: str,
        language: str,
        fmt: str,
    ) -> dict:
        task = {
            "task_id": task_id,
            "status": "queued",
            "progress": 0,
            "message": "Task created",
            "file_url": None,
            "language": language,
            "format": fmt,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "video_name": video_name,
            "video_path": None,
            "audio_path": None,
            "srt_path": None,
            "output_path": None,
        }
        self._tasks[task_id] = task
        return task

    def update_task(self, task_id: str, **kwargs) -> Optional[dict]:
        task = self._tasks.get(task_id)
        if not task:
            return None
        for key, value in kwargs.items():
            if key in task:
                task[key] = value
        return task

    def get_task(self, task_id: str) -> Optional[dict]:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[dict]:
        return list(self._tasks.values())

    def delete_task(self, task_id: str) -> bool:
        # Close websocket connections
        if task_id in self._websocket_clients:
            for client in self._websocket_clients[task_id]:
                try:
                    asyncio.get_event_loop().run_until_complete(client.close())
                except Exception:
                    pass
            del self._websocket_clients[task_id]
        # Clean up files
        task = self._tasks.get(task_id)
        if task:
            task_dir = Path(task.get("video_path", "")).parent
            if task_dir.exists():
                shutil.rmtree(task_dir, ignore_errors=True)
        # Remove from store
        return self._tasks.pop(task_id, None) is not None

    @property
    def websocket_clients(self) -> dict[str, list[WebSocket]]:
        return self._websocket_clients

    def add_websocket(self, task_id: str, ws: WebSocket):
        if task_id not in self._websocket_clients:
            self._websocket_clients[task_id] = []
        self._websocket_clients[task_id].append(ws)

    def remove_websocket(self, task_id: str, ws: WebSocket):
        clients = self._websocket_clients.get(task_id, [])
        if ws in clients:
            clients.remove(ws)
        if not clients:
            self._websocket_clients.pop(task_id, None)

    async def cleanup_old_tasks(self):
        """Remove tasks and files older than CLEANUP_AGE_HOURS."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=CLEANUP_AGE_HOURS)
        to_delete = []
        for task_id, task in self._tasks.items():
            created = datetime.fromisoformat(task["created_at"])
            if created < cutoff:
                to_delete.append(task_id)
        for task_id in to_delete:
            print(f"Cleaning up expired task: {task_id}")
            self.delete_task(task_id)

    def task_to_response(self, task_id: str) -> Optional[dict]:
        task = self._tasks.get(task_id)
        if not task:
            return None
        return {
            "task_id": task["task_id"],
            "status": task["status"],
            "progress": task["progress"],
            "message": task["message"],
            "file_url": task["file_url"],
            "language": task["language"],
            "format": task["format"],
            "created_at": task["created_at"],
            "video_name": task["video_name"],
        }


# Global task store
task_store = TaskStore()


# ─── Background Processing ───────────────────────────────────────────────────

async def run_transcription(
    task_id: str,
    video_path: Path,
    language: str,
    fmt: str,
):
    """Background task: extract audio, transcribe with Whisper, generate output."""
    task_dir = video_path.parent

    try:
        # Step 1: Extract audio
        await _update_task(
            task_id,
            status="processing",
            progress=10,
            message="Extracting audio from video...",
        )

        audio_path = task_dir / "audio.mp3"
        import subprocess

        extract_cmd = [
            "ffmpeg",
            "-y",
            "-i", str(video_path),
            "-vn",
            "-ar", "44100",
            "-ac", "1",
            "-b:a", "192k",
            str(audio_path),
        ]
        result = await asyncio.create_subprocess_exec(
            *extract_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await result.communicate()

        if result.returncode != 0:
            error_msg = stderr.decode()[:500]
            await _update_task(task_id, status="failed", message=f"Audio extraction failed: {error_msg}")
            return

        # Step 2: Whisper transcription
        await _update_task(
            task_id,
            progress=30,
            message="Running Whisper transcription...",
        )

        import whisper_timestamped as whisper

        print(f"Loading Whisper model (language={language})...")
        model = whisper.load_model("base")
        print("Whisper model loaded.")

        result = whisper.transcribe(
            model,
            str(audio_path),
            language=language if language and language != "auto" else None,
        )

        # Step 3: Generate SRT
        await _update_task(
            task_id,
            progress=60,
            message="Generating subtitle file...",
        )

        srt_path = task_dir / "subtitles.srt"
        srt_content = whisper.formats.srt.format_subtitle(result)
        async with aiofiles.open(srt_path, "w", encoding="utf-8") as f:
            await f.write(srt_content)

        # Step 4: Apply format (srt / embed / burn)
        if fmt == "srt":
            await _update_task(
                task_id,
                progress=80,
                message="SRT file generated.",
            )
            await _update_task(
                task_id,
                status="completed",
                progress=100,
                message="Done! SRT file ready for download.",
                file_url=f"/output/{task_id}/subtitles.srt",
            )
        elif fmt in ("embed", "burn"):
            await _update_task(
                task_id,
                progress=70,
                message=f"Embedding/burning subtitles into video...",
            )
            output_path = task_dir / f"output_{fmt}.mp4"

            if fmt == "burn":
                embed_cmd = [
                    "ffmpeg", "-y",
                    "-i", str(video_path),
                    "-vf", f"subtitles={srt_path}",
                    "-c:a", "copy",
                    str(output_path),
                ]
            else:  # embed
                embed_cmd = [
                    "ffmpeg", "-y",
                    "-i", str(video_path),
                    "-i", str(srt_path),
                    "-c:v", "copy",
                    "-c:a", "copy",
                    "-c:s", "mov_text",
                    "-metadata:s:s:0", "language=eng",
                    str(output_path),
                ]

            embed_result = await asyncio.create_subprocess_exec(
                *embed_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await embed_result.communicate()

            if embed_result.returncode != 0:
                stderr_text = (await embed_result.stderr.read()).decode()[:500]
                await _update_task(
                    task_id,
                    status="failed",
                    message=f"Video processing failed: {stderr_text}",
                )
                return

            await _update_task(
                task_id,
                status="completed",
                progress=100,
                message=f"Done! Video with {fmt} subtitles ready.",
                file_url=f"/output/{task_id}/output_{fmt}.mp4",
                output_path=str(output_path),
            )

    except Exception as e:
        await _update_task(
            task_id,
            status="failed",
            message=f"Transcription failed: {str(e)}",
        )
        print(f"Error processing task {task_id}: {e}", exc_info=True)


async def _update_task(task_id: str, **kwargs):
    """Update task in store and broadcast to WebSocket clients."""
    task_store.update_task(task_id, **kwargs)
    clients = task_store.websocket_clients.get(task_id, [])
    msg = json.dumps(task_store.task_to_response(task_id))
    for client in clients:
        try:
            await client.send_text(msg)
        except Exception:
            task_store.remove_websocket(task_id, client)


# ─── App Lifecycle ───────────────────────────────────────────────────────────

async def background_cleanup():
    """Periodically clean up old tasks."""
    while True:
        await asyncio.sleep(3600)  # every hour
        await task_store.cleanup_old_tasks()


# ─── FastAPI App ─────────────────────────────────────────────────────────────

app = FastAPI(title="Subtitler API", version="1.0.0")

# CORS
origins = ["http://localhost", "http://localhost:80", "http://localhost:9001"]
if os.environ.get("HOST"):
    origins.append(os.environ["HOST"])

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/languages")
async def list_languages():
    """Return list of supported languages."""
    return {"languages": [
        {"code": code, "name": name}
        for code, name in SUPPORTED_LANGUAGES.items()
    ]}


@app.post("/upload", response_model=UploadResponse)
async def upload_video(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    format: str = Form("srt"),
):
    """
    Upload a video for subtitle generation.

    Returns a task_id immediately; connect to WS for progress updates.
    """
    # Validate format
    if format not in ("srt", "embed", "burn"):
        raise HTTPException(400, f"Invalid format: {format}. Must be srt, embed, or burn.")

    # Validate language
    if language != "auto" and language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            400,
            f"Unsupported language: {language}. "
            f"Supported: {', '.join(SUPPORTED_LANGUAGES.keys())}",
        )

    # Create task directory
    task_id = str(uuid.uuid4())
    task_dir = OUTPUT_DIR / task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    video_path = task_dir / file.filename
    await file.save(video_path)

    # Create task record
    task_store.create_task(task_id, file.filename, language, format)

    # Start background transcription
    asyncio.create_task(
        run_transcription(task_id, video_path, language, format)
    )

    return UploadResponse(
        task_id=task_id,
        status="processing",
        message="Transcription started",
    )


@app.get("/tasks")
async def list_all_tasks():
    """List all active tasks."""
    return [task_store.task_to_response(t["task_id"]) for t in task_store.list_tasks()]


@app.get("/tasks/{task_id}")
async def get_task(task_id: str):
    """Get status of a specific task."""
    task = task_store.get_task(task_id)
    if not task:
        raise HTTPException(404, f"Task {task_id} not found")
    return task_store.task_to_response(task_id)


@app.websocket("/ws/{task_id}")
async def websocket_task_status(websocket: WebSocket, task_id: str):
    """
    WebSocket endpoint for real-time task status updates.
    Connect to ws://api/ws/{task_id} to receive progress updates.
    """
    task = task_store.get_task(task_id)
    if not task:
        await websocket.close(code=404, reason="Task not found")
        return

    await websocket.accept()
    task_store.add_websocket(task_id, websocket)

    try:
        # Send current status immediately
        await websocket.send_text(json.dumps(task_store.task_to_response(task_id)))

        # Keep connection alive
        while True:
            await asyncio.sleep(30)
            # Check if task is done; if so, we don't close — client can disconnect
    except WebSocketDisconnect:
        task_store.remove_websocket(task_id, websocket)
    except Exception:
        task_store.remove_websocket(task_id, websocket)


@app.get("/output/{task_id}/{filename}")
async def download_output(task_id: str, filename: str):
    """
    Download the generated file (SRT or processed video).
    """
    task = task_store.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")

    file_path = OUTPUT_DIR / task_id / filename

    if not file_path.exists():
        raise HTTPException(404, f"File not found: {filename}")

    content_type = "text/plain" if filename.endswith(".srt") else "video/mp4"
    return FileResponse(
        str(file_path),
        media_type=content_type,
        filename=filename,
    )


@app.delete("/tasks/{task_id}")
async def delete_task(task_id: str):
    """Delete a task and its files."""
    task = task_store.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")

    task_store.delete_task(task_id)
    return {"message": f"Task {task_id} deleted"}


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=80)
