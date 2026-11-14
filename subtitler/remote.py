"""Run the heavy video work locally, use a subtitler server only for STT.

For files too big to upload: extract a 16 kHz mono opus track with the local
ffmpeg, POST that to the server, fetch the subtitles back, then mux or burn
them into the original file locally.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from . import burn as burn_mod
from .config import DEFAULT_MODEL
from .media import extract_compressed, mux_subtitles, subtitle_output_ext
from .pipeline import Result


class RemoteError(RuntimeError):
    pass


def _request(url: str, data: bytes | None = None, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            body = json.loads(body).get("detail", body)
        except ValueError:
            pass
        raise RemoteError(f"{url} -> {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RemoteError(f"{url} -> {e.reason}") from e


def _multipart(path: Path, fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                 f'filename="{path.name}"\r\nContent-Type: audio/ogg\r\n\r\n'.encode())
    parts.append(path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _get_json(url: str) -> dict:
    return json.loads(_request(url))


def _poll(url: str, job_id: str, progress=None) -> dict:
    while True:
        job = _get_json(f"{url}/api/jobs/{job_id}")
        if job["status"] == "done":
            return job
        if job["status"] == "error":
            raise RemoteError(job["message"])
        if progress:
            progress(job)
        time.sleep(1.0)


def process(source: Path, server: str, out_dir: Path | None = None,
            model: str = DEFAULT_MODEL, audio_lang: str = "auto",
            sub_lang: str | None = None, formats: list[str] | None = None,
            burn_in: bool = False, mux: bool = False, keep_audio: bool = False,
            progress=None) -> Result:
    """source -> local opus -> server STT -> local srt (+ optional local mux/burn)."""
    t0 = time.time()
    source = Path(source).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)

    url = server.rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise RemoteError(f"server must be a full URL, got {server!r}")
    out_dir = Path(out_dir or source.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = list(formats or ["srt"])
    if (mux or burn_in) and "srt" not in formats:
        formats.append("srt")

    if progress:
        progress({"message": "extracting audio locally", "progress": 0.0})
    opus = out_dir / f".{source.stem}.audio.opus"
    extract_compressed(source, opus)

    try:
        body, ctype = _multipart(opus, {
            "model": model, "language": audio_lang,
            "sub_lang": sub_lang or "", "formats": ",".join(formats),
        })
        job_id = json.loads(_request(f"{url}/api/transcribe", body,
                                     {"Content-Type": ctype}))["job_id"]
        job = _poll(url, job_id, progress=progress)
        result = job["result"]

        suffix = f".{result['subtitle_language']}" if result["subtitle_language"] != result["language"] else ""
        files = {}
        for kind in job["download"]:
            data = _request(f"{url}/api/jobs/{job_id}/file/{kind}")
            target = out_dir / f"{source.stem}{suffix}.{kind}"
            target.write_bytes(data)
            files[kind] = target

        burned = muxed = None
        if burn_in or mux:
            srt = files["srt"]
            if burn_in:
                burned = burn_mod.burn(source, srt, out_dir / f"{source.stem}.subbed.mkv",
                                       style=burn_mod.style_for(result["subtitle_language"]))
            if mux:
                muxed = mux_subtitles(source, srt,
                                      out_dir / f"{source.stem}.subbed{subtitle_output_ext(source)}")
    finally:
        if not keep_audio:
            opus.unlink(missing_ok=True)

    return Result(
        source=source, out_dir=out_dir, language=result["language"],
        language_probability=result["language_probability"],
        subtitle_language=result["subtitle_language"], duration=result["duration"],
        model=result["model"], device=result["device"] + " (server)",
        files=files, burned=burned, muxed=muxed, elapsed=time.time() - t0,
    )
