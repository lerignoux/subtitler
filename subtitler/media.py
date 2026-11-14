"""ffmpeg helpers: probe input, extract 16kHz mono wav, burn subtitles."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v", ".wmv", ".ogv"}
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus", ".oga", ".mka", ".wma"}

# containers that can carry a subtitle track with their own subtitle codec
MP4_LIKE = {".mp4", ".m4v", ".mov"}


def subtitle_output_ext(video: Path) -> str:
    """Container we can mux subtitles into: keep mp4/mov, everything else becomes mkv."""
    return video.suffix.lower() if video.suffix.lower() in MP4_LIKE else ".mkv"


def check_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found. Install it (install.sh does it for you).")


def check_tools() -> tuple[bool, str]:
    """Are ffmpeg and ffprobe runnable? Catches broken installs (missing shared libs)."""
    for tool in (FFMPEG, "ffprobe"):
        try:
            subprocess.run([tool, "-version"], capture_output=True, text=True, check=True)
        except (FileNotFoundError, OSError, subprocess.CalledProcessError) as exc:
            detail = (getattr(exc, "stderr", None) or str(exc)).strip()
            return False, f"{tool}: {detail}"
    return True, ""


def extract_compressed(path: Path, out_opus: Path) -> Path:
    """16 kHz mono opus: all the server needs for STT (~360 KB/min)."""
    check_ffmpeg()
    out_opus.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-loglevel", "error", "-i", str(path),
        "-vn", "-map", "a:0?", "-ac", "1", "-ar", "16000",
        "-c:a", "libopus", "-b:a", "48k", str(out_opus),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not out_opus.exists() or out_opus.stat().st_size == 0:
        raise RuntimeError(f"audio extraction failed: {p.stderr.strip()[-800:]}")
    return out_opus


def mux_subtitles(video: Path, srt: Path, out: Path) -> Path:
    """Add an srt track without re-encoding (mkv -> srt, mp4/mov -> mov_text)."""
    check_ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    codec = "mov_text" if out.suffix.lower() in (".mp4", ".m4v", ".mov") else "srt"
    cmd = [
        FFMPEG, "-y", "-loglevel", "error", "-i", str(video), "-i", str(srt),
        "-c", "copy", "-c:s", codec, str(out),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"muxing failed: {p.stderr.strip()[-800:]}")
    return out


def probe(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        data = json.loads(out)
    except FileNotFoundError:
        raise RuntimeError("ffprobe not found. Install ffmpeg.")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffprobe failed: {e.stderr.strip()}")

    has_video = any(s.get("codec_type") == "video" for s in data.get("streams", []))
    duration = float(data.get("format", {}).get("duration", 0) or 0)
    return {"path": path, "has_video": has_video, "duration": duration, "raw": data}


def extract_audio(path: Path, out_wav: Path) -> Path:
    """Extract audio to 16kHz mono wav (what whisper wants)."""
    check_ffmpeg()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-loglevel", "error", "-i", str(path),
        "-vn", "-map", "a:0?", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(out_wav),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size == 0:
        raise RuntimeError(f"audio extraction failed: {p.stderr.strip()[-800:]}")
    return out_wav


def output_path_for(src: Path, out_dir: Path, suffix: str, ext: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{src.stem}{suffix}{ext}"
