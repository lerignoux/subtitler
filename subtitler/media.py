"""ffmpeg helpers: probe input, extract 16kHz mono wav, burn subtitles."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from .cancel import Cancelled

try:                       # stdlib, C speed; gone in 3.13, hence the fallback in _rms
    import audioop as _AUDIOOP
except ModuleNotFoundError:
    _AUDIOOP = None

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


def _run(cmd: list[str], cancel=None) -> subprocess.CompletedProcess:
    """ffmpeg or ffprobe, killable by a job that was cancelled.

    A child process is the one part of a job that can be stopped outright: a burn of a
    2 h movie re-encodes for an hour after the page stopped caring, and takes the CPU
    and the output file with it. Without a job to watch this is plain `subprocess.run`:
    ffprobe's JSON goes down a pipe, and a pipe nobody reads deadlocks the child, so
    only the long calls pass `cancel=`, and only those are polled.
    """
    if cancel is None:
        return subprocess.run(cmd, capture_output=True, text=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    while p.poll() is None:
        if cancel():
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            raise Cancelled(f"cancelled {Path(cmd[-1]).name}")
        time.sleep(0.2)
    return subprocess.CompletedProcess(cmd, p.returncode, p.stdout.read(), p.stderr.read())


def extract_compressed(path: Path, out_opus: Path, cancel=None) -> Path:
    """16 kHz mono opus: all the server needs for STT (~360 KB/min)."""
    check_ffmpeg()
    out_opus.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-loglevel", "error", "-i", str(path),
        "-vn", "-map", "a:0?", "-ac", "1", "-ar", "16000",
        "-c:a", "libopus", "-b:a", "48k", str(out_opus),
    ]
    p = _run(cmd, cancel)
    if p.returncode != 0 or not out_opus.exists() or out_opus.stat().st_size == 0:
        raise RuntimeError(f"audio extraction failed: {p.stderr.strip()[-800:]}")
    return out_opus


def mux_subtitles(video: Path, srt: Path, out: Path, cancel=None) -> Path:
    """Add an srt track without re-encoding (mkv -> srt, mp4/mov -> mov_text)."""
    check_ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    codec = "mov_text" if out.suffix.lower() in (".mp4", ".m4v", ".mov") else "srt"
    cmd = [
        FFMPEG, "-y", "-loglevel", "error", "-i", str(video), "-i", str(srt),
        "-c", "copy", "-c:s", codec, str(out),
    ]
    p = _run(cmd, cancel)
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


def extract_audio(path: Path, out_wav: Path, cancel=None) -> Path:
    """Extract audio to 16 kHz mono pcm16 wav: what the transcriber and the energy
    profile both read without a decoder in the way."""
    check_ffmpeg()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-loglevel", "error", "-i", str(path),
        "-vn", "-map", "a:0?", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(out_wav),
    ]
    p = _run(cmd, cancel)
    if p.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size == 0:
        raise RuntimeError(f"audio extraction failed: {p.stderr.strip()[-800:]}")
    return out_wav


def output_path_for(src: Path, out_dir: Path, suffix: str, ext: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{src.stem}{suffix}{ext}"


def audio_duration(path: Path) -> float:
    """Seconds of audio in the file (ffprobe, no decode)."""
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
         "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True)
    try:
        return float(p.stdout.strip())
    except ValueError:
        raise RuntimeError(f"could not read the length of {path}: "
                           f"{p.stderr.strip() or 'ffprobe answered nothing'}")


def _rms(fragment: bytes) -> float:
    """Loudness of a PCM16 block, 0..1. audioop is C speed and stdlib; the fallback is
    for a python built without it."""
    if _AUDIOOP is not None:
        return _AUDIOOP.rms(fragment, 2) / 32768.0
    import struct
    n = len(fragment) // 2
    if not n:
        return 0.0
    return (sum(v * v for v in struct.unpack(f"<{n}h", fragment[: 2 * n])) / n) ** 0.5 / 32768.0


def energy_profile(path: Path, block_ms: int = 50) -> tuple[float, list[float]]:
    """How loud the audio is, per block: (seconds per block, [0..1 per block]).

    A 2 h recording is 230 M samples, and this only decides where to cut, so it is read
    block by block: the profile of 2 h is 144 k floats, the file never is.
    """
    import wave
    with wave.open(str(path), "rb") as w:
        sr, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if channels != 1 or width != 2:
            raise RuntimeError(
                f"{path.name}: expected the 16 kHz mono pcm16 wav this pipeline makes, "
                f"got {channels} channel {width * 8}-bit")
        block = max(int(round(sr * block_ms / 1000)), 1)
        levels = []
        while True:
            frames = w.readframes(block)
            if not frames:
                break
            levels.append(_rms(frames))
    return block / sr, levels


def quiet_point(levels: list[float], block_secs: float, lo: float, hi: float,
                target: float) -> float:
    """The quietest second-long stretch in [lo, hi] seconds, closest to `target` when
    two sound alike.

    The window is a second, not a sample: a 20 ms click reads as silence and is the
    worst place to cut a word in half.
    """
    if not levels:
        return target
    span = max(int(round(1.0 / block_secs)), 1)
    lo_b, hi_b = int(lo / block_secs), int(hi / block_secs)
    if hi_b - lo_b < span:
        return target
    running, best, best_at = 0.0, None, target
    for i in range(lo_b, min(hi_b, len(levels))):
        running += levels[i]
        if i - lo_b >= span:
            running -= levels[i - span]
        if i - lo_b + 1 >= span:
            mean = running / span
            start = (i - span + 1) * block_secs
            if best is None or mean < best - 1e-9 or (
                    abs(start - target) < abs(best_at - target) and mean < best + 1e-9):
                best, best_at = mean, start
    return best_at


def quiet_cuts(total: float, levels: list[float], block_secs: float, chunk_secs: float,
               drift_secs: float = 120.0, min_secs: float | None = None) -> list[float]:
    """Cut points for a long recording: `chunk_secs` apart, moved to the quietest
    stretch within `drift_secs` of the target so a cut does not land mid-word.

    A part shorter than a quarter of the plan is not worth a part: the last cut is
    dropped rather than leaving a stub at the end of the recording.
    """
    if min_secs is None:
        min_secs = max(10.0, chunk_secs / 4)
    cuts: list[float] = []
    target = float(chunk_secs)
    while target <= total - min_secs:
        floor = (cuts[-1] if cuts else 0.0) + min_secs
        lo, hi = max(target - drift_secs, floor), min(target + drift_secs, total - min_secs)
        if hi <= lo:
            break
        cuts.append(quiet_point(levels, block_secs, lo, hi, target))
        target = cuts[-1] + chunk_secs
    return cuts


def part_path(audio: Path, n: int) -> Path:
    """Where chunk n of the audio lives, next to it and as hidden as it is."""
    return audio.parent / f"{audio.name}.part{n:02d}.wav"


def slice_audio(src: Path, start: float, end: float, dst: Path, cancel=None) -> Path:
    """Seconds [start, end) of a wav, re-cut at those marks (fast seek: the input is
    PCM, so ffmpeg can jump to the byte)."""
    check_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{start:.3f}",
           "-t", f"{end - start:.3f}", "-i", str(src), "-c:a", "pcm_s16le", str(dst)]
    p = _run(cmd, cancel)
    if p.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        raise RuntimeError(f"could not cut {src.name} at {start}-{end}: {p.stderr.strip()[-400:]}")
    return dst
