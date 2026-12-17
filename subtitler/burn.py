"""Burn subtitles into video with ffmpeg (libass)."""

from __future__ import annotations

import shutil
from pathlib import Path

from .config import BURN_STYLE
from .media import _run, check_ffmpeg


def burn(video: Path, srt: Path, out: Path, style: str = BURN_STYLE, cancel=None) -> Path:
    """The one stage that re-encodes the picture: an hour of a 2 h movie, and the only
    one a cancelled job has to kill rather than skip (`cancel=`)."""
    check_ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    # subtitles= filter needs the path escaped for libavfilter
    sub_path = str(srt).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    vf = f"subtitles='{sub_path}':force_style='{style}'"
    cmd = [
        shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video), "-vf", vf,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "copy", str(out),
    ]
    p = _run(cmd, cancel)
    if p.returncode != 0:
        raise RuntimeError(f"burn-in failed: {p.stderr.strip()[-1200:]}")
    return out


def style_for(lang: str, font: str | None = None) -> str:
    """Pick a font that can actually render the script."""
    if font:
        return BURN_STYLE.replace("DejaVu Sans", font)
    if lang in ("zh", "ja"):
        for candidate in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei"):
            return BURN_STYLE.replace("DejaVu Sans", candidate)
    return BURN_STYLE
