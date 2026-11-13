"""Segment -> SRT / VTT / JSON, with simple line wrapping."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .config import MAX_CHARS_PER_LINE
from .transcribe import Segment, Transcript


def _ts(seconds: float, sep: str) -> str:
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def wrap(text: str, max_chars: int = MAX_CHARS_PER_LINE) -> str:
    """Wrap a caption into at most 2 lines (CJK wraps by character count)."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text

    if re.search(r"[\u3400-\u9fff\u3040-\u30ff]", text):
        mid = len(text) // 2
        return text[:mid] + "\n" + text[mid:]

    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines[-2:] if len(lines) > 2 else lines)


def to_srt(segments: list[Segment]) -> str:
    blocks = []
    for i, s in enumerate(segments, 1):
        blocks.append(f"{i}\n{_ts(s.start, ',')} --> {_ts(s.end, ',')}\n{wrap(s.text)}\n")
    return "\n".join(blocks)


def to_vtt(segments: list[Segment]) -> str:
    blocks = [f"{_ts(s.start, '.')} --> {_ts(s.end, '.')}\n{wrap(s.text)}" for s in segments]
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"


def to_json(t: Transcript) -> str:
    return json.dumps(
        {
            "language": t.language,
            "language_probability": t.language_probability,
            "duration": t.duration,
            "model": t.model,
            "device": t.device,
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text} for s in t.segments
            ],
        },
        ensure_ascii=False,
        indent=2,
    )


def write(subs: Transcript, out_dir: Path, stem: str, formats: list[str],
          suffix: str = "") -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {"srt": to_srt, "vtt": to_vtt, "json": to_json}
    files: dict[str, Path] = {}
    for fmt in formats:
        if fmt not in writers:
            raise ValueError(f"unknown format {fmt}")
        p = out_dir / f"{stem}{suffix}.{fmt}"
        p.write_text(writers[fmt](subs.segments if fmt != "json" else subs), encoding="utf-8")
        files[fmt] = p
    return files
