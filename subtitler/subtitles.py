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


CJK = re.compile(r"[\u3400-\u9fff\u3040-\u30ff]")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _pack(text: str, limit: int) -> list[str]:
    """Split into chunks of at most `limit` characters, on word boundaries (CJK on characters)."""
    if CJK.search(text):
        return [text[i:i + limit] for i in range(0, len(text), limit)]

    chunks, cur = [], ""
    for w in text.split():
        if cur and len(cur) + len(w) + 1 > limit:
            chunks.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def wrap(text: str, max_chars: int = MAX_CHARS_PER_LINE) -> str:
    """Wrap a caption into 2 lines (CJK wraps by character count)."""
    text = _clean(text)
    if len(text) <= max_chars:
        return text

    if CJK.search(text):
        mid = len(text) // 2
        return text[:mid] + "\n" + text[mid:]

    return "\n".join(_pack(text, max_chars))


def split_long(segments: list[Segment], max_chars: int = MAX_CHARS_PER_LINE) -> list[Segment]:
    """A caption too long for 2 lines becomes several cues, time shared by character count.

    Truncating it instead loses words, and translation makes long captions common
    (french runs ~20% longer than english).
    """
    out = []
    for s in segments:
        text = _clean(s.text)
        lines = _pack(text, max_chars)
        if len(lines) <= 2:
            out.append(Segment(s.start, s.end, text))
            continue

        sep = "" if CJK.search(text) else " "
        groups = [sep.join(lines[i:i + 2]) for i in range(0, len(lines), 2)]
        total, span, start = sum(len(g) for g in groups), s.end - s.start, s.start
        for i, group in enumerate(groups):
            end = s.end if i == len(groups) - 1 else start + span * len(group) / total
            out.append(Segment(start, end, group))
            start = end
    return out


def to_srt(segments: list[Segment]) -> str:
    blocks = []
    for i, s in enumerate(split_long(segments), 1):
        blocks.append(f"{i}\n{_ts(s.start, ',')} --> {_ts(s.end, ',')}\n{wrap(s.text)}\n")
    return "\n".join(blocks)


def to_vtt(segments: list[Segment]) -> str:
    blocks = [f"{_ts(s.start, '.')} --> {_ts(s.end, '.')}\n{wrap(s.text)}"
              for s in split_long(segments)]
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
