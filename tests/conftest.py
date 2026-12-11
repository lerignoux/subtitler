import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory):
    """2s blue video with a sine tone, generated once for the whole test run."""
    d = tmp_path_factory.mktemp("media")
    out = d / "sample.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", "color=c=blue:s=320x120:d=2:r=10",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)],
        check=True,
    )
    return out


def tone_wav(path: Path, blocks: list[tuple[float, float]], sr: int = 16000) -> Path:
    """Write a real 16 kHz mono pcm16 wav: (seconds, amplitude) per block.

    That is the shape this pipeline transcribes, so the tests that touch the audio do
    not hand the code a path to a file that was never written.
    """
    import array
    import math
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = array.array("h")
        for secs, amp in blocks:
            frames.extend(int(20000 * amp * math.sin(2 * math.pi * 440 * i / sr))
                          for i in range(int(sr * secs)))
        w.writeframes(frames.tobytes())
    return path


@pytest.fixture()
def wav(tmp_path) -> Path:
    """A real, short wav: a third of a second of tone."""
    return tone_wav(tmp_path / "a.wav", [(0.3, 0.5)])


@pytest.fixture()
def wav2(tmp_path) -> Path:
    """A second real wav, so a retry test can hand the code a different file."""
    return tone_wav(tmp_path / "b.wav", [(0.3, 0.5)])


@pytest.fixture()
def two_minutes_of_quiet_gaps(tmp_path) -> Path:
    """90 s: loud, a gap, loud, a gap, loud — the quiet points are at 30 s and 60 s."""
    return tone_wav(tmp_path / "long.wav", [(30, 0.5), (2, 0.0), (28, 0.5), (2, 0.0), (28, 0.5)])
