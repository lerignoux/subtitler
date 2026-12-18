"""Cutting a long recording at a silence, and putting the clock back afterwards."""
from pathlib import Path

import pytest

from subtitler import media, transcribe
from tests.conftest import needs_ffmpeg

# the silence is found by ffmpeg decoding the audio, not by reading a table
pytestmark = needs_ffmpeg


def test_the_cut_goes_where_the_silence_is_not_where_the_clock_says(two_minutes_of_quiet_gaps):
    """The whole point: a cut mid-sentence costs one cue to both halves of the job."""
    total = media.audio_duration(two_minutes_of_quiet_gaps)          # 90 s
    block_secs, levels = media.energy_profile(two_minutes_of_quiet_gaps)
    cuts = media.quiet_cuts(total, levels, block_secs, chunk_secs=30)
    assert len(cuts) == 2, "30 s parts, and the silence is at 30 s and 60 s"
    assert all(abs(c - t) < 2.0 for c, t in zip(cuts, (30.0, 60.0))), cuts


def test_the_plan_is_the_recordings_and_the_tail_is_not_a_stub():
    """35 min stays one part; 2 h is four, and the last of them is not a leftover."""
    levels = [0.5] * (2 * 60 * 60 * 20)
    assert media.quiet_cuts(35 * 60.0, levels, 0.05, chunk_secs=1800) == []
    two_hours = media.quiet_cuts(120 * 60.0, levels, 0.05, chunk_secs=1800)
    assert len(two_hours) == 3, "four parts for a 2 h recording"
    bounds = [0.0] + two_hours + [120 * 60.0]
    assert all(b - a >= 450 for a, b in zip(bounds, bounds[1:])), bounds


def test_two_equally_quiet_pause_are_the_one_nearest_the_target():
    levels = [0.5] * 2000
    for at in (27, 34):                             # silences at 27 s and 34 s
        levels[int(at / 0.05):int(at / 0.05) + 40] = [0.0] * 40
    # inside the 27 s pause, where it has a second and a half on both sides
    assert media.quiet_point(levels, 0.05, 25.0, 36.0, 30.0) == pytest.approx(28.0, abs=0.2)
    assert media.quiet_point(levels, 0.05, 25.0, 36.0, 33.0) == pytest.approx(34.0, abs=0.2)


def test_one_part_is_cut_at_a_time_and_the_clock_is_put_back(two_minutes_of_quiet_gaps):
    """The engine sees each part on its own, and the cues land where they were in the
    recording rather than where they were inside the part."""
    seen = {}

    def engine(part, progress=None):
        seen.setdefault("parts", []).append(
            (part.name, part.exists(), media.audio_duration(part)))
        if progress:
            progress(1.0, 30.0)                     # the part speaks of its own clock
        return transcribe.Transcript(
            language="fr", language_probability=1.0, duration=30.0,
            segments=[transcribe.Segment(0.0, 2.0, "première"),
                      transcribe.Segment(28.0, 29.0, "fin de part")],
            model="cohere-transcribe-2.0", device="cpu")

    total = media.audio_duration(two_minutes_of_quiet_gaps)
    block_secs, levels = media.energy_profile(two_minutes_of_quiet_gaps)
    cuts = media.quiet_cuts(total, levels, block_secs, chunk_secs=30)
    told = []
    tr = transcribe.transcribe_in_parts(
        two_minutes_of_quiet_gaps, total, cuts, engine,
        lambda done, tot: told.append(round(done, 1)))

    assert [name for name, _, _ in seen["parts"]] == [
        media.part_path(two_minutes_of_quiet_gaps, n).name for n in range(3)]
    assert all(exists for _, exists, _ in seen["parts"]), "the part existed while it was read"
    assert [secs for _, _, secs in seen["parts"]] == pytest.approx(
        [30.0, 30.0, 30.0], abs=0.6), seen["parts"]
    assert [s.text for s in tr.segments] == ["première", "fin de part"] * 3
    starts = [s.start for s in tr.segments]
    assert starts == sorted(starts), "the parts are stitched in time order"
    assert starts[2] == pytest.approx(30.0) and starts[4] == pytest.approx(60.0), starts
    assert not list(two_minutes_of_quiet_gaps.parent.glob("*.part*.wav")), "parts cleaned up"
    assert tr.duration > 60, "the recording's length, not the part's"
    # the clock moves when a part starts, not only after it ends: on a 2 h movie the
    # first part is minutes long and a bar that waits for it looks like a stuck job
    assert told[:4] == [0.0, 1.0, 30.0, 30.0], "progress is told in the recording's seconds"
    assert told[-1] == pytest.approx(90.0, abs=1.0), "the whole recording, in the end"


def test_the_gpu_only_ever_sees_one_part_at_a_time(monkeypatch, two_minutes_of_quiet_gaps):
    """What died on a 2 h job was one batch holding the whole recording's activations."""
    asked = []

    def fake_cohere(audio, *a, **kw):
        asked.append(media.audio_duration(Path(audio)))
        return transcribe.Transcript("fr", 1.0, 0.0, [], "cohere-transcribe-2.0", "cuda")

    monkeypatch.setattr(transcribe, "transcribe_cohere", fake_cohere)
    monkeypatch.setattr(transcribe, "CHUNK_MINS", 0.5)             # minutes: 30 s parts
    transcribe.transcribe(two_minutes_of_quiet_gaps, model_size="cohere-transcribe-2.0")
    assert len(asked) == 3, asked
    assert all(secs <= 31 for secs in asked), asked


def test_short_audio_is_not_cut_at_all(monkeypatch, wav):
    """The common case: one call, and no ffmpeg slicing to show for it."""
    calls = []
    monkeypatch.setattr(transcribe, "transcribe_cohere",
                        lambda *a, **kw: calls.append(1) or transcribe.Transcript(
                            "fr", 1.0, 0.3, [], "cohere-transcribe-2.0", "cpu"))
    monkeypatch.setattr(transcribe, "CHUNK_MINS", 30)
    tr = transcribe.transcribe(wav, model_size="cohere-transcribe-2.0")
    assert calls == [1] and tr.segments == []


def test_the_language_is_whatever_the_parts_agreed_on():
    """Each part detects for itself; a recording that answers French in nine parts out
    of ten is French, and the clock is the far end of the last cue."""
    parts = [
        (0.0, transcribe.Transcript("fr", 0.9, 30.0, [], "m", "cuda")),
        (30.0, transcribe.Transcript("fr", 0.7, 30.0, [], "m", "cuda")),
        (60.0, transcribe.Transcript("en", 0.5, 20.0, [], "m", "cuda")),
    ]
    tr = transcribe.merge_parts(parts)
    assert tr.language == "fr"
    assert tr.language_probability == pytest.approx(0.7)
    assert tr.duration == 80.0, "the last part ends at 80 s into the recording"
