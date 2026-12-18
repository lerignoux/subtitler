import json

import pytest

from subtitler import subtitles as sub
from subtitler.transcribe import Segment, Transcript

SEGS = [Segment(0.5, 2.0, "Hello there"), Segment(2.0, 4.0, "Bonjour le monde")]


def transcript(segments=None):
    return Transcript(
        language="fr", language_probability=0.9, duration=4.0,
        segments=segments if segments is not None else list(SEGS),
        model="cohere-transcribe-2.0-nano", device="cpu",
    )


def test_srt_index_and_comma_timestamps():
    blocks = sub.to_srt(SEGS).strip().split("\n\n")
    assert len(blocks) == 2
    assert blocks[0].splitlines()[:2] == ["1", "00:00:00,500 --> 00:00:02,000"]
    assert blocks[1].splitlines()[0] == "2"
    assert "Bonjour le monde" in blocks[1]


def test_vtt_header_and_dot_timestamps():
    vtt = sub.to_vtt(SEGS)
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.500 --> 00:00:02.000" in vtt
    assert vtt.endswith("\n")


def test_timestamp_rolls_over_hours():
    assert sub._ts(3661.5, ",") == "01:01:01,500"


def test_wrap_leaves_short_text_alone():
    assert sub.wrap("short text") == "short text"


def test_wrap_collapses_whitespace():
    assert sub.wrap("a   b\n  c") == "a b c"


def test_wrap_keeps_every_word():
    text = " ".join(["word"] * 30)
    out = sub.wrap(text, max_chars=42)
    assert out.split() == text.split(), "a caption must never lose text"
    assert all(len(line) <= 42 for line in out.split("\n"))


def test_wrap_cjk_breaks_by_character():
    out = sub.wrap("中" * 60)
    lines = out.split("\n")
    assert len(lines) == 2
    assert "".join(lines) == "中" * 60


def test_short_caption_is_one_cue():
    assert sub.split_long([Segment(0.0, 4.0, "a b c")]) == [Segment(0.0, 4.0, "a b c")]


def test_long_caption_splits_into_cues_that_stay_within_width():
    text = " ".join(["word"] * 30)          # 149 chars, more than 2 lines of 42
    cues = sub.split_long([Segment(0.0, 10.0, text)], max_chars=42)

    assert len(cues) > 1
    assert " ".join(c.text for c in cues) == text, "nothing may be dropped"
    assert cues[0].start == 0.0 and cues[-1].end == 10.0
    assert all(c.start <= c.end for c in cues)
    for cue in cues:
        lines = sub.wrap(cue.text, max_chars=42).split("\n")
        assert len(lines) <= 2
        assert all(len(line) <= 42 for line in lines)


def test_long_cjk_caption_splits_without_adding_spaces():
    text = "中" * 100
    cues = sub.split_long([Segment(0.0, 10.0, text)])
    assert "".join(c.text for c in cues) == text
    assert all(len(line) <= 42 for c in cues for line in sub.wrap(c.text).split("\n"))


def test_srt_splits_long_captions_and_renumbers():
    srt = sub.to_srt([Segment(0.0, 10.0, " ".join(["word"] * 30))])
    blocks = srt.strip().split("\n\n")
    assert [b.splitlines()[0] for b in blocks] == [str(i) for i in range(1, len(blocks) + 1)]
    assert " ".join(" ".join(b.splitlines()[2:]) for b in blocks).split() == ["word"] * 30


def test_json_carries_metadata_and_segments():
    data = json.loads(sub.to_json(transcript()))
    assert data["language"] == "fr"
    assert data["duration"] == 4.0
    assert data["device"] == "cpu"
    assert len(data["segments"]) == 2
    assert data["segments"][0] == {"start": 0.5, "end": 2.0, "text": "Hello there"}


def test_write_creates_requested_formats(tmp_path):
    files = sub.write(transcript(), tmp_path, "movie", ["srt", "vtt", "json"])
    assert {f.name for f in files.values()} == {"movie.srt", "movie.vtt", "movie.json"}
    assert "Hello there" in files["srt"].read_text(encoding="utf-8")


def test_write_suffix_keeps_subtitle_language(tmp_path):
    files = sub.write(transcript(), tmp_path, "movie", ["srt"], suffix=".zh")
    assert files["srt"].name == "movie.zh.srt"
    assert files["srt"].read_text(encoding="utf-8").startswith("1\n")


def test_write_rejects_unknown_format(tmp_path):
    with pytest.raises(ValueError, match="unknown format"):
        sub.write(transcript(), tmp_path, "movie", ["subrip"])
