"""STT layer: the engine, its dependencies, and the device the weights land on."""

import sys
import types
from pathlib import Path

import pytest

from subtitler import transcribe

ROOT = Path(__file__).resolve().parents[1]


def _words(pairs):
    """[{'text':..,'timestamp':(start,end)}] from (text, start, end) triples."""
    return [{"text": tt, "timestamp": (s, e)} for tt, s, e in pairs]


@pytest.fixture(autouse=True)
def empty_model_cache():
    """One engine, one cache: a job must never inherit another job's loaded model."""
    transcribe._COHERE_CACHE = {}
    yield
    transcribe._COHERE_CACHE = {}


def test_the_cue_text_is_the_transcript_not_the_aligner_words():
    """The aligner drops characters that merged (伟 in 英伟达): the transcript wins."""
    text = "英伟达。"
    chunks = _words([("英", 0.0, 0.2), ("达", 0.2, 0.4), ("。", 0.4, 0.5)])
    cues = transcribe.cues_from_alignment(text, chunks)
    assert [c.text for c in cues] == ["英伟达。"]


def test_a_pause_starts_a_new_cue():
    text = "三十三年。三十三年没跳过槽。"
    chunks = _words([("三十三年", 0.0, 1.0), ("。", 1.0, 1.1),
                     ("三十三年没跳过槽", 4.0, 6.0), ("。", 6.0, 6.1)])
    assert [c.text for c in transcribe.cues_from_alignment(text, chunks)] == [
        "三十三年。", "三十三年没跳过槽。"]


def test_a_long_utterance_is_cut_into_readable_cues():
    text = "我" * 60
    chunks = _words([(c, 0.1 * i, 0.1 * i + 0.1) for i, c in enumerate(text)])
    cues = transcribe.cues_from_alignment(text, chunks)
    assert all(len(c.text) <= transcribe.MAX_CJK_CHARS for c in cues)
    assert "".join(c.text for c in cues) == text, "cutting must not lose characters"


def test_a_latin_cue_gets_the_wider_limit():
    text = "aaaa aaaa aaaa aaaa aaaa aaaa x"
    chunks = _words([(w, 0.5 * i, 0.5 * i + 0.4) for i, w in enumerate(text.split())])
    cues = transcribe.cues_from_alignment(text, chunks)
    assert all(len(c.text) <= transcribe.MAX_CHARS for c in cues)
    assert " ".join(c.text for c in cues) == text


def test_a_one_character_fragment_is_not_a_cue_of_its_own():
    text = "量化?PPT会做吗?"
    chunks = _words([("量化?", 0.0, 0.6), ("P", 0.6, 0.7), ("PT会做吗?", 0.7, 1.4)])
    cues = transcribe.cues_from_alignment(text, chunks)
    assert all(len(c.text) > 1 for c in cues)
    assert cues[-1].text == "PPT会做吗?", "the fragment folds back into the word"


def test_chunks_of_long_audio_are_rejoined_without_spaces_in_cjk():
    assert transcribe._join_chunks(["上家公司", "英伟达"]) == "上家公司英伟达"
    assert transcribe._join_chunks(["Their thermal", "behavior"]) == "Their thermal behavior"


def test_whisper_left_the_dependencies_and_the_imports():
    """Whisper was removed, not made optional. Everything that stayed behind with it:
    ctranslate2 loading libcublas.so.12 by hand, and the `12.3 <= av < 19` window
    faster-whisper 1.2 needs and never released into."""
    deps = [ln.split("<")[0].split(">")[0].split("=")[0].strip()
            for ln in (ROOT / "requirements.txt").read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")]
    for gone in ("faster-whisper", "openai-whisper", "ctranslate2", "av", "nvidia-cublas-cu12"):
        assert gone not in deps, f"{gone} was whisper's, and it is still installed"

    src = "\n".join(p.read_text() for p in (ROOT / "subtitler").glob("*.py"))
    for gone in ("faster_whisper", "WhisperModel", "ctranslate2", "vad_filter", "beam_size"):
        assert gone not in src, f"{gone} is not how this app does STT"


def test_a_short_name_is_a_hub_repo(monkeypatch):
    assert transcribe.cohere_id("cohere-transcribe-2.0-nano") == "CohereLabs/cohere-transcribe-2.0-nano"

    class Repo:
        def __init__(self, repo_id):
            self.repo_id = repo_id

    class Cache:
        repos = [Repo("CohereLabs/cohere-transcribe-2.0-nano")]

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: Cache())
    assert transcribe.model_is_cached("cohere-transcribe-2.0-nano")
    assert not transcribe.model_is_cached("cohere-transcribe-2.0")


def test_the_cohere_capability_is_asked_once_and_never_raises(monkeypatch):
    """cohere_asr_v2 is on transformers main only; an install without transformers
    at all must answer no, not blow up in /api/health."""
    monkeypatch.setattr(transcribe, "_COHERE_READY", None)
    assert isinstance(transcribe.cohere_ready(), bool)
    again = transcribe.cohere_ready()
    monkeypatch.setattr(transcribe, "_COHERE_READY", None)
    assert again == transcribe.cohere_ready()


def test_a_missing_cohere_backend_names_the_install_it_needs(monkeypatch):
    """Picking cohere-transcribe-2.0-nano on a release transformers used to fail with
    "Unrecognized model": the hint has to say what to install."""
    monkeypatch.setattr(transcribe, "_COHERE_READY", False)
    with pytest.raises(RuntimeError) as exc:
        transcribe.load_cohere("cohere-transcribe-2.0-nano")
    assert "5.27" in str(exc.value), "the release that added the model type"
    assert "never builds transformers from source" in str(exc.value), \
        "the hint must not send anyone to a build arg that no longer exists"


def test_the_backend_is_asked_before_the_model_is_loaded(monkeypatch):
    """The Cohere Engines' word timestamps are a torchaudio op, and its native library
    only fails to load when it is called — after several GB of weights went into RAM.
    The guard runs first, and `subtitler info` prints the same answer."""
    monkeypatch.setattr(transcribe, "_COHERE_READY", True)
    monkeypatch.setattr(transcribe, "stt_backend_status",
                        lambda: (False, "OSError: libtorchaudio.so"))
    with pytest.raises(RuntimeError) as exc:
        transcribe.load_cohere("cohere-transcribe-2.0")
    assert "libtorchaudio.so" in str(exc.value)
    assert "TORCH_INDEX" in str(exc.value), "the fix is one index for the pair"


def test_the_backend_answer_names_the_versions_or_the_reason():
    ok, why = transcribe.stt_backend_status()
    assert isinstance(ok, bool) and why, "a bool, and what to print next to it"
    if ok:
        for name in ("torchaudio", "soundfile", "soxr"):
            assert name in why, "the version list names what a job needs"
    else:
        assert ":" in why, "an exception type and its message"


def test_readiness_reads_the_mapping_key_not_its_class_names(monkeypatch):
    """MODEL_MAPPING_NAMES is keyed by model type and valued by class name. Asking
    its values made a correct transformers-main install look like a release one, so
    the picker blamed the release for a bug in the check — and told the user to
    rebuild an image that was already right."""
    import importlib.util
    import sys
    import types

    mapping = types.ModuleType("transformers.models.auto.modeling_auto")
    mapping.MODEL_MAPPING_NAMES = {
        "cohere_asr_v2": "CohereAsrV2ForConditionalGeneration",
        "whisper": "WhisperForConditionalGeneration",
    }
    for name in ("transformers", "transformers.models", "transformers.models.auto"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "transformers.models.auto.modeling_auto", mapping)
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: object() if name.endswith("cohere_asr_v2") else None)

    monkeypatch.setattr(transcribe, "_COHERE_READY", None)
    assert transcribe.cohere_ready() is True

    del mapping.MODEL_MAPPING_NAMES["cohere_asr_v2"]      # a release build
    monkeypatch.setattr(transcribe, "_COHERE_READY", None)
    assert transcribe.cohere_ready() is False


def test_a_full_card_refuses_before_the_weights_come_down(monkeypatch):
    """The 2026-12-17 movie: 12 GB of GPU, all of it held by something else. The job
    must not spend a load and a part of 31 min finding that out — the card is asked, and
    the answer says who is being asked to leave."""
    monkeypatch.setattr(transcribe, "vram_free_gb", lambda: 0.4)
    with pytest.raises(transcribe.OutOfMemory) as exc:
        transcribe.preflight("cohere-transcribe-2.0", "cuda")
    msg = str(exc.value)
    assert "ran out of the GPU" in msg and "0.4 GB of the card is free" in msg
    assert "asked before the weights were loaded" in msg
    assert exc.value.part_secs is None      # not the part's fault


def test_a_recording_being_transcribed_can_be_stopped(monkeypatch):
    """The one checkpoint a running transcription has: a part in `generate()` cannot be
    interrupted, so the job stops at the next part, and the parts already done are what
    gets thrown away rather than joined."""
    from subtitler.cancel import Asked, Cancelled

    asked = Asked()
    asked.ask()
    done = []

    def engine(part, progress=None):
        done.append(part)
        raise AssertionError("a job asked to stop must not start another part")

    with pytest.raises(Cancelled):
        transcribe.transcribe_in_parts(Path("movie.wav"), 120.0, [60.0], engine,
                                       cancel=asked)
    assert done == []


def test_a_card_that_is_free_enough_says_nothing(monkeypatch):
    monkeypatch.setattr(transcribe, "vram_free_gb", lambda: 11.0)
    transcribe.preflight("cohere-transcribe-2.0", "cuda")


def test_a_load_that_refused_is_not_treated_as_a_too_long_part(monkeypatch):
    """Halving a part is the answer to a part, not to weights that never arrived: the
    refusal that already explains itself goes back as it came."""
    started = []

    def engine(part, progress=None):
        started.append(part)
        raise transcribe.OutOfMemory("cohere-transcribe-2.0 ran out of the GPU", None)

    monkeypatch.setattr(transcribe, "slice_audio",
                        lambda src, st, en, dst, cancel=None: dst.write_text("part"))
    audio = Path("movie.wav")
    with pytest.raises(transcribe.OutOfMemory) as exc:
        transcribe.run_part(audio, 0, 0.0, 31 * 60, engine, None, 31 * 60)
    assert "ran out of the GPU" in str(exc.value)
    assert len(started) == 1                # tried once, not three times


def test_a_part_too_big_for_the_device_is_cut_in_half(monkeypatch):
    """The other half of the same lesson: the machine says the length was wrong, so the
    length is halved until it stops saying so."""
    tried = []

    def engine(part, progress=None):
        tried.append(part.name)
        if len(tried) == 1:
            raise MemoryError("CUDA out of memory")
        return transcribe.Transcript(language="fr", language_probability=1.0, duration=1.0,
                                     segments=[transcribe.Segment(0, 1, "bonjour")],
                                     model="m", device="cpu")

    monkeypatch.setattr(transcribe, "slice_audio",
                        lambda src, s, e, dst, cancel=None: dst.write_text("part"))
    audio = Path("movie.wav")
    out = transcribe.run_part(audio, 0, 0.0, 120, engine, None, 120)
    assert len(out) == 2                      # the two halves, both processed


def _load_cohere_with_fakes(monkeypatch, moves: bool):
    """Drive load_cohere against a torch/transformers fake. `moves` says whether the
    fake honours `.to(device)` — which is how an image built before the fix behaves."""
    calls = {}

    class FakeParam:
        def __init__(self, device):
            self.device = device

    class FakeModel:
        def __init__(self, dtype):
            self.dtype, self.device, self.training = dtype, "cpu", True

        def to(self, device):
            calls["to"] = device
            if moves:
                # real torch names the GPU it landed on: cuda is asked for, cuda:0 is
                # what the weights report back
                self.device = f"{device}:0" if device == "cuda" else device
            return self

        def parameters(self):
            return iter([FakeParam(self.device)])

        def eval(self):
            self.training = False
            return self

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, repo, dtype=None):
            calls["repo"], calls["dtype"] = repo, dtype
            return FakeModel(dtype)

    torch_stub = types.SimpleNamespace(bfloat16="bf16", float32="f32")
    transformers_stub = types.SimpleNamespace(
        AutoModelForSpeechSeq2Seq=FakeAutoModel,
        AutoProcessor=types.SimpleNamespace(from_pretrained=lambda repo: f"processor:{repo}"),
    )
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "transformers", transformers_stub)
    monkeypatch.setattr(transcribe, "cohere_ready", lambda: True)
    monkeypatch.setattr(transcribe, "stt_backend_status", lambda: (True, "stub"))
    monkeypatch.setattr(transcribe, "detect_device", lambda: "cpu")
    monkeypatch.setattr(transcribe, "preflight", lambda *a: None)      # about devices, not RAM
    return calls, transcribe.load_cohere("cohere-transcribe-2.0", "cuda")


def test_same_device_says_whether_torch_named_the_same_place():
    """`.to("cuda")` puts the weights on `cuda:0` and reports it that way. A check that
    compares those two strings fails a run that is working — which the first version of
    this check did, on the user's machine."""
    assert transcribe.same_device("cuda:0", "cuda")
    assert transcribe.same_device("cuda", "cuda:0")
    assert transcribe.same_device("cuda:1", "cuda:1")
    assert not transcribe.same_device("cuda:0", "cuda:1"), "both named a GPU"
    assert not transcribe.same_device("cpu", "cuda")
    assert transcribe.same_device("cpu", "cpu")


def test_the_cohere_weights_are_placed_on_the_device_the_inputs_use(monkeypatch):
    """`from_pretrained(dtype=...)` moves the weights nowhere: they stay on CPU while
    transcribe_cohere moves the inputs, and the model answers
        Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type)
        should be the same
    on the first conv layer. The weights have to follow, and here that is all this
    fake can be asked about — which is exactly why it is asked."""
    calls, (model, processor, device, note) = _load_cohere_with_fakes(monkeypatch, moves=True)
    assert calls["dtype"] == "bf16", "the cuda engine is asked for in bf16"
    assert calls["to"] == "cuda", "the weights, not just the inputs"
    assert model.training is False
    assert model.device == "cuda:0", "what torch reports back"
    assert device == "cuda:0", "the inputs are told to follow the weights there"
    assert processor.startswith("processor:CohereLabs/")
    assert note == "", "no fallback happened"


def test_an_image_that_cannot_move_its_weights_says_so_instead_of_blaming_torch(monkeypatch):
    """An image built without the `.to(device)` answers exactly the torch error above.
    Ask the weights where they are, and report that instead of a type mismatch the
    reader has to guess the cause of."""
    with pytest.raises(RuntimeError) as exc:
        _load_cohere_with_fakes(monkeypatch, moves=False)
    msg = str(exc.value)
    assert "cpu" in msg and "cuda" in msg, "names both devices"
    assert "--force-recreate" in msg and "grep -c same_device" in msg, (
        "the message has to say how to tell a stale image from a stale container: "
        "this error is what a correctly built image never shows, so the reader needs "
        "the command that proves which one they are running")



COHERE_CHUNKS = [
    {"text": "给", "timestamp": (0.0, 0.24)}, {"text": "他", "timestamp": (0.24, 0.4)},
    {"text": "给", "timestamp": (1.84, 2.0)}, {"text": "谁", "timestamp": (2.0, 2.48)},
    {"text": "啊", "timestamp": (5.52, 5.84)}, {"text": "这", "timestamp": (6.08, 6.24)},
    {"text": "里", "timestamp": (6.24, 6.32)}, {"text": "有", "timestamp": (6.32, 6.56)},
    {"text": "一个", "timestamp": (6.56, 6.72)}, {"text": "月", "timestamp": (7.36, 7.6)},
    {"text": "份", "timestamp": (7.6, 7.84)},
]
COHERE_TEXT = "给他冒晶。给谁?圣诞树啊,这里有一个月份。"


def test_cohere_cues_never_share_the_screen():
    """Straight off a real CPU run: the aligner timed 给 who and skipped 圣诞树, and the
    skipped characters took over 2.00->2.48, so two cues asked for the same second."""
    cues = transcribe.cues_from_alignment(COHERE_TEXT, COHERE_CHUNKS)
    for before, after in zip(cues, cues[1:]):
        assert before.end <= after.start, f"{before} overlaps {after}"
        assert 0 <= before.start <= before.end


def test_characters_the_aligner_skipped_sit_between_their_neighbours():
    """Inheriting the previous word's window is what made the overlap: a character no
    chunk matched belongs to the gap between the timed ones, and a run of them gets
    that gap spread across it."""
    spans = transcribe.char_timings("给他冒晶。给谁", COHERE_CHUNKS[:4])
    assert [(c, round(s, 2), round(e, 2)) for c, _, s, e in spans] == [
        (0, 0.0, 0.24), (1, 0.24, 0.4),                       # 给 他 are timed
        (2, 0.4, 0.88), (3, 0.88, 1.36), (4, 1.36, 1.84),      # 冒 晶 。 across the gap
        (5, 1.84, 2.0), (6, 2.0, 2.48),                       # 给 谁 are timed again
    ]


def test_the_inputs_take_the_dtype_the_weights_have_not_the_one_the_device_implies(monkeypatch):
    """The Cohere run asked `device == "cuda"` to pick the dtype, and load_cohere hands
    back the name torch gave the weights: `cuda:0`. So the check answered False, the
    features went out float32, and the first conv layer said

        Input type (float) and bias type (c10::BFloat16) should be the same

    Ask the model. And leave `attention_mask` an int: casting it to bf16 with the
    features is how the model ends up attending to nothing."""
    seen = {}

    class T:
        def __init__(self, dtype, floating=True):
            self.dtype, self._float = dtype, floating

        def is_floating_point(self):
            return self._float

        def to(self, device=None, dtype=None):
            self.dtype = dtype or self.dtype
            return self

    class Encoding(dict):
        def to(self, device):
            seen["device"] = device
            return self

    class Model:
        def parameters(self):
            return iter([T("bf16")])

        def generate(self, **inputs):
            seen["input_dtypes"] = {k: (v.dtype, v.is_floating_point())
                                    for k, v in inputs.items()
                                    if hasattr(v, "is_floating_point")}
            return types.SimpleNamespace(sequences=["你好"], alignment_logits=[])

    class Processor:
        def apply_transcription_request(self, path, language=None):
            return Encoding(input_features=T("float32"), attention_mask=T("int64", False),
                            audio_chunk_index=T("int64", False))

        def decode(self, sequences, skip_special_tokens=True):
            return list(sequences)

        def align_word_timestamps(self, texts, logits, mask, **kw):
            return [{"chunks": [{"text": "你好", "timestamp": (0.0, 0.5)}]}]

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        bfloat16="bf16", float32="float32",
        inference_mode=lambda: __import__("contextlib").nullcontext()))
    monkeypatch.setattr(transcribe, "load_cohere",
                        lambda size, dev: (Model(), Processor(), "cuda:0", ""))
    tr = transcribe.transcribe_cohere(Path("x.wav"), "cohere-transcribe-2.0")
    assert seen["device"] == "cuda:0"
    assert seen["input_dtypes"]["input_features"] == ("bf16", True)
    assert seen["input_dtypes"]["attention_mask"] == ("int64", False)
    assert tr.segments[0].text == "你好"
