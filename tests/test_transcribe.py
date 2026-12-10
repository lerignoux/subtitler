"""STT layer: dependency mismatch reporting and GPU fallback."""

import re
import sys
import types
from pathlib import Path

import pytest

from subtitler import transcribe

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def empty_model_cache():
    transcribe._MODEL_CACHE.clear()
    transcribe._DEVICE.clear()
    yield
    transcribe._MODEL_CACHE.clear()
    transcribe._DEVICE.clear()


class _FakeModel:
    def __init__(self, error):
        self._error = error

    def transcribe(self, path, **kwargs):
        raise self._error


def _stub(monkeypatch, error):
    monkeypatch.setattr(transcribe, "load_model",
                        lambda *a, **k: (_FakeModel(error), "cpu", "int8", ""))


def test_av_metadata_errors_mismatch_is_explained(tmp_path, monkeypatch):
    error = TypeError("open() got an unexpected keyword argument 'metadata_errors'")
    _stub(monkeypatch, error)
    monkeypatch.setattr(transcribe, "av_version", lambda: "19.0.2")

    with pytest.raises(RuntimeError, match="12.3 <= av < 19") as exc:
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    assert "installed av is 19.0.2" in str(exc.value)


def test_other_typeerrors_are_left_alone(tmp_path, monkeypatch):
    _stub(monkeypatch, TypeError("some other problem"))
    with pytest.raises(TypeError, match="some other problem"):
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")


def _fake_whisper(monkeypatch, built, fail_on="cuda"):
    class FakeWhisper:
        def __init__(self, size, device="cpu", compute_type="int8"):
            built.append(device)
            if device == fail_on:
                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
            self.device = device

        def transcribe(self, path, **kwargs):
            info = types.SimpleNamespace(language="fr", language_probability=0.9, duration=3.0)
            return iter([]), info

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(transcribe, "detect_device", lambda: ("cuda", "float16"))


def test_gpu_without_cublas_falls_back_to_cpu(tmp_path, monkeypatch):
    built = []
    _fake_whisper(monkeypatch, built)

    tr = transcribe.transcribe(tmp_path / "a.wav", model_size="small")

    assert built == ["cuda", "cpu"]
    assert tr.device.startswith("cpu/int8")
    assert "libcublas.so.12" in tr.device


def test_a_broken_gpu_is_not_retried_on_the_next_job(tmp_path, monkeypatch):
    built = []
    _fake_whisper(monkeypatch, built)

    transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    second = transcribe.transcribe(tmp_path / "b.wav", model_size="small")

    assert built == ["cuda", "cpu"], "the cuda attempt must happen once, not per job"
    assert "libcublas.so.12" in second.device


def test_cpu_failure_is_not_swallowed(tmp_path, monkeypatch):
    built = []
    _fake_whisper(monkeypatch, built, fail_on="cpu")
    monkeypatch.setattr(transcribe, "detect_device", lambda: ("cpu", "int8"))

    with pytest.raises(RuntimeError, match="libcublas"):
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    assert built == ["cpu"]


def test_whisper_weight_download_failure_is_explained(tmp_path, monkeypatch):
    class FakeWhisper:
        def __init__(self, *args, **kwargs):
            raise OSError("[Errno -2] Cannot connect to huggingface.co")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(transcribe, "detect_device", lambda: ("cpu", "int8"))

    with pytest.raises(RuntimeError, match="Systran/faster-whisper-small") as exc:
        transcribe.transcribe(tmp_path / "a.wav", model_size="small")
    assert "HTTP_PROXY" in str(exc.value)


def test_requirements_pin_av_inside_the_faster_whisper_window():
    """faster-whisper 1.2 calls av.open(metadata_errors=...): added in av 12.3, removed in av 19."""
    pin = re.search(r"^av>=([\d.]+)(?:,<([\d.]+))?", (ROOT / "requirements.txt").read_text(), re.M)
    assert pin, "av must be pinned explicitly or an incompatible one slips in"
    assert tuple(int(x) for x in pin.group(1).split(".")) <= (12, 3), "metadata_errors landed in av 12.3"
    assert pin.group(2), "av 19 removed metadata_errors, an upper bound is mandatory"
    assert tuple(int(x) for x in pin.group(2).split(".")) <= (19,)


def test_requirements_declare_the_audio_decoders_transformers_does_not():
    """`load_audio` (used by apply_transcription_request) needs soundfile and soxr and
    does not declare them, then says "pip install transformers[audio]" — an extra that
    pulls an unpinned torchaudio straight over the exact pair above, i.e. the aligner
    breakage again. Declare the two: both ship manylinux wheels, soundfile bundles
    libsndfile, so an image needs no apt and no compiler for them.
    """
    deps = [ln.strip() for ln in (ROOT / "requirements.txt").read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")]
    assert any(d.startswith("soundfile") for d in deps)
    assert any(d.startswith("soxr") for d in deps)
    assert not any("transformers[" in d for d in deps), \
        "an extra replaces the exact torchaudio pin"


def test_requirements_pin_cublas_to_the_cuda_line_ctranslate2_loads():
    """ctranslate2 dlopen()s libcublas.so.12 by name, torch no longer ships it."""
    pin = re.search(r"^nvidia-cublas-cu12>=(\d+)", (ROOT / "requirements.txt").read_text(), re.M)
    assert pin, "GPU STT needs cuBLAS 12 installed on purpose"
    assert pin.group(1) == "12"


# --- Cohere Transcribe 2: the aligner gives words, not cues -------------------

def _words(pairs):
    """[{'text':..,'timestamp':(start,end)}] from (text, start, end) triples."""
    return [{"text": t, "timestamp": (s, e)} for t, s, e in pairs]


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


def test_the_pipeline_asks_cohere_without_the_whisper_translate_task(monkeypatch, tmp_path):
    """Cohere has no `translate` task: the cues go to the Translator like any language."""
    called = {}

    def fake(*args, **kw):
        called["model"], called["language"] = args[1], kw.get("language", args[2] if len(args) > 2 else "auto")
        return transcribe.Transcript("zh", 1.0, 1.0, [transcribe.Segment(0, 1, "你好")],
                                     args[1], "cpu")

    monkeypatch.setattr(transcribe, "transcribe_cohere", fake)
    t = transcribe.transcribe(tmp_path / "a.wav", model_size="cohere-transcribe-2.0-nano",
                              language="zh", task="translate")
    assert called["model"] == "cohere-transcribe-2.0-nano"
    assert t.segments[0].text == "你好"


def test_a_cohere_name_is_a_repo_not_a_whisper_size(monkeypatch):
    assert transcribe.cohere_id("cohere-transcribe-2.0-nano") == "CohereLabs/cohere-transcribe-2.0-nano"

    class Repo:
        def __init__(self, repo_id):
            self.repo_id = repo_id

    class Cache:
        repos = [Repo("CohereLabs/cohere-transcribe-2.0-nano")]

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: Cache())
    assert transcribe.model_is_cached("cohere-transcribe-2.0-nano")
    assert not transcribe.model_is_cached("large-v3")


def test_the_picker_lists_every_stt_model_with_its_engine():
    """The UI had four whisper names and no hint which is which. Cohere first: it is
    what to reach for, and a bare `small` next to `cohere-transcribe-2.0-nano` reads
    like sizes of one model."""
    from subtitler.config import COHERE_MODELS, MODELS, stt_models

    listed = stt_models()
    assert [m["model"] for m in listed][:2] == list(COHERE_MODELS)
    assert {m["model"] for m in listed} == set(MODELS) | set(COHERE_MODELS)
    assert [m["engine"] for m in listed] == (
        ["cohere"] * len(COHERE_MODELS) + ["whisper"] * len(MODELS))
    assert all(m["why"] for m in listed), "a name with no note says nothing to pick from"


def test_the_default_is_a_cohere_model_when_this_install_can_load_it(monkeypatch):
    from subtitler.config import COHERE_MODELS, DEFAULT_MODEL

    monkeypatch.setattr(transcribe, "_COHERE_READY", True)
    assert transcribe.default_model() in COHERE_MODELS
    assert transcribe.default_model() == "cohere-transcribe-2.0", "the accuracy one, not the tiny checkpoint"

    monkeypatch.setattr(transcribe, "_COHERE_READY", False)
    assert transcribe.default_model() == DEFAULT_MODEL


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
    assert "WITH_COHERE_MAIN" in str(exc.value), "only a newer engine needs the opt-in"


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
    transcribe._COHERE_CACHE = {}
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



def test_punctuation_closes_where_the_word_before_it_closed():
    """Otherwise 月份。 stretches to the next aligned 啊 at 9.12 and the cue hangs a
    second and a half past the word it is about."""
    spans = transcribe.char_timings(
        "月份。啊", [{"text": "月", "timestamp": (7.36, 7.6)},
                    {"text": "份", "timestamp": (7.6, 7.84)},
                    {"text": "啊", "timestamp": (9.12, 9.28)}])
    assert [(c, round(s, 2), round(e, 2)) for c, _, s, e in spans] == [
        (0, 7.36, 7.6), (1, 7.6, 7.84), (2, 7.84, 7.84), (3, 9.12, 9.28)]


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
                        lambda size, dev, ct: (Model(), Processor(), "cuda:0", ""))
    tr = transcribe.transcribe_cohere(Path("x.wav"), "cohere-transcribe-2.0")
    assert seen["device"] == "cuda:0"
    assert seen["input_dtypes"]["input_features"] == ("bf16", True)
    assert seen["input_dtypes"]["attention_mask"] == ("int64", False)
    assert tr.segments[0].text == "你好"
