"""Post-transcription translation to fr / zh (NLLB-200).

English targets are handled by whisper itself (task='translate'), so this module
is only needed for French and Chinese subtitle output.

transformers v5 removed the `translation` pipeline, and a `src_lang=` kwarg on the
tokenizer call is ignored (every input would silently get the eng_Latn prefix).
So the model is driven directly:
  * source language -> tokenizer state (`tok.src_lang`), which becomes the BOS
    prefix of every input,
  * target language -> `forced_bos_token_id`, the decoder's first token.
"""

from __future__ import annotations

from .config import MODEL_DOWNLOAD_HINT, NLLB_LANG, TRANSLATION_MODEL
from .transcribe import Segment

_TOK = None
_MODEL = None

BATCH_SIZE = 16
MAX_INPUT_TOKENS = 512      # nllb-200 handles 1024, a whisper segment needs far less
MAX_NEW_TOKENS = 256        # a whisper segment is at most ~30s of speech


def _load():
    """Load tokenizer + model once per process (NLLB-200 distilled, 600M params)."""
    global _TOK, _MODEL
    if _MODEL is not None:
        return _TOK, _MODEL
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError:
        raise RuntimeError(
            "translation needs transformers+torch: pip install transformers torch"
        ) from None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        _TOK = AutoTokenizer.from_pretrained(TRANSLATION_MODEL)
        _MODEL = AutoModelForSeq2SeqLM.from_pretrained(
            TRANSLATION_MODEL,
            dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device).eval()
    except Exception as e:
        raise RuntimeError(
            f"could not load {TRANSLATION_MODEL}: {e} — {MODEL_DOWNLOAD_HINT}"
        ) from e
    return _TOK, _MODEL


def _lang_id(tok, code: str) -> int:
    """NLLB locale code -> token id, or a clear error instead of <unk>.

    A wrong code (zhs_Hans instead of zho_Hans) becomes <unk> and the model
    translates from the wrong language without saying so.
    """
    unk = tok.unk_token_id
    lang_id = tok.convert_tokens_to_ids(code)
    if lang_id is None or lang_id == unk:
        raise ValueError(f"{code!r} is not an {TRANSLATION_MODEL} language code")
    return lang_id


def translate(segments: list[Segment], src: str, tgt: str) -> list[Segment]:
    """Translate segments in place (timings preserved)."""
    if not segments or src == tgt:
        return segments
    if tgt not in NLLB_LANG:
        raise ValueError(f"unsupported subtitle language: {tgt}")

    tok, model = _load()
    src_code = NLLB_LANG.get(src, "eng_Latn")
    tgt_code = NLLB_LANG[tgt]
    forced_bos = _lang_id(tok, tgt_code)
    _lang_id(tok, src_code)          # validate both codes before touching tokenizer state
    tok.src_lang = src_code                       # sets the input BOS to src_code

    out: list[Segment] = []
    for i in range(0, len(segments), BATCH_SIZE):
        batch = segments[i:i + BATCH_SIZE]
        inputs = tok([s.text for s in batch], return_tensors="pt", padding=True,
                     truncation=True, max_length=MAX_INPUT_TOKENS).to(model.device)
        generated = model.generate(**inputs, forced_bos_token_id=forced_bos,
                                   max_new_tokens=MAX_NEW_TOKENS,
                                   max_length=None)  # the model default (200) would cut long captions
        for seg, text in zip(batch, tok.batch_decode(generated, skip_special_tokens=True)):
            out.append(Segment(seg.start, seg.end, text.strip()))
    return out
