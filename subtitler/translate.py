"""Post-transcription translation to fr / zh (NLLB-200).

English targets are handled by whisper itself (task='translate'), so this module
is only needed for French and Chinese subtitle output.
"""

from __future__ import annotations

from .config import MODEL_DOWNLOAD_HINT, NLLB_LANG, TRANSLATION_MODEL
from .transcribe import Segment

_PIPE = None


def _pipeline():
    global _PIPE
    if _PIPE is None:
        try:
            from transformers import pipeline
        except ImportError:
            raise RuntimeError(
                "translation needs transformers+torch: pip install transformers torch"
            )
        try:
            import torch

            device = 0 if torch.cuda.is_available() else -1
        except ImportError:
            device = -1
        try:
            _PIPE = pipeline("translation", model=TRANSLATION_MODEL, device=device)
        except Exception as e:
            raise RuntimeError(
                f"could not load {TRANSLATION_MODEL}: {e} — {MODEL_DOWNLOAD_HINT}"
            ) from e
    return _PIPE


def translate(segments: list[Segment], src: str, tgt: str) -> list[Segment]:
    """Translate segments in place (timings preserved)."""
    if not segments or src == tgt:
        return segments
    if tgt not in NLLB_LANG:
        raise ValueError(f"unsupported subtitle language: {tgt}")

    pipe = _pipeline()
    texts = [s.text for s in segments]
    results = pipe(
        texts,
        src_lang=NLLB_LANG.get(src, "eng_Latn"),
        tgt_lang=NLLB_LANG[tgt],
        batch_size=16,
    )
    out = []
    for seg, res in zip(segments, results):
        text = res["translation_text"].strip() if isinstance(res, dict) else str(res)
        out.append(Segment(seg.start, seg.end, text))
    return out
