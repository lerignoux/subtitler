# Non-English subtitles: transcribe verbatim, then machine-translate

Whisper's built-in `translate` task only ever emits English, so French and Chinese subtitles have to come from a separate translation model — and the transcript must therefore be kept in the Audio language rather than rewritten on the way in. Splitting the two steps also keeps the Transcript re-usable: the same verbatim pass feeds English, French and Chinese output, and one Engine swap fixes every target at once.

The cost is real and is why French has been poor: the translator sees short fragments, with no audio, no speaker turns and no neighbouring cues. NLLB-200 distilled (600M, 2022) on a four-word cue is the worst case of that. The fix chosen is a context-aware chat translator (previous and next cues in the prompt, `chat-mt` branch), not a bigger NLLB and not going back to a one-step Whisper.

## Consequences

- Every Engine must produce a verbatim Transcript with timings; an Engine that produces no timings needs an Aligner, which is a second model.
- Whisper's `task="translate"` stays on `master` for English targets only — it is an ASR feature, not machine translation, and it disappears on the Qwen branch.
- A bad Transcript is unrecoverable downstream: mistranscribed names reach the translator as confident nonsense.
