# Cohere Transcribe 2 is the only ASR engine

Whisper was kept as a second engine while the point of the branch was to find out
whether Cohere Transcribe 2 hears better: on the Chinese interview that started the
branch, whisper `small` wrote "Envie de voir" for 英伟达 while the nano checkpoint wrote
the whole dialogue, and it does it with word timestamps the cue splitter needs. Once
that was settled, keeping whisper meant keeping a second stack: ctranslate2 and its
`libcublas.so.12` loaded by hand, `av` pinned to a window faster-whisper never released
into, four model names that were sizes of one thing, and a `translate` task that
produced English by hearing rather than by translating.

So there is one engine now, and the dependency list is the torch/torchaudio pair plus
the two audio decoders it needs. The old names are not quietly reinterpreted either: the
CLI answers `invalid choice` for `--model large-v3`, the API returns 400 before writing
a job nothing can run, and `stt_model` says whisper was removed and names the models
there are. A test fails if faster-whisper, ctranslate2 or av come back into
requirements.txt or an import, so the stack cannot creep back in through a merge.

## Considered options

- **Keep whisper as a fallback**: an untested path is worse than a missing one. It
  would need ctranslate2's cuBLAS 12 alongside torch's CUDA libraries, and every STT
  error message now has to say which engine it came from.
- **Keep the picker's two groups and label them**: the UI already grouped by engine;
  the group would have had one entry and the CLI would still accept names that cannot
  load. Half of those names (`medium`, `small`) were only ever CPU conveniences.
- **Drop `--model` entirely**: the two Cohere sizes are a real choice (9 GB vs 2 GB of
  RAM), and `-nano` is what a CPU box runs.

ADR 0001 (one branch per ASR engine) is what this replaces: the branches existed to keep
two incompatible installs out of one image. There is one install now, so `chat-mt` is
the app, and `qwen3-asr` would be a change to this file rather than a branch.
