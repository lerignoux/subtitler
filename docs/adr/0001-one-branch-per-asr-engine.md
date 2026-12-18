# One branch per ASR engine

Whisper and Qwen3-ASR cannot live in one Python environment: `faster-whisper` is CTranslate2 and runs on transformers 5.x, while `qwen-asr` pins `transformers==4.57.6` and brings torch. The thing under evaluation is the Engine itself, so a runtime flag would mean shipping both model stacks in one image and hoping they install side by side.

Instead each Engine gets a branch: `master` is Whisper + NLLB (the working fallback), `chat-mt` replaces NLLB with a context-aware chat translator, and `qwen3-asr` — stacked on `chat-mt`, because it has no other translator — swaps the Engine for Qwen3-ASR + its ForcedAligner. A deployment switches Engine by rebuilding the image, since the venv is baked in; bind-mounting the package only speeds up code edits within one branch.

## Considered options

- **NVIDIA Parakeet** for en/fr/es: rejected before trying it — every Parakeet card covers European languages only, none do Chinese, which is the audio the French output kept failing on. It also has no translate task, so English would lose its one-step path.
- **Qwen3-ASR + Parakeet routed by a small language-ID model**: unnecessary, Qwen3-ASR covers 30 languages and does language ID itself.
- **Two venvs / two containers in one compose file**: works, but doubles the moving parts to avoid a rebuild per branch.
