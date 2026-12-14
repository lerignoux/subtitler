# The translator answers over HTTP, not in the container

> Superseded by ADR 0005: the served way became the only way, and the in-process
> half described below is gone.

The Qwen translator was chosen because it could be loaded in-process: 8 GB of
weights, one more dependency (torch), and the GPU that Whisper is already using —
the two take turns on it. That caps the translator at what one card can hold, and
translation is the step where the quality was worst.

`tencent/Hy-MT3-30B-A3B` is a model built for translation: 102 languages, ~3B
active parameters, GGUF, and a documented prompt with background information. At
Q4_K_M it is 19.5 GB, which no GPU in scope can hold next to Whisper — but it does
not have to: llama.cpp's `llama-server` answers OpenAI-compatible requests, and
3B active parameters is fast enough to decode on 8 CPU cores (~10 tok/s, ~3 s per
cue). So the served translator is the default on this branch and the in-process
one stays as the fallback for a machine with nothing installed.

## Consequences

- Two ways to reach the translator, one `translate()` call: `SUBTITLER_MT_SERVER`
  (`--mt-server`) for a served one, `SUBTITLER_MT_MODEL` for the in-process one.
  Configuring a server drops the in-process weights instead of falling back to
  them, so a container configured for Hy-MT3 never downloads Qwen.
- Serving it puts the failure somewhere else: the endpoint can be down, wrong, or
  a different model than intended. `/api/health` and `subtitler info` therefore
  report the name the endpoint gives on `/v1/models`, not the config default —
  "the translation did not improve" is a stale-container question, and the answer
  has to be which model ran.
- A served translator does not need the GPU, so the STT weights are no longer
  freed before it runs, and an English target goes through the translator instead
  of Whisper's `translate` task: that task is an ASR shortcut, not machine
  translation, and it cannot be given background information.
- The prompt is copied from the model card, not written here. Paraphrasing it made
  the smaller sizes translate the whole prompt; so did putting the neighbouring
  cues in a markdown block, and wrapping the cue in delimiters is worse still
  because "retain the delimiters" is literal and the quotes end up in the Cue. The
  shapes that work and the leak guard that catches the rest are in
  `served_prompt()` / `_leaked()`.
- Model size is a deployment decision, not a code one: 19.5 GB (30B Q4) buys
  names, numbers and idioms; 5.1 GB (7B Q4) is the floor for a real translator;
  1.4 GB (1.8B) works but leaks. RAM numbers are in the README.
- Numbers are still the weak spot: 六十三 came back as "soixante-treize" (73) once
  on the 30B. Nothing downstream catches a wrong-but-plausible number, and the
  leak guard cannot either.
