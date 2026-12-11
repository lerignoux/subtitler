# Subtitler

Upload a video, get subtitles back. One pipeline: audio in, timed text out,
then that text written out or burned into the video.

## Language

### Speech in

**Engine (ASR engine)**:
A model that turns audio into timed text. One family today — Cohere Transcribe 2
(transformers) — listed in sizes, each with what it is good at; `subtitler info`
prints them and the default. Whisper was the other one, and `-m large-v3` is refused
by name, the error listing the sizes there are.
_Avoid_: backend, STT model, service, recognizer

**Audio language**:
The language actually spoken in the audio; `auto` leaves it to the Engine to decide.
_Avoid_: source language (that means the language a translation starts from)

**Transcript**:
All the text an Engine produced for one audio, with its timings, before any subtitle formatting.

**Segment**:
A (text, start, end) triple as it travels the pipeline — Engine output and subtitle input alike.
_Avoid_: chunk, block, sentence

**Verbatim**:
A Transcript kept in the Audio language, in the words the speaker used.

**Aligner**:
A model that supplies timings for a Transcript when the Engine itself produces none.

**Word timestamps**:
Per-word (start, end) an Engine returns for its own Transcript — 10 ms steps in
Cohere Transcribe 2. These say when someone spoke; they are where a Cue may end.
_Avoid_: forced alignment (the technique, not the output)

**Part**:
One piece of a long recording, transcribed on its own and stitched back afterwards.
_Avoid_: chunk (the knob is the Part length, `SUBTITLER_CHUNK_MINS`, but the piece is a
Part), segment (a Part of audio is not a Segment of text)

**Cut point**:
The place a long recording is split, chosen at a silence so no Part boundary falls
between two words of one sentence.

**Chunk**:
The window of audio a single Engine call is given — one Part for a long recording, the
whole recording for a short one. `SUBTITLER_CHUNK_MINS` is how big that window is.

**Transcript text**:
The words the Engine heard, read out of its own output. The Aligner's per-word
strings are timings only: they drop characters that merged during alignment, so a
Cue built from them loses syllables (and a Glossary stops matching).

**Language ID**:
Deciding the Audio language instead of being told it.

### Subtitles out

**Subtitle language / target**:
The language cue text is written in (`fr`, `zh`, `en` today).
_Avoid_: output language, subtitle lang

**Cue**:
One timed line of a finished subtitle file.
_Avoid_: caption, entry, line, segment

**Cue splitter**:
The rules that turn Word timestamps into Cues: cut on a pause, on a sentence end,
or when the Cue would be too long to read in the time it is on screen.
_Avoid_: segmentation (an Engine's own segments, which a Word-timestamp Engine does not give)

**Wrap**:
Breaking a Cue's text between its lines, without changing any word.
_Avoid_: line break, fold

**Split**:
Turning an over-long Cue into two Cues that share its time.
_Avoid_: truncate, cut

**Translate (verb)**:
Rewriting a Segment into another Subtitle language with a translation model.
_Avoid_: a transcriber's own `translate` task: it only ever produced English and was
ASR rather than translation, so the pipeline has no such thing

### Translating

**Translator**:
The model that rewrites cues into the Subtitle language, one Cue at a time with its
neighbours as context.
_Avoid_: translation model, MT, NLLB (that was the one we dropped)

**In-process Translator**:
A Translator loaded into this process (transformers + torch): nothing else to run,
but its weights want the GPU the Engine is using, and the two take turns on it.

**Served Translator**:
A Translator answering over HTTP from another process or machine (llama.cpp's
llama-server, vLLM). Its weights are not this container's problem, so it can be
much bigger than the GPU.
_Avoid_: remote translator (that is the CLI talking to another Subtitler)

**Model name**:
The `7b`, `30b`, `30b-iq2` in `subtitler mt serve NAME`: one name for a GGUF, its
repo and its llama-server flags. Choosing a Translator size is a run-time choice
(what the endpoint loads), never an import, so the pipeline never changes shape
when the model does.
_Avoid_: model path (a path is what a Model name resolves to, not what you type)

**Background information**:
The cues before and after a Cue, given to the Translator so word choice, ellipsis
and register come out right. A window (`SUBTITLER_MT_CONTEXT`), not the whole file.
_Avoid_: context (that word also means the prompt as a whole)

**Leak**:
What a Served Translator does when it answers with its own prompt — the instruction
translated too, the neighbouring cues answered for, markdown around the text. A Cue
that leaks is retried with no Background information at all, which is the only shape
every size of model obeys.

**Endpoint (MT server)**:
The OpenAI-compatible address a Served Translator answers on
(`SUBTITLER_MT_SERVER`, `--mt-server`).

### Deploying

**Models folder**:
The volume the weights are downloaded into, one subfolder per model, so a model can be deleted without touching the others.
The GGUFs a Served Translator loads live in `./models/hy-mt3`; Engine and in-process
weights in `$HF_HOME` (`/app/models` in the container, both mounted from the host).
