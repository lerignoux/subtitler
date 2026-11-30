# Subtitler

Upload a video, get subtitles back. One pipeline: audio in, timed text out,
then that text written out or burned into the video.

## Language

### Speech in

**Engine (ASR engine)**:
A model that turns audio into timed text.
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

**Chunk**:
One window of audio handed to a single Engine call, sized to the largest the Engine can take.

**Language ID**:
Deciding the Audio language instead of being told it.

### Subtitles out

**Subtitle language / target**:
The language cue text is written in (`fr`, `zh`, `en` today).
_Avoid_: output language, subtitle lang

**Cue**:
One timed line of a finished subtitle file.
_Avoid_: caption, entry, line, segment

**Wrap**:
Breaking a Cue's text between its lines, without changing any word.
_Avoid_: line break, fold

**Split**:
Turning an over-long Cue into two Cues that share its time.
_Avoid_: truncate, cut

**Translate (verb)**:
Rewriting a Segment into another Subtitle language with a translation model.
_Avoid_: Whisper's own `translate` task, which only ever produces English and is not machine translation

### Deploying

**Models folder**:
The volume the weights are downloaded into, one subfolder per model, so a model can be deleted without touching the others.
