/**
 * Pure helpers for the in-browser ffmpeg.wasm steps (no DOM, no wasm import),
 * so they can be unit tested with `node --test`.
 */

export const MP4_LIKE = ['mp4', 'm4v', 'mov'];

export function containerOf(filename) {
  const ext = String(filename).split('.').pop().toLowerCase();
  return ext === filename.toLowerCase() ? 'mkv' : ext;
}

/** Container we write the processed video into. */
export function outputContainer(container) {
  return MP4_LIKE.includes(container) ? container : 'mkv';
}

/** Subtitle codec each container accepts. */
export function subtitleCodec(container) {
  return MP4_LIKE.includes(container) ? 'mov_text' : 'srt';
}

/** Inputs with no video track: nothing to mux or burn in the browser. */
export const AUDIO_EXT = ['mp3', 'm4a', 'aac', 'wav', 'flac', 'ogg', 'opus', 'oga', 'mka', 'wma'];

export function isAudioOnly(filename = '', mime = '') {
  const file = String(filename);
  const dot = file.lastIndexOf('.');
  const ext = dot >= 0 ? file.slice(dot + 1).toLowerCase() : '';
  return AUDIO_EXT.includes(ext) || String(mime).startsWith('audio/');
}

export function fontGroup(lang) {
  return ['zh', 'ja'].includes(lang) ? 'cjk' : 'latin';
}

export const BURN_STYLE = [
  'FontName=%FAMILY%',
  'FontSize=24',
  'PrimaryColour=&H00FFFFFF&',
  'OutlineColour=&H80000000&',
  'BorderStyle=1',
  'Outline=1',
  'Shadow=0',
  'Alignment=2',
  'MarginV=20',
].join(',');

/** ffmpeg.wasm has no fontconfig: fontsdir= is what makes text render. */
export function burnFilter(srtName, family) {
  return `subtitles=${srtName}:fontsdir=/fonts:force_style='${BURN_STYLE.replace('%FAMILY%', family)}'`;
}

export function burnArgs({ input, srt, output, family }) {
  return [
    '-i', input, '-vf', burnFilter(srt, family),
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
    '-c:a', 'copy', output,
  ];
}

export function embedArgs({ input, srt, output, container }) {
  return ['-i', input, '-i', srt, '-c', 'copy', '-c:s', subtitleCodec(container), output];
}

/* ---- audio extraction, so the server only receives a small compressed track ---- */

/** Whisper wants 16 kHz mono; 48 kbps opus is ~1/5 of the equivalent wav. */
export const AUDIO_SAMPLE_RATE = 16000;
export const AUDIO_BITRATE = '48k';

/** Above this the file is uploaded as-is: ffmpeg.wasm holds the whole input in memory. */
export const LOCAL_EXTRACT_LIMIT = 1024 * 1024 * 1024;

export function extractLocally(size, wasmAvailable = true) {
  /** Default path: skip only when the wasm core is missing or the file is too big. */
  return Boolean(wasmAvailable) && Number.isFinite(size) && size <= LOCAL_EXTRACT_LIMIT;
}

/**
 * Should the server do the video step (mux the track in, burn the captions)?
 *
 * ffmpeg.wasm holds the whole input in memory, so a full-length movie dies there — it
 * writes the file, then Aborted() (2026-12-17: a 2 h film in the browser). The server
 * has the file already: `mux=1` / `burn=1` on the job ask it, and no video comes back
 * through the browser at all.
 */
export function serverVideo(size, wasmAvailable = true) {
  return !extractLocally(size, wasmAvailable);
}

/** The message a browser cannot finish the job with, said in a way that can be acted on. */
export const TOO_BIG = (fileName, bytes, where) =>
  `${fileName} is ${(bytes / 1e9).toFixed(1)} GB: too much for a browser, and a full-length `
  + `movie does not fit in ffmpeg.wasm. The supported way in is the HTTP API: post the file `
  + `as path=<name> to ${where}/api/transcribe with mux=1 or burn=1, from a folder the `
  + `container reads (see its /api/health for the mounts).`;

export function extractArgs({ input, output }) {
  return [
    '-i', input, '-vn', '-map', 'a:0?',
    '-ac', '1', '-ar', String(AUDIO_SAMPLE_RATE),
    '-c:a', 'libopus', '-b:a', AUDIO_BITRATE, output,
  ];
}

export function mimeFor(container) {
  return { mkv: 'video/x-matroska', mp4: 'video/mp4', m4v: 'video/mp4', mov: 'video/quicktime' }[container]
    || 'application/octet-stream';
}

/** 0..1 from ffmpeg.wasm progress events, which can go slightly out of range. */
export function clampProgress(value) {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}
