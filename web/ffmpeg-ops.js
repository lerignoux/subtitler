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

export function mimeFor(container) {
  return { mkv: 'video/x-matroska', mp4: 'video/mp4', m4v: 'video/mp4', mov: 'video/quicktime' }[container]
    || 'application/octet-stream';
}

/** 0..1 from ffmpeg.wasm progress events, which can go slightly out of range. */
export function clampProgress(value) {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}
