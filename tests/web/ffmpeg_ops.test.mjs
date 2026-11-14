import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  AUDIO_BITRATE, AUDIO_SAMPLE_RATE, LOCAL_EXTRACT_LIMIT, BURN_STYLE, burnArgs, burnFilter,
  clampProgress, containerOf, embedArgs, extractArgs, extractLocally, isAudioOnly,
  fontGroup, mimeFor, outputContainer, subtitleCodec,
} from '../../web/ffmpeg-ops.js';

test('containerOf reads the extension, defaults to mkv', () => {
  assert.equal(containerOf('movie.mkv'), 'mkv');
  assert.equal(containerOf('Movie.MP4'), 'mp4');
  assert.equal(containerOf('no-extension'), 'mkv');
});

test('outputContainer keeps mp4-like, rewrites the rest to mkv', () => {
  assert.equal(outputContainer('mp4'), 'mp4');
  assert.equal(outputContainer('mov'), 'mov');
  assert.equal(outputContainer('avi'), 'mkv');
  assert.equal(outputContainer('ts'), 'mkv');
});

test('subtitleCodec matches what the container accepts', () => {
  assert.equal(subtitleCodec('mp4'), 'mov_text');
  assert.equal(subtitleCodec('mkv'), 'srt');
});

test('fontGroup sends zh/ja to the CJK fonts', () => {
  assert.equal(fontGroup('zh'), 'cjk');
  assert.equal(fontGroup('ja'), 'cjk');
  assert.equal(fontGroup('fr'), 'latin');
});

test('burnFilter uses fontsdir, without it ffmpeg.wasm renders nothing', () => {
  const vf = burnFilter('subs.srt', 'Noto Sans CJK SC');
  assert.match(vf, /^subtitles=subs\.srt:fontsdir=\/fonts:force_style='/);
  assert.match(vf, /FontName=Noto Sans CJK SC/);
  assert.ok(vf.endsWith("'"));
});

test('burnFilter reuses the shared style except for the font', () => {
  assert.ok(burnFilter('subs.srt', 'DejaVu Sans').includes(BURN_STYLE.replace('%FAMILY%', 'DejaVu Sans')));
});

test('burnArgs re-encodes video and copies audio', () => {
  const args = burnArgs({ input: 'input.mkv', srt: 'subs.srt', output: 'output.mkv', family: 'DejaVu Sans' });
  assert.equal(args[0], '-i');
  assert.equal(args[1], 'input.mkv');
  assert.equal(args[args.indexOf('-vf') + 1], burnFilter('subs.srt', 'DejaVu Sans'));
  assert.equal(args[args.indexOf('-c:v') + 1], 'libx264');
  assert.equal(args[args.indexOf('-c:a') + 1], 'copy');
  assert.equal(args.at(-1), 'output.mkv');
});

test('embedArgs muxes without re-encoding', () => {
  const args = embedArgs({ input: 'input.mp4', srt: 'subs.srt', output: 'output.mp4', container: 'mp4' });
  assert.deepEqual(args, ['-i', 'input.mp4', '-i', 'subs.srt', '-c', 'copy', '-c:s', 'mov_text', 'output.mp4']);
});

test('mimeFor covers the containers we output', () => {
  assert.equal(mimeFor('mkv'), 'video/x-matroska');
  assert.equal(mimeFor('mp4'), 'video/mp4');
  assert.equal(mimeFor('unknown'), 'application/octet-stream');
});

test('clampProgress keeps ffmpeg.wasm progress events usable', () => {
  assert.equal(clampProgress(0.42), 0.42);
  assert.equal(clampProgress(-0.3), 0);
  assert.equal(clampProgress(1.7), 1);
  assert.equal(clampProgress(Number.NaN), 0);
  assert.equal(clampProgress(undefined), 0);
});

test('extractArgs produces the 16 kHz mono opus whisper expects', () => {
  const args = extractArgs({ input: 'input.mkv', output: 'audio.opus' });
  assert.equal(args[args.indexOf('-ar') + 1], String(AUDIO_SAMPLE_RATE));
  assert.equal(args[args.indexOf('-ac') + 1], '1');
  assert.equal(args[args.indexOf('-c:a') + 1], 'libopus');
  assert.equal(args[args.indexOf('-b:a') + 1], AUDIO_BITRATE);
  assert.equal(args.at(-1), 'audio.opus');
  assert.ok(args.includes('-vn'));
});

test('extractLocally is the default upload path', () => {
  assert.equal(extractLocally(50 * 1024 * 1024), true);
  assert.equal(extractLocally(LOCAL_EXTRACT_LIMIT), true);
});

test('extractLocally skips only what wasm cannot handle', () => {
  assert.equal(extractLocally(LOCAL_EXTRACT_LIMIT + 1), false, "too big to hold in wasm memory");
  assert.equal(extractLocally(undefined), false);
  assert.equal(extractLocally(50, false), false, "no wasm core served");
});

test('isAudioOnly knows which inputs have no video to process', () => {
  assert.equal(isAudioOnly('song.mp3'), true);
  assert.equal(isAudioOnly('voice.WAV'), true);
  assert.equal(isAudioOnly('take.mka'), true);
  assert.equal(isAudioOnly('movie.mkv'), false, "mkv mime is usually empty");
  assert.equal(isAudioOnly('movie.mp4', 'video/mp4'), false);
  assert.equal(isAudioOnly('no-extension', 'audio/ogg'), true);
  assert.equal(isAudioOnly(), false);
});
