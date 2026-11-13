import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  BURN_STYLE, burnArgs, burnFilter, clampProgress, containerOf, embedArgs,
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
