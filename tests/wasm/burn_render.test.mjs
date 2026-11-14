/**
 * Integration test for the browser burn/embed path, run against the vendored
 * ffmpeg core. Needs ffmpeg/ffprobe on PATH and web/vendor/ (tools/fetch_wasm.sh).
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { burnArgs, embedArgs, extractArgs } from '../../web/ffmpeg-ops.js';
import { coreAvailable, loadCore } from './core.mjs';

const LATIN_FONTS = [
  '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
  '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
];

function has(Tool) {
  try { execFileSync(Tool, ['-version'], { stdio: 'ignore' }); return true; } catch { return false; }
}

const font = LATIN_FONTS.find((p) => fs.existsSync(p));
const missing = !coreAvailable() ? 'web/vendor missing (run tools/fetch_wasm.sh)'
  : !has('ffmpeg') ? 'ffmpeg not installed'
  : !font ? 'no latin font found'
  : false;

const skip = missing ? { skip: missing } : {};
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'subtitler-wasm-'));

function makeSample() {
  const out = path.join(tmp, 'sample.mp4');
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error',
    '-f', 'lavfi', '-i', 'color=c=blue:s=640x360:d=2:r=10',
    '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', out], { stdio: 'ignore' });
  return out;
}

/** Brightness of one frame: text on a flat blue background shows up as bright pixels. */
function frameStats(file, time) {
  const raw = execFileSync('ffmpeg', ['-v', 'error', '-ss', String(time), '-i', file,
    '-frames:v', '1', '-pix_fmt', 'gray', '-f', 'rawvideo', '-'], { maxBuffer: 1 << 24 });
  let max = 0;
  let lit = 0;
  for (const byte of raw) {
    if (byte > max) max = byte;
    if (byte >= 128) lit += 1;
  }
  return { max, lit };
}

const srtText = '1\n00:00:00,500 --> 00:00:01,500\nHello WASM burn\n';

async function run(core, args, outputName) {
  core.exec(...args);
  const code = core.ret;
  const data = core.FS.readFile(outputName);
  core.reset();
  assert.equal(code, 0, `ffmpeg exec failed for ${outputName}`);
  const file = path.join(tmp, outputName);
  fs.writeFileSync(file, Buffer.from(data));
  return file;
}

test('burning with fontsdir renders visible subtitles', skip, async () => {
  const core = await loadCore();
  const sample = makeSample();

  core.FS.mkdir('/fonts');
  core.FS.writeFile('/fonts/DejaVuSans.ttf', new Uint8Array(fs.readFileSync(font)));
  core.FS.writeFile('input.mp4', new Uint8Array(fs.readFileSync(sample)));
  core.FS.writeFile('subs.srt', srtText);

  const burned = await run(core,
    burnArgs({ input: 'input.mp4', srt: 'subs.srt', output: 'burned.mp4', family: 'DejaVu Sans' }),
    'burned.mp4');
  const withText = frameStats(burned, 1.0);
  assert.ok(withText.max > 128, `expected bright subtitle pixels, max was ${withText.max}`);
  assert.ok(withText.lit > 200, `expected a whole caption of lit pixels, got ${withText.lit}`);

  // no text where there is no subtitle
  assert.equal(frameStats(burned, 0.1).lit, 0, 'text rendered outside the subtitle window');

  // the regression this guards: without fontsdir the wasm core renders nothing
  core.FS.writeFile('input.mp4', new Uint8Array(fs.readFileSync(sample)));
  core.FS.writeFile('subs.srt', srtText);
  const blind = await run(core,
    ['-i', 'input.mp4', '-vf', 'subtitles=subs.srt', '-c:v', 'libx264',
     '-preset', 'ultrafast', '-crf', '20', '-c:a', 'copy', 'blind.mp4'],
    'blind.mp4');
  assert.equal(frameStats(blind, 1.0).lit, 0,
    'ffmpeg.wasm rendered text without fontsdir, the workaround may no longer be needed');
});

test('muxing adds a subtitle track without re-encoding', skip, async () => {
  const core = await loadCore();
  const sample = makeSample();
  core.FS.writeFile('input.mp4', new Uint8Array(fs.readFileSync(sample)));
  core.FS.writeFile('subs.srt', srtText);

  const muxed = await run(core,
    embedArgs({ input: 'input.mp4', srt: 'subs.srt', output: 'muxed.mp4', container: 'mp4' }),
    'muxed.mp4');

  const streams = execFileSync('ffprobe', ['-v', 'error', '-show_entries',
    'stream=codec_type,codec_name', '-of', 'csv=p=0', muxed], { encoding: 'utf8' })
    .trim().split('\n').map((line) => line.split(','));

  assert.ok(streams.some(([, type]) => type === 'subtitle'), `no subtitle stream in ${streams}`);
  assert.equal(streams.filter(([, type]) => type === 'video').length, 1);
});

test('audio extraction gives mono opus, far smaller than the video', skip, async () => {
  const core = await loadCore();
  const sample = makeSample();
  core.FS.writeFile('input.mp4', new Uint8Array(fs.readFileSync(sample)));

  const audio = await run(core, extractArgs({ input: 'input.mp4', output: 'audio.opus' }), 'audio.opus');

  const streams = execFileSync('ffprobe', ['-v', 'error', '-show_entries',
    'stream=codec_name,codec_type,channels', '-of', 'csv=p=0', audio],
    { encoding: 'utf8' }).trim().split('\n').map((line) => line.split(','));

  assert.equal(streams.length, 1, `expected audio only, got ${streams}`);
  const [codec, type, channels] = streams[0];
  // opus always reports 48 kHz in the container; -ar 16000 limits the encoded bandwidth
  assert.deepEqual([codec, type, channels], ['opus', 'audio', '1']);

  // the point of local extraction is a smaller upload: compare with the wav whisper would need
  const wav = path.join(tmp, 'audio.wav');
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-i', sample, '-vn',
    '-ac', '1', '-ar', '16000', wav], { stdio: 'ignore' });
  assert.ok(fs.statSync(audio).size * 3 < fs.statSync(wav).size,
    `opus ${fs.statSync(audio).size}B vs wav ${fs.statSync(wav).size}B`);
});
