/**
 * ffmpeg.wasm client: loads the vendored core in a worker and runs the
 * video-side work (burn-in / subtitle track muxing) locally in the browser.
 */

import { FFmpeg } from '/vendor/ffmpeg/ffmpeg/dist/esm/index.js';
import { fetchFile } from '/vendor/ffmpeg/util/dist/esm/index.js';
import {
  burnArgs, clampProgress, containerOf, embedArgs, extractArgs, mimeFor, outputContainer,
} from '/ffmpeg-ops.js';

let ffmpeg = null;
let progressCb = null;
let fontsReady = false;

export async function loadFFmpeg(onLog) {
  if (ffmpeg) return ffmpeg;
  const f = new FFmpeg();
  f.on('log', ({ message }) => console.log('[ffmpeg]', message));
  f.on('progress', ({ progress }) => progressCb?.(clampProgress(progress)));
  await f.load({
    coreURL: '/vendor/ffmpeg/core/dist/esm/ffmpeg-core.js',
    wasmURL: '/vendor/ffmpeg/core/dist/esm/ffmpeg-core.wasm',
  });
  ffmpeg = f;
  return f;
}

/**
 * Pull the audio track out locally (16 kHz mono opus) so the server gets a few
 * hundred KB instead of the whole video. Returns a Blob ready to POST.
 */
export async function extractAudio(file, { onProgress } = {}) {
  const f = await loadFFmpeg();
  const input = `input.${containerOf(file.name)}`;
  const output = 'audio.opus';

  progressCb = onProgress;
  try {
    await f.writeFile(input, await fetchFile(file));
    await f.exec(extractArgs({ input, output }));
    const data = await f.readFile(output);
    if (!data || data.length === 0) throw new Error('no audio track in this file');
    return new Blob([data], { type: 'audio/ogg' });
  } finally {
    progressCb = null;
    for (const p of [input, output]) {
      try { await f.deleteFile(p); } catch (_) { /* nothing to clean */ }
    }
  }
}

export async function processVideo({ file, srtText, mode, family, font, onProgress }) {
  const f = await loadFFmpeg();
  const container = outputContainer(containerOf(file.name));
  const input = `input.${containerOf(file.name)}`;
  const output = `output.${container}`;

  progressCb = onProgress;
  try {
    await f.writeFile(input, await fetchFile(file));
    await f.writeFile('subs.srt', srtText);

    if (mode === 'burn') {
      if (!fontsReady) {
        try { await f.createDir('/fonts'); } catch (_) { /* already there */ }
        fontsReady = true;
      }
      await f.writeFile(`/fonts/${font.name}`, font.bytes);
      await f.exec(burnArgs({ input, srt: 'subs.srt', output, family }));
    } else {
      await f.exec(embedArgs({ input, srt: 'subs.srt', output, container }));
    }

    const data = await f.readFile(output);
    return { blob: new Blob([data], { type: mimeFor(container) }), container };
  } finally {
    progressCb = null;
    for (const p of [input, output, 'subs.srt']) {
      try { await f.deleteFile(p); } catch (_) { /* nothing to clean */ }
    }
  }
}
