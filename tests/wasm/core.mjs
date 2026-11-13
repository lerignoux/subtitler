/**
 * Load the vendored ffmpeg-core in Node. @ffmpeg/ffmpeg itself refuses to run
 * outside a browser, so the integration tests drive the core directly.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const CORE_DIR = fileURLToPath(new URL('../../web/vendor/ffmpeg/core/dist/esm/', import.meta.url));

export function coreAvailable() {
  return fs.existsSync(path.join(CORE_DIR, 'ffmpeg-core.wasm'));
}

export async function loadCore() {
  const js = path.join(CORE_DIR, 'ffmpeg-core.js');
  const wasm = path.join(CORE_DIR, 'ffmpeg-core.wasm');

  globalThis.self = globalThis;
  globalThis.window = globalThis;
  globalThis.document = { currentScript: { src: js } };

  const { default: createFFmpegCore } = await import(`file://${js}`);
  const hash = Buffer.from(JSON.stringify({
    wasmURL: `file://${wasm}`,
    workerURL: js.replace(/\.js$/, '.worker.js'),
  })).toString('base64');

  return createFFmpegCore({
    wasmBinary: fs.readFileSync(wasm),
    mainScriptUrlOrBlob: `${js}#${hash}`,
  });
}
