import { extractAudio, processVideo } from '/ffmpeg-client.js';
import { extractLocally, isAudioOnly, LOCAL_EXTRACT_LIMIT } from '/ffmpeg-ops.js';

const $ = (s) => document.querySelector(s);
let health = null;
let objectUrls = [];

// Which STT backend loads a model: whisper names sitting next to Cohere names is
// how the picker looked like four sizes of one thing. The reason each is worth
// picking goes in the option's title, so the choice is legible before it runs.
const STT_ENGINES = {cohere: 'Cohere Transcribe 2 (word timestamps, best for names)',
                     whisper: 'Whisper (faster-whisper)'};

async function init() {
  try {
    health = await (await fetch('/api/health')).json();
    $('#device').textContent = health.device;
    const sel = $('#model');
    let group = null, engine = null;
    for (const m of health.stt_models) {
      if (m.engine !== engine) {
        engine = m.engine;
        group = document.createElement('optgroup');
        group.label = STT_ENGINES[engine] || engine;
        sel.appendChild(group);
      }
      const o = document.createElement('option');
      o.value = m.model;
      o.textContent = m.model + (m.model === health.default_model ? ' (default)' : '');
      o.title = `${STT_ENGINES[m.engine] || m.engine}: ${m.why}`;
      group.appendChild(o);
    }
    sel.value = health.default_model;
  } catch (e) {
    $('#device').textContent = 'API unreachable';
  }
}

const drop = $('#drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  if (e.dataTransfer.files.length) $('#file').files = e.dataTransfer.files;
  showName();
});
$('#file').addEventListener('change', showName);
function showName() {
  const f = $('#file').files[0];
  $('#filename').textContent = f ? `${f.name} (${(f.size / 1e6).toFixed(1)} MB)` : 'no file';
}

$('#form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = $('#file').files[0];
  if (!file) return;

  setBusy(true);
  hide('#result'); hide('#browser'); hide('#error');
  show('#bar'); show('#jobstatus');
  $('#bar').value = 0;

  try {
    const maxUpload = health?.max_upload || LOCAL_EXTRACT_LIMIT;
    let upload = file;
    if (extractLocally(file.size, health?.wasm)) {
      $('#jobstatus').textContent = 'extracting audio in your browser (ffmpeg.wasm)…';
      try {
        const audio = await extractAudio(file, { onProgress: (p) => $('#bar').value = Math.round(p * 100) });
        upload = new File([audio], `${file.name.replace(/\.[^.]+$/, '')}.opus`, { type: 'audio/ogg' });
        $('#jobstatus').textContent = `audio extracted: ${(upload.size / 1e6).toFixed(1)} MB`;
      } catch (e) {
        if (file.size > maxUpload) {
          throw new Error(`local extraction failed (${e.message}) and ${file.name} is `
            + `${(file.size / 1e6).toFixed(0)} MB, too large to upload. `
            + `Run: subtitler "${file.name}" --server ${location.origin} --mux`);
        }
        $('#jobstatus').textContent = `local extraction failed (${e.message}), uploading the file as is`;
      }
    } else if (file.size > maxUpload) {
      throw new Error(`${file.name} is ${(file.size / 1e6).toFixed(0)} MB, too large for the browser. `
        + `Run: subtitler "${file.name}" --server ${location.origin} --mux`);
    }

    const fd = new FormData();
    fd.append('file', upload);
    fd.append('model', $('#model').value);
    fd.append('language', $('#language').value);
    fd.append('sub_lang', $('#sub_lang').value);
    fd.append('formats', 'srt');

    const { job_id } = await (await fetch('/api/transcribe', { method: 'POST', body: fd })).json();
    const job = await followJob(job_id);
    render(job);
    await browserStep(job, file);
  } catch (err) {
    show('#error');
    $('#error').textContent = String(err);
  } finally {
    setBusy(false);
    hide('#bar'); hide('#jobstatus');
  }
});

function setBusy(busy) {
  $('#go').disabled = busy;
  $('#go').textContent = busy ? 'Working…' : 'Transcribe';
}

// Watch a job. The websocket is primary: it answers whenever the state changes, one
// connection for the whole job. The polling endpoint is the fallback that keeps the
// page working on an old image or a reverse proxy that never negotiated the Upgrade —
// and it stops asking the moment the socket has proven it is alive.
function followJob(id) {
  return new Promise((resolve, reject) => {
    let settled = false, socketAlive = false;
    const settle = (fn, value) => { if (!settled) { settled = true; fn(value); } };

    const show = (job) => {
      $('#bar').value = job.progress;
      $('#jobstatus').textContent = `${job.message} — ${job.progress}%`;
    };

    let ws = null;
    try {
      ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/jobs/${id}`);
    } catch (e) {
      ws = null;                     // no WebSocket at all: only the poll runs
    }
    if (ws) {
      ws.onmessage = (ev) => {
        socketAlive = true;
        const job = JSON.parse(ev.data);
        if (job.status === 'done') { ws.close(); settle(resolve, job); }
        else if (job.status === 'error') { ws.close(); settle(reject, new Error(job.message)); }
        else show(job);
      };
      ws.onerror = () => ws.close();
    }

    (async () => {
      for (;;) {
        if (settled || socketAlive) return;
        const job = await (await fetch(`/api/jobs/${id}`)).json();
        if (settled || socketAlive) return;
        if (job.status === 'done') return settle(resolve, job);
        if (job.status === 'error') return settle(reject, new Error(job.message));
        show(job);
        await new Promise((r) => setTimeout(r, 1500));
      }
    })();
  });
}

function render(job) {
  show('#result');
  const r = job.result;
  $('#meta').textContent = [
    `audio language : ${r.language} (${(r.language_probability * 100).toFixed(0)}%)`,
    `subtitle lang  : ${r.subtitle_language}`,
    `media duration : ${r.duration.toFixed(1)} s`,
    `processed in   : ${r.elapsed.toFixed(1)} s (${r.model} on ${r.device})`,
  ].join('\n');

  const dl = $('#downloads');
  dl.innerHTML = '';
  for (const [kind, url] of Object.entries(job.download || {})) {
    dl.appendChild(link(url, kind.toUpperCase(), url.split('/').pop()));
  }
  fetchPreview(job);
}

function link(href, label, download) {
  const a = document.createElement('a');
  a.href = href;
  a.className = 'dl';
  a.textContent = label;
  a.download = download;
  return a;
}

async function fetchPreview(job) {
  const url = job.download?.srt || job.download?.vtt || job.download?.json;
  if (!url) return;
  const text = await (await fetch(url)).text();
  $('#preview').textContent = text.split('\n').slice(0, 40).join('\n');
}

/* ---- video output, done locally with ffmpeg.wasm ---- */

async function browserStep(job, file) {
  const mode = $('#video_output').value;
  if (mode === 'none') return;

  show('#browser');
  if (isAudioOnly(file.name, file.type)) {
    $('#browser-bar').hidden = true;
    status(`${file.name} has no video track: nothing to mux or burn`);
    return;
  }

  const srtUrl = job.download?.srt;
  if (!srtUrl) throw new Error('no SRT was produced, cannot process the video');

  $('#browser-bar').hidden = false;
  objectUrls.forEach(URL.revokeObjectURL);
  objectUrls = [];
  const outputs = $('#browser-outputs');
  outputs.innerHTML = '';

  const label = mode === 'burn' ? 'burning subtitles' : 'adding subtitle track';
  status(`${label}… (ffmpeg.wasm runs in your browser, this re-encodes locally)`);
  $('#browser-bar').value = 0;

  const srtText = await (await fetch(srtUrl)).text();
  const lang = job.result.subtitle_language;
  const font = mode === 'burn' ? await loadFont(lang) : null;

  const { blob, container } = await processVideo({
    file, srtText, mode, font,
    family: font?.family,
    onProgress: (p) => $('#browser-bar').value = Math.round(p * 100),
  });

  const url = URL.createObjectURL(blob);
  objectUrls.push(url);
  const outName = `${file.name.replace(/\.[^.]+$/, '')}.${mode === 'burn' ? 'burned' : 'subbed'}.${container}`;
  outputs.appendChild(link(url, `download ${outName}`, outName));
  status(`${label}: done (${(blob.size / 1e6).toFixed(1)} MB)`);
}

async function loadFont(lang) {
  const family = health?.fonts?.[lang];
  if (!family) throw new Error(`no font installed on the server for ${lang}`);
  status(`loading font ${family}…`);
  const res = await fetch(`/api/font?lang=${lang}`);
  if (!res.ok) throw new Error(`font for ${lang} unavailable`);
  const name = (res.headers.get('content-disposition') || '').match(/filename="?([^"]+)/)?.[1] || 'font.ttf';
  return { name, family, bytes: new Uint8Array(await res.arrayBuffer()) };
}

function status(text) { $('#browser-status').textContent = text; }
function show(sel) { $(sel).hidden = false; }
function hide(sel) { $(sel).hidden = true; }

init();
