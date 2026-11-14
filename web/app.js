import { extractAudio, processVideo } from '/ffmpeg-client.js';
import { extractLocally, LOCAL_EXTRACT_LIMIT } from '/ffmpeg-ops.js';

const $ = (s) => document.querySelector(s);
let health = null;
let objectUrls = [];

async function init() {
  try {
    health = await (await fetch('/api/health')).json();
    $('#device').textContent = health.device;
    const sel = $('#model');
    for (const m of health.models) {
      const o = document.createElement('option');
      o.value = m;
      o.textContent = m + (m === health.default_model ? ' (default)' : '');
      sel.appendChild(o);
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

  const fmts = [...document.querySelectorAll('[data-fmt]:checked')].map((c) => c.dataset.fmt);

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
    fd.append('formats', fmts.join(',') || 'srt');

    const { job_id } = await (await fetch('/api/transcribe', { method: 'POST', body: fd })).json();
    const job = await pollJob(job_id);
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

async function pollJob(id) {
  for (;;) {
    const job = await (await fetch(`/api/jobs/${id}`)).json();
    if (job.status === 'done') return job;
    if (job.status === 'error') throw new Error(job.message);
    $('#bar').value = job.progress;
    $('#jobstatus').textContent = `${job.message} — ${job.progress}%`;
    await new Promise((r) => setTimeout(r, 800));
  }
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
  const modes = [];
  if ($('#embed').checked) modes.push('embed');
  if ($('#burn').checked) modes.push('burn');
  if (!modes.length) return;

  const srtUrl = job.download?.srt;
  if (!srtUrl) throw new Error('no SRT was produced, cannot process the video');

  show('#browser');
  objectUrls.forEach(URL.revokeObjectURL);
  objectUrls = [];
  const outputs = $('#browser-outputs');
  outputs.innerHTML = '';

  for (const mode of modes) {
    const label = mode === 'burn' ? 'burning subtitles' : 'adding subtitle track';
    status(`${label}… (ffmpeg.wasm runs in your browser, this re-encodes locally)`);
    $('#browser-bar').value = 0;

    const srtText = await (await fetch(srtUrl)).text();
    const lang = job.result.subtitle_language;
    let font = null;
    if (mode === 'burn') font = await loadFont(lang);

    const { blob, container } = await processVideo({
      file, srtText, mode, font,
      family: font?.family,
      onProgress: (p) => $('#browser-bar').value = Math.round(p * 100),
    });

    const url = URL.createObjectURL(blob);
    objectUrls.push(url);
    const stem = file.name.replace(/\.[^.]+$/, '');
    outputs.appendChild(link(url, `${label} done — download ${container}`, `${stem}.${mode}.${container}`));
    status(`${label}: done (${(blob.size / 1e6).toFixed(1)} MB)`);
  }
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
