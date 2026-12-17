import { extractAudio, processVideo } from '/ffmpeg-client.js';
import { extractLocally, isAudioOnly, TOO_BIG, LOCAL_EXTRACT_LIMIT } from '/ffmpeg-ops.js';
import { GONE, LOST, POLL_TRIES, CANCELLED, cancel as cancelJob } from '/jobs.js';
import { stored, edited, remember, forget, rulesIn } from '/corrections.js';
import { warm as warmFont, cached as cachedFont } from '/fonts.js';

const $ = (s) => document.querySelector(s);
let health = null;
let objectUrls = [];
let running = null;   // the job this page asked the server to run, and can ask to stop
let shipped = '';     // the rules the image ships, before this browser's own edit

// What the engine that loads each model is called, shown as the picker's group label.
// The reason a model is worth picking goes in the option's title, so the choice is
// legible before it runs.
const STT_ENGINES = {cohere: 'Cohere Transcribe 2 (word timestamps, best for names)'};

async function init() {
  try {
    health = await (await fetch('/api/health')).json();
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
    mtPicker(health.mt_models || [], health.translator);
    // on its own try: an image older than this panel has no /api/corrections, and the
    // pickers above are already on the page by then
    try {
      shipped = (await (await fetch('/api/corrections')).json()).text;
      showCorrections();
    } catch {
      $('#corrections_panel').hidden = true;
    }
  } catch (err) {
    // the line under the title used to be the page's only sign of a server that is not
    // there. Nothing came back from it, so the model selects are empty and a job started
    // now goes to the server blind: the page says where it stands, in words it can act on
    show('#error');
    $('#error').textContent = `the server told the page nothing (${err}): no transcript
      model, no translator model, nothing to pick from. It answers on its own restart if
      it is up at all`;
  }
}

// What the rules rewrite, and where a browser's own version lives: the server ships a
// default and never stores one, so the edit is this browser's, and the download is how it
// survives the browser.
function showCorrections() {
  $('#corrections').value = stored(localStorage, shipped);
  correctionsState();
}

function correctionsState() {
  const n = rulesIn($('#corrections').value);
  const from = edited(localStorage) ? 'saved in this browser' : 'shipped with the image';
  $('#corrections_state').textContent = n === null ? 'not JSON' : `${n} rules, ${from}`;
}

$('#corr_save').addEventListener('click', () => {
  const text = $('#corrections').value;
  if (rulesIn(text) === null) {
    show('#error');
    $('#error').textContent =
      'those corrections are not a JSON list of {"find", "replace"} objects';
    return;
  }
  hide('#error');
  remember(localStorage, text);
  correctionsState();
});

$('#corr_reset').addEventListener('click', () => {
  forget(localStorage);
  $('#corrections').value = shipped;
  correctionsState();
});

$('#corr_download').addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([$('#corrections').value],
    { type: 'application/json' }));
  a.download = 'corrections.json';
  a.click();
  URL.revokeObjectURL(a.href);
});

$('#corr_upload').addEventListener('change', async (e) => {
  const picked = e.target.files[0];
  if (!picked) return;
  const text = await picked.text();
  if (rulesIn(text) === null) {
    show('#error');
    $('#error').textContent = `${picked.name} is not a JSON list of {"find", "replace"}`;
    return;
  }
  $('#corrections').value = text;
  remember(localStorage, text);
  correctionsState();
});

// The translator's own list, from GET /api/health -> mt_models: the router names the
// GGUFs in its folder, and loads the one a job asks for, so the choice is which of them
// a job loads 5 GB or 19.5 GB of onto the card. Empty value asks for nothing: the app
// answers with the first model the router knows, which is what health.translator says.
function mtPicker(models, dflt) {
  const sel = $('#mt_model');
  sel.innerHTML = '';
  const ask = (value, text, title) => {
    const o = document.createElement('option');
    o.value = value;
    o.textContent = text;
    if (title) o.title = title;
    sel.appendChild(o);
  };
  // Two options, not one per GGUF in the folder: the model the app picks when a job names
  // none, and the models that are not it. The default appears once, under its own name,
  // because two labels for the same model is how a picker lies about what changed.
  ask('', dflt ? `${dflt} (default)` : 'translator default',
    dflt ? 'a job that names no model gets this one'
      : 'the translator has no model to name: its folder is empty');
  for (const m of models.filter((entry) => entry.model !== dflt)) {
    const size = m.gb ? `${m.gb} GB` : null;
    ask(m.model, m.model + (size ? ` (${size})` : ''),
      [size, m.ram ? `${m.ram} of RAM` : null, m.note,
       m.loaded ? 'its weights are resident now' : null]
        .filter(Boolean).join(' - '));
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
  show('#jobstatus');
  $('#bar').value = 0;
  // a running job is the only state in which there is something to stop: the cross is
  // red and clickable here, greyed and disabled the rest of the time
  const cross = $('#cancel');
  cross.disabled = false;
  cross.title = 'Cancel this job';

  try {
    const maxUpload = health?.max_upload || LOCAL_EXTRACT_LIMIT;
    if (file.size > maxUpload) throw new Error(TOO_BIG(file.name, file.size, location.origin));
    let upload = file;
    let wasm = extractLocally(file.size, health?.wasm);
    if (wasm) {
      $('#jobstatus').textContent = 'extracting audio in your browser (ffmpeg.wasm)…';
      try {
        const audio = await extractAudio(file, { onProgress: (p) => $('#bar').value = Math.round(p * 100) });
        upload = new File([audio], `${file.name.replace(/\.[^.]+$/, '')}.opus`, { type: 'audio/ogg' });
        $('#jobstatus').textContent = `audio extracted: ${(upload.size / 1e6).toFixed(1)} MB`;
      } catch (err) {
        // ffmpeg.wasm holds the whole input: a full-length film writes it, then Aborted().
        // The server has the file either way, so from here on the server does the video.
        wasm = false;
        $('#jobstatus').textContent = `local extraction failed (${err.message}), uploading the file as is`;
      }
    }

    const fd = new FormData();
    fd.append('file', upload);
    fd.append('model', $('#model').value);
    fd.append('language', $('#language').value);
    fd.append('sub_lang', $('#sub_lang').value);
    fd.append('formats', 'srt');
    const mode = $('#video_output').value;
    if (!wasm && mode !== 'none') {
      // mux=1 / burn=1: the same work, with the server's ffmpeg instead of wasm's
      fd.append(mode === 'burn' ? 'burn' : 'mux', '1');
    }
    const mt = $('#mt_model').value;
    if (mt) fd.append('mt_model', mt);
    const corrections = $('#corrections').value.trim();
    if (corrections && corrections !== shipped.trim()) fd.append('corrections', corrections);

    const { job_id } = await (await fetch('/api/transcribe', { method: 'POST', body: fd })).json();
    running = job_id;
    const job = await followJob(job_id);
    render(job);
    if (wasm) await browserStep(job, file);
    else if (mode !== 'none') serverStep(job, mode);
  } catch (err) {
    show('#error');
    $('#error').textContent = String(err);
  } finally {
    running = null;
    setBusy(false);
    // the bar keeps the height it reached: it is empty when the page has done nothing,
    // and full when a generation finished. Only the next job empties it again.
    // back to nothing to stop: the cross stays on the page so the control is not a
    // mystery that appears in one layout and not the next
    $('#cancel').disabled = true;
    $('#cancel').title = 'nothing is running';
  }
});

/* ---- stop the job the page started ---- */

$('#cancel').addEventListener('click', async () => {
  if (!running) return;
  // the button says what it is doing before the server does: a job stops at its next
  // checkpoint, so "cancelled" can be a second or two after the click
  $('#cancel').disabled = true;
  $('#cancel').title = 'cancelling: waiting for its checkpoint';
  try {
    const job = await cancelJob(fetch, running);
    // the server's own words: "cancelling" while it stops at its checkpoint, and the
    // outcome it already had if the ask arrived too late
    $('#jobstatus').textContent = job.message;
  } catch (err) {
    // the job was over when the ask arrived, which is the same answer either way
    show('#error');
    $('#error').textContent = String(err.message || err);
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

    const paint = (job) => {
      $('#bar').value = job.progress;
      $('#jobstatus').textContent = `${job.message} — ${job.progress}%`;
    };

    let ws = null;
    try {
      ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/jobs/${id}`);
    } catch {
      ws = null;                     // no WebSocket at all: only the poll runs
    }
    if (ws) {
      ws.onmessage = (ev) => {
        socketAlive = true;
        const job = JSON.parse(ev.data);
        if (job.status === 'done') { ws.close(); settle(resolve, job); }
        else if (job.status === 'error') { ws.close(); settle(reject, new Error(job.message)); }
        else if (job.status === 'cancelled') { ws.close(); settle(reject, new Error(CANCELLED)); }
        else paint(job);
      };
      ws.onerror = () => ws.close();
    }

    (async () => {
      // The poll is the fallback, so it has to say what its own failure means: a job
      // whose server answers nothing is a dead container, not a slow one, and the page
      // that keeps retrying every 1.5s looks like the transcription is what hangs.
      let tries = 0;
      for (;;) {
        if (settled || socketAlive) return;
        let job;
        try {
          const res = await fetch(`/api/jobs/${id}`);
          if (res.status === 404) return settle(reject, new Error(LOST(id)));
          job = await res.json();
          tries = 0;
        } catch (err) {
          if (++tries >= POLL_TRIES) return settle(reject, new Error(GONE(err)));
          $('#jobstatus').textContent = `the server did not answer (${err.message}), `
            + `trying again (${tries} of ${POLL_TRIES})…`;
          await new Promise((r) => setTimeout(r, 3000));
          continue;
        }
        if (settled || socketAlive) return;
        if (job.status === 'done') return settle(resolve, job);
        if (job.status === 'error') return settle(reject, new Error(job.message));
        if (job.status === 'cancelled') return settle(reject, new Error(CANCELLED));
        paint(job);
        await new Promise((r) => setTimeout(r, 1500));
      }
    })();
  });
}

function render(job) {
  show('#result');
  const r = job.result;
  // The page has no result area: what a run was, in the words of the job itself, on the
  // line that carried its progress and beside the bar that is now full.
  $('#jobstatus').textContent = `done in ${r.elapsed.toFixed(1)} s `
    + `(${r.model} on ${r.device}, ${r.language} \u2192 ${r.subtitle_language})`;
  $('#bar').value = 100;

  const dl = $('#downloads');
  dl.innerHTML = '';
  for (const [kind, url] of Object.entries(job.download || {})) {
    if (kind === 'muxed' || kind === 'burned') {
      videoButton(url, url.split('/').pop());
      continue;
    }
    dl.appendChild(link(url, `Download ${kind}`, url.split('/').pop()));
  }
  fetchPreview(job);
}

// The cues and the video they went into are one choice, not two, so their buttons share a
// row, and neither one carries a file name: the job's name is as long as the path the
// file came from. The name stays the tooltip and the `download` attribute, where it is
// still the name the saved file gets.
function videoButton(url, filename) {
  const row = $('#downloads');
  row.querySelector('.video')?.remove();
  const a = link(url, 'Download subbed video', filename);
  a.classList.add('video');
  row.appendChild(a);
  return a;
}

function link(href, label, filename) {
  const a = document.createElement('a');
  a.href = href;
  a.className = 'dl';
  a.textContent = label;
  a.title = filename;
  a.download = filename;
  return a;
}

async function fetchPreview(job) {
  const url = job.download?.srt || job.download?.vtt || job.download?.json;
  if (!url) return;
  const text = await (await fetch(url)).text();
  $('#preview').textContent = text.split('\n').slice(0, 40).join('\n');
}

/* ---- video output, done by the server's ffmpeg: mux=1 / burn=1 ---- */

function serverStep(job, mode) {
  // The job answered with a finished video: the server read the file the browser sent,
  // so no video comes back through the page at all. Its button came in with the job.
  const kind = mode === 'burn' ? 'burned' : 'muxed';
  show('#browser');
  if (!job.download?.[kind]) {
    say(`the job said no ${kind} video: it had nothing to write it into`);
    return;
  }
  $('#browser-bar').hidden = true;
  say(`${kind} by the server's ffmpeg: no video came back through the browser`);
}

/* ---- video output, done locally with ffmpeg.wasm ---- */

async function browserStep(job, file) {
  const mode = $('#video_output').value;
  if (mode === 'none') return;

  show('#browser');
  if (isAudioOnly(file.name, file.type)) {
    $('#browser-bar').hidden = true;
    say(`${file.name} has no video track: nothing to mux or burn`);
    return;
  }

  const srtUrl = job.download?.srt;
  if (!srtUrl) throw new Error('no SRT was produced, cannot process the video');

  $('#browser-bar').hidden = false;
  objectUrls.forEach(URL.revokeObjectURL);
  objectUrls = [];

  const label = mode === 'burn' ? 'burning subtitles' : 'adding subtitle track';
  say(`${label}… (ffmpeg.wasm runs in your browser, this re-encodes locally)`);
  $('#browser-bar').value = 0;

  const srtText = await (await fetch(srtUrl)).text();
  const lang = job.result.subtitle_language;
  const font = mode === 'burn' ? await burnFont(lang) : null;

  const { blob, container } = await processVideo({
    file, srtText, mode, font,
    family: font?.family,
    onProgress: (p) => $('#browser-bar').value = Math.round(p * 100),
  });

  const url = URL.createObjectURL(blob);
  objectUrls.push(url);
  const outName = `${file.name.replace(/\.[^.]+$/, '')}.${mode === 'burn' ? 'burned' : 'subbed'}.${container}`;
  videoButton(url, outName);
  say(`${label}: done (${(blob.size / 1e6).toFixed(1)} MB)`);
}

/* ---- the font a burn into the picture needs ---- */

// Which face, which is the server's answer keyed to the language the subtitles end up
// in: "subtitles in: same as audio" means the audio's language, and an auto-detected
// audio language cannot be known before the job runs, so there is nothing to fetch yet.
function targetLang() {
  const target = $('#sub_lang').value;
  const audio = $('#language').value;
  return target || (audio === 'auto' ? '' : audio);
}

function burnFont(lang) {
  const family = health?.fonts?.[lang];
  if (!family) throw new Error(`no font installed on the server for ${lang}`);
  show('#fontrow');
  $('#font-bar').value = 0;
  $('#font-status').textContent = cachedFont(lang) ? `${family}: already here` : `${family}: starting`;
  return warmFont(fetch, lang, family, (got, total) => {
    if (total) $('#font-bar').value = Math.round(got / total * 100);
    $('#font-status').textContent =
      `${family}: ${(got / 1e6).toFixed(1)}${total ? ` / ${(total / 1e6).toFixed(1)}` : ''} MB`;
  }).then((font) => {
    $('#font-bar').value = 100;
    $('#font-status').textContent = `${font.family}: ready to burn with`;
    return font;
  });
}

// The server does the burn of what the browser cannot hold, and there the font is the
// server's: 20 MB the page will never draw is a 20 MB the page did not need to fetch.
function browserBurns() {
  const f = $('#file').files[0];
  return !f || extractLocally(f.size, health?.wasm);
}

// Picking the burn is the earliest moment the page knows it wants a font, and picking the
// target language after that says which font. Either starts the download, and the cache
// in fonts.js is per language, so asking twice never downloads twice and the burn that
// follows the transcription finds the bytes already.
for (const sel of ['#video_output', '#sub_lang', '#language']) {
  $(sel).addEventListener('change', () => {
    if ($('#video_output').value !== 'burn' || !browserBurns()) return;
    const lang = targetLang();
    if (!lang || !health?.fonts?.[lang]) return;
    burnFont(lang).catch(() => hide('#fontrow'));
  });
}

function say(text) { $('#browser-status').textContent = text; }
function show(sel) { $(sel).hidden = false; }
function hide(sel) { $(sel).hidden = true; }

init();
