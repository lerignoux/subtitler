// The rules that rewrite the transcript, and where a browser keeps its own copy of them.
//
// The server ships a default (subtitler/corrections.json) and never stores anything: what
// a visitor edits is kept here, in localStorage, and sent with each job as `corrections=`.
// That is a deliberate trade: nothing to do to the server, and nothing to lose when the
// browser is cleared, which is what the download is for.
//
// The storage is a parameter rather than window.localStorage, so the answer to "did the
// edit survive?" is a function a test can ask.

export const KEY = 'subtitler.corrections';

export function stored(storage, shipped) {
  const mine = read(storage);
  return mine === null ? shipped : mine;
}

export function edited(storage) {
  return read(storage) !== null;
}

export function remember(storage, text) {
  try {
    storage.setItem(KEY, text);
    return true;
  } catch {
    // private mode, a full quota, or no localStorage at all: the rules still work for
    // this job, they just will not be here next time
    return false;
  }
}

export function forget(storage) {
  try {
    storage.removeItem(KEY);
  } catch {
    /* nothing was kept anyway */
  }
}

export function rulesIn(text) {
  // How many rules the text holds, or null when the server would refuse it: the page says
  // "3 rules" rather than nothing, and refuses to send a document it knows is broken.
  let doc;
  try {
    doc = JSON.parse(text);
  } catch {
    return null;
  }
  const list = Array.isArray(doc) ? doc : (doc && Array.isArray(doc.rules) ? doc.rules : null);
  return list === null ? null : list.length;
}

function read(storage) {
  try {
    return storage.getItem(KEY);
  } catch {
    return null;
  }
}
