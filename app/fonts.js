/* The font a burn into the picture needs.

   A CJK face is ~20 MB, and the page used to learn it wanted one when the transcript was
   already done: a 2 h film then spent two minutes downloading a font it could have had
   during the two hours of transcription. Asking for it the moment the browser is told to
   burn is what overlaps the two, and the bytes are kept here so the burn that follows the
   job finds them already rather than asking twice. */

const ready = new Map();   // language -> the font this page already has
const asked = new Map();   // language -> the download already on its way

// One download per language however many places ask: picking "burn into video" and then
// the target language asks twice, and a second 20 MB fetch is a second 20 MB.
export function warm(fetchImpl, lang, family, onProgress) {
  if (ready.has(lang)) return Promise.resolve(ready.get(lang));
  if (!asked.has(lang)) {
    asked.set(lang, pull(fetchImpl, lang, family, onProgress).then(
      (font) => { ready.set(lang, font); asked.delete(lang); return font; },
      (err) => { asked.delete(lang); throw err; }));
  }
  return asked.get(lang);
}

export function cached(lang) {
  return ready.get(lang) || null;
}

async function pull(fetchImpl, lang, family, onProgress) {
  const res = await fetchImpl(`/api/font?lang=${encodeURIComponent(lang)}`);
  if (!res.ok) throw new Error(`the server has no font for ${lang} (${res.status})`);
  const fileName = (res.headers.get('content-disposition') || '')
    .match(/filename="?([^";]+)/)?.[1] || `${family}.ttf`;
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body) {
    return { name: fileName, family, bytes: new Uint8Array(await res.arrayBuffer()) };
  }
  const chunks = [];
  let got = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (onProgress) onProgress(got, total);
  }
  const bytes = new Uint8Array(got);
  let at = 0;
  for (const chunk of chunks) { bytes.set(chunk, at); at += chunk.length; }
  return { name: fileName, family, bytes };
}
