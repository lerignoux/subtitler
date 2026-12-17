import { test } from 'node:test';
import assert from 'node:assert/strict';
import { warm, cached } from '../../app/fonts.js';

function streamed(chunks, { length = null, name = 'NotoSansCJK-jp.ttc' } = {}) {
  const total = length ?? chunks.reduce((n, c) => n + c.length, 0);
  return async () => ({
    ok: true,
    status: 200,
    headers: {
      get: (h) => h === 'content-disposition' ? `attachment; filename="${name}"`
        : h === 'content-length' ? String(total) : null,
    },
    body: {
      getReader: () => {
        let i = 0;
        return { read: async () => i < chunks.length
          ? { done: false, value: chunks[i++] } : { done: true } };
      },
    },
  });
}

test('the bytes of a font arrive in pieces, and the page is told how far in', async () => {
  const seen = [];
  const font = await warm(streamed([new Uint8Array(4), new Uint8Array(6)]), 'ja',
    'NotoSansCJK-jp', (got, total) => seen.push([got, total]));
  assert.deepEqual(seen, [[4, 10], [10, 10]]);
  assert.equal(font.family, 'NotoSansCJK-jp');
  assert.equal(font.name, 'NotoSansCJK-jp.ttc');
  assert.equal(font.bytes.length, 10);
});

test('a language is downloaded once however many places ask for it', async () => {
  let asks = 0;
  const count = async () => { asks += 1; return streamed([new Uint8Array(3)])('x'); };
  const [a, b] = await Promise.all([
    warm(count, 'zh', 'NotoSansCJK-sc'),
    warm(count, 'zh', 'NotoSansCJK-sc'),
  ]);
  assert.equal(asks, 1);
  assert.equal(a, b);
  assert.equal(cached('zh'), a);
});

test('the whole font is one set of bytes, not the pieces it came in', async () => {
  const font = await warm(streamed([Uint8Array.from([1, 2]), Uint8Array.from([3])]),
    'en', 'Inter');
  assert.deepEqual([...font.bytes], [1, 2, 3]);
});

test('a font the server has no answer for names the language that went unanswered', async () => {
  const missing = async () => ({ ok: false, status: 404, headers: { get: () => null } });
  await assert.rejects(() => warm(missing, 'ko', 'NotoSansCJK-kr'),
    /no font for ko \(404\)/);
});

test('a font that failed to arrive is asked for again, not remembered as failed', async () => {
  let tries = 0;
  const then = async () => {
    tries += 1;
    if (tries === 1) return { ok: false, status: 500, headers: { get: () => null } };
    return streamed([new Uint8Array([7])])();
  };
  await assert.rejects(() => warm(then, 'fr', 'Inter'));
  const font = await warm(then, 'fr', 'Inter');
  assert.equal(tries, 2);
  assert.deepEqual([...font.bytes], [7]);
});
