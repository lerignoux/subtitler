import { test } from 'node:test';
import assert from 'node:assert/strict';

import { KEY, stored, edited, remember, forget, rulesIn } from '../../app/corrections.js';

const memory = () => {
  const map = new Map();
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: (k) => map.delete(k),
  };
};

const SHIPPED = '{"rules": [{"find": "uh", "replace": ""}]}';

test('a browser that edited nothing gets the rules the image ships', () => {
  assert.equal(stored(memory(), SHIPPED), SHIPPED);
  assert.equal(edited(memory()), false);
});

test('an edit is kept, and the page can say where the rules come from', () => {
  const store = memory();
  remember(store, '{"rules": []}');
  assert.equal(stored(store, SHIPPED), '{"rules": []}');
  assert.equal(edited(store), true);
  forget(store);
  assert.equal(stored(store, SHIPPED), SHIPPED);
  assert.equal(edited(store), false);
});

test('the key is one the page can name in the console', () => {
  const store = memory();
  remember(store, 'x');
  assert.equal(store.getItem(KEY), 'x');
});

test('a browser that refuses storage still runs the job in front of it', () => {
  // private mode, a full quota, no storage at all: the rules of this job are not lost
  // over next visit's, and the page does not throw while showing them
  const denied = {
    getItem() { throw new Error('denied'); },
    setItem() { throw new Error('denied'); },
    removeItem() { throw new Error('denied'); },
  };
  assert.equal(stored(denied, SHIPPED), SHIPPED);
  assert.equal(remember(denied, 'x'), false);
  forget(denied);
  assert.equal(edited(denied), false);
});

test('the page counts rules rather than trusting a textarea', () => {
  assert.equal(rulesIn('{"rules": [{"find": "a", "replace": "b"}]}'), 1);
  assert.equal(rulesIn('[{"find": "a", "replace": "b"}, {"find": "c", "replace": "d"}]'), 2);
  assert.equal(rulesIn('{"rules": []}'), 0);
});

test('a document the server would refuse is refused here too', () => {
  // the same answer the POST would give, before an hour of transcription
  assert.equal(rulesIn('{oops'), null);
  assert.equal(rulesIn('"a string"'), null);
  assert.equal(rulesIn('{"find": "a", "replace": "b"}'), null);
  assert.equal(rulesIn(''), null);
});
