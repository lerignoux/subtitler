import { test } from 'node:test';
import assert from 'node:assert/strict';

import { CANCELLED, cancel } from '../../app/jobs.js';

const answer = (job) => async () => ({ ok: true, json: async () => job });

test('cancel POSTs the ask and gives back what the server said', async () => {
  const seen = [];
  const fetchImpl = async (url, init) => {
    seen.push([url, init.method]);
    return answer({ job_id: 'a1', status: 'cancelling', message: 'cancelling' })();
  };
  const job = await cancel(fetchImpl, 'a1');
  assert.deepEqual(seen, [['/api/jobs/a1/cancel', 'POST']]);
  assert.equal(job.status, 'cancelling');
});

test('a job that had already finished is said so rather than failed', async () => {
  // asked too late: the page cannot tell a job it lost from one that finished a
  // moment ago, so the server answers with the status it has
  const job = await cancel(answer({ job_id: 'a1', status: 'done', message: 'done' }), 'a1');
  assert.equal(job.status, 'done');
});

test('a job that was already cancelled is an outcome, not a mystery', async () => {
  await assert.rejects(
    () => cancel(answer({ job_id: 'a1', status: 'cancelled', message: 'cancelled' }), 'a1'),
    (err) => err.message === CANCELLED,
  );
});

test('a server that would not cancel says which job it refused', async () => {
  const fetchImpl = async () => ({ ok: false, status: 404 });
  await assert.rejects(() => cancel(fetchImpl, 'nope'),
    (err) => err.message.includes('job nope') && err.message.includes('404'));
});
