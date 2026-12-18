/* What it means when the page can no longer reach the server that is running the job.

   A job that dies with an error answers, and the page shows what it said. A job whose
   process disappeared answers with nothing at all, and that distinction is the whole
   story of the two messages below: one is the app refusing, the other is the container
   being gone (the OOM killer took it loading the STT weights, 2026-12-17). */

export const POLL_TRIES = 3;

/** The job id the server does not know: it restarted, and the job went with it. */
export const LOST = (id) =>
  `the server no longer knows job ${id}: it restarted since the job started, and the job`
  + ' was in memory, not on disk. Nothing was written; check the container log.';

/** Three failed polls in a row: the server stopped answering mid-job. */
export const GONE = (err) =>
  `the server stopped answering while the job ran (${err && err.message}). If the`
  + ' process was killed, it ran out of memory: the container log shows the job\'s last'
  + ' message, and GET /api/health answers how much RAM the machine has free now.';

/** The job the page asked to stop — an outcome, not a failure. */
export const CANCELLED = 'cancelled: nothing was written, and the weights the job had '
  + 'taken on the GPU were handed back to it.';

/** Ask the server to stop a running job, and say what it answered with.

    A job is asked, not killed: it stops at the next checkpoint — the next part of a
    recording, the next cue of a translation — so the answer is "cancelling" now and
    "cancelled" a little later. `fetchImpl` is the fetch to use, so the test can watch. */
export async function cancel(fetchImpl, id) {
  const res = await fetchImpl(`/api/jobs/${id}/cancel`, { method: 'POST' });
  if (!res.ok) {
    throw new Error(`the server would not cancel job ${id} (HTTP ${res.status})`);
  }
  const job = await res.json();
  if (job.status === 'cancelled') throw new Error(CANCELLED);
  return job;
}
