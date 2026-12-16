-- Version 2 job waits: two columns of `datasets.operation` a `build` job uses while it waits on
-- another job. `dfo_apis.datasets.serving.operations.jobs.LiveJobStore.defer` writes both, and
-- `LiveJobStore.claim` clears `waiting_on`.
--
-- A derived build whose input's `build` job is live in another caller's hands goes back to
-- `pending` and frees its slot. `deferrals` counts those returns. Each return follows a claim,
-- and a claim increments `attempt_count`, the fencing token every write of an attempt checks
-- and the prefix of the objects it writes, so `attempt_count` stays monotonic and the attempt
-- cap (`JOB_MAX_ATTEMPTS`) reads `attempt_count - deferrals`: the attempts that ran and stopped,
-- not the claims that found their input building. `waiting_on` is the id of the input's job.
-- When that job publishes, fails or completes, its worker dispatches every `pending` row that
-- waits on it (`LiveJobStore.waiters`), and the `recover` task's re-dispatch of a queued job
-- stays the fallback. A row no deferral returned keeps `deferrals` 0, and only a deferred row
-- still `pending` holds a `waiting_on`.
--
-- An image without this migration runs unchanged against the migrated table, since no
-- statement of it names either column: its claims leave `waiting_on` as it was, and its cap
-- reads `attempt_count` alone, as it did before.
--
-- `migrate` runs the file in one transaction, so the ALTER holds ACCESS EXCLUSIVE on
-- `datasets.operation` until commit, through the index build's scan, as 1003 does. Neither
-- column rewrites the table: one is nullable, and the other has a constant default.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.operation
    ADD COLUMN IF NOT EXISTS deferrals integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS waiting_on text;

-- The waiters of a job: the pending rows a finished job dispatches.
CREATE INDEX IF NOT EXISTS operation_v2_job_waiting_on
    ON datasets.operation (waiting_on)
    WHERE waiting_on IS NOT NULL AND state = 'pending';
