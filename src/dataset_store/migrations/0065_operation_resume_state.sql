-- Where a move facts sweep resumes.
--
-- `resume_state` holds what a move facts sweep's next run starts from
-- (`datasets_api.operations.move_facts_sweep.SweepProgress`): the keyset cursor of the last
-- file it passed, how many files it has passed, and how long it has handed its worker slot back
-- to waiting mints. The worker writes it after each file and before each requeue
-- (`LiveOperationStore.record_resume_state`), and no reset clears it, so a requeue, a transient
-- failure or a recovered row resumes where the sweep stopped and a file costs the sweep at most
-- one try per stamp. It is NULL on every other operation.
--
-- Adding a nullable column with no default rewrites no row. ALTER TABLE takes ACCESS EXCLUSIVE
-- on `operation`, and `lock_timeout` fails it after five seconds so that it does not queue
-- every later write behind it. Apply this migration before deploying an API or worker image
-- that reads the column: every `LiveOperationStore` statement in such an image that returns an
-- operation row selects it. An image older than the column runs unchanged against the migrated
-- table. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.operation
    ADD COLUMN IF NOT EXISTS resume_state jsonb;
