-- Where a move facts sweep resumes, how it ended, and when an operation was last reset.
--
-- `resume_state` holds what a move facts sweep's next run starts from
-- (`datasets_api.operations.move_facts_sweep.SweepProgress`): the keyset cursor of the last
-- file it passed, how many files it has passed and stored, and how long it has handed its
-- worker slot back to waiting mints. The worker writes it after each file and before each
-- requeue (`LiveOperationStore.record_resume_state`), and no reset clears it, so a requeue, a
-- transient failure or a recovered row resumes where the sweep stopped and a file costs the
-- sweep at most one try per stamp. The statement that marks a sweep `done` writes how it ended
-- (`SweepProgress.ending`): it reached the end of its files, it passed `SWEEP_MAX_FILES`, or it
-- ran out of restarts. It is NULL on every other operation.
--
-- `reset_at` is when `create_or_join` last reset the row under a new submission, NULL on a row
-- never reset. The reset statement stamps it and, for a caller that asks for a spacing (the
-- sweep's `ensure_sweep`, an hour), refuses a reset while the last one, or the row's
-- `created_at` when it has none, is younger than that, so the processes that read a stamp's
-- sweep failed reset it at most once an hour between them, its first restart included. A
-- mint's reset asks for none and runs at once.
--
-- Adding nullable columns with no default rewrites no row. ALTER TABLE takes ACCESS EXCLUSIVE
-- on `operation`, and `lock_timeout` fails it after five seconds so that it does not queue
-- every later write behind it. Apply this migration before deploying an API or worker image
-- that reads the columns: every `LiveOperationStore` statement in such an image that returns
-- an operation row selects them. An image older than the columns runs unchanged against the
-- migrated table, and its resets leave `reset_at` as it was. Re-running this migration changes
-- nothing.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.operation
    ADD COLUMN IF NOT EXISTS resume_state jsonb,
    ADD COLUMN IF NOT EXISTS reset_at timestamptz;
