-- When a reader last listed a version's frame-layout file, which the move facts sweep reads.
--
-- A row records the last time a door listed the bare frame-layout Parquet file of
-- `artifact_digest` linked under the version `(subject_id, content_version)`: a manifest door
-- (the mint, the snapshot read, the dataset GET and the operations poll) or an analysis root's
-- read, the Presentation frames, components and shares doors among them
-- (`datasets_api.operations.move_facts_refill.offer_served_refills`). Each process writes a
-- file's row at most once per `move_facts_refill.READ_MARK_INTERVAL` (an hour), and the
-- upsert keeps a row that records a read within it, so a hot file costs one write an hour. No
-- worker writes it: neither the sweep nor a refill reads a file for a caller.
--
-- When the facts stamp moves, the sweep (`datasets_api.operations.move_facts_sweep`) reads the
-- move facts of the files read in the last seven days that have no `datasets.move_facts` row
-- under the new stamp, newest read first, resuming after a keyset cursor
-- `(read_at, subject_id, content_version, artifact_digest)` in descending order.
-- `file_read_recency` serves that scan, so it starts at the cursor and stops at the window's
-- start or the run's limit, whatever the table holds.
--
-- The daily `datasets-maintenance age-operations` run deletes the rows read more than
-- `move_facts_sweep.FILE_READ_RETENTION` ago, the sweep's seven days and a day of margin
-- (`datasets_api.version_store.delete_aged_file_reads`), so the table holds about a week of
-- reads, a row of about two hundred bytes for each file read.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES covers this table for the runtime role, and
-- 0012_worker_role.sql makes the worker role a member of it. Creating an empty table and its
-- index locks no other table. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.file_read (
    subject_id text NOT NULL,
    content_version text NOT NULL,
    artifact_digest text NOT NULL,
    read_at timestamptz NOT NULL,
    PRIMARY KEY (subject_id, content_version, artifact_digest)
);

CREATE INDEX IF NOT EXISTS file_read_recency
    ON datasets.file_read (read_at DESC, subject_id DESC, content_version DESC, artifact_digest DESC);
