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
-- The table starts with the files whose move facts were written in the sweep's seven days
-- (`move_facts_sweep.SWEEP_WINDOW`), so the first sweep after the deploy that adds it has a
-- history to select. A `datasets.move_facts` row is written when a render links the file, for
-- a reader's mint or ahead of any reader (a render ahead of a new head), or when a refill a
-- read queued stores it. Its `written_at` therefore stands in for a read: it approximates when
-- the file was last used, and it can name a file no reader has listed yet. Each file gets the
-- latest `written_at` across its stamps and judged digests as its `read_at`. The rows of
-- derived frames (`judged` empty, `datasets_api.manifest_models.DERIVED_JUDGED`), which their
-- analysis runs write from their roots' facts, are left out. A file read daily whose facts
-- were all written more than seven days ago gets no row, and keeps the lazy refill until a
-- reader lists it under this image. The seed reads all of `datasets.move_facts` once, under
-- ACCESS SHARE, which blocks no write to it.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES covers this table for the runtime role, and
-- 0012_worker_role.sql makes the worker role a member of it. Creating the table and its index
-- locks no other table. Re-running this migration keeps every row the table holds, and adds a
-- row only for a file in the window that has none.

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

INSERT INTO datasets.file_read (subject_id, content_version, artifact_digest, read_at)
SELECT subject_id, content_version, artifact_digest, max(written_at)
FROM datasets.move_facts
WHERE judged <> '' AND written_at >= now() - interval '7 days'
GROUP BY subject_id, content_version, artifact_digest
ON CONFLICT (subject_id, content_version, artifact_digest) DO NOTHING;
