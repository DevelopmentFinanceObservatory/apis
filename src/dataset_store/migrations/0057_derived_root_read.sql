-- Which derived versions were computed from which root versions.
--
-- A row says that an analysis run computing the derived version `(subject_id, content_version)`
-- read the root version `(root_subject_id, root_content_version)`: the version listing the file
-- the root read, the one whose links its move facts came from. The run writes it beside its
-- record of the derived frame's move facts on the frame file's link
-- (`datasets_api.version_store.LiveVersionRecordWriter.store_derived_facts`).
--
-- When a write leaves a link of a root version storing facts that change what its roots carry,
-- a refill's or a render's, the worker's reconcile of that root version
-- (`datasets_api.operations.derived_facts_reconcile`) reads the derived versions that read it here
-- (`LiveVersionRecordWriter.derived_readers`), newest first and one past its cap, and brings the
-- record of each whose record is behind its roots' links up to them, so the derived manifest
-- states facts under the root's read without another analysis request. The index on the root
-- version and `recorded_at` serves that read in order, so it reads one row past the cap however
-- many derived versions read the root. Every run of a pair moves `recorded_at` to its own write,
-- a run whose record the link did not keep included.
--
-- A derived version computed before this table has no row, and nothing backfills it: its next
-- analysis run writes one. Rows are never updated past `recorded_at` and never deleted.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES covers this table for the runtime role, and
-- 0012_worker_role.sql makes the worker role a member of it, so this migration needs no GRANT
-- statements of its own. The foreign key takes SHARE ROW EXCLUSIVE on `version_record` for the
-- moment the empty table is created; `lock_timeout` fails it after five seconds, so later writes
-- do not queue behind it. The previous image never reads or writes the table. Re-running this
-- migration changes nothing.

SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.derived_root_read (
    root_subject_id text NOT NULL,
    root_content_version text NOT NULL,
    subject_id text NOT NULL,
    content_version text NOT NULL,
    recorded_at timestamptz NOT NULL,
    PRIMARY KEY (root_subject_id, root_content_version, subject_id, content_version),
    FOREIGN KEY (subject_id, content_version)
        REFERENCES datasets.version_record (subject_id, content_version)
);

CREATE INDEX IF NOT EXISTS derived_root_read_newest
    ON datasets.derived_root_read (root_subject_id, root_content_version, recorded_at DESC);
