-- The proof that a withdrawn version's objects are gone. A withdrawal with no row here is
-- `withdrawing`, one with a row is `purged`, and no column holds the state, so it cannot drift
-- from the buckets.
--
-- A writer of a version's objects reads the withdrawal immediately before its first create, so
-- one attempt can keep writing for at most `writer_deadline` after the withdrawal commits. A
-- row is written once a listing of the version's `{cv}/` prefix in the working and the pinned
-- bucket, begun at `listed_at`, returned no object. The row repeats the withdrawal's
-- `withdrawn_at` under a foreign key to it, so the check below holds the listing to the fence
-- the database recorded: a listing begun before `withdrawn_at + writer_deadline` cannot be
-- stored. `listed_at` is read from the database clock, as `withdrawn_at` is. `verified_by`
-- names the command that wrote the row.
--
-- Rows are kept for good and as written, as withdrawals are: the runtime role inserts and
-- reads, and cannot update or delete them. 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES gives
-- the runtime role its access, and 0012_worker_role.sql makes the worker role a member of it.
-- An image without this migration never names the table or the new index, and a withdrawal it
-- writes has no row until a later image verifies it.
SET LOCAL lock_timeout = '5s';

-- The target of the purge row's foreign key. `version_id` alone is the primary key, so the
-- pair is unique already.
CREATE UNIQUE INDEX IF NOT EXISTS withdrawal_version_withdrawn_at
    ON datasets.withdrawal (version_id, withdrawn_at);

CREATE TABLE IF NOT EXISTS datasets.withdrawal_purge (
    version_id text PRIMARY KEY,
    withdrawn_at timestamptz NOT NULL,
    writer_deadline interval NOT NULL CHECK (writer_deadline > interval '0'),
    listed_at timestamptz NOT NULL,
    verified_by text NOT NULL CHECK (verified_by <> ''),
    verified_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (version_id, withdrawn_at)
        REFERENCES datasets.withdrawal (version_id, withdrawn_at),
    CHECK (listed_at >= withdrawn_at + writer_deadline),
    CHECK (verified_at >= listed_at)
);

REVOKE UPDATE, DELETE, TRUNCATE ON datasets.withdrawal_purge FROM "{{RUNTIME_DB_USER}}";
