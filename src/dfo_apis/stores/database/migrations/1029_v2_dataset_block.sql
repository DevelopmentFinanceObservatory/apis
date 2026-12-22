-- The block a takedown puts on a dataset. A withdrawal refuses one `cv_`, and a `cv_` hashes the
-- dataset's rows, so one row more at the source gives the withdrawn figures another `cv_`.
-- While a dataset has a row here with no `lifted_at`, no build of it or of a dataset derived
-- from it publishes.
--
-- One row per version taken down, written in the transaction that writes its withdrawal
-- (`takedown.take_down`), which holds the retention lock exclusive. A publication reads the
-- rows under the same lock held shared. `admin lift-block` sets the three `lifted` columns
-- together, once, and a repeat of the takedown leaves the row as it is. A lifted row still
-- refuses a build that began reading at or before `lifted_at`. `admin takedown
-- --source-corrected` writes the row lifted.
--
-- Rows are kept for good: the runtime role inserts, reads and lifts, and cannot delete one or
-- change what was blocked. No foreign key names the dataset or the version, since the daily
-- delete removes both rows after twelve months without use. The table holds no figures.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES gives the runtime role its access, and
-- 0012_worker_role.sql makes the worker role a member of it. An image without this file never
-- names the table, and publishes a blocked dataset.
--
-- `spec_alias` binds a posted id to the canonical one, and both build the same rows, so every
-- check of a block reads the binding both ways. Its primary key serves the posted id, and the
-- index here the served one. CREATE INDEX blocks writes of `spec_alias`, not reads, while it
-- builds, for `statement_timeout` at most.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

CREATE TABLE IF NOT EXISTS datasets.dataset_block (
    dataset_id text NOT NULL,
    version_id text NOT NULL CHECK (version_id ~ '^cv_[0-9a-f]{32}$'),
    reason_code text NOT NULL CHECK (reason_code IN ('version_withdrawn', 'version_replaced')),
    set_by text NOT NULL CHECK (set_by <> ''),
    set_at timestamptz NOT NULL DEFAULT now(),
    lifted_at timestamptz CHECK (lifted_at >= set_at),
    lifted_by text CHECK (lifted_by <> ''),
    lift_reason text CHECK (lift_reason <> ''),
    PRIMARY KEY (dataset_id, version_id),
    CHECK (num_nulls(lifted_at, lifted_by, lift_reason) IN (0, 3))
);

CREATE INDEX IF NOT EXISTS spec_alias_served ON datasets.spec_alias (served_spec_id);

REVOKE UPDATE, DELETE, TRUNCATE ON datasets.dataset_block FROM "{{RUNTIME_DB_USER}}";
GRANT UPDATE (lifted_at, lifted_by, lift_reason) ON datasets.dataset_block
    TO "{{RUNTIME_DB_USER}}";
