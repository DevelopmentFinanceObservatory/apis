-- The object names a writer registered before its first create-only write under a version's
-- `{cv}/` prefix, and the purge proof without a time bound.
--
-- A writer registers the exact names it will create or copy, per bucket tier, in a transaction
-- that holds the version's advisory lock (`write_grants.register`) and reads the withdrawal.
-- Takedown takes the same lock before it inserts the withdrawal, so a registration committed
-- first is visible to it, and one that comes second reads the withdrawal and is refused. The
-- set of names a withdrawn version can ever have is closed when the withdrawal commits, and
-- takedown overwrites each with a tombstone, which fails any create-only write still in flight.
-- `inputs` holds a derived build's input versions, so the takedown of an input finds the names
-- of a derived attempt that never got a version row. No foreign key: a build registers before
-- its version row exists.
--
-- `withdrawal_purge` loses `writer_deadline` and the check that held a listing to it: a purge
-- row now proves that every registered and listed name is a tombstone, which stays true once
-- true. The listing still begins at or after the withdrawal.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES gives the runtime role its access, and
-- 0012_worker_role.sql makes the worker role a member of it. Registrations are inserted and
-- deleted, never updated. An image without this migration never names `version_write`, and its
-- purge insert names `writer_deadline`, which this migration drops.
SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.version_write (
    version_id text NOT NULL,
    tier text NOT NULL CHECK (tier IN ('working', 'pinned')),
    object_name text NOT NULL,
    inputs text[] NOT NULL DEFAULT '{}',
    registered_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (version_id, tier, object_name)
);

CREATE INDEX IF NOT EXISTS version_write_inputs
    ON datasets.version_write USING gin (inputs);

REVOKE UPDATE, TRUNCATE ON datasets.version_write FROM "{{RUNTIME_DB_USER}}";

-- Dropping the column drops its own check and the table check that names it.
ALTER TABLE datasets.withdrawal_purge
    DROP COLUMN IF EXISTS writer_deadline,
    ADD CONSTRAINT withdrawal_purge_listed_after_withdrawal CHECK (listed_at >= withdrawn_at);
