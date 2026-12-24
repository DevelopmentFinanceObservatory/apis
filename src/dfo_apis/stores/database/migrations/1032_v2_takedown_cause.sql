-- Why each id was closed by a takedown, and the way back for one that was closed by mistake or
-- that holds sound rows once the source is corrected.
--
-- An id is `closed` by a `withdrawal` row, its `cv_`, or by a `version_revocation` row, written
-- `DATASET@VERSION`. `takedown_cause` says which version taken down, the `root`, closed it, and
-- `why`: `rows`, when it is the version named or holds the same rows, or `made_from`, when it is
-- derived from the root or is a cut of it. An id has one row for each reason, so one closed for
-- both has both. `admin lift-block` frees a `made_from` cause once every block of its root is
-- lifted, and a `rows` cause when the operator names the id (`--reissue`). A freed id still
-- answers `410`.
--
-- `takedown_freed_at` is the one rule for whether an id may be issued again: the time of the last
-- lift when every cause of its closing is freed, else NULL. An id with no cause, as one an image
-- without this file closed, counts as `rows` and is not free. A cause belongs to the closing it
-- was written with or after, so those of a closing that ended say nothing of the next one.
--
-- `takedown_blocks` gives the blocked datasets among those of a closed id and of the versions that
-- closed it. It reads the dataset ids those rows name, and not the other ids of a dataset nor
-- what a derived one is made from, which `dataset_blocks.refusing_block` reads for a build.
--
-- `end_withdrawal` is the only way to remove a withdrawal. A build calls it in the transaction
-- that writes the version, under the retention lock, with the time it began reading. It checks
-- the causes, that time and the blocks, then moves the withdrawal and its purge row, or the
-- revocation, to `withdrawal_ended`. It runs as its owner, since the runtime role cannot delete a
-- withdrawal, and the runtime role cannot write to the history by itself.
--
-- These checks stop a mistake in the code. They do not restrain the runtime role, which writes the
-- causes, frees them and lifts blocks for the operator's commands: a session that has the role can
-- do all three and then end a withdrawal. The function takes the time a build began reading as
-- given, and does not check that the caller writes a version, what its rows are, or whether what
-- they were made from is withdrawn. The builds check those.
--
-- `component_settlement.withdrawn_version` loses its foreign key, which would stop the move. A
-- replayed settlement reads the history when the withdrawal has ended.
--
-- A takedown of an id issued again blocks its dataset again, so the runtime role may now set who
-- set a block, when and why, beside the three `lifted` columns.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES gives the runtime role its access, and
-- 0012_worker_role.sql makes the worker role a member of it. An image without this file never
-- names these objects: its takedowns write withdrawals with no cause, and it ends none.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

CREATE TABLE IF NOT EXISTS datasets.takedown_cause (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    closed text NOT NULL CHECK (closed <> ''),
    root text NOT NULL CHECK (root <> ''),
    why text NOT NULL CHECK (why IN ('rows', 'made_from')),
    set_by text NOT NULL CHECK (set_by <> ''),
    set_at timestamptz NOT NULL DEFAULT now(),
    freed_at timestamptz CHECK (freed_at >= set_at),
    freed_by text CHECK (freed_by <> ''),
    free_reason text CHECK (free_reason <> ''),
    CHECK (num_nulls(freed_at, freed_by, free_reason) IN (0, 3))
);

CREATE UNIQUE INDEX IF NOT EXISTS takedown_cause_standing
    ON datasets.takedown_cause (closed, root, why) WHERE freed_at IS NULL;
CREATE INDEX IF NOT EXISTS takedown_cause_closed ON datasets.takedown_cause (closed);
CREATE INDEX IF NOT EXISTS takedown_cause_root ON datasets.takedown_cause (root);

REVOKE UPDATE, DELETE, TRUNCATE ON datasets.takedown_cause FROM "{{RUNTIME_DB_USER}}";
GRANT UPDATE (freed_at, freed_by, free_reason) ON datasets.takedown_cause
    TO "{{RUNTIME_DB_USER}}";

-- One row per closing that ended. `withdrawn_by`, `replaced_by` and the purge's columns are NULL
-- for a revocation, whose `revoked_at` is `withdrawn_at` here, and `trace_id` for a withdrawal.
CREATE TABLE IF NOT EXISTS datasets.withdrawal_ended (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    closed text NOT NULL CHECK (closed <> ''),
    withdrawn_by text,
    reason text,
    withdrawn_at timestamptz NOT NULL,
    replaced_by text,
    listed_at timestamptz,
    verified_by text,
    verified_at timestamptz,
    trace_id text,
    ended_at timestamptz NOT NULL DEFAULT now(),
    ended_by text NOT NULL CHECK (ended_by <> '')
);

CREATE INDEX IF NOT EXISTS withdrawal_ended_closed ON datasets.withdrawal_ended (closed);

REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON datasets.withdrawal_ended FROM "{{RUNTIME_DB_USER}}";

CREATE OR REPLACE FUNCTION datasets.takedown_freed_at(closed_id text) RETURNS timestamptz
LANGUAGE sql STABLE SET search_path = pg_catalog, pg_temp AS $$
    SELECT CASE WHEN bool_and(c.freed_at IS NOT NULL) THEN max(c.freed_at) END
    FROM (
        SELECT w.withdrawn_at AS closed_at FROM datasets.withdrawal w
        WHERE w.version_id = closed_id
        UNION ALL
        SELECT x.revoked_at FROM datasets.version_revocation x
        WHERE x.subject_id = split_part(closed_id, '@', 1)
        AND x.content_version = split_part(closed_id, '@', 2)
    ) AS closing
    JOIN datasets.takedown_cause c
        ON c.closed = closed_id AND (c.freed_at IS NULL OR c.set_at >= closing.closed_at)
$$;

CREATE OR REPLACE FUNCTION datasets.takedown_blocks(closed_id text) RETURNS SETOF text
LANGUAGE sql STABLE SET search_path = pg_catalog, pg_temp AS $$
    WITH named(id) AS (
        SELECT closed_id
        UNION SELECT c.root FROM datasets.takedown_cause c
        WHERE c.closed = closed_id AND c.set_at >= COALESCE(
            (SELECT w.withdrawn_at FROM datasets.withdrawal w WHERE w.version_id = closed_id),
            (
                SELECT x.revoked_at FROM datasets.version_revocation x
                WHERE x.subject_id = split_part(closed_id, '@', 1)
                AND x.content_version = split_part(closed_id, '@', 2)
            )
        )
    ), its(dataset_id) AS (
        SELECT split_part(n.id, '@', 1) FROM named n WHERE n.id LIKE '%@%'
        UNION SELECT v.dataset_id FROM named n JOIN datasets.v2_version v ON v.id = n.id
        UNION SELECT o.dataset_id FROM named n JOIN datasets.dataset_block o ON o.version_id = n.id
    )
    SELECT DISTINCT b.dataset_id FROM datasets.dataset_block b JOIN its USING (dataset_id)
    WHERE b.lifted_at IS NULL ORDER BY b.dataset_id
$$;

CREATE OR REPLACE FUNCTION datasets.end_withdrawal(
    closed_id text, read_at timestamptz, job text
) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    freed timestamptz;
BEGIN
    -- The row lock makes a second caller wait, and then find the closing ended.
    PERFORM 1 FROM datasets.withdrawal w WHERE w.version_id = closed_id FOR UPDATE;
    PERFORM 1 FROM datasets.version_revocation x
    WHERE x.subject_id = split_part(closed_id, '@', 1)
    AND x.content_version = split_part(closed_id, '@', 2) FOR UPDATE;
    freed := datasets.takedown_freed_at(closed_id);
    -- A NULL of either time ends nothing.
    IF (read_at > freed) IS NOT TRUE
        OR EXISTS (SELECT 1 FROM datasets.takedown_blocks(closed_id)) THEN
        RETURN false;
    END IF;
    INSERT INTO datasets.withdrawal_ended (
        closed, withdrawn_by, reason, withdrawn_at, replaced_by,
        listed_at, verified_by, verified_at, ended_by
    )
    SELECT w.version_id, w.withdrawn_by, w.reason, w.withdrawn_at, w.replaced_by,
        p.listed_at, p.verified_by, p.verified_at, job
    FROM datasets.withdrawal w LEFT JOIN datasets.withdrawal_purge p USING (version_id)
    WHERE w.version_id = closed_id;
    DELETE FROM datasets.withdrawal_purge p WHERE p.version_id = closed_id;
    DELETE FROM datasets.withdrawal w WHERE w.version_id = closed_id;
    WITH ended AS (
        DELETE FROM datasets.version_revocation x
        WHERE x.subject_id = split_part(closed_id, '@', 1)
        AND x.content_version = split_part(closed_id, '@', 2)
        RETURNING x.reason, x.revoked_at, x.trace_id
    )
    INSERT INTO datasets.withdrawal_ended (closed, reason, withdrawn_at, trace_id, ended_by)
    SELECT closed_id, e.reason, e.revoked_at, e.trace_id, job FROM ended e;
    RETURN true;
END
$$;

REVOKE ALL ON FUNCTION datasets.takedown_freed_at(text) FROM PUBLIC;
REVOKE ALL ON FUNCTION datasets.takedown_blocks(text) FROM PUBLIC;
REVOKE ALL ON FUNCTION datasets.end_withdrawal(text, timestamptz, text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION datasets.takedown_freed_at(text) TO "{{RUNTIME_DB_USER}}";
GRANT EXECUTE ON FUNCTION datasets.takedown_blocks(text) TO "{{RUNTIME_DB_USER}}";
GRANT EXECUTE ON FUNCTION datasets.end_withdrawal(text, timestamptz, text)
    TO "{{RUNTIME_DB_USER}}";

GRANT UPDATE (reason_code, set_by, set_at) ON datasets.dataset_block TO "{{RUNTIME_DB_USER}}";

ALTER TABLE datasets.component_settlement
    DROP CONSTRAINT IF EXISTS component_settlement_withdrawn_version_fkey;
