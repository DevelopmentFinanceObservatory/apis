-- Every stored version states the digest of its rows, `rows_sha256` in its facts.
--
-- A takedown finds the versions with equal rows by it (`takedown_closure`, `same_data`), and a
-- version without one is known by its id alone. Every image that writes the table writes the
-- digest (`stored_facts.stored_facts`), and a later write of the facts keeps it.
--
-- The file stops while a row has none, and writes nothing. A deploy's log states the names of an
-- error and leaves its message out, so the error names the table and the constraint. Run by hand
-- in `psql`, it also gives the count. The deploy ends here, before the service moves, the earlier
-- image goes on serving, and the next deploy runs the file again.
--
-- ADD CONSTRAINT takes ACCESS EXCLUSIVE on `v2_version`, which blocks reads and writes while it
-- checks each row. `lock_timeout` fails it after five seconds of waiting, and
-- `statement_timeout` after ten seconds in all.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

DO $check$
DECLARE
    without bigint;
BEGIN
    SELECT count(*) INTO without
    FROM datasets.v2_version
    WHERE facts ->> 'rows_sha256' IS NULL;
    IF without > 0 THEN
        RAISE EXCEPTION '% row(s) of datasets.v2_version have no rows_sha256 in their facts', without
            USING ERRCODE = 'object_not_in_prerequisite_state',
                SCHEMA = 'datasets',
                TABLE = 'v2_version',
                CONSTRAINT = 'v2_version_rows_digest_check';
    END IF;
END;
$check$;

ALTER TABLE datasets.v2_version ADD CONSTRAINT v2_version_rows_digest_check
    CHECK (facts ->> 'rows_sha256' IS NOT NULL);
