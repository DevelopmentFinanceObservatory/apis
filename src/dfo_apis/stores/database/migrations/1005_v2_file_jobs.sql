-- Version 2 file jobs: rows of `datasets.operation` of kind `xlsx` or `bundle`, beside `build`.
-- `dfo_apis.datasets.serving.operations.jobs.insert_file_jobs` writes them.
--
-- The publication transaction of a version inserts one `pending` row per prepared file, with
-- the version's dataset as `dataset` and `<cv>:<kind>` as `fingerprint`, so the join index of
-- 1003 holds one live row per version and kind. The worker claims, leases and fences such a
-- row as it does a build. The migration widens the `kind` check of 1003 and changes nothing
-- else.
--
-- `migrate` runs the file in one transaction, so the ALTER holds ACCESS EXCLUSIVE on
-- `datasets.operation` until commit, through the check's scan, as 1003 does.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.operation
    DROP CONSTRAINT operation_kind_check,
    ADD CONSTRAINT operation_kind_check CHECK (kind IN ('build', 'xlsx', 'bundle'));
