-- Version 2 pass jobs: rows of `datasets.operation` of kind `pass`, beside `build`, `xlsx` and
-- `bundle`. `dfo_apis.datasets.serving.operations.jobs.insert_pass_job` writes them.
--
-- A pass moves every live share slot over a dataset to a new head version. The publication
-- that moves the head inserts one `pending` row with the dataset as `dataset` and
-- `pass:<cv>` as `fingerprint`, so the join index of 1003 holds one live row per dataset and
-- target version. `pass_cursor` is the last `datasets.hold` id the pass finished. It is a
-- column of its own because a claim resets `rows_written` and `inputs` on every attempt, and
-- the cursor must outlive an attempt. Only a pass row has one.
--
-- `migrate` runs the file in one transaction, so the ALTER holds ACCESS EXCLUSIVE on
-- `datasets.operation` until commit, through the checks' scans, as 1005 does.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.operation
    ADD COLUMN IF NOT EXISTS pass_cursor bigint,
    DROP CONSTRAINT operation_kind_check,
    ADD CONSTRAINT operation_kind_check CHECK (kind IN ('build', 'xlsx', 'bundle', 'pass')),
    ADD CONSTRAINT operation_pass_cursor CHECK (pass_cursor IS NULL OR kind = 'pass');
