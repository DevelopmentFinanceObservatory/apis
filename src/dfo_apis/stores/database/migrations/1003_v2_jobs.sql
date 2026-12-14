-- Version 2 jobs as rows of `datasets.operation`, beside the v1 operations.
-- `dfo_apis.datasets.serving.operations.jobs` reads and writes them.
--
-- A v2 row has a `job_` id, a non-NULL `kind` and `fingerprint`, and a new row per job. Every
-- v1 row leaves the new columns NULL (`oom_attempts` 0), so the join index never covers one.
--
-- `kind` is what the job does: `build` for a version build. `dataset` is the dataset the job
-- works on, and `fingerprint` the join key within it: the request before any input is
-- resolved (the dataset, the mode and the build-rule revision). The partial unique index on
-- (`dataset`, `fingerprint`) over non-terminal rows is that join key, so two requests for the
-- same work find one job, and a request after a terminal job starts a new one.
--
-- A v2 claim keeps its lease in the v1 columns: it sets `claimed_at` and `lease_seconds` to
-- 120, and every progress write sets `lease_seconds` to the seconds since `claimed_at` plus
-- 120, so every v1 statement that judges a lease judges a v2 row by the renewed lease. A v2
-- claim stores `final_delivery` FALSE, so `age-operations` abandons a lapsed v2 row only after
-- the operation deadline, and v2 recovery acts on it first. A v1 poll reads v1 rows only.
--
-- `memory_fraction` is the instance memory in use over its limit at the attempt's last
-- progress write. `oom_attempts` counts the lapsed attempts whose last progress write recorded
-- more than 0.85. `priority` is `foreground` or `background`, and `caller` the caller the job
-- counts against. `inputs` has the input versions the current attempt resolved. `problem` is
-- the problem body a failed job ends with, the one the synchronous call would answer.
-- `result_version` is the `cv_` a succeeded job published, in `datasets.v2_version`. The v1
-- (`subject_id`, `content_version`) pair keeps pointing at `version_record`.
--
-- The migration adds nullable columns, one with a constant default, and three partial indexes
-- that no v1 row enters. An image without it runs unchanged against the migrated table, since
-- no v1 statement names the columns.
--
-- `migrate` runs the file in one transaction, so the ALTER holds ACCESS EXCLUSIVE on
-- `datasets.operation` until commit, through the shape check's scan and the three index builds.
-- Inside one transaction neither `NOT VALID` with a later `VALIDATE CONSTRAINT` nor
-- `CREATE INDEX CONCURRENTLY` shortens that. v1 polls, claims and creates wait for one pass over
-- the table, which holds the live rows and the terminal rows of the last 30 days, since
-- `age-operations` deletes older ones.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.operation
    ADD COLUMN IF NOT EXISTS kind text CHECK (kind IN ('build')),
    ADD COLUMN IF NOT EXISTS dataset text,
    ADD COLUMN IF NOT EXISTS fingerprint text,
    ADD COLUMN IF NOT EXISTS oom_attempts integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS memory_fraction real,
    ADD COLUMN IF NOT EXISTS priority text CHECK (priority IN ('foreground', 'background')),
    ADD COLUMN IF NOT EXISTS caller text,
    ADD COLUMN IF NOT EXISTS inputs jsonb,
    ADD COLUMN IF NOT EXISTS problem jsonb,
    ADD COLUMN IF NOT EXISTS result_version text REFERENCES datasets.v2_version (id),
    -- A v2 row names its kind, dataset and fingerprint together, under a `job_` id.
    ADD CONSTRAINT operation_v2_job_shape CHECK (
        (kind IS NULL AND dataset IS NULL AND fingerprint IS NULL AND result_version IS NULL)
        OR (kind IS NOT NULL AND dataset IS NOT NULL AND fingerprint IS NOT NULL
            AND id LIKE 'job\_%')
    );

-- The join key: one non-terminal job per dataset and fingerprint.
CREATE UNIQUE INDEX IF NOT EXISTS operation_v2_job_join
    ON datasets.operation (dataset, fingerprint)
    WHERE fingerprint IS NOT NULL AND state IN ('pending', 'running');

-- Finds a terminal job of the same key, for the 24-hour out-of-memory repeat.
CREATE INDEX IF NOT EXISTS operation_v2_job_key
    ON datasets.operation (dataset, fingerprint, updated_at DESC)
    WHERE fingerprint IS NOT NULL;

-- Counts a caller's queued jobs.
CREATE INDEX IF NOT EXISTS operation_v2_job_queued_caller
    ON datasets.operation (caller)
    WHERE kind IS NOT NULL AND state = 'pending';
