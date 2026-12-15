-- The source revisions of a v2 dataset's head observation. `version_source` describes the
-- build that wrote a version row, and a later build that finds the same `cv_` moves only the
-- head's observation, so the staleness rule reads the revisions of the build that observed
-- the head from here. `dfo_apis.stores.database.v2_versions.observe_head` replaces a
-- dataset's rows, and sets `head_sources_read_at` to the observation's `head_read_at`, in the
-- transaction that moves its head.
--
-- A head whose `head_sources_read_at` differs from its `head_read_at` was observed by a
-- writer that recorded no sources here, such as every head observed before this migration,
-- and the rule reads it as unobserved, so its next build records them.
--
-- The runtime and worker roles inherit access from 0001 and 0012. The column is nullable and
-- the table new, so an image without the migration names neither and runs unchanged.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.v2_dataset ADD COLUMN IF NOT EXISTS head_sources_read_at timestamptz;

CREATE TABLE IF NOT EXISTS datasets.head_source (
    dataset_id text NOT NULL REFERENCES datasets.v2_dataset (dataset_id) ON DELETE CASCADE,
    source text NOT NULL CHECK (source <> ''),
    revision text NOT NULL,
    known_by text NOT NULL CHECK (known_by IN ('release', 'refresh_date', 'age')),
    PRIMARY KEY (dataset_id, source)
);
