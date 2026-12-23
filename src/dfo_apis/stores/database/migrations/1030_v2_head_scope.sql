-- What the staleness rule needs to repair a v2 dataset built at a short place scope
-- (`dfo_apis.datasets.serving.builds.staleness`).
--
-- `head_scope_unsettled_read_at` is the `head_read_at` of an observation whose build took the
-- countries with data because a read of the full list of places timed out or failed. It is
-- null for a build that read the full list. A value that differs from `head_read_at` belongs
-- to an earlier observation, as when a writer without the column moved the head, and says
-- nothing of this one.
--
-- `head_kept_at` is when a build last ended without moving the head because that build
-- failed or fell short, or when a repair of the head was queued, which spaces the next try. A move of the head and a new stale mark
-- clear it.
--
-- The runtime and worker roles inherit access from 0001 and 0012. Both columns are nullable, so
-- an image without the migration names neither and runs unchanged.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.v2_dataset
    ADD COLUMN IF NOT EXISTS head_scope_unsettled_read_at timestamptz,
    ADD COLUMN IF NOT EXISTS head_kept_at timestamptz;
