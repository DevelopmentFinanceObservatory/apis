-- Why the next version of a v2 dataset was refused, where a step of the calculation surely counts
-- the same amounts twice (`dfo_apis.datasets.serving.builds.refusals`).
--
-- `head_refused` has the problem the build failed with, the input versions, the release and the
-- rules it read. The dataset keeps its latest version, and no build computes the calculation again
-- until one of those three changes. A move of the head and a new stale mark clear it.
--
-- The runtime and worker roles inherit access from 0001 and 0012. The column is nullable, so an
-- image without the migration never names it and runs unchanged. A head that image moves keeps the
-- refusal, which says nothing while the head is not stale.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.v2_dataset
    ADD COLUMN IF NOT EXISTS head_refused jsonb;
