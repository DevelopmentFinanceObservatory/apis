-- The move facts of a linked file: the facts that guard analysis calls over the frame a
-- frame-layout file holds (`datasets_api.manifest_models.MoveFactsModel`), stored with its link
-- so a later serve of the file states them as the render that linked it did
-- (`datasets_api.manifest_models.Manifest.move_facts`).
--
-- `datasets_api.version_store._insert_artifact` writes them with the link, beside the digest
-- they describe and the stamp of the code index they were read under, and writes them again
-- on a kept link of the same digest, since the same bytes of one version's rendering hold the
-- same frame. A reader states them only for that digest and stamp, so a row replaced by a
-- writer that predates this column, which names its columns and keeps this one, states none
-- until it is refilled. NULL on a file of another layout, a row linked before this column, and
-- a row inserted by a writer that predates it.
--
-- Adding a nullable column rewrites no row. The ALTER holds its ACCESS EXCLUSIVE lock for an
-- instant, and `lock_timeout` fails it after five seconds so that it does not queue every later
-- read of the table behind it. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.version_artifact
    ADD COLUMN IF NOT EXISTS move_facts jsonb;
