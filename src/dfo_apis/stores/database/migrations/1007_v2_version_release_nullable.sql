-- A v2 version kept from a frame v1 pinned (`datasets-maintenance admin migrate-pins`) was
-- built by no graph release, so its `release` is NULL. Every build records its release.
-- `dfo_apis.stores.database.v2_versions.Version.release` reads NULL as `None`, and routes 8,
-- 9 and 10 leave `release` out of such a version's body.
--
-- `migrate` runs the file in one transaction. Dropping a NOT NULL constraint reads no rows.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.v2_version ALTER COLUMN release DROP NOT NULL;
