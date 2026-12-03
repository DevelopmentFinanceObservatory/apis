-- The series a `latest` dataset version's run read that hold no value in the year it serves.
--
-- `missing_year` is the version's `coverage.missing_year` (`datasets_api.manifest_models
-- .MissingYearCoverage`): how many such series, and the oldest and newest of their own latest
-- years, as `{"series", "start_year", "end_year"}`. NULL on a version that states none: one
-- whose series all hold the year, one under another window, and one an image without the
-- member wrote. A reader merges it into the version's `coverage`
-- (`dataset_store.snapshot._version_facts`).
--
-- The member lives in this column, outside the `coverage` column and the `coverage` of
-- `immutable_body`, because the served `CoverageModel` of an image without it refuses any
-- field it does not name (`extra="forbid"`), so a coverage carrying it would fail that image
-- during a rollout or after a rollback.
--
-- Adding a nullable column with no default rewrites no row; the `ALTER` takes ACCESS
-- EXCLUSIVE on `version_record` for the catalogue change, and `lock_timeout` fails it after
-- five seconds so that it does not queue every later write behind it. Re-running this
-- migration changes nothing.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.version_record
    ADD COLUMN IF NOT EXISTS missing_year jsonb;
