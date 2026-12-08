-- The overlap policy a dataset version's reporter verdict was counted under.
--
-- `reporter_policy_key` is the key of the overlap policy (`datasets_api.reporter_counts.
-- overlap_policy_key`, the sha256 of the canonical JSON of the sorted overlapping reporters)
-- under which the writer counted the version's `reporters_summed` or `reporters_combined`
-- warning, or found none: a mint and a collapse write it with the version, and
-- `datasets-maintenance backfill-reporters-combined` with the verdict it counts. NULL on a row
-- an image that counted no reporters wrote. The backfill selects the rows whose key is NULL
-- or names another policy, so a stale verdict is found from this column alone, with no frame
-- read.
--
-- The key lives in this column, outside `warnings`, because the served `WarningModel` refuses
-- any field it does not name (`extra="forbid"`), so a warning carrying the key would fail an
-- image without it.
--
-- Adding a nullable column with no default rewrites no row; the `ALTER` takes ACCESS
-- EXCLUSIVE on `version_record` for the catalogue change, and `lock_timeout` fails it after
-- five seconds so that it does not queue every later write behind it. Re-running this
-- migration changes nothing.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.version_record
    ADD COLUMN IF NOT EXISTS reporter_policy_key text;
