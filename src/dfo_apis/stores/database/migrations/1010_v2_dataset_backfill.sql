-- Dataset rows for registered identity version 2 definitions that have none.
--
-- `dfo_apis.v2.known.resolve_dataset` treats an identity version 2 `spec_registry` row with no
-- `datasets.v2_dataset` row as a definition the daily delete removed, and answers
-- `dataset_unknown`. The v1 sidecar path (`register_sidecar` and the generic registry) registers
-- identity version 2 definitions without a dataset row, so each such id is given one here, with
-- `last_used_at` now. The definition delete runs on no schedule before this migration, so no row
-- it removed is written back.
--
-- An image without this migration reads the rows as it reads a dataset row route 5 writes.

INSERT INTO datasets.v2_dataset (dataset_id, identity_version)
SELECT r.spec_id, r.identity_version
FROM datasets.spec_registry r
WHERE r.identity_version = '2'
ON CONFLICT (dataset_id) DO NOTHING;
