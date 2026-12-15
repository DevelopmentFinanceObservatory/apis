-- Legacy version references, keyed by the v1 pair. A v1 content version hashes the frame alone,
-- so two v1 datasets with the same rows share one old `cv_`, and a v2 `cv_` hashes the dataset
-- and the rows, so each of them maps to its own kept version. A row maps one v1 pair
-- (`old_dataset`, `old_version`) to the v2 version `new_version` of `dataset_id`. One v2 dataset
-- and one old `cv_` give one new `cv_`, so every row of a (`dataset_id`, `old_version`) names the
-- same `new_version`. `datasets-maintenance admin migrate-pins` writes the rows.
--
-- A redirect matches `old_version` with the path's dataset as `old_dataset` (the primary key)
-- or as `dataset_id` (`pinned_version_map_dataset`), since a moved dataset's path names the new
-- dataset beside the old `cv_`. Unpin and takedown read the pair; the expiry passes and
-- takedown read every pair of a kept version (`pinned_version_map_new_version`). Neither id
-- has a foreign key: expiry deletes version rows, and the daily delete removes dataset rows.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES gives the runtime role its access, and
-- 0012_worker_role.sql makes the worker role a member of it. An image without this migration
-- never names the table and reads redirects from `datasets.id_map`, so a rollback across it
-- runs only while this table is empty.
SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.pinned_version_map (
    old_dataset text NOT NULL CHECK (old_dataset LIKE 'spec\_%'),
    old_version text NOT NULL CHECK (old_version LIKE 'cv\_%'),
    dataset_id text NOT NULL CHECK (dataset_id LIKE 'spec\_%'),
    new_version text NOT NULL CHECK (new_version ~ '^cv_[0-9a-f]{32}$'),
    support text NOT NULL CHECK (support IN ('single', 'bytes_equal', 'rows_equal')),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (old_dataset, old_version)
);

CREATE INDEX IF NOT EXISTS pinned_version_map_dataset
    ON datasets.pinned_version_map (dataset_id, old_version);
CREATE INDEX IF NOT EXISTS pinned_version_map_new_version
    ON datasets.pinned_version_map (new_version);
