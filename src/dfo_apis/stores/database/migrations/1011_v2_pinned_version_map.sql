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
-- Version mappings leave `datasets.id_map`, which keeps `spec_v1` and `ops`, both keyed by the
-- old dataset id alone. Each `pinned_cv` row moves here once for every v1 record of its old
-- `cv_` whose dataset (its `spec_v1` mapping, else its own id) is the dataset of the version the
-- row names, the pairs `migrate-pins` keeps; a derived rendering (`base_content_version` set)
-- is never kept and moves nothing. A pair whose dataset differs gets no row, and a
-- `migrate-pins` rerun writes its own. The `pinned_cv` rows are then deleted and the kind
-- check narrowed, so no statement can write one again.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES gives the runtime role its access, and
-- 0012_worker_role.sql makes the worker role a member of it. An image without this migration
-- reads redirects from `id_map` and finds none, so a rollback across it runs only while this
-- table is empty.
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

INSERT INTO datasets.pinned_version_map
    (old_dataset, old_version, dataset_id, new_version, support, created_at)
SELECT r.subject_id, r.content_version, v.dataset_id, v.id, m.support, m.created_at
FROM datasets.id_map m
JOIN datasets.v2_version v ON v.id = m.new_id
JOIN datasets.version_record r
    ON r.content_version = m.old_id AND r.base_content_version IS NULL
LEFT JOIN datasets.id_map s ON s.old_id = r.subject_id AND s.kind = 'spec_v1'
WHERE m.kind = 'pinned_cv' AND COALESCE(s.new_id, r.subject_id) = v.dataset_id
ON CONFLICT (old_dataset, old_version) DO NOTHING;

DELETE FROM datasets.id_map WHERE kind = 'pinned_cv';

ALTER TABLE datasets.id_map
    DROP CONSTRAINT id_map_kind_check,
    ADD CONSTRAINT id_map_kind_check CHECK (kind IN ('spec_v1', 'ops'));
