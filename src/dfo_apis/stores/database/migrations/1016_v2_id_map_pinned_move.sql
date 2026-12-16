-- Version mappings leave `datasets.id_map` for `datasets.pinned_version_map`, keyed by the v1
-- pair. `id_map` keeps `spec_v1` and `ops`, both keyed by the old dataset id alone.
--
-- Each `pinned_cv` row is copied once for every v1 record of its old `cv_` whose dataset (its
-- `spec_v1` mapping, else its own id) is the dataset of the version the row names: the pairs
-- `datasets-maintenance admin migrate-pins` keeps. A derived rendering (`base_content_version`
-- set) is never kept and is not copied. A pair whose dataset differs gets no row, and a
-- `migrate-pins` rerun writes its own. The `pinned_cv` rows are then deleted and the kind check
-- narrowed, so no statement can write one again.
--
-- An image without this migration writes `pinned_cv` rows, which the narrowed check refuses,
-- and reads redirects from `id_map`, which no longer has them, so a rollback across it runs
-- only while `pinned_version_map` is empty.
--
-- `migrate` runs the file in one transaction. The ALTER holds ACCESS EXCLUSIVE on `id_map`
-- while the new check reads its rows.
SET LOCAL lock_timeout = '5s';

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
