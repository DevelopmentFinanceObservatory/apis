-- Run on a read-only Datasets snapshot. A shared file counts once.
WITH live AS (
    SELECT DISTINCT subject_id, content_version, artifact_digest
    FROM datasets.artifact_reference
    WHERE removed_at IS NULL
), pinned AS (
    SELECT DISTINCT artifact_digest
    FROM datasets.artifact_location
    WHERE tier = 'pinned'
)
SELECT
    (SELECT count(DISTINCT (subject_id, content_version)) FROM live) AS referenced_versions,
    count(*) AS stored_files,
    coalesce(sum(size_bytes), 0) AS stored_bytes,
    coalesce(sum(size_bytes) FILTER (WHERE artifact_digest IN
        (SELECT artifact_digest FROM live)), 0) AS referenced_bytes,
    (SELECT count(DISTINCT artifact_digest) FROM live
        WHERE artifact_digest NOT IN (SELECT artifact_digest FROM pinned)) AS missing_files
FROM pinned JOIN datasets.artifact_inventory USING (artifact_digest);
