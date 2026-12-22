-- Brings each stored version's `facts` to the shape every writer stores and route 8 and route
-- 10 require (`versions.version_facts`):
-- - each `dimensions` entry states its dimension as `name`, the member the contract's
--   `VersionFacts` gives it. Facts a build wrote before `facts.dimension_facts` left v1's
--   `label` out carry both. This removes `label` from each entry that also has `name`, keeping
--   the entries' order.
-- - no `trace` or `inputs`, which route 10 renders from the row. Facts stored before the
--   `facts_format` marker can hold them, and this removes them.
-- - `facts_format` 1. Facts stored before the marker, and facts `admin migrate-pins` kept
--   before `pin_migration.pinned_facts` wrote it, have none, and this adds it.
-- - `files` with `csv` and `parquet` only (`facts.STORED_FILE_FORMATS`). A derived build wrote
--   its `codes` file there too, and this removes it; the row's `files` keeps it.
--
-- Each statement rewrites only rows it has not already rewritten, so a second run changes
-- nothing. An earlier image serves a rewritten row as it serves one its own writers store, so it
-- runs beside rewritten rows.
-- The migration runs once: a row such an image writes after it keeps `label`, or lacks
-- `facts_format`, until a later migration repeats these statements, and until then routes 8
-- and 10, which both render through `version_facts`, refuse a row with no marker with a 500.
SET LOCAL lock_timeout = '5s';

UPDATE datasets.v2_version
SET facts = jsonb_set(
    facts,
    '{dimensions}',
    (
        SELECT jsonb_agg(
            CASE
                WHEN jsonb_typeof(entry) = 'object' AND entry ? 'name' THEN entry - 'label'
                ELSE entry
            END
            ORDER BY position
        )
        FROM jsonb_array_elements(facts -> 'dimensions') WITH ORDINALITY AS item (entry, position)
    )
)
WHERE jsonb_typeof(facts -> 'dimensions') = 'array'
    AND jsonb_path_exists(facts, '$.dimensions[*] ? (exists(@.name) && exists(@.label))');

UPDATE datasets.v2_version
SET facts = facts - 'trace' - 'inputs'
WHERE facts ? 'trace' OR facts ? 'inputs';

UPDATE datasets.v2_version
SET facts = facts || '{"facts_format": 1}'::jsonb
WHERE NOT facts ? 'facts_format';

UPDATE datasets.v2_version
SET facts = facts #- '{files,codes}'
WHERE jsonb_typeof(facts -> 'files') = 'object' AND facts -> 'files' ? 'codes';
