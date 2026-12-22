-- Brings each stored version's `facts` to the shape every writer stores and route 8 and route
-- 10 require (`versions.version_facts`). The image that predates the `facts_format` marker
-- writes facts in its own shape while it serves beside `1023_v2_version_stored_facts.sql`,
-- until its requests and build tasks end. These statements rewrite such rows as that file
-- rewrites them:
-- - each `dimensions` entry that has `name` loses `label`, keeping the entries' order.
-- - `trace` and `inputs` are removed.
-- - `facts_format` 1 is added where it is missing.
-- - `codes` is removed from `files`, which keeps `csv` and `parquet` only.
--
-- Each statement matches no row already in the stored shape, so it leaves the facts every
-- current writer stores unchanged, and a second run changes nothing.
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
