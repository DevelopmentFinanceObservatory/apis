-- Each stored version's `facts.dimensions` entry states its dimension as `name`, the member the
-- contract's `VersionFacts` gives it. Facts a build wrote before `facts.dimension_facts` left
-- v1's `label` out carry both, and route 10 serves stored facts as they are. This removes
-- `label` from each entry that also has `name`, keeping the entries' order.
--
-- Only rows with such an entry are rewritten, so the statement changes nothing on a row it has
-- already rewritten. An image that writes `label` reads `dimensions` back only as the body it
-- serves, so it runs beside rewritten rows. The migration runs once, so a row such an image
-- writes after it keeps `label`, and rewriting such rows takes a later migration that repeats
-- this statement.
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
