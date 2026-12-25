-- Writes `data_built_at`, when the data under a calculation were built, into the facts of each
-- derived version that does not state it, by the rule of `v2_versions.oldest_built_at`: the oldest
-- `built_at` among the versions under it, through every derived version between, down to one that
-- states the date already. A version stays without it where one under it has no row, or was built
-- after the version that read it. The bundle states the date, so one that is made again after an
-- input was built again keeps its bytes.
--
-- Ids, files and every other member of the facts stay. A base version is not touched. An image that
-- does not know the member serves it as it is stored, and one it writes beside this file is read
-- from its inputs' rows.
--
-- The rows are locked in id order. `lock_timeout` ends a wait for one after five seconds, and
-- `statement_timeout` the statement after thirty. Both end with this file's transaction, which
-- then leaves nothing behind, and the next deploy runs it again. A second run changes only rows
-- whose date became known since.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';
SET LOCAL TIME ZONE 'UTC';

WITH RECURSIVE unstated AS MATERIALIZED (
    SELECT id, built_at, inputs
    FROM datasets.v2_version
    WHERE inputs <> '{}'::jsonb AND facts ->> 'data_built_at' IS NULL
    ORDER BY id
    FOR UPDATE
),
under (root, id, built_at, stated, inputs, known) AS (
    SELECT id, id, built_at, NULL::text, inputs, true FROM unstated
    UNION
    SELECT
        under.root,
        input.id,
        v.built_at,
        v.facts ->> 'data_built_at',
        v.inputs,
        COALESCE(v.built_at <= under.built_at, false)
    FROM under
    CROSS JOIN LATERAL jsonb_each_text(under.inputs) AS input (name, id)
    LEFT JOIN datasets.v2_version v ON v.id = input.id
    WHERE under.stated IS NULL
),
dated AS (
    SELECT root, min(COALESCE(stated::timestamptz, built_at)) AS oldest
    FROM under
    GROUP BY root
    HAVING bool_and(known)
)
UPDATE datasets.v2_version v
SET facts = v.facts || jsonb_build_object('data_built_at', dated.oldest)
FROM dated
WHERE v.id = dated.root;
