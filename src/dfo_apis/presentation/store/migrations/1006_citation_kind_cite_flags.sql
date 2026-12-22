-- Rewrites the citations the image without the citation kind writes while it serves beside
-- `1005_citation_kind.sql`, until its requests end, as that file rewrites them. Such an image
-- writes a citation as a component of kind source, a revision whose editing_state holds cite
-- true, and an intent whose request holds kind source and either a top-level cite or, for a
-- revise of a citation, cite true in its editing_state. It also revises a citation as an
-- uncited source, leaving a pending edit whose kind differs from its component's.
--
-- A v2 component whose current revision is a source with cite true becomes kind citation, and
-- its revisions from the first cited one onward carry kind citation. A source request with a
-- top-level cite, or with cite true in its editing_state, becomes kind citation, except where
-- its component exists and is not a citation, where its cite becomes null. Every revision and
-- intent then loses its editing_state cite member. A pending edit whose kind differs from its
-- component's citation kind has its whole batch abandoned with failure citation_kind.
--
-- The image with the citation kind writes no kind source request with a cite, no editing_state
-- cite member, and no edit that changes a component's kind, so no statement matches a row it
-- writes, and a second run changes nothing.
SET LOCAL lock_timeout = '5s';

UPDATE presentation.v2_component AS c
SET kind = 'citation'
FROM presentation.v2_component_revision AS r
WHERE c.kind = 'source'
  AND r.component_id = c.id
  AND r.revision = c.current_revision
  AND r.editing_state -> 'cite' = 'true'::jsonb;

UPDATE presentation.component_write AS w
SET request = jsonb_set(w.request #- '{editing_state,cite}', '{cite}', 'null'::jsonb)
WHERE w.request -> 'editing_state' ->> 'kind' = 'source'
  AND (
      w.request ->> 'cite' IS NOT NULL
      OR w.request -> 'editing_state' -> 'cite' = 'true'::jsonb
  )
  AND EXISTS (
      SELECT 1
      FROM presentation.v2_component AS c
      WHERE c.id = w.component_id
        AND c.kind <> 'citation'
  );

UPDATE presentation.component_write
SET request = jsonb_set(
    request #- '{editing_state,cite}', '{editing_state,kind}', '"citation"'::jsonb
)
WHERE request -> 'editing_state' ->> 'kind' = 'source'
  AND (
      request ->> 'cite' IS NOT NULL
      OR request -> 'editing_state' -> 'cite' = 'true'::jsonb
  );

UPDATE presentation.component_write
SET request = request #- '{editing_state,cite}'
WHERE request -> 'editing_state' -> 'cite' IS NOT NULL;

UPDATE presentation.component_write
SET state = 'abandoned', failure = 'citation_kind'
WHERE state = 'pending'
  AND batch_id IN (
      SELECT w.batch_id
      FROM presentation.component_write AS w
      JOIN presentation.v2_component AS c ON c.id = w.component_id
      WHERE w.state = 'pending'
        AND w.request ->> 'operation' = 'edit'
        AND jsonb_typeof(w.request -> 'legacy') IS DISTINCT FROM 'object'
        AND c.kind = 'citation'
        AND w.request -> 'editing_state' ->> 'kind' <> 'citation'
  );

UPDATE presentation.v2_component_revision AS r
SET editing_state = jsonb_set(r.editing_state - 'cite', '{kind}', '"citation"'::jsonb)
FROM presentation.v2_component AS c
WHERE c.id = r.component_id
  AND c.kind = 'citation'
  AND r.editing_state ->> 'kind' = 'source'
  AND r.revision >= (
      SELECT min(f.revision)
      FROM presentation.v2_component_revision AS f
      WHERE f.component_id = c.id
        AND f.editing_state -> 'cite' = 'true'::jsonb
  );

UPDATE presentation.v2_component_revision
SET editing_state = editing_state - 'cite'
WHERE editing_state -> 'cite' IS NOT NULL;
