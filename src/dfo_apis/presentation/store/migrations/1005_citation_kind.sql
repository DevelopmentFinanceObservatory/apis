-- A citation is its own component kind. A v2 component whose current revision is a source with
-- cite true becomes kind citation, and every revision and write intent of it carries kind
-- citation and no cite member. Every other revision and intent loses its cite member, and an
-- intent of a component that is no longer cited loses its citation, so each request reads as
-- the Edit the image validates. A rerun changes nothing.
--
-- An image without this file reads a rewritten row as a component of an unknown kind: it gives
-- no links.version, since it looks for cite true, and its PATCH revises the row as an uncited
-- component. Its rollback approval therefore requires that no citation row exists.
SET LOCAL lock_timeout = '5s';

UPDATE presentation.v2_component AS c
SET kind = 'citation'
FROM presentation.v2_component_revision AS r
WHERE c.kind = 'source'
  AND r.component_id = c.id
  AND r.revision = c.current_revision
  AND r.editing_state -> 'cite' = 'true'::jsonb;

UPDATE presentation.component_write AS w
SET request = jsonb_set(
    w.request #- '{editing_state,cite}', '{editing_state,kind}', '"citation"'::jsonb
)
FROM presentation.v2_component AS c
WHERE c.id = w.component_id
  AND c.kind = 'citation'
  AND w.request -> 'editing_state' ->> 'kind' = 'source';

UPDATE presentation.component_write
SET request = jsonb_set(request #- '{editing_state,cite}', '{cite}', 'null'::jsonb)
WHERE request -> 'editing_state' ->> 'kind' = 'source'
  AND request ->> 'cite' IS NOT NULL;

UPDATE presentation.component_write
SET request = request #- '{editing_state,cite}'
WHERE request -> 'editing_state' -> 'cite' IS NOT NULL;

UPDATE presentation.v2_component_revision AS r
SET editing_state = jsonb_set(r.editing_state - 'cite', '{kind}', '"citation"'::jsonb)
FROM presentation.v2_component AS c
WHERE c.id = r.component_id
  AND c.kind = 'citation'
  AND r.editing_state ->> 'kind' = 'source';

UPDATE presentation.v2_component_revision
SET editing_state = editing_state - 'cite'
WHERE editing_state -> 'cite' IS NOT NULL;
