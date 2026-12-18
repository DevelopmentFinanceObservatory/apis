-- A citation is its own component kind. A v2 component whose current revision is a source with
-- cite true becomes kind citation. Its revisions from the first cited one onward carry kind
-- citation, and its earlier revisions stay kind source. A write intent is rewritten by its own
-- request: a source request with a top-level cite becomes kind citation, except where its
-- component exists and is not a citation, where its cite becomes null. Every revision and intent
-- then loses its editing_state cite member, so each request reads as the Edit the image
-- validates. A rerun changes nothing.
--
-- An image without the citation kind reads a rewritten row as a component of an unknown kind: it
-- gives no links.version, since it looks for cite true, and its PATCH revises the row as an
-- uncited component. Its rollback approval therefore requires that no citation component and no
-- unsettled citation intent exists.
--
-- Such an image, serving after this file ran, writes each citation it creates or adds in the old
-- form: a component of kind source, a revision whose editing_state holds cite true, and an intent
-- whose request holds kind source and a top-level cite. The image with the citation kind reads
-- that component as a plain source with no links.version or cite_as, and refuses that intent when
-- it validates it as an Edit, so a replay of its Idempotency-Key and every recovery batch that
-- holds it raise. Running these statements again rewrites those rows.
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
  AND w.request ->> 'cite' IS NOT NULL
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
  AND request ->> 'cite' IS NOT NULL;

UPDATE presentation.component_write
SET request = request #- '{editing_state,cite}'
WHERE request -> 'editing_state' -> 'cite' IS NOT NULL;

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
