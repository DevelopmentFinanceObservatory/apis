-- A citation is its own component kind. A v2 component whose current revision is a source with
-- cite true becomes kind citation. Its revisions from the first cited one onward carry kind
-- citation, and its earlier revisions stay kind source. A write intent is rewritten by its own
-- request: a source request with a top-level cite, or with cite true in its editing_state as a
-- revise of a cited component on its own version carries, becomes kind citation, except where
-- its component exists and is not a citation, where its cite becomes null. Every revision and
-- intent then loses its editing_state cite member, so each request reads as the Edit the image
-- validates. A pending edit whose kind differs from its component's citation kind is an uncite
-- of a cited source, which no request makes once a citation is its own kind, so its whole batch
-- is abandoned with failure citation_kind: recovery refunds it and never commits it. A rerun
-- changes nothing.
--
-- An image without the citation kind reads a rewritten row as a component of an unknown kind: it
-- gives no links.version, since it looks for cite true, and its PATCH revises the row as an
-- uncited component. Its rollback approval therefore requires that no citation component and no
-- unsettled citation intent exists.
--
-- Such an image, serving after this file ran, writes each citation it creates or adds in the old
-- form: a component of kind source, a revision whose editing_state holds cite true, and an intent
-- whose request holds kind source and either a top-level cite or, for a revise of a citation,
-- cite true in its editing_state. The image with the citation kind reads
-- that component as a plain source with no links.version or cite_as, and refuses that intent when
-- it validates it as an Edit, so a replay of its Idempotency-Key and every recovery batch that
-- holds it raise. This file runs once, so rows such an image writes after it ran keep the old
-- form, and rewriting them takes a later migration that repeats these statements.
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
