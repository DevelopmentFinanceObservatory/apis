-- A v1 card mapped before the mapper recorded intents has none in its editing state. Pages pin
-- item revisions, so the intent goes into the stored revision. The runtime login has no UPDATE
-- on the table, and this function adds a missing intent to a mapped card's revision and nothing
-- else. It runs as the table's owner.
SET LOCAL lock_timeout = '5s';

CREATE FUNCTION presentation.fill_component_intent(
    target_id text, target_revision integer, target_intent jsonb
) RETURNS boolean
LANGUAGE sql VOLATILE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    UPDATE presentation.v2_component_revision
    SET editing_state = editing_state || jsonb_build_object(
        'select',
        COALESCE(editing_state -> 'select', '{}'::jsonb)
            || jsonb_build_object('intent', target_intent)
    )
    WHERE component_id = target_id AND revision = target_revision
      AND jsonb_typeof(target_intent) = 'object'
      AND editing_state ->> 'legacy_component_id' IS NOT NULL
      AND editing_state -> 'select' -> 'intent' IS NULL
    RETURNING true;
$$;

REVOKE EXECUTE ON FUNCTION presentation.fill_component_intent(text, integer, jsonb) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION presentation.fill_component_intent(text, integer, jsonb)
    TO "{{RUNTIME_DB_USER}}";

-- The mapped revisions that draw rows and have no intent, for the mapper's scan
-- (`mapping._WITHOUT_INTENT`). It is empty once every card has one.
CREATE INDEX v2_component_revision_without_intent
    ON presentation.v2_component_revision (component_id, revision)
    WHERE editing_state->>'legacy_frame_spec_id' IS NOT NULL
      AND editing_state->>'legacy_component_id' IS NOT NULL
      AND editing_state->>'kind' IN ('line', 'bar', 'table', 'key_number')
      AND editing_state->'select'->'intent' IS NULL;

-- The mapper reads the frames that shares show a card on.
CREATE INDEX share_slot_card ON presentation.share_slot (component_id, component_revision)
    WHERE component_id IS NOT NULL;
