-- Erases what a person wrote on a v1 share when it is taken down, and on a component an operator
-- withdrew, when the operator asks for it.
--
-- The triggers cover every path that takes a share down, those of an image without this file
-- included. The copies in /v2 of a share that names an owner stay until the account is deleted
-- (`erase_account_text`). Shares taken down before this file keep their text until
-- `admin erase-taken-down-shares --apply`.
SET LOCAL lock_timeout = '5s';

CREATE FUNCTION presentation.clear_taken_down_share() RETURNS trigger
LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
AS $$
BEGIN
    NEW.title := NULL;
    NEW.payload := NULL;
    RETURN NEW;
END;
$$;

CREATE TRIGGER share_taken_down_clear BEFORE UPDATE OF deleted_at ON presentation.share
    FOR EACH ROW WHEN (NEW.deleted_at IS NOT NULL)
    EXECUTE FUNCTION presentation.clear_taken_down_share();

-- Leaves in every revision and write of `components` the members that say what a mapped component
-- came from, as `erase_account_text` does.
CREATE FUNCTION presentation.erase_component_revisions(components text[]) RETURNS void
LANGUAGE sql VOLATILE
SET search_path = pg_catalog, pg_temp
AS $$
    UPDATE presentation.v2_component_revision AS r
    SET editing_state = (
        SELECT COALESCE(jsonb_object_agg(kept.key, kept.value), '{}')
        FROM jsonb_each(r.editing_state) AS kept
        WHERE kept.key IN (
            'kind', 'published', 'legacy_component_id', 'legacy_revision',
            'legacy_share_id', 'legacy_share_revision'
        )
    )
    WHERE r.component_id = ANY(components);
    UPDATE presentation.component_write AS w
    SET request = jsonb_set(
        w.request, '{editing_state}',
        (
            SELECT COALESCE(jsonb_object_agg(kept.key, kept.value), '{}')
            FROM jsonb_each(w.request -> 'editing_state') AS kept
            WHERE kept.key IN ('kind', 'published')
        )
    )
    WHERE jsonb_typeof(w.request -> 'editing_state') = 'object' AND w.component_id = ANY(components);
$$;

CREATE FUNCTION presentation.erase_taken_down_copies() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
BEGIN
    PERFORM presentation.erase_component_revisions(ARRAY(
        SELECT c.id FROM presentation.v2_component_map AS m
        JOIN presentation.v2_component AS c ON c.id = m.comp_id
        WHERE c.owner IS NULL AND (
            (m.kind = 'share' AND m.old_id = NEW.id)
            OR (m.kind = 'slot' AND m.authority = 'v1' AND starts_with(m.old_id, NEW.id || ':'))
        )
    ));
    RETURN NULL;
END;
$$;

CREATE TRIGGER share_taken_down_copies AFTER UPDATE OF deleted_at ON presentation.share
    FOR EACH ROW WHEN (NEW.deleted_at IS NOT NULL AND NEW.owner IS NULL)
    EXECUTE FUNCTION presentation.erase_taken_down_copies();

-- Erases the text of a component whose withdrawal is an operator's: its own, that of the slots
-- given its card, and the v1 card's. Each revision of the card becomes a note of fixed words, which
-- every reader of the table accepts. False for any other component.
CREATE FUNCTION presentation.erase_withdrawn_text(withdrawn_component text) RETURNS boolean
LANGUAGE plpgsql VOLATILE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    cards text[];
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM presentation.component_withdrawal
        WHERE component_id = withdrawn_component AND starts_with(cause, 'admin:')
    ) THEN
        RETURN false;
    END IF;
    PERFORM presentation.erase_component_revisions(ARRAY[withdrawn_component]);
    cards := ARRAY(
        SELECT old_id FROM presentation.v2_component_map
        WHERE comp_id = withdrawn_component AND kind = 'component'
    );
    UPDATE presentation.component_revision AS r
    SET stored_intent = '{"type": "note_narration", "text": "Text removed."}',
        resolved_payload = (
            SELECT COALESCE(jsonb_object_agg(kept.key, kept.value), '{}')
            FROM jsonb_each(r.resolved_payload) AS kept
            WHERE kept.key IN ('schema_version', 'catalog_version', 'component_id', 'revision')
        ) || jsonb_build_object(
            'provenance', jsonb_build_object(
                'inputs', '[]'::jsonb, 'execution_ref', NULL, 'refreshed_from', NULL,
                'generated_at', r.resolved_payload #> '{provenance,generated_at}'
            ),
            'component', '{"type": "note_narration", "text": "Text removed.", "authorship": "model"}'::jsonb
        ),
        series_coordinates = NULL,
        frame_rendering = NULL
    WHERE r.component_id = ANY(cards);
    UPDATE presentation.v2_component_revision AS r
    SET editing_state = (r.editing_state - ARRAY['title', 'text'])
        || jsonb_build_object('legacy_payload', card.resolved_payload)
    FROM presentation.component_revision AS card
    WHERE card.component_id = ANY(cards)
      AND r.editing_state ->> 'legacy_component_id' = card.component_id
      AND r.editing_state ->> 'legacy_revision' = card.revision::text
      AND r.component_id IN (
          SELECT slot.comp_id FROM presentation.share_slot AS sl
          JOIN presentation.v2_component_map AS slot
            ON slot.old_id = sl.share_id || ':' || sl.slot AND slot.kind = 'slot'
          WHERE sl.component_id = card.component_id
      );
    RETURN true;
END;
$$;

REVOKE EXECUTE ON FUNCTION presentation.clear_taken_down_share(),
    presentation.erase_component_revisions(text[]), presentation.erase_taken_down_copies(),
    presentation.erase_withdrawn_text(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION presentation.erase_withdrawn_text(text) TO "{{RUNTIME_DB_USER}}";
