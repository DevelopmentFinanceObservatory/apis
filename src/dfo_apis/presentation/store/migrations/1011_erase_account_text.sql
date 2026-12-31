-- Erases what a person wrote once their account is deleted: the titles, texts and drawing choices
-- of every revision of their components, those of the guests moved into the account included, the
-- copies of them in intents, and the title and payload of their v1 shares.
--
-- A revision keeps the members below, which say what a mapped component came from. The runtime
-- login has no UPDATE on the table, and this function erases a deleted account alone. It does
-- nothing while one of its components is not withdrawn. It runs as the table's owner.
--
-- `text_erased_at` marks an account that has nothing left to do. A deletion without it, such as one
-- whose v1 share is not taken down yet, is finished by the scheduled `recover`
-- (`accounts.finish_deletions`). A v1 share that names no owner and has no component is not found.
SET LOCAL lock_timeout = '5s';

ALTER TABLE presentation.component_subject
    ADD COLUMN text_erased_at timestamptz,
    ADD CONSTRAINT component_subject_erased CHECK (text_erased_at IS NULL OR state = 'deleted');

CREATE FUNCTION presentation.erase_account_text(account text) RETURNS boolean
LANGUAGE plpgsql VOLATILE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    guests text[];
    owned text[];
    shown boolean;
BEGIN
    PERFORM 1 FROM presentation.component_subject
    WHERE owner_kind = 'user' AND owner = account AND state = 'deleted'
    FOR UPDATE;
    IF NOT FOUND THEN
        RETURN false;
    END IF;
    SELECT array_agg(guest.owner) INTO guests
    FROM presentation.component_subject AS guest
    WHERE guest.owner_kind = 'guest' AND guest.moved_to = account;
    SELECT array_agg(c.id) INTO owned
    FROM presentation.v2_component AS c
    WHERE (c.owner_kind = 'user' AND c.owner = account)
       OR (c.owner_kind = 'guest' AND c.owner = ANY(guests));
    IF EXISTS (
        SELECT 1 FROM presentation.v2_component WHERE id = ANY(owned) AND withdrawn_at IS NULL
    ) THEN
        RETURN false;
    END IF;
    UPDATE presentation.v2_component_revision AS r
    SET editing_state = (
        SELECT COALESCE(jsonb_object_agg(kept.key, kept.value), '{}')
        FROM jsonb_each(r.editing_state) AS kept
        WHERE kept.key IN (
            'kind', 'published', 'legacy_component_id', 'legacy_revision',
            'legacy_share_id', 'legacy_share_revision'
        )
    )
    WHERE r.component_id = ANY(owned);
    -- A refused create has no component, so its intent is found by its owner. The rows stay, since
    -- settling an intent reads the members kept.
    UPDATE presentation.component_write AS w
    SET request = jsonb_set(
        w.request, '{editing_state}',
        (
            SELECT COALESCE(jsonb_object_agg(kept.key, kept.value), '{}')
            FROM jsonb_each(w.request -> 'editing_state') AS kept
            WHERE kept.key IN ('kind', 'published')
        )
    )
    WHERE jsonb_typeof(w.request -> 'editing_state') = 'object'
      AND (w.component_id = ANY(owned)
        OR (w.request #>> '{owner,kind}' = 'user' AND w.request #>> '{owner,subject}' = account)
        OR (w.request #>> '{owner,kind}' = 'guest'
            AND w.request #>> '{owner,subject}' = ANY(guests)));
    -- Read before the update, which a share taken down between the two would otherwise miss.
    shown := EXISTS (
        SELECT 1 FROM presentation.share WHERE owner = account AND deleted_at IS NULL
    );
    UPDATE presentation.share AS s
    SET title = NULL, payload = NULL
    WHERE s.deleted_at IS NOT NULL
      AND (s.owner = account OR s.id IN (
            SELECT m.old_id FROM presentation.v2_component_map AS m
            WHERE m.comp_id = ANY(owned) AND m.kind = 'share'
      ));
    IF shown THEN
        RETURN false;
    END IF;
    UPDATE presentation.component_subject SET text_erased_at = now()
    WHERE owner_kind = 'user' AND owner = account;
    RETURN true;
END;
$$;

REVOKE EXECUTE ON FUNCTION presentation.erase_account_text(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION presentation.erase_account_text(text) TO "{{RUNTIME_DB_USER}}";
