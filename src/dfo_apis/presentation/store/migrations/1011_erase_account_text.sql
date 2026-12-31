-- Erases what a person wrote once their account is deleted: the titles, texts and drawing choices
-- of every revision of their components, those of the guests moved into the account included, the
-- copies of them in closed intents, and the title and payload of their v1 shares.
--
-- A revision keeps the members below, which say what a mapped component came from. The runtime
-- login has no UPDATE on the table, and this function erases a deleted account alone. It does
-- nothing while one of its components is not withdrawn. It runs as the table's owner.
--
-- `text_erased_at` marks an account that has nothing left to do. A deletion without it is finished
-- by the scheduled `recover` (`accounts.finish_deletions`).
SET LOCAL lock_timeout = '5s';

ALTER TABLE presentation.component_subject
    ADD COLUMN text_erased_at timestamptz,
    ADD CONSTRAINT component_subject_erased CHECK (text_erased_at IS NULL OR state = 'deleted');

CREATE FUNCTION presentation.erase_account_text(account text) RETURNS boolean
LANGUAGE plpgsql VOLATILE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    owned text[];
BEGIN
    PERFORM 1 FROM presentation.component_subject
    WHERE owner_kind = 'user' AND owner = account AND state = 'deleted'
    FOR UPDATE;
    IF NOT FOUND THEN
        RETURN false;
    END IF;
    SELECT array_agg(c.id) INTO owned
    FROM presentation.v2_component AS c
    WHERE (c.owner_kind = 'user' AND c.owner = account)
       OR (c.owner_kind = 'guest' AND c.owner IN (
            SELECT guest.owner FROM presentation.component_subject AS guest
            WHERE guest.owner_kind = 'guest' AND guest.moved_to = account
       ));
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
    -- The rows stay, since a writer the deletion cut off reads the outcome of its own.
    UPDATE presentation.component_write
    SET request = jsonb_set(
        request, '{editing_state}',
        jsonb_build_object('kind', request -> 'editing_state' -> 'kind')
    )
    WHERE component_id = ANY(owned) AND state IN ('settled', 'refunded', 'withdrawn')
      AND jsonb_typeof(request -> 'editing_state') = 'object';
    UPDATE presentation.share AS s
    SET title = NULL, payload = NULL
    WHERE s.deleted_at IS NOT NULL
      AND (s.owner = account OR s.id IN (
            SELECT m.old_id FROM presentation.v2_component_map AS m
            WHERE m.comp_id = ANY(owned) AND m.kind = 'share'
      ));
    UPDATE presentation.component_subject SET text_erased_at = now()
    WHERE owner_kind = 'user' AND owner = account;
    RETURN true;
END;
$$;

REVOKE EXECUTE ON FUNCTION presentation.erase_account_text(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION presentation.erase_account_text(text) TO "{{RUNTIME_DB_USER}}";
