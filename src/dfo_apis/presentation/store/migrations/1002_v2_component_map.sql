-- The authority watermark captures the legacy row observed by the mapper. The v1
-- writer, mapper, and first v2 edit use the same transaction advisory lock on that id.
SET LOCAL lock_timeout = '5s';

CREATE TABLE presentation.v2_component_map (
    old_id text PRIMARY KEY CHECK (old_id <> ''),
    comp_id text NOT NULL REFERENCES presentation.v2_component (id),
    kind text NOT NULL CHECK (kind IN ('component', 'share', 'slot')),
    authority text NOT NULL DEFAULT 'v1' CHECK (authority IN ('v1', 'v2')),
    legacy_revision integer NOT NULL CHECK (legacy_revision > 0),
    legacy_owner text,
    legacy_deleted_at timestamptz
);

CREATE INDEX v2_component_map_component ON presentation.v2_component_map (comp_id, old_id);

CREATE FUNCTION presentation.lock_component_legacy(legacy_id text) RETURNS void
LANGUAGE sql VOLATILE
AS $$
    SELECT pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended(legacy_id, 84912137));
$$;

REVOKE EXECUTE ON FUNCTION presentation.lock_component_legacy(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION presentation.lock_component_legacy(text) TO "{{RUNTIME_DB_USER}}";
