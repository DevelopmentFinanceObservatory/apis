-- Components and their immutable editing revisions. Current drawing state and its
-- watermark are distinct from the revision so a live switch can preserve the edit.
SET LOCAL lock_timeout = '5s';

CREATE TABLE presentation.v2_component (
    id text PRIMARY KEY CHECK (id ~ '^comp_[0-9A-HJKMNP-TV-Z]{26}$'),
    kind text NOT NULL CHECK (kind <> ''),
    owner_kind text CHECK (owner_kind IN ('user', 'guest', 'first_party')),
    owner text CHECK (owner <> ''),
    address_key text CHECK (address_key <> ''),
    published boolean NOT NULL,
    listed boolean NOT NULL DEFAULT false,
    current_revision integer NOT NULL CHECK (current_revision > 0),
    state_seq bigint NOT NULL CHECK (state_seq >= current_revision),
    source_dataset text,
    source_version text,
    drawn_on text,
    drawn_since timestamptz,
    fallback jsonb CHECK (jsonb_typeof(fallback) = 'object'),
    history jsonb NOT NULL DEFAULT '[]' CHECK (
        jsonb_typeof(history) = 'array' AND jsonb_array_length(history) <= 50
    ),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    withdrawn_at timestamptz,
    CHECK ((owner_kind IS NULL) = (owner IS NULL)),
    CHECK (owner IS NULL OR address_key IS NULL),
    CHECK (NOT listed OR published),
    CHECK (source_version IS NULL OR source_dataset IS NOT NULL),
    CHECK ((drawn_on IS NULL) = (drawn_since IS NULL)),
    CHECK (fallback IS NULL OR drawn_on IS NOT NULL)
);

CREATE INDEX v2_component_owner ON presentation.v2_component (owner_kind, owner, id)
    WHERE owner IS NOT NULL AND withdrawn_at IS NULL;
CREATE INDEX v2_component_listed ON presentation.v2_component (created_at DESC, id)
    WHERE published AND listed AND withdrawn_at IS NULL;
CREATE INDEX v2_component_live ON presentation.v2_component (source_dataset, id)
    WHERE source_dataset IS NOT NULL AND source_version IS NULL AND withdrawn_at IS NULL;

CREATE TABLE presentation.v2_component_revision (
    component_id text NOT NULL REFERENCES presentation.v2_component (id),
    revision integer NOT NULL CHECK (revision > 0),
    editing_state jsonb NOT NULL CHECK (jsonb_typeof(editing_state) = 'object'),
    drawn_version text,
    created_at timestamptz NOT NULL DEFAULT now(),
    intent_key text UNIQUE,
    PRIMARY KEY (component_id, revision)
);

ALTER TABLE presentation.v2_component ADD CONSTRAINT v2_component_current_revision
    FOREIGN KEY (id, current_revision)
    REFERENCES presentation.v2_component_revision (component_id, revision)
    DEFERRABLE INITIALLY DEFERRED;

-- Item ids remain stable. A snapshot additionally freezes the item's editing
-- revision and the exact frame that was saved, including a legacy frame id.
CREATE TABLE presentation.v2_page_item (
    page_id text NOT NULL,
    page_revision integer NOT NULL,
    position smallint NOT NULL CHECK (position BETWEEN 1 AND 24),
    item_id text NOT NULL REFERENCES presentation.v2_component (id),
    item_revision integer,
    frame_spec_id text,
    frame_content_version text,
    PRIMARY KEY (page_id, page_revision, position),
    FOREIGN KEY (page_id, page_revision)
        REFERENCES presentation.v2_component_revision (component_id, revision),
    FOREIGN KEY (item_id, item_revision)
        REFERENCES presentation.v2_component_revision (component_id, revision),
    CHECK ((frame_spec_id IS NULL) = (frame_content_version IS NULL)),
    CHECK (frame_spec_id IS NULL OR item_revision IS NOT NULL),
    CHECK (page_id <> item_id)
);

CREATE INDEX v2_page_item_reverse ON presentation.v2_page_item (item_id, page_id, page_revision);

CREATE TABLE presentation.v2_component_version (
    version_id text NOT NULL,
    comp_id text NOT NULL,
    revision integer NOT NULL,
    role text NOT NULL CHECK (role IN ('source', 'drawn_on', 'snapshot')),
    PRIMARY KEY (version_id, comp_id, revision, role),
    FOREIGN KEY (comp_id, revision)
        REFERENCES presentation.v2_component_revision (component_id, revision)
);

CREATE INDEX v2_component_version_revision ON presentation.v2_component_version (comp_id, revision);

REVOKE UPDATE, DELETE ON presentation.v2_component_revision, presentation.v2_page_item
    FROM "{{RUNTIME_DB_USER}}";
