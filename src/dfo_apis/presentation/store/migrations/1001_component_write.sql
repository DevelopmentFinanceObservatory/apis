-- The Presentation intent owns the conditional commit. Its lease can be renewed without
-- holding a transaction open during Dataset copies. A batch groups page and item edits.
SET LOCAL lock_timeout = '5s';

CREATE TABLE presentation.component_write (
    intent_key text PRIMARY KEY CHECK (intent_key ~ '^[0-9a-f]{64}$'),
    actor_key text NOT NULL CHECK (actor_key <> ''),
    dedup_key text,
    batch_id uuid NOT NULL,
    ordinal integer NOT NULL CHECK (ordinal >= 0),
    attempt integer NOT NULL CHECK (attempt > 0),
    component_id text NOT NULL CHECK (component_id ~ '^comp_[0-9A-HJKMNP-TV-Z]{26}$'),
    base_seq bigint NOT NULL CHECK (base_seq >= 0),
    request jsonb NOT NULL CHECK (jsonb_typeof(request) = 'object'),
    state text NOT NULL CHECK (
        state IN ('pending', 'committed', 'lost', 'abandoned', 'settled', 'refunded', 'withdrawn')
    ),
    lease_until timestamptz NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    result_revision integer CHECK (result_revision > 0),
    failure text,
    UNIQUE (batch_id, ordinal),
    CHECK (
        (state IN ('committed', 'settled', 'withdrawn')) = (result_revision IS NOT NULL)
    )
);

CREATE UNIQUE INDEX component_write_dedup ON presentation.component_write (actor_key, dedup_key)
    WHERE dedup_key IS NOT NULL;
CREATE INDEX component_write_expired ON presentation.component_write (lease_until, intent_key)
    WHERE state = 'pending';
CREATE INDEX component_write_recover ON presentation.component_write (created_at, intent_key)
    WHERE state IN ('committed', 'lost', 'abandoned');
CREATE INDEX component_write_age ON presentation.component_write (created_at)
    WHERE state IN ('settled', 'refunded', 'withdrawn');

-- A deletion or guest move commits its fence before scanning the subject's rows.
-- A pending writer checks it again in the transaction that would create a component.
CREATE TABLE presentation.component_subject (
    owner_kind text NOT NULL CHECK (owner_kind IN ('user', 'guest', 'first_party')),
    owner text NOT NULL CHECK (owner <> ''),
    state text NOT NULL DEFAULT 'active' CHECK (state IN ('active', 'deleted', 'moved')),
    moved_to text CHECK (moved_to <> ''),
    PRIMARY KEY (owner_kind, owner),
    CHECK ((state = 'moved') = (moved_to IS NOT NULL)),
    CHECK (moved_to IS NULL OR owner_kind = 'guest')
);
