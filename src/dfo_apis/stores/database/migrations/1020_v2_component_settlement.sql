-- Presentation intents reserve counts and provisional holds here before committing a revision.
-- The component row serializes reservations and releases and retains the newest settled draw.
-- A refund can create a tombstone before the writer starts its reservation.
SET LOCAL lock_timeout = '5s';

CREATE TABLE datasets.component_hold (
    component_id text PRIMARY KEY CHECK (component_id <> ''),
    drawn_seq bigint NOT NULL DEFAULT 0 CHECK (drawn_seq >= 0),
    drawn text[] NOT NULL DEFAULT '{}',
    withdrawn_at timestamptz,
    CHECK (withdrawn_at IS NULL OR cardinality(drawn) = 0)
);

CREATE TABLE datasets.component_settlement (
    intent_key text PRIMARY KEY CHECK (intent_key <> ''),
    component_id text NOT NULL REFERENCES datasets.component_hold (component_id),
    state text NOT NULL CHECK (state IN ('reserved', 'settled', 'refunded', 'withdrawn')),
    state_seq bigint CHECK (state_seq > 0),
    versions text[] NOT NULL DEFAULT '{}',
    kept_versions text[] NOT NULL DEFAULT '{}',
    cited_versions text[] NOT NULL DEFAULT '{}',
    withdraw boolean NOT NULL DEFAULT false,
    day date,
    counts jsonb NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(counts) = 'object'),
    withdrawn_version text REFERENCES datasets.withdrawal (version_id),
    CHECK (state = 'refunded' OR (state_seq IS NOT NULL AND day IS NOT NULL)),
    CHECK ((state = 'withdrawn') = (withdrawn_version IS NOT NULL)),
    CHECK (kept_versions <@ versions AND cited_versions <@ kept_versions),
    CHECK (NOT withdraw OR (cardinality(versions) = 0 AND counts = '{}'))
);

CREATE INDEX component_settlement_component ON datasets.component_settlement (component_id);
CREATE INDEX component_settlement_counts ON datasets.component_settlement USING gin (counts);

CREATE TABLE datasets.permanent_bytes (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    total bigint NOT NULL CHECK (total >= 0)
);

INSERT INTO datasets.permanent_bytes (total) VALUES (0);

ALTER TABLE datasets.hold ADD CONSTRAINT hold_holder_kind_1020_check CHECK (
    holder_kind IN ('component', 'component_attempt', 'page', 'share', 'version', 'pin')
) NOT VALID;
ALTER TABLE datasets.hold VALIDATE CONSTRAINT hold_holder_kind_1020_check;
ALTER TABLE datasets.hold DROP CONSTRAINT hold_holder_kind_check;

ALTER TABLE datasets.daily_count ADD CONSTRAINT daily_count_class_1020_check CHECK (
    class IN ('answer', 'build', 'write', 'read-heavy', 'file', 'component', 'component-tokenless', 'cite', 'spend')
) NOT VALID;
ALTER TABLE datasets.daily_count VALIDATE CONSTRAINT daily_count_class_1020_check;
ALTER TABLE datasets.daily_count DROP CONSTRAINT daily_count_class_check;
