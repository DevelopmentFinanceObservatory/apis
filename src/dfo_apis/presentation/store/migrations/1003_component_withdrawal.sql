-- Outbox for release after committing a withdrawal in Presentation. The withdrawal
-- is durable and only the delivery marker may change once the row exists.
SET LOCAL lock_timeout = '5s';

CREATE TABLE presentation.component_withdrawal (
    component_id text PRIMARY KEY REFERENCES presentation.v2_component (id),
    state_seq bigint NOT NULL CHECK (state_seq > 0),
    cause text NOT NULL CHECK (cause <> ''),
    withdrawn_by text NOT NULL CHECK (withdrawn_by <> ''),
    purge_tags text[] NOT NULL,
    withdrawn_at timestamptz NOT NULL DEFAULT now(),
    released_at timestamptz,
    CHECK (cardinality(purge_tags) > 0),
    CHECK (released_at IS NULL OR released_at >= withdrawn_at)
);

CREATE INDEX component_withdrawal_unreleased ON presentation.component_withdrawal (withdrawn_at, component_id)
    WHERE released_at IS NULL;

REVOKE UPDATE, DELETE ON presentation.component_withdrawal FROM "{{RUNTIME_DB_USER}}";
GRANT UPDATE (released_at) ON presentation.component_withdrawal TO "{{RUNTIME_DB_USER}}";
