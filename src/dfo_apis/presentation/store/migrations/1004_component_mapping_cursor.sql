-- Only scheduled mapping claims this cursor. Manual scans keep their explicit start.
SET LOCAL lock_timeout = '5s';

CREATE TABLE presentation.component_mapping_cursor (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    resume_after text NOT NULL DEFAULT '',
    lease_id uuid,
    lease_until timestamptz,
    CHECK ((lease_id IS NULL) = (lease_until IS NULL))
);

INSERT INTO presentation.component_mapping_cursor DEFAULT VALUES;
