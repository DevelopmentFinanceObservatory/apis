-- Live discovery is independent of file retention and of the v1 share slots.
-- The numeric cursor lets a component pass resume with the existing job lease.
SET LOCAL lock_timeout = '5s';

CREATE TABLE datasets.component_live_subscription (
    pass_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    component_id text NOT NULL UNIQUE REFERENCES datasets.component_hold (component_id),
    dataset_id text NOT NULL,
    drawn_on text,
    checked_on text
);

CREATE INDEX component_live_subscription_dataset
    ON datasets.component_live_subscription (dataset_id, pass_id);

ALTER TABLE datasets.component_settlement
    ADD COLUMN live_dataset_id text,
    ADD COLUMN live_drawn_on text,
    ADD COLUMN live_checked_on text;

ALTER TABLE datasets.operation ADD CONSTRAINT operation_kind_1021_check CHECK (
    kind IN ('build', 'xlsx', 'bundle', 'pass', 'component_pass')
) NOT VALID;
ALTER TABLE datasets.operation ADD CONSTRAINT operation_pass_cursor_1021 CHECK (
    pass_cursor IS NULL OR kind IN ('pass', 'component_pass')
) NOT VALID;
ALTER TABLE datasets.operation VALIDATE CONSTRAINT operation_kind_1021_check;
ALTER TABLE datasets.operation VALIDATE CONSTRAINT operation_pass_cursor_1021;
ALTER TABLE datasets.operation DROP CONSTRAINT operation_kind_check;
ALTER TABLE datasets.operation DROP CONSTRAINT operation_pass_cursor;
