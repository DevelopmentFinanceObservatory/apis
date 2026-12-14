-- When an answer last named the definition. `LiveSpecRegistry.name_definitions` sets it to
-- `now()` each time an answer names the id, so a definition lives 12 months from its last use.
-- Rows no answer has named leave it NULL.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.spec_registry ADD COLUMN IF NOT EXISTS last_named_at timestamptz;
