-- The daily calls an account makes with its API keys, and those of one key that has a daily cap.
--
-- `call` counts each metered `/v2` request made with an API key, beside the count of the request's
-- own class. The account's row is under its subject, and a key's own under `key:` and its id.
--
-- An image without the migration writes and reads no row of the class.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.daily_count ADD CONSTRAINT daily_count_class_1041_check CHECK (
    class IN ('answer', 'build', 'write', 'read-heavy', 'file', 'component', 'component-tokenless', 'cite', 'spend', 'call')
) NOT VALID;
ALTER TABLE datasets.daily_count VALIDATE CONSTRAINT daily_count_class_1041_check;
ALTER TABLE datasets.daily_count DROP CONSTRAINT daily_count_class_1020_check;
