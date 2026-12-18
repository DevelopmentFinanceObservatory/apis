-- Daily counts and model spend of `/v2`, one row per window. `dfo_apis.v2.limits.ledger`
-- reads and writes it.
--
-- A caller's row counts one metered class (`answer`, `build`, `write`, `read-heavy`, `file`,
-- `component`) for one UTC day under the caller key: `count` is what the day has used, and
-- `count_limit` the limit the last write held it to, which the `X-RateLimit-*` headers of a
-- refusal report. A spend row (class `spend`) holds a tier's model spend in micro-USD under
-- the key `tier:anonymous` or `tier:other`, for one UTC day (`hour` NULL) or, for the
-- anonymous tier, one clock hour of that day (`hour` 0 to 23). `spend_limit_micros` is the
-- ceiling the last reservation was held to.
--
-- A write adds to a row only while its total stays within the row's limit, so the limit is
-- carried on the row and compared in the same statement. The runtime and worker roles inherit
-- access from 0001 and 0012. The migration only creates a table, so an image without it runs
-- against the migrated schema.
SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.daily_count (
    caller_key text NOT NULL CHECK (caller_key <> ''),
    class text NOT NULL
        CHECK (class IN ('answer', 'build', 'write', 'read-heavy', 'file', 'component', 'spend')),
    day date NOT NULL,
    hour smallint CHECK (hour BETWEEN 0 AND 23),
    count bigint NOT NULL DEFAULT 0 CHECK (count >= 0),
    count_limit bigint CHECK (count_limit >= 0),
    spend_micros bigint NOT NULL DEFAULT 0 CHECK (spend_micros >= 0),
    spend_limit_micros bigint CHECK (spend_limit_micros >= 0),
    CHECK (hour IS NULL OR class = 'spend'),
    CONSTRAINT daily_count_window UNIQUE NULLS NOT DISTINCT (caller_key, class, day, hour)
);
