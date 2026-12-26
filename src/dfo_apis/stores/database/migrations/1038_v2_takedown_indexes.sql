-- The indexes a takedown finds what holds the same figures through, while it holds the lock every
-- publication waits for.
--
-- `version_record_frame_sha256` finds the v1 versions with the rows of a digest
-- (`takedown_closure.standing_versions`, `same_data.find_same_data`, `withdrawals.withdrawal_of_rows`).
-- `v2_version_inputs` finds the v2 versions made from a version (`v2_versions.derived_from`). It is
-- on the ids that `inputs` names, so a query uses it only through the same expression.
--
-- CREATE INDEX takes SHARE on its table, which waits for writers and blocks writes, not reads,
-- until this file's transaction ends. `lock_timeout` fails a statement after five seconds of
-- waiting, and `statement_timeout` after ten seconds in all, so a write waits twenty seconds at
-- most. A build that fails leaves nothing behind, and the next deploy runs this file again.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

CREATE INDEX IF NOT EXISTS version_record_frame_sha256
    ON datasets.version_record (frame_sha256);

CREATE INDEX IF NOT EXISTS v2_version_inputs
    ON datasets.v2_version USING gin (jsonb_path_query_array(inputs, '$.*'));
