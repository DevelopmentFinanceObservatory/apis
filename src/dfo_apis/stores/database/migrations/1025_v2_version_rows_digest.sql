-- The index `admin takedown` finds the v2 versions with equal rows through
-- (`same_data.find_same_data`): the versions of any dataset whose facts have one of a list of
-- `rows_sha256` digests.
--
-- CREATE INDEX takes SHARE on `v2_version`, which waits for writers and blocks writes, not
-- reads, while the index builds. `lock_timeout` fails it after five seconds of waiting, and
-- `statement_timeout` after ten seconds in all, so a write waits ten seconds at most. Both end
-- with this file's transaction. A build that fails leaves nothing behind, and the next
-- deploy runs this file again.

SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

CREATE INDEX IF NOT EXISTS v2_version_rows_sha256
    ON datasets.v2_version ((facts ->> 'rows_sha256'));
