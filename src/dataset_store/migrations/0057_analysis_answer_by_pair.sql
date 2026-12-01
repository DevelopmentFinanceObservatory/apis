-- What a derived frame's move facts are read by: the answer format and execution identity each
-- analysis answer was computed under, and the index over them.
--
-- `answer_format` and `execution_identity` are the two members of the request key
-- (`datasets_api.analysis.request_key`) that say which build computed an answer:
-- `analysis.ANSWER_FORMAT` and the engine's execution identity as its canonical string.
-- `LiveRecipeStore.write_answer` writes both, and `LiveRecipeStore.read_answer_facts` reads
-- only rows that hold the serving build's, the rows a request key of that build reaches, so
-- `GET /api/datasets/derived/{ops_id}/{ocv}` states no facts an older format or engine stated.
-- Both are NULL on a row written before them, which that read skips until a stored hit stamps
-- them (`LiveRecipeStore.stamp_answer_build`, called by `analysis.stored_answer`): the hit's
-- request key folds both, so the row was computed under the serving build's. The stored body
-- holds neither the answer format nor the canonical identity string, so this migration cannot
-- fill them itself.
--
-- `analysis_answer_by_pair` serves that read: the newest row of one pair under one format and
-- identity, `request_key` breaking a tie on `recorded_at`, so the scan starts at that row and
-- stops there.
--
-- Adding a nullable column rewrites no row. Each statement takes a lock on `analysis_answer`:
-- ACCESS EXCLUSIVE for the ALTER, held for an instant, and SHARE for CREATE INDEX, which blocks
-- answer writes until the index is built. `lock_timeout` bounds how long a statement waits to
-- take its lock: after five seconds queued behind an open transaction on the table the
-- migration fails, so the writes queued behind it wait no longer than that. It does not bound
-- how long the index build holds SHARE once taken. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.analysis_answer
    ADD COLUMN IF NOT EXISTS answer_format text,
    ADD COLUMN IF NOT EXISTS execution_identity text;

CREATE INDEX IF NOT EXISTS analysis_answer_by_pair
    ON datasets.analysis_answer (
        subject_id,
        content_version,
        answer_format,
        execution_identity,
        recorded_at DESC,
        request_key DESC
    );
