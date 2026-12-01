-- The index a derived frame's move facts are read through.
--
-- `analysis_answer_by_pair` serves `LiveRecipeStore.read_answer_facts`, which reads the newest
-- answer naming one frame pair for the move facts `GET /api/datasets/derived/{ops_id}/{ocv}`
-- states: the scan starts at the pair's newest row and stops at the first.
--
-- CREATE INDEX takes SHARE on `analysis_answer`, which waits for writers and blocks inserts
-- while the index builds; `lock_timeout` fails it after five seconds rather than queueing
-- every later write behind it. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

CREATE INDEX IF NOT EXISTS analysis_answer_by_pair
    ON datasets.analysis_answer (subject_id, content_version, recorded_at DESC);
