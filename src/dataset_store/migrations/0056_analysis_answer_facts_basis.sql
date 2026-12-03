-- The facts basis of an analysis answer (`datasets_api.analysis.facts_basis`): how the answer's
-- result read its move facts from its roots' facts, the position of each root among the
-- request's roots, and the result's distinct periods. A request keyed as the answer
-- (`datasets_api.analysis.request_key`), which keys no root's facts, reads the stored body's
-- `summary.move_facts` again under the facts its own roots carry
-- (`datasets_api.analysis.restated_summary`), so a root whose file gains its facts answers the
-- stored body with them and computes nothing. NULL on a body whose summary states no facts and
-- on a row written before this column, whose answer format no request key names any more.
--
-- Adding a nullable column rewrites no row. The ALTER holds its ACCESS EXCLUSIVE lock for an
-- instant, and `lock_timeout` fails it after five seconds so that it does not queue every later
-- read of the table behind it. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.analysis_answer
    ADD COLUMN IF NOT EXISTS facts_basis jsonb;
