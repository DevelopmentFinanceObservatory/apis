-- Run on the isolated v2 service during the weekly traffic replay.
-- Supply TIMESTAMP parameters window_start and window_end and STRING revision.
-- Compare one revision and one half-open sample window per invocation.
ASSERT @window_start < @window_end AS 'Empty measurement window';
CREATE TEMP TABLE events AS
SELECT timestamp, json_payload
FROM `v2-fin-observatory.dfo_logs._AllLogs`
WHERE timestamp >= @window_start AND timestamp < @window_end
  AND resource.type = 'cloud_run_revision'
  AND JSON_VALUE(resource.labels.service_name) = 'dfo-v2-apis'
  AND JSON_VALUE(resource.labels.revision_name) = @revision;

-- A stream can fail after sending HTTP 200. Keep both latency populations.
-- `route` is null on the lines of `/v2` requests, so the sample is the lines that carry
-- `search.answered`. A question carries none, and is not counted, when its caller left before
-- the result, or when it was refused before Search or for capacity.
CREATE TEMP TABLE requests AS
SELECT DATE(timestamp) AS day,
  JSON_VALUE(json_payload.instance_id) AS instance,
  LAX_FLOAT64(json_payload.wall_ms) AS wall_ms,
  (COALESCE(LAX_INT64(json_payload.status), 500) >= 400
   OR LAX_BOOL(json_payload.search.answered) IS NOT TRUE
   OR JSON_VALUE(json_payload.search.problem_code) IS NOT NULL
   OR LAX_BOOL(json_payload.search.timed_out) IS TRUE) AS failed,
  LAX_INT64(json_payload.search.model_usage.input_tokens) AS input_tokens,
  LAX_INT64(json_payload.search.model_usage.output_tokens) AS output_tokens,
  LAX_INT64(json_payload.search.model_usage.jev_input_tokens) AS jev_input_tokens,
  LAX_INT64(json_payload.search.model_usage.jev_output_tokens) AS jev_output_tokens,
  LAX_INT64(json_payload.search.model_usage.decision_input_tokens) AS decision_input_tokens,
  LAX_INT64(json_payload.search.model_usage.decision_output_tokens) AS decision_output_tokens,
  LAX_INT64(json_payload.search.model_usage.uncounted_calls) AS uncounted_calls
FROM events
WHERE JSON_VALUE(json_payload.event) = 'request_metrics'
  AND JSON_VALUE(json_payload.search.answered) IS NOT NULL;

ASSERT EXISTS (SELECT 1 FROM requests) AS 'No Search requests in the sample';
SELECT day, instance, COUNT(*) AS resolves, COUNTIF(failed) AS errors,
  APPROX_QUANTILES(IF(failed, NULL, wall_ms), 100 IGNORE NULLS)[SAFE_OFFSET(95)] AS wall_p95_ms,
  APPROX_QUANTILES(wall_ms, 100)[SAFE_OFFSET(95)] AS all_requests_wall_p95_ms,
  COUNTIF(input_tokens IS NULL) AS missing_input_token_counts,
  SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
  SUM(jev_input_tokens) AS jev_input_tokens,
  SUM(jev_output_tokens) AS jev_output_tokens,
  SUM(decision_input_tokens) AS decision_input_tokens,
  SUM(decision_output_tokens) AS decision_output_tokens,
  SUM(uncounted_calls) AS uncounted_calls
FROM requests GROUP BY GROUPING SETS ((day, instance), (day), ())
ORDER BY day, instance;

-- Distinct release pairs measure breadth. Count every swap per instance
-- separately so repeated rollbacks on the same day remain visible.
SELECT DATE(timestamp) AS day,
  COUNT(DISTINCT TO_JSON_STRING(STRUCT(JSON_VALUE(json_payload.from_release_id) AS prior,
    JSON_VALUE(json_payload.to_release_id) AS next_id))) AS distinct_transitions,
  COUNT(DISTINCT JSON_VALUE(json_payload.content_key)) AS destination_contents
FROM events
WHERE JSON_VALUE(json_payload.event) = 'graph_release_swapped'
  AND JSON_VALUE(json_payload.instance_id) IN (SELECT instance FROM requests)
GROUP BY day ORDER BY day;

SELECT DATE(timestamp) AS day, JSON_VALUE(json_payload.instance_id) AS instance,
  COUNT(*) AS flips
FROM events
WHERE JSON_VALUE(json_payload.event) = 'graph_release_swapped'
  AND JSON_VALUE(json_payload.instance_id) IN (SELECT instance FROM requests)
GROUP BY day, instance ORDER BY day, instance;
