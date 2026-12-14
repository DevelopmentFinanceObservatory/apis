-- Run on the isolated v2 service during the weekly traffic replay.
-- Include faults and timeouts in the latency denominator.
CREATE TEMP TABLE lookups AS
SELECT DATE(timestamp) AS day,
  JSON_VALUE(json_payload.instance_id) AS instance,
  JSON_VALUE(json_payload.search.memo_result) AS result,
  LAX_FLOAT64(json_payload.search.memo_lookup_ms) AS ms,
  JSON_VALUE(json_payload.search.memo_write) AS write_result,
  JSON_VALUE(json_payload.search.memo_content) AS content
FROM `dfo_logs._AllLogs`
WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
  AND JSON_VALUE(json_payload.event) = 'request_metrics'
  AND JSON_VALUE(json_payload.search.memo_result) IS NOT NULL;

SELECT day, instance, COUNT(ms) AS attempts, COUNTIF(result = 'backoff') AS backoff_skips,
  COUNTIF(result = 'hit') AS hits, COUNTIF(result = 'miss') AS misses,
  COUNTIF(result = 'fault') AS faults, COUNTIF(write_result = 'fault') AS write_faults,
  COUNT(DISTINCT content) AS contents,
  APPROX_QUANTILES(ms, 100)[SAFE_OFFSET(95)] AS lookup_p95_ms
FROM lookups GROUP BY GROUPING SETS ((day, instance), (day), ())
ORDER BY day, instance;

-- Distinct release pairs measure breadth. Count every swap per instance
-- separately so repeated rollbacks on the same day remain visible.
SELECT DATE(timestamp) AS day,
  COUNT(DISTINCT TO_JSON_STRING(STRUCT(JSON_VALUE(json_payload.from_release_id) AS prior,
    JSON_VALUE(json_payload.to_release_id) AS next_id))) AS distinct_transitions,
  COUNT(DISTINCT JSON_VALUE(json_payload.content_key)) AS destination_contents
FROM `dfo_logs._AllLogs`
WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
  AND JSON_VALUE(json_payload.event) = 'graph_release_swapped'
  AND JSON_VALUE(json_payload.instance_id) IN (SELECT instance FROM lookups)
GROUP BY day ORDER BY day;

SELECT DATE(timestamp) AS day, JSON_VALUE(json_payload.instance_id) AS instance,
  COUNT(*) AS flips
FROM `dfo_logs._AllLogs`
WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
  AND JSON_VALUE(json_payload.event) = 'graph_release_swapped'
  AND JSON_VALUE(json_payload.instance_id) IN (SELECT instance FROM lookups)
GROUP BY day, instance ORDER BY day, instance;
