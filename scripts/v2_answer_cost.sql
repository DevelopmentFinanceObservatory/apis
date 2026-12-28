-- Speed, model calls and cost of each /v2 answer, by day over the last 7 days.
-- Run in the project's linked Log Analytics dataset, one environment at a time.
-- A line whose client left early holds the cost up to that moment.
WITH answers AS (
  SELECT DATE(timestamp) AS day, json_payload AS p,
    LAX_INT64(json_payload.status) AS status,
    LAX_INT64(json_payload.model_calls) AS calls,
    LAX_INT64(json_payload.uncounted_calls) AS uncounted,
    LAX_INT64(json_payload.model_cost_micros) / 1e6 AS usd
  FROM `dfo_logs._AllLogs`
  WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
    AND JSON_VALUE(json_payload.event) = 'v2_request'
    AND JSON_VALUE(json_payload.route) = '/v2/search/resolve'
    AND json_payload.model_calls IS NOT NULL
)
SELECT day,
  COUNT(*) AS answers,
  COUNTIF(status >= 400) AS failed,
  COUNTIF(uncounted > 0) AS with_uncounted_calls,
  AVG(IF(STARTS_WITH(JSON_VALUE(p.cache), 'hit'), 1, 0)) AS cache_hit_share,
  APPROX_QUANTILES(LAX_FLOAT64(p.first_part_ms), 100 IGNORE NULLS)[SAFE_OFFSET(50)] AS first_part_p50_ms,
  APPROX_QUANTILES(LAX_FLOAT64(p.duration_ms), 100)[SAFE_OFFSET(50)] AS complete_p50_ms,
  APPROX_QUANTILES(LAX_FLOAT64(p.duration_ms), 100)[SAFE_OFFSET(90)] AS complete_p90_ms,
  APPROX_QUANTILES(LAX_FLOAT64(p.duration_ms), 100)[SAFE_OFFSET(99)] AS complete_p99_ms,
  APPROX_QUANTILES(IF(LAX_BOOL(p.cpu_shared), NULL, LAX_FLOAT64(p.process_cpu_ms)), 100 IGNORE NULLS)[SAFE_OFFSET(50)] AS unshared_cpu_p50_ms,
  AVG(calls) AS calls_per_answer,
  SUM(LAX_INT64(p.input_tokens)) AS input_tokens,
  SUM(LAX_INT64(p.output_tokens)) AS output_tokens,
  AVG(usd) AS usd_per_answer,
  SUM(usd) AS usd
FROM answers
GROUP BY GROUPING SETS ((day), ())
ORDER BY day;
