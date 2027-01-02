-- Run in the project's linked Log Analytics dataset. Keep dev and production separate.
-- `request_metrics` lines of `/v2` have no `route`, so the daily table of routes reads the
-- `v2_request` lines.
CREATE TEMP TABLE requests AS
SELECT timestamp, DATE(timestamp) AS day, json_payload AS p,
  JSON_VALUE(json_payload.instance_id) AS instance,
  JSON_VALUE(json_payload.search.query_hmac) AS wording
FROM `dfo_logs._AllLogs`
WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
  AND JSON_VALUE(json_payload.event) = 'request_metrics';

-- Daily tails of each endpoint. The percentiles leave out the reads that a deadline cut or that
-- were sent twice (SDMX alone sends a read twice).
SELECT day, JSON_VALUE(r.endpoint) AS endpoint, COUNT(*) AS reads,
  COUNTIF(NOT LAX_BOOL(r.hedged) AND NOT LAX_BOOL(r.cut)) AS timed_reads,
  APPROX_QUANTILES(IF(NOT LAX_BOOL(r.hedged) AND NOT LAX_BOOL(r.cut),
    LAX_FLOAT64(r.latency_ms), NULL), 100)[SAFE_OFFSET(50)] AS p50_ms,
  APPROX_QUANTILES(IF(NOT LAX_BOOL(r.hedged) AND NOT LAX_BOOL(r.cut),
    LAX_FLOAT64(r.latency_ms), NULL), 100)[SAFE_OFFSET(90)] AS p90_ms,
  COUNTIF(LAX_FLOAT64(r.latency_ms) > 2000) AS over_2s,
  COUNTIF(LAX_FLOAT64(r.latency_ms) > 25000) AS over_25s,
  COUNTIF(LAX_BOOL(r.cut)) AS cuts,
  SAFE_DIVIDE(COUNTIF(LAX_BOOL(r.hedged)), COUNT(*)) AS hedge_share
FROM requests, UNNEST(JSON_QUERY_ARRAY(p.upstream_reads)) AS r
GROUP BY day, endpoint ORDER BY day, endpoint;

SELECT DATE(timestamp) AS day, JSON_VALUE(json_payload.route) AS route, COUNT(*) AS requests,
  AVG(CAST(LAX_INT64(json_payload.instance_age_s) < 60 AS INT64)) AS young_share,
  COUNTIF(LAX_INT64(json_payload.status) >= 500) AS server_errors,
  COUNTIF(JSON_VALUE(json_payload.cause) = 'schema_building') AS cold_failures,
  APPROX_QUANTILES(LAX_INT64(json_payload.first_byte_ms), 100)[SAFE_OFFSET(95)] AS first_byte_p95_ms,
  APPROX_QUANTILES(LAX_INT64(json_payload.duration_ms), 100)[SAFE_OFFSET(95)] AS complete_p95_ms
FROM `dfo_logs._AllLogs`
WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
  AND JSON_VALUE(json_payload.event) = 'v2_request'
GROUP BY day, route ORDER BY day, route;

SELECT day,
  AVG(CAST(LAX_BOOL(p.search.degraded) AS INT64)) AS degraded_share,
  AVG(CAST(STARTS_WITH(JSON_VALUE(p.search.cache_result), 'hit') AS INT64)) AS cache_hit_share,
  SUM(LAX_INT64(p.omitted_reads)) AS omitted_reads
FROM requests GROUP BY day ORDER BY day;

-- Upper bound by repeated wording. Different options or another graph release may prevent reuse.
WITH repeats AS (
  SELECT day, instance, LAG(instance) OVER (
    PARTITION BY wording ORDER BY timestamp
  ) AS prior_instance,
  (SELECT COUNTIF(JSON_VALUE(r.endpoint) = 'model')
    FROM UNNEST(JSON_QUERY_ARRAY(p.upstream_reads)) AS r) AS calls
  FROM requests
  WHERE wording IS NOT NULL AND LAX_INT64(p.status) = 200
    AND LAX_INT64(p.last_byte_ms) IS NOT NULL
    AND LAX_BOOL(p.search.answered)
    AND JSON_VALUE(p.search.problem_code) IS NULL
    AND NOT LAX_BOOL(p.search.degraded)
    AND NOT LAX_BOOL(p.search.timed_out)
)
SELECT day, COUNT(*) AS questions, COUNTIF(instance != prior_instance) AS cross_instance_repeats,
  SUM(IF(instance != prior_instance, calls, 0)) AS potential_model_calls_saved
FROM repeats GROUP BY day ORDER BY day;
