-- Run in the project's linked Log Analytics dataset. Keep dev and production separate.
CREATE TEMP TABLE requests AS
SELECT timestamp, DATE(timestamp) AS day, json_payload AS p,
  JSON_VALUE(json_payload.instance_id) AS instance,
  JSON_VALUE(json_payload.search.query_hmac) AS wording,
  JSON_VALUE(json_payload.search.release_id) AS release_id,
  JSON_VALUE(json_payload.route) AS route
FROM `dfo_logs._AllLogs`
WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
  AND JSON_VALUE(json_payload.event) = 'request_metrics';

-- Daily tails. Size hedges from eligible interactive graph reads, even before rollout.
SELECT day, JSON_VALUE(r.endpoint) AS endpoint, COUNT(*) AS reads,
  COUNTIF(LAX_BOOL(r.hedge_eligible)) AS eligible_reads,
  COUNTIF(LAX_BOOL(r.hedge_eligible) AND NOT LAX_BOOL(r.hedged) AND NOT LAX_BOOL(r.cut)) AS p90_samples,
  APPROX_QUANTILES(IF(LAX_BOOL(r.hedge_eligible) AND NOT LAX_BOOL(r.hedged) AND NOT LAX_BOOL(r.cut),
    LAX_FLOAT64(r.latency_ms), NULL), 100)[SAFE_OFFSET(90)] AS p90_ms,
  COUNTIF(LAX_FLOAT64(r.latency_ms) > 2000) AS over_2s,
  COUNTIF(LAX_FLOAT64(r.latency_ms) > 25000) AS over_25s,
  COUNTIF(LAX_BOOL(r.cut)) AS cuts,
  COUNTIF(LAX_BOOL(r.hedge_eligible) AND LAX_FLOAT64(r.latency_ms) > 2000) AS eligible_over_2s,
  COUNTIF(LAX_BOOL(r.hedge_eligible) AND LAX_FLOAT64(r.latency_ms) > 25000) AS eligible_over_25s,
  COUNTIF(LAX_BOOL(r.hedge_eligible) AND LAX_BOOL(r.cut)) AS eligible_cuts,
  SAFE_DIVIDE(COUNTIF(LAX_BOOL(r.hedge_eligible) AND LAX_BOOL(r.hedged)),
    COUNTIF(LAX_BOOL(r.hedge_eligible))) AS hedge_share
FROM requests, UNNEST(JSON_QUERY_ARRAY(p.upstream_reads)) AS r
GROUP BY day, endpoint ORDER BY day, endpoint;

SELECT day, route, COUNT(*) AS requests,
  AVG(CAST(LAX_INT64(p.instance_age_ms) < 60000 AS INT64)) AS young_share,
  COUNTIF(LAX_INT64(p.status) = 503 AND JSON_VALUE(p.search.cause_code) = 'schema_building') AS cold_failures,
  AVG(CAST(LAX_BOOL(p.search.degraded) AS INT64)) AS degraded_share,
  AVG(CAST(STARTS_WITH(JSON_VALUE(p.search.cache_result), 'hit') AS INT64)) AS cache_hit_share,
  SUM(LAX_INT64(p.omitted_reads)) AS omitted_reads,
  APPROX_QUANTILES(LAX_INT64(p.search.accepted_ms), 100)[SAFE_OFFSET(95)] AS accepted_p95_ms,
  APPROX_QUANTILES(LAX_INT64(p.search.interpretation_ms), 100)[SAFE_OFFSET(95)] AS interpretation_p95_ms,
  APPROX_QUANTILES(LAX_INT64(p.search.response_ms), 100)[SAFE_OFFSET(95)] AS answer_p95_ms,
  APPROX_QUANTILES(LAX_INT64(p.last_byte_ms), 100)[SAFE_OFFSET(95)] AS complete_p95_ms
FROM requests GROUP BY day, route ORDER BY day, route;

-- Upper bound by repeated wording. Different options may prevent reuse.
WITH repeats AS (
  SELECT day, instance, LAG(instance) OVER (
    PARTITION BY wording, release_id ORDER BY timestamp
  ) AS prior_instance,
  (SELECT COUNTIF(JSON_VALUE(r.endpoint) = 'model')
    FROM UNNEST(JSON_QUERY_ARRAY(p.upstream_reads)) AS r) AS calls
  FROM requests
  WHERE wording IS NOT NULL AND release_id IS NOT NULL AND LAX_INT64(p.status) = 200
    AND LAX_INT64(p.last_byte_ms) IS NOT NULL
    AND LAX_BOOL(p.search.answered)
    AND JSON_VALUE(p.search.problem_code) IS NULL
    AND NOT LAX_BOOL(p.search.degraded)
    AND NOT LAX_BOOL(p.search.timed_out)
)
SELECT day, COUNT(*) AS questions, COUNTIF(instance != prior_instance) AS cross_instance_repeats,
  SUM(IF(instance != prior_instance, calls, 0)) AS potential_model_calls_saved
FROM repeats GROUP BY day ORDER BY day;

-- V1 exposes definite status in response. Observations may be omitted.
SELECT day, route,
  APPROX_QUANTILES(LAX_INT64(p.search.first_definite_ms), 100)[SAFE_OFFSET(95)] AS first_definite_p95_ms,
  COUNTIF(p.search.observations_ms IS NOT NULL AND p.search.preview_data_ms IS NULL) AS omitted_previews,
  APPROX_QUANTILES(LAX_INT64(p.search.preview_data_ms), 100)[SAFE_OFFSET(95)] AS preview_data_p95_ms,
  APPROX_QUANTILES(LAX_INT64(p.search.submission_to_claim_ms), 100)[SAFE_OFFSET(95)] AS claim_p95_ms,
  APPROX_QUANTILES(LAX_INT64(p.search.input_resolution_ms), 100)[SAFE_OFFSET(95)] AS input_p95_ms,
  APPROX_QUANTILES(LAX_FLOAT64(p.search.phases_ms.materialise), 100)[SAFE_OFFSET(95)] AS materialise_p95_ms,
  APPROX_QUANTILES(LAX_FLOAT64(p.search.phases_ms.render), 100)[SAFE_OFFSET(95)] AS render_p95_ms
FROM requests GROUP BY day, route ORDER BY day, route;

-- Count each newly built head version once. Allow six days of follow-up
-- for the oldest day's cohort. A redirect measures demand, not a download.
WITH builds AS (
  SELECT JSON_VALUE(p.search.built_subject) AS subject,
    JSON_VALUE(p.search.built_version) AS version, MIN(timestamp) AS built
  FROM requests WHERE JSON_VALUE(p.search.built_version) IS NOT NULL
  GROUP BY subject, version
  HAVING built <= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 6 DAY)
), demand AS (
  SELECT subject, version, LOGICAL_OR(LAX_BOOL(p.search.xlsx)) AS xlsx,
    LOGICAL_OR(LAX_BOOL(p.search.bundle)) AS bundle
  FROM builds LEFT JOIN requests
    ON subject = JSON_VALUE(p.search.file_subject)
    AND version = COALESCE(JSON_VALUE(p.search.base_version), JSON_VALUE(p.search.file_version))
    AND timestamp BETWEEN built AND TIMESTAMP_ADD(built, INTERVAL 6 DAY)
    AND LAX_INT64(p.status) = 302
  GROUP BY subject, version
)
SELECT COUNT(*) AS versions, COUNTIF(xlsx) AS xlsx_requests,
  COUNTIF(bundle) AS bundle_requests,
  SAFE_DIVIDE(COUNTIF(xlsx OR bundle), COUNT(*)) AS optional_share
FROM demand;
