-- EU, 7–13 December UTC. Keep individual request data in BigQuery.
-- "prior_fill" records a potential fill. Neither storage nor reuse is observable.
-- Preserve absent include flags separately from explicit values.
WITH lines AS (
 SELECT insert_id,
 SAFE.PARSE_JSON(REGEXP_EXTRACT(JSON_VALUE(json_payload.message),r'resolve (\{.*\})$')) AS r
 FROM `prod-fin-observatory.analytics.stg_log_lines`
 WHERE timestamp >= '2026-12-07' AND timestamp < '2026-12-14'
 AND JSON_VALUE(resource.labels.service_name)='dfo-prod-apis'
 QUALIFY ROW_NUMBER() OVER(PARTITION BY insert_id ORDER BY copy_number)=1
), samples AS (
 SELECT surface, requested_at, query_hmac, transport, log_insert_id,
 TO_JSON_STRING(STRUCT(JSON_VALUE(r.include_skills), JSON_VALUE(r.include_option_coverage), JSON_VALUE(r.include_observations))) AS options_key,
 JSON_VALUE(r.cache) AS cache_state, COALESCE(JSON_VALUE(r.skip_cache)='true', FALSE) AS bypass,
 SAFE_CAST(JSON_VALUE(r.llm_usage.input_tokens) AS INT64)+SAFE_CAST(JSON_VALUE(r.llm_usage.output_tokens) AS INT64) AS tokens,
 SAFE_CAST(JSON_VALUE(r.total_ms) AS FLOAT64) AS elapsed,
 timed_out IS FALSE AND degraded_leg IS FALSE AND error_code IS NULL AND outcome IS NOT NULL AS healthy,
 JSON_VALUE(r.extraction_agreed)='true' AS agreed
 FROM `prod-fin-observatory.analytics.stg_search_resolves` a LEFT JOIN lines ON a.log_insert_id=lines.insert_id
 WHERE day BETWEEN '2026-12-07' AND '2026-12-13'
 AND kind='raw_text' AND query_hmac IS NOT NULL
), ordered AS (
 SELECT *,
 COUNTIF(healthy AND NOT bypass) OVER same_options AS compatible,
 COUNTIF(healthy AND agreed AND NOT bypass) OVER earlier AS agreed_any,
 LAG(requested_at) OVER w AS prev,
 MAX(IF(healthy AND agreed AND NOT bypass, requested_at,NULL)) OVER (
   PARTITION BY query_hmac, transport, options_key ORDER BY requested_at,log_insert_id
   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_fill
 FROM samples
 WINDOW w AS (PARTITION BY query_hmac ORDER BY requested_at,log_insert_id),
 same_options AS (PARTITION BY query_hmac,transport,options_key ORDER BY requested_at,log_insert_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
 earlier AS (PARTITION BY query_hmac ORDER BY requested_at,log_insert_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
), cohorts AS (
 SELECT *, CASE WHEN prev IS NULL THEN 'first' WHEN bypass THEN 'bypass'
 WHEN cache_state LIKE 'hit%' THEN 'local'
 WHEN tokens=0 THEN 'zero' WHEN tokens IS NULL THEN 'missing'
 WHEN NOT COALESCE(healthy,FALSE) THEN 'problem'
 WHEN prior_fill IS NULL THEN 'unconfirmed'
 WHEN DATE(requested_at)=DATE(prior_fill) THEN 'same_day' ELSE 'later_day' END AS cohort
 FROM ordered
), cohort_summary AS (
SELECT cohort,COUNT(*) AS n, COUNTIF(cache_state IS NULL) AS unmatched,
 COUNTIF(tokens IS NULL) AS missing, SUM(tokens) AS tokens,
 ROUND(SUM(elapsed)) AS total_ms, COUNTIF(elapsed IS NULL) AS untimed,
 COUNTIF(TIMESTAMP_DIFF(requested_at,prev,SECOND)>=3600) AS after_hour,
 COUNTIF(transport='sse') AS streams
FROM cohorts GROUP BY cohort ORDER BY cohort
 ), scenarios AS (
 -- A replacement uses 10 ms plus a constant lookup cost. Charge misses too.
 SELECT *,
 CASE scenario WHEN 'none' THEN FALSE WHEN 'same_day' THEN cohort='same_day'
 WHEN 'aligned' THEN cohort IN ('same_day','later_day')
 ELSE cohort IN ('same_day','later_day','unconfirmed') END AS rescued
 FROM cohorts CROSS JOIN UNNEST(['none','same_day','aligned','all_paid']) AS scenario
 CROSS JOIN UNNEST([0,20,30]) AS overhead
 WHERE elapsed IS NOT NULL
), mapped AS (
 SELECT *,IF(rescued,10,elapsed)+IF(bypass,0,overhead) AS simulated_ms FROM scenarios
), summary AS (
SELECT scenario, overhead,COUNT(*) AS n,COUNTIF(rescued) AS replaced,
 ROUND(AVG(simulated_ms),1) AS mean_ms,
 ARRAY_AGG(simulated_ms ORDER BY simulated_ms)[OFFSET(CAST(CEIL(.5*COUNT(*)) AS INT64)-1)] AS p50_ms,
 ARRAY_AGG(simulated_ms ORDER BY simulated_ms)[OFFSET(CAST(CEIL(.95*COUNT(*)) AS INT64)-1)] AS p95_ms,
 SUM(IF(rescued,tokens,0)) AS exposed_tokens, SUM(tokens) AS measured_tokens
FROM mapped GROUP BY scenario,overhead ORDER BY scenario,overhead
), intervals AS (
 -- Multiplying duration by five is equivalent to dividing arrival gaps by five.
 -- This assumes service times and the number of instances stay fixed.
 SELECT *, TIMESTAMP_SUB(requested_at, INTERVAL CAST(elapsed AS INT64) MILLISECOND) AS start_estimate
 FROM cohorts WHERE elapsed IS NOT NULL
), concurrency AS (
 SELECT a.log_insert_id, a.surface, a.cohort,a.tokens,COUNT(b.log_insert_id) AS overlaps5,COUNTIF(b.requested_at > a.start_estimate) AS overlaps
 FROM intervals a LEFT JOIN intervals b ON b.start_estimate < a.start_estimate AND TIMESTAMP_ADD(b.start_estimate, INTERVAL CAST(5*b.elapsed AS INT64) MILLISECOND) > a.start_estimate
 GROUP BY 1,2,3,4
), traffic AS (
SELECT surface, COUNT(*) AS timed, COUNTIF(overlaps>0) AS overlapping, COUNTIF(overlaps>=5) AS five_others, COUNTIF(overlaps5>0) AS overlapping5, COUNTIF(overlaps5>=5) AS five_others5,
 COUNTIF(cohort IN ('same_day','later_day','unconfirmed')) AS paid_repeats,
 COUNTIF(cohort IN ('same_day','later_day')) AS aligned,
 SUM(IF(cohort IN ('same_day','later_day'),tokens,0)) AS aligned_tokens
FROM concurrency GROUP BY surface ORDER BY timed DESC
 )
SELECT ARRAY(SELECT AS STRUCT * FROM cohort_summary ORDER BY cohort) AS cohorts,
 ARRAY(SELECT AS STRUCT * FROM summary ORDER BY scenario,overhead) AS sensitivity,
 ARRAY(SELECT AS STRUCT * FROM traffic ORDER BY timed DESC) AS traffic,
 (SELECT COUNTIF(cohort='unconfirmed' AND compatible>0) FROM cohorts) AS matching_without_agreement,
 (SELECT COUNTIF(cohort='unconfirmed' AND agreed_any>0) FROM cohorts) AS agreement_other_settings,
 (SELECT COUNTIF(prev IS NOT NULL AND TIMESTAMP_DIFF(requested_at,prev,SECOND)<10) FROM cohorts) AS fast_repeats,
 (SELECT COUNTIF(cohort IN ('same_day','later_day') AND TIMESTAMP_DIFF(requested_at,prior_fill,MILLISECOND)>elapsed) FROM cohorts) AS prior_finished
