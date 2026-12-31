-- How often each correction of a question's reading fires, over the last 30 days of searches
-- that a reader read afresh. A correction absent from the result fired for nobody.
WITH searches AS (
  SELECT
    SPLIT(JSON_VALUE(json_payload.search.reader), ':')[SAFE_OFFSET(0)] AS reader,
    JSON_VALUE(json_payload.search.fallback_reason) AS fallback_reason,
    JSON_VALUE_ARRAY(json_payload.search.corrections) AS corrections
  FROM `dfo_logs._AllLogs`
  WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 30 DAY)
    AND JSON_VALUE(json_payload.event) = 'request_metrics'
    AND JSON_VALUE(json_payload.search.reader) IS NOT NULL
    AND JSON_VALUE(json_payload.search.cache_result) IN ('miss', 'inactive')
),
totals AS (SELECT reader, COUNT(*) AS total FROM searches GROUP BY reader)
SELECT
  reader, name, COUNT(*) AS fired, ANY_VALUE(total) AS searches,
  ROUND(100 * COUNT(*) / ANY_VALUE(total), 2) AS percent
FROM searches
JOIN totals USING (reader)
CROSS JOIN UNNEST(ARRAY_CONCAT(
  IFNULL(corrections, []),
  IF(fallback_reason IS NULL, [], [CONCAT('fallback: ', fallback_reason)])
)) AS name
GROUP BY reader, name
ORDER BY reader, fired DESC;
