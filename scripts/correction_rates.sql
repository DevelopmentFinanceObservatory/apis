-- How often each correction of a question's reading fired, over the last 30 days of /v2 searches
-- that read their question or their posted parts afresh. Run in the project's linked Log
-- Analytics dataset, one environment at a time. A search with posted parts has no reader.
WITH searches AS (
  SELECT
    IFNULL(SPLIT(JSON_VALUE(json_payload.reader), ':')[SAFE_OFFSET(0)], 'posted') AS reader,
    JSON_VALUE(json_payload.fallback_reason) AS fallback_reason,
    JSON_VALUE_ARRAY(json_payload.corrections) AS corrections
  FROM `dfo_logs._AllLogs`
  WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 30 DAY)
    AND JSON_VALUE(json_payload.event) = 'v2_request'
    AND JSON_VALUE(json_payload.route) = '/v2/search/resolve'
    AND JSON_VALUE(json_payload.cache) != 'hit layer1'
    AND json_payload.corrections IS NOT NULL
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
