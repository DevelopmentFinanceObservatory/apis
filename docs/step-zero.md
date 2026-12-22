# Measure v1 on dev

Use one setting at a time. All default to off. Disable the setting and return
to the prior revision to back out. No database migration is needed.

1. Enable `DFO_REQUEST_METRICS` and `DFO_STARTUP_TIMINGS` with the Terraform
   input `search_measurement`. Run [the weekly query](../scripts/step_zero_weekly.sql)
   in the linked Log Analytics dataset (EU in production). Where the
   dev link is absent, use Logs Explorer for a separate dev sample.
   Check omitted reads and `p90_samples` before using a percentile.
   Only eligible foreground Search reads contribute to hedge sizing. The log records up to 1,000 reads and counts any excess.
   The instance clock starts when the telemetry module loads. It excludes
   container provisioning. Stream times measure the server, including sending
   the first and last bytes to ASGI. Client rendering needs a separate sample.
   Cross-instance wording repeats require the existing query HMAC setting.
   They estimate an upper bound because options can differ.
2. Compare `eligible_over_2s`, `eligible_over_25s`, `eligible_cuts` and the
   nightly degraded share before and after
   `DFO_GRAPH_BOUND_READS`. Foreground Search reads without an explicit deadline
   get 2.5 seconds after admission, including retries. Explicit deadlines
   take precedence. The request deadline always applies. Large membership
   reads and required observation batches can use the request budget.
   Each client has separate slots. Datasets, Graph, startup, and
   background index builds keep their existing deadlines. Set `DFO_GRAPH_HEDGE_P90_MS`
   to a JSON object mapping measured endpoint names to milliseconds. The
   Terraform inputs are `graph_bound_reads` and `graph_hedge_p90_ms`.
   Use separate values for `/v2/node` and `un/v2/node`, and likewise for
   observation and resolve. Omit a key until it has enough baseline data.
   A definitive error ends the hedge. An optional cut skips cache storage.
   A transport cut that drops a group or set during resubmission marks
   the answer degraded and prevents memo storage. The shorter optional
   metadata timeout keeps its existing quiet, uncached behaviour.
   A required read can still refuse the request. Check the 503 rate
   alongside degraded answers and hedge volume before moving traffic.
3. Follow [Graph warm startup](../src/dfo_apis/graph/README.md#warm-startup).
   Apply planner grants first with publishing off. Enable
   `graph_publish_documents` after both manifests exist. Wait for
   in-flight jobs with the previous settings to finish. Prepare
   documents for the current release and catalogue before enabling
   `warm_before_ready`. Record the slowest observed start in
   `warm_start_sample_seconds`. Check the margin below 240 seconds on a
   staged revision before traffic moves. Terraform requires the current
   pair on activation and warns on later drift. Missing or mismatched
   documents can cause cold startup. Check for schema-building failures and flag a
   young-instance share above 1%.
4. Verify website and SDK compatibility before `SEARCH_STREAM_ACCEPTED`
   (`search_stream_accepted`). On validated SSE requests the first frame
   includes kind, trace id and the bound release id if available. A refresh
   failure after acceptance ends the stream with an error. Buffered replies
   keep the same body.
5. [Record and replay the eval](eval-bank.md). Read nightly results with
   `python -m scripts.nightly_trend ROOT` against private scheduled records.
   Never store raw traffic or an eval bank in Git. For the parallel registry
   check, run `python -m scripts.identity_pilot SNAPSHOT.json` in a private
   directory on the snapshot `scripts/identity_assemble.py` writes. Its output is a
   candidate classification only. It never writes to the registry.

## Reading the numbers

The weekly query counts newly materialised head versions and follows the
oldest day's cohort for six days. A 302 for an xlsx or bundle counts as
demand. A version can be requested later. Extend the observation window
before using these data for a lifetime estimate. Use
[the registry query](../scripts/step_zero_pins.sql) on a read-only snapshot
to separate actively referenced versions from all objects in pinned storage.

Keep the sampling inputs in a private workspace. This repository is public.
The metrics line excludes query text, so it cannot reconstruct a request.
Use the same approved sample against both revisions, with matching release
and catalogue, and keep empty responses and cold builds. Compare the worker
and inline runs separately under idle load, a cold build, and a release
swap. Report client timings separately from server logs. Check for dropped
events and missing previews before comparing p95s.

Run `python scripts/step_zero_journeys.py --origin "$DEV_ORIGIN" --scenario idle --workload "$PRIVATE_INPUT"`
with a mode-0600 JSON file containing `questions` (strings) and `datasets`
(mint request bodies). The label describes externally prepared conditions.
Repeat with `warm-worker`, `inline`, `cold-build`, and `release-swap`. Match
the run times to server logs to verify overlap. The client times the first
usable preview points. Measure chart paint in the website separately.
The v1 mint route can return a manifest directly or after an operation poll.
Only report a 303 time for a redirect the client received.
