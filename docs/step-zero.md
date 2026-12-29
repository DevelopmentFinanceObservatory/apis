# Measure Search and Datasets on dev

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
with a mode-0600 JSON file containing `questions` (strings), `datasets`
(the `input` object of each v1 mint request) and `v2_datasets` (the v2 dataset id
of each entry in `datasets`, in the same order). The label describes externally prepared conditions.
Repeat with `warm-worker`, `inline`, `cold-build`, and `release-swap`. Match
the run times to server logs to verify overlap. The client times the first
usable preview points. Measure chart paint in the website separately.
`--api v1` takes no `v2_datasets` and needs a service that serves `/api`. The v1
mint route can return a manifest directly or after an operation poll.
Only report a 303 time for a redirect the client received.

## Compare v1 and v2

Run both APIs of one deployment that serves `/api` and `/v2` side by side:

```sh
python scripts/step_zero_journeys.py --origin https://dfo-v2-apis-oc5c3mx6ya-nn.a.run.app \
  --api both --repeat 5 --scenario idle --workload "$PRIVATE_INPUT"
```

`--api` takes `v2` (the default), `v1` or `both`. `--repeat` sets the timed runs of each question and
dataset per API.

### Choose the workload

Use at least 20 questions, and an even number of datasets, six or more. Six
datasets at `--repeat 5` give 24 or more stored reads per API, enough for the
stored p95. The new-build p95 needs 20 datasets that neither API has built,
because a dataset gives at most one new build per API. With fewer, the run cannot
give it. A question that is not answered, or a dataset that is not compared,
takes its samples out.

To get a v2 id, post the dataset's question to `/v2/search/resolve` and take the
part's `dataset.id`. The two sides must serve the same rows. A v2 definition
leaves party totals out by default, and a v1 definition keeps them: post
`{"base": "spec_...", "set": {"party_totals": "kept"}}` to `/v2/datasets` and use
the id it returns. Match the window, source and unit as well.

Take the v1 id from `/api/search/resolve`, which gives out version 1 definitions on every
service that has it. The v1 mint answers `409 spec_not_exportable` when it is given a stored v2 id.

The v2 leg is anonymous. Each v2 dataset must have at most 300,000 rows and 150
source requests. A larger build is reported as `BuildOverAnonymousLimit`, with its
estimate and the limit.

### Pacing and limits

An untimed warm-up asks three fixed questions through each API. A workload that
contains one of them is refused. Those answers can be stored from an earlier run,
so check that the service is warm before a run. No dataset is warmed.

Each question waits 3 s and each dataset request 6 s before it is timed, the
anonymous per-minute limits of `/v2` in `contract/v2/policy.md`. Both APIs get the
same wait. A 429 counts as a failure. A run is refused if datasets times repeats
passes 200 version requests, or three plus questions times repeats passes 1,000
answers, the daily limits. The example above with 20 questions and six datasets
uses 103 answers, 30 builds and 30 file redirects. A question with several parts
counts once per part, and earlier runs on the same day use up the same allowance.

The order of the two APIs alternates from case to case. Among new builds, the API
that has gone first less often goes first; `new_build_leads` gives the count for
each.

### Read the report

The report gives, for each API, the count, p50, p95, maximum and failures of:

- question to complete answer, the first ask and repeats separately
- version request to built version, new builds and stored versions separately
- version request to the last byte of the CSV
- HTTP requests per case

A row with fewer than 20 samples shows its maximum and marks p95 as
`not enough samples`. The targets are 1.5 s at p95 for a stored version and 15 s
at p95 for a small new build.

An answer counts when every part is `definite` or `candidates` and nothing timed
out. `answer_status` counts every ask by status. Answer times cover the questions
both APIs answered; `questions_not_answered_by_every_leg` lists the rest by
position. Build and read times cover the datasets both APIs served with the same
row count; `datasets_not_compared` lists the rest with their counts. `errors`
counts failures by the service's own code.

The run records the served commit before and after. It exits non-zero, after
writing the report, if the commit changed or could not be read, if an API refused a
call for a rate or daily limit, if an API did not answer a question, or if an API
served no dataset.
