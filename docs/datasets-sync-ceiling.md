# The sync budget and the async worker

The Datasets API materialises a mint or definition request synchronously whenever it can, and
routes it to an async operation when it can't. The routing decision comes from an exact cost
estimate against the published `dfo_data_tools.indexes.series_coverage` artefact, computed before any network call.

## Admission

`dfo_apis.datasets.admission.admission.sync_estimate(requests, index=..., member_concurrency=...)` groups a
request's `MaterialisationRequest`s by dispatch key (`dfo_data_tools.materialise.run.generation.request_batch_key`) and
window years, splits each group into the indicator chunks that materialisation dispatches
(`dispatch_lanes`, `stat_var_chunk_positions`), and calls
`dfo_data_tools.indexes.series_coverage.index.CoverageIndex.estimate` once per chunk, summing the results into an
`Estimate(rows, requests, uncovered_requests)`. `requests` counts SDMX `/data` GETs the way a real
fetch sends them. The estimate is exact when the coverage index has rows for an indicator. It safely
overestimates a `"latest"` window (coverage has no per-window-kind mode, so it prices the full
representable year range while the request-size estimate keeps `c[TIME_PERIOD]=LATEST`) and a role
bound through `dfo_data_tools.datacommons.sdmx.query.ContainedIn` (a place-hierarchy filter this module treats as unbound rather
than resolving with a graph read). When coverage has no row for an indicator, it returns
`rows=0`/`requests=0`; coverage then has nothing to say about that request's cost, not that it costs
nothing. Those members count in `uncovered_requests`, and more than `UNCOVERED_MEMBER_CAP` (700) of
them refuse `over_ceiling` (`ceiling_kind` `member_cardinality`, 422) before any cost is computed.

`dfo_apis.datasets.admission.admission.within_sync_budget(estimate, sync_budget_rows=..., sync_budget_requests=...)`
returns `True` when both `estimate.rows` and `estimate.requests` stay at or under
`DATASETS_SYNC_BUDGET_ROWS` (default 100,000) and `DATASETS_SYNC_BUDGET_REQUESTS` (default 40),
which the caller reads from `DatasetsBuildSettings`. Only covered costs enter the test. A request
within budget runs inline.

`dfo_apis.datasets.admission.admission.refuse_excel_over_estimate(estimate, format=...)` raises `ExcelLimitError`
(problem code `excel_limit`, 422) before any fetch when the format is `xlsx` and `estimate.rows`
plus the header row exceeds `EXCEL_MAX_ROWS` (1,048,576, Excel's row ceiling,
`dfo_data_tools.materialise.output.formats.EXCEL_MAX_ROWS`). `write_excel`'s post-fetch column and cell-character
checks still run for what an estimate can't predict.
`dfo_apis.datasets.admission.admission.refuse_inline_over_ceiling(estimate, ceiling=...)` raises `OverCeilingError`
(`over_ceiling`, `ceiling_kind` `rows`, 422) before any fetch when the estimate exceeds the row
ceiling an inline run works under. The options route, which cannot submit an operation, calls it.

## The async operation

Route 8 hands a build it cannot finish inline to the worker as a job, a row of
`datasets.operation` with a `job_` id. `dfo_apis.datasets.serving.operations.jobs` keeps the rows:
one state machine for inline and worker builds, a join key that gives one live job per dataset and
mode, the backlog cap (`DATASETS_OPERATION_BACKLOG_MAX`, 20) and the callers' queue limits. Rows
without a `kind` were written by v1. Nothing runs or claims them, and `age-operations` deletes
them.

### Dispatch

The row commits before its Cloud Tasks task is created
(`dfo_apis.datasets.serving.operations.dispatch.dispatch_job_if_due`), so no database lock spans the
call. The task name is `{queue}/tasks/{job_id}-{submission_count}`, the same for every create of
one submission, so a repeated create answers `AlreadyExists`, which counts as success. A create
that raises, or runs past `ENQUEUE_TIMEOUT_SECONDS` (10), leaves `dispatched_at` NULL. Once such a
row is `ENQUEUE_RECOVERY_SECONDS` (30) old, the next read or join of the job, or the `recover`
maintenance task, creates the task again under the same name.

### Leases and lost work

A claim leases the job for `JOB_LEASE_SECONDS` (120), and every progress write moves the lease's
end to 120 seconds from then. `attempt_count` is the fencing token: every later write of the
attempt matches it, so an attempt whose lease ended and was reclaimed cannot write. A lapsed lease
is settled by the next delivery, read, join or `recover` run (`LiveJobStore.settle_lapsed`), which
puts the job back in the queue or, at its attempt cap, fails it.

`DATASETS_OPERATION_DEADLINE_SECONDS` is the application's deadline for one submission. It does not
make any claim about the queue: Cloud Tasks may still contain the task. The default lets every
delivery wait behind a full backlog and then run to its dispatch deadline, with the backoff
between deliveries and a margin: `attempts x (ceil(backlog_max / dispatch_concurrency) x
dispatch_deadline + dispatch_deadline) + (attempts - 1) x backoff + margin`, 3 x (5 x 1,800 +
1,800) + 2 x 180 + 240 = 33,000 seconds. `infra` computes it from the queue's locals. The daily
`datasets-maintenance age-operations` job fails every row past it
(`operations.store.fail_abandoned_operations`) before it deletes aged terminal rows.

## The worker service

Setting `DFO_WORKER_SURFACE` (truthy: `1`/`true`) swaps the whole app composition for a standalone
ASGI app including exactly one route, `POST /internal/datasets/operations/{operation_id}/run`
(`dfo_apis.datasets.doors.worker.app.build_worker_app`), with no Search or public Datasets routes.
The worker's Cloud Run service takes internal-only ingress. The deployed worker runs at Cloud Run
concurrency 1 on 2 vCPU and 6 GiB, with up to four instances (the `infra` repository's
`infra/stacks/apis/datasets_worker.tf`).

Two authorisation layers gate the run route. Cloud Run IAM (`run.invoker`, granted only to the
invoker service account, ingress internal) is the one that keeps an unauthenticated
caller out. `dfo_apis.datasets.doors.worker.oidc.LiveOidcVerifier` is the second, backup layer. It verifies
the bearer token's signature, expiry, issuer, and audience (`DFO_WORKER_URL`) through
`google.oauth2.id_token.verify_oauth2_token`, and checks that the token's `email` claim matches
`DFO_WORKER_INVOKER_SERVICE_ACCOUNT` and that `email_verified` is set.

Before each claim the worker waits up to 120 seconds for a due recheck of the published graph
release and then of the origin catalogue, so it swaps to a newer one before the run starts
(`deploy/graph-release.md`). A recheck that takes longer finishes beside the run. The route then
claims the job for the task's `submission_count` and runs the entry point of its kind
(`dfo_apis.datasets.execution.v2_jobs`) under one catalogue version and one release. It answers:

- 200 when the run ended, the job was already finished, or the task is from an earlier submission
  (`superseded`).
- 200 `unsupported` for a job of a kind this image does not run, which it leaves queued, and for a
  task that names an operation v1 queued.
- 400 for a missing or malformed `submission_count`, and 404 for an unknown job.
- 409 when another attempt holds the lease.
- 500 when the run crashed. Its lease lapses, and a later delivery claims the job.

Cloud Tasks retries every answer outside 2xx after 180 seconds, 60 more than the lease, so the
retry of a delivery whose worker died finds the lease ended and restarts the job.

The API needs `DFO_WORKER_URL`, `DFO_WORKER_INVOKER_SERVICE_ACCOUNT` and `DFO_TASKS_QUEUE` (Cloud
Tasks' fully-qualified queue resource name) to enqueue. The worker needs the first two to verify,
and the queue to dispatch the jobs that wait on the one it ran, with the queue's enqueuer role and
`iam.serviceAccountUser` on the invoker account.

`DFO_TASKS_BACKGROUND_QUEUE` is optional on the API, the worker and the `recover` maintenance
job. It names a second queue, with `max_concurrent_dispatches = 1`, that takes the tasks of v2
builds asked at `priority=background` (`dispatch.job_queue`), so they run one at a time. File
jobs, foreground builds and a queued background build that a foreground request joins and
raises stay on `DFO_TASKS_QUEUE`. Unset, every task goes to `DFO_TASKS_QUEUE`.

## The mid-fetch and post-fetch backstop

The worker, and every synchronous door, passes an explicit `ceiling` to each
`materialise_group` call, sized to the request's estimate rather than
a fixed number. `dfo_apis.datasets.serving.reads.persisted_responses.raw_fetch_guard(estimate, floor=...)` returns
`max(floor, ceil(estimate.rows * 1.5))`, 50% headroom over the estimate to absorb drift between
the coverage snapshot and the live SDMX read, and not a second admission decision. `floor` covers
cases where the coverage index has no row for an indicator and where a caller has no estimate.
It is `dfo_apis.datasets.wire.models.publish.MAX_ROWS` (1,000,000). This value feeds the mid-fetch raw-row
budget in `generation.py` and the post-fetch `OverCeilingError` from
`dfo_data_tools.materialise.vocabulary.ceiling.check_ceiling` (problem code `over_ceiling`, 422), as a final backstop when
the response exceeds the coverage prediction. `dfo_data_tools.materialise.vocabulary.ceiling.DEFAULT_SYNC_CEILING_ROWS`
(250,000) is the general default in `dfo-data-tools` for callers of `materialise_*` outside
`datasets_api` that supply no `ceiling`. The Datasets API always supplies a ceiling.

## Publish

`POST /frames/publish` has no coverage view to estimate against, so it keeps its fixed,
non-env-tunable row ceiling, `PUBLISH_MAX_ROWS = 250_000`
(`dfo_apis.datasets.analysis.published.PUBLISH_MAX_ROWS`), enforced by the same `OverCeilingError` the
mid-fetch backstop raises. The door builds the whole frame in memory before it stores the canonical
frame, so the ceiling bounds that build. Mints store the canonical frame at every size.

The door accepts a request body with `Content-Encoding: gzip`, `identity`, or none, and refuses any
other encoding with `request_invalid` (400) before reading the body. Every body must declare its
`Content-Length`. A publish may decode to `MAX_PUBLISH_BODY_BYTES` (129,065,536 bytes: 512 bytes a
row at the row ceiling plus the recipe and steps limits), or fewer where its caller class's
ledger cap cannot contain the charge of that many (`dfo_apis.datasets.doors.computed.publish.publish_decoded_cap`).
The door decodes, validates and builds the rows a slice of about 4 MiB of JSON at a time
(`dfo_apis.datasets.doors.computed.publish_body`) and takes `series` statistics a run of `series` at a time, so its peak
grows with the body's bytes whatever its rows contain. It reserves 128 MiB and six times the decoded
size (`publish_charge`). On Linux with the image's allocator settings a publish peaked at up to 26.9
MiB above the idle process at 10,000 rows, 194.9 MiB at 250,000 rows of 73 bytes, and 721.5 MiB at
240,000 rows of 532 bytes, about six times its 121.8 MiB, the larger of two cases: one row per observation group and groups with 50 periods each. At the defaults `MAX_PUBLISH_BODY_BYTES` is charged 866.5
MiB, within the 960 MiB outside cap, so it binds for Studio and outside callers. A `Content-Length`
past the cap refuses `over_ceiling` (422, `ceiling_kind` `publish_body_decoded_bytes`) before the
body is read, an identity or a gzip body alike, and so does a gzip body that decodes past it, with
`count` the bytes decoded when the door stopped. The 250,000-row benchmark body is 218 bytes a row,
54 MB as JSON and 4.7 MB gzipped at level 1.

The door admits each publish in this order: principal, work seat, body read, then one job on the
seat's thread that measures, reserves, decodes and builds. It checks the principal from the headers,
so an unauthorized caller gets `publish_not_permitted` (403) without taking a seat or having its
body read. The seat is one of the work executor's for the request's caller class
(`dfo_apis.datasets.admission.class_executor.ClassSeats`), taken without waiting: with none free the door answers
`service_unavailable` (503). A body still arriving 30 seconds after the seat was taken answers the
same retryable 503, so a slow sender can occupy a seat for at most 30 seconds. On the thread the job
inflates a gzip body in 1 MiB steps keeping nothing, which gives its true size, reserves
`publish_charge` of that size on the byte ledger and no more, so a small publish fits beside builds
that use the full build budget, waiting up to `DATASETS_MATERIALISE_WAIT_SECONDS`, and then
inflates it again, decodes, validates and builds it a slice at a time inside the reservation. A gzip
bomb costs one step past the cap. Corrupt, truncated, or multi-member gzip data refuses with
`request_invalid`. A request cancelled while its job runs leaves the job its seat and its bytes
until it ends. Cloud Run caps an HTTP/1 request at 32 MiB on the wire, which an identity body
reaches at about 150,000 `ai` rows.

## Writer memory

`dfo_data_tools.materialise.output.formats.write_parquet`/`write_csv`/`write_excel` stream member tables through their
writers in chunks rather than building one whole-result table in memory. `scripts/measure_writer_rss.py`
drives each writer over synthetic CRS-shaped chunks (500 rows apiece) at 462,720 and 2,517,909 rows,
where whole-table builds used 636 MB to 3.28 GB, and reports the peak resident set size inside a
freshly spawned process. At 2,517,909 rows, Parquet writing peaks at 141 MB and CSV at
366 MB; xlsx refuses before writing, past `EXCEL_MAX_ROWS`. At 462,720 rows, Parquet peaks at
131 MB, CSV at 225 MB, and xlsx at 407 MB.
