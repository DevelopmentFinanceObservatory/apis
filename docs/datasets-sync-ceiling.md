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

A request over budget reaches `dfo_apis.datasets.serving.operations.submit.submit_over_budget`, called from the
mint path in `dfo_apis.datasets.serving.heads.kinds.spec_id` and from the definition door's admission in
`dfo_apis.datasets.serving.reads.frame_rendering` once `within_sync_budget` says no. An estimate over `DATASETS_ASYNC_MAX_ROWS`
(2,000,000) or `DATASETS_ASYNC_MAX_REQUESTS` (800) refuses `over_ceiling` (`ceiling_kind`
`operation_rows` or `operation_requests`) before any row is written. Otherwise the call computes the
operation id from the request's  `subject_id` (a `spec_` identifier a registry write or read has
already resolved), the origin catalogue build bound to the request, and the rendering key of the
options, so a mint of `spec_x` and a later `GET /api/datasets/spec_x` asking for the same rendering
land on the same row. The coverage stamp the estimate ran against is stored on the row and stays out
of the id, so a coverage build never orphans a done operation.

A definition's operation also stores, and hashes into its id, `member_dcids`: the indicators the
submitting door resolved, as sorted bare dcids. The worker resolves members again from the
identity alone, as the door does, and compares them with `member_dcids`. When they differ, the
graph changed after submission, and the row fails `upstream_version_changed`, retryable, so a
resubmission resolves the new members under a new operation id. Two submissions of one spec share
an operation only when their doors resolved the same members, so a failure recorded for one member
set is never returned to a submission that resolved another.

`datasets.operation` (migrations `0011_operation.sql` through `0016_operation_refusal.sql`, and
`0024_operation_attempt_fencing.sql`) stores the request identity, rendering options, the
admission coverage stamp, catalogue build and estimate, the lifecycle state (`pending`, `running`,
`done`, `failed`), and the dispatch and fencing columns described below. A submit that finds an
existing row returns it. A `done` row, a `failed` row marked `retryable`, a `running` row whose
lease has ended, or a `pending` row past the operation deadline (see
[Abandoned runs](#abandoned-runs)) is reset to `pending` as a new submission, with
`submission_count` incremented. A `done` row resets because a submission reaches the store only
when the subject's head could not answer it, and the rerun serves what the head gives at run
time. A new row or a reset first
counts the other live rows (every `pending` or `running` row not abandoned) under an advisory
lock and refuses `service_unavailable` (503, retryable) at `DATASETS_OPERATION_BACKLOG_MAX` (20). A backlog refusal re-reads the subject's head, and when the head serves the request it answers 200 from the head.
Every mint and definition door call that reaches this point raises `OperationSubmitted`, caught by
the door itself. The response is `202 Accepted` with a `Location` header pointing at
`/api/datasets/operations/{operation_id}` and a body including `operation_id`, `status`, `poll`, and
`retry_after_ms`. A `Retry-After` header includes the same wait in whole seconds, rounded up.
`retry_after_ms` is a quarter of the time since the operation's current submission (`submitted_at`),
clamped to the range 1,500 to 8,000, so a submission that joins a long build gets the slow value and a
resubmission that restarts a failed build starts at 1,500. Every pending or running poll includes
both. A done poll includes neither.

### Dispatch

`create_or_join` commits a new row `pending` with `dispatched_at` NULL, or resets a recorded one
to a new submission, and tells only the submit whose statement wrote the row that it did. That
submit creates the Cloud Tasks task through `dfo_apis.datasets.serving.operations.dispatch.dispatch_if_due`,
outside any transaction or lock, and records `dispatched_at` with `mark_dispatched` once the
create returns or reports that the task already exists. A submit that joins the row does not create any
task. The task name is
`{queue}/tasks/{operation_id}-{submission_count}`, the same for every create of one submission, so
a repeated create answers `AlreadyExists`, which counts as success, and the queue contains one task.
The task body includes `operation_id` and `submission_count`.

A create that raises or runs past `ENQUEUE_TIMEOUT_SECONDS` (10) has an unknown outcome, and so
does a process that dies between the commit and the create. Either leaves `dispatched_at` NULL.
The submit still answers 202. Once the row's `updated_at` is more than `ENQUEUE_RECOVERY_SECONDS`
(30) old, the next poll or joining submit claims the retry (`claim_dispatch_retry`), which moves
`updated_at`, and only the caller that wins the claim creates the task again under the same name.
Across instances that is one create per interval, each interval counted from the last claim.

### Polling

`GET /api/datasets/operations/{operation_id}` reads the row, applies the abandoned-run rule below,
and runs enqueue recovery. An unknown id answers `operation_not_found` (404). A `pending` or
`running` row answers 200 with its progress, rows written against the estimate the worker enforces.
A `done` row reads its manifest through the same path `GET /api/datasets/{id}/{content_version}`
uses, with no principal check. It is the manifest the public mint returns and the public snapshot
route lists for any caller. Each artefact in it includes the stable link
`/api/datasets/{id}/{content_version}/files/{digest}`, which answers `302` to a URL signed for five
minutes (`DOWNLOAD_SIGNED_URL_TTL`) when it is followed, so the manifest has no signed URL and no
expiry time. A `done` row whose rendering the snapshot does not list any servable artefact for is failed
`internal_error`, retryable, by that poll (`OperationStore.fail_unservable_done`), and a resubmit
re-runs it. A `failed` row answers `operation_failed` (500) with the row's
refusal code in `cause.code`. A row the worker failed deterministically also stores the refusal
it classified (`refusal`), and the body includes that refusal's `detail`, `pointer`, `alternatives`,
`issues`, `constraint_id`, `ceiling_kind`, `count` and `cap`, and its `cause.entities`, as
`GET /api/datasets/{id}` renders them for the same failure: the worker classifies with that door's
classifier, so `member_not_resolvable` includes no `/input/spec_id` pointer. A row with no stored
refusal (a transient failure on its last attempt, an abandoned run, or a failure recorded before
the column existed) names the refusal code in `detail`, and so does a row whose stored refusal the
reading image cannot parse, which it logs.

Migration `0024_operation_attempt_fencing.sql` goes in before any API or worker image that reads its
columns. Such an image selects `refusal`, `attempt_count`, `claimed_at` and `lease_seconds` in every
operation-store statement, so against a table without them every poll, over-budget submit and worker
claim fails as `DatasetsStoreUnavailable`. Mints within the sync budget are unaffected. The
migration only adds columns and maps rows, so the image before it runs unchanged against the
migrated table.
The body's `retryable` is the stored row's flag: a failed operation stays
failed on every poll, and resubmitting the mint resets a retryable row. Terminal
operations stay pollable for `operation_retention_days` (30,
`dfo_apis.stores.dataset_records.snapshot.WORKING_TIER_RETENTION`, the same working-tier artefact clock every other
mint/definition response is bound by), published on `GET /api/datasets/capabilities` alongside
`operation_envelope_active` (`true`), `sync_budget_rows`, and `sync_budget_requests`. The daily
`datasets-maintenance age-operations` job then deletes `done` and `failed` rows last updated longer
ago, and a poll for one answers `operation_not_found`.

### Abandoned runs

A lease that has ended (`claimed_at + lease_seconds` before now) means the attempt has stopped
owning the row. Whether another delivery will run it is a separate fact, which the claim records
as `final_delivery`: true when the claiming delivery is the task's last
(`X-CloudTasks-TaskRetryCount` at `DATASETS_OPERATION_MAX_ATTEMPTS - 1`) or the submission's
claims reach `DATASETS_OPERATION_MAX_ATTEMPTS`, false when a later run is due. A row is abandoned when nothing will finish it:

- A `running` row whose lease has ended and whose `final_delivery` is true. No delivery is left.
- A `running` row with no `claimed_at`, once `updated_at` is `LEASE_SECONDS` (1,620) old. An image
  that renewed its lease through `updated_at` claimed it and recorded no `final_delivery`, so no
  later delivery is known.
- A `running` row whose lease has ended and whose `final_delivery` is false, once
  `DATASETS_OPERATION_DEADLINE_SECONDS` have passed since its dispatch, or its submission when no
  dispatch is recorded. Until then the row polls as `running`, the poll writes nothing, the row
  keeps its place in the backlog, and the task's next delivery claims it. The queue's backoff
  (1,680 seconds) puts that delivery after the lease (1,620 seconds).
- A `pending` row once the same deadline has passed since its dispatch or else its submission.

`DATASETS_OPERATION_DEADLINE_SECONDS` is the application's deadline for one submission. It
does not make any claim about the queue: Cloud Tasks may still contain the task. The claim refuses a row
past the deadline, so a delivery that arrives after it runs nothing: the run route fails the row
through `OperationStore.abandon`, or finds it already failed, and answers 200 with the failed
state. The default lets
every delivery wait behind a full backlog and then run to its dispatch deadline, with the backoff
between deliveries and a margin: `attempts x (ceil(backlog_max / dispatch_concurrency) x
dispatch_deadline + dispatch_deadline) + (attempts - 1) x backoff + margin`, 3 x (5 x 1,800 +
1,800) + 2 x 1,680 + 240 = 36,000 seconds. `infra` computes it from the queue's locals.

The poll fails an abandoned row with `refusal_code` `internal_error`, retryable, through
`OperationStore.abandon`, one `UPDATE` fenced on the attempt the poll read, so a delivery that
claimed the row first leaves it running. A resubmit of the identical request then resets it under
a new task name, and the backlog stops counting it. A resubmit also resets a `running` row whose
lease has ended while a later delivery is due, so a client can recover without waiting for the
backoff, and that delivery answers `superseded`. Enqueue recovery gives a polled `pending` row
with no `dispatched_at` its task long before the deadline. The daily
`datasets-maintenance age-operations` job fails every abandoned row the same way before it
deletes aged terminal rows, so an abandoned row nobody polls leaves `pending` or `running`.

## The worker service

Setting `DFO_WORKER_SURFACE` (truthy: `1`/`true`) swaps the whole app composition for a standalone
ASGI app including exactly one route, `POST /internal/datasets/operations/{operation_id}/run`
(`dfo_apis.datasets.doors.worker.app.build_worker_app`), with no Search or public Datasets routes.
The worker's Cloud Run service takes internal-only ingress. The deployed worker runs at Cloud Run
concurrency 1 on 2 vCPU and 6 GiB, with up to four instances (the `infra` repository's
`infra/stacks/apis/datasets_worker.tf`), so the app builds one `DefinitionDeps` at startup and runs
each dispatch's materialisation on a worker thread.

Two authorisation layers gate the run route. Cloud Run IAM (`run.invoker`, granted only to the
invoker service account, ingress internal) is the one that keeps an unauthenticated
caller out. `dfo_apis.datasets.doors.worker.oidc.LiveOidcVerifier` is the second, backup layer. It verifies
the bearer token's signature, expiry, issuer, and audience (`DFO_WORKER_URL`) through
`google.oauth2.id_token.verify_oauth2_token`, and checks that the token's `email` claim matches
`DFO_WORKER_INVOKER_SERVICE_ACCOUNT` and that `email_verified` is set.

The run route reads `submission_count` from the task body and claims the row with one conditional
`UPDATE` that increments `attempt_count` and sets `claimed_at`, `lease_seconds`
(`LEASE_SECONDS`, 1,620) and `final_delivery`. The row must belong to that submission, be `pending` or
`running` with its lease ended, and be inside the operation deadline. The lease is static and never renewed. A task from an earlier
submission of a since-reset row answers 200 `{"status": "superseded"}`, and a malformed or missing
`submission_count`, or one ahead of the row's `submission_count`, answers 400. An unknown operation answers 404. A
delivery that finds another attempt inside its lease answers 409. A delivery that finds the row past
the operation deadline fails it retryable and answers 200 `{"status": "failed"}`. A terminal
operation answers 200 with its state, so a duplicate delivery tells Cloud Tasks not to retry.
`attempt_count` is the fencing token. Every later write of the run (progress, the estimate record, `complete`, `fail`,
`release`) matches `state = 'running' AND attempt_count = <attempt>`, so an attempt whose lease
ended and was reclaimed cannot write.

After the claim the run binds one origin catalogue build and has a work deadline
(`RUN_DEADLINE_SECONDS`) 1,500 seconds after `claimed_at`, which bounds its SDMX and member reads.
The serve checks it before it stores the canonical frame and before the version record, and
a run past it takes the transient path below, so no write starts after it. The lease outlasts the
work deadline by 120 seconds for the writes already under way, and stays under the task's
1,800-second dispatch deadline. Its materialisation takes one permit from the worker process's single-permit semaphore.
The run binds the graph release the worker process serves when the run starts
(`dfo_data_tools.indexes.binding.release.bound_served_release`) and reads coverage from that release's coverage
view throughout. Before each claim the worker waits up to 120 seconds for a due recheck of the
published release and then of the origin catalogue, so it swaps to a newer one before the run
starts (`deploy/graph-release.md`). A recheck that takes longer finishes beside the run. The run then resolves the stored subject and estimates it against
that coverage with `sync_estimate`, the same estimator admission uses. It records the fresh estimate on the row,
checks the async ceilings again (a breach fails the operation `over_ceiling`, not retryable), and
sizes the raw-fetch guard from the fresh estimate. A release published between submission and
execution is therefore enforced against the data the run fetches once the worker serves it. The run then serves through
`current.serve_current`, so a current head that contains the request's rendering answers with no fetch,
and a rebuild advances the head.

The worker checks its estimate against `DATASETS_ASYNC_MAX_ROWS`; the fold ceiling,
`DATASETS_WORKER_GROUPBY_FOLD_MAX_ROWS`, covers: unset, the fold ceiling is that async ceiling, and
set below it the worker refuses to start. So the worker builds no frame estimated past what it
folds. The API and the worker each read their environment, and no process compares the
two. An operation the API admits past the worker's async ceiling fails `over_ceiling`
(`operation_rows`, not retryable) at the worker's estimate check, before any fetch, so the
mismatch costs a queued operation refused at once. An estimate does not bound the frame: the
raw-fetch guard admits 1.5 times it and uncovered members are unpriced, so a summing groupby
whose frame grows past the fold ceiling still refuses `over_ceiling` (`rows`) at the fold, after
its fetch.

Each finished chunk adds to the running total in memory
(`dfo_apis.datasets.doors.worker.runner.FencedProgress`), so a build with a ledger reservation writes
no record. A writer thread, started before the build and stopped after it, writes `rows_written`
at once after a change and then at most every `PROGRESS_WRITE_SECONDS` (1.5 s, the shortest poll
interval), and writes the final total after the build. A write the fence refuses cancels the run's
`dfo_data_tools.materialise.vocabulary.progress.RowProgress`. The next finished chunk raises, so the run stops within the interval
and one chunk, writes nothing more, and the route answers 200 `superseded`. The head advance includes the claim as a
`HeadFence`: `LiveHeadStore.advance_head` locks the operation row in the head's transaction
and, when another attempt has claimed it, raises `HeadFenceLost` with the head and the
materialisation table unchanged, which ends the run the same way. A deterministic failure
(`classify_definition_exception` says not retryable) calls `fail` and answers 200. A run is the
operation's last when either Cloud Tasks' retry count (`X-CloudTasks-TaskRetryCount`) or the
claims of its submission (`submission_attempts`) reaches `DATASETS_OPERATION_MAX_ATTEMPTS`, and
a claim past it fails the row retryable without running. The claim computes the count and the
`final_delivery` it stores in one statement. It stores the count with the `submission_count` it
belongs to (`submission_attempts_of`) and starts at 1 when that differs from the row's, so a
reset starts the next submission's count without writing it. A transient failure before the last
attempt releases the row back to `pending` with its lease cleared, schedules a new task named
`{operation_id}-{submission_count}-retry{submission_attempts}`, and answers 200 `retrying`, so the
original task is not retried after the queue's 1,680-second backoff. The retry after the
submission's first run is due `DATASETS_OPERATION_RETRY_DELAY_SECONDS` (60) ahead, and every later
one `DATASETS_OPERATION_RETRY_LATER_DELAY_SECONDS` (900) ahead, below that backoff, so three runs
span about 16 minutes of an outage. A release that finds the row moved on schedules nothing and
answers 200 `superseded`. A retry that finds the row done, failed or resubmitted answers 200
without running. When the create fails, or the worker has
no `DFO_TASKS_QUEUE`, it answers 503 and the queue's backoff retries the delivery. On the last
attempt it fails the operation, retryable, and answers 200. A worker that dies mid-run leaves its
lease to end. A later delivery reclaims it after the queue's backoff, or the next poll fails it
retryable.

The API side needs `DFO_WORKER_URL`, `DFO_WORKER_INVOKER_SERVICE_ACCOUNT`, and `DFO_TASKS_QUEUE`
(Cloud Tasks' fully-qualified queue resource name) to enqueue, for the mint and definition doors and
for the operations poll. The worker needs `DFO_WORKER_URL` and `DFO_WORKER_INVOKER_SERVICE_ACCOUNT`
to verify, and `DFO_TASKS_QUEUE` to schedule its retries, with the queue's enqueuer role and
`iam.serviceAccountUser` on the invoker account, plus the same `DATASETS_GRAPH_BASE_URL`/
`DATASETS_SDMX_BASE_URL` the API doors read, since it materialises through the same
`current.serve_current` entry point the synchronous doors call.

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
