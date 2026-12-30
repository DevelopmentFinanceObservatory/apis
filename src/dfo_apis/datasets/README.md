# Datasets

`dfo_apis.datasets` turns a definition into a stored version: it resolves the definition's members in the graph, reads their observations over SDMX, builds the frame, renders its files and records the version. It also computes derived datasets over stored versions.

`doors.surface.datasets_surface` composes the package as a `Surface`. The surface serves no route. Its lifespan opens the shared `Deps` (`execution/deps.py`): the stores, the graph and SDMX clients, the byte ledger and the work executor. The prefix `/api/datasets` stays reserved, so a request under it answers the platform's 404. `dfo_apis.v2` serves the data:

| Route | What it does |
| :-- | :-- |
| `POST /v2/datasets` | Stores a definition, an edit of one, or a calculation. Served while `DFO_V2_IDENTITY` is on. |
| `GET /v2/datasets/{id}` | The definition, its sentence and its latest version. |
| `GET /v2/datasets/{id}/options` | The choices on one axis, with the edit that picks each. |
| `POST /v2/datasets/{id}/versions` | The latest version, built when one is due. A build that does not finish while the request waits answers `202` with a job. |
| `GET /v2/datasets/{id}/versions` | The versions, newest first. |
| `GET /v2/datasets/{id}/versions/{cv}` | One version's facts and file links. |
| `GET /v2/datasets/{id}/versions/{cv}/data` | Its rows, as a file or as paged JSON. |
| `GET /v2/jobs/{id}` | A build's state and its result or problem. |
| `GET /internal/datasets/records/{id}/members` | The `StatVars` a dataset serves (`records` grant). |
| `GET /internal/datasets/records/{id}/versions/{cv}/inputs` | The inputs of a recorded calculation (`records` grant). |
| `POST /internal/datasets/records/{id}/versions/{cv}/verify` | Computes a stored calculation again and compares it (`verify` grant). It stores nothing. |
| `POST /internal/datasets/operations/{operation_id}/run` | Runs one job. The worker alone serves it, with `DFO_WORKER_SURFACE` on. |

`GET /v/{cv}` and `GET /v/{cv}/data` are the citation links of a version. `v2/openapi.json` has the request and response shapes.

## Modules

| Package | Responsibility |
| :-- | :-- |
| `admission` | Cost estimates, the byte ledger and its prices, caller classes, principals and grants, and daily allowances. |
| `analysis` | Calculations: reading roots, running a tree, storing the frame and its recipe. |
| `doors` | The surface and the worker app. |
| `execution` | The dependencies, the v2 job runners and the replay of a stored calculation. |
| `frames` | Frame layouts, groupby and party-total cuts, move facts. |
| `identities` | Members of a definition, version 1 imports and the id map. |
| `models` | Definitions, options, manifests and recipes. |
| `render` | CSV, Parquet, xlsx and bundle rendering, and retention. |
| `runtime` | Settings, timings, shutdown and delivery logging. |
| `serving` | `builds` builds, publishes, keeps and takes down v2 versions, `operations` stores and dispatches jobs, and `reads` reads stored versions. |
| `versions` | Manifests, and the stores of version records, heads and references. |
| `wire` | Problem codes, warnings, records and the capability version. |

## Async operations and the worker

`POST /v2/datasets/{id}/versions` gives a build it does not finish inline to the worker as a job, a row of `datasets.operation` with a `job_` id (`serving/operations/jobs.py`). It answers `202 Accepted` with a `Location` header, and `GET /v2/jobs/{id}` reads the job. A request for a build that already has a live job of the same dataset and mode joins that job. A new build is refused with a retryable `503 service_unavailable` once `DATASETS_OPERATION_BACKLOG_MAX` (20 by default) builds are live.

The row commits before its Cloud Tasks task is created. A submission has at most one task, named from the job's id and its submission count. When creating the task fails, the next read or join of the job, or the `recover` maintenance task, creates it again under the same name. A claim leases the job for 120 seconds, and each progress write renews the lease. A job whose lease lapses goes back to the queue, or fails once it has used its attempts. The daily `datasets-maintenance age-operations` job fails each unfinished job past `DATASETS_OPERATION_DEADLINE_SECONDS` that no worker is running, and deletes finished jobs last updated more than 30 days ago. [The sync budget and the async worker](../../../docs/datasets-sync-ceiling.md) describes each step.

A dedicated worker process, built from the same image with `DFO_WORKER_SURFACE=1`, mounts a single internal route (`POST /internal/datasets/operations/{operation_id}/run`) that Cloud Tasks dispatches to, verified by Cloud Run IAM plus an app-level OIDC check. It runs v2 jobs (`serving/operations/jobs.py`), whose ids start with `job_`: it claims the job for the submission the task names, runs the entry point for its kind (`execution/v2_jobs.JOB_RUNNERS`), and renews the claim's lease while the run lasts. A task with any other id is for an operation v1 queued. The worker answers it 200 `unsupported` and changes nothing, and `datasets-maintenance age-operations` fails the row once it is past its deadline and deletes it with the other finished rows. The worker process admits one build at a time (`ByteLedger.single`).

A request builds inline when its estimate stays at or under both `DATASETS_SYNC_BUDGET_ROWS` and `DATASETS_SYNC_BUDGET_REQUESTS`. The estimate comes from the coverage index before any network call.

## Retention

Unkept files are in the working bucket and expire. A kept version's files are copied to the pinned bucket and stay until its last holder releases it (`serving/builds/keeping.py`). A file download answers `302` with a link signed for five minutes. The artefact store reuses a signed link for at most one minute (`SIGNED_URL_REUSE_WINDOW`), so a redirect has at least four minutes left.

`datasets.version_record` and `datasets.subject_head` hold the versions recorded for identity version 1 datasets. `serving/reads/` reads them, for saved cards, shares and calculations. `serving/builds/staleness.py` decides when a v2 dataset needs a new version.

A series listed in more than 5,000 places, or in 320,000 bytes of them, answers a request that names no place with its countries (`dfo_data_tools.materialise.reads.default_presence.every_place`). The first process to read such a list records the series in `datasets.capped_place_list`, and every process looks a series up there before it reads its list, so a later build takes the countries at once, as a settled scope. A series whose list shrinks below the cap keeps its countries for up to 60 days after a read last passed the cap, and in a process that already holds the outcome for up to a day more. The daily `age-operations` run reads the list again after 30 days, and deletes the row when another list of the same deployment passed the cap in the same run, since an answer with few places is not proof by itself. A row not renewed for 60 days is ignored, and the next request reads the list. A failed read is not recorded, and nor is a body past the byte cap that does not show an open list of places, such as an HTML page sent with status 200. The lookup has 0.1 seconds: past that, or when the store fails, the request reads the list itself.

## Origin provenance

Each request, and each worker job, binds one origin catalogue build (`ORIGIN_CATALOGUE_URI`, see `deploy/origin-catalogue.md`). Every graph read goes through the origin graph client (`dfo_data_tools.indexes.origin_catalogue.serving.graph`), which drops facets whose provenance the catalogue does not admit.

- A citation source names its `Source` node and its data commons (`dfo`, `base` or `un_system`), from the catalogue's provenance table. Its licence and documentation come from the graph.
- `trace.origin_catalogue_build_id` names the build that admitted the data.
- The warnings `origin_catalogue_stale`, `un_system_unavailable` and `withheld_by_registry` say that the build is more than 14 days old, that the UN System Data Commons refused or failed a read, or that a withheld provenance has the data. When every facet of a request is withheld, the build refuses `excluded_by_registry`.

For a variable that DFO and the base Data Commons both publish, facet selection ranks DFO's facet first when it covers at least as many requested places as the broadest base facet. The [facet policy](../../../docs/datasets-facet-policy.md) has the whole order.

## Trust boundary

`admission/principals.py` admits first-party callers. Each grant opens these routes:

| Grant | Secret | Opens |
| :-- | :-- | :-- |
| `publish` | `DATASETS_FIRST_PARTY_PRINCIPAL` | `POST /internal/search/stated-scope` and the first-party options of an answer. |
| `refresh` | `LIVE_REFRESH_PRINCIPAL` | The other `/internal/search` routes, `/internal/graph` and `/internal/presentation`. |
| `verify` | `VERIFY_PRINCIPAL` | The `verify` record route and the component sample. |
| `records` | `RECORDS_PRINCIPAL` | The `members` and `inputs` record routes. |
| `component_accounts` | None, by service account only | The account operations of components. |
| `pin` | `DATASETS_PIN_FIRST_PARTY_PRINCIPAL` | No route. Its pins spend no caller limit. |

With `DATASETS_PRINCIPAL_SOURCE=secret`, the default, a caller sends its secret in the `DATASETS_PRINCIPAL_HEADER` header. An empty secret grants nothing. With `account`, the caller sends a Google ID token for `DATASETS_SERVICE_TOKEN_AUDIENCE` in `x-dfo-service-token`, and `DATASETS_PRINCIPAL_ACCOUNTS` maps grants to service accounts.

With an audience configured, request logs show `principal_source`, the grants used for authorisation in `principal_grants`, and the account's mapped grants in `principal_account_grants`. The `service_account` field contains the verified email or the status `absent`, `invalid`, or `unavailable`. Set the audience in secret mode to read these before switching to `account`. A certificate fetch outage leaves secret-mode authorisation in place. In account mode, a token that requires unavailable certificates receives a retryable `503 service_unavailable`.

`dfo_data_tools.platform.wire.caller` names the caller each daily allowance counts under: the caller a relay vouches for in `x-dfo-caller`, else a digest of the client address. `datasets.caller_allowance` keeps the counts (`admission/allowance.py`). A write that fails gives its unit back.

## Maintenance

`python -m dfo_apis.maintenance.cli` runs the maintenance tasks, among them `age-operations`, `recover`, `sweep`, `diff-recipes` and `admin takedown`. Its module docstring describes each.

## Configuration

`runtime/config.py` declares every setting, its bounds and the measurements behind its default.

### Optional variables and defaults

| Variable | Type | Default | Description |
| :-- | :-- | :-- | :-- |
| `DATASETS_SYNC_BUDGET_ROWS` | Integer | `100000` | Estimated rows above which a build goes to the worker. |
| `DATASETS_SYNC_BUDGET_REQUESTS` | Integer | `40` | Estimated SDMX requests above which a build goes to the worker. |
| `DATASETS_ASYNC_MAX_ROWS` | Integer | `2000000` | Estimated rows above which a build is refused. |
| `DATASETS_ASYNC_MAX_REQUESTS` | Integer | `800` | Estimated SDMX requests above which a build is refused. |
| `DATASETS_OPERATION_BACKLOG_MAX` | Integer | `20` | Live builds in `datasets.operation` at which a new one is refused `service_unavailable`. |
| `DATASETS_OPERATION_DEADLINE_SECONDS` | Integer | `33000` | Seconds after its dispatch by which one submission of a job must finish. `infra` computes it from the queue's settings. |
| `DATASETS_WORK_MAX_CONCURRENCY` | Integer | `6` | Threads of the work executor. |
| `DATASETS_WORK_OUTSIDE_MAX_CONCURRENCY` | Integer | unset | Work threads open to callers other than Studio. Unset, all but two. |
| `DATASETS_WORK_BACKGROUND_MAX_CONCURRENCY` | Integer | unset | Work threads open to background work, within the outside ones. Unset, at most 2. |
| `DATASETS_ANALYSIS_MAX_NODES` | Integer | `64` | Steps and roots in one analysis tree, derived roots expanded. |
| `DATASETS_ANALYSIS_MAX_ROOT_ROWS` | Integer | `2000000` | Rows an analysis tree's roots have together. |
| `DATASETS_ANALYSIS_MAX_JOIN_ROWS` | Integer | `250000` | Rows a `join` step writes. |
| `DATASETS_ANALYSIS_SUM_SELECTED_CODES` | Boolean | `false` | Whether a sum the planner infers for a root checks only the codes that the filters over it keep. |
| `DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES` | Boolean | `false` | Whether a run that stores its answer refuses a root whose recipe is not at schema version 2. Turn it on only once `reference-gate` passes ([deploy/README.md](../../../deploy/README.md)). |
| `DATASETS_RECIPE_WRITE_FENCE` | Boolean | `false` | Whether a recipe write refuses a version 1 recipe that it cannot bring to version 2. |
| `DATASETS_MINT_MEMBER_MAX_CONCURRENCY` | Integer | `16` | SDMX requests in flight for one build and for the instance. |
| `DATASETS_MATERIALISE_BUDGET_BYTES` | Integer | `1509949440` | Memory the byte ledger admits frames to on an instance. Every holder reserves a price before it reads a frame (`admission/pricing.py`). |
| `DATASETS_MATERIALISE_BUILD_CHARGE_BYTES` | Integer | `503316480` | Memory an inline build reserves. |
| `DATASETS_MATERIALISE_FLAT_CHARGE_BYTES` | Integer | `503316480` | Memory a decode at `DATASETS_FRAME1_DECODE_MAX_BYTES` must fit. |
| `DATASETS_FRAME1_DECODE_MAX_BYTES` | Integer | Derived | The largest frame1 document a serving read decodes. |
| `DATASETS_MATERIALISE_STUDIO_RESERVE_BYTES` | Integer | `503316480` | Bytes of the budget that only Studio conversations may reserve. |
| `DATASETS_MATERIALISE_BACKGROUND_CAP_BYTES` | Integer | `503316480` | Bytes that background work may reserve. |
| `DATASETS_MATERIALISE_WAIT_SECONDS` | Integer | `30` | The longest wait for room in the ledger before a retryable `503`. |
| `DATASET_STORE_POOL_SIZE` | Integer | `10` | Dataset store connections on an instance. |
| `DATASETS_MEMBER_SUBJECT_CEILING` | Integer | `20000` | Graph subjects a member walk reads before it refuses `candidate_window`. |
| `DATASETS_MEMBER_READ_SECONDS` | Float | `60` | Seconds a member walk's graph reads may run. |
| `DATASETS_SDMX_TIMEOUT_SECONDS` | Integer | `90` | Transport timeout of an SDMX call. |
| `DATASETS_DEFINITION_TIMEOUT_SECONDS` | Integer | `120` | Deadline of the label reads of a page of rows and of a component's drawing. |
| `DATASETS_PIN_DAILY_MAX` | Integer | `2500` | New pinned copies a UTC day that shares and components without an account make, a budget all callers share. `0` refuses every one. |
| `DATASETS_PIN_OPEN_DAILY_MAX` | Integer | `2000` | The part of that budget open to callers without the pin grant. |
| `DATASETS_PIN_DAILY_ALLOWANCE` | Integer | `100` | New pinned copies one caller without the pin grant may make a UTC day. A guest's component counts under the guest's address. |
| `DATASETS_SHARE_DAILY_ALLOWANCE` | Integer | `250` | Shares one caller may write a UTC day. Past it a share refuses `allowance_exhausted`. |
| `DATASETS_CARD_DAILY_ALLOWANCE` | Integer | `500` | A daily limit that nothing spends. |
| `DFO_CALLER_PRINCIPAL` | String | Empty | The secret the website sends in `x-dfo-caller-principal` beside `x-dfo-caller`. Empty trusts no `x-dfo-caller`. |
| `DFO_CALLER_HMAC_KEY` | String | Empty | Keys the digest of a caller named by address. It must equal the website's `CALLER_HMAC_KEY`. |
| `DFO_TRUSTED_PROXY_HOPS` | Integer | `0` | `X-Forwarded-For` entries that the proxies in front append after the client's. |
| `DATASETS_PIVOT_MAX_OUTPUT_CELLS` | Integer | `5000000` | Cells a pivot may write. |
| `DATASETS_GROUPBY_FOLD_MAX_ROWS` | Integer | `1192064` | Rows of a frame that a sum may fold. |
| `DATASETS_WORKER_GROUPBY_FOLD_MAX_ROWS` | Integer | `2000000` | The same limit in the worker and the maintenance job. Unset, it follows `DATASETS_ASYNC_MAX_ROWS`, and they refuse to start with it set lower. |
| `DATASETS_PROCESS_IDLE_BYTES` | Integer | `1247805440` | Memory of the worker at idle. It refuses to start when this and its ledger pass the container's limit. |
| `DATASETS_ALLOW_LEDGER_PAST_MEMORY` | Boolean | `false` | Starts the worker past that limit all the same. |
| `DATASETS_GRAPH_TOKEN` | String | Empty | The `x-graph-token` value the graph's firewall takes. |
| `DATASETS_GRAPH_LABEL_TYPE_CACHE_SIZE` | Integer | `50000` | Entries in each of the graph client's label and type caches. `0` turns a cache off. |
| `DATASETS_GRAPH_ARCS_CACHE_SIZE` | Integer | `4096` | Entries in its arcs cache. |
| `DATASETS_GRAPH_OBS_PROPERTIES_CACHE_SIZE` | Integer | `5000` | Entries in its observation-properties cache. |
| `DATASETS_GRAPH_OBS_CACHE_SIZE` | Integer | `512` | Entries in its observation cache. |
| `DATASETS_PRINCIPAL_HEADER` | String | `x-dfo-principal` | The header a first-party caller sends its secret in. |
| `DFO_SITE_DATASET_LINKS` | Boolean | `false` | Adds the website's `/data?spec=<spec_id>&v=<content_version>` page to the bundle of a definition that the website can open. |

The secrets of [the trust boundary](#trust-boundary) are empty by default.

### Required deployment variables

| Variable | Description |
| :-- | :-- |
| `DATASETS_GRAPH_BASE_URL` | The Data Commons graph API. |
| `DATASETS_SDMX_BASE_URL` | The SDMX API. |
| `DATASETS_ARTIFACT_BUCKET_WORKING` | The bucket of unkept files. |
| `DATASETS_ARTIFACT_BUCKET_PINNED` | The bucket of kept files. |
| `DFO_PUBLIC_SITE_URL` | The public website origin, such as `https://developmentfinance.org`, which bundle links are built on. A value with a path, query or fragment is refused. |
| `GRAPH_RELEASE_URI` | Base URI of the published graph release (`gs://` or `file://`). A missing or unopenable release fails startup. See `deploy/graph-release.md`. |
| `ORIGIN_CATALOGUE_URI` | Base URI of the published origin catalogue. |
| `DFO_WORKER_URL` | The worker's base URL, the audience of the Cloud Tasks token. |
| `DFO_WORKER_INVOKER_SERVICE_ACCOUNT` | The service account the worker's route accepts. |
| `DFO_TASKS_QUEUE` | The Cloud Tasks queue that jobs go to. |
| `DFO_TASKS_BACKGROUND_QUEUE` | Optional. The queue of builds asked at `"priority": "background"`, and of an anonymous caller's worker builds. Unset, they go to `DFO_TASKS_QUEUE`. |
