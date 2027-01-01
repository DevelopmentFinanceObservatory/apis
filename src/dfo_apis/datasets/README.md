# Datasets

`dfo_apis.datasets` turns a definition into a stored version: it reads the observations of the definition's members over SDMX, builds the frame, writes its files and records the version. It also computes derived datasets over stored versions.

The package serves no public route. `doors.surface.datasets_surface` opens the stores, the graph and SDMX clients and the byte ledger, and the `/v2` routes in `dfo_apis.v2` use them. `contract/v2/openapi.yaml` states what those routes do. `doors.worker` is a second app, built from the same image, that runs queued builds.

## Decisions

### Which source a dataset uses

- **One whole facet serves a dataset.** A facet is one combination of provenance, measurement method and unit. An axis the caller leaves open takes the value of the facet that ranks first, and all open axes take theirs from that same facet. Choosing each axis alone could give a combination that no observation has, and so an empty dataset.
- **A default method the graph declares comes before the ranking.** An indicator declares it with a `defaultMeasurementMethod` arc, and it applies when a candidate has that method. Provenance and unit have no such arc. A bound axis overrides both the declaration and the ranking.
- **An absent method or unit is a value.** When the chosen facet has no method or unit, the selection records `null` and keeps only rows whose cell is empty. Leaving the axis out would let rows of another facet in. A facet without a provenance is refused, since a served figure must cite a source. A caller cannot bind an axis to "absent".
- **Breadth ranks before depth.** A request for Kenya and Ghana gets the source with data for both, even if another has a longer series for Kenya. DFO's facet leads the base Data Commons one only when it covers at least as many of the requested places.
- **A tie that only an unread fact can break is refused.** For one place, a tie is broken by how many places each facet covers across the whole variable. If that read fails, a build refuses, because it would store the choice. Search answers from the remaining steps and marks the answer degraded.
- **One dataset has one cadence.** A source can publish a series by year and by quarter under the same provenance and unit. The period of the facet that ranks first is the only one fetched, and a group uses the period that most of its members have. A member with data at another period only is left out with a `coverage_below_scope` warning. No axis lets a caller ask for a cadence.
- **An open-ended window ends this year.** "Since 2016" means recorded data, so a later projection neither leads nor appears. The stored definition keeps its open end, so its version can change when the year does.
- **No named place means the variable's default place scope.** `dfo_data_tools.materialise.reads.place_scope` gives it to Search and to builds alike, so an answer and its dataset cover the same places. The scope depends on the one indicator, so a member of a group has the rows it would have alone. A variable with more than 5,000 places gets its countries, and `datasets.capped_place_list` remembers it. Empty that table when you raise `MAX_EVERY_PLACE`, since a row does not record the limit it passed.
- **An empty dataset is stored only on proof.** If a UN read failed, a named place was refused, or the check for withheld sources did not finish, the build refuses and can be retried. If the origin catalogue withholds every source, it refuses `excluded_by_registry`.

The ranking is in `dfo_data_tools.materialise.facets.facets`. After the bound axes and the declared method narrow the candidates, it compares:

1. Whether the facet has a point in the window. A projection counts only when the window includes `projected`.
1. DFO before base, under the coverage condition above.
1. The places, or provider and recipient pairs, with a point in the window.
1. The window years its span covers.
1. Its number of observations, then its latest date.
1. For one place only, the places it covers across the whole variable.
1. Estimated and provisional facets last, then the ids, so that the order is total. An unstable order would change `content_version` with no change in the data.

### Builds and jobs

- **The cost is estimated before any network call.** The coverage index gives the rows and SDMX requests of a build. Within both `DATASETS_SYNC_BUDGET_*` limits it runs inline, up to the `DATASETS_ASYNC_MAX_*` limits it becomes a job, and above them it is refused. An indicator the index lacks has no price, so a build with more than 700 of them is refused. The fetch then stops past a limit set from the estimate, with a margin.
- **A frame is priced before it is read.** Every frame reserves its peak memory from one byte ledger (`admission/ledger.py`, `admission/pricing.py`), and a reservation never grows. Waits for the graph, a record or a lock happen outside a reservation, except for the reads of a build and the labels a render adds. Studio conversations have a reserve that no other caller can take.
- **The job row commits before its Cloud Tasks task is created.** No database lock spans that call, and the task's name makes a repeated create harmless. If creating it fails, the next read or join of the job tries again. The `recover` maintenance task, which `infra` schedules every five minutes, is the fallback for lost tasks, unfinished keeps and file jobs. It needs `cloudtasks.tasks.get` on both queues.
- **A claim is a lease, and its attempt number is a fence.** A worker that lost its lease cannot write. The queue must wait longer than the 120-second lease between deliveries, so that the retry of a dead worker finds the lease ended.
- **A build that leaves the head in place delays the next by 15 minutes** (`SCOPE_RETRY`), so that one that can never succeed is not tried on every request.

### Storage

- **Locks have one order.** The retention lock comes first (only a share slot's lock precedes it), then component and settlement rows, then version rows in id order, then dataset rows. A build job's row is locked before version rows and a file job's row after them, as takedown does. No object is read or written under the retention lock.
- **No write overwrites a file.** An attempt registers its file names, then writes under a prefix that no other attempt uses. Takedown puts a tombstone on every registered name, so a late upload fails.
- **Working objects outlive their rows.** A version that nothing keeps expires after 30 days, and the working bucket's lifecycle rule in `infra` must match `WORKING_LIFECYCLE_AGE`, 31 days. Keeping a version copies its files to the pinned bucket, where they stay until the last `hold` row on it ends.
- **One rule refuses a build after a takedown.** `serving/builds/admission.build_refusal` is asked early to save work and again under publication's locks, which decides.
- **Cells and files have format names.** Change `RENDER_FORMAT` with any change to the cells of a frame-layout file, `SUM_RULE` with any change to how amounts are summed, and keep the replaced value in the matching `KNOWN_*` tuple, since stored recipes name it. Change `DATA_LAYOUT_VERSION` with the columns or cells of a bare file and `BUNDLE_LAYOUT_VERSION` with the contents of a bundle. New columns in the frame layout need a new `FRAME_LAYOUT` value.
- **An analysis frame has two names.** `analysis/roots/frame_refs.py` names it for this service, and `frames/frame_name.py` gives the name that `ai` derives for the same file, which must match its code. Join the services on the dataset version, not on the frame's name.

## First-party callers

A first-party caller sends a Google ID token in `x-dfo-service-token`. `DATASETS_PRINCIPAL_ACCOUNTS` lists the service accounts of each grant, and the contract states the grant of each `/internal/` operation it lists.

| Grant | Opens |
| :-- | :-- |
| `publish` | `POST /internal/search/stated-scope` and the first-party options of an answer. |
| `refresh` | The other `/internal/search` routes, `/internal/graph` and `/internal/presentation`. |
| `verify` | The `verify` record route and the component sample. |
| `records` | The `members` and `inputs` record routes. |
| `component_accounts` | The account operations of components and the use of API keys. |
| `pin` | Nothing. |

A missing or invalid token answers `401` on these routes, and an account without the grant `403`. When Google's certificates cannot be read, the answer is a retryable `503`. An account with any grant but `records` is a first-party caller on `/v2`.

## The worker

Setting `DFO_WORKER_SURFACE=1` starts the worker app, which serves `POST /internal/datasets/operations/{operation_id}/run` alone. Cloud Run IAM keeps other callers out, and the app checks the task's OIDC token as a second layer. It runs one build at a time, so deploy it at concurrency 1. Before it claims a job it swaps to a newer graph release or origin catalogue.

Cloud Tasks retries every answer outside 2xx. The worker answers 200 for a task of a job kind it does not know, or of an operation that version 1 queued, and runs nothing. A job of an unknown kind stays in its queue for a newer image, and `datasets-maintenance age-operations` removes the old operations.

`DFO_TASKS_BACKGROUND_QUEUE` names a second queue, with one concurrent dispatch, for builds asked at `"priority": "background"` and for an anonymous caller's builds. Unset, they go to `DFO_TASKS_QUEUE`.

`python -m dfo_apis.maintenance.cli` runs the maintenance tasks, and its module docstring describes each.

## Configuration

`runtime/config.py` declares every setting with its bounds. `.env.example` explains the ledger, fold and decode limits, the daily limits on kept versions and shares, the settings that name a caller, and the store connection. The remaining optional settings are:

| Variable | Default | Effect |
| :-- | :-- | :-- |
| `DATASETS_SYNC_BUDGET_ROWS`, `DATASETS_SYNC_BUDGET_REQUESTS` | `100000`, `40` | Estimates above which a build becomes a job. |
| `DATASETS_ASYNC_MAX_ROWS`, `DATASETS_ASYNC_MAX_REQUESTS` | `2000000`, `800` | Estimates above which a build is refused. More rows need more worker memory (`DATASETS_WORKER_GROUPBY_FOLD_MAX_ROWS` in `.env.example`). |
| `DATASETS_OPERATION_BACKLOG_MAX` | `20` | Live builds at which a new one is refused with a retryable `503`. |
| `DATASETS_OPERATION_DEADLINE_SECONDS` | `33000` | Seconds one submission of a job has. It must cover a wait behind a full backlog with every retry, so `infra` computes it from the queue's settings. |
| `DATASETS_MINT_MEMBER_MAX_CONCURRENCY` | `16` | SDMX requests in flight, for one build and for the instance. |
| `DATASETS_SDMX_TIMEOUT_SECONDS` | `90` | Timeout of one SDMX call. The request's deadline applies when it is sooner. |
| `DATASETS_MEMBER_SUBJECT_CEILING`, `DATASETS_MEMBER_READ_SECONDS` | `20000`, `60` | Graph subjects and seconds allowed to list a definition's members. |
| `DATASETS_ANALYSIS_MAX_NODES`, `DATASETS_ANALYSIS_MAX_ROOT_ROWS`, `DATASETS_ANALYSIS_MAX_JOIN_ROWS` | `64`, `2000000`, `250000` | Steps, input rows and joined rows allowed in a calculation. |
| `DATASETS_ANALYSIS_SUM_SELECTED_CODES` | `false` | A sum checks only the codes its filters keep. Turn it on once every serving revision reads `groupby.codes`, and off before a rollback below that. |
| `DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES`, `DATASETS_RECIPE_WRITE_FENCE` | `false` | Not read by this image. The deployed environment sets them for other images ([deploy/README.md](../../../deploy/README.md)). |
| `DATASETS_GRAPH_LABEL_TYPE_CACHE_SIZE`, `DATASETS_GRAPH_ARCS_CACHE_SIZE`, `DATASETS_GRAPH_OBS_PROPERTIES_CACHE_SIZE`, `DATASETS_GRAPH_OBS_CACHE_SIZE` | `50000`, `4096`, `5000`, `512` | Entries in each cache of the graph client. |
| `DFO_SITE_DATASET_LINKS` | `false` | Selects stored bundles, so it must equal the value they were stored under. |

### Required deployment variables

| Variable | Description |
| :-- | :-- |
| `DATASETS_GRAPH_BASE_URL`, `DATASETS_SDMX_BASE_URL` | The Data Commons graph API and the SDMX API. |
| `DATASETS_ARTIFACT_BUCKET_WORKING`, `DATASETS_ARTIFACT_BUCKET_PINNED` | The buckets of unkept and kept files. |
| `DFO_PUBLIC_SITE_URL` | The website's origin, such as `https://developmentfinance.org`, for the links in bundles. A path, query or fragment is refused. |
| `GRAPH_RELEASE_URI` | The published [graph release](../../../deploy/graph-release.md) (`gs://` or `file://`). |
| `ORIGIN_CATALOGUE_URI` | The published [origin catalogue](../../../deploy/origin-catalogue.md). |
| `DFO_WORKER_URL`, `DFO_WORKER_INVOKER_SERVICE_ACCOUNT` | The worker's base URL, which is the audience of a task's token, and the account the worker accepts. |
| `DFO_TASKS_QUEUE` | The full resource name of the Cloud Tasks queue. The API and the worker both create tasks, so each needs the queue's enqueuer role and `iam.serviceAccountUser` on the invoker account. |
