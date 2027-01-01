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

### Optional variables and defaults

| Variable | Type | Default | Description |
| :-- | :-- | :-- | :-- |
| `DATASETS_SYNC_BUDGET_ROWS` | Integer | `100000` | Estimated rows above which a build goes to the worker. |
| `DATASETS_SYNC_BUDGET_REQUESTS` | Integer | `40` | Estimated SDMX requests above which a build goes to the worker. |
| `DATASETS_ASYNC_MAX_ROWS` | Integer | `2000000` | Estimated rows above which a build is refused. |
| `DATASETS_ASYNC_MAX_REQUESTS` | Integer | `800` | Estimated SDMX requests above which a build is refused. |
| `DATASETS_OPERATION_BACKLOG_MAX` | Integer | `20` | Live builds in `datasets.operation` at which a new one is refused `service_unavailable`. |
| `DATASETS_OPERATION_DEADLINE_SECONDS` | Integer | `33000` | Seconds after its dispatch by which one submission of a job must finish. `infra` computes it from the queue's settings. |
| `DATASETS_ANALYSIS_MAX_NODES` | Integer | `64` | Steps and roots in one analysis tree, derived roots expanded. |
| `DATASETS_ANALYSIS_MAX_ROOT_ROWS` | Integer | `2000000` | Rows an analysis tree's roots have together. |
| `DATASETS_ANALYSIS_MAX_JOIN_ROWS` | Integer | `250000` | Rows a `join` step writes. |
| `DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES` | Boolean | `false` | Read by nothing. The deployed environment sets it for an image that stores analysis answers ([deploy/README.md](../../../deploy/README.md)). |
| `DATASETS_RECIPE_WRITE_FENCE` | Boolean | `false` | Read by nothing. The deployed environment sets it for an image that writes recipes. |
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
| `DATASETS_SERVICE_TOKEN_AUDIENCE` | String | Empty | The audience of the ID token a calling service sends, this API's Cloud Run service URL. Empty, no caller holds a grant. |
| `DATASETS_PRINCIPAL_ACCOUNTS` | JSON object | `{}` | Each grant's list of service account addresses, in lower case. Any other text stops the service from starting. |
| `DFO_SITE_DATASET_LINKS` | Boolean | `false` | Part of the rendition token that selects a stored bundle. It must equal the value those bundles were stored under. |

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
