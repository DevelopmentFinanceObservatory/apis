# Graph

`dfo_apis.graph` reads Data Commons Platform (DCP) graphs and the tables DFO maintains alongside them. It resolves free text to graph nodes, describes any node the graph has under one envelope per kind, lists what belongs to a node, assembles a source's documentation, and builds the deployment's schema with a check for candidate `StatVar` definitions.

The Graph surface (`app.graph_surface`) loads the dependencies during its lifespan and serves no route. `dfo_apis.v2.graph` serves the routes and reads the dependencies from the `GraphDepsCell` the lifespan fills.

## Warm startup

All settings default to off. `DFO_STARTUP_TIMINGS=true` logs
`apis_surface_started` with the surface name and elapsed milliseconds for
each lifespan entry. `DFO_WARM_BEFORE_READY=true` adds the internal
`GET /readyz` probe. It answers 200 only while the whole API lifespan is
active. Search builds the resolver on a thread and waits for the first
skills index. Graph loads its schema, validation lookup, usage documents,
UN terms, and variables before serving and before release or catalogue swaps.

1. Bootstrap the graph release and origin catalogue with both pointers present.
   Apply the planner grants with publishing off before enabling the checks.
   Deploy the new API image and both scheduled jobs with warm startup off.
   Match the API's mixer URL and UN settings in both jobs. Set
   `graph_publish_documents` in Terraform to supply `DFO_PUBLISH_DOCUMENTS=true`,
   the two bucket roots, and job permissions. The existing job commands load
   the installed application hooks, including on deploy retries. Wait for
   release, scheduled catalogue and candidate executions started under the
   old configuration to finish. Execute `python -m dfo_data_tools.release.jobs.verify`
   on the release job with publishing enabled to check the reader versions
   against Terraform before preparing the pair. Both producers and the
   catalogue candidate also check the pins before building.
2. Run `python -m dfo_apis.graph.release_documents --current` with the
   release job's environment to prepare the existing pair. Subsequent
   catalogue publications stage immutable uploads and build the bundle
   before taking the release lease. Under the lease, the job rechecks the
   release and mixer, writes the bundle and checks lease ownership before
   committing the catalogue pointer. Both producers write a compressed file
   under `GRAPH_RELEASE_URI/graph-documents-v1/` and then publish its key
   in `refs/{release_id}/{build_id}/{variant}.json` under that directory.
   The variant is `un` or `base`. Only then can the input pointer advance.
   These files need separate retention while the corresponding releases can
   still serve. During a UN outage the catalogue publisher can leave the
   UN terms cache empty. The terms endpoint retries on demand. The release
   publisher retains its dependency backoff.
3. Measure startup first using `DFO_STARTUP_TIMINGS`. Include container
   provisioning and the time until `/readyz` responds on a staged revision.
   Check the slowest starts against the 240-second probe budget before
   routing traffic. Follow the zero-traffic rehearsal and cleanup in
   `infra/dfo-dev/apis/README.md`. Surface timings alone omit provisioning.

   Terraform sets `DFO_WARM_COLD_FALLBACK=true`. The service still needs
   valid configuration and the core release and catalogue. A failed
   skills warmup leaves the background retry running. Graph gives the
   Admin poll ten seconds to confirm the mixer and limits the entire
   optional Graph startup wait to 45 seconds. Skills can also wait up to
   45 seconds. Both waits end by 180 seconds from service composition. A changed
   or unknown revision, invalid bundle or failed read logs a warning and
   leaves the service to build its caches cold. A cache failure during
   a swap also allows cold reads. The probe can succeed while schema
   requests return `schema_building` 503s. Inspect the warnings before
   accepting a rehearsal.

   The bundle identifies the source registry packaged in the publisher
   image. An absent or different digest forces a cold rebuild of source
   filters. Backfilling the same immutable pair cannot replace that bundle.
   Publish the new catalogue with the matching registry before rehearsing.

   A release swap refreshes the catalogue and mixer, downloads the bundle
   and decodes the variables table before draining Datasets requests.
   The guarded phase builds the release views and validates the staged
   data against them. A concurrent catalogue change can delay the release
   until the next recheck. Check peak memory and latency during swaps.

   Each schema and usage cache entry includes the bound catalogue build in
   its key. A catalogue swap preserves the prepared entries. A mixer
   revision change clears them.
4. Before pinning an older release, verify it has a document for the current
   catalogue or disable warm startup first. To back out, restore the previous probe and revision, then disable
   `graph_publish_documents` on both jobs. The published files leave release ids intact.

## Routes

`src/dfo_apis/v2/openapi.json` describes the `/v2` routes.

| Route | What this package reads for it |
| :-- | :-- |
| `GET /v2/graph/node?id=` | `operations.node.build_node_batch`, up to 50 ids |
| `GET /v2/graph/node?name=` | `operations.resolve.run_resolve`, up to 25 names |
| `GET /v2/graph/node?kind=` | One kind's listing: `operations.variables` for `indicator`, `code_roots` and `membership_roots` in `operations.members` for `code`, `group` and `place`, `operations.sources` for `source`, the schema terms for `class` and `property`, and the code index's parties for `organisation` |
| `GET /v2/graph/node?kind=indicator&format=parquet` | The Parquet file of every indicator (`nodes.variables_table`), as a redirect to a signed URL |
| `GET /v2/graph/node/detail?id=` | One node, with the coverage of an indicator, the documentation of a source, Dataset or Provenance, and the schema neighbours of a Class or Property |
| `GET /v2/graph/node/members?id=&relation=` | `operations.members.read_members_page`, or `Variables.at_place` for the indicators of a place |
| `GET /internal/graph/nodes?id=` | The batch, with each node's typed detail |
| `GET /internal/graph/names?name=` | Names, with the resolver's full result and near matches |
| `GET /internal/graph/codes?code_system=&name=` | Names within one code system |
| `GET /internal/graph/schema` | The schema document |
| `GET /internal/graph/schema/terms`, `GET /internal/graph/schema/terms/un_system` | The Classes and Properties of the DFO graph, and those the UN System Data Commons declares |
| `GET /internal/graph/schema/usage`, and `/base` and `/un_system` under it | How each Provenance uses the model, for DFO, base Data Commons and the UN System |
| `GET /internal/graph/schema/node?id=` | One node and its schema neighbours |
| `GET /internal/graph/schema/search?q=&base=&un=` | The nodes a search box query reaches |
| `POST /internal/graph/schema/check` | The faults in candidate `StatVar` definitions |

The `/internal/graph` routes admit a principal with the `refresh` grant and answer `Cache-Control: no-store`. A `/v2/graph` answer has a strong `ETag` and may be stored by a shared cache for 60 seconds, or is `no-store` when a read it needed failed or was cut short.

## Components

### Resolving names

`operations.resolve` maps the shared `EntityResolver` (`dfo_data_tools.indexes.entity_resolution`) to graph references. The process has one resolver, which Search shares. It matches with `resolvekit` on one worker thread, over its country-level geo modules and a pack of the served graph release's entity records, then confirms each match in the graph.

A result is `resolved`, `ambiguous`, `not_found`, or `not_held` when the resolver named an entity this graph has no node for. Only an entity the text names resolves, by a listed name, alias or code. A spelling-corrected match ("Lagos" to Laos) is `not_found`, with the corrected name as a near match. A text that resolves to nothing is retried without a leading "the" and trailing punctuation, and then without opening words that ask for each member of a set ("every country in Africa"). The last resort is the graph's own `name` and `alternateName` values. `dfo_data_tools.indexes.entity_resolution.resolver` gives the rules.

### Groups and regions

The membership policy (`dfo_data_tools.indexes.entity_resolution.pack.membership`) lists the members of groups such as the G7 and of continents and subregions. The lifespan publishes it as `NODE_MEMBERSHIP_SLOT`. A group or region opens with or without a graph node. A listing follows one projection, `countries` by default. Some groups date their members and accept `as_of`. Regions are undated.

### Nodes

Every node is one envelope with a block named for its kind (`nodes.node_models`). `wire.kinds` lists the kinds, and `dfo_data_tools.indexes.entity_resolution.kinds.classify` chooses one from the membership policy, the node's `typeOf` and the code index, so resolve and a node read agree. `/v2` folds these kinds into the eight its `kind` parameter names and `other`. A value that cannot be known is `null` and its member path is in `gaps`.

Reads take a fixed list of properties (`operations.node.ALLOWLIST`), which leaves out large ones such as polygon geometries. An indicator also has its `definition` (`nodes.card_definition`) and its `availability` (`nodes.availability`), which says where DFO has observations of it.

### Members

`operations.members` lists codes, child codes, group and region members, a source's Datasets, and the indicators of a Dataset or Provenance, each from one in-process table. The code index records indicators by dataset, so a Provenance that belongs to a declared dataset has no list and the refusal names the dataset that does. Pages use a cursor bound to the walk and the builds it reads (`wire.cursor`).

### Source documentation

`operations.sources` serves the document `dfo_data_tools.materialise.reads.provenance_doc` rolls up from a Dataset's Provenance children. The module gives the roll-up rules. Four Markdown documents on a sole child Provenance fill the transformation log, version history, methodology and data notes, and one that cannot be parsed is reported in `document_errors`. Currencies and granularity come from the bound release's coverage index on each response.

`build_source_catalogue` lists DFO's sources, the base Data Commons sources and the UN agencies with the Datasets and Provenances the origin catalogue admits, and the Provenances the registry excludes with the reason.

### Indicators

`operations.variables` builds the list of every indicator Search serves, once per set of builds, with its Parquet file. A cursor from one build is refused under another, and the client restarts the walk.

### Schema

`operations.schema` builds and caches the schema document, the terms, the usage bodies and the node views, and its docstring gives each cache's key, lifetime and refusals. `schema.schema_document` builds the document, `schema.schema_check` finds the faults in candidate rows, `schema.node_view` builds a node's neighbours, and `operations.schema_search` runs the search.

A check takes up to 2,000 rows and reads up to 200 ids. It answers `rows_checked`, and the caller sends the rest of the rows when that is fewer than it sent.

### DCP reads

Graph reads run on one bounded thread pool (`DcpReadExecutor`), which admits one read per worker and refuses the next at once. A running read keeps its worker until it returns, even after its request has timed out. Schema checks, node views, UN terms, usage bodies and most schema search reads have their own executors, and facet profiles run on the process's shared cache (`dfo_data_tools.materialise.facets.shared_profiles`).

The executor logs a WARNING when its workers fill (`thread pool graph-dcp saturated`). A wait for a worker over 1 s or an upstream response over 2 s also logs at WARNING. Other waits and responses log at DEBUG, on the `dfo_apis.graph` and `dfo_data_tools.datacommons.graph` loggers.

## Configuration

| Variable | Default | Description |
| :-- | :-- | :-- |
| `DFO_GRAPH_SURFACE` | `false` | Loads the Graph surface (`1` or `true`). |
| `DFO_V2_MOUNT_GRAPH` | `false` | Mounts the `/v2/graph` and `/internal/graph` routes, which need the Graph surface. |
| `GRAPH_DCP_BASE_URL` | Required with the surface on | Base URL of the DCP instance. Its SDMX availability is read under the same root. |
| `GRAPH_DCP_TOKEN` | Empty | Access token sent to DCP and its SDMX root as `x-graph-token`. |
| `GRAPH_NODE_POOL_SIZE` | `4` | Workers of the DCP-read executor. |
| `GRAPH_RESOLVE_TIMEOUT_SECONDS` | `30` | Deadline of a name lookup. |
| `GRAPH_NODE_TIMEOUT_SECONDS` | `10` | Deadline of a node, kind listing, detail or members request, and of a wait for a schema, terms, usage or node view build. |
| `GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS` | `30` | Deadline of `POST /internal/graph/schema/check`, with its wait for the schema build. |
| `GRAPH_PROVENANCE_DOC_CACHE_SIZE` | `512` | Most source documents kept at once. |
| `GRAPH_NODE_ENTRY_CACHE_SIZE` | `2048` | Most built node envelopes kept at once. |
| `GRAPH_SDMX_TIMEOUT_SECONDS` | `30` | HTTP timeout of the UN deployment's SDMX client. |
| `UN_GRAPH_BASE_URL` | UN System Data Commons | API root for `undata/` dcids, shared with every surface and the origin catalogue job. |
| `GRAPH_RELEASE_URI` | Required | Graph release root. A missing or unreadable release fails startup. |
| `ORIGIN_CATALOGUE_URI` | Required | Origin catalogue root. A missing or unreadable catalogue fails startup. |

## Failures

The operations raise exceptions and `dfo_apis.v2.graph` answers them as RFC 9457 problems.

| Code | Status | When |
| :-- | :-- | :-- |
| `request_invalid` | 400 | A malformed parameter, a relation the node lacks, `as_of` on an undated membership, or a `page_token` from another walk or build |
| `not_found` | 404 | No node for the id. On the schema routes the cause is `node_not_held`, or `origin_not_served` when the deployment does not serve the UN origin |
| `internal_error` | 500 | A schema build refused for a truncated listing or no DFO node, or a node view with the cause `node_view_too_large` or `graph_not_advancing` |
| `upstream_error` | 502 | The graph answered a 4xx |
| `service_unavailable` | 503 | Every worker is busy, the graph could not be read, or a dependency is not loaded. The schema routes give the cause `schema_building`, `check_busy`, `upstream_rate_limited` or `listing_incomplete`, with `Retry-After` |
| `deadline_exceeded` | 504 | The request or a build passed its deadline |
