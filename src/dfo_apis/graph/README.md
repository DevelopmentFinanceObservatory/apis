# Graph

`dfo_apis.graph` reads Data Commons Platform (DCP) graphs and the tables DFO keeps beside them. It resolves free text to graph nodes, describes nodes, lists what belongs to a node, assembles a source's documentation, and builds the deployment's schema with a check for candidate `StatVar` definitions.

The Graph surface (`app.graph_surface`) loads the dependencies in its lifespan and serves no route. `dfo_apis.v2.graph` serves `/v2/graph` and `/internal/graph` from the `GraphDepsCell` that the lifespan fills. `DFO_GRAPH_SURFACE=1` mounts them. The surface then needs `GRAPH_DCP_BASE_URL`, `GRAPH_RELEASE_URI` and `ORIGIN_CATALOGUE_URI`, and a missing or unreadable release or catalogue fails startup. The other `GRAPH_*` settings and their defaults are in `config.py`.

## Decisions

- **Only a named entity resolves.** A listed name, alias or code resolves. A spelling correction ("Lagos" to Laos) answers `not_found` with a near match, because a silent correction answers about the wrong place.
- **One resolver per process.** Graph and Search share it, and each match is confirmed in the graph.
- **Membership comes from the published policy.** Group and region members never come from graph containment, and a group or region opens with or without a graph node.
- **Resolve and node reads classify alike.** Both use `entity_resolution.kinds.classify`.
- **Unknown values are visible.** A value that cannot be known is `null` with its member path in `gaps`.
- **DCP reads are refused when workers are full.** A running read keeps its worker after its request times out, so queueing would pile requests behind slow reads. Slow work such as schema checks and node views has separate executors.
- **Schema bodies are byte-stable.** Each is encoded once in model field order, so two builds of one graph give the same `ETag`. A refusal that would recur, such as a listing past its cap, is cached briefly so that a lasting fault does not cost one build per request.

## Traps

- The code index records indicators by dataset. A Provenance that belongs to a declared dataset has no indicator list, and the refusal names the dataset that has it.
- A `page_token` is bound to its walk and, for some lists, to the build, so a client restarts the walk after a swap.
- `POST /internal/graph/schema/check` may check fewer rows than it was sent. The caller sends the rest when `rows_checked` is short.

## Warm startup

Warm startup is off by default. `DFO_WARM_BEFORE_READY=true` adds `GET /readyz`, and Graph then loads its prepared documents before the service is ready and before a release or catalogue swap. The release job and the origin catalogue job publish those documents under `GRAPH_RELEASE_URI/graph-documents-v1/` when `DFO_PUBLISH_DOCUMENTS=true`. Terraform sets both through `warm_before_ready` and `graph_publish_documents`, and the infra repository's `infra/dfo-dev/apis/README.md` has the rehearsal.

To turn it on:

1. With both pointers present (graph release and origin catalogue), apply the planner grants with publishing off. Deploy the API image and both jobs with warm startup off, with the same mixer URL and UN settings.
2. Enable `graph_publish_documents`. Wait for release, catalogue and candidate executions started under the old configuration to finish. Run `python -m dfo_data_tools.release.jobs.verify` on the release job.
3. Run `python -m dfo_apis.graph.release_documents --current` with the release job's environment to prepare the existing pair.
4. Publish a catalogue built with the same source registry as the image. A different registry digest forces a cold rebuild of source filters, and preparing the same pair again does not replace the bundle.
5. Set `DFO_STARTUP_TIMINGS=true` and time a staged revision with no traffic, from creation until `/readyz` answers. Enable `warm_before_ready` only if the slowest start is safely below the 240 second probe budget.

- **A ready probe can hide a cold start.** With `DFO_WARM_COLD_FALLBACK=true` a failed warm-up logs a warning and the service starts cold, so schema routes can answer 503 `schema_building`. Read the warnings before accepting a rehearsal.
- **Documents need separate retention** while the releases they belong to can still serve.
- **Before pinning an older release,** check that it has a document for the current catalogue, or disable warm startup first.
- **To back out,** restore the previous probe and revision, then disable `graph_publish_documents` on both jobs. For a format change, disable warm startup and publishing, deploy the compatible producers, update `graph_reader_formats` and repeat the steps.
