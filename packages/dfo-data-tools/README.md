# dfo-data-tools

`dfo-data-tools` provides dataset materialisation pipelines, Data Commons SDMX integration, Statistical Variable member enumeration, presentation assembly primitives, and shared platform wire structures.

Application services, storage persistence adapters, and HTTP route handlers reside in the repository root packages. `dfo-data-tools` contains domain logic, protocol clients, and wire models.

## Modules

| Subpackage                   | Responsibility                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dfo_data_tools.platform`    | Shared wire protocol definitions (`wire`: RFC 9457 problem details, error code catalogues and validation diagnostics), request trace propagation (`telemetry`), declared vocabulary (`vocabulary`), artifact publication (`publication`) and process-wide graph generation tracking (`generation`). Optional ASGI application bootstrapping resides in `dfo_data_tools.platform.web.app`.                                                                     |
| `dfo_data_tools.datacommons` | Clients for the Data Commons mixer: `sdmx` is a typed, read-only client for the SDMX REST endpoints (`/data`, `/availability`), and `graph` holds `GraphClient` for the `/v2/node`, `/v2/observation` and `/v2/resolve` endpoints, shared by `dfo_data_tools.materialise`, `graph_api`, `datasets_api`, `presentation_api` and `search.engine`. `GraphClient` satisfies `dfo_data_tools.materialise.reads.graph.GraphReader` directly.                        |
| `dfo_data_tools.indexes`     | The in-memory indexes the services read: `code_index` (classification codes and the StatVars they constrain, from a graph release's code index document), `statvar_members` (member enumeration from structural 5-tuples and slot bindings), `entity_resolution` (free text to a graph-confirmed dcid and kind), `series_coverage` (the coverage index), `skills_index` (`AgentSkill` nodes), `origin_catalogue`, `source_facts`, `unit_words` and `binding`. |
| `dfo_data_tools.materialise` | Builds `dfo_frame_grammar.Frame` objects from SDMX observations and graph metadata, mints content versions, reshapes frame layouts, computes summary statistics, and exports distribution formats.                                                                                                                                                                                                                                                            |
| `dfo_data_tools.description` | Descriptions of dataset versions, computed results and cards: the record's facts and evidence (`records`), the vocabulary a description is worded from (`words`) and the composer that joins them (`text`).                                                                                                                                                                                                                                                   |
| `dfo_data_tools.assembler`   | Visual presentation assembler that resolves component intents against frame schemas, validates catalogue constraints, performs data binding, and mints stable series identifiers.                                                                                                                                                                                                                                                                             |
| `dfo_data_tools.release`     | The graph release: its format (`format`), the parts a release holds (`parts`), the jobs that build, verify and rebuild it (`jobs`) and the service that serves it (`serving`).                                                                                                                                                                                                                                                                                |

## Graph Generation

Every graph-derived cache in this repo keys its entries on a `dfo_data_tools.platform.generation.stamp.GenerationStamp`, captured once before computing an entry. The stamp's `key` is the Cloud Run service's current serving revision (its `trafficStatuses`, joined with `+` when more than one carries live traffic), or the literal string `"unknown"` when that revision cannot be read. The stamp's `max_age_s` sets that entry's lifetime: `GRAPH_CACHE_MAX_AGE_SECONDS` (default and maximum 86400, 24h, the lifetime of a UN read) while the generation is known, `GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS` (default 3600, 1h) while it is unknown. A token change clears every cache registered against the shared `GraphGeneration` provider exactly once. An unreadable token degrades to the short-lived unknown generation, and the request is still served, under a tighter cache lifetime, when the Admin API is unreachable or misconfigured.

`DFO_GRAPH_GENERATION_SERVICE` names the Cloud Run service (`projects/<p>/locations/<r>/services/<s>`) read through the Cloud Run Admin API v2. `DFO_GRAPH_GENERATION` overrides it with a fixed token and makes no HTTP call at all, for a local graph mirror with no Cloud Run service of its own. Neither set makes every cache run under the unknown generation for the process's whole lifetime, logged once as a startup warning. `DFO_GRAPH_GENERATION_FOLLOWS_RELEASE=true` makes the token the bound graph release's `dc_serving_revision` instead: caches clear when a release with another revision is about to serve, and no stamp reads the Admin API, which the provider then reads only at startup and when Graph stages a swap.

Every cache constructor defaults to `dfo_data_tools.platform.generation.provider.UNKNOWN_GENERATION`, so a caller that passes no `generation` behaves as "unknown, 1h". `dfo_data_tools.platform.generation.fake.FakeGeneration` is the public test double: `FakeGeneration(token="gen-a")` starts known, `advance(new_token)` fires every registered cache's `clear()` exactly the way the real provider does, and `set_unknown()` degrades the display without touching what a later `advance()` compares against.

## Frame Materialisation

`dfo_data_tools.materialise.run.pipeline` fetches SDMX-CSV responses through `dfo_data_tools.datacommons.sdmx.client.SdmxClient.stream_data_batches`, which parses the wire body with `pyarrow`'s CSV reader into `pyarrow.RecordBatch`es under one observation table contract (`dfo_data_tools.datacommons.sdmx.results.observation_schema`). Every column is a `string`. The wire's `NotApplicable` sentinel maps to null for dimension and role columns, an empty cell maps to null for role and attribute columns, and an empty `OBS_VALUE` stays `""`.

Every filter between fetch and frame build runs as a columnar operation over those batches: window bounds, facet selection, origin admission at each row's place, and observed-value validity (`dfo_data_tools.materialise.frames.columnar`), and duplicate-facet collapse (`dfo_data_tools.materialise.frames.facet_collapse.collapse_duplicate_identity_facets_table`). `dfo_data_tools.materialise.frames.frame_build.build_frame_from_table` builds the `dfo_frame_grammar.Frame` once from the filtered table.

## Core vs. Optional Extras

The base install carries `pydantic`, `pydantic-settings`, `dfo-spec-kit-frame-grammar[arrow]` (which brings `pyarrow`), `dfo-spec-kit-components`, `cachetools`, `jsonschema`, and `rfc8785`. With no extras, `dfo_data_tools.assembler`, `dfo_data_tools.platform` (except `dfo_data_tools.platform.web.app` and `dfo_data_tools.platform.web.version`), `dfo_data_tools.indexes.statvar_members`, and `dfo_data_tools.indexes.code_index` import. Every other module needs an extra:

| Extra        | Dependencies                                                                                      | Enables                                                                                                                                                                                                                                                                                                                                         |
| ------------ | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sdmx`       | `httpx>=0.28.1`, `pyarrow>=18`                                                                    | `dfo_data_tools.datacommons.sdmx`, `dfo_data_tools.datacommons.graph`, `dfo_data_tools.materialise` (every submodule except `dfo_data_tools.materialise.output.formats`, since the package imports `dfo_data_tools.datacommons.graph` on load), and `dfo_data_tools.indexes.skills_index`.                                                      |
| `formats`    | `dfo-data-tools[sdmx]`, `openpyxl>=3.1.5`                                                         | `dfo_data_tools.materialise.output.formats` (`write_csv`, `write_excel`, `write_parquet`, `write_frame1`). The module imports `openpyxl` on load, so every format writer needs this extra.                                                                                                                                                      |
| `surface`    | `fastapi>=0.138`, `starlette`, `uvicorn`                                                          | `dfo_data_tools.platform.web.app` (`Surface`, `create_app`) and `dfo_data_tools.platform.web.version`.                                                                                                                                                                                                                                          |
| `generation` | `httpx>=0.28.1`, `google-auth[requests]>=2.55`                                                    | `dfo_data_tools.platform.generation`, including `dfo_data_tools.platform.generation.source.CloudRunGenerationSource`, which reads the Cloud Run Admin API with Application Default Credentials.                                                                                                                                                 |
| `resolve`    | `resolvekit==0.1.13`, `dfo-data-tools[generation]`                                                | `dfo_data_tools.indexes.entity_resolution`.                                                                                                                                                                                                                                                                                                     |
| `coverage`   | `numpy>=2.0`, `google-cloud-storage>=2.18`, `google-cloud-bigquery>=3.27`, `dfo-data-tools[sdmx]` | `dfo_data_tools.indexes.series_coverage`: the in-memory index (`dfo_data_tools.indexes.series_coverage.index`) needs `numpy`, `gs://` artifact reads (`dfo_data_tools.platform.publication.uri`) need `google-cloud-storage`, and the origin catalogue job (`dfo_data_tools.indexes.origin_catalogue.build.job`) needs `google-cloud-bigquery`. |

```bash
# SDMX reads, graph reads, and frame materialisation
uv add "dfo-data-tools[sdmx]"

# The same, plus CSV, Excel, Parquet, and frame1 export
uv add "dfo-data-tools[formats]"

# FastAPI application surface
uv add "dfo-data-tools[surface]"

# Every extra
uv add "dfo-data-tools[sdmx,formats,surface,generation,resolve,coverage]"
```

## Import Boundaries

Modules separate network-dependent operations from offline data transformations. Consumers select entry points according to execution constraints.

### Network-Touching Operations

These operations require network connectivity or active client sessions to upstream Data Commons instances. Each names the extra it needs:

- **SDMX Ingestion** (`sdmx`): `dfo_data_tools.datacommons.sdmx.client.SdmxClient` performs HTTP queries against Data Commons mixer endpoints.
- **Pipeline Execution** (`sdmx`): `dfo_data_tools.materialise.run.pipeline` functions (`materialise_spec`, `materialise_preview`, `materialise_group`) orchestrate SDMX queries, entity graph resolution, and revision verification.
- **Live Graph Resolution** (`sdmx`): `dfo_data_tools.datacommons.graph.client.GraphClient` queries remote graph endpoints, and `dfo_data_tools.indexes.statvar_members.cache.MemberEnumerator` does the same when given a `GraphClient` as its reader. `dfo_data_tools.indexes.statvar_members` itself imports without extras.
- **Graph Generation Read** (`generation`): `dfo_data_tools.platform.generation.source.CloudRunGenerationSource` reads the Data Commons Cloud Run service's own serving revision through the Cloud Run Admin API v2, on a request-triggered background thread.

## Cache Freshness Against a Graph Change

`dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver` and `dfo_data_tools.indexes.entity_resolution.admission.Admission` (the `resolve` extra) are two of the caches keyed on a `dfo_data_tools.platform.generation.stamp.GenerationStamp`. Each takes a `generation: dfo_data_tools.platform.generation.protocol.GenerationProvider = dfo_data_tools.platform.generation.provider.UNKNOWN_GENERATION` keyword, captures a `GenerationStamp` once per `resolve()`/`admits()` call, and keys its own cache entries on that stamp: `EntityResolver` for confirmed resolutions, `Admission` for a role property's `rangeIncludes` set and a class's `subClassOf` parents. An uninjected instance keys and expires every entry under the "unknown" stamp.

The example below materialises one frame through `dfo_data_tools.datacommons.sdmx`, `dfo_data_tools.datacommons.graph`, and `dfo_data_tools.materialise`, which all need the `sdmx` extra.

```python
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.materialise.run.pipeline import materialise_spec
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow

sdmx_client = SdmxClient(base_url="https://datacommons.one.org/core/api")
graph_reader = GraphClient(base_url="https://datacommons.one.org/core/api")

request = MaterialisationRequest(
    stat_var="dcid:Count_Person",
    role_bindings={"observationAbout": ["country/KEN", "country/NGA"]},
    declared_roles=("observationAbout",),
    facet_bindings={},
    window=RequestedWindow(kind="all"),
)

result = materialise_spec(
    request=request,
    sdmx=sdmx_client,
    graph=graph_reader,
    materialiser_build="v1",
    capability_version="2026-08",
)
```

### Offline Frame Manipulation

These operations execute in memory on `Frame` instances or schema structures without network or disk I/O. The `dfo_data_tools.materialise` modules need the `sdmx` extra, and `dfo_data_tools.materialise.output.formats` needs `formats`; `dfo_data_tools.platform` and `dfo_data_tools.assembler` need no extra:

- **Content Versioning**: `dfo_data_tools.materialise.frames.content_version.mint_version` hashes a canonical `Frame` into its content version.
- **Reshaping**: `dfo_data_tools.materialise.output.reshape` (`groupby_sum`, `select_columns`) and `dfo_data_tools.materialise.output.pivot` (`decode_columns`, `enrich_columns`, `pivot`, `apply_reshapes`) provide structural transforms.
- **Summary Statistics**: `dfo_data_tools.materialise.frames.statistics.compute_series_statistics_table` computes per-series observation metrics columnar, into the `series-statistics/1` Arrow schema; `SeriesStatisticsSink` streams the result to a Parquet build (`SeriesStatisticsFile`, `data`/`series_count`).
- **Format Serialization**: `dfo_data_tools.materialise.output.formats` serialises frames and reshaped tables (`write_csv`, `write_excel`, `write_parquet`, `write_frame1`).
- **Wire Vocabulary**: `dfo_data_tools.platform.wire.problem`, `dfo_data_tools.platform.wire.codes`, `dfo_data_tools.platform.telemetry.trace`, and `dfo_data_tools.platform.wire.validation` format responses and trace state.
- **Frame Assembly**: `dfo_data_tools.assembler.core.frame_view`, `dfo_data_tools.assembler.intents.bind`, `dfo_data_tools.assembler.intents.resolve`, and `dfo_data_tools.assembler.core.series_id` operate on static frame structures.

```python
import io

from dfo_frame_grammar import Frame
from dfo_data_tools.materialise.frames.content_version import mint_version
from dfo_data_tools.materialise.output.formats import Rendering, write_parquet
from dfo_data_tools.materialise.output.pivot import PivotPlan, ReshapePlan, apply_reshapes
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)

frame = Frame.build(
    role_keys=["observationAbout"],
    rows=[
        {
            "stat_var": "dcid:Count_Person",
            "observationAbout": "country/KEN",
            "time_period": "2020",
            "value": 50000000.0,
        },
        {
            "stat_var": "dcid:Count_Person",
            "observationAbout": "country/NGA",
            "time_period": "2020",
            "value": 200000000.0,
        },
    ],
)

# Compute series statistics on a canonical Frame and stream them to a
# series-statistics/1 Parquet build
statistics_sink = SeriesStatisticsSink(continuing=None)
statistics_sink.write(compute_series_statistics_table(frame))
statistics_file = statistics_sink.finish()  # .data (bytes), .series_count (int)

# Mint the content version from the canonical frame alone
version = mint_version(frame)

# Apply reshape operations to convert frame into a wide table
reshape_plan = ReshapePlan(
    pivot=PivotPlan(index="observationAbout", columns="time_period", column_cap=100, cell_cap=1000)
)
table, warnings = apply_reshapes(frame, plan=reshape_plan)

# Write the table as Parquet into any sink with `write(data) -> int`
# (dfo_data_tools.materialise.output.formats needs the formats extra)
sink = io.BytesIO()
artifact = write_parquet([table], rendering=Rendering(), sink=sink)  # .digest, .size_bytes
parquet_bytes = sink.getvalue()
```

## Installation

### Workspace Dependency (Internal Packages)

Within the `dfo-apis` workspace, the root project references `dfo-data-tools` via `[tool.uv.sources]` and selects extras per root extra. Its `datasets` extra, for example:

```toml
[project]
name = "dfo-apis"
dependencies = [
    "dfo-data-tools",
]

[project.optional-dependencies]
datasets = [
    "dfo-data-tools[formats,coverage,sdmx]",
]

[tool.uv.sources]
dfo-data-tools = { workspace = true }
```

### Git Subdirectory Dependency (External Repositories)

External packages depend on `dfo-data-tools` by referencing the git repository and subdirectory. The `sdmx` and `formats` extras cover the SDMX, graph, materialisation, and export imports documented above:

```toml
[project]
dependencies = [
    "dfo-data-tools[sdmx,formats] @ git+https://github.com/DevelopmentFinanceObservatory/apis.git@<commit-or-tag>#subdirectory=packages/dfo-data-tools",
]
```

Transitive dependencies (`dfo-spec-kit-frame-grammar` and `dfo-spec-kit-components`) resolve via git sources declared in `[tool.uv.sources]`. Use `uv` for workspace and lockfile management:

```bash
uv lock
uv sync
```
