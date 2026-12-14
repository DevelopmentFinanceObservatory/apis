# schemas/registry

The code registry assigns one permanent, language-neutral meaning to every warning and refusal code, so that every consumer of a contract, the engine, the harness, a website, a partner integration, reads the same meaning for the same code.

The registry holds wire codes from Search, Presentation, Datasets, Graph, Skills, and MCP tool results, plus the platform-generic codes any contract can render. The platform's `GET /codes/{code}` lookup, mounted on every surface, serves only codes this registry carries. `schemas/registry/code-registry.schema.json` (draft 2020-12, `$id` `https://raw.githubusercontent.com/DevelopmentFinanceObservatory/spec-kit/main/schemas/registry/code-registry.schema.json`) validates `registries/codes.json`. The `$id` sits under the repo's raw-content path because the kit has no schema-hosting service. Should one exist later, the `$id` moves and the old one is retired like any other schema identifier.

`registries/codes.json` is canonical. `packages/spec-kit/src/dfo_spec_kit/registry/codes.json` is a byte-identical package mirror because `uv_build` only includes files within a package directory. `dfo_spec_kit.registry` loads the mirror through `CodeRegistry`, `CodeEntry`, and `CodeMapping`. `uv run contract/tools/validate_registry.py` fails if the files diverge.

## Format

The registry file is one JSON object:

```json
{
  "format_version": 2,
  "entries": [/* sorted by code */]
}
```

`format_version` is the registry format's own version. The schema pins it to the exact value it validates (`2` today). Version 2 added each mapping's `operations`; under version 1 a mapping bound its code to every operation of its endpoint. A registry of another version does not validate against this schema at all. It needs that version's own `code-registry.schema.json`, published alongside it. It has nothing to do with `introduced_in` or `schema_version`.

Each entry:

| Field             | Meaning                                                                                          |
| ----------------- | ------------------------------------------------------------------------------------------------ |
| `code`            | The unique, lower-snake-case spelling: `^[a-z][a-z0-9]*(_[a-z0-9]+)*$`.                          |
| `classification`  | `refusal` or `warning`. See below.                                                               |
| `definition`      | The stable semantic definition: one to three sentences, present tense, no implementation detail. |
| `owning_contract` | The short name of the normative contract document that defines the code.                         |
| `owner`           | The team accountable for the code's meaning.                                                     |
| `introduced_in`   | The owning contract's version that first defined the code.                                       |
| `mappings`        | Every endpoint/operation/door/channel combination the code is allowed to appear on (see below).  |
| `lifecycle`       | `active` or `retired`.                                                                           |

## Classification

`classification` collapses transport into two buckets:

- **`refusal`** covers a request that cannot be answered. It appears in an MCP tool result's refusal envelope, in a non-2xx RFC 9457 problem-details body, a 200 response's `no_data` reason, a 200 response's `unsupported` reason, a 200 `no_data` response's `flagged_match.gate`, the quality gate that failed and left a flagged nearest-real match in place of a confident answer, or a returned Spec's `observations.omitted.reason`, the 200 response's own explanation for why that Spec's observations preview carries no series.
- **`warning`** covers a diagnostic attached to an otherwise-answered request. It appears in `diagnostics.warnings`, an SSE stream's terminal `done` event, a Datasets manifest's `warnings` array, a Datasets options envelope's `warnings` array, or a Skills API list or skill body's `warnings` array.

A code can appear on more than one surface. For example, `facet_not_available` is a 422 problem-details refusal through a structured door and a `no_data` reason for a text query. It has one registry entry with multiple mappings. A mapping records every permitted surface for that meaning, with two exceptions, both set out under `mcp.tools` below: a platform code presentation-mcp forwards, and the website proxy's surface. `(endpoint, channel)` is unique within an entry's `mappings`. A code that varies by door on one endpoint and channel uses one mapping with every permitted door.

`observations_omission_reason` is `contract/tools/validate_registry.py`'s one channel legal under both classifications, because three `observations.omitted.reason` codes are warning-classified: `observations_preview_too_large`, `observations_windowed_scope_unsupported` and `observations_converted_scope_unsupported`. The first is also minted as a `diagnostics_warning`/`done_event_warning`. The other two also ride `diagnostics_warning`. Every other `observations.omitted.reason` code is `refusal`-classified and reaches this channel alone, never `diagnostics.warnings`, since nothing else on this list is ever minted as a Warning.

## The addition rule

Adding a code is compatible. A published code keeps its meaning, a retired spelling stays reserved, and a new meaning gets a new code, which is why `lifecycle` only moves from `active` to `retired` and why the schema rejects a repeated `code` value.

`contract/tools/validate_registry.py` diffs the working registry against a baseline, the registry consumers pin, and fails on any change to a published entry's fields other than `lifecycle` and `mappings`. The baseline is the git ref `--baseline <ref>` names, or else the latest `v*` tag reachable from HEAD. CI uses the PR base, the previous push tip, or `origin/main` for a new branch. With neither a flag nor a tag the validator refuses to run.

Published mappings may grow. A mapping may gain doors or operations, and an entry may gain a mapping whose channel matches its classification. The validator matches mappings by `(endpoint, channel)`, doors only widen, and `http_status` stays fixed. A published operation may leave a mapping in three cases. It is retired: no endpoint's operation rule in `code-registry.schema.json` lists it. It moved: another mapping of the same code still serves it on the same channel and `http_status`, so renaming an endpoint or moving a route to another endpoint carries each published code, channel, operation and status along. Or it is corrected: the mapping listed it in error, and `registries/operation-corrections.json` names the code, endpoint, channel and operation with the reason, citing the handler or test that shows the route never produces the code. Corrections are sorted by code, endpoint, channel and operation. `schemas/registry/operation-corrections.schema.json` validates that file, and the validator fails when a correction names an operation the mapping still lists. A mapping whose published operations are all retired, moved or corrected may be removed. Every other drop fails. When the baseline registry is at format version 1, which bound each code to every operation of its endpoint, the validator skips only the operation comparison.

Every endpoint in the `endpoint` enum has exactly one operation rule in the schema. An HTTP endpoint's rule lists its operations and has `required: ["operations"]`; the rule of `platform.any` and `mcp.tools` forbids `operations`. The validator fails on an endpoint with no rule or with more than one.

Retiring a door is a schema change, reviewed as one: dropping a value from `code-registry.schema.json`'s own `doors` enum releases every published mapping that named it. `contract/tools/validate_registry.py`'s `schema_legal_doors` reads the schema's current door enum and discounts a retired door from the tagged side only of the growth and mapping-removed comparisons above, so a mapping may drop a door the schema no longer defines, and a mapping whose only published door was retired this way may disappear entirely, without either reading as the client-facing narrowing the rule otherwise forbids.

## Endpoint / door / channel vocabulary

`mappings` entries use a closed vocabulary from each contract's Endpoints section and the platform's routing and default-classification surfaces. The schema enforces it.

- **`endpoint`** lists the Search endpoints `search.resolve` (`POST /api/search/resolve`), `search.options` (`POST /api/search/options`), and `search.catalogue` (`GET /api/search/catalogue`, what DFO holds and example questions). `search.catalogue` carries `request_invalid` (400), for a `place` the catalogue holds no data for, and `service_unavailable` (503), while no catalogue build is loaded.

  The Datasets endpoints are `datasets.register` (`POST /api/datasets/register`), `datasets.mint` (`POST /api/datasets`), `datasets.definition` (`GET /api/datasets/{id}`), `datasets.options` (`GET /api/datasets/{id}/options`, the write-free preview door), `datasets.members` (`POST /api/datasets/{id}/members`, the write-free member read), `datasets.snapshot` (`GET /api/datasets/{id}/{content_version}`, and `GET /api/datasets/{id}/versions`, which pages a dataset's servable versions), `datasets.files` (`GET /api/datasets/{id}/{content_version}/files/{digest}`, which answers a stored artifact with a 302 redirect to its download link, and `GET /api/datasets/{id}/{content_version}/file`, which selects a stored version's file by format, bundle and layout, renders it when it is missing, and answers the same redirect), `datasets.description` (`GET /api/datasets/{id}/{content_version}/description`, a stored version's description, for a `spec_` id with a `cv_` version or an `ops_` id with an `ocv_` version, and `GET .../description/values`, which pages one dimension's values), `datasets.observations` (`GET /api/datasets/{id}/{content_version}/observations`, a stored version's observations), `datasets.pin` (`POST /api/datasets/{id}/{content_version}/pin`), `datasets.publish` (`POST /api/datasets/frames/publish`, the door an analysis service uses to publish an already-computed frame under its own identity pair), `datasets.recipe` (`PUT` and `GET /api/datasets/frames/{spec_id}/{content_version}/recipe`, the recorded computation behind a published frame, and `GET /api/datasets/recipes/replays/{replay_key}`, the frame stored under a replay key), `datasets.refresh` (`POST /api/datasets/frames/refresh`, which rebuilds a dataset frame's rendering on current data), `datasets.operations` (`GET /api/datasets/operations/{operation_id}`), `datasets.analysis` (`POST /api/datasets/analysis`, which runs an analysis recipe tree and answers its derived frame, and `POST /api/datasets/analysis/anchor`, which resolves a recipe's latest period and stores nothing), `datasets.exports` (`POST /api/datasets/exports`, which prepares an export file of a stored frame and answers its facts), `datasets.export_link` (`GET /api/datasets/exports/{export_id}`, which answers a 302 redirect to the export file's download link), and `datasets.heads` (`GET /api/datasets/heads`, which answers, for each `spec_id` the query names, the version a `latest: "stored"` read would serve from its stored head, or null). `datasets.heads` carries `request_invalid` (400), `service_unavailable` (503) and `internal_error` (500).

  The Presentation endpoints are `presentation.write` (`POST /api/presentation/components`, `PATCH /api/presentation/components/{component_id}`), `presentation.component_read` (`GET /api/presentation/components/{component_id}`), `presentation.component_data` (`GET /api/presentation/components/{component_id}/revisions/{revision}/data`, the rows behind one revision), `presentation.render` (`POST /api/presentation/components/{component_id}/revisions/{revision}/render` and `GET .../render/data`, which draw a stored revision on a named target frame and mint no revision), `presentation.frames` (`GET /api/presentation/frames/{spec_id}/{content_version}` and `GET /api/presentation/frames/{spec_id}`), and `presentation.shares` (every route under `/api/presentation/shares`, and `GET /api/presentation/share-sample`). Search's and Datasets' `schema`, `capabilities`, and `healthz` routes and Presentation's `capabilities`, `healthz`, and `release` routes carry no permanent codes.

  The Graph endpoints are `graph.node` (`GET /api/graph/node/{dcid}`), `graph.nodes` (`POST /api/graph/nodes`, a batch of node reads), `graph.members` (`GET /api/graph/node/{dcid}/members`, one page of a node's list), `graph.roots` (`GET /api/graph/roots`), `graph.schema` (`GET /api/graph/schema`, `GET /api/graph/schema/terms`, `GET /api/graph/schema/terms/un_system`, `GET /api/graph/schema/usage`, `GET /api/graph/schema/usage/base`, `GET /api/graph/schema/usage/un_system` and `GET /api/graph/schema/search`, the model document and the lists built from it), `graph.schema_node` (`GET /api/graph/schema/node/{dcid}`, one node and its schema neighbourhood), `graph.schema_check` (`POST /api/graph/schema/check`, a check of candidate StatVar definitions against the model), `graph.documentation` (`GET /api/graph/documentation/{dcid}`, a source's document), `graph.sources` (`GET /api/graph/sources`), `graph.variables` (`GET /api/graph/variables`, one page of the StatVars Search serves), and `graph.resolve` (`POST /api/graph/resolve`). `graph.node` and `graph.documentation` carry `node_not_held`, `request_invalid`, `service_unavailable`, and `upstream_error`; `graph.nodes` and `graph.resolve` carry `request_invalid`, `unsupported_schema_version`, `service_unavailable`, and `upstream_error`; `graph.members` carries `node_not_held`, `request_invalid`, `service_unavailable`, and `upstream_error`, the last when the read that checks whether the graph holds the node fails upstream; `graph.variables` carries `request_invalid` and `node_not_held`, the last for a `source` or `dataset` filter the catalogue does not list; `graph.roots` carries `service_unavailable`; `graph.schema_node` carries `request_invalid`, `not_found`, `upstream_error`, `service_unavailable`, `timeout` and `internal_error`, naming the reason for `not_found` and `internal_error` in `cause.code`; and `graph.schema_check` carries `request_invalid`, `internal_error`, `upstream_error`, `service_unavailable` and `timeout`. `graph.node`, `graph.nodes`, `graph.members`, `graph.documentation` and `graph.resolve` carry `timeout` (504) as well, for a graph read that passes the route's deadline. A node the graph does not hold answers inside a `graph.nodes` batch as a `not_held` entry, so that endpoint carries no `node_not_held`. `graph.schema` carries `service_unavailable` on all seven routes, while the first build after a graph release runs or when the graph limits reads; `timeout` on all but `search`, for a build past its deadline; `upstream_error` on the document, `terms`, `terms/un_system` and `usage`, whose builds read the graph; `internal_error` on the document, `terms` and `terms/un_system`, for a term listing cut at its cap or a document no DFO provenance declares; `not_found` on `terms/un_system`, `usage/base` and `usage/un_system`, for an origin the deployment does not serve; and `request_invalid` on `search`, for a blank or overlong query. Graph's `sources` and `capabilities` routes, and the StatVar table route `GET /api/graph/variables/table`, carry no permanent codes.

  The Skills endpoints are `skills.list` (`GET /api/skills`), `skills.fetch` (`GET /api/skills/{skill_id}`), and `skills.resource` (`GET /api/skills/{skill_id}/resources/{path}`). All three carry `service_unavailable`, which is how they report an index that has not finished its first build. `skills.fetch` and `skills.resource` carry `skill_not_found` and `request_invalid`, and `skills.resource` alone carries `skill_resource_not_found`. Every skills warning code appears on `skills.list`, and each one describing a single skill also appears on `skills.fetch`. Skills' `capabilities` route carries no permanent codes.

  The MCP endpoint is `mcp.tools`, which holds every code an MCP server writes in a tool result: the values of the dfo-ai data-mcp and analysis-mcp `ToolErrorCode` enums, the refusals presentation-mcp writes, and the refusals the harness combined server writes, among them `tool_not_found` and `rate_limited`. `mcp.tools` and the `mcp_refusal` channel go only with each other, which the schema enforces, so these mappings carry no `http_status`. A code an HTTP route also serves keeps its HTTP mappings beside its `mcp.tools` mapping, as `request_invalid` and `internal_error` do, and no HTTP route returns a code that maps here alone. presentation-mcp also forwards platform codes it does not write itself, such as `edit_conflict`, in the same envelope, and those keep their `presentation.*` mappings with no `mcp.tools` mapping.

  A website proxy code may share its spelling with an entry that maps to `mcp.tools` alone, as `rate_limited` and `transient_unavailable` do. The entry's meaning holds on both surfaces, and `packages/client-contract/src/dfo_client_contract/proxy-codes.json` holds the proxy surface and its statuses.

  The platform endpoints are `platform.any`, for requests no mounted surface classifies, and `platform.codes` (`GET /codes/{code}`). `platform.any` covers unmatched routes, disallowed methods, stalled deadlines, and uncaught exceptions. A code may map to a platform endpoint and a contract endpoint.

- **`operations`** names the HTTP operations of the mapping's endpoint that the code appears on, sorted. Each is the method, a space and the path as the published OpenAPI document spells it, such as `GET /api/presentation/shares/{share_id}` or `POST /api/datasets/analysis/anchor`. Every mapping names its operations, except those on `platform.any` and `mcp.tools`, which name no route and omit the member. The schema holds each endpoint's operations and accepts only those on that endpoint's mappings, so a route added to an endpoint is added to the schema, and a code reaches the new route only when a mapping lists it. A consumer that documents or checks one route reads the mappings whose `operations` hold its method and path.

- **`doors`** names the ways a request reaches the engine. Omit it when a code applies to every door. The values are `raw_text`, `parsed`, `dataset_resubmit`, and `options`. `raw_text` and `parsed` are Search's text doors. `dataset_resubmit` re-resolves parts of a prior response: its identity and candidates entries share the same promote machinery a resolved identity already carries (no extraction, no re-binding), and its `parsed` entries share the parsed door's own per-part fan-out (still no extraction, but binding does run). A code raised only inside extraction — the one phase every `dataset_resubmit` entry kind skips — carries only the text doors, so conjunction handling, near-neighbour checks, purpose broadening, and constraint-filter fallback are scoped there. A code raised inside binding, materialisation, the promote machinery, or the shared observations fetch carries `dataset_resubmit` alongside the text doors. `options` names the single door of its own endpoint.

  `doors` and `endpoint` are coupled. The schema enforces the relationship. `search.resolve` accepts only `raw_text`, `parsed`, and `dataset_resubmit`. A `search.options` mapping with `doors` must use exactly `["options"]`. A code on two endpoints needs one mapping for each endpoint.

  Datasets, Presentation, Graph, Skills, MCP, and platform mappings omit `doors`. Each endpoint value names one route or platform-wide concept.

- **`channel`** identifies where the code appears.

  - `problem_details` is a non-2xx RFC 9457 body.
  - `no_data_reason` is the 200 `no_data` status's `reason`.
  - `unsupported_code` is the 200 `unsupported` status's `code`.
  - `diagnostics_warning` is an entry in the response envelope's `diagnostics.warnings`, or, for a code whose definition names the part, in the `warnings` of the part it concerns (`parts[].warnings`).
  - `done_event_warning` is an entry in the SSE stream's terminal `done` event, for trailing work, option-coverage and observation-preview enrichment, that finishes after the `response` event has shipped.
  - `manifest_warning` is an entry in the `warnings` array of a Datasets manifest, a Datasets options envelope or a Datasets analysis result.
  - `flagged_match_gate` is the 200 `no_data` status's `gate`, the failed quality-gate code that produced a flagged nearest-real match in place of a confident answer.
  - `skills_warning` is an entry in a Skills API list body's or skill body's `warnings` array.
  - `observations_omission_reason` is a returned Spec's `observations.omitted.reason`, the 200 response's own explanation for why that Spec's observations preview carries no series. The Datasets observations body carries the same `omitted` object.
  - `mcp_refusal` is the refusal envelope in an MCP tool result's structured content, made of `code`, `retry_mode`, `message` and `fix`. `retry_after_s` names the wait when the refusal has one. `upstream_code` names the dfo-apis code behind the refusal, on data-mcp and analysis-mcp, and `capability_version` the capability version the upstream answered with, on data-mcp alone. data-mcp sends those three as null when it has no value, and the other servers leave them out. The envelope has no HTTP status.

  `http_status` is present only when `channel` is `problem_details`.

## Severity and human-facing messages

The registry has no severity or message template. Each occurrence supplies them through the contract's `Warning` shape (`{code, severity, message}`), problem-details body (`{code, title, detail, ...}`), or the `message` in an `mcp_refusal` envelope, which carries no severity. The registry defines a code's meaning and permitted locations.

## Adding an entry

1. Confirm the code's meaning is defined in a normative contract document. The registry makes decided semantics executable. It does not decide them.
1. Pick a lower-snake-case spelling not already used by an active or retired entry.
1. Write the entry with every required field, add it to `registries/codes.json` in code order, and run `uv run contract/tools/validate_registry.py --baseline origin/main`.
1. If the same semantic already has an entry on a different transport, add a mapping to that entry.

## Unit registry

`unit-registry.schema.json` (draft 2020-12) validates `registries/units.json`, which `dfo_spec_kit.units` reads. Each row is closed to the members of its kind, and `format_version` is pinned to `2`. Version 2 added the required `currency_nouns`, so a version 1 file fails this schema and a version 2 file fails the version 1 schema. `registries/README.md` states the rules the file declares, and `uv run contract/tools/validate_unit_registry.py` checks the schema, the sort order, uniqueness, the prefix rule and the package mirror.

## Limit-name registry

`limit-name-registry.schema.json` (draft 2020-12) validates `registries/limit-names.json`, the names a `resource_exhausted` problem body carries in `limit_name`. Clients match on these values. The file is `{"format_version": 1, "entries": [...]}` with entries sorted by `name`, and each entry is closed to `name` (upper snake case, unique), `definition` (one sentence) and `owning_contract` (spelled as in the code registry). `uv run contract/tools/validate_limit_registry.py` checks the schema, the sort order, uniqueness and the package mirror.

## Flow role-axis registry

`flow-role-axis-registry.schema.json` (draft 2020-12) validates `registries/flow-role-axes.json`, the party role names of a flow and the axis each sits on. The file is `{"format_version": 1, "entries": [...]}` with entries sorted by `role`, and each entry is closed to `role` (the name as the graph declares it, unique) and `axis` (`origin` or `destination`). `uv run contract/tools/validate_flow_role_axes.py` checks the schema, the sort order, uniqueness and the package mirror.

## Warning-reason registry

`warning-reason-registry.schema.json` (draft 2020-12) validates `registries/warning-reasons.json`, the values a warning carries in `params.why`. Clients match on these values. The file is `{"format_version": 1, "entries": [...]}` with entries sorted by `code` then `reason`, and each entry is closed to `code` (an active warning registered in `registries/codes.json`), `reason` (lower snake case, unique within its code), `definition` (one sentence) and an optional `params` object mapping each param the warning carries beside `why` for this reason to a one-sentence definition. `params` names no `why` and holds at least one param when present. `uv run contract/tools/validate_warning_reasons.py` checks the schema, the sort order, uniqueness, that each code is an active warning and the package mirror.
