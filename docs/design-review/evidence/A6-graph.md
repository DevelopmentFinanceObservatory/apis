# A6: Graph API, contract and internals

Slice: `src/graph_api/` (42 .py files, 14,208 lines, plus `README.md` at `src/graph_api/README.md`, 1,750 lines, 179 KB), `docs/guide/look-things-up.md`, the Graph section of `docs/reference.md`, `docs/dcp-api-usage.md`, `deploy/graph.md`, `deploy/graph-release.md`. Read: all door modules' headers, route tables, handlers and classifiers, `app.py`, `deps.py`, `config.py`, `cursor.py`, `node_cache.py`, `routing.py`, `kinds.py`, `refs.py`, `reader.py`, `capabilities.py`, `version.py`, model files (skimmed). Inferred, not read line by line: `availability.py`, `card_reads.py`, `card_definition.py`, `node_view.py`, `schema_document.py`, `schema_check.py`, `un_terms.py`, `origin_usage.py`, `dataset_usage.py`. Consumer greps used `/home/user/developmentfinanceobservatory/{website,sdk,ai}` read-only.

## 1. Purpose

The Graph surface (`/api/graph`, mounted by `src/dfo_apis/app.py:124`, flag `DFO_GRAPH_SURFACE`) is a read-only lookup layer over three things:

1. The Data Commons Platform (DCP) graph, read live through `dc_graph.GraphClient` (`reader.py:1-12`, `/v2/node`, `/v2/resolve`, `/v2/observation`).
2. In-process tables DFO publishes as a "graph release" (code index, measure index, coverage index, entity records), plus the origin catalogue (`README.md:5-30`, `deploy/graph-release.md`).
3. The shared `entity_resolution` component (resolvekit store plus membership policy), also used by Search.

It does five jobs: resolve free text to graph references; describe any node under one envelope per kind; list what belongs to a node (codes, datasets, variables, members, facets); serve source documentation and a source catalogue; expose and validate the data model (schema document, terms, usage, node view, search, `schema/check`).

There is no persistence of its own (`deploy/graph.md:3`) but it does not "read DCP directly" only: startup requires `GRAPH_DCP_BASE_URL`, `ORIGIN_CATALOGUE_URI` and `GRAPH_RELEASE_URI` (`deploy/graph.md:28-31`; `app.py` docstring).

## 2. Contract inventory

Registered routes: 21 (docs also say 21; the brief's "about 22" is slightly high). Counted from `add_api_route` calls: health 2 (`doors/health.py:68-75`), json-schema 1 (`json_schema.py:99`), resolve 1 (`resolve.py:253`), node 2 (`node.py:844-854`), members+roots 2 (`members.py:839-846`), sources 2 (`sources.py:446-452`), variables 2 (`variables.py:802-809`), schema 8 (`schema.py:1259-1298`), schema/search 1 (`schema_search.py:716`). All are GET except `POST /resolve`, `POST /nodes`, `POST /schema/check`. Prefix `/api/graph` (`app.py` `Surface(prefix=...)`); the platform also mirrors under `/api/v1` (`docs/reference.md:7`). No auth in Graph code; Graph is public, and the website proxy rate-limits `/api/*` at 120/min (`app.py` docstring). No `x-dfo-*` header logic in Graph; trace id, commit and `Server-Timing` come from the platform (`README.md:43`).

Cache column: "ETag" = strong ETag + `If-None-Match` 304 through `gapped_public_json` / `FrozenJSON` (`packages/dfo-data-tools/src/dfo_platform/static_response.py:242-258`). "no-store when gapped" means a transient gap (failed read) switches the response to `no-store` with no ETag, a permanent gap keeps `public, max-age=300`.

| Method and path | Request | Response model | Success and non-success statuses (code) | Pagination | Caching | Cite |
| --- | --- | --- | --- | --- | --- | --- |
| `GET /healthz` | none | `HealthResponse` | 200 | no | platform default | `health.py:68` |
| `GET /capabilities` | none | `Capabilities` (limits, `doors`, `kinds`, `resolve_kinds`, `data_builds`, gaps) | 200 | no | `public, max-age=300` + ETag; `no-store` while deps unset or generation unknown | `health.py:1-10`, `capabilities.py` |
| `GET /json-schema` | none | `GraphJsonSchema` (JSON Schema of 16 request/response models) | 200 | no | `public, max-age=300` + ETag + gzip; encoded once at door build | `json_schema.py:1-8, 77` |
| `POST /resolve` | `texts` 1-25 (each 1-200 chars), `kinds` (10 of 16, default 8), `code_system`, `expand: ["members"]`; `extra=forbid` | `ResolveResponse`: `results[]` aligned to `texts`; status `resolved`/`ambiguous`/`not_found`/`not_held` | 200 for all four outcomes; 400 `request_invalid` (+pointer); 502 `upstream_error`; 503 `service_unavailable`; 504 `timeout` (30 s) | batch cap 25, no cursor | none set (POST, no headers added) | `resolve_models.py:34-86`, `resolve.py:247`, `config.py` |
| `GET /node/{dcid}` | path dcid (slash-joined segments, max 512), query `as_of` (date; only meaningful for dated group/region membership) | `NodeResponse`: discriminated union on `kind` of 16 envelopes | 200; 400 `request_invalid` (`/dcid` too long, `/as_of` undated membership); 404 `node_not_held` (`/dcid`); 502/503/504 | no | `public, max-age=300` + ETag; `no-store` when transient gap; `as_of` reads bypass the server cache | `node.py:770-836`, `node_models.py:360-395` |
| `POST /nodes` | `dcids` 1-50, `extra=forbid`, same dcid regex | `NodesResponse.nodes[]` index-aligned; each entry a `NodeResponse` or `{ref, status:"not_held"}` | 200 always for held/not held; 400; 502/503/504 | batch cap 50 | none (POST); shares the server-side `NodeEntryCache` | `node_models.py:405-440`, `node.py:742-768` |
| `GET /node/{dcid}/members` | `relation` (required: `codes`, `children`, `datasets`, `variables`, `members`, `countries`, `facets`), `limit` (1-1000, default 200), `cursor`, `projection`, `as_of`, `source`, `unit`, `measurement_method` | `MembersPage` (`items` is `CodeItem | FacetItem | MemberItem`, `next_cursor`, `complete`, `total`, `gaps`, `built_from`) | 200; 400 `request_invalid` with pointer `/limit`, `/cursor`, `/relation`, `/projection`, `/as_of`, `/source` etc.; 404 `node_not_held`; 503 (no policy, or facets types unread); 502/504 | bound cursor | `public, max-age=300` + ETag; `no-store` if labels/facets/profile read failed | `members.py:1-70, 698-765` |
| `GET /roots` | none | `Roots` (`code_systems`, `groups`, `regions`, `sources`, each `{ref,label,count}`, `built_from`) | 200 | no (whole list) | `public, max-age=300` + ETag | `members.py:216-228, 779` |
| `GET /documentation/{dcid}` | path dcid of a Dataset or Provenance | `SourceDocumentation` (details, license, scope_and_units, methodology, `gaps`, `document_errors`) | 200; 400 `request_invalid` (`/dcid` not Dataset/Provenance); 404 `node_not_held`; 503 (more than 256 children or surviving `nextToken`); 502/504 | no | single-flight cache keyed dcid + catalogue build + generation, 512 docs; HTTP caching via the door (see `sources.py:1-30`) | `sources.py:280-330` |
| `GET /sources` | none | `SourceCatalogue` (DFO sources, then registry base sources with exclusions, then UN agencies) | 200 | no | `public, max-age=300` + ETag; body frozen per catalogue build | `sources.py:436` |
| `GET /variables` | `origin` (`dfo`/`data_commons`/`un`), `source`, `dataset`, `limit` (1-5000, default 1000), `cursor` | `VariablesPage` | 200; 400 `request_invalid` (`/origin`,`/limit`,`/cursor`,`/dataset`); 404 `node_not_held` at `/source` or `/dataset` (unknown filter ref); 404 `not_found` + `cause origin_not_served` | cursor bound to filters and table digest | `public, no-cache` + ETag (revalidate every page); CORS any-origin | `variables.py:164-170, 690-745` |
| `GET /variables/table` | none | Parquet (`application/vnd.apache.parquet`), snappy | 200; 304 on `If-None-Match` | none (whole table, 207,678 rows, 5.1 MB snappy on dev) | `public, max-age=60`, weak ETag `W/"sha256"`; CORS any-origin | `variables_table.py:1-45`, `variables.py:166, 420, 749-756` |
| `GET /schema` | none | `SchemaDocument` (`nodes` sorted by `ref`) | 200; 503 `service_unavailable` + `cause schema_building` + `Retry-After: 5`; 500 `internal_error` (kept 60 s); 504; 502 | no, whole document | `public, max-age=300` + ETag + gzip | `schema.py:1-60`, `schema_models.py:223` |
| `GET /schema/terms` | none | `SchemaTerms` | as `/schema` | no | as `/schema` | `schema.py:1263` |
| `GET /schema/terms/un_system` | none | `SchemaTerms` | as above; 404 `not_found` + `cause origin_not_served` (`no-store`); 503 `cause listing_incomplete` / `upstream_rate_limited` | no | 200s `public, max-age=300` | `schema.py:78-110`, `un_terms.py` |
| `GET /schema/usage` | none | `DatasetUsage` | as `/schema` | no | as `/schema` | `schema.py:1275` |
| `GET /schema/usage/base` | none | `DatasetUsage` plus `terms` | as above; 404 `origin_not_served` if catalogue not loaded | no (3.9 MB raw, 261 KB gzip on dev, `README.md:1267`) | as above | `schema.py:120-140, 1281` |
| `GET /schema/usage/un_system` | none | `DatasetUsage` plus `terms` | as above; 404 `origin_not_served` | no | as above | `schema.py:1287` |
| `GET /schema/node/{dcid}` | path dcid | `SchemaNodeView` `{generation, centre, nodes, capped}` | 200; 404 `not_found` + `cause node_not_held` or `origin_not_served`; 500 `internal_error` + `cause node_view_too_large`/`graph_not_advancing`; 503; 504 | no | `public, max-age=300` + ETag; refusals `no-store` | `schema.py:140-170, 1293` |
| `GET /schema/search` | `q` (stripped, max 256), `base` bool, `un` bool | `SchemaSearch` (`hits[]` with `via`, `score`; `unavailable[]` list of failed legs) | 200 even when some legs fail; 503 only if every leg fails (+ `upstream_rate_limited`) | no (hits capped by constants) | none (server LRU 512 entries) | `schema_search.py:1-60, 651-680`, `schema_models.py:562-620` |
| `POST /schema/check` | `rows` 1-2000 candidate StatVar definitions, `extra=forbid` | `SchemaCheckResponse` `{generation, rows_checked, findings[], }` (12 finding codes, severities) | 200 (a row's content is never refused); 400 `request_invalid`; 503 `cause check_busy` + `Retry-After: 1`; 504 | resume by `rows_checked` | none | `schema.py:1200-1240`, `schema_models.py:399-560` |

Problem codes owned by Graph: one, `node_not_held` (`codes.py:9-12`). Everything else is a platform code (`request_invalid`, `upstream_error`, `service_unavailable`, `timeout`, `internal_error`, `not_found`, `unsupported_schema_version`; `codes.py:22-30`) with a sub-code in `cause.code` for the schema family (`schema_building`, `check_busy`, `origin_not_served`, `node_not_held`, `node_view_too_large`, `graph_not_advancing`, `listing_incomplete`, `upstream_rate_limited`).

Handlers return `JSONResponse` / `FrozenJSON` bytes, so `response_model=` only documents; it does not validate output (`node.py:841-842` comment, `schema.py:1257-1258` comment). The contract is enforced by tests and by the capability token (`version.py:1-25`), which hashes capabilities, rendered refusal bodies and the JSON Schemas.

### Drift between docs and code

- `deploy/graph.md:7` lists 19 routes; it omits `GET /variables` and `GET /variables/table` (the code has 21).
- `app.py` `Surface(description=...)` says "Resolve names to graph nodes and read nodes, members, sources and documentation" and omits the whole schema family, variables and roots (the largest part of the surface by route count).
- `capabilities.py:47-57` `_DOORS` lists nine "doors" including `roots` (no such door; roots is inside the members door, `members.py:846`) and omits `schema_check`, `health`, and `documentation`. `live=True` is hard-coded for every door (`capabilities.py:192`) and `test_all_doors_are_live` asserts it, so the field cannot ever be false. `recipe_classes` is always `[]` (`capabilities.py:155,195`) and nothing else uses it.
- `docs/dcp-api-usage.md` contains no section on the Graph surface (grep for `graph_api`, `Graph API`, `/api/graph` finds nothing). It documents Datasets and Search traffic to DCP. It is not Graph documentation despite being in the brief's list.
- `docs/reference.md:44` says Graph "Communicates directly with the Data Commons platform instance". That understates it: many routes never touch DCP (see section 6).
- `docs/guide/look-things-up.md` matches code on the behaviours I spot-checked (statuses, `cause.code` values, limits, `rows_checked` loop). It documents every route group except `roots`' response shape, `GET /documentation` internals and `schema/search`. No drift found there.

## 3. Concepts and vocabulary

| Term | Meaning in Graph | Conflicts or synonyms |
| --- | --- | --- |
| dcid | Data Commons id of a node; may contain `/` (`country/NGA`, `dc/d/CRS`); regex `[A-Za-z0-9_.\-]+(/...)*`, max 512 (`routing.py:19-30`) | In bodies and responses the same thing is called `ref` (`refs.py:17-23`); requests use `dcid`/`dcids`; `DOCUMENTATION_PATH` uses `{ref}` while the route uses `{dcid}` (`refs.py:12` vs `sources.py:447`). |
| ref / `NodeRef` | `{ref, label}`; `label` null if not held, nameless, or name equals dcid (`refs.py:17-29`) | `MemberItem`, `RootEntry`, `EntityRef`, `SourceRef` and `SchemaNodeReference` are separate classes with the same two fields plus extras. |
| node | a graph node; the node route returns an "envelope" | "card" (`card_reads.py`, `card_definition.py`, "variable card") is used in code for the stat_var block of the node envelope; "door" is used for a route module; "surface" for the whole API. Three words for the same layers. |
| kind | closed list of 16 (`entity_resolution/types.py:14-31`): `country, continent, subregion, continental_union, place_other, aggregate, organisation, group, stat_var, code_system, code, unit, source, dataset, provenance, other`. Assigned by `entity_resolution.kinds.classify` in a fixed order (membership groups, `typeOf`, code index, regions, units, aggregates, resolver types; `README.md:32`) | `types` (raw `typeOf` values, open set) vs `kind` (closed). Resolve admits only 10 `EntityKind`s (`types.py:42-53`), so `stat_var`, `unit`, `source`, `dataset`, `provenance`, `code_system` can be returned by `/node` but never resolved. |
| group / region | `group` is a kind (membership policy: 48 groups); region = `continent`/`subregion` (policy), count by `projection` | members under `relation=members` for groups, `relation=countries` for regions; same list concept, two relation names. |
| members | list of what belongs to a node under a `relation` (7 relations) | "members" is both a relation value, the route name suffix, and a resolve `expand` value. |
| roots | where to start listing: code systems, groups, regions, sources, each with a count | none |
| source / Dataset / Provenance | `source` kind = a publisher (`GET /sources` entry); a source has Datasets; a Dataset has Provenances (reverse `isPartOf`, `sources.py` docstring); documentation exists only for Dataset or Provenance, not Source | `GET /sources` lists "the sources this deployment admits, with datasets and provenances"; `source=` filter on `/variables` takes a source dcid; `dataset=` takes a "source-index entry" ref that is sometimes not a graph Dataset (`variables.py:20-26` `split_dataset`). |
| variable / StatVar / indicator | `stat_var` kind; "variable" in route names and `relation=variables`; docs and Search call them "indicators" (`look-things-up.md`, `search/catalogue/counts.py:1-10`) | three names, one concept. |
| schema term | a Class or Property (`SchemaTerm`) | `SchemaNode` is a superset (document node with all arcs). |
| schema usage | per-Provenance statistics of how StatVars use the model (patterns, constraint values, facets) | `DatasetUsage` model has `provenances`; the route is `usage`; the model is called "dataset usage"; module `dataset_usage.py`. |
| origin | which Data Commons deployment declares a thing | DFO / base / UN with four spellings: `dfo`/`data_commons`/`un` on `/variables?origin=` (`variables.py` filters), `dfo`/`base`/`un_system` in `declared_by` and path segments `usage/base`, `usage/un_system`, `terms/un_system`, booleans `base=1`, `un=1` on `/schema/search`, `data_commons` block on source envelopes (`origin_models.py`). |
| generation | graph generation token of the mixer; UN deployment has none (`UnGeneration` stands in: catalogue build + UTC date) | `stamp`, `build`, `release id`, `content key`, `listing` (variables digest), `built_from` all name "which data version". |
| gaps | named paths a response cannot fill, permanent or transient; transient flips cache to `no-store` | `gaps` on envelopes, members, variables, documentation; `unavailable` on search; `findings` on check. Four idioms for "partial". |
| door | one route module contributing router, classifier, exception types, registry entries (`DoorContribution`) | platform concept `dfo_platform.doors`. |

## 4. Resource model and route families

### 4.1 How the concepts relate

Three layers, each a different data owner:

1. **Entities and nodes** (resolve, node, nodes, members): a node is identified by dcid, classified into one of 16 kinds, and described by a kind-specific block. Groups and regions are held by the membership policy even when the graph has no node (`node.py` docstring). Codes and code systems come from the code index. Variables come from the code index plus the coverage index plus a live facet profile.
2. **Catalogue** (roots, sources, variables, documentation, members for `datasets`/`variables`): the origin catalogue and the served-variables function `series_coverage.served_variables`, the same function that gives Search its `indicators` count (`variables.py:1-10`, `search/catalogue/counts.py:1-12`).
3. **Model** (schema family, check, search): the graph's Classes, Properties and their usage, read from DCP (mixer and UN deployment) or derived from the origin catalogue.

`/roots` is the entry point for layer 1 listings; `links` on a node envelope name the members URLs (`node_models.py:41-56`, `members_link`). This is hypermedia-lite and a good idea.

### 4.2 `/node/{dcid}` vs `/nodes`

Not an accident, but a thin distinction. `/nodes` (POST, 1-50) returns the same envelope per entry; differences: it has no `as_of`; a missing node is `{ref, status:"not_held"}` inside a 200 instead of 404 `node_not_held`; it has no HTTP cache because it is a POST; both share `NodeEntryCache` (`node.py:724-768`). The split exists because GET with a long list of dcids does not fit a URL and POST is not cacheable. Evidence the design is partly accidental: three spellings of "not held" (404 code `node_not_held`, batch `status:"not_held"`, resolve `status:"not_held"`, and `node_not_held` as a finding code in `schema/check` and a `cause.code` on `schema/node`).

### 4.3 Route families that differ only by a parameter

- `schema/terms` vs `schema/terms/un_system`: same model `SchemaTerms`, same shape. The base route returns DFO plus base terms and excludes UN (`schema.py:5-9`); UN terms are a different builder (`un_terms.py`, 264 lines), different cache, own executor, and a UN `generation` that is always `null`. They differ in data source (mixer vs UN deployment's client, `schema.py:78-90`), not in contract. A client gets two URLs for one resource filtered by origin.
- `schema/usage`, `usage/base`, `usage/un_system`: same `DatasetUsage` model, but `terms` is present on two and absent on one (`schema_models.py:363-369`, `exclude_if=is_none`), and the facet lists are empty on base. Built by three different paths (`dataset_usage.py` for DFO from code index + coverage + graph reads; `origin_usage.py` for base and UN from catalogue and release, no graph read).
- Each of the five is a separate route, separate cache (`schema`, `dataset_usage`, `un_terms`, `origin_usage` with 2 entries), separate executor (shared DCP executor, `usage_executor`, `un_terms_executor`, `origin_usage_executor`) and all six map to registry ids `graph.schema` (`schema.py:1310-1318`).
- The reason is internal: each origin has a different upstream and different build lifecycle, and the code kept those as separate routes. A single `terms?origin=` and `usage?origin=` would have the same body. The members/variables routes made the opposite choice (one route, parameter), and `variables` uses `origin=` while the schema family uses path segments and `/schema/search` uses booleans. This is the clearest inconsistency in the surface.
- `GET /schema`, `GET /schema/terms`: the document is a superset (nodes, instances, other_properties) and terms is a listing of `Class`/`Property` nodes only, built by the same build and cached together (`schema.py:5-9`). Two resources from one build.
- `variables` vs `members?relation=variables`: the first lists all StatVars Search serves; the second lists the variables of one Dataset/Provenance. Overlapping data, different pagination bindings (see 5), different 404 behaviour for unknown refs.

## 5. Audiences

| Audience | Routes |
| --- | --- |
| End developers and SDK users looking up a country, group or indicator | `POST /resolve`, `GET /node/{dcid}`, `POST /nodes`, `GET /node/{dcid}/members`, `GET /roots`, `GET /variables`, `GET /variables/table`, `GET /sources`, `GET /documentation/{dcid}`. Evidence: Python SDK calls `graph/resolve`, `graph/node/{dcid}`, `graph/variables`, `graph/variables/table`, `graph/sources` (`sdk/python/src/dfo/_search/lookups.py`, `stat_vars.py`); TypeScript SDK `search/lookups.ts`, `stat-vars.ts`. |
| AI agent (data-mcp) | `resolve` (26 mentions in `ai/`), `nodes` (17), `sources`, `documentation`, `node/{dcid}/members` (grep in `ai/`). |
| Website schema explorer (the `GraphExplorer` page) | `GET /schema`, `/schema/terms`, `/schema/terms/un_system`, `/schema/usage`, `/schema/usage/base`, `/schema/usage/un_system` (all six fetched by `useExplorerData.tsx:40-45`), `/schema/node/{dcid}` (`useNodeView.tsx`), `/schema/search` (`useGraphSearch.ts`), `/schema/check` (`lib/graphExplorer/check.ts`). Eight of the 21 routes (nine with check) are effectively a back end for one page. The size of `usage/base` (3.9 MB) and the fixed six-way fan-out on page load are consistent with a page-driven design. |
| Data engineers validating StatVar definitions | `POST /schema/check` (2,000 rows per call, 4 MB reply, resume by `rows_checked`); also wired into the explorer (`check.ts`, `sheet.ts`, `pasted.ts` helpers suggest a paste-a-table flow). |
| Internal and operational | `healthz`, `capabilities`, `json-schema`; `capabilities.data_builds` gives deployed build ids. |

Observation: the only routes with `public_paths` (any-origin CORS) are `/variables` and `/variables/table` (`variables.py:820`; `cors.py:39-47`). The other 19 are same-origin or proxied. Whether that is intentional is not stated; the browser SDK pattern implies other routes are called through the website proxy.

## 6. Pass-through vs DFO's own model, and overlap with Search

Per route, where does the data come from (from docstrings and imports, inferred where not read):

| Route | Source of truth | Pass-through of DC? |
| --- | --- | --- |
| `resolve` | resolvekit pack of DFO graph release entities + curated aliases + membership policy; DCP read only to confirm the node exists | DFO model, thin DCP confirmation |
| `node` | allow-listed DCP arcs (`node.py` `_ALLOWLIST`) plus code index, membership policy, origin catalogue, unit_words, coverage, a live facet profile and SDMX availability | mixed, mostly DFO enrichment; kinds, `definition`, `availability` are DFO's |
| `members` | in-process tables for `codes`, `children`, `datasets`, `variables`, `members`, `countries`; one batched DCP name read for `variables` labels; facet profile for `facets` | DFO model |
| `roots`, `sources`, `variables`, `variables/table` | origin catalogue, registry, coverage and code index, no graph read (`sources.py:50-55`, `variables.py:25-30`) | DFO model, zero DCP |
| `documentation` | `materialise.provenance_doc` (five chained DCP reads) plus coverage facts | mostly DC data re-shaped |
| `schema`, `terms`, `terms/un_system`, `schema/node`, `schema/search` | live DCP listings of `Class`/`Property`/arcs, with DFO labelling (`display_name`, `declared_by`) | near pass-through; `schema/node` returns "the centre with every outgoing arc" read from DCP with byte caps |
| `usage`, `usage/base`, `usage/un_system` | code index and coverage (+ batched Provenance name read), or origin catalogue and release | DFO model |
| `schema/check` | schema document + code index + at most 200 DCP reads | DFO rules over DC facts |

By line count (rough, my grouping): modules that are mostly DC pass-through or reading (`node_view.py` 805, `schema_document.py` 992, `un_terms.py` 264, `doors/schema.py` 1,349, `doors/schema_search.py` 731, `reader.py`) are about 4,200 lines; DFO-model modules (node blocks, definitions, availability, members, variables, sources, resolve, check, usage) are about 8,000. So Graph is roughly one third read-through, two thirds DFO's own model, and the pass-through third is concentrated in the explorer-oriented routes. `docs/reference.md:44` says "communicates directly with DC"; that fits the explorer family, not the lookup family.

### Overlap with Search

- **Shared package, not shared HTTP**: Search imports `entity_resolution` (`EntityResolver`, `acquire_shared`, `shared_membership_policy`, `Admission`, pack helpers) in about 30 places under `src/search/engine/` (greps above). Graph does not import `search`; Search does not import `graph_api`. Both acquire `SharedResolver` through `entity_resolution.shared` (`app.py:68-76`; `search/engine/core.py:40`), so one resolver per process serves both surfaces. Good reuse. But it means there are two call paths to "resolve a name to an entity": `POST /api/graph/resolve` and Search's internal entry (`search/engine/entry/*`, `surface_resolution.py`, `region/*`), with Search adding its own extraction, role binding and group handling around the same engine. The Graph door documents the mapping to its own wire model (`resolve.py:1-17`, `resolve_models.py`), so there is a Graph-specific result grammar (`resolved/ambiguous/not_found/not_held`) beside Search's own resolution vocabulary (`Resolved`, `Ambiguous`, `Group`, `NotHeld` are the shared types).
- **Search `catalogue`**: `GET /api/search/catalogue` counts `indicators` using `series_coverage.served_variables.served_variables` (`search/catalogue/counts.py:3-12`). `GET /api/graph/variables` lists exactly that set (`variables.py:1-10`, docs: "the set the search catalogue counts as `indicators`", `look-things-up.md`). So `catalogue.counts.indicators == variables.total` by construction. Datasets and publishers counts in `catalogue` correspond to `/graph/sources` and `/graph/roots` (`sources`). Counts are computed in two places from the same builds (a catalogue artifact built by `search.catalogue.job`, and per-request from release and catalogue in Graph). Possible drift if builds differ; `variables.py` docstring concedes that "Search can also admit a base Data Commons indicator through a live lookup, and the inventory does not list such a variable".
- **Search `options`**: `POST /api/search/options` computes candidate entity options by role (`search/engine/options/surface.py`) using materialise and coverage; it is not the same as Graph `members`. I found no shared code between `options` and Graph beyond `entity_resolution` and `origin_catalogue`. Different jobs (role-aware candidates vs graph-structure lists), but a client wanting "places with data" vs "countries in region" is choosing between them by implementation detail.

## 7. Pagination

- Only two routes paginate: `GET /node/{dcid}/members` and `GET /variables`. Both use the opaque cursor in `cursor.py`; `variables/table` replaces paging with a whole-file download.
- Cursor wire form: unpadded base64url of `{"b": digest16, "k": last sort key, "d": last dcid}` (`cursor.py:44-52`). The digest is the first 16 hex chars of sha256 over `[_ORDER_REVISION, node, relation, projection, as_of, order, (filters), ({"listing": ...})]` (`cursor.py:38-46`). Not a signature (`cursor.py:19-21`). A cursor used under any other binding is rejected 400 `request_invalid` at `/cursor`.
- "Bound" has two different strengths:
  - Members: no listing binding; a cursor survives a data rebuild ("repeats no item and skips none present in both builds", `cursor.py:8-13`). Keyset paging by `(key, dcid)`.
  - Variables: binds the table digest as `listing`, so a cursor from another build is refused and the client must restart the walk (`variables.py:700-720`, docstring lines 60-80: up to about six minutes of mixed instances during rollout can refuse cursors repeatedly).
  Two paging semantics under one name.
- Parameters are inconsistent: `limit` is not declared as a FastAPI `int` query parameter; both handlers read it by hand (`members.py:242-258`, `variables.py` uses the same `page_limit`) and document it via `openapi_extra` (`members.py:261-281`), so a bad `limit` yields a `/limit` pointer (good) but the OpenAPI shape depends on a hand-built fragment. Defaults and maxima differ by route (members 200/1000, variables 1000/5000) without a shared rule.
- Page envelope: `items`, `next_cursor`, `complete`, `total` (null if partial), `gaps`, `built_from`. Reasonably uniform between the two list routes (`MembersPage`, `VariablesPage`). `total` is "the list's length, null where partial", which is unusual (a page-without-total-while-complete flag is cleaner).
- Non-paginated lists that can be large: `/schema` (whole document), `/schema/terms`, `/schema/usage/*` (base 3.9 MB raw, 261 KB gzip, `README.md:1267`), `/sources`, `/roots`, `/schema/node/{dcid}` (capped by bytes: 8 MiB centre `->*`, 2 MiB walks, 1,000 subjects; failures are 500 `node_view_too_large`). Batch routes cap input rather than paginate (`resolve` 25, `nodes` 50).
- `schema/check` has a third continuation idiom: the server stops early and reports `rows_checked`; the client resends the remainder (`schema_models.py:546-560`; the shell loop in `look-things-up.md`).
- `schema/search` has none; the hit set is capped by constants.

## 8. Table route and content negotiation

- One non-JSON representation: `GET /variables/table` → `application/vnd.apache.parquet` (`variables_table.py:48`), chosen by URL path, not by `Accept` and not by a `format=` parameter. Grep of `format=`, `text/markdown`, `text/html`, `media_type` in `src/graph_api` finds only that Parquet type and `application/json` for the check response (`schema.py:1232`). No Graph route honours `Accept`.
- JSON is the only other format; gzip is by `Accept-Encoding` (`variables.py:731` passes the header into `_page_json`; `FrozenJSON` bodies keep identity and gzip representations; `schema.py` "gzip representation").
- Table specifics: one row per StatVar, columns `stat_var, name, origins, datasets, sources`, schema key-value metadata `built_from`, `gaps`, `origins_served`, `sources_held`, `datasets_held`, `complete`. Writer options pinned so bytes are identical across instances; weak ETag `W/"sha256(identity bytes)"`; `public, max-age=60`; 304 on `If-None-Match`. Snappy chosen because the TypeScript client's `hyparquet` decodes snappy not zstd (`variables_table.py:30-34`): a wire-format decision driven by one client library. The table's `Cache-Control` (`max-age=60`) differs from its JSON sibling (`no-cache`) and from the schema family (`max-age=300`).
- Across the whole API surface (other agents cover Search, Datasets), within Graph the format-selection rule is: path suffix for Parquet; nothing else. No CSV, no JSON Lines, no `Accept`. The Search/Datasets slices should be compared for their own choice.
- Cross-cutting HTTP: ETag styles differ (strong on JSON, weak on the table), Cache-Control values are four different strings (`public, max-age=300`, `public, no-cache`, `public, max-age=60`, `no-store`) set per module with local constants (`variables.py:166-169`, `static_response.py`).

## 9. Internal structure

### 9.1 Layout

Top-level files by role (lines in parentheses):

- Composition and plumbing: `app.py` (672), `deps.py` (266), `config.py` (99), `routing.py` (35), `kinds.py` (20), `refs.py` (29), `reader.py` (125), `version.py` (126), `capabilities.py` (210), `codes.py`/`code_lookup.py` (77), `node_cache.py` (100), `cursor.py` (108), `openapi_examples.py` (55).
- Doors (`doors/`, 5,596 lines in 9 modules): `node.py` 876, `members.py` 877, `variables.py` 827, `schema.py` 1,349, `schema_search.py` 731, `sources.py` 478, `resolve.py` 273, `json_schema.py` 102, `health.py` 77.
- Models: `node_models.py` 458, `schema_models.py` 612, `source_models.py` 309, `resolve_models.py` 153, `node_view_models.py` 66, `origin_models.py` 41, `variables_table.py` 132.
- Domain logic outside doors: `node_view.py` 805, `availability.py` 743, `schema_document.py` 992, `schema_check.py` 641, `card_definition.py` 510, `card_reads.py` 428, `dataset_usage.py` 230, `origin_usage.py` 284, `un_terms.py` 264.
- Door contract: each door returns a `DoorContribution` (router, `classify`, `exception_types`, `exception_exemplars`, `registry_endpoints`, `public_paths`) (`dfo_platform.doors`), composed with `flatten` and `classify_by_door` (`app.py:222-260, 640-672`). Exemplars drive generated refusal bodies hashed into the capability token (`version.py:1-25`). The pattern is good (see section 10).
- Tests: `tests/graph_api` 39 files, about 19,000 lines, 622 `def test`; plus 118 files across `tests/` match "graph" by path.
- Docstring density: 2,660 of 14,208 lines (19%) are docstrings (ast count); module docstrings of 50-75 lines are common (`node.py:1-60`, `members.py:1-70`, `variables.py:1-110`, `schema.py:1-165`, `app.py` top 60).

### 9.2 One request end to end: `GET /api/graph/node/country/NGA`

1. Platform middleware binds trace id and `request_scope()` (`app.py:625-628`), which binds the current origin catalogue snapshot (`bound_catalogue(catalogue.snapshot())`) and the served graph release for the whole request.
2. Router: `{dcid:dcid}` uses `DcidConvertor` (`routing.py:19-30`); `get_node` (`node.py:814-825`) checks length ≤ 512 (`DcidTooLong` → 400, `node.py:191`), then `asyncio.wait_for(_build_response(...), 10 s)`.
3. `_build_response` (`node.py:724-739`): builds a `NodeKey` from generation stamp, code index, origin catalogue, coverage and membership builds (`node_cache.py`, `_lookup_keys` `node.py:703`) and tries `deps.node_entries` (TLRU, 2,048 entries, expires with the generation stamp). `as_of` requests skip the cache.
4. Miss: `_read` submits one job on the DCP-read executor (4 workers, refuses when all busy: `DcpExecutorSaturated` → 503 with backpressure headers, `deps.py`, `app.py:196-215`) which reads allowlisted arcs, classifies (`kinds.classify`), and batches one name read. `NodeNotHeld` → 404.
5. `_NodeBuilder.build` (`node.py:333-590`, about 260 lines) assembles the kind-specific block: group block from membership policy; place block; stat_var block with definition (`card_definition.py`) and availability (`availability.py` plus `card_reads.py`: one facet profile read awaited on the event loop, a names/types read, national currencies once per generation).
6. Result stored only when there is no transient gap; response via `gapped_public_json` (strong ETag, `public, max-age=300`, or `no-store`).
7. Failure path: exceptions are raised, then `classify_by_door` picks the first door whose classifier matches (`node.py:770-811`) and the platform renders RFC 9457.

### 9.3 Caches and lifetimes (what I found)

All registered with the generation provider (`resolved_generation.register(name, stats, clear)`, `app.py`), so a mixer generation change clears them. Counted from `app.py` and doors:

| Cache | Size / TTL | Key | Executor |
| --- | --- | --- | --- |
| `node_entries` (TLRU) | 2,048 (env `GRAPH_NODE_ENTRY_CACHE_SIZE`), expires with generation stamp | stamp, code index, catalogue, coverage, membership, dcid | n/a |
| `provenance_docs` (SingleFlight) | 512, flight deadline 10 s | dcid, catalogue build, generation | DCP-read (4) |
| `schema` (SingleFlight, 2 entries) | keep refusal 60 s (`SCHEMA_REFUSAL_TTL_SECONDS`); flight timeout 60 s; warm wait 20 s | generation token, code index hash, catalogue build | DCP-read |
| `dataset_usage` (1 entry) | per code index hash + coverage build | | own 1-worker pool |
| `un_terms` (1 entry) | key `UN_TERMS_KEY`, stamp = catalogue build + UTC date | | own 1-worker pool |
| `origin_usage` (2 entries) | per origin + release content key | | own 1-worker pool |
| `node_views` base/UN plus miss caches | 2,000 entries / 64 MiB each; misses 1,000; UN miss TTL | `NodeViewKey` | own `NODE_VIEW_FLIGHT_WORKERS=4` + 16 read threads |
| `schema_search` (TLRU) | 512 | stamp(s), release, catalogue, query, switches | own 16-worker pool |
| `variables` rows and table | last two builds kept apart from running builds, plus `_SELECTIONS_KEPT` filtered lists; 300 s catalogue recheck | catalogue, release, coverage, code index, UN switch | worker thread |
| `sources` body | `lru_cache(maxsize=1)` by catalogue build id (`sources.py:425`) | catalogue build | none |
| `members` catalogue lists | `lru_cache(maxsize=1)` (`members.py:340`) | build id | none |
| `json_schema` | `functools.cache`, process life | | |
| card reads: currencies, node facts | facts 20,000 entries, chunks of 500 | `card_reads.py` | DCP-read executor plus 2 driver threads |
| shared facet profile cache | process-wide, shared with Search and Datasets (`materialise.shared_profiles`) | | own executors |
| resolver pack | per release, about 20 MiB each while held (`deploy/graph.md`) | | resolvekit single worker |

At least 10 distinct thread pools or executors for one surface: DCP-read (4), schema-check (2), usage (1), un-terms (1), origin-usage (1), node-view flights (4), node-view reads (16), schema-search (16), card-read drivers (2), profile executors (shared), resolvekit (1), plus the schema build's own "up to 24 reads at once" and 16 "probe" threads (`deploy/graph.md:38`). The operator doc itself warns: "the graph can see the reads of the four shared workers, the two check workers, a build, the 16 workers of `GET /api/graph/schema/search` and those 16 probe threads at once". Concurrency policy is implicit in the sum of pool sizes spread over modules, not stated in one place.

Cache-key idioms are mixed: some key on generation stamp, some on catalogue build id, some on release content key vs release id ("Other values key on the release id", `deploy/graph-release.md`), some expire with the UTC day for the UN deployment (no generation token upstream).

### 9.4 How releases and builds load and swap

- **Graph release**: `GRAPH_RELEASE_URI` points at `format-<FORMAT>/current.json`; a builder job (Cloud Scheduler, every 2 minutes) reads Spanner, builds parts, gates, and flips the pointer last (`deploy/graph-release.md`). Serving processes open it at startup (fail startup if unavailable), bind it per request via `bound_served_release(release)` (`app.py:625-628`), and swap in the background: `ReleaseService` rechecks the pointer on request at most every 60 s (`packages/dfo-data-tools/src/graph_release/service.py:125`, `DEFAULT_RECHECK_SECONDS`), builds the new views in a thread, drains in-flight users of the old one, refreezes the heap. `follow_swaps(shared_resolver, release)` builds the resolver pack of a new release before it is served (`app.py:336-340`; `entity_resolution/shared.py:278-282`).
- **Origin catalogue**: separate pointer, `ORIGIN_CATALOGUE_URI`, rechecked every 300 s on request (`origin_catalogue/service.py:46`); each request binds its snapshot (`request_scope`). Different recheck interval and a different binding mechanism from the release (`bound_catalogue` vs `bound_served_release`), but surfaces always pair them.
- **Mixer generation**: `graph_generation` provider; stale stamp refresh waits up to 3 s on schema requests (`SCHEMA_GENERATION_WAIT_SECONDS`). Registered caches clear on change.
- Consequence: a request sees a self-consistent pair of (catalogue, release) but the DCP-side data (graph generation) can move between the release's build and the request. Caches therefore key on up to four version identifiers (generation, catalogue build, release content key or id, code index hash). `variables.py` docstring concedes that during rollouts (about 6 minutes) different instances serve different listings.
- Startup cost: `warm_schema`, `warm_un_terms`, `warm_variables` run beside the lifespan with a 20 s cap; dev instance start 61-90 s (`config.py:53-57`).

## 10. Patterns worth keeping

1. **One error vocabulary through RFC 9457 with machine pointers.** Every 400 names the offending member with a JSON pointer (`/limit`, `/cursor`, `/as_of`, `/rows/37/constraint_properties`); `ProblemSpec` carries `retryable`, `cause.code`, `Retry-After` (`node.py:770-801`, `schema.py:626-740`, `cursor.py`). Reuse exposed in `GRAPH_CODE_CATALOGUE` and the capability token.
2. **Doors as plug-in units** (`DoorContribution`: router + classifier + exception exemplars + registry endpoints) with exemplar-driven refusal rendering hashed into a capability token (`version.py:1-25`). Contract drift is detectable.
3. **Typed gaps instead of silent nulls**: `gaps` with permanent vs transient decides HTTP cache policy (`gapped_public_json`, `static_response.py:242-258`). Prevents caches storing degraded answers. Strong idea.
4. **Closed `kind` list with discriminated union** (`node_models.py:360-395`): a client switches on 16 values rather than on open `typeOf`.
5. **`links` on envelopes naming list routes** (`node_models.py:41-56`), plus `/roots` for entry points.
6. **Bound, stateless cursor** with explicit invalidation by digest (`cursor.py`), including a sort-key revision (`_ORDER_REVISION`) so a code change fails loudly.
7. **Frozen, content-hashed bodies** (`FrozenJSON`, strong ETag, gzip, 304) for tables served from memory; Parquet table with pinned writer for identical bytes across instances (`variables_table.py:36-39`).
8. **Bounded executor with admission control** (`DcpReadExecutor` refuses instead of queueing; `deps.py`, `app.py:196-215`), with `BACKPRESSURE_HEADERS`.
9. **Partial answers on search** (`unavailable[]` names failed legs, 200 unless all fail; `schema_search.py:1-60`).
10. **Batch endpoints index-aligned with inputs** (`resolve`, `nodes`), with per-entry outcomes in 200.
11. **Live-injectable composition** (`graph_surface(graph=..., resolver=...)`, `app.py:222-260`) supports offline tests.
12. **Contract documentation tied to constants** (`capabilities` publishes the same constants guards use, `capabilities.py:1-20`).

## 11. Problems observed

Format: ID. Title. Category | who | severity | confidence | evidence.

**P1. Origin selection has four spellings and two mechanisms.** inconsistency | SDK and explorer developers | high | verified. `/variables?origin=dfo|data_commons|un` (`variables.py` filter group), `usage/base`, `usage/un_system`, `terms/un_system` as path segments, `/schema/search?base=1&un=1` booleans (`schema_search.py:654-656`), `declared_by: dfo|base|un_system` (`schema_models.py` `DeclaredBy`), source envelope `data_commons` block. Same three origins, `base` ≡ `data_commons`, `un` ≡ `un_system`.

**P2. Schema family is five routes where one parameter would do.** duplication / naming | explorer back end, API consumers | medium | verified. `terms`+`terms/un_system` share `SchemaTerms`; `usage`+`usage/base`+`usage/un_system` share `DatasetUsage` (one adds `terms`, `schema_models.py:363-369`). Each has own builder, cache and executor (`app.py` lifespan: `usage_executor`, `un_terms_executor`, `origin_usage_executor`); `registry_endpoints` collapses six paths onto one registry id (`schema.py:1310-1318`), which shows they are not distinct enough to be separately catalogued. The reverse approach (one route, parameter) is used by `members`, so the surface has both idioms.

**P3. Eight routes are a back end for the website's schema explorer.** coupling / naming | other consumers; evolvability | medium | verified (consumer grep: `useExplorerData.tsx:40-45`, `useNodeView.tsx`, `useGraphSearch.ts`, `check.ts`). The explorer fetches six bodies on page load including `usage/base` at 3.9 MB raw; the SDK does not use schema routes. These routes carry the heaviest machinery (about 4,000 lines, six executors, retry semantics) for the narrowest audience, and share a URL namespace and OpenAPI doc with lookup routes.

**P4. Two error vocabularies for the same fault.** inconsistency | clients branching on errors | high | verified. "Node not held" is top-level `node_not_held` 404 on `/node`, `/members`, `/documentation`, `/variables` filters (`node.py:787`, `sources.py:280-290`, `variables.py:750-770`), but `404 not_found` with `cause.code: node_not_held` on `/schema/node/{dcid}` (`schema.py:626-650`, README error table). Also a `status:"not_held"` value in batch and resolve bodies, and a finding code `node_not_held` in `schema/check` (`schema_models.py:399`). The README acknowledges it (`schema.py:63-66`: "refuses with platform codes and names its reason in `cause.code`, where `GET /node/{dcid}` answers the Graph code at the top level").

**P5. `node` vs `nodes` and `members` vs `variables` differ in small semantic ways.** inconsistency | SDK authors | medium | verified. `/nodes` has no `as_of`; not-held is inline vs 404 (`node.py:742-768` vs `node.py:732-735`); an unknown filter on `/variables` returns 404 `node_not_held` rather than an empty list or 400 (`variables.py` classifier, README "Refusals"); `members?relation=variables` and `/variables` return overlapping data with different cursor semantics and sizes.

**P6. One route hides seven resources behind `relation`.** complexity / naming | API reader, OpenAPI consumers | medium | verified. `list_members` (`members.py:698-765`) takes `projection`, `as_of`, `source`, `unit`, `measurement_method`, valid only for some relations; the validity matrix lives in code (`members.py:716-734`) and prose (`members.py:1-70`), not in the schema. `items` is a union `CodeItem | FacetItem | MemberItem` without a discriminator. Combined with `limit` read by hand outside FastAPI validation. A client cannot tell from OpenAPI that `facets` takes filters.

**P7. Two cursor semantics under one name.** inconsistency | paging clients | medium | verified. Members cursors survive rebuilds; variables cursors are bound to a table digest and fail on rebuild or across instances for up to about six minutes during rollout (`cursor.py:8-14`, `variables.py` docstring about repeated `/cursor` refusals). A client must handle `/cursor` 400 as "restart the walk" for variables but not for members.

**P8. Most list-like routes are unpaginated and large.** performance / inconsistency | browsers, mobile | medium | verified. `/schema` (whole document), `/schema/terms`, `/schema/usage/*` (3.9 MB raw), `/sources`, `/roots`; `/schema/node` depends on byte caps that return 500. Only two routes page; `schema/check` has a third continuation idiom (`rows_checked`).

**P9. No content negotiation; format chosen by path, one-off.** inconsistency | clients | low | verified. Only Parquet via `/variables/table`; no `Accept`, no `format`. Snappy was chosen for one client library (`variables_table.py:30-34`). Cache lifetimes for equivalent bodies differ (60 s table, `no-cache` page, 300 s everything else).

**P10. Contract is specified in a 1,750-line README, much of it prose that duplicates code docstrings.** evolvability / testing cost | maintainers, doc readers | high | verified. `README.md`: 1,004 of 1,750 lines are code blocks (JSON examples), 94 table lines, 326 prose lines, but those prose lines are long (179 KB total, about 100 chars per line average, with paragraphs of 600+ chars, e.g. `README.md:30-40`, `1366-1380`). Each door module also carries 50-165 lines of module docstring repeating the same behaviour (`schema.py:1-165`, `variables.py:1-110`, `members.py:1-70`, `node.py:1-60`). `docs/guide/look-things-up.md` and `docs/reference.md` add a third and fourth copy. Statuses and `cause` codes are listed in the module docstring, in README, in the error table (`README.md:1724-1750`), in `look-things-up.md` troubleshooting, and in the classifier code. Errors should be a generated table from `exception_exemplars` (which already exist) rather than hand-kept. The size signals that there is no machine-readable behavioural spec for status codes, headers, caching and cursors; `response_model` documents bodies only, and error and header behaviour lives in prose.

**P11. `app.py` is a 672-line composition root with a 359-line lifespan and a 451-line `graph_surface`.** complexity | maintainers | high | verified (ast measure: `graph_surface` 451 lines, 63 branches; `lifespan` 359 lines, 54 branches; `_release_owned` 61 lines, 24 branches, `app.py:222, 281, 310`). It hand-wires about 12 executors, 9 registered caches, 3 "registration handles", and a manual teardown ladder in `_release_owned` that must mirror construction (`app.py:310-370`). Injected-vs-live branching doubles the paths (`graph`, `resolver`, `view_graph`, `un_view_graph`, `profile_graph`, `availability`, `indicators`, `un_graph`, `un_generation`, `coverage` all injectable; `app.py:196-260`).

**P12. Resource management is scattered and implicit.** operability / performance | operators | high | verified. At least 10 pools totalling several dozen threads (see 9.3); `deploy/graph.md:38` has to spell out the worst case in one cell of a table row because no single owner exists. Default DCP-read pool is 4 workers shared by resolve, node, members, documentation, schema build, card reads (`config.py:22`, `README.md:37`); a slow upstream can saturate it and 503 unrelated routes (stated in `deploy/graph.md:40`).

**P13. Cache keys carry up to four version identifiers.** complexity / operability | maintainers | medium | verified. Generation token, catalogue build id, release content key (or release id in places), code index hash, UN-day stamp (`node_cache.py:36-45`, `schema.py:1-20`, `variables.py` docstring, `deploy/graph-release.md` "Other values key on the release id"). Consistency across instances during rollouts is documented as best-effort (`variables.py`).

**P14. Three copies of the same upstream error mapping and many classifier tails.** duplication | maintainers | medium | verified. The `4xx upstream → 502 upstream_error, else 503` rule appears in `node.py:805-811`, `sources.py:310`, `resolve.py:226` (`400 <= upstream_status < 500`); `GraphDeadlineExceededError → 504` appears in each door classifier (node, sources, resolve, schema). `graph_read_problem` exists in `node.py:805` but is not reused by the others.

**P15. Fragile routing coupling to a slash-accepting path convertor.** complexity | anyone adding a route | medium | verified. `{dcid:dcid}` matches slashes, so `/node/{dcid}/members` must be registered before `/node/{dcid}` and "routes use disjoint literal prefixes" (`routing.py:12-14`, `members.py:68-70`, `sources.py:3`). `GET /documentation/{dcid}` exists as a literal prefix for the same reason. Order is by tuple position in `graph_surface` (`app.py` doors tuple). Dcid length is policed in handlers (512) not the route, so each handler repeats `if len(dcid) > ...` (`node.py:820`, `members.py:710`, `schema.py`).

**P16. Handlers bypass `response_model`.** testing cost | contract trust | medium | verified. All handlers return `JSONResponse`/`FrozenJSON` bytes; `response_model` is documentation only (`node.py:841-842`, `schema.py:1257`). OpenAPI can drift from bodies; only tests and the capability token catch it. `members.py` hand-builds the `limit` parameter schema (`limit_openapi`).

**P17. Capabilities document carries vestigial or constant fields.** dead code | clients reading it | low | verified. `doors[].live` is always true (`capabilities.py:192`, `test_capabilities.py:53`); `recipe_classes` always `[]` (`capabilities.py:155,195`); `_DOORS` names a non-existent `roots` door and omits `schema_check`, `documentation`, `health`. Surface description string omits schema, variables, roots (`app.py` `Surface(description=...)`).

**P18. Doc drift.** evolvability | readers | low | verified. `deploy/graph.md:7` route list misses `/variables` and `/variables/table`; `docs/dcp-api-usage.md` has no Graph content though listed as Graph documentation; `docs/reference.md:44` "communicates directly with DC" is inaccurate for about half the routes.

**P19. Overlap with Search catalogue and entity resolution.** duplication | maintainers, clients | medium | verified for catalogue overlap, inferred for resolution divergence. `/graph/variables` total equals Search catalogue `indicators` via a shared function but via separately built artifacts (`search.catalogue.job` vs per-request build); `/graph/sources` and `/graph/roots` overlap with catalogue's datasets and publishers counts; two public ways to resolve names (`POST /graph/resolve`, and Search's internal resolution with its own extraction and group logic, about 30 imports of `entity_resolution` in `src/search/engine`). Sharing is at package level, which is sound, but the two HTTP contracts model "resolve a place" separately.

**P20. Vocabulary inconsistency: dcid/ref, variable/StatVar/indicator, base/data_commons, door/card/surface.** naming | everyone | medium | verified. See section 3. `ref` in responses but `dcid` in requests; `DOCUMENTATION_PATH` formats `{ref}` for a `{dcid}` route (`refs.py:12`, `sources.py:447`).

**P21. Resolve `kinds` is a 10-of-16 subset with a separate closed list; `stat_var`, `unit`, `source`, `dataset`, `provenance`, `code_system` cannot be resolved by name.** inconsistency | developers expecting to resolve indicator names | medium | verified (`entity_resolution/types.py:42-53`, `resolve_models.py:44-46`). Indicator name resolution happens only in `schema/search` (explorer) and in Search, not in Graph `resolve`. A developer "looking up an indicator" has no name-lookup on the Graph lookup surface.

**P22. Mixed-type fields.** inconsistency | typed clients | low | verified. `ResolveResult.members: str | list[NodeRef] | None` (link or inline, `resolve_models.py:120`); `MembersPage.items: list[CodeItem | FacetItem | MemberItem]`; `SchemaCheckFinding.value: ConstraintValue | list[str]` and `served` same (`schema_models.py:520-533`). Needs discriminators or separate fields to generate clean clients.

**P23. Unauthenticated, any-origin CORS only for two routes.** operability | browser clients | low | inferred (CORS `public_paths` only on `/variables*`, `variables.py:820`; others not declared public). Intentional or not is not documented; the explorer uses the website proxy. The proxy, not the API, rate-limits (`app.py` docstring: 120 calls/min, fixed window in Postgres, fail-open "A call whose count fails goes through"); the API itself has no rate headers beyond backpressure `Retry-After` on 503.

**P24. Long hand-maintained numeric constants in docs.** evolvability | maintainers | low | verified. e.g. "at most 204 POSTs ... 599 when the front door refuses every POST" in `deploy/graph.md:38`, and `config.py:36-37` states "at most 596 POSTs" (different number, same quantity). The two numbers disagree (596 vs 599), which shows the hazard of prose-spec for derived numbers.

**P25. Complexity hot spots by function size and branching** (ast measure over `src/graph_api`):

| Function | Lines | Branch nodes | Path |
| --- | --- | --- | --- |
| `graph_surface` | 451 | 63 | `app.py:222` |
| `lifespan` | 359 | 54 | `app.py:281` |
| `_search` (schema search) | 173 | 37 | `doors/schema_search.py:476` |
| `classify_schema_exception` | 116 | 17 | `doors/schema.py:626` |
| `_check_row` | 107 | 33 | `schema_check.py:498` |
| `node_view._build` | 96 | 29 | `node_view.py:484` |
| `build_schema` | 95 | 10 | `schema_document.py:301` |
| `_release_owned` | 61 | 24 | `app.py:310` |
| `list_members` | 68 | 18 | `doors/members.py:698` |

Largest files: `README.md` 1,750, `doors/schema.py` 1,349, `schema_document.py` 992, `doors/node.py` 876, `doors/members.py` 877, `doors/variables.py` 827, `node_view.py` 805, `availability.py` 743, `doors/schema_search.py` 731. `doors/schema.py` mixes five routes, three caches and the classifier in one 1,349-line module.

**P26. What makes it hard to change** (synthesis). evolvability | maintainers | high | inferred from the above. A change to one concept (e.g. add an origin, rename `variables`, change cache policy) touches: the door module, its models, README (about 4 places), `look-things-up.md`, `reference.md`, `deploy/graph.md`, `capabilities`, `json-schema` token, `openapi_examples.py`, the website's `graphExplorer/wire.ts`, SDK generated types, and the hash-pinned capability token and refusal exemplars. 19,000 lines of tests (about 1.3 times the source) pin behaviour. Per-door classifiers repeat the same exception mapping.

## 12. Not verified

- I did not run the app or generate the live OpenAPI document; the route list is from `add_api_route` calls and docs, which agree on 21.
- I did not read `availability.py`, `card_reads.py`, `card_definition.py`, `node_view.py`, `schema_document.py`, `schema_check.py`, `un_terms.py`, `dataset_usage.py`, `origin_usage.py` in full. Statements about them come from module docstrings and call sites.
- The pass-through percentage (about one third) is a rough grouping by module purpose, not a measured request-time ratio.
- I did not measure production usage by route (PostHog not consulted); audience mapping rests on consumer clones (`website`, `sdk`, `ai`) by grep, which shows what code calls, not how often.
- I did not verify gzip/`Vary` headers on responses, or the exact `Cache-Control` on `/documentation` and `/schema/search` (the latter sets none in the door, `schema_search.py:680`; the platform may add defaults).
- I did not read `packages/dfo-data-tools` internals (`dc_graph`, `entity_resolution`, `code_index`, `origin_catalogue`, `graph_release`) beyond signatures and docstrings cited. `statvar_members` is imported only by `dataset_usage.py:45` (`FiveTuple`).
- `/api/v1` mirroring and `x-dfo-*` headers come from the platform (other slice).
- The `deploy/graph.md` vs `config.py` disagreement on the check's worst-case POST count (596 vs 599) is noted from text only; I did not recompute it.
