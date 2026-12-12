# A9 Mechanical inventory

Every number here comes from a script in `mechanical/`. Nothing is hand-counted unless it says so.
Run on branch `cc/festive-bardeen-ga77ab` (cut from `dev` at 5ec3231), 2026-12-12. All files named below live in
`evidence/mechanical/` (relative to this file).

## 0. What was and was not produced

Produced: all eight parts. Differences from the brief:

- **Closed issues: 34, not 200.** The repo has only 34 closed issues (pull requests dropped). All 34 are covered.
  Open issues: 200 (pull requests dropped). The brief's "216 open" presumably includes open pull requests.
- **Churn covers `origin/dev` (1,492 commits), not the local branch.** The deepened fetch landed in `FETCH_HEAD`
  only. History starts 2026-10-05 with a bulk "Snapshot of ONEcampaign/dfo-apis" (1.02 million inserted lines) and 13
  "Sync ONEcampaign/dfo-apis@..." or "Seed dev" commits up to 2026-10-14. Those 14 commits are excluded from churn
  counts. History before 2026-10-05 lives in another repository and is not measured here.
- **Env var counts are static and approximate.** They read `os.environ`/`getenv` with literal or module-constant names
  plus pydantic settings fields. Names built at run time are missed.
- **Duplication is a floor.** Pylint's `duplicate-code` and an AST function hasher only catch near-verbatim copies.
  Similar logic written differently is invisible to both.
- **OpenAPI covers the five surfaces mounted by `all_surfaces()`** (the conformance-test composition), not the worker
  app (`DFO_WORKER_SURFACE`, `POST /internal/datasets/operations/{operation_id}/run`), which is a separate ASGI app
  and was not dumped.
- **Paths are `/api/<surface>/...`.** There is no `/api/v1` prefix anywhere in the document, and `servers` is absent.
  The brief refers to `/api/v1`. Whoever uses that name should check what they mean.
- Issue text was read as data only; nothing was posted to GitHub.

Repo state: `git status` is clean. `.venv/` (from `uv sync --all-extras`, git-ignored) now exists in the repo. `uvx` tools
(radon, pylint) ran from uv's cache. `FETCH_HEAD` and the shallow file were updated by the fetch (not tracked).

How the app was built offline: `dump_openapi.py` mirrors `tests/conftest.py` (session graph release built by
`tests.graph_release.support.build_session_release`, fake origin catalogue, `SEARCH_GRAPH_BASE` placeholder,
`DFO_PUBLIC_SITE_URL`), then `create_app(all_surfaces())` and `app.openapi()`. It takes 9 s and needs no external service.
Plain `uv sync` was not enough: it omits the `api` extra (fastapi). `uv sync --all-extras` worked. `just` uses
`--extra engine --extra eval --extra datasets --extra graph`.

## 1. OpenAPI document

Files: `openapi.json` (1.1 MB), `routes.csv` (87 operations plus 57 excluded method-routes), `app_routes.json`
(every route found on the app, 98 entries), `schemas.csv`, `openapi_stats.json`, `problem_codes.json`.
Scripts: `dump_openapi.py`, `analyse_openapi.py`.

### Totals

| | operations | paths | schemas reachable from the surface | schemas owned only by it |
|---|---:|---:|---:|---:|
| search | 7 | 7 | 197 | 178 |
| datasets | 33 | 31 | 169 | 148 |
| graph | 21 | 21 | 120 | 115 |
| presentation | 21 | 18 | 55 | 48 |
| skills | 4 | 4 | 12 | 7 |
| platform (`GET /codes/{code}`) | 1 | 1 | 6 | 2 |
| **total** | **87** | **82** | **526 components** | 21 shared across surfaces, 7 unreachable |

Reachability walks `$ref` from each operation's bodies; reachable counts overlap, owned counts do not.

Methods: GET 62, POST 20, PUT 3, PATCH 1, DELETE 1. Operations with a request-body schema: 23. Deprecated operations: 0.
`securitySchemes`: none declared, although Presentation writes take an `x-dfo-write-token` header (declared as a plain
header parameter on 5 operations) and issue #90 says some doors are principal-gated.
Success statuses documented: 200 x80, 304 x4, 302 x4, 202 x3, 201 x3, 204 x1.
Error statuses documented: `default` on all 87, `400` on 64, `404` on 1 (`GET /api/datasets/operations/{operation_id}`),
`500` on 1. No operation documents 401, 403, 409, 413, 422, 429, 503 or 504, though the code registry has `timeout`,
`service_unavailable`, `allowance_exhausted`, `refresh_not_permitted` and similar.

### Routes registered on the app but excluded from the document (`include_in_schema=False`)

57 method-routes. Every other registered route is in the document.

- 4 FastAPI docs routes: `/openapi.json`, `/docs`, `/docs/oauth2-redirect`, `/redoc` (GET, HEAD).
- 7 `refuse_malformed_id` catch-all routes on Datasets (`datasets_api/routing.py`, `build_id_grammar_refusal_router`),
  each registered for all 7 methods (DELETE GET HEAD OPTIONS PATCH POST PUT) = 49 method-routes. They match a malformed id at
  `/api/datasets/{id}`, `/{id}/options`, `/{id}/{content_version}`, `/{id}/{content_version}/pin`, `/observations`, `/file` and
  `/definition`. All share one `operation_id` (`datasets_refuse_malformed_id`). They turn a malformed id into a problem document
  instead of a 404 or 405.
- FastAPI 0.165 builds routes lazily (`_IncludedRouter`), so `app.routes` has 10 entries. The script walks
  `effective_candidates()` to expand them. A plain walk of `app.routes` sees 4 routes plus 6 opaque includes.

### Per-surface shape (from routes.csv)

- Every surface has `GET <prefix>/healthz`. `capabilities` exists on search, datasets, graph, presentation. `json-schema`
  exists on search, datasets, graph. Skills has neither. Presentation has no `json-schema`.
- Search: 3 POST resolution doors (`resolve`, `options`, `stated-scope`) plus `catalogue` and the three platform routes.
- Graph: 21 read-style operations, 3 of them POST (`resolve`, `nodes`, `schema/check`), none mutating.
- Presentation is the only surface with PATCH, PUT and DELETE.

### 20 largest schemas by property count (`schemas.csv`; property count, then `$ref` nesting depth)

ResolvedSpec 39 (7); search `CapabilityCaps` 23 (0); Step 19 (2); datasets `Capabilities` 19 (1); ProblemDetails 19 (2);
AnalysisReady 18 (6); DefinitePart 18 (9); SourceBlock 18 (1); WarningModel 18 (2); CandidatesPart 17 (10);
CreateReplyResponse 17 (3); NoData 17 (9); NoDataPart 16 (10); ShareSlotCardResponse 16 (3); Manifest 15 (5);
MoveFactsModel 15 (1); ResubmitPlaceholderEntry 15 (6); SchemaNode 15 (1); UnsupportedPart 15 (7); AnalysisVerified 14 (2).

### Nesting depth

Depth is the longest chain of `$ref` hops from a schema (cycles cut). Deepest schemas: `Resolution` 11, `CandidatesPart` 10,
`NoDataPart` 10, `CandidateSet` 9, `DefinitePart` 9, `NoData` 9, `AnalysisRequest` 8, `NearestRealSpec` 8, `PartSource` 8, `Spec` 8.
Deepest response roots: `POST /api/search/resolve` 11, `POST /api/graph/nodes` 7, `GET /api/graph/node/{dcid}` 6,
`POST /api/datasets/analysis` 6, then five Datasets reads at 5. Search's main door answers with an 11-level graph of types.

### Problem codes (`problem_codes.json`, from each `Surface.codes`)

Entries per catalogue: search 22, datasets 76, presentation 17, skills 2, graph 1 (`node_not_held`), platform 22
shared. 140 distinct codes in total and no code is defined by two catalogues. Graph also raises platform codes (`not_found`,
`request_invalid`, `upstream_error`, `service_unavailable`, `upstream_rate_limited`) and uses `cause.code` values
(`check_busy`, `graph_not_advancing`, `listing_incomplete`, `node_view_too_large`) that are second-level causes, not catalogue codes.
Datasets owns 54% of all codes.

## 2. Naming consistency (`naming-findings.txt`, script `naming.py`)

Field casing is more consistent than the brief's suspicion suggests. Path, operationId, pagination and identifier naming are not.

**Field casing.** 2,377 property names across all components: 894 snake_case, 1,478 single-word, 4 SCREAMING
(`ReleaseLimits.MAX_LINE_CHART_SERIES`, `MAX_SERIES_PER_COMPONENT`, `MAX_TABLE_ROWS`, `MAX_POINTS_PER_SERIES`), 1 camelCase
(`Binding.measurementMethod`, which mirrors the Data Commons property). No schema mixes snake and camel. No kebab fields.

**Schema (component) names.** 496 PascalCase; 12 with a leading underscore or hyphen (`_Ref`, `_RefArtifact`,
`_RefMember`, `_RefRendering`, `_RefSpec`, `_Text`, `_OptionalText`, `_ContentVersion`, `_ExportFrame`, `_ExportSlot`,
`Scope-Input`, `Scope-Output`); 18 module-path-qualified (`datasets_api__capabilities__Capabilities`,
`graph_api__capabilities__Capabilities`, `search__engine__capabilities__Capabilities`, and the same triple for `CapabilityCaps`
and `CodeIndexStamp`). Three surfaces each define `Capabilities`, `CapabilityCaps` and `CodeIndexStamp` under the same base name.
FastAPI qualified them because it could not merge them, so Python module paths leak into public type names.

**Path style.**
- Plural collections: `/datasets`, `/shares`, `/components`, `/exports`, `/frames`, `/skills`, `/sources`, `/variables`.
  Singular or mixed: `/node/{dcid}` next to `/nodes` (POST batch), `/graph/schema` and `/graph/schema/node/{dcid}`,
  `/release`, `/share-sample`, `/catalogue`, `/documentation/{dcid}`, `/roots`.
- Datasets puts the resource id at the top (`/api/datasets/{id}`, `/{id}/{content_version}/...`) and also has
  `/derived/{id}/{content_version}`, `/frames/{spec_id}/{content_version}/recipe`, `/recipes/replays/{replay_key}`.
  Literal first segments (`heads`, `register`, `analysis`, `exports`, `frames`) share the position of `{id}`. That is why the
  id-grammar refusal router exists.
- Verbs and RPC segments in paths: `resolve`, `options`, `stated-scope`, `register`, `refresh`, `publish`, `pin`,
  `anchor`, `check`, `render`, `snapshot`, `import`, `members`, `table`, `search` (16 distinct). 20 POST operations,
  of which 3 are noun collections creating things (`POST /datasets`, `/presentation/components`, `/presentation/shares`).
- Segment spelling: `json-schema`, `stated-scope`, `share-sample` (kebab) beside `un_system` (snake, 2 paths:
  `/graph/schema/terms/un_system`, `/graph/schema/usage/un_system`).
- Same noun at different forms: `files/{digest}` and `file` (singular) are siblings under `/{id}/{content_version}` and
  `/derived/{id}/{content_version}`. `renderings/{content_version}` (Datasets) against `render` (a verb, Presentation).
  `frames` appears in Datasets (`/datasets/frames/refresh`, `/publish`, `/{spec_id}/.../recipe`, all writes) and in Presentation
  (`/presentation/frames/...`, reads).
- `/codes/{code}` sits outside every surface prefix.

**operationId.** All 87 unique and shaped `<surface>_<verb>_<noun>`. Verb token: get 48, read 10, post 9, list 7, resolve 2,
put 2, create 2, and register, mint, refresh, revise, render, replace, delete once each. Synonyms for one idea: `get`,
`read` and `list` for GETs (`datasets_read_heads`, `presentation_read_component`, `graph_get_node`, `graph_list_members`);
`post` used as a verb 9 times (`datasets_post_pin`, `datasets_post_analysis`, `presentation_post_share_snapshot`) where others say
`create`, `mint` or `register`. Method and verb disagree on 3: `search_list_options` (POST), `search_read_stated_scopes` (POST),
`graph_get_nodes` (POST). Two PUTs use different verbs: `presentation_put_share_import` and `presentation_replace_share`.

**Pagination.** Only 6 operations take `limit`, 4 also take `cursor`. Names and shapes diverge:
- Request: `cursor` (4 ops) against `before` (share history). `limit` default 100 (versions, description values, share history,
  share-sample), 200 (graph members), 1000 (graph variables). Maximum 500, none, 1000, 5000, 500, 500 in the same order of
  first appearance (versions 500, description values none, members 1000, variables 5000, history 500, share-sample 500).
  `GET /api/datasets/{id}/{content_version}/description/values` has `limit` with no minimum or maximum.
- Response: `next_cursor` on 4 page types (`DatasetVersionsPage`, `MembersPage`, `VariablesPage`, `DescriptionValuesPage`) against
  `next` on `ShareHistoryResponse`. The item array is `versions`, `items`, `items`, `items`, `served`. `complete` appears on 4 types and
  `total` on 2 only. `share-sample` takes `created_after`, `created_before` and `limit` with no cursor.
- Every other list-like read (`/api/skills`, `/api/graph/sources`, `/api/graph/roots`, `/api/search/catalogue`) has no
  pagination parameters.

**Identifiers.** Same or related concepts, many names:
- Dataset identity: `spec_id` (38 schemas), `id` (path parameter on 17 Datasets operations and a property on 18 schemas),
  `{spec_id}` in the frames and recipe paths, `dcid` (Graph path), plus `component_id`, `share_id`, `export_id`, `operation_id`,
  `replay_key`, `skill_id`, `composition_id`, `option_id`, `group_id`, `shape_id`, `choice_id`, `recipe_id`.
- Versions: `content_version` (34 schemas, 15 path and 3 query uses), `schema_version` (27), `capability_version` (8),
  `catalog_version` (6) beside `catalogue_version` (1), `identity_version`, `format_version`, `frame_content_version`,
  `stored_frame_content_version`, `base_content_version`, `frame_version`, `rule_version`, `version`, `revision` (13 schemas, a path
  parameter on 3) and `composition_revision`.
- Digests: `artifact_digest`, `output_digest`, `member_digest`, `family_member_digest`, `digest` (path), `stored_output_digest`.
- `revision` is a path variable on some routes and a query parameter on others. `component_id` is a path variable on 5 and a query
  parameter on 2. `write_token`, `composition_write_token` and `write_token_sha256` name related ideas.
- `retry_after_s` against `retry_after_ms`. `count`, `total`, `total_count`, `member_count`, `served_count`, `stat_var_count`,
  `statvar_count` and `series_count` coexist.

## 3. Import graph (`imports.csv`, `import_graph_summary.json`, `module_imports_*.csv`, `module_cycles_top_level.json`, `imports.py`)

27 top-level packages: 10 under `src/`, 17 under `packages/` (`dfo-data-tools` 16, `dfo-analysis-engine` 1). Source only.
AST walk, with each import tagged top-level (import time), lazy (inside a function) or `TYPE_CHECKING`.

**Findings the brief asked for**
- **Anything in `packages/` importing `src/`: none.**
- **One API surface importing another: yes, in two places.**
  - `datasets_api` imports `search` (11 top-level statements) in 4 modules: `kinds/spec_id.py`, `doors/definition.py`,
    `doors/observations.py`, `doors/mint_inventory.py`. It takes `search.models`, `search.role_kinds`, `search.scope_window` and
    `search.observations`: shared logic that lives in the Search package, not in a shared library.
  - `presentation_api` imports `datasets_api` (56 top-level statements) and `datasets_api` imports `presentation_api` lazily (3).
    `presentation_store` imports `datasets_api` (14 top-level) and `datasets_api` imports it lazily (6, plus 3 `TYPE_CHECKING`).
    So `datasets_api`, `presentation_api` and `presentation_store` form one strongly connected component.
  - `graph_api` and `skills_api` import no other surface. `search` imports no other surface.
  - `dfo_apis` (composition) imports the five surfaces lazily plus `materialise`, which is the intended direction.
- **Cycles.** Package level, over import-time edges: one cycle of 12 packages, all in `dfo-data-tools`: `code_index`,
  `dc_graph`, `dc_sdmx`, `dfo_platform`, `entity_resolution`, `graph_generation`, `graph_release`, `materialise`,
  `origin_catalogue`, `series_coverage`, `statvar_members`, `unit_words`. Pairs with import-time edges both ways (top-level
  counts, A to B / B to A): `code_index`/`graph_release` 1/20; `code_index`/`unit_words` 1/1; `dfo_platform`/`graph_generation`
  1/3 (the platform imports a domain package at `dfo_platform/single_flight_cache.py:61`); `entity_resolution`/`graph_release` 4/1;
  `graph_release`/`materialise` 3/4; `graph_release`/`origin_catalogue` 8/2; `graph_release`/`series_coverage` 7/2;
  `materialise`/`series_coverage` 6/3. Counting lazy and `TYPE_CHECKING` imports adds the `datasets_api` cycle above.
  Module level, import-time edges: 5 strongly connected groups of 104 modules in `search.engine`, 30 in `datasets_api` (doors,
  `analysis`, `current`, `app`, ...), 7 in `entity_resolution`, 5 in `materialise`, 3 in `graph_generation`.
  Caveat: `from pkg import name` resolves to the package `__init__`, so a re-export can add an edge. Members are in
  `module_cycles_top_level.json`.

**Implied layering** (edges from `imports.csv`)
1. Foundations with high fan-in: `dfo_platform` (imported by 23 packages), `graph_release` (12), `code_index` (11), `dc_graph` (11),
   `materialise` (10), `origin_catalogue` (10), `graph_generation` (10). These should be leaves, but they sit in the 12-package cycle.
2. Domain services in `dfo-data-tools`: `materialise`, `series_coverage`, `entity_resolution`, `description`, `assembler`,
   `skills_index`, `statvar_members`, `artifact_publication`, plus `dfo_analysis_engine`.
3. Stores in `src`: `artifact_store`, `dataset_store`, `presentation_store`, `spec_registry`. `datasets_api` imports `dataset_store`
   86 times, `spec_registry` 47 and `artifact_store` 50.
4. Surfaces: `search` (imports 15 packages), `datasets_api` (22), `graph_api` (13), `presentation_api` (12), `skills_api` (2).
   `datasets_api` depends on 22 of the 26 other packages, with `materialise` the heaviest edge (233 statements).
   `search` depends on `code_index` 328 statements, `materialise` 216, `series_coverage` 97, `origin_catalogue` 93.
5. Composition: `dfo_apis`, imported by no other package.
Direction is mostly clean and breaks in two places: Datasets with Presentation, and the foundation cycle. `search` is imported only by
`datasets_api` (11 statements) and `dfo_apis`.

**Module-level pass** (`module_imports_search_engine.csv`: 235 modules; `module_imports_datasets_api.csv`: 130 modules; counts are
distinct importing or imported modules within the group)

`search.engine`, 20 most imported: clients.graph 73, retrieval.bound_values 69, errors 69, shape 67, config 60, region.codes 51,
region.result 49, bind 47, extract 40, retrieval.read_plan 39, qualifier_match 39, degraded_reads 39, clients.sdmx 38,
region.state 37, envelope 34, retrieval.retrieve 32, clients.llm 28, departures 26, retrieval.facts 26, retrieval.member_facts 26.
20 most importing: region.phase_rank_bind 54, region.phase_place_materialise 54, region.state 49, region.pipeline 48,
entry.raw_text 41, region.phase_answer 38, region.candidate_collapse 36, entry.dataset_resubmit 36, region.promote_ground 35,
region.candidate_grounding 34, app 33, region.phase_election 32, entry.parsed 31, region.grounding 30, core 30,
region.candidates 27, region.resubmit_promote 25, region.option_coverage 25, region.promote_state 23, fanout 23.

`datasets_api`, 20 most imported: manifest_models 34, config 34, timings 32, mint_models 31, store_errors 28, versions 26,
render 24, operation_store 21, deps 20, ledger 18, current 18, `datasets_api` (package) 17, backpressure 17, openapi_examples 17,
admission 16, doors.mint_errors 14, recipe_store 14, refusals 14, operations.task_client 14, codes_snapshot 14.
20 most importing: maintenance 42, current 36, app 34, analysis_roots 30, doors.derived 30, doors.definition 29,
doors.analysis 29, doors.meta 28, exports 27, doors.files 26, operations.move_facts_refill 24, doors.mint 23, doors.snapshot 22,
doors.publish 22, render 22, operations.worker 21, doors.exports 20, serve 20, analysis 19, deps 19.

## 4. Size and complexity (`size_by_package.csv`, `functions_longest.csv`, `complexity_top200.csv`, `radon_cc.json`, `radon_mi.json`)

Source only, excluding tests. 906 files, 436,555 physical lines, 14,923 function definitions (nested functions and methods included).

| package | files | lines | functions | mean fn len | max fn | fn >100 lines | modules >1000 lines |
|---|---:|---:|---:|---:|---:|---:|---:|
| search | 345 | 171,331 | 5,583 | 21.1 | 489 | 137 | 49 |
| datasets_api | 130 | 85,566 | 2,737 | 21.5 | 507 | 59 | 23 |
| materialise | 58 | 35,938 | 1,338 | 19.2 | 291 | 31 | 10 |
| dfo_analysis_engine | 38 | 20,990 | 658 | 19.5 | 305 | 18 | 5 |
| code_index | 20 | 15,506 | 480 | 18.2 | 366 | 5 | 6 |
| graph_api | 42 | 14,250 | 456 | 17.7 | 451 | 5 | 1 |
| origin_catalogue | 25 | 13,689 | 618 | 13.8 | 353 | 3 | 4 |
| assembler | 34 | 10,484 | 376 | 19.7 | 237 | 9 | 1 |
| graph_release | 20 | 9,149 | 349 | 16.4 | 111 | 1 | 3 |
| dfo_platform | 37 | 7,560 | 350 | 13.0 | 135 | 1 | 1 |
| presentation_api | 25 | 7,419 | 186 | 25.0 | 370 | 6 | 1 |
| description | 12 | 5,916 | 276 | 13.7 | 111 | 1 | 2 |
| presentation_store | 12 | 5,369 | 186 | 21.6 | 243 | 1 | 2 |
| series_coverage | 10 | 5,081 | 202 | 18.1 | 114 | 1 | 1 |
| statvar_members | 6 | 4,382 | 156 | 20.0 | 214 | 3 | 1 |
| dc_graph | 6 | 4,196 | 169 | 20.1 | 173 | 1 | 1 |
| entity_resolution | 13 | 4,099 | 190 | 12.9 | 138 | 2 | 1 |
| (10 smaller packages in `size_by_package.csv`: none has a function over 163 lines, 3 have a module over 1,000) | | | | | | | |
| **total** | 906 | 436,555 | 14,923 | | | **289** | **115** |

Function length is `end_lineno - lineno + 1`, docstrings included. 115 of 906 modules (13%) exceed 1,000 lines. Largest single
modules include `datasets_api/maintenance.py` (about 7,900 lines), `search/engine/region/phase_rank_bind.py` (8,043) and
`datasets_api/analysis.py` (5,797). The 200 longest functions are in `functions_longest.csv` (longest: 507 lines in `datasets_api`,
489 in `search`).

**Cyclomatic complexity (radon).** 14,194 functions and methods scored: A 10,631, B 2,307, C 991, D 178, E 49, F 38. Mean 4.55.
265 functions above CC 20, 15 above 50. Above 20 by package: search 158, materialise 26, datasets_api 25, code_index 11,
dfo_analysis_engine 8, assembler 6. 28 of the 40 most complex are in `search`, 4 in `materialise`, 4 in `datasets_api`, 2 in `code_index`.

Top 15 of the 40 requested (CC, file, function, line; the top 200 are in `complexity_top200.csv`). Ranks 16 to 40 are CC 40 to 52 and are mostly in `search/engine/region`, `search/engine/entry` and `search/render`:

| CC | file | function | line |
|---:|---|---|---:|
| 93 | packages/dfo-data-tools/src/code_index/query.py | CodeIndex.__init__ | 531 |
| 88 | src/search/engine/entry/raw_text.py | _prepare_extraction | 1512 |
| 74 | src/search/engine/region/phase_rank_bind.py | _query_records | 5489 |
| 74 | packages/dfo-data-tools/src/materialise/reshape.py | groupby_sum | 585 |
| 70 | src/search/engine/retrieval/derive.py | _build_group_shape | 683 |
| 60 | packages/dfo-data-tools/src/materialise/place_scope.py | _read_default_presence | 622 |
| 58 | src/search/engine/retrieval/standard.py | standard_resolve | 1518 |
| 57 | src/datasets_api/render.py | _reshape_groupby_collapse | 730 |
| 55 | src/search/engine/region/phase_rank_bind.py | _prune_and_rank | 1571 |
| 55 | src/datasets_api/render.py | render_and_store | 3640 |
| 53 | packages/dfo-data-tools/src/materialise/reshape.py | fold_pivot_chunks | 1502 |
| 52 | src/search/engine/region/requirements.py | judge | 293 |
| 52 | src/search/engine/region/pipeline.py | _fill_gap | 1337 |
| 52 | src/search/engine/region/phase_intake.py | _phase_resolve_places | 129 |
| 51 | src/search/engine/entry/dataset_resubmit.py | handle | 755 |

**Environment variables read in code** (`env_vars_by_package.json`, `envvars.py`; static, lower bound). Distinct names: search 126,
datasets_api 83, origin_catalogue 16, dataset_store 15, graph_release 13, graph_api 10, dfo_platform 10, presentation_api 6, dfo_apis 5,
presentation_store 4, graph_generation 4, artifact_store 3, entity_resolution 2. Total 289 distinct names. Direct `os.environ` and
`getenv` reads with literal names are rare (15 sites). Settings classes carry the rest (184 annotated fields on classes that inherit
`BaseSettings` directly). Prefixes in use: `DFO_`, `SEARCH_`, `GRAPH_`, `DATASETS_`, `DATASET_STORE_`, `PRESENTATION_`,
`PRESENTATION_STORE_`, plus aliased names (`ORIGIN_CATALOGUE_URI`, `GRAPH_RELEASE_URI`, ...). Seven `BaseSettings` classes use
`env_prefix="DATASETS_"` in two modules (`config.py`, `maintenance.py`), and `SEARCH_` settings are split over three modules
(`engine/config.py`, `observations.py`, `scope_window.py`). Starting the composed app needs at least `SEARCH_GRAPH_BASE`,
`DFO_PUBLIC_SITE_URL`, a graph release URI and an origin catalogue URI (found by trying to start it).

## 5. Duplication (`clone_groups_pylint.csv`, `clone_groups_pylint_min6.csv`, `clone_functions_*.csv`, `helper_name_families.csv`, `pylint_dup*.txt`)

Duplication is low by these detectors.

- Pylint `duplicate-code`, 12-line minimum, comments, docstrings, imports and signatures ignored, all 27 packages: **14 clone groups,
  354 redundant lines** (copies minus one) out of 436,555, 5 of them across packages. At a 6-line minimum: **99 groups, 1,307 redundant
  lines**, 17 across packages. The brief asked for 30 groups. At 12 lines there are only 14, so the 6-line run supplies the longer list.
- AST function hash (functions of 8 lines or more, stubs and docstrings ignored): **16 groups of identical bodies (232 redundant
  lines, 7 across packages)** and **55 groups equal after abstracting names and constants (864 redundant lines, 16 across packages)**.

Largest clone groups (copies x lines, modules; full list in the CSVs):
1. 4 x 19 and 5 x 11: `datasets_api.version`, `dfo_platform.version`, `graph_api.version`, `skills_api.version` (and
   `presentation_api.version` at 11 lines). One `version.py` per surface with the same body.
2. 2 x 53: `datasets_api.version:80-133` and `graph_api.version:52-104` (`_render_body_exemplars`; three copies once
   `skills_api.version` is included by structure).
3. 2 x 29 and 2 x 19: `dataset_store.provider` and `presentation_store.provider` (`close_shared_pool` is identical, 24 lines).
4. 2 x 29: `search.heading.words:7-36` and `search.render.what:77-104`.
5. 2 x 28: `datasets_api.operations.move_facts_refill:804-832` and `operations.renewal:158-185`.
6. 2 x 24: `presentation_api.doors.components:380-404` and `doors.frames:105-123`.
7. Search entry doors: `search.engine.entry` `dataset_resubmit`, `parsed`, `raw_text`, `multi` share 3 x 11, 4 x 7, 3 x 8, 2 x 21 (`parsed:875-896` and `raw_text:2564-2591`), 2 x 16 (`parsed:792-808`, `raw_text:2410-2457`) and 2 x 14 blocks.
8. Other Search pairs: `search.engine.region.phase_answer:891-912` and `promote_finalize:88-112` (`_preview_reader`, identical, 21 lines);
   `search.engine.sources.mint:86-107` and `search.models.vocab:206-222` (2 x 21); `search.engine.region.observations.dispatch` and
   `observations.fetch` (2 x 18, 2 x 14); `search.engine.app:1169-1186` and `search.engine.deps:118-132` (2 x 17);
   `search.catalogue.service:95-111` and `origin_catalogue.service:155-171` (2 x 16).
9. Datasets: `datasets_api.schema:418-438` and `search.engine.app:399-427` (schema-document response schema, 2 x 20);
   `datasets_api.current:287-306` and `mint_deps:45-63`; `doors.definition` against `doors.mint` and `doors.mint_inventory` (2 x 15, 2 x 14).
10. `dfo_analysis_engine.engine`: `quotient_of` and `share_of` repeat three blocks (2 x 18, 2 x 15, 2 x 14); `compare`, `paired` and
    `sum_of` repeat one (3 x 8). `origin_catalogue:80-95` and `series_coverage:34-52` (package `__init__`, 2 x 15).
11. Identical function bodies across packages: `register` x3 (`graph_api/origin_usage.py:101`, `graph_generation/fake.py:26`,
    `origin_catalogue/graph.py:567`); `observation_facets` x3 (`search/engine/clients/graph_client.py:568`,
    `dc_graph/client.py:2566`, `origin_catalogue/graph.py:1037`); `_flatten_bound_entities` x2 (`materialise/generation.py:4400`,
    `materialise/facets.py:1703`).
The remaining groups to 30 and beyond are in `clone_groups_pylint_min6.csv`.

Pattern: copies cluster where **parallel doors** exist (`entry/parsed.py`, `entry/raw_text.py` and `entry/dataset_resubmit.py` in Search;
`doors/definition`, `doors/mint`, `doors/mint_inventory` in Datasets) and where **each surface carries its own copy of a platform
utility** (`version.py` x5, `provider.py` x2 for two stores, capabilities models x3).

**Helper-name families** (`helper_name_families.csv`; AST definitions of functions whose name starts with each stem):
normali[sz]e 34 definitions under 31 distinct names; canonical 41 definitions, 41 names; digest 47 definitions, 38 names; slug 5;
fold 54 definitions, 48 names; tokeni[sz]e 3. The guess that identical helpers are redefined in many places is **not supported for these
stems**. The most repeated names are `_first` (6 definitions in 4 packages), `_digest` (5 in 4 packages), `_folded` (4 in one package)
and `normalised` (3). Names that repeat widely are method names on protocols and fakes: `read` 56 definitions in 10 packages,
`add` 33, `node_arcs_many` 30 in 10 packages, `node_subjects` 24 in 8, `_run` 20 in 7, `source_key` 15 in 6, `from_env` 10 in 5,
`lifespan` 10 in 5, `register` 9 in 5. That is the graph-client protocol implemented by fakes and adapters in several places
(`dc_graph`, `origin_catalogue.graph`, `statvar_members`, `search.engine.clients`), not helper copy-paste. The sprawl is in vocabulary:
41 `canonical*` and 38 `digest*` names, each defined once.

## 6. Churn and age (`churn_summary.json`, `churn_by_package.csv`, `churn_by_file.csv`, `hotspots.csv`, `churn.py`, `gitlog_numstat.txt`)

Basis: `origin/dev`, 1,492 commits, 2026-10-05 to 2026-12-12 (346 merge commits). 1,146 non-merge commits, of which 14 are bulk imports
(excluded), leaving 1,132. Types by conventional prefix (non-merge, non-import): fix 623, feat 177, test 120, perf 58, docs 57,
refactor 39, chore 28, build 16, ci 9, revert 3, eval 2. Overall fix to feat ratio 3.5.

**Commits per week** (non-merge, non-import; week starts Monday): 10-12: 9; 10-19: 226; 10-26: 73; 11-02: 7; 11-09: 24; 11-16: 106;
11-23: 235; 11-30: 440; 12-07: 12 (partial week). Including merges: 15, 24, 275, 73, 7, 27, 148, 279, 632, 12. Output is bursty (one
week carries 39% of commits) and rising.

**Commits touching each package** (a commit counts once in each package it touches), with fix to feat ratio and lines changed
(`churn_by_package.csv`):

| package | commits | feat | fix | fix/feat | lines changed |
|---|---:|---:|---:|---:|---:|
| datasets_api | 488 | 82 | 323 | 3.9 | 129,511 |
| search | 386 | 70 | 251 | 3.6 | 143,374 |
| materialise | 128 | 27 | 69 | 2.6 | 26,105 |
| code_index | 105 | 32 | 55 | 1.7 | 16,163 |
| graph_release | 83 | 27 | 40 | 1.5 | 14,457 |
| dataset_store | 71 | 17 | 43 | 2.5 | 4,033 |
| dfo_analysis_engine | 67 | 16 | 36 | 2.3 | 30,631 |
| presentation_api | 57 | 22 | 27 | 1.2 | 7,963 |
| graph_api | 55 | 19 | 23 | 1.2 | 11,852 |
| dfo_platform | 43 | 20 | 15 | 0.75 | 3,448 |
| entity_resolution | 27 | 5 | 19 | 3.8 | 6,428 |
| statvar_members | 17 | 2 | 8 | 4.0 | 2,920 |
| skills_api | 10 | 4 | 2 | 0.5 | 293 |
| (other packages: see `churn_by_package.csv`) | | | | | |
| (tests) | 1,009 | 171 | 606 | 3.5 | 659,733 |
| (docs / deploy / root / scripts / .github / corpus) | 282 / 155 / 187 / 79 / 65 / 53 | | | 2.0 / 2.6 / 1.3 / 1.4 / 2.2 / 4.7 | |

Fragile by ratio and volume: **datasets_api (3.9)** and **search (3.6)**, with **entity_resolution (3.8)** and **statvar_members (4.0)**
on small counts, and the eval **corpus** (4.7). Stable by ratio: `dfo_platform` (0.75), `skills_api`, `dc_sdmx` (0.5) and `artifact_store` (0.67).
66% of commits touching `datasets_api` are fixes (323 of 488). Most-used commit scopes: search 290, datasets-api 154, datasets 153, eval 57,
analysis 54, deps 30, maintenance 29, graph_release 28, materialise 27, code-index 20, deploy 20, recipes 19, analysis-engine 16.

**Most-changed source files** (commits touching, fix commits, current lines; top 40 in `churn_by_file.csv`, first 20 here):
datasets_api/analysis.py 139 (94 fix, 5,797 lines); datasets_api/maintenance.py 124 (88, 7,930); datasets_api/current.py 99 (57, 3,186);
search/engine/region/phase_rank_bind.py 97 (70, 8,043); datasets_api/render.py 95 (58, 4,869); datasets_api/analysis_roots.py 88 (55, 3,287);
datasets_api/doors/analysis.py 75 (46, 1,725); datasets_api/config.py 68 (43, 1,048); datasets_api/version_store.py 67 (48, 2,311);
search/engine/region/pipeline.py 65 (37, 1,953); search/engine/region/state.py 65 (43, 2,322); datasets_api/versions.py 59 (38, 950);
search/engine/region/phase_election.py 59 (41, 2,535); datasets_api/serve.py 57 (34, 1,588); search/engine/retrieval/bound_values.py 49 (32, 4,849);
search/engine/region/phase_place_materialise.py 48 (33, 3,732); code_index/declarations.py 47 (25, 2,494); datasets_api/doors/derived.py 47 (32, 1,050);
datasets_api/recipe_store.py 46 (37, 1,669); code_index/export.py 45 (25, 3,258). 12 of the top 20 are in `datasets_api`, 6 in
`search/engine`, 2 in `code_index`.

**Hot spots**, commits touching x current lines (`hotspots.csv`), top 10: `datasets_api/maintenance.py` 983,320 (124 x 7,930);
`datasets_api/analysis.py` 805,783; `search/engine/region/phase_rank_bind.py` 780,171; `datasets_api/render.py` 462,555;
`datasets_api/current.py` 315,414; `datasets_api/analysis_roots.py` 289,256; `search/engine/retrieval/bound_values.py` 237,601;
`search/engine/region/phase_place_materialise.py` 179,136; `datasets_api/version_store.py` 154,837; `search/engine/region/state.py` 150,930.
The same files lead the complexity list (`phase_rank_bind.py` holds five of the 40 most complex functions, `render.py` three).

## 7. Issues (`issues_open.json`, `issues_closed200.json`, `*_themed.json`)

Open: 200 issues (pull requests dropped; paged with `per_page=100`). Created: 37 in 2026-10, 68 in 2026-11, 95 in 2026-12 so far.
Labels: `search` 90, `P2` 81, `P3` 31, `assembler` 7, `P1` 6, `origin catalogue` 4, `documentation` 2, `github_actions` 1, `conversion` 1.
69 have no label. Issue type: Bug 56, Task 22, Feature 13, none 109.
Closed: **34 issues in total** (12 labelled P1, one P0 `#404`), so the request for the 200 most recent returns all of them.
All 34 were closed as completed, 2026-10-19 to 2026-12-06.

Themes by title and label (keyword assignment, so approximate; open / closed):

| theme | open | closed |
|---|---:|---:|
| Search wrong or silent answer (resolve, bind, extract, refusals) | 84 | 16 |
| Analysis, recipes, derived frames, versions | 29 | 5 |
| Other (member walks, description, units, memory) | 23 | 5 |
| Graph, origin catalogue, members, code index | 16 | 3 |
| Assembler, cards, presentation, descriptions | 14 | 3 |
| Search eval and corpus gate | 13 | 2 |
| Maintenance, migration and cleanup of one-off tasks | 9 | 0 |
| API contract and response shape | 7 | 0 |
| CI, tests, build | 5 | 0 |

Search accounts for about half the backlog. Words that recur in titles: "refuse" 25, "every" 11, "door" 10, "elect" 10. Most wrong-answer issues are about the content of an answer being unfaithful to the question, not HTTP-level defects.

**30 titles that suggest a design or architecture problem** (number, created, quoted title):
1. #24 (2026-10-18) "Build a per-import graph release and serve coverage, the code index, DFO arcs, members and skills from it"
2. #85 (10-23) "Replay the client-contract scenarios through the composed app and define the record an aliased version reads"
3. #86 (10-23) "Record admission, executor and cache metrics for the Datasets and Search services"
4. #90 (10-23) "Serve a public OpenAPI document that leaves out principal-gated doors"
5. #103 (10-23, P1) "Make Search give one reading of a question across wordings, runs and cached answers"
6. #139 (10-24) "Key place mentions by a typed text-and-axis key in place of door names"
7. #212 (10-31) "Decide whether parts differing on a measure axis merge in `same_shape._collapse_group`"
8. #288 (11-12, P3) "One facet election for search previews and the download"
9. #290 (11-12, P3) "Hold member stubs in the origin catalogue so Search and the members read share one family"
10. #297 (11-12, P3) "Say how a Spec's three member counts relate, and count composites consistently"
11. #308 (11-14) "Serve the Graph schema document from the graph release"
12. #315 (11-15) "Build the reading election's identity through the mint's projection"
13. #369 (11-22) "Remove DATASETS_ANALYSIS_SUM_SELECTED_CODES once production reads groupby.codes"
14. #475 (11-28) "Search compares a publisher scope with the datasets a family lists, not its members"
15. #484 (11-29, P3) "Store one recipe per pair when stated and derived anchors agree"
16. #489 (11-29) "Hold row-scale verb state in columns so peak memory stays flat"
17. #497 (11-29) "Read a frozen derived frame as a fixed input to new analyses"
18. #499 (11-29) "Retire the one-off recipe migration tasks once production has migrated"
19. #500 (11-29) "Split datasets_api maintenance by task and give the runbook one home"
20. #564 (12-01) "Move recipe normalisation out of maintenance.py"
21. #619 (12-03) "Keep `GET /api/graph/variables` listing every StatVar `members?relation=variables` lists"
22. #631 (12-03, P2) "Judge stored-head freshness on the database's clock"
23. #637 (12-04) "Search restates client-posted entry members without checking apis minted them"
24. #722 (12-07) "Resolve a variable's `statType` for a stated unit in one place"
25. #724 (12-07) "Let a trace's `statType` decide additivity when the index row states none"
26. #734 (12-08, P2) "search: the parsed door refuses a unit the measure cannot carry, where raw text answers and notes the unit"
27. #748 (12-08, P2) "search: the parsed door refuses an exclusion or a comparison as qualifier_not_bound that raw text handles"
28. #117 (10-24, P2) "Fill the `error` member of a 202 that reads `failed`"
29. #324 (11-18) "Stop `/search/resolve` returning 500 for a current-price unit request whose window runs past the currency's `current_years`"
30. #604 (12-03, P2) "Refuse an analysis root whose columns leave out value, instead of answering 500"

Closed, same flavour: #148 "Make a multi-member Spec elect one source on every door"; #364 "Store an expired derived frame again when an
analysis root re-renders it"; #645 "Read a stored version's definition without a delivery or expiry".
Recurrent signals in titles: one decision made in several places (#288, #722, #148, #315), two doors that disagree (#734, #748),
one-off migration code kept in the service (#369, #499, #500, #564), contract documentation drift (#90, #81, #117), 500 responses on
bad input (#324, #604).

## 8. Tests (`tests_by_dir.csv`, `test_to_source_ratio.csv`, `ci_runs.json`)

Python test code: **779,214 lines in 1,568 files, 20,785 test functions**, against 436,555 source lines: **1.78 test lines per source line**.
The brief gave 798,000 lines in 1,612 files; that figure was not reconciled with this count (possible difference: non-Python files under
`tests/` or a different date). Non-Python test data under `tests/`: 27 MB JSON, 12 MB parquet, 4 MB sqlite.

Largest test directories (files / lines / test functions): `engine` 574 / 321,384 / 7,657 (547 of 574 files import `search.engine`);
`datasets_api` 269 / 159,042 / 3,660; `materialise` 104 / 53,516 / 1,547; `assembler` 44 / 23,796 / 598; `graph_api` 38 / 19,086 / 622;
`code_index` 39 / 14,919 / 535; `platform` 54 / 12,682 / 520; `origin_catalogue` 25 / 12,501 / 437; `presentation_store` 15 / 11,994 / 311;
`render` 24 / 11,820 / 374; `dc_graph` 29 / 10,989 / 415; `scope` 13 / 10,759 / 255. Directory names follow package names only in part:
`engine`, `scope`, `render`, `retrieval`, `heading`, `observations`, `models` and `search_catalogue` all test Search. `dfo_analysis_engine`
(20,990 source lines) has no test directory of its own; 25 files under `tests/datasets_api` import it.

Test to source ratio by package (`test_to_source_ratio.csv`; test directories mapped by name and import, Search directories folded into
`search`): search 2.05, datasets_api 1.88, materialise 1.49, graph_api 1.34, presentation_api 1.39, assembler 2.27, presentation_store 2.23,
dataset_store 4.11, dc_graph 2.62, statvar_members 2.39, code_index 0.96, origin_catalogue 0.91, series_coverage 0.86,
artifact_publication 0.84, unit_words 0.39, skills_api 1.67.

**CI** (`.github/workflows/ci.yml`; 15 workflow files in total): lint (ruff, ty), install checks, a docker build, and **8 test shards** on
4 vCPU runners with `pytest -n auto` and files split by recorded durations. A workflow comment says five shards ran a median of 11 minutes
and up to 16, so the suite moved to eight. Runs over the last nine days (300 runs, 2026-12-04 to 12-12): 143 success, 99 skipped,
32 cancelled, 26 failure (15% of the 169 runs that finished success or failure failed). Successful runs: median 10.4 minutes, 90th percentile
13.7, maximum 18.7 (wall time). For successful runs over 3 minutes: median 11.5, p90 14.4. Shards in one recent long run: 6.7 to 12.4 minutes
(shard 3 slowest). Shard timeout 25 minutes. Issues #518 and #736 concern tests that hang or fail under `-n 4`. The eval workflows
(`eval-gate`, `eval-nightly`, `eval-sync`, `eval-request`, `full-grids`) were not timed.

## 9. File index (all under `mechanical/`)

OpenAPI: `openapi.json`, `routes.csv`, `app_routes.json`, `schemas.csv`, `openapi_stats.json`, `problem_codes.json`,
`naming-findings.txt`. Scripts: `dump_openapi.py`, `analyse_openapi.py`, `naming.py`.
Imports: `imports.csv`, `import_graph_summary.json`, `module_imports_search_engine.csv`, `module_imports_datasets_api.csv`,
`module_cycles_top_level.json`, `imports.py`.
Size and complexity: `size_by_package.csv`, `functions_longest.csv`, `complexity_top200.csv`, `radon_cc.json`, `radon_mi.json`,
`env_vars_by_package.json`, `size.py`, `envvars.py`, `pkgpaths.py`.
Duplication: `clone_groups_pylint.csv`, `clone_groups_pylint_min6.csv`, `pylint_dup.txt`, `pylint_dup_min6.txt`,
`clone_functions_exact.csv`, `clone_functions_renamed.csv`, `helper_name_families.csv`, `srcdirs.txt`.
Churn: `churn_summary.json`, `churn_by_package.csv`, `churn_by_file.csv`, `hotspots.csv`, `gitlog_numstat.txt`, `churn.py`.
Issues: `issues_open.json`, `issues_closed200.json`, `issues_open_themed.json`, `issues_closed200_themed.json`.
Tests and CI: `tests_by_dir.csv`, `test_to_source_ratio.csv`, `ci_runs.json`.
