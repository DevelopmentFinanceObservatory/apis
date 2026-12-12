# A8: shared libraries (`packages/dfo-data-tools`, `packages/dfo-analysis-engine`, root `pyproject.toml`, `justfile`)

Repo state read: `/home/user/apis` at `5ec3231` plus the working tree (shallow clone, 50 commits). Consumer clones read: `/home/user/developmentfinanceobservatory/{ai,spec-kit}`. All import counts below come from small AST scripts I ran over `src/` and `packages/*/src` (no tests), so they count files that import a package, not call sites, unless marked "imports". `dfo_platform` is covered by another agent and appears only in the table and the graph.

Legend: "read" means I read the docstring, public surface and the named code. "inferred" means deduced from imports, docstrings or names.

## 1. Purpose

The two `packages/` workspace members hold the domain logic that every API surface in `src/` calls: frame generation from Data Commons (`materialise`), the Data Commons clients, the in-memory indexes built from the published graph release, the presentation assembler, and the nine analysis verbs. They also hold the builders for three published artefacts (graph release, origin catalogue, plus a share of the search catalogue) that run as scheduled Cloud Run jobs from the same image.

Key findings in one place:

- The 16 modules in `dfo-data-tools` (17 with `dfo_platform`, 18 counting the engine; the brief's "17 packages" = 15 non-platform data-tools packages + `dfo_platform` + `dfo_analysis_engine`) are one distribution with no stated inclusion rule. The README documents 11 of 16 (README:7-21 table lists materialise, dc_sdmx, dc_graph, dfo_platform, statvar_members, assembler, code_index, graph_generation, entity_resolution, series_coverage, skills_index). Not in the README: `artifact_publication`, `description`, `graph_release`, `origin_catalogue`, `unit_words`.
- Of the 16, 12 form one import-level strongly connected component (section 4). Nothing in `packages/` imports `src/` (verified by grep: zero hits), but `materialise` and `statvar_members` re-implement `search` logic by copy and say so (`materialise/window.py:4`, `materialise/recipes.py:46`, `materialise/facets.py:2781`).
- `dfo-data-tools` is not installed by any consumer repo I could read. The CI job and the smoke script say "external consumers (`ai`)" (`.github/workflows/ci.yml:453-455`, `scripts/smoke_package_install.sh:2-3`), but `ai` depends only on `dfo-analysis-engine` (`ai/packages/common/pyproject.toml:14`, `ai/services/{analysis-mcp,data-mcp,harness}/pyproject.toml`), and `ai` names `dfo-data-tools` only in comments where it re-implements a rule.
- Three near-identical "published artefact, pointer file, request-triggered daemon-thread recheck" services exist as copies, plus three other periodic loaders with different code (section 7).
- Several rules are kept in step across packages and repos by "Mirrors ..." comments (about 20 found by grep in `packages/dfo-data-tools/src`), with no shared owner (section 15).

## 2. Contract inventory

The libraries have no HTTP routes of their own. Their contracts are (a) Python public surfaces, (b) the op-spec grammar, (c) the artefact formats. The one HTTP contract that exposes the engine is `POST /api/datasets/analysis` and `POST /api/datasets/analysis/anchor` (`src/datasets_api/doors/analysis.py:1-20`), owned by the Datasets slice. Public surfaces are tabulated in section 3 (column "public surface").

Op-spec grammar and artefact formats are in sections 6 and 8.

## 3. Question 1: all 17 packages

Lines are Python lines under `src/` of the package (tests excluded). "Surfaces" = which `src/` surfaces import it (number of importing files in brackets). "Pkgs" = which other packages import it. Timing: R = request time, B = build or publish time (offline job), RB = both.

| Package | Responsibility (one line) | Lines | Surfaces importing | Packages importing | External services | When |
|---|---|---|---|---|---|---|
| `materialise` | Turns a resolved spec into a `Frame` + content version + trace: facet election, SDMX fetch, conversion, reshape, formats, bundles | 35,880 | Search (92), Datasets (62), Graph (14), Presentation store (1), `dfo_apis` (1) | assembler, graph_release, series_coverage, skills_index | Data Commons mixer SDMX `/data`, `/availability`; mixer `/v2/*` via dc_graph; UN System Data Commons (`undata/*` rows) | R |
| `origin_catalogue` | Which upstream provenances, variables and topics are admitted; builds and loads the catalogue artefact; routing graph client over mixer + UN | 13,664 | Search (61), Graph (18), Datasets (13), Presentation (2) | graph_release, materialise, series_coverage, skills_index, statvar_members | mixer, UN Data Commons, BigQuery `EXTERNAL_QUERY` over Spanner, GCS | RB |
| `code_index` | In-memory catalogue of code systems, StatVars, parties, composites; `export` builds the document, `query` serves it | 15,486 | Search (138), Datasets (36), Graph (15), Presentation (1) | assembler, description, graph_release, materialise, series_coverage, unit_words | none directly (graph via a reader) | RB |
| `assembler` | Presentation: intent to versioned component revision (resolve, bind, mint, write, export) behind ports | 10,450 | Presentation api (14), Presentation store (5), Datasets (1) | none | none (ports) | R |
| `graph_release` | The unified release artefact: format, job builder, gate, `ReleaseService` loader, views (code index, coverage, entities, origin) | 9,129 | Datasets (13), Search (9), Graph (5), Presentation (1) | code_index, entity_resolution, graph_generation, materialise, origin_catalogue, series_coverage, skills_index, statvar_members | Spanner (direct), GCS, Cloud Run Admin API, mixer | RB |
| `description` | Pure composer of dataset, computed-result and card descriptions | 5,904 | Datasets (13), Search (3), Graph (1), Presentation (1) | assembler | none | R |
| `series_coverage` | In-memory coverage index (year masks, numpy) and the coverage view of the release | 5,071 | Search (65), Datasets (24), Graph (8) | code_index, graph_release, materialise | none now (reads release part); extra pulls GCS/BigQuery for `artifact_publication` | R |
| `statvar_members` | Deterministic StatVar member enumeration (reverse arcs, minimal-constraint antichain) | 4,376 | Datasets (14), Search (12), Graph (1) | code_index, graph_release, materialise, origin_catalogue | mixer via a reader | RB |
| `dc_graph` | Sync client for mixer `/v2/node`, `/v2/observation`, `/v2/resolve` | 4,190 | Search (26), Graph (13), Datasets (7), Presentation store (1) | code_index, entity_resolution, graph_release, materialise, origin_catalogue, series_coverage, skills_index | mixer | RB |
| `entity_resolution` | Free text to graph-confirmed dcid (resolvekit packs + graph confirmation), groups and members | 4,086 | Search (28), Graph (10), Datasets (1) | graph_release | mixer via `GraphLookup`; local resolvekit SQLite packs | R |
| `dc_sdmx` | Typed read-only client for mixer SDMX `/data` and `/availability` | 3,804 | Search (30), Datasets (14), Graph (1) | graph_release, materialise, series_coverage | mixer (SDMX v3) | RB |
| `skills_index` | Index of `AgentSkill` graph nodes; built in process, matched to dcids | 2,893 | Skills api (8), Search (9) | none | mixer via `SkillsGraph` | R |
| `graph_generation` | Process-wide cache-invalidation stamp from the Cloud Run serving revision | 838 | Search (13), Graph (8), Datasets (2), Presentation store (1) | dc_graph, dfo_platform, entity_resolution, materialise, origin_catalogue, statvar_members | Cloud Run Admin API v2 | R |
| `unit_words` | ISO 4217 codes, currency nouns, unit classes, price basis | 839 | Search (18), Graph (3), Datasets (1) | code_index, description | none | RB |
| `artifact_publication` | Pointer, lease, build id, prune, BigQuery read, `gs://`/`file://` I/O shared by publishing jobs | 903 | Search (4), Datasets (2) | graph_release, origin_catalogue, series_coverage | GCS, BigQuery | B (and gs:// reads at load) |
| `dfo_platform` (not read) | Wire protocol, problem details, `Surface`/`create_app`, singleton, heap, executor | 7,523 | all five + stores | 13 of the other 15 | Cloud Run ID tokens (`cloud_run_auth`) | R |
| `dfo_analysis_engine` (separate dist) | Nine verbs over frames, op-spec, identity hashes, recipe normal form, summaries, refusals | ~20,950 | Datasets only (19 files) | assembler, materialise (3 imports) | none | R |

Sources: import matrix script; line counts by `wc -l` over `*.py`; docstrings of each `__init__.py` (read). The "R/B" column is inferred from `__init__`/job docstrings and the job entry points listed in `deploy/README.md:132-144` (`origin_catalogue.job`, `graph_release.job`, `search.catalogue.job`).

Notes on the table:

- Search imports 15 of the 16 packages (all but `assembler`). Datasets imports 14. Graph imports 12. Presentation imports `assembler` heavily, and almost nothing else from the libraries directly. Skills imports only `skills_index` and `dfo_platform`.
- `dfo_analysis_engine` is imported from `src/` only by `datasets_api` (19 files, e.g. `src/datasets_api/analysis.py` with 33 import statements). Search, Graph and Presentation do not import it, although `assembler` and `materialise` pull in its `place_type` module.
- Tests for the libraries live in the root `tests/` tree, not beside the packages, except the engine's (19,912 test lines in `packages/dfo-analysis-engine/tests`). Test volume, lines: `tests/materialise` 53,412; `tests/assembler` 23,752; `tests/code_index` 14,880; `tests/origin_catalogue` 12,476; `tests/dc_graph` 10,960; `tests/statvar_members` 10,433; `tests/graph_release` 9,228. Root `pyproject.toml` `testpaths` names both (`pyproject.toml:[tool.pytest.ini_options]`).

## 4. Question 2: why a separate distribution; the `src/` vs `packages/` boundary

### What the code says

- `dfo-data-tools` is a uv workspace member with its own `pyproject.toml`, wheel and extras (`packages/dfo-data-tools/pyproject.toml`). The root service depends on it as a workspace source (`pyproject.toml:[tool.uv.sources]`, `dfo-data-tools = { workspace = true }`) and the root `build-backend.module-name` lists only the ten `src/` packages (`pyproject.toml:[tool.uv.build-backend]`).
- Stated purpose: "Application services, storage persistence adapters, and HTTP route handlers reside in the repository root packages. `dfo-data-tools` contains domain logic, protocol clients, and wire models." (`packages/dfo-data-tools/README.md:3`). That is the only statement of a rule. It is a description of the intended split, not a test.
- `docs/development.md:31-34` ("Registering a new package") says how to register a package on either side. It gives no criterion for choosing a side.
- The justification for a package-level extras structure is "the bare install must not pull FastAPI, httpx etc." (`scripts/smoke_package_install.sh:44-60`, pyproject comments at `packages/dfo-data-tools/pyproject.toml:28-37`). The consumer named for that is `ai`, which the smoke script and `ci.yml:453-455` say installs it "as the commit-pinned git dependency with a subdirectory".

### What the consumer repos say (verified)

- `ai` does not depend on `dfo-data-tools`: no `pyproject.toml`, no `uv.lock` in `/home/user/developmentfinanceobservatory/ai` names it (grep over the whole clone, only comments and test strings match, e.g. `ai/services/harness/src/harness/cards/charts/binding.py:52,88,197,218` say "dfo-data-tools' `assembler/frame_view.py`" for rules the harness re-implements). The clone is at `e0a0626` and may be newer or older than the revision the docs describe. Confidence: verified in this clone.
- `ai` does depend on `dfo-analysis-engine` from this repo, pinned by git rev `1d232cea...` (`1d232ce` is a commit in this repo's history), in four `pyproject.toml` files (`ai/packages/common/pyproject.toml:14,77`, `ai/services/analysis-mcp/pyproject.toml:8,56`, `ai/services/data-mcp/pyproject.toml:8,56`, `ai/services/harness/pyproject.toml:17,99`). It imports `place_type` (39 import lines), `hashed_fields` (20), `rolling` (18), `artifact` (16), `unit_refs`, `refusal`, `execution_identity`, `calls`, `recipe`, and the verb engines directly (counts over `ai/services` + `ai/packages`, non-test).
- Pipelines repo and notebooks: not available to me. Not verified.

### Conclusion on the distribution boundary

- The data-tools split is historical, not principled. Evidence: no consumer outside this repo installs it; the one stated external consumer does not; the bare-install claim is weaker than documented (see Problems P3); and 12 of its 16 packages are tangled with each other and with `src/` surfaces in ways a library boundary normally prevents.
- The engine split is principled and justified by use: a pure package with no store, network or web framework (`packages/dfo-analysis-engine/README.md:3`), imported by `ai` for hashing, rolling and place-type rules that must agree byte for byte with the server. Its pyproject imports only `pyarrow`, `pydantic`, `rfc8785` and spec-kit packages (`packages/dfo-analysis-engine/pyproject.toml:6-17`).

### A rule I can state for the current split

Reading the code, the de facto rule is: "a module goes to `packages/` when it does not import any `src/` module and is wanted by at least two surfaces or by a job". `src/` holds surfaces, the three stores (`dataset_store`, `artifact_store`, `presentation_store`) and `spec_registry`, the composition root `dfo_apis`, and `search`. That rule holds in one direction only: zero package files import `src/` (grep verified). It does not explain placement of: `src/search/catalogue` (a fourth artefact builder with a job, a service, a pointer reader and a lease, sitting in a surface, `src/search/catalogue/job.py`), `src/search/engine/clients/*` (a third DC client stack, 4,867 lines including 1,609 for the LLM client), or `datasets_api/maintenance.py` (see other slices).

### Packages on the wrong side by my reading

| Package | Why |
|---|---|
| `src/search/catalogue` (job, service, artifact, verify) | Same artefact lifecycle as `origin_catalogue` and `graph_release` (lease, pointer, prune, recheck), so it belongs with `artifact_publication`. It imports from `packages` already (`artifact_publication` 4 files from Search). |
| `src/search/engine/clients/{graph_client,sdmx,sdmx_cache,materialise_sdmx_cache,materialise_bridge}.py` | Adapters over `dc_graph`/`dc_sdmx` that also satisfy `materialise.GraphReader`; `materialise` and `dc_graph` already have to know Search exists (docstrings: `dc_graph/__init__.py` "Search adds an adapter", `materialise/window.py:4` mirrors `search.models.in_window`). |
| `src/search/role_kinds.py`, `search.models.identity` pieces mirrored in `materialise` | `materialise/recipes.py:46` copies `search.models.identity._IDENTITY_ENTITY_ROLE_KEYS`. The shared concept belongs in one package both import. |
| `origin_catalogue` job + artifact (about 7,800 of its 13,664 lines: `job.py` 2,412, `artifact.py` 1,994, `un_mirror.py` 879, `catalogue.py` 1,152, `arc_*`, `enumerate`, `walk_table`) | A build-time pipeline living inside a request-time library; the serving half is `service.py` (301) + `context.py` (331) + `catalogue.py` snapshot. Split cleanly into `origin_catalogue` (serve) and a builder. |
| `code_index.export` (3,258) and `code_index.declarations` (2,494) | Build side of the code index; its only caller is `graph_release.dfo` (`graph_release/dfo.py:5,55`). |
| `graph_release.job/gate/rebuild/reads/publish/dfo` | Builder inside the serving library; the `ReleaseService` imports `code_index.query`, `entities`, `origin`, so serving drags the builder's module graph in. |
| `assembler` | Used only by Presentation (14+5 files) and one Datasets file. It is a presentation-domain library with ports, which is the right shape, but it imports 24 times from `materialise` (formats, bundle, unit_cells, statistics) so it is not independent of the heaviest package. Candidate to sit with `presentation_*` or to extract the small `materialise` helpers it uses (`unit_cells`, `bundle_columns`, `continued_series`, `member_folds`, `partial_period`, `method_status`). |
| `dfo_platform` | Wired into `graph_generation` (one import: `dfo_platform/single_flight_cache.py:61`), making the "wire vocabulary" layer depend upward on a graph-specific package (section 5). |

## 5. Question 3: dependency picture

Edges are runtime imports (top-level and in-function; `TYPE_CHECKING` imports listed separately) among the 16 data-tools packages. Script outputs summarised.

### Layers as the code implies

| Layer | Packages | Notes |
|---|---|---|
| L0 leaves | `unit_words` (imports only `code_index`), `dc_sdmx` (only `dfo_platform`), `artifact_publication` (none) | `unit_words` is not a leaf: it imports `code_index.labels` for `PricesKind` (`unit_words/price_basis.py:32`) while `code_index` imports `unit_words`. |
| L1 wire and clients | `dfo_platform`, `dc_sdmx`, `dc_graph`, `graph_generation` | `dc_graph` imports `graph_generation`; `dfo_platform` imports `graph_generation` (`dfo_platform/single_flight_cache.py:61`); `graph_generation.source` imports `graph_release.serving_revision` (`graph_generation/source.py:13`). L1 reaches up to L3. |
| L2 knowledge indexes | `code_index`, `series_coverage`, `statvar_members`, `origin_catalogue`, `entity_resolution`, `skills_index` | All read the graph through readers and are bound to a release. |
| L3 release | `graph_release` | Imports `code_index`, `series_coverage`, `origin_catalogue`, `statvar_members`, `entity_resolution`, `materialise`, `dc_graph`, `dc_sdmx`, `artifact_publication` (10 packages). |
| L4 engines | `materialise`, `assembler`, `description` | `materialise` imports 9 packages; `assembler` imports `materialise`, `code_index`, `description`. |
| Separate | `dfo_analysis_engine` | Imported by `assembler`, `materialise`; imports none of data-tools (verified: the engine imports only `dfo_frame_grammar`, `dfo_spec_kit`, `dfo_client_contract`, pyarrow, pydantic, rfc8785). |

### Cycles

- One strongly connected component at package level, runtime imports including top-level only: `code_index, dc_graph, dc_sdmx, dfo_platform, entity_resolution, graph_generation, graph_release, materialise, origin_catalogue, series_coverage, statvar_members, unit_words` (12 of 16). Computed by `/tmp/.../scc2.py` over `ast`, same result with in-function imports excluded.
- Concrete two-cycles: `code_index` <-> `graph_release` (`code_index/*` imports `graph_release`; `graph_release/*` imports `code_index` 19 times), `code_index` <-> `unit_words`, `graph_release` <-> `entity_resolution`, `graph_release` <-> `series_coverage`, `graph_release` <-> `origin_catalogue`, `graph_release` <-> `materialise`, `graph_generation` <-> `graph_release`, `dfo_platform` -> `graph_generation` -> `graph_release` -> `dfo_platform`.
- The cycles do not explode at import because most package `__init__.py` files are docstring-only or lazy (`graph_release/__init__.py` has no imports; `assembler/__init__.py` has none; `series_coverage` and `origin_catalogue` resolve numpy/pyarrow exports on first access per their docstrings). So they are module-graph-acyclic in practice but package-graph-cyclic. The layering is by convention of which submodule imports which. Confidence: package cycles verified by script; module-level acyclicity inferred (I did not compute the module graph).

### Packages that know too much

- `materialise` imports from 9 packages including `graph_release` (4 files), `origin_catalogue` (31 import statements), `series_coverage` (19), `code_index` (27). It also reaches into `origin_catalogue.graph.is_un_dcid` and `origin_catalogue.stat_type_units` (`materialise/generation.py` imports near line 120). It therefore cannot be used without a bound origin catalogue and a release (`from origin_catalogue import CatalogueNotBound, current_catalogue`, `materialise/generation.py:~121`).
- `graph_release` knows 9 other packages and is the one that builds `code_index`, `coverage`, `entities`, `origin` views (`graph_release/service.py:305` `build_release_views`). The class `ReleaseService` also owns heap refreeze, malloc_trim, and a ByteLedger integration described in its docstring (`graph_release/service.py:1-60`; mentions `ByteLedger.exclusive`, which lives in `src/datasets_api/ledger.py:382`), so a package documents behaviour of a `src` surface it cannot import.
- `origin_catalogue` knows `graph_release` (it reads the DFO half from the release: `graph_release/origin.py` docstring; `origin_catalogue.catalogue.CatalogueSnapshot` reads it via `served_origin`) and `graph_release` knows `origin_catalogue` (8 imports). The two artefacts are half-merged.
- `code_index` imports `dc_graph`, `graph_release`, `statvar_members`, `series_coverage`, `unit_words`, `dfo_platform`, with `export.py` (3,258 lines) doing the build and `query.py` the serving; its `CodeIndex.__init__` takes 25 keyword arguments (`code_index/query.py:531-558`).

## 6. Question 4: `materialise`

Read: `__init__`, `pipeline.py` (entry points and `materialise_group` fully), docstrings of 22 modules, `generation.py` outline, `ceiling.py`, `observation_rows.py`/`frame_build.py` docstrings, callers in `src/`.

### What it does

"Materialises resolved specs into frames, content versions, and wire traces" (`materialise/__init__.py:1-4`). Input is a `MaterialisationRequest` (`pipeline.py:85`): a StatVar, role bindings, declared roles, facet bindings, a `RequestedWindow`. Output is a `MaterialisationResult` (`pipeline.py:175`): a `dfo_frame_grammar.Frame`, its `cv_` content version, a `ManifestTrace`, warnings and a dependency fingerprint (`dependencies.py`).

### Pipeline (read)

1. Validate (`materialise_group` `pipeline.py:325-420`): empty group, duplicate StatVars, role-set disagreement, unit-binding conflicts, national-currency across several members all refuse before any network call.
2. Probe facets and elect (`facets.py` 3,422 lines, `group_facets.py`, `facet_collapse.py`, `place_scope.py`): per StatVar, from the graph and the `CoverageIndex`; "A `StatVar`'s scope is every place with observations" for a request that names none (`place_scope.py` docstring).
3. Plan conversion (`recipes.py`, `member_conversion.py`, `rate_tables.py`, `convert.py`): currency and price-basis recipes, rate tables fetched with one `/availability` and one `/data` read per table and cached (`rate_tables.py` docstring). One formula for every recipe, binary64, no FMA (`convert.py` docstring).
4. Fetch (`generation._fetch_member_batches` `generation.py:1556`, `observation_rows.stream_observation_batches`): SDMX-CSV streamed to Arrow `RecordBatch`es through `dc_sdmx.SdmxClient.stream_data_batches`; UN `undata/*` variables read through the origin graph client instead (`observation_rows.py` docstring).
5. Filter columnar (`columnar.py`, `window.py`, `held_back.py`): window, facet, origin admission, held-back (partial or projected) periods, observed-value validity.
6. Build and finish (`frame_build.build_frame_from_table`, `finish.py`, `content_version.py`, `statistics.py`, `profile.py`, `trace.py`): `Frame`, content version, series statistics Parquet, profile, trace.
7. Reshape and write formats (`reshape.py`, `groupby_codes.py`, `formats.py`, `bundle*.py`): pure transforms then CSV, Excel, Parquet, frame1 and Frictionless Data Package bundles.

### Memory and time

- Streaming: fetch and filtering are columnar over Arrow batches (`README.md` "Frame Materialisation", `columnar.py` docstring). `ParquetFrameSink` (`frame_build.py:86`) and `SeriesStatisticsSink` stream to Parquet. Formats: Parquet buffers at most one 100,000-row group; Excel uses write-only mode but "its final archive is stored in memory" (`formats.py` docstring). The frame itself is an in-memory Arrow table, so a sync mint is bounded by `DEFAULT_SYNC_CEILING_ROWS = 250_000` (`ceiling.py:10`), checked during fetch and after filtering, except for `latest` windows (`ceiling.py:1-2`). Larger work is handed to the async worker by the Datasets surface (not read here).
- Concurrency: `DEFAULT_MEMBER_CONCURRENCY = 16` (`pipeline.py:81`), a per-group `ThreadPoolExecutor` sized `min(member_concurrency, chunks)` with look-ahead (`generation.py:3471-3489`), a shared SDMX GET semaphore (`materialise_bridge.py` docstring), a single absolute monotonic `deadline` shared by all streams and retries (`pipeline.py` `materialise_group` docstring). Shared facet profile cache uses two thread pools (`shared_profiles.py:117-118`).
- Memory accounting lives outside the package: Datasets uses `ByteLedger` (`src/datasets_api/ledger.py:382`), the release service takes `ByteLedger.exclusive` as a swap guard (`graph_release/service.py` docstring); `materialise` takes a `RowProgress` for cancellation (`progress.py`, "must not import `datasets_api`").
- Time behaviour I could not measure. The sync ceiling comment says it was "measured through Datasets spikes" (`ceiling.py:12-15`), but no timing artefact is committed that I found.

### How it reads Data Commons

Three paths, all in `materialise` call stack (read):

| Path | Client | Used for | Where |
|---|---|---|---|
| SDMX v3 | `dc_sdmx.SdmxClient` (`stream_data_batches`, `/availability`) | observation rows, availability, rate tables | `generation.py:1602`, `rate_tables.py` docstring |
| REST v2 | `dc_graph.GraphClient` via `materialise.graph.GraphReader` Protocol (`materialise/graph.py:61`) | facets, node arcs, provenance docs, place containment, units | `generation.py`, `facets.py`, `provenance_doc.py` |
| Direct UN | `origin_catalogue.graph.OriginGraphClient` which routes `undata/*` to a UN Data Commons site | UN variable rows | `observation_rows.py` docstring; `materialise/graph.py:46` `UnObservationReader` |

### Sharing between surfaces (verified by grepping callers)

- Datasets: `materialise_group` through `src/datasets_api/serve.py:751-775` (one wrapper under `phase("materialise")`), `materialise.formats` (23 imports), `reshape` (13), `bundle` (5), `statistics` (6), `profile` (8).
- Search: `prepare_materialise_preview`, `finish_materialise_preview`, `materialise_preview` for previews (`src/search/engine/region/observations/fetch.py:58-60,978,1194,1216`), but Search also imports `materialise.facets` 33 times, `rate_tables` 21, `roles` 19, `recipes` 10, `member_folds` 7, `place_scope` 7. Search uses `materialise` as its facet-planning library, not only for previews.
- Graph: 14 files, but only `graph` (9), `facet_profile` (4), `provenance_doc` (3), `cadence` (2): read-side helpers for cards and availability.
- Presentation: does not materialise. `presentation_api` imports only `materialise.formats.ExcelIllegalCharacterError` (3 files); `presentation_store/frame_store.py:280-294` imports `formats`, `graph`, `provenance_doc`, `unit_cells`. Frames come from the Datasets frame store, and Presentation's own pipeline is `assembler`, which imports `materialise` 24 times for bundles, formats, `unit_cells`, `statistics`.
- So the brief's "Presentation (frames)" is a consumer of materialised output, and of the formatters, not of the pipeline.

### Complexity numbers (AST over `packages/*/src`)

| File | Lines | Notes |
|---|---|---|
| `generation.py` | 4,416 | `_generate_chunk` 252 lines CC 32 (`:2265`), `_prepare_preview_member` 291 lines 15 args (`:3965`), `_GroupRowStreamer` class about 500 lines (`:3156-3663`), `_generate_member` 185 lines (`:1794`) |
| `facets.py` | 3,422 | `probe_collection_candidates` 150 lines (`:1472`) |
| `reshape.py` | 1,982 | `groupby_sum` 202 lines CC 64 (`:585`), `fold_pivot_chunks` 201 lines CC 49 (`:1502`), `analyse_pivot` CC 41 |
| `place_scope.py` | 1,510 | `_read_default_presence` CC 48 (`:622`) |
| `composite.py` | 1,476 | `compose_components` 163 lines CC 37 |

Hot spot of the whole repo by tests: `tests/materialise` is 53,412 lines for 35,880 source lines (1.5x).

## 7. Question 5: `dfo-analysis-engine`

Read: README, module docstrings of 20 modules, `op_spec.py` field list, `Verb` enum, `execution_identity.py`, the datasets door and runner docstrings, `ai` README of `analysis-mcp`, imports in `ai`.

### Operations offered

Nine closed verbs, `Verb` enum at `op_spec.py:108`: `aggregate`, `compare`, `filter`, `growth`, `join`, `quotient_of`, `rank`, `share_of`, `sum_of`. Engines in `engine/` one file per verb; sizes: `rank` 1,422, `aggregate` 840, `two_sided` 906 (shared by `share_of` 783 and `quotient_of` 651), `columnar` 911, `common` 1,460, `compare` 650, `join` 602, `paired` 567, `filter` 567, `growth` 502. Surrounding modules: `calls` 2,229 (one verb call: checks, engine, ids, summary), `refusal` 1,968, `op_spec` 1,259, `summary` 668, `rolling` 682, `anchor` 562, `evaluate` 611 (tree evaluation), `recipe` 423, `identity`, `execution_identity`, `steps`, `call_steps`.

### Request grammar ("op-spec") (read)

- Verb-discriminated union of nine pydantic models, `extra="forbid"`, keyword-only, no positional (`op_spec.py` docstring, `:670` `_OpSpecBase` with `frame_ref: FrameRef`).
- A `FrameRef` is the pair `{spec_id, content_version}`, content-addressed.
- Per-verb parameters (from field listing): `aggregate`: `group_by`, `aggregation`, `unit`, `allow_sparse_breakdowns`. `compare`/`sum_of`: `right_frame_ref`, `left_entity`, `right_entity`, `left_unit`, `right_unit`, `on`. `growth`: `window_start`, `window_end`, `entity_by`, `unit`, `change` (`relative`|`absolute`), `rolling`. `rank`: `rank_by`, `aggregation`, window, `unit`, `ascending`, `per_period`, `limit`, `rolling`, `partition_by`, `allow_sparse_breakdowns`. `share_of`/`quotient_of`: `denominator_frame_ref`, `numerator_entity`, `denominator_entity`, units, `numerator_by`, `denominator_by`. `join`: `right_frame_ref`, `join_keys`, `right_keys`, units. `filter`: `predicates` of `ordered_threshold`, `category_match`, `place_level`, plus `rolling`.
- Two parallel model families: a request form with relative periods (`GrowthOpSpecRequest`, `RankOpSpecRequest`, `FilterOpSpecRequest`, with `RelativeYear` `{anchor:"latest", offset:n}`) and a resolved form with absolute years (`GrowthOpSpec`, `RankOpSpec`, `FilterOpSpec`). Relative periods resolve against a per-tree anchor found once before any verb runs (`evaluate.py` docstring, `anchor.latest_period`).
- Hash discipline: a `HASHED_WHEN_SET` annotation keeps a new optional field out of the hash until it is set (`op_spec.py:359,707,874,...`), so adding a parameter does not move old `ops_` ids.
- Identity: `ops_` (domain separator `ops1`) minted over the expanded op-spec by `dfo_spec_kit.identity.canonicalize` (JCS + SHA-256), `ocv_` content version, plus `ExecutionIdentity` binding engine build, frame grammar version and reduction policy (`execution_identity.py:22` `ENGINE_VERSION = "0.9.2"`).
- Recipe: the tree of op-specs down to root datasets, with `normal_form_hash` and `replay_key` (`recipe.py` docstring). A recipe tree request to the HTTP route: step nodes `{verb, arguments, inputs: {data, other}}`, roots `{spec_id}`, `{spec_id, content_version}`, `{spec_id: ops_..., content_version: ocv_...}` or `{ref}`, with a `latest` flag (`src/datasets_api/analysis.py` docstring; `src/datasets_api/doors/analysis.py:1-20`).

### Who calls it

- In this repo: only Datasets (19 files; the runner is `src/datasets_api/analysis.py` 5,797 lines, the door `doors/analysis.py` 1,725, the replay and recipe store `recipe_replay.py`, `recipe_store.py`, `maintenance.py` with 10 imports). Request time on `POST /api/datasets/analysis`, plus maintenance jobs (`normalise-recipes`, replay) and the async worker (inferred from `maintenance.py` and `recipe_replay.py` docstrings).
- In `ai`: not the engine's verbs at request time. `analysis-mcp` posts a one-node tree to `POST /api/datasets/analysis` (`ai/services/analysis-mcp/README.md:3,29-33`); the engine is imported for helper modules and local rule checks (`place_type`, `hashed_fields`, `rolling`, `refusal`, `calls`, `recipe`). The harness imports `AnalysisRefused` and `calls` in `ai/services/harness/src/harness/pipeline/compilation/program/steps.py:10,150,204`, so it also runs verb-level checks locally (inferred from names; not read in depth).

### Relation to the MCP `run_steps` tool

`run_steps` is defined in `ai`, not here (`ai/services/harness/src/harness/public_mcp/tools/steps/run.py`). The combined MCP server lists none of analysis-mcp's nine tools: "An outside client runs the verbs as `run_steps` steps (`harness.public_mcp`), which call them on this server in process" (`ai/services/analysis-mcp/README.md:23`). So the chain is: client `run_steps` steps, in-process analysis-mcp verb tools, `POST /api/datasets/analysis` in this repo, `dfo_analysis_engine.evaluate`. The `run_steps` catalogue and the apis op-spec differ: it lists `growth`, `rank`, `filter` "without their `rolling` and `anchor_key` arguments" (same README line, line 23, truncated in my read), so the public grammar is a subset of the engine grammar with a compile step in `ai` (`harness/pipeline/compilation/rolling.py`, `program/steps.py`). Three grammars, therefore: MCP step, analysis-mcp tool arguments, engine op-spec.

### Why its own distribution (stated and inferred)

- The package is pure and listed as the "engine" for `ai` to pin (verified pins). The root pyproject carries a comment justifying the unified spec-kit pin among "dfo-analysis-engine's `dfo-spec-kit`, `dfo-spec-kit-frame-grammar` and `dfo-spec-kit-client-contract`" (`pyproject.toml:~257-262`). Inferred reason: it needs to be installable in `ai` (Python 3.13) without FastAPI, Postgres and Cloud SDKs, and its hash behaviour must be bit-identical on both sides.
- Cost: it depends on spec-kit, and data-tools depends on it (`packages/dfo-data-tools/pyproject.toml:44-46`), so the engine is a dependency of the whole library. `assembler` uses `dfo_analysis_engine.place_type.kind_column` (comment at `pyproject.toml:44`), `materialise` three imports.
- Duplication: rolling-period logic exists three times: `dfo_frame_grammar.rolling` (spec-kit), `dfo_analysis_engine.rolling` (682 lines, populations and anchor keys), and `assembler/rolling.py` (747 lines, resolves relative periods on a frame). `anchor.py:` docstring says it groups "as the assembler does" (`rolling.NON_SERIES_COLUMNS`), i.e. the rule is kept in step by comment. The engine docstring says verbs were built "as each of dfo-ai's verb tools built it" (`call_steps.py` docstring), i.e. the engine was lifted out of `ai`, and `ai`'s `binding.py:369,402` mentions `rolling._anchor_of_selection in dfo-data-tools`, which implies yet another copy in the harness.

## 8. Question 6: offline artefact builders and loaded-at-boot mechanisms

| Artefact | Builder | Stored at | Format | Loader and refresh | Notes |
|---|---|---|---|---|---|
| Graph release (code index, measure index, coverage, entities, origin DFO half, authored rows) | `graph_release.job` every two minutes (`graph_release/job.py` docstring: "run as `python -m graph_release.job` every two minutes") | `GRAPH_RELEASE_URI`: `parts/<sha256>.arrow|json`, `manifests/<id>.json`, `format-<FORMAT>/current.json` (`graph_release/format.py` docstring) | content-addressed Arrow IPC parts | `ReleaseService` (`graph_release/service.py:487`): loads at construction, `snapshot()` starts at most one daemon thread per `DEFAULT_RECHECK_SECONDS = 60.0` (`:125`), swaps behind registered swap guards, refreezes heap | the one consolidated artefact; `code_index.shared`, `series_coverage.shared` read views from it |
| Origin catalogue | `origin_catalogue.job` every 15 minutes via Cloud Scheduler (`deploy/README.md:161`) | `ORIGIN_CATALOGUE_URI`: `versions/<build_id>/` + `current.json` pointer + `lease.json` | JSON + Parquet tables (`origin_catalogue/artifact.py` docstring) | `CatalogueService` (`origin_catalogue/service.py`): `DEFAULT_RECHECK_SECONDS = 300.0` (`:46`), daemon thread per recheck, `on_swap` callbacks | a fourth source of truth about the graph; its DFO half is also in the release (`graph_release/origin.py`), so two builders read Spanner for overlapping content |
| Search catalogue | `search.catalogue.job` (in `src/search`) | own format root with `current.json`, `refused.json`, `lease.json` | JSON | `SearchCatalogueService` (`src/search/catalogue/service.py:63`) | built per image: "its build key includes the image's commit" (`deploy/README.md:144`) |
| Code index | not separate: `code_index.export.export_index` called from `graph_release.dfo` | inside the release | `code_index_blocks` document | via release views (`graph_release/views.py`) | `code_index` still has its own `shared.py` memo layer (`per_index`) |
| Series coverage | not separate: `graph_release.coverage` derives rows from the `series` part | inside the release | Arrow parts | via release views, `series_coverage.shared.ReleaseCoverage` | `series_coverage/loader.py` "published coverage build" wording is stale; `README.md:40` still names "the coverage index" as one of two published artefacts |
| Skills index | built in process by `skills_index.build_index` from graph `AgentSkill` nodes | none (memory) | in-memory map | `SharedSkillsIndex` (`skills_index/shared.py`): asyncio task, rebuilds on release swap | not a published artefact; a third pattern |
| Graph generation | none (reads Cloud Run revision) | none | stamp | `GraphGeneration` (`graph_generation/provider.py`): request-triggered thread, 60 s poll, 300 s to unknown | cache-invalidation signal used by `TLRUCache`s |
| `artifact_publication` | not a builder: pointer, lease, ids, prune, BigQuery read, `gs://` I/O used by the first three | | | | `artifact_publication/__init__.py` docstring |
| Entity pack | `entity_resolution.shared` builds a resolvekit pack from the release entity records at start; geo packs baked into the image | local SQLite in `RESOLVEKIT_CACHE_DIR` (`Dockerfile`) | | refcounted singleton; follows release swaps (`entity_resolution.follow_swaps`, release `before_serve` callback, `graph_release/service.py` docstring) | |
| Conversion catalogue | in Search (`src/search/engine/unit/conversion_catalogue.py`) | loaded by loader callable | | own loading thread (`:428`) | outside the packages |

Count of "published artefact loaded at boot and refreshed on a timer" mechanisms: three published artefacts (release, origin catalogue, search catalogue), each with its own service class and daemon-thread recheck, plus three non-artefact periodic loaders (generation, skills index, conversion catalogue). So six refresh mechanisms in total (inferred from `threading.Thread`/`create_task` grep: `graph_release/service.py:661`, `origin_catalogue/service.py:171`, `src/search/catalogue/service.py:111`, `graph_generation/provider.py:176`, `skills_index/shared.py`, `src/search/engine/unit/conversion_catalogue.py:428`).

Do they share an implementation? Partly:

- Shared: `dfo_platform.singleton.RefCountedSingleton` (used by `graph_generation.shared`, `graph_release.service`, `origin_catalogue.service`, `entity_resolution.shared`, `skills_index.shared`), `dfo_platform.heap.refreeze_heap/refreeze_if_due` (graph_generation, graph_release, origin_catalogue), `artifact_publication` for job-side lease and ids.
- Not shared: the recheck state machine. `_maybe_start_refresh` / `_run_refresh` / `_refresh_lock` / `_in_flight` future are copy-pasted in three places with small differences (`graph_release/service.py:650-672`, `origin_catalogue/service.py:150-185`, `src/search/catalogue/service.py:98-125`; I read all three side by side). Differences: the release service adds swap guards and view reuse, the origin catalogue distinguishes `on_request_path`, the search catalogue has none of the two. Three `read_pointer` functions with different return types: `graph_release/format.py:754` (`Pointer | None`), `origin_catalogue/artifact.py:1010` (`CataloguePointer | None`), `src/search/catalogue/artifact.py:250` (tuple). Defaults differ: 60 s, 300 s, and the search catalogue's own setting.
- The reason for the thread-on-request design is `cpu_idle=true` starving background loops (stated in all three docstrings and `graph_generation/provider.py`). That is a platform constraint documented four times instead of once.
- Deploy order couples them: the deploy workflow moves three jobs and verifies each before traffic moves (`deploy/README.md:132-159`), with a "rollback floor" "an image older than `4be674b7d` cannot open a graph release" (`deploy/README.md:332`).

## 9. Question 7: Data Commons clients

| Client | Where | Protocol / endpoints | Lines | Used by | Overlap |
|---|---|---|---|---|---|
| `dc_sdmx.SdmxClient` | `packages/.../dc_sdmx/client.py` | mixer SDMX v3 `/data` (SDMX-CSV 2.0 to Arrow), `/availability` | 2,874 | materialise, Search (30 files), Datasets (14), series_coverage, graph_release; Graph (1) | none with the others on endpoints |
| `dc_graph.GraphClient` | `.../dc_graph/client.py` | `/v2/node`, `/v2/observation`, `/v2/resolve`, chunking, paging, retries (3 attempts, 0.5 s and 2.0 s backoff), optional caches, read tally | 3,711 | materialise, Graph (via `src/graph_api/reader.py` Protocol), Datasets, entity_resolution, graph_release, origin_catalogue, skills_index | base of three others |
| `OriginGraphClient` | `origin_catalogue/graph.py` | wraps `GraphClient`; routes by dcid to mixer or UN Data Commons; answers node schema reads from the request's catalogue; admits facets | 1,772 | Datasets, Graph, Search | wraps `dc_graph`, adds a UN client (`UnAvailabilityClient`), duplicates some availability logic |
| `UnSiteClient`, `UnMirrorGraph` | `origin_catalogue/un_mirror.py` | UN deployment reads for the catalogue job | 879 | job only | a second UN client |
| `LiveGraphClient` | `src/search/engine/clients/graph_client.py` | adapter over `OriginGraphClient`, adds `detect_svs`, subject pages, label override; also satisfies `materialise.GraphReader` | 657 | Search | wraps, but defines Search-only result types and errors (`GraphReadFailure`, `GraphDeadlineFailure`) |
| `EngineGraphClient` Protocol + types | `src/search/engine/clients/graph.py` | Search's own contract and value types (`DetectedSV`, `Detection`, `SubjectsCoverage`) | 1,113 | Search | a third graph reader contract |
| `LiveSdmxClient`, `CachingSdmxClient`, `CachingMaterialiseSdmxClient` | `src/search/engine/clients/{sdmx,sdmx_cache,materialise_sdmx_cache}.py` | wrap `dc_sdmx.SdmxClient`; `role_series`, Facet-shaped results; two caches (one for engine reads, one for materialise streams) | 787 + 270 + 215 | Search | two SDMX wrappers, two caches, one GET semaphore shared via `materialise_bridge.py:1-20` |
| `GraphNodeReader` and friends | `src/graph_api/reader.py` | Protocol; "`dc_graph.GraphClient` satisfies it directly" | 125 | Graph | no own HTTP; the claim in the brief's phrasing "graph_api's own" is a Protocol over `GraphClient`, not a fourth HTTP client (verified: no `httpx` import in `src/graph_api`) |
| direct `SdmxClient(...)` construction | `src/graph_api/app.py:398`, `src/datasets_api/deps.py:370,388`, `src/datasets_api/operations/worker_app.py:442,448`, `src/datasets_api/maintenance.py:2827,2833,6766,6772`, `src/search/engine/clients/graph_client.py:144-146` | | | | the UN `un_availability` SdmxClient is built in at least six places |
| LLM client | `src/search/engine/clients/llm.py` | Gemini via google-genai (not a Data Commons client) | 1,609 | Search | out of scope here |

Counts: two HTTP implementations (`dc_sdmx`, `dc_graph`) plus one UN site client (`un_mirror.UnSiteClient`); four wrappers (`OriginGraphClient`, `LiveGraphClient`, `LiveSdmxClient`, `CachingMaterialiseSdmxClient`) and two caches. Reader Protocols: 46 Protocol classes whose names match graph, reader or arcs in `packages/dfo-data-tools/src` and 21 more in `src/` (grep count; includes unrelated ones such as `SnapshotReader`), e.g. `materialise.graph.GraphReader`, `graph_api.reader.GraphNodeReader`, `entity_resolution.GraphLookup`, `statvar_members.MemberArcReader`, `skills_index.SkillsGraph`, `origin_catalogue.job.CatalogueGraph`, `code_index.export.ExportReader`, `search EngineGraphClient`. Each consumer defined its own narrow structural contract, which keeps dependency direction clean but means no single "Data Commons port" exists; the one real implementation satisfies them all by accident of shape ("`GraphClient` satisfies it directly" appears in `graph_api/reader.py`, `dc_graph/__init__.py`, `README.md`).

## 10. Question 8: spec-kit coupling

What lives in spec-kit that this repo uses (imports counted over `src` + `packages`, non-test, file level): `dfo_frame_grammar` (116 import lines, including 59 of `dfo_frame_grammar.grammar`), `dfo_spec_kit` (identity 12, units 7, registry 6), `dfo_descriptions` (6), `dfo_client_contract.analysis_summary` (6), `dfo_provenance_docs` (3), the components catalogue (`dfo-spec-kit-components`, a 26-line shim in spec-kit whose data is the versioned catalogue). 148 source files and 106 test files import one of them. spec-kit Python sizes read: frame-grammar 3,764, client-contract 2,786, spec-kit 2,192, provenance-docs 823, descriptions 533, components 26 lines (`/home/user/developmentfinanceobservatory/spec-kit/python/*`). Frame content versions, identity hashes (`spec1`, `ops1`, `cv2`), the code registry, the client contract, the steps and description schemas and the components catalogue all live there. This repo implements the service side of each.

Pins: all pin one commit, `d8ffbc5b5a15afa349a2b832b81fe7ff09fe51a8`, in `pyproject.toml:416-417` (2 sources), `packages/dfo-data-tools/pyproject.toml` (5 sources) and `packages/dfo-analysis-engine/pyproject.toml` (3 sources): ten source entries for six distinct distributions. Verified by `grep -c`.

Cost evidence:

- A 207-line comment block above the pins (`pyproject.toml:208-415`, about 11 KB of the 30,912-byte file) is a changelog of what each spec-kit commit added (registry codes, frame grammar 1.3.0, `out2` digest, `payload_too_large`, and so on). It is the dependency history the brief asked about. It is the only place that history is recorded in this repo and it sits in a TOML comment.
- Invariant stated in the comment: all ten pins must move together or `uv lock` refuses with "conflicting URLs for package dfo-spec-kit (confirmed live)" (`pyproject.toml:~245-254`) because frame-grammar declares `dfo-spec-kit` as a path source inside spec-kit. The client-contract pin is not forced by uv; a test checks it (`tests/contract/test_client_contract.py`, per the comment). Follow-up to move to a real tag "once one is cut" is still open (`pyproject.toml:415`): the pin is a raw commit on spec-kit's `dev`.
- Docs disagree with code: `docs/development.md:84-87` says "Move all six spec-kit pins" listing two in the root and "the four in `packages/dfo-data-tools/pyproject.toml`". There are five in data-tools (`dfo-spec-kit` is the fifth) and three more in the engine, ten in all. A contributor following the doc would leave the engine pins stale and fail `uv lock`. The pyproject comment itself says "All ten pins move together", so the repo contradicts itself.
- Workflow to change what clients read (`docs/development.md:74-90`): change code here, record the contract against a local app with spec-kit's `tools/capture_client_contract.py`, open a spec-kit PR, cut a spec-kit release, then bump all pins in the same apis PR. A behaviour-only change passes the contract test and is caught only by "the sdk's scheduled end-to-end run after merge" (`docs/development.md:89-90`).
- `just check` needs a sibling `../dfo-spec-kit` checkout at the pinned commit (`justfile:210-260` `_spec-kit-dir`, `_spec-kit-pin-check`, `README.md` "Getting started"). The pin check reads only the `dfo-spec-kit` line of the root pyproject (`justfile:234`), not the other nine.
- Git sources are exempt from the root `exclude-newer = "7 days"` supply-chain gate (`pyproject.toml` comment on `[tool.uv]`), so the ten spec-kit pins bypass it.
- The packages' version and `ENGINE_VERSION` (`0.9.2`) are independent of spec-kit's registry versions; the comment references "engine 0.9.2" summary vectors recorded in spec-kit (`pyproject.toml` comment, 7955fef). So an engine change that moves a number needs a spec-kit vector change and a pin bump: a two-repo atomic change.

## 11. Root `pyproject.toml` and `justfile` as dependency history (read)

- Distribution name is `search` version `1.0.0` for the whole service ("ONE/DFO Search API", `pyproject.toml:[project]`), though it ships ten packages (`[tool.uv.build-backend] module-name`). Evidence of organic growth: the service began as Search.
- Base `dependencies` is just pydantic, pydantic-settings, typing-extensions, dfo-data-tools, cachetools; everything real sits in five extras: `engine`, `datasets`, `graph`, `api`, `eval`, plus `sdmx`, `coverage`. The Dockerfile and `justfile` sync `--extra engine --extra datasets --extra graph` (`Dockerfile:~40`, `justfile:SYNC_ARGS`), so one image carries all surfaces and the justfile `dev` target starts them together. The per-extra comments are the history: `api` pins `fastapi>=0.165.0,<0.166` with an upper bound because `src/datasets_api/doors/publish.py` imports private `fastapi._compat` (`ModelField`, `get_missing_field_error`); data-tools' own `surface` extra says `fastapi>=0.139.2` and the root comment says 0.139.2 "locks the route table an included router builds on its first request" (two different fastapi floors for the same dependency).
- Dependency choices recorded in comments: `typesafe-sdk[zstd]==0.7.6` exact pin because 0.6.0 and 0.7.0 "broke its API" (System One client, `binders/jev_client.py`); `langfuse>=5.2,<6`; `google-genai[httpx]`; `resolvekit==0.1.13` exact pin ("pre-1.0, API edges move", data-tools `pyproject.toml:resolve`); Cloud SQL connector + `pg8000`; `google-cloud-tasks` for the over-budget mint worker; `numpy` only because pyarrow lacks a popcount kernel and a float64 round trip mis-locates bits near the top of a 64-bit mask (data-tools `pyproject.toml:coverage` comment).
- Stale names: extra `coverage` carries GCS and BigQuery for `artifact_publication` and `origin_catalogue.job`, not coverage (`packages/dfo-data-tools/pyproject.toml:60-84` says it is "named `coverage` ... only the importable package name collides with coverage.py"). The `datasets` extra comment still says "the coverage artifact datasets_surface() loads", while coverage is now a release view. `README.md:40` still says the service needs "the coverage index and origin catalogue" as the two artefacts; `justfile:527-528` shows the real inputs `GRAPH_RELEASE_URI` and `ORIGIN_CATALOGUE_URI`, plus a third, the search catalogue, built at deploy.
- `justfile` is 652 lines in one file: setup, env creation from Secret Manager, dev, test, spec-kit pin check, eval, build, deploy (`justfile:36-646`). Not a library problem, but it is where the "just check predicts CI" claim lives and it duplicates CI's `UV_SYNC_ARGS`.

## 12. Concepts and vocabulary

| Term | Definition in this slice | Synonyms / conflicts |
|---|---|---|
| graph release | One build of the DFO graph layer per import: parts, manifest, pointer (`graph_release/__init__.py`) | "release" also means a spec-kit release (docs), a deploy release (`$RELEASE_SHA` in deploy) and a catalogue "release" (`dfo_spec_kit_components` 2026.12.1) |
| origin catalogue | Which provenances, variables, topics the API admits and from which Data Commons (`origin_catalogue/__init__.py`) | "catalogue" also names the components catalogue, the search catalogue, `MATERIALISE_CODE_CATALOGUE`, code catalogues; four unrelated things share the word |
| coverage index | In-memory `(variable, facet_id)` rows with year masks (`series_coverage/index.py`) | "coverage" also `materialise.window.Coverage` (row counts), `Coverage` in finish, "coverage gaps" in national currency, `coverage` extra |
| generation | A graph serving-revision token plus origin catalogue build id (`graph_generation`) | "generation" also `materialise/generation.py` (frame generation) |
| frame | `dfo_frame_grammar.Frame`, an Arrow table in grammar | "frame1" document; Presentation "frame view" |
| op-spec / recipe / tree | Verb call / tree of op-specs / normal form (`op_spec.py`, `recipe.py`) | "step", "steps" (description steps, `run_steps` steps, `steps.Step`) are three notions |
| member | StatVar member of a family (`statvar_members`), also an element of a group in `materialise_group` | "group member", "dataset member" |
| preview | Search's bounded observation read (`materialise_preview`) | "preview" is also an output-option |

## 13. Patterns worth keeping (with evidence)

1. Pure, store-free engine with pinned test vectors: `dfo-analysis-engine` has no I/O, hash-pinned `ops_`/`ocv_` vectors, an `ENGINE_VERSION` bound into identity (`execution_identity.py:22`, README last line). The `HASHED_WHEN_SET` annotation lets the grammar grow without moving old ids (`op_spec.py:359,707,874`).
2. Dependency inversion by Protocol at the library edge: `materialise.graph.GraphReader`, `assembler.ports`, `statvar_members` defines "its structural graph protocol, independent of `materialise`" (`statvar_members/__init__.py`), `description` is "pure functions over stdlib and pydantic types" (`description/__init__.py`). This is why `assembler` and `description` can be tested with fakes (`assembler/fakes.py`).
3. Content-addressed immutable artefacts with a single pointer and a build lease (`graph_release/format.py`; `artifact_publication/jobs.py`), plus verify jobs that gate deploys (`deploy/README.md:141-148`). The pattern is sound; its implementations are triplicated.
4. A request binds one release and one catalogue at entry so one request never mixes builds across a swap (`graph_release/context.py` docstring, `origin_catalogue/context.py`).
5. Generation-stamped caches: every graph-derived cache keys on a captured `GenerationStamp` and clears once per change (`packages/dfo-data-tools/README.md` "Graph Generation"; `graph_generation/provider.py`). Honest failure mode: unknown generation uses a 1 h lifetime and logs once.
6. Importable-without-extras discipline with a CI smoke job (`scripts/smoke_package_install.sh`, `ci.yml:451-478`) and an independence test for `dc_sdmx` (`tests/dc_sdmx/test_independence.py`, referenced in `pyproject.toml` `sdmx` extra comment). Weakness noted in P3.
7. Typed error and refusal registries with one mapping function (`dfo_analysis_engine/refusal.py:` `refusal_for_engine_error`; `materialise/codes.py` `MATERIALISE_CODE_CATALOGUE`).

## 14. Problems observed

Format: ID, title. Category. Evidence. Who it hurts. Severity. Confidence.

- P1. One 12-package import cycle among "libraries". Category: coupling. Evidence: section 5 (`dfo_platform/single_flight_cache.py:61` imports `graph_generation`; `graph_generation/source.py:13` imports `graph_release.serving_revision`; `graph_release` imports 9 others; `unit_words/price_basis.py:32` imports `code_index.labels`; `code_index` imports `unit_words`). Hurts: anyone trying to extract, test or version a package alone; the engine split cannot be repeated for `dc_sdmx`/`dc_graph`. Severity: high. Confidence: verified by script (package level); module-level safety inferred.
- P2. `dfo-data-tools` has no principled boundary and no outside installer. Category: evolvability. Evidence: README documents 11 of 16 modules (`packages/dfo-data-tools/README.md:7-21`); pyproject `description` names three ("Materialisation pipeline, SDMX client, shared wire vocabulary"); `ai` does not depend on it (section 4); pipelines repo not verified. Hurts: maintainers deciding where code goes; reviewers; a redesign that would otherwise keep the boundary. Severity: high. Confidence: verified for `ai` clone, inferred for pipelines.
- P3. The "bare install imports assembler" claim is nominal. Category: testing cost / operability. Evidence: `assembler/__init__.py` has no imports, so `import assembler` passes the smoke check (`scripts/smoke_package_install.sh:70`), but `assembler/resolve.py:33-34`, `bind.py:38`, `pipeline/export_component.py:105-141` import `materialise.*`, and `materialise/__init__.py` imports `dc_graph` which imports `httpx` (`dc_graph/client.py:36`), which the same script asserts is absent from the bare install. So `assembler.resolve` cannot import on a bare install. `README.md:` "With no extras, `assembler` ... import" and pyproject comment at `pyproject.toml:35-39` repeat it. Hurts: external consumers if any; misleading docs. Severity: medium. Confidence: verified by reading imports (did not run the install).
- P4. Three copies of the refresh service and three `read_pointer` functions. Category: duplication. Evidence: section 8. Hurts: every reliability fix (for example `cpu_idle` handling, failure back-off) must be made three times; behaviour differences (60 s vs 300 s) are accidental. Severity: high. Confidence: verified (read all three).
- P5. Overlapping artefacts: origin catalogue DFO half duplicates the release's `origin` view; search catalogue is a third artefact whose build key includes the image commit. Category: duplication / operability. Evidence: `graph_release/origin.py` docstring ("the catalogue job reads both from Spanner ... a release copies those rows"), `deploy/README.md:132-159` (three jobs, candidate job, two verify steps, deploy about 9 minutes dev / 12 production, `deploy/README.md:163`). Hurts: deploy time and failure modes; rollback needs three images aligned. Severity: high. Confidence: verified in docs, behaviour inferred.
- P6. `materialise` is a 35,880-line package with a 4,416-line `generation.py`, functions of 250-290 lines with 15 arguments, and it depends on origin catalogue, coverage, release and code index. Category: complexity. Evidence: section 6 table; `code_index/query.py:531` `CodeIndex.__init__` 366 lines and 25 keyword arguments; `dc_graph/client.py:497` `__init__` 173 lines with 28 parameters. 81 functions exceed 100 lines and 12 exceed 200 (AST count over 5,500 functions in both packages, including `dfo_platform`). Hurts: every change to mints; the 1.5x test ratio shows it. Severity: high. Confidence: verified (AST).
- P7. Search depends on `materialise` as a facet-planning library (imports `facets` 33 times, `rate_tables` 21, `roles` 19) while `materialise` mirrors Search logic by copy (`materialise/window.py:4`, `materialise/recipes.py:46`, `materialise/facets.py:2781`). Category: coupling / duplication. Hurts: any change to roles or windows must be changed twice without a test I could find (inferred; I did not search tests for parity checks, but `materialise/frame_build.py:38` says one test exists for a prefix: "`test_frame_build.py` checks it"). Severity: medium. Confidence: verified for the comments, inferred for missing parity tests.
- P8. Three rolling-period implementations plus a fourth in `ai`. Category: duplication. Evidence: section 7. Severity: medium. Confidence: verified for the three here; `ai` copy from its comments.
- P9. Ten spec-kit pins and a 207-line changelog in a TOML comment; docs say six pins. Category: evolvability / operability. Evidence: section 10. Hurts: every contract change across two repos; new contributors following `docs/development.md:84-87` fail `uv lock`. Severity: high. Confidence: verified.
- P10. Docs drift: `README.md:40` names two artefacts (coverage index, origin catalogue); real inputs are the release, origin catalogue, search catalogue. `packages/dfo-data-tools/README.md` extras table says `sdmx = httpx, pyarrow>=18` while pyproject says `pyarrow>=26.0.1` and adds `google-auth[requests]` (`packages/dfo-data-tools/pyproject.toml:48`), `surface` fastapi `>=0.138` vs `>=0.139.2`; it describes `code_index` as consumed "in production by `materialise.reshape.decode_columns`" though Search imports it in 138 files. Category: inconsistency. Severity: medium. Confidence: verified.
- P11. Spec-kit contract changes need a four-step cross-repo release; behaviour-only changes are caught after merge by the sdk's scheduled run (`docs/development.md:89-90`). Category: testing cost. Severity: medium. Confidence: verified in docs.
- P12. Data Commons access has no single port: two HTTP implementations, six wrapper/adapter classes, 67 reader Protocols, a UN `SdmxClient` built in at least six places. Category: duplication / complexity. Evidence: section 9. Severity: medium. Confidence: verified counts; overlap in behaviour inferred.
- P13. Package tests are outside their packages (except the engine). `tests/` holds 798,000 lines for both repos' code per the brief; data-tools tests sit in 15 root directories and the smoke job is the only package-isolation test. Category: testing cost. Severity: low. Confidence: verified (directory listing).
- P14. Build code lives with serving code: `origin_catalogue/job.py` 2,412, `code_index/export.py` 3,258, `graph_release/job.py` 1,101 and `gate.py` 1,022 ship in the service image and are imported by the serving packages' graphs. Category: coupling. Severity: medium. Confidence: verified by size and docstrings.
- P15. Request-time services start daemon threads from the request path on a timer (`graph_release/service.py:652-672`). It is a deliberate fix for `cpu_idle=true` (docstring), but it means refresh latency depends on traffic and a swap runs under the Datasets `ByteLedger.exclusive` guard that blocks frames. Category: operability. Severity: medium. Confidence: verified (docstring).
- P16. `dfo_platform` (wire layer) imports `graph_generation` for its single-flight cache, so the "pure core" is not pure of graph concepts. Evidence `dfo_platform/single_flight_cache.py:61`. Category: coupling. Severity: low. Confidence: verified.
- P17. Naming: the root distribution is called `search` and the package `dfo-data-tools` contains no tools and 16 unrelated domains; "catalogue" and "coverage" each denote 4-5 things (section 12). Category: naming. Severity: low. Confidence: verified.
- P18. Dead or stale code candidates: `series_coverage/loader.py` docstring references a "published coverage build" that no longer exists as an artefact (coverage now a release view); extra named `coverage`; `README.md:40`. Category: dead code. Severity: low. Confidence: inferred (I did not check every symbol for callers).

## 15. Duplication summary

Between packages: refresh service x3 (`graph_release`, `origin_catalogue`, `search.catalogue`); `read_pointer` x3; rolling x3 (+ `ai`); UN Data Commons clients x2 (`UnAvailabilityClient`/`OriginGraphClient` and `UnSiteClient`); graph reader Protocols x67; wrappers over `SdmxClient` x3.
Between packages and `src/`: `materialise.window` vs `search.models.in_window`; `materialise.recipes` role keys vs `search.models.identity`; `search.catalogue` vs `artifact_publication`; Search's `LiveGraphClient` vs `OriginGraphClient` (the first wraps the second, adding Search-only result types and errors).
Between repos: engine helpers re-implemented in `ai` (comments in `ai/services/harness/src/harness/cards/charts/binding.py`), and `FrameRef` identified in `ai/packages/common/README.md:79` alongside `dfo_analysis_engine.frame_ref`.

## 16. What makes it hard to change

1. The package cycle (P1): no package can be built or tested without most of the others.
2. Size of the hottest files: `generation.py` 4,416, `dc_graph/client.py` 3,711, `series_coverage/index.py` 3,452, `facets.py` 3,422, `code_index/export.py` 3,258, `statvar_members/enumerate.py` 3,089, `dc_sdmx/client.py` 2,874.
3. Behaviour is bound to artefact formats and hashes (`FORMAT`, `ENGINE_VERSION`, catalogue versions); a change to any rule that moves a number moves identity in two repos.
4. The three-job deploy choreography (section 8) with a rollback floor.
5. Pins to a spec-kit commit rather than a tag, in ten places, with docs that count six.
6. Copy-based "mirror" rules with no single owner.

## 17. Not verified

- Pipelines repo and notebooks: not available. Whether anything outside `ai` installs `dfo-data-tools` is unknown. The `ai` clone is the current checkout and may differ from the revision the apis docs were written against.
- Whether the cycles are module-level acyclic: I computed package-level cycles only.
- Run-time memory and time numbers: none measured; the 250,000-row sync ceiling and 16-way concurrency are defaults read from code.
- Behavioural parity of the duplicated rules (rolling, window, role keys) was not tested. I did not search the tests for parity checks.
- Whether the harness in `ai` runs verbs locally: `program/steps.py` imports `AnalysisRefused` and `calls` references; not read in depth.
- Whether `unit_words` and `statvar_members` are used at job time beyond what imports show.
- I did not check whether each "Mirrors ..." comment has a guarding test.
- `dfo_platform` internals (other agent), `datasets_api` runner internals (5,797 lines) and Search engine internals were not read beyond their import lines and docstrings.
