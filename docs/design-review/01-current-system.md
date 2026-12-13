# Current system reference

Scope: the DFO data APIs repo (`/home/user/apis`) as built on 2026-12-12. This document describes. It does not judge. Problems are in a separate document. Sources are cited as evidence files (A1 to A16), mechanical artefacts (`mech/...` under `evidence/mechanical/`) or `path:line`. Where evidence files disagree on a count, the mechanical inventory is used and the disagreement is noted.

This document describes the code at commit `5ec3231f`. On `dev` since then, pull requests #727, #799 and #802 have moved almost every module, and a fourth will move Search. Module names map onto `dev` at `426aaf5a` as follows.

| Module at `5ec3231f`   | On `dev` at `426aaf5a`                                                                                              |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `search`               | `search`, in place until the fourth pull request                                                                    |
| `dfo_apis`             | `dfo_apis.app`                                                                                                      |
| `datasets_api`         | `dfo_apis.datasets`, and `dfo_apis.maintenance` for `maintenance.py`                                                |
| `dataset_store`        | `dfo_apis.stores.database` and `dfo_apis.stores.dataset_records`                                                    |
| `artifact_store`       | `dfo_apis.stores.artifacts`                                                                                         |
| `spec_registry`        | `dfo_apis.stores.specs`                                                                                             |
| `graph_api`            | `dfo_apis.graph`                                                                                                    |
| `skills_api`           | `dfo_apis.skills`                                                                                                   |
| `presentation_api`     | `dfo_apis.presentation`                                                                                             |
| `presentation_store`   | `dfo_apis.presentation.store` and `dfo_apis.presentation.frames`                                                    |
| `dfo_platform`         | `dfo_data_tools.platform`                                                                                           |
| `graph_generation`     | `dfo_data_tools.platform.generation`                                                                                |
| `artifact_publication` | `dfo_data_tools.platform.publication`                                                                               |
| `dc_graph`             | `dfo_data_tools.datacommons.graph`                                                                                  |
| `dc_sdmx`              | `dfo_data_tools.datacommons.sdmx`                                                                                   |
| `graph_release`        | `dfo_data_tools.release`                                                                                            |
| `materialise`          | `dfo_data_tools.materialise`, and four of its rule modules in `dfo_data_tools.indexes.source_facts`                 |
| `code_index`           | `dfo_data_tools.indexes.code_index`                                                                                 |
| `statvar_members`      | `dfo_data_tools.indexes.statvar_members`                                                                            |
| `entity_resolution`    | `dfo_data_tools.indexes.entity_resolution`                                                                          |
| `series_coverage`      | `dfo_data_tools.indexes.series_coverage`                                                                            |
| `origin_catalogue`     | `dfo_data_tools.indexes.origin_catalogue`                                                                           |
| `skills_index`         | `dfo_data_tools.indexes.skills_index`                                                                               |
| `unit_words`           | `dfo_data_tools.indexes.unit_words`                                                                                 |
| `assembler`            | `dfo_data_tools.assembler`                                                                                          |
| `description`          | `dfo_data_tools.description`                                                                                        |
| `dfo_analysis_engine`  | `dfo_analysis_engine`, regrouped into `verbs`, `paired_verbs`, `kernel`, `spec`, `vocabulary`, `run` and `identity` |

`dfo_apis` is `src/dfo_apis`, `dfo_data_tools` is `packages/dfo-data-tools/src/dfo_data_tools`, and `dfo_analysis_engine` is `packages/dfo-analysis-engine/src/dfo_analysis_engine`. Tests of the moved code are under `tests/apis` and `tests/data_tools`.

## 1. The system in one page

One FastAPI service serves five surfaces: Search, Datasets, Graph, Presentation and Skills. They are composed in `src/dfo_apis/app.py:220` into `dfo_platform.create_app` (`packages/dfo-data-tools/src/dfo_platform/app.py:1118`). Every surface mounts at `/api/<surface>`. Search is always on. The others are switched by `DFO_{DATASETS,GRAPH,PRESENTATION,SKILLS}_SURFACE`. The same image also runs as a worker (`DFO_WORKER_SURFACE`) and as scheduled jobs (A1, A5, `deploy/README.md`).

What the surfaces do:

- **Search** turns a question or parsed parts into dataset definitions (`spec`s) with a content-derived `spec_id`. It calls Gemini and the Data Commons graph. It has no database (A2).
- **Datasets** registers a definition, builds a frame from upstream observations, stores versions and files, and serves manifests and signed file links. It runs slow builds as async operations on the worker. It also runs analysis over frames (A4, A5).
- **Graph** serves a read-only reference graph (nodes, schema, sources, StatVar tables) from a release built offline (A6).
- **Presentation** stores charts ("components") and published sets of them ("shares"), and draws them on Datasets frames (A7).
- **Skills** serves markdown guides for agents from an in-memory index (A7).

`/api/v1` is not served by the service. It is a website rewrite (`website/next.config.ts:88-98`, `website/src/lib/proxy/surfaces.ts`). The service is a private Cloud Run service. The website adds a Google ID token (`X-Serverless-Authorization`) and forwards only some paths (A12). The `ai` service calls the service directly at `/api/...` with its ID token (A11).

### Deployed units

| Unit                      | What it is                                                                                                                                                                                                                            | Source                       |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| `SERVICE_APIS`            | Cloud Run service, the five surfaces, 1 vCPU, 4 GiB, 1 to 5 instances                                                                                                                                                                 | A16 K-15, `deploy/README.md` |
| `SERVICE_WORKER`          | Same image, `DFO_WORKER_SURFACE`, one route, concurrency 1, internal ingress, up to 4 instances, OIDC                                                                                                                                 | A5, A4                       |
| Jobs (same image)         | `JOB_DATASETS_MIGRATE`, `JOB_PRESENTATION_MIGRATE`, `JOB_DATASETS_MAINTENANCE`, `JOB_ORIGIN_CATALOGUE` (15 min), `JOB_ORIGIN_CATALOGUE_CANDIDATE`, `JOB_GRAPH_RELEASE` (2 min), `JOB_SEARCH_CATALOGUE`, `JOB_DATASETS_REFERENCE_GATE` | `deploy/README.md`, A8       |
| Cloud SQL Postgres        | Databases `datasets` and `presentation`                                                                                                                                                                                               | A5, A7                       |
| GCS buckets               | Artefact working (30-day lifecycle), artefact pinned, graph release, origin catalogue, search catalogue                                                                                                                               | A5, A8                       |
| Cloud Tasks and Scheduler | Queue `DFO_TASKS_QUEUE` to `DFO_WORKER_URL`, Scheduler triggers jobs                                                                                                                                                                  | A4, A5                       |
| Website gateway           | Next.js 16 on Cloud Run, public `/api/v1/*`, a Postgres database (Better Auth, rate limits, shares)                                                                                                                                   | A12                          |
| `ai` service              | Separate repo, one Cloud Run service with harness, data, analysis and presentation MCP tools, combined MCP at `/mcp/`                                                                                                                 | A11                          |

Disagreements: A1 says "eight deployable units" but lists 2 services and 7 jobs. The deploy README lists 8 jobs. Worker memory is 4 GiB in one doc and 6 GiB in another. A5 calls Presentation's store a schema. A1 and A7 call it a database. A1 says the service is open to every caller. A10, A11 and A12 show a private service behind the gateway. The mechanical evidence and A12 are followed here.

### Context diagram

```
 Browsers ----> Website gateway (Next.js)  --/api/v1/{search,datasets,graph}/*, presentation/components|shares, /codes, /openapi.json
 3rd-party code -> (API keys, rate limits, Postgres)  \
 Python / TS SDK -> public /api/v1 -------------------+--> SERVICE_APIS (FastAPI, private, ID token)
                                                      |      Search | Datasets | Graph | Presentation | Skills
 LLM agents --> MCP --> ai service ---direct /api/*---+         |        |  \          |
 (website -> /api/v1/studio/* -> ai)                            |        |   `-> Cloud Tasks --> SERVICE_WORKER
                                                                |        |                         (build, run op)
        Gemini, TypeSafe "Jev" <-- Search                       |        v
        Data Commons mixer, SDMX, UN System DC <-- Search, Datasets, release builders
                                      Cloud SQL: datasets, presentation     GCS: artefacts, graph release,
                                      Jobs: migrate, maintenance, graph release (2 min),   origin catalogue,
                                      origin catalogue (15 min), search catalogue           search catalogue
```

Upstream services (A1, A8, A11) are Gemini (default `gemini-3.5-flash-lite` in code, README says `gemini-flash-lite-latest`), TypeSafe "Jev", Mistral (dev parser replay only) and Langfuse. They also include the Data Commons mixer (graph `/v2/*`, SDMX `/data` and `/availability`), UN System Data Commons, BigQuery and Spanner (graph release builder), and the Cloud Run Admin API (graph generation).

## 2. Baseline numbers

| Measure                        | Value                                                                                                                                                                                                                                                                                                                      | Source                                  |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- |
| Operations in OpenAPI          | 87 (GET 62, POST 20, PUT 3, PATCH 1, DELETE 1); 82 paths; 0 deprecated, no `securitySchemes`                                                                                                                                                                                                                               | `mech/routes.csv`, `openapi_stats.json` |
| Operations per surface         | Search 7, Datasets 33, Graph 21, Presentation 21, Skills 4, platform 1                                                                                                                                                                                                                                                     | same                                    |
| Paths per surface              | 7, 31, 21, 18, 4, 1                                                                                                                                                                                                                                                                                                        | same                                    |
| Operations with a request body | 23                                                                                                                                                                                                                                                                                                                         | `openapi_stats.json`                    |
| Success statuses declared      | 200 x80, 304 x4, 302 x4, 202 x3, 201 x3, 204 x1; `default` error on all 87, 400 on 64                                                                                                                                                                                                                                      | same                                    |
| Method-routes outside OpenAPI  | 57 (49 id-grammar refusals, 8 FastAPI docs) plus the worker route (separate app)                                                                                                                                                                                                                                           | `routes.csv` has 144 rows               |
| Schemas (components)           | 526, reachable per surface: Search 197, Datasets 169, Graph 120, Presentation 55, Skills 12, platform 6                                                                                                                                                                                                                    | `openapi_stats.json`                    |
| Problem codes                  | 140 distinct (Datasets 76, Search 22, platform 22, Presentation 17, Skills 2, Graph 1), spec-kit registry has 278 entries (173 refusals, 89 warnings, 16 retired)                                                                                                                                                          | `problem_codes.json`, A9                |
| Environment variables          | 289 distinct names in `env_vars_by_package.json` (279 literal, 10 placeholders); 297 per-package entries. `.env.example` covers about 67, and `docs/reference.md` about 45                                                                                                                                                 | A9                                      |
| Source lines                   | 436,555 in 906 files, 14,923 functions: `src/` 290,254; `dfo-data-tools` 125,311 (16 packages); `dfo-analysis-engine` 20,990                                                                                                                                                                                               | `size_by_package.csv`                   |
| Largest packages (lines)       | search 171,331, datasets_api 85,566, materialise 35,938, dfo_analysis_engine 20,990, code_index 15,506, graph_api 14,250, origin_catalogue 13,689                                                                                                                                                                          | same                                    |
| Large units                    | 115 modules over 1,000 lines; 289 functions over 100 lines; 265 functions with cyclomatic complexity above 20, 15 above 50                                                                                                                                                                                                 | A9                                      |
| Test lines                     | 779,214 in 1,568 files, 20,785 test functions, 1.78 test lines per source line (A9)                                                                                                                                                                                                                                        | A9, brief says 798,000 and 1,612        |
| Test-to-source by package      | search 2.05, datasets_api 1.88; `dfo_analysis_engine` has no test directory, mapped sum 747,475                                                                                                                                                                                                                            | `test_to_source_ratio.csv`              |
| Largest response               | `POST /api/search/resolve`: 159 models, 788 fields, 12 models deep (11 `$ref` hops), JSON Schema 389 KB with 169 `$defs`, about 264,000 characters of descriptions. `ResolvedSpec` has 39 properties                                                                                                                       | A2, `openapi_stats.json`                |
| Deepest responses              | resolve 11, graph `nodes` 7, graph `node` 6, datasets `analysis` 6, five Datasets reads at 5                                                                                                                                                                                                                               | `openapi_stats.json`                    |
| Concepts a client learns       | 87 vocabulary rows (Search 33, Datasets 24, Graph 15, Presentation 15); 73 distinct after merging same-name terms across surfaces. Two Search rows cover several terms, so the true count is higher                                                                                                                        | A2, A4, A6, A7                          |
| Commits (`origin/dev`)         | 1,492 total; 346 merges; 1,146 non-merge; 14 bulk imports excluded leaves 1,132                                                                                                                                                                                                                                            | `churn_summary.json`, A9                |
| Commit types                   | fix 623, feat 177, test 120, perf 58, docs 57, refactor 39, chore 28, build 16, ci 9, revert 3, eval 2                                                                                                                                                                                                                     | same                                    |
| Fix-to-feature ratio           | 3.5 (623 to 177). datasets_api 3.9 (323 fix of 488 commits), search 3.6, entity_resolution 3.8, statvar_members 4.0, dfo_platform 0.75                                                                                                                                                                                     | `churn_by_package.csv`                  |
| History                        | 2026-10-05 to 2026-12-12 (about 10 weeks), peak 440 commits in the week of 2026-11-30                                                                                                                                                                                                                                      | A9                                      |
| Imports                        | 12-package cycle in `dfo-data-tools`, Datasets and Presentation form one strongly connected component; `dfo_platform` fan-in 23, fan-out: datasets_api 22, search 15, graph_api 13, presentation_api 12. On `dev` since #727 and #799 the package import graph has no cycle, and `.importlinter` enforces its layers in CI | `import_graph_summary.json`             |
| CI                             | 15 workflow files, 8 test shards, open issues 200 (A9, brief says 216, probably counting PRs), closed 34                                                                                                                                                                                                                   | A9                                      |

Count disagreements: environment variables (A9 289, A1 190 to 230). Test lines (A9 779,214 and 1,568 files, brief 798,000 and 1,612). Problem codes (A4 says Datasets 79 plus 19 shared, A1 says platform 20, mechanical 76, 22). Schemas (526 now, 515 in the spec-kit snapshot at an older commit `878b296` with 78 paths and no Skills).

## 3. Route inventory

All 87 operations from `evidence/mechanical/routes.csv` (rows with `in_schema` true), one row per operation. Row numbers follow the CSV order. The CSV has 144 data rows: these 87 plus 57 method-routes outside OpenAPI, listed after the tables.

Column keys. **Ref**: Y is in a `docs/reference.md` table (52 of 87). P is in prose only (line 112). N is absent. For **GW**, Y is forwarded by the website gateway. Y* is forwarded but needs a principal header the gateway drops (it passes only content-type, accept, user-agent, `x-dfo-client`, `mcp-*`), so it cannot authenticate. N is not forwarded (A12). **Consumers**: W website code, S SDK, A `ai`repo, G gateway pass-through only,`-` none found (A10, A11, A12, where A6 disagrees it is noted). **GET writes**: yes means a GET that creates, advances or enqueues state (A4 4.3, A7 8.3).

### Search (7)

| #   | Method | Path                       | Purpose                                                             | Ref | GW  | Consumers | GET writes |
| --- | ------ | -------------------------- | ------------------------------------------------------------------- | --- | --- | --------- | ---------- |
| 1   | POST   | `/api/search/resolve`      | Question, parsed parts or resubmitted entries to specs, JSON or SSE | Y   | Y   | W S A     | n/a        |
| 2   | POST   | `/api/search/options`      | Candidate entities for one role of a spec                           | Y   | Y   | W A       | n/a        |
| 3   | POST   | `/api/search/stated-scope` | Scope entries and provider mentions a text states                   | Y   | Y   | A         | n/a        |
| 4   | GET    | `/api/search/healthz`      | Liveness constant                                                   | Y   | Y   | -         | no         |
| 5   | GET    | `/api/search/json-schema`  | Request and response JSON Schema                                    | Y   | Y   | -         | no         |
| 6   | GET    | `/api/search/capabilities` | Caps, doors, recipe classes, code index stamp                       | Y   | Y   | A (probe) | no         |
| 7   | GET    | `/api/search/catalogue`    | Counts and checked example sentences, optional `place`              | Y   | Y   | W S A     | no         |

### Datasets (33)

| #   | Method | Path                                                          | Purpose                                                       | Ref | GW  | Consumers                   | GET writes                                                      |
| --- | ------ | ------------------------------------------------------------- | ------------------------------------------------------------- | --- | --- | --------------------------- | --------------------------------------------------------------- |
| 8   | GET    | `/api/datasets/healthz`                                       | Liveness constant                                             | Y   | Y   | A (probe)                   | no                                                              |
| 9   | GET    | `/api/datasets/json-schema`                                   | Schema document (conditional on a code constant)              | Y   | Y   | -                           | no                                                              |
| 10  | GET    | `/api/datasets/capabilities`                                  | Budgets, formats, input kinds, analysis execution identity    | Y   | Y   | A, S (escape hatch)         | no                                                              |
| 11  | GET    | `/api/datasets/operations/{operation_id}`                     | Poll an async operation, done returns the manifest            | Y   | Y   | W S A                       | yes: abandons, re-dispatches lost task, records rendering names |
| 12  | POST   | `/api/datasets/register`                                      | Store a definition without building                           | Y   | Y   | W A                         | n/a                                                             |
| 13  | POST   | `/api/datasets`                                               | Mint: build or reuse a version, 200 manifest or 202 operation | Y   | Y   | W S A                       | n/a                                                             |
| 14  | GET    | `/api/datasets/heads`                                         | Stored head per spec_id (1 to 64 ids)                         | N   | Y   | S, G                        | no                                                              |
| 15  | GET    | `/api/datasets/{id}`                                          | Latest manifest, dotted query options, can rebuild            | Y   | Y   | W S                         | yes: rebuild, advance head, enqueue head check or operation     |
| 16  | GET    | `/api/datasets/{id}/options`                                  | Output options for a definition                               | N   | Y   | W                           | yes: same rebuild and head advance as `GET /{id}`               |
| 17  | POST   | `/api/datasets/{id}/options`                                  | Output options for a posted definition (registers)            | N   | Y   | W                           | n/a                                                             |
| 18  | POST   | `/api/datasets/{id}/members`                                  | StatVar members behind a definition                           | N   | Y   | W                           | n/a                                                             |
| 19  | POST   | `/api/datasets/frames/refresh`                                | Is a frame current, answers current, moved or pending         | N   | Y\* | A, W (A4)                   | n/a                                                             |
| 20  | POST   | `/api/datasets/analysis`                                      | Run an analysis tree; 200 ready, 202 pending                  | N   | Y\* | S A                         | n/a                                                             |
| 21  | POST   | `/api/datasets/analysis/anchor`                               | Resolve a rolling anchor, stores nothing                      | N   | Y   | A                           | n/a                                                             |
| 22  | GET    | `/api/datasets/derived/{id}/{content_version}`                | Manifest of a derived frame (`ops_`, `ocv_`)                  | N   | Y   | S A, G                      | no                                                              |
| 23  | GET    | `/api/datasets/derived/{id}/{content_version}/files/{digest}` | 302 to signed URL for a derived file                          | N   | Y   | S, G                        | yes: renews expired file                                        |
| 24  | GET    | `/api/datasets/derived/{id}/{content_version}/file`           | Derived file bytes (200, not 302)                             | N   | Y   | A                           | yes: renews or re-renders                                       |
| 25  | PUT    | `/api/datasets/frames/{spec_id}/{content_version}/recipe`     | Store a recipe for a derived frame (publish grant)            | N   | Y\* | -                           | n/a                                                             |
| 26  | GET    | `/api/datasets/frames/{spec_id}/{content_version}/recipe`     | Read a recipe (publish grant)                                 | N   | Y\* | A                           | no                                                              |
| 27  | GET    | `/api/datasets/recipes/replays/{replay_key}`                  | Frame for a replay key (publish grant)                        | N   | Y\* | A                           | no                                                              |
| 28  | GET    | `/api/datasets/{id}/versions`                                 | Paged stored versions of a spec                               | N   | Y   | S A                         | no                                                              |
| 29  | GET    | `/api/datasets/{id}/renderings/{content_version}`             | Frame name for a rendering, by frame version                  | N   | Y   | A                           | yes: none (lookup)                                              |
| 30  | GET    | `/api/datasets/{id}/{content_version}`                        | Stored manifest and file links (snapshot)                     | Y   | Y   | W S A                       | yes: offers move-facts refill operations and task creates       |
| 31  | GET    | `/api/datasets/{id}/{content_version}/definition`             | Definition of a stored version                                | N   | Y   | A                           | no                                                              |
| 32  | GET    | `/api/datasets/{id}/{content_version}/description`            | Description document of a version                             | N   | Y   | A                           | no (may degrade labels)                                         |
| 33  | GET    | `/api/datasets/{id}/{content_version}/description/values`     | Paged values of a described property                          | N   | Y   | -                           | no                                                              |
| 34  | GET    | `/api/datasets/{id}/{content_version}/files/{digest}`         | 302 to 5-minute signed URL                                    | P   | Y   | W S A                       | yes: renews expired working-tier file                           |
| 35  | GET    | `/api/datasets/{id}/{content_version}/file`                   | Selector by `format`, `bundle`, `layout`; 302                 | N   | Y   | S                           | yes: renders and stores a missing file                          |
| 36  | GET    | `/api/datasets/{id}/{content_version}/observations`           | Stored rows of a version (preview)                            | N   | Y   | W                           | no                                                              |
| 37  | POST   | `/api/datasets/{id}/{content_version}/pin`                    | Promote a file to the pinned tier (irreversible)              | Y   | Y   | W S                         | n/a                                                             |
| 38  | POST   | `/api/datasets/frames/publish`                                | Upload client-computed rows under client ids (publish grant)  | N   | Y\* | - (generated SDK type only) | n/a                                                             |
| 39  | POST   | `/api/datasets/exports`                                       | Prepare a pinned export file with facts and licences          | Y   | Y   | A, W (G)                    | n/a                                                             |
| 40  | GET    | `/api/datasets/exports/{export_id}`                           | 302 to the prepared file, does not render                     | Y   | Y   | W (G)                       | no                                                              |

### Graph (21)

| #   | Method | Path                                | Purpose                                         | Ref | GW  | Consumers            | GET writes |
| --- | ------ | ----------------------------------- | ----------------------------------------------- | --- | --- | -------------------- | ---------- |
| 41  | GET    | `/api/graph/healthz`                | Liveness constant                               | Y   | Y   | A (probe)            | no         |
| 42  | GET    | `/api/graph/capabilities`           | Limits, doors, kinds, data builds               | Y   | Y   | A (probe)            | no         |
| 43  | GET    | `/api/graph/json-schema`            | Schemas of 16 request and response models       | Y   | Y   | -                    | no         |
| 44  | POST   | `/api/graph/resolve`                | Names to graph refs (1 to 25 texts)             | Y   | Y   | S A                  | n/a        |
| 45  | GET    | `/api/graph/documentation/{dcid}`   | Source documentation of a Dataset or Provenance | Y   | Y   | W A                  | no         |
| 46  | GET    | `/api/graph/sources`                | Source catalogue: DFO, base, UN                 | Y   | Y   | W A                  | no         |
| 47  | GET    | `/api/graph/schema`                 | Whole schema document                           | Y   | Y   | W                    | no         |
| 48  | GET    | `/api/graph/schema/terms`           | Classes and Properties, DFO and base            | Y   | Y   | W                    | no         |
| 49  | GET    | `/api/graph/schema/terms/un_system` | Classes and Properties of UN deployment         | Y   | Y   | W                    | no         |
| 50  | GET    | `/api/graph/schema/usage`           | Model usage per DFO Provenance                  | Y   | Y   | W                    | no         |
| 51  | GET    | `/api/graph/schema/usage/base`      | Model usage per base Provenance (3.9 MB)        | Y   | Y   | W                    | no         |
| 52  | GET    | `/api/graph/schema/usage/un_system` | Model usage per UN agency                       | Y   | Y   | W                    | no         |
| 53  | GET    | `/api/graph/schema/node/{dcid}`     | One node and its schema neighbours              | Y   | Y   | W                    | no         |
| 54  | POST   | `/api/graph/schema/check`           | Check up to 2,000 candidate StatVar definitions | Y   | Y   | W                    | n/a        |
| 55  | GET    | `/api/graph/schema/search`          | Search-box lookup over schema nodes             | Y   | Y   | W                    | no         |
| 56  | GET    | `/api/graph/node/{dcid}/members`    | Paged members by `relation` (7 relations)       | Y   | Y   | - (A6 disagrees)     | no         |
| 57  | GET    | `/api/graph/roots`                  | Code systems, groups, regions, sources          | Y   | Y   | -                    | no         |
| 58  | GET    | `/api/graph/variables`              | Paged StatVars Search serves                    | Y   | Y   | - (G, third parties) | no         |
| 59  | GET    | `/api/graph/variables/table`        | Parquet table of the same set, ETag and 304     | Y   | Y   | S                    | no         |
| 60  | GET    | `/api/graph/node/{dcid}`            | One node under a 16-kind envelope               | Y   | Y   | S                    | no         |
| 61  | POST   | `/api/graph/nodes`                  | Up to 50 nodes in one read                      | Y   | Y   | W A                  | n/a        |

### Presentation (21)

| #   | Method | Path                                                                           | Purpose                                                | Ref | GW  | Consumers             | GET writes                                                          |
| --- | ------ | ------------------------------------------------------------------------------ | ------------------------------------------------------ | --- | --- | --------------------- | ------------------------------------------------------------------- |
| 62  | GET    | `/api/presentation/healthz`                                                    | Liveness constant                                      | Y   | N   | -                     | no                                                                  |
| 63  | GET    | `/api/presentation/capabilities`                                               | Three-field document                                   | Y   | N   | -                     | no                                                                  |
| 64  | POST   | `/api/presentation/components`                                                 | Create a card from an intent, returns write token once | Y   | Y   | S A, G                | n/a                                                                 |
| 65  | PATCH  | `/api/presentation/components/{component_id}`                                  | Merge a partial intent (needs write token)             | Y   | Y   | A, G                  | n/a                                                                 |
| 66  | GET    | `/api/presentation/components/{component_id}`                                  | Read a component revision (capability URL)             | Y   | Y   | W S A                 | no                                                                  |
| 67  | GET    | `/api/presentation/components/{component_id}/revisions/{revision}/data`        | Data behind a revision (zip, csv, xlsx, parquet)       | N   | Y   | W                     | no                                                                  |
| 68  | POST   | `/api/presentation/components/{component_id}/revisions/{revision}/render`      | Redraw a revision on another frame (refresh grant)     | N   | Y\* | A, W (A7)             | n/a                                                                 |
| 69  | GET    | `/api/presentation/components/{component_id}/revisions/{revision}/render/data` | Export drawn on another frame (refresh grant)          | N   | Y\* | A                     | no                                                                  |
| 70  | GET    | `/api/presentation/frames/{spec_id}/{content_version}`                         | Frame view: dimensions and values                      | Y   | N   | S A                   | no                                                                  |
| 71  | GET    | `/api/presentation/frames/{spec_id}`                                           | Frame view of the newest version                       | Y   | N   | A                     | possible: resolves newest through Datasets, may rebuild (A7 s6)     |
| 72  | GET    | `/api/presentation/release`                                                    | Catalogue release: schemas, limits, retry modes        | Y   | N   | A                     | no                                                                  |
| 73  | POST   | `/api/presentation/shares`                                                     | Publish cards under a short id                         | Y   | Y   | W S                   | n/a                                                                 |
| 74  | GET    | `/api/presentation/shares/{share_id}`                                          | Read a share                                           | N   | Y   | W S                   | no                                                                  |
| 75  | PUT    | `/api/presentation/shares/{share_id}`                                          | Replace share cards (write token)                      | N   | Y   | S                     | n/a                                                                 |
| 76  | DELETE | `/api/presentation/shares/{share_id}`                                          | Take down a share (write token)                        | N   | Y   | W S                   | n/a                                                                 |
| 77  | POST   | `/api/presentation/shares/{share_id}/snapshot`                                 | Convert a live share to a snapshot                     | N   | Y   | W S                   | n/a                                                                 |
| 78  | PUT    | `/api/presentation/shares/{share_id}/import`                                   | Import a website share (share_import grant)            | N   | Y\* | W (one-off migration) | n/a                                                                 |
| 79  | GET    | `/api/presentation/share-sample`                                               | Random share sample (verify grant)                     | N   | N   | - (replay probe)      | no                                                                  |
| 80  | GET    | `/api/presentation/shares/{share_id}/history`                                  | Keyset-paged frames a slot served                      | N   | Y   | W S                   | no                                                                  |
| 81  | GET    | `/api/presentation/shares/{share_id}/slots/{slot}`                             | Card drawn on the served frame, ETag                   | N   | Y   | W S                   | yes: claims freshness check, records served frame, may rebuild data |
| 82  | GET    | `/api/presentation/shares/{share_id}/slots/{slot}/data`                        | Rows behind the slot card                              | N   | Y   | W                     | yes: as slot read                                                   |

### Skills (4)

| #   | Method | Path                                      | Purpose                                      | Ref | GW  | Consumers | GET writes |
| --- | ------ | ----------------------------------------- | -------------------------------------------- | --- | --- | --------- | ---------- |
| 83  | GET    | `/api/skills/healthz`                     | Liveness constant                            | Y   | N   | A (probe) | no         |
| 84  | GET    | `/api/skills`                             | All skills: front matter, breadth, resources | Y   | N   | A         | no         |
| 85  | GET    | `/api/skills/{skill_id}`                  | One skill with `SKILL.md` text               | Y   | N   | A         | no         |
| 86  | GET    | `/api/skills/{skill_id}/resources/{path}` | One reference file                           | Y   | N   | A         | no         |

### Platform (1)

| #   | Method | Path            | Purpose                                                                | Ref | GW  | Consumers | GET writes |
| --- | ------ | --------------- | ---------------------------------------------------------------------- | --- | --- | --------- | ---------- |
| 87  | GET    | `/codes/{code}` | Code registry entry (spec-kit registry merged with surface catalogues) | Y   | Y   | W S       | no         |

### Routes outside OpenAPI (57 method-routes in the CSV, plus the worker)

| Route                                                                                                                                                                                                                                    |                       Count | What it does                                                                                                                                  | Source           |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------: | --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| `datasets_refuse_malformed_id` catch-alls at `/api/datasets/{id}`, `/{id}/options`, `/{id}/{content_version}`, `/{id}/{content_version}/pin`, `/observations`, `/file`, `/definition`, for all of DELETE GET HEAD OPTIONS PATCH POST PUT | 49 (7 patterns x 7 methods) | Return a problem document when the id fails the id grammar, so the generic route never sees it                                                | `routes.csv`, A4 |
| `/openapi.json`, `/docs`, `/docs/oauth2-redirect`, `/redoc`, for GET and HEAD                                                                                                                                                            |                           8 | FastAPI docs. The gateway forwards a filtered `/openapi.json` (drops Skills and most of Presentation). `/docs` and `/redoc` are not forwarded | A12              |
| `POST /internal/datasets/operations/{operation_id}/run`                                                                                                                                                                                  |                           1 | Worker route, separate ASGI app, Cloud Tasks with OIDC, no platform envelope                                                                  | A4, A5           |

Gateway-only routes (website, not in this service, A12): `/api/v1/[[...path]]` (unknown paths return a 404 problem), `/api/v1/studio/*` (to the `ai` service), `/api/docs/playground`, `/api/download-pin`, `/api/share`, `/api/data-availability/*`, `/api/source-doc/*`, and the website's `/api/presentation/components/[id]` routes. A12 does not list a key-management route. API keys are rows in Better Auth's `apikey` table (`db/auth-schema.ts:102`, checked in `src/lib/proxy/keyVerifier.ts`). Key issuance routes were not inventoried.

Check: 7 + 33 + 21 + 21 + 4 + 1 = 87 rows, equal to the in-schema rows of `routes.csv`; 87 + 57 = 144 CSV rows.

## 4. Bounded contexts

Seven areas of responsibility, taken from packages, stores, upstream calls and the import graph (`imports.csv`, `import_graph_summary.json`). The code does not name them. They are a reading of the package layout.

| #   | Context                     | Packages                                                                                                                                                                 | Stores                                                                      | Upstream calls                                                           |
| --- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| 1   | Question resolution         | `search` (171k lines), `entity_resolution`                                                                                                                               | None, about 14 in-process caches, search catalogue artefact                 | Gemini, Jev, Data Commons graph and SDMX                                 |
| 2   | Dataset build and delivery  | `datasets_api` (core), `dataset_store`, `spec_registry`, `artifact_store`, `materialise`, worker and maintenance job                                                     | Postgres `datasets` (27 tables), GCS working and pinned, Cloud Tasks        | Data Commons SDMX, other origins                                         |
| 3   | Analysis and derived frames | `dfo_analysis_engine`, `datasets_api` analysis, recipe, derived, publish modules                                                                                         | Same Postgres and buckets (`frame_recipe`, `analysis_answer`)               | None                                                                     |
| 4   | Graph reference and skills  | `graph_api`, `skills_api`, `skills_index`                                                                                                                                | Graph release in GCS, loaded into memory, skills index in memory            | None at request time                                                     |
| 5   | Presentation and sharing    | `presentation_api`, `presentation_store`, `assembler`, `description`                                                                                                     | Postgres `presentation` (9 tables), reads Datasets DB through a second pool | Datasets in process                                                      |
| 6   | Reference-data build        | `graph_release`, `origin_catalogue`, `code_index`, `series_coverage`, `statvar_members`, `dc_graph`, `dc_sdmx`, `graph_generation`, `artifact_publication`, `unit_words` | Graph release, origin catalogue, search catalogue buckets                   | Data Commons mixer, UN System DC, BigQuery, Spanner, Cloud Run Admin API |
| 7   | Platform and composition    | `dfo_platform` (7,560 lines), `dfo_apis` (270 lines)                                                                                                                     | None                                                                        | None                                                                     |

Package line counts are in section 2. Context 3 shares a package with context 2: `datasets_api` contains both and the split above is by route group (A4).

### Context map

```
                     +--------------------+
   Search (1) -----> | Platform (7)       | <----- every context (fan-in 23)
     |  |  \         +--------------------+
     |  |   `--> Reference-data build (6)  <--- Datasets (2), Graph (4, release swap)
     |  |            ^   (code_index 328 imports from search, series_coverage 97, origin_catalogue 93)
     |  `--> materialise (in 2)  216 imports
     |
   Datasets (2) <==> Presentation (5)      strongly connected: datasets_api, presentation_api, presentation_store
     |                                      presentation_api -> datasets_api 56; presentation_store -> datasets_api 14
     `--> Analysis (3)   dfo_analysis_engine 49 imports
     `--> Search 11 top-level imports in 4 modules (datasets_api imports search)
   Graph (4): imports no other surface.  Skills (4): needs Search mounted first (shared index).
```

Dependencies by import count (`imports.csv`):

- `search`: `code_index` 328, `materialise` 216, `dfo_platform` 141, `series_coverage` 97, `origin_catalogue` 93.
- `datasets_api`: `materialise` 233, `dfo_platform` 177, `dataset_store` 88, `code_index` 76, `artifact_store` 50, `dfo_analysis_engine` 49, `spec_registry` 47, `search` 11.
- `presentation_api`: `datasets_api` 56, `assembler` 37, `dataset_store` 11, `presentation_store` 10. `presentation_store`: `dataset_store` 14, `datasets_api` 14.
- `skills_api`: `skills_index` 10, `dfo_platform` 20. `graph_api`: no other surface.
- `dfo_platform` imports `graph_generation` (`single_flight_cache.py:61`). There is a 12-package import cycle in `dfo-data-tools`. On `dev` since #727, #799 and #802 neither cycle exists: shared code moved down, Presentation imports Datasets one way, and `.importlinter` enforces the layers in CI.

Runtime coupling goes beyond imports (composition in `src/dfo_apis/app.py`, A1). Search's `RateTableCache` is passed to Datasets. Datasets' `DepsCell` and `RunningAnalyses` are passed to Presentation. Skills works only if Search is mounted first because both use `SharedSkillsIndex`.

## 5. Domain glossary

Alphabetical. Every row has one definition from the code, the surfaces that use it, and any second meaning. Sources: vocabulary sections of A2, A4, A6, A7, A8 section 12, A9, A10 section 4, A11 section 8, A12.

| Term               | Definition                                                                                                               | Surfaces                         | Other meanings                                                                                 |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------- | ---------------------------------------------------------------------------------------------- |
| API key            | Website credential checked against Better Auth `apikey` rows                                                             | Gateway                          | None in the service                                                                            |
| artefact           | A built file in a bucket (release, catalogue) or a stored data file (Parquet, CSV, XLSX)                                 | Datasets, Graph, Search          | Release artefacts and dataset files share the word                                             |
| assumption         | A choice Search made that the caller may change, with a code                                                             | Search                           | None                                                                                           |
| axis               | A dimension of a frame or spec (time, place, indicator, breakdown)                                                       | Search, Datasets, Presentation   | Flow-role axes in the spec-kit registry                                                        |
| basis              | How a value is measured (for example current or constant prices)                                                         | Search, Datasets                 | None                                                                                           |
| candidates         | Ranked entity options for an open role                                                                                   | Search                           | Part kind `candidates` in a resolve response                                                   |
| capability_version | Hash token of a surface's request and response shape                                                                     | All five                         | Third version axis next to `schema_version` and `content_version`                              |
| card               | One chart or table shown in a share slot                                                                                 | Presentation                     | Graph `card_reads` StatVar block, limit kind `card`; `ShareSlotCardResponse`                   |
| caller             | Name of the end user or agent behind a request (`x-dfo-caller`, `x-dfo-caller-principal`)                                | Datasets, Presentation           | Distinct from `principal`                                                                      |
| catalogue          | A list built offline: origin, search, components, code catalogues                                                        | Search, Presentation, build jobs | Four unrelated catalogues share the word. `catalog_version` and `catalogue_version` both exist |
| component          | A stored chart or table definition with revisions (`cmp_`)                                                               | Presentation                     | spec-kit "components catalogue" is the schema of intent kinds                                  |
| composition        | A stored set of components (`cps_`)                                                                                      | Presentation                     | None                                                                                           |
| content version    | `cv_` plus hash of the data and its identity, one stored build of a spec                                                 | Datasets, Presentation, SDK      | `ocv_` for derived frames                                                                      |
| coverage           | Years, places and indicators a frame has                                                                                 | Search, Datasets                 | `CoverageSnapshot` in Search                                                                   |
| dcid               | Data Commons node id                                                                                                     | Graph, Search                    | None                                                                                           |
| definition         | The request half of a spec: `schema_version`, `spec_id`, `identity`                                                      | Search, Datasets                 | `GET .../definition` returns the stored one                                                    |
| departure          | A difference between what was asked and what a spec delivers                                                             | Search                           | None                                                                                           |
| digest             | SHA-256 of a stored file, names the file in `files/{digest}`                                                             | Datasets                         | None                                                                                           |
| door               | Search: a kind of input (question, parts, entries). Platform: a route module contributing routes. Datasets: publish door | Search, Platform, Datasets       | UN "front door" in Graph                                                                       |
| entity             | A named place, organisation or indicator resolved by Search                                                              | Search                           | Graph node is a different object                                                               |
| envelope           | Wrapper object: error builder, `OperationEnvelope`, Graph node envelope, Presentation envelope                           | All                              | Four unrelated wrappers                                                                        |
| export             | A prepared pinned file with facts and licences (`exp_`)                                                                  | Datasets                         | Presentation data downloads are not exports                                                    |
| facet              | A filter value of an origin catalogue or StatVar table                                                                   | Search, Graph                    | None                                                                                           |
| folded             | Rows merged by a rule before output                                                                                      | Search, Datasets                 | None                                                                                           |
| frame              | A table of observations for a spec at a version                                                                          | Datasets, Presentation, SDK, ai  | Materialise `Frame` class, Presentation frame view; `frame_ref`, ai frame pair                 |
| gap                | A requested piece the data does not have                                                                                 | Search, Datasets                 | None                                                                                           |
| generation         | Cloud Run revision of the service, polled every 60 s                                                                     | Graph, platform                  | Frame generation in build code                                                                 |
| grant              | Right given to a principal (publish, pin, refresh, share_import, verify)                                                 | Datasets, Presentation           | Also "grant" in aid data                                                                       |
| head               | Newest known version of a spec (`subject_head`)                                                                          | Datasets                         | Git head, HTTP HEAD (refused by id-grammar routes)                                             |
| identity           | The canonical fields that decide a spec. `spec_id` is the SHA-256 of their RFC 8785 form                                 | Search, Datasets                 | `identity_version`                                                                             |
| intent             | A component's request: kind, frame, options                                                                              | Presentation                     | None                                                                                           |
| kind               | Graph: one of 16 node kinds. Presentation: intent or component kind                                                      | Graph, Presentation              | Limit kind, part kind                                                                          |
| ledger             | ai local record of mints                                                                                                 | ai                               | `ByteLedger` in Datasets (1,440 MiB budget)                                                    |
| member             | StatVar family member, Graph `members` relation, group member                                                            | Datasets, Graph                  | Three routes use it (`POST .../members`, `GET node/{dcid}/members`)                            |
| manifest           | JSON describing a version: files, links, facts                                                                           | Datasets, SDK                    | None                                                                                           |
| mint               | Datasets: create or reuse a version (`POST /api/datasets`)                                                               | Datasets, ai                     | Search hashes a `spec_id`, Presentation mints write tokens, ai "mint ledger", SDK `fetch`      |
| move facts         | Facts about a changed value between versions                                                                             | Datasets                         | None                                                                                           |
| node               | A Graph entity under the 16-kind envelope                                                                                | Graph                            | Analysis step node                                                                             |
| observation        | One value for an indicator and period                                                                                    | Datasets, Graph                  | `observations` route returns stored rows                                                       |
| operation          | Datasets: an async job (`op_`). Search: `operations[]` part. Analysis: an op-spec or verb.                               | Datasets, Search                 | `run_steps` op, registry operation mapping                                                     |
| options            | Datasets: output choices of a definition. Search: candidates for a role                                                  | Datasets, Search                 | Dotted query options on `GET /{id}`                                                            |
| origin             | Search: `PartOrigin`, flow role origin, TextOrigin. Graph: dfo, base or un_system                                        | Search, Graph                    | Four meanings, four spellings in Graph                                                         |
| part               | A piece of a resolve answer: definite, candidates, no data, operations                                                   | Search                           | Part of a question                                                                             |
| pin                | Move a file to the permanent tier (`pin`), irreversible                                                                  | Datasets, Presentation           | `pin_budget` limit                                                                             |
| principal          | A shared-secret identity sent as `x-dfo-principal` with grants                                                           | Datasets, Presentation           | Caller is separate, other auth words below                                                     |
| provenance         | Source of a dataset in Graph (`Provenance` node)                                                                         | Graph                            | `source`, `dataset` overlap                                                                    |
| publish            | Datasets: upload client rows under client ids. Presentation: make a share                                                | Datasets, Presentation           | `frames/publish` vs `POST shares`                                                              |
| reach              | How broadly a skill applies                                                                                              | Skills                           | None                                                                                           |
| reading            | Search: a parse of a question. Datasets: a stored read. Graph: card reads                                                | Search, Datasets, Graph          | Several                                                                                        |
| recipe             | Datasets: stored steps that produced a derived frame                                                                     | Datasets                         | Search currency recipe                                                                         |
| ref                | Graph reference to a node by id or by text                                                                               | Graph                            | `frame_ref`                                                                                    |
| refusal            | A 4xx problem the system declines to serve                                                                               | All                              | Spec-kit registry (173 active refusals)                                                        |
| release            | Graph: the built data snapshot. Presentation: components catalogue release.                                              | Graph, Presentation              | Deploy release, Datasets release                                                               |
| rendering          | A frame shown with a name (`rendering_name`), a drawn card                                                               | Datasets, Presentation           | `renderings` route                                                                             |
| revision           | Numbered edit of a component or share                                                                                    | Presentation                     | `revision` in Cloud Run                                                                        |
| role               | A slot of a question a spec fills (open role, bound role)                                                                | Search                           | Principal role, flow-role axes                                                                 |
| roots              | Top-level code systems, groups, regions, sources                                                                         | Graph                            | Roots of an analysis tree                                                                      |
| scope              | Search: stated scope of a text. Datasets: a time or place selection                                                      | Search, Datasets                 | Many uses                                                                                      |
| share              | A published set of cards with an 8-char id, live or snapshot                                                             | Presentation, website            | Website `share` table is separate                                                              |
| shape              | Form of a frame (wide, long)                                                                                             | Datasets                         | Resolve response shape                                                                         |
| skill              | A markdown guide with `SKILL.md` and resources                                                                           | Skills, ai                       | None                                                                                           |
| slot               | Presentation: a position in a share. Search: a bound axis                                                                | Presentation, Search             | Two meanings                                                                                   |
| snapshot           | Datasets: a stored version. Share: frozen mode.                                                                          | Datasets, Presentation           | `CoverageSnapshot`, `POST shares/{id}/snapshot`                                                |
| source             | Data origin of an indicator                                                                                              | Graph, Datasets                  | Five wire objects                                                                              |
| spec               | `{spec_id, definition, resolved}`, the unit Search returns and Datasets builds                                           | Search, Datasets, all            | None                                                                                           |
| spec_id            | `spec_` plus 32 hex of SHA-256 over the canonical identity                                                               | Search, Datasets, Presentation   | None                                                                                           |
| StatVar            | A statistical variable (indicator) node                                                                                  | Graph, Search, Datasets          | None                                                                                           |
| status             | Many unrelated state fields (operation, version, check)                                                                  | All                              | Several                                                                                        |
| step               | One analysis or `run_steps` action                                                                                       | Datasets, ai                     | Share creation step                                                                            |
| subject            | Thing a spec is about, key of the head                                                                                   | Datasets                         | `subject_head`                                                                                 |
| surface            | One of five mounted API groups                                                                                           | Platform                         | None                                                                                           |
| tier               | Working (30 days) or pinned (permanent) file storage                                                                     | Datasets                         | Website `x-dfo-limit-tier`                                                                     |
| trace id           | `x-dfo-trace-id` echoed per request                                                                                      | Platform                         | Cloud Trace id in logs is separate                                                             |
| verb               | One of 9 analysis operations                                                                                             | Datasets                         | HTTP verb                                                                                      |
| warning            | A non-fatal code on a response (89 active)                                                                               | Search, Datasets                 | None                                                                                           |
| write token        | Per-resource secret returned once (`cmw_`, `cpw_`, `shw_`)                                                               | Presentation                     | None                                                                                           |

Term used in code but missing from the vocabulary tables: `format_version`, `identity_version`, `schema_version` (integer 1), `catalog_version`. A9 lists about 14 version-like names.

## 6. Key flows today

### 6.1 Resolve a question

1. A client sends `POST /api/v1/search/resolve` with a question, parts or entries (website or SDK). Hop: gateway rewrite (A12 4.1).
2. The gateway checks the API key and applies a rate limit in website Postgres, adds an ID token, and forwards to the service.
3. The service takes `Accept: text/event-stream` for SSE or JSON otherwise. One generator serves both (A2 2.5).
4. Search parses the question with Gemini, falling back to Jev for some parts. Hop: upstream.
5. It resolves entities against the graph and indicator coverage, from in-process caches and the release.
6. It applies the origin catalogue and code index to find indicators and places.
7. It builds every part (definite, candidates, no data, operations). `spec_id` is the hash of canonical identity.
8. SSE emits up to 14 event kinds and `: ping` every 10 s. Soft deadline 45 s, hard 47 s.
9. The JSON form returns one `Resolution` (11 `$ref` hops deep).
10. For an open role the client calls `POST /api/search/options`. Text scope goes to `stated-scope` (ai only).
11. The client takes a `spec` and goes to flow 6.2.

### 6.2 Get data for a definition

1. `POST /api/datasets` (mint) with the definition. Hop: gateway, service (A4 4.1).
2. The service computes `spec_id`, registers it in `spec_registry`, and looks for a stored version.
3. If a current version exists: 200 with the manifest.
4. Otherwise it tries a sync build within the sync budget. The materialise code fetches upstream observations.
5. A fast build stores the file in the working bucket (`artifact_inventory`, `version_record`) and returns 200.
6. A slow build creates an `operation` row and a Cloud Task, and returns 202 with `operation`. Hop: Cloud Tasks to worker.
7. The worker route `POST /internal/datasets/operations/{id}/run` builds and stores. Concurrency 1 (A5 2.3).
8. The client polls `GET /api/datasets/operations/{id}` (it may redispatch a lost task). A failed operation answers 500.
9. A done operation returns the manifest with `content_version` and file links.
10. The client calls `GET .../files/{digest}`. The service answers 302 to a 5-minute signed URL. The client fetches the bytes from GCS.
11. Optional: `POST .../pin` moves the file to the pinned tier. `POST /exports` prepares a licensed file.
12. `GET /api/datasets/{id}` gives the newest version and may rebuild. Head checks may enqueue tasks.

### 6.3 An agent's `get_data` call

1. The model calls the MCP tool `get_data` on the `ai` service. Budget: 45 s outside call cap, 25 s before mint, 32 s mint, 10 s after (A11 4, 9).
2. If a breakdown is requested, `GET /api/datasets/capabilities`.
3. `POST /api/graph/resolve` for StatVar refs.
4. `POST /api/datasets` (mint); `ai` keeps a local definition store, frame store and mint ledger. Mint median 0.65 s, p95 4.4 s.
5. On 202, poll `GET /api/datasets/operations/{id}`.
6. `GET /api/datasets/{id}/{cv}` for the manifest and file link.
7. GET the Parquet artefact from the signed URL, then the series-statistics artefact.
8. `GET .../description` for the description document.
9. `POST /api/graph/nodes` to name nodes in the summary.
10. The tool returns a summary (coverage, source, first, latest, low, high, change). Rows stay on the server and later `run_steps` calls the analysis engine in `ai` or `POST /api/datasets/analysis`.
11. All calls go to `/api/...` directly with the Cloud Run ID token (`common/apis/auth.py`), not `/api/v1`.

### 6.4 Create and share a chart

1. The client has a frame (`spec_id`, `content_version`) from flow 6.2.
2. `GET /api/presentation/frames/{spec_id}/{cv}` for dimensions and values (ai, gateway does not forward it).
3. `POST /api/v1/presentation/components` with an intent. Gateway forwards. The service stores `component` and `component_revision` and returns a `cmw_` write token once.
4. The `ai` chart tool does the same, then `PATCH /components/{id}` with the write token for edits.
5. For a live share the website calls `register` once per part, then `POST /api/presentation/shares`. The service returns a short `share_id` and `shw_` token.
6. A snapshot share mints, pins and stores the data first (website `POST /api/share`, A12 4.3, 4.4); `POST shares/{id}/snapshot` converts a live one.
7. Readers call `GET shares/{id}` and `GET shares/{id}/slots/{slot}`. The slot read draws the card on the served frame, records it in `served_frame`, and may start a dataset rebuild.
8. `GET .../slots/{slot}/data` returns rows. `GET .../history` pages the frames a slot served.
9. `PUT` replaces the cards. `DELETE` takes the share down. Both need the write token.

## 7. Cross-cutting behaviour as built

| Concern             | Where implemented                                                                                                                                                                                                                               | Variants                                                                                                                                                                                                                   |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Errors              | `dfo_platform` RFC 9457 `ProblemDetails`, code catalogues per surface, status bound per endpoint (`registry_endpoints`)                                                                                                                         | 1 body, 6 catalogues, 140 codes. `retry_mode` only in Presentation. A failed Datasets operation returns 500. Gateway adds `invalid_api_key` 401, `rate_limited` 429, `transient_unavailable` 502                           |
| Versioning          | URL alias `/api/v1` (website rewrite), `schema_version` integer 1, `capability_version` hash (5 near-identical `version.py` modules)                                                                                                            | 3 axes plus about 14 version-like names. No policy, no deprecation headers (A9, A13)                                                                                                                                       |
| Pagination          | `limit` on 6 operations, cursor on 4                                                                                                                                                                                                            | `next_cursor` vs `next`; 2 cursor semantics; `schema/check` resumes by `rows_checked`, batch caps 25, 50, 64, 2000                                                                                                         |
| Caching and ETags   | Per-route in every surface, gateway CDN rules (`PINNED_CACHE`, `Cache-Tag`)                                                                                                                                                                     | 4 Cache-Control strings; 3 ETag recipes (16 hex strong, 32 hex strong in Datasets, weak `W/"sha"` in Graph); 3 `If-None-Match` matchers, Search response cache L1, L2 and part memo                                        |
| Async work          | Datasets `operation` table, Cloud Tasks, worker                                                                                                                                                                                                 | 3 pending protocols (mint 202, refresh 200 `pending`, analysis 202 with `operations[]`); 6 job kinds in one table, no cancel, no `Idempotency-Key`; 3 retry-after names (`Retry-After`, `retry_after_ms`, `retry_after_s`) |
| Auth and identity   | Principals (`x-dfo-principal`), per-resource write tokens, caller vouching (`x-dfo-caller`, `x-dfo-caller-principal`), `skip_cache` vouched `user:` caller, worker OIDC                                                                         | 5 in the service, Cloud Run IAM, gateway API keys (Better Auth). No `securitySchemes` in OpenAPI                                                                                                                           |
| Rate limiting       | Gateway fixed window in Postgres (api 120/min, datasets 300/min, anon 20/min), in-service daily limits (share 250, card 500, pin 100 per day, `pin_budget` 2,500, `open_pin_budget` 2,000); `caller_over_share` 429, Cloudflare edge in `infra` | 3 layers, the service does not send rate headers                                                                                                                                                                           |
| Discovery routes    | `healthz` on 5 surfaces (constant liveness); `capabilities` on 4 of 5; `json-schema` on 3 of 5; `/codes/{code}`, Presentation `/release`, Search `/catalogue`, Skills list                                                                      | 3 `capabilities` shapes, health is liveness only                                                                                                                                                                           |
| Streaming           | Search SSE                                                                                                                                                                                                                                      | 1 route, 14 event kinds, `: ping` every 10 s                                                                                                                                                                               |
| Content negotiation | `Accept` for SSE (Search only), Parquet by path (Graph `variables/table`); `format=` query on Datasets and Presentation, gzip                                                                                                                   | 4 mechanisms, gzip via 3 code paths                                                                                                                                                                                        |
| Tracing             | `x-dfo-trace-id` (absent on public cacheable responses), Cloud Trace id in logs, `Server-Timing`, Langfuse (Search), `x-dfo-commit`                                                                                                             | 4 ids or headers, separate trace ids                                                                                                                                                                                       |
| Deadlines           | Sync build budget, async ceiling, Search 45/47 s, ai 45 s cap, Cloud Run timeout                                                                                                                                                                | 5 mechanisms                                                                                                                                                                                                               |
| CORS                | One list in platform; `PUT`, `PATCH`, `DELETE` not in default methods                                                                                                                                                                           | 1                                                                                                                                                                                                                          |
| Request size        | Limit only on the Datasets publish door                                                                                                                                                                                                         | 1                                                                                                                                                                                                                          |

Sources: A2, A4, A6, A7, A8, A9, A11, A12, A13.

## 8. Stores and artefacts

### Datasets database (`datasets` in Postgres)

27 live tables plus migration bookkeeping, and 64 migration files numbered 0001 to 0065 (0005 absent) (A5).

| Group              | Tables                                                                                                                                                                                                                                |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Identity           | `spec_registry`, `spec_definition`, `identity_quarantine`, `spec_alias`                                                                                                                                                               |
| Artefacts          | `artifact_inventory`, `artifact_location`, `artifact_reference`, `copy_claim`                                                                                                                                                         |
| Versions           | `version_record`, `version_artifact`, `version_artifact_head`, `version_revocation`, `subject_head`, `materialisation`, `description_record`, `version_stat_vars`, `version_sum_refusal`, `move_facts`, `file_read`, `rendering_name` |
| Jobs               | `operation`                                                                                                                                                                                                                           |
| Analysis           | `frame_recipe`, `frame_recipe_preimage`, `frame_run_warning`, `analysis_answer`                                                                                                                                                       |
| Exports and limits | `export`, `caller_allowance`                                                                                                                                                                                                          |
| Bookkeeping        | `dataset_store_schema_migrations`                                                                                                                                                                                                     |

### Presentation database (`presentation` in Postgres)

21 migrations, pool of 2. Tables: `component`, `component_revision`, `composition`, `composition_revision`, `share`, `share_revision`, `share_slot`, `served_frame`, `share_slot_check`. Presentation also reads the Datasets database through a second pool and writes `datasets.artifact_reference` (A7).

### Website database (A12 section 7)

`user`, `session`, `account`, `verification`, `apikey`, `conversation`, `studio_session_owner`, `share`, `share_ref`, `share_token`, `share_cleanup`, `library_*`, `limit_counter`, `day_salt`, `event`, `roadmap_vote`, `feedback`, `webmail_domain`.

### Buckets and published artefacts

| Artefact                            | Layout                                                                                                  | Built by                            | Loaded and refreshed                                                                           |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------- | ----------------------------------- | ---------------------------------------------------------------------------------------------- |
| Artefact working and pinned buckets | Content-addressed by SHA-256, working has a 30-day lifecycle, pinned is permanent; 5-minute signed URLs | Datasets request path and worker    | On demand, renewal on read of an expired file                                                  |
| Graph release                       | `format-<N>/` with `parts/`, `manifests/`, `current.json` committed last                                | `JOB_GRAPH_RELEASE` every 2 min     | `ReleaseService` rechecks on request at most every 60 s, swaps in a thread, refreezes the heap |
| Origin catalogue                    | `versions/<build_id>/`, `current.json`, `lease.json`                                                    | `JOB_ORIGIN_CATALOGUE` every 15 min | Recheck every 300 s                                                                            |
| Search catalogue                    | `current.json`, `refused.json`, `lease.json`, built per image commit                                    | `JOB_SEARCH_CATALOGUE`              | Recheck loop in `search/catalogue/service.py`                                                  |
| Skills index                        | In memory                                                                                               | Built after serve starts            | Rebuilt on graph release swap                                                                  |
| Conversion catalogue                | In memory                                                                                               | From the release                    | Swapped with the release                                                                       |
| Resolvekit entity pack              | Release plus geo packs baked into the image (`RESOLVEKIT_CACHE_DIR`)                                    | Image build and release             | With the release                                                                               |
| Graph generation                    | Cloud Run revision id                                                                                   | Cloud Run Admin API                 | Polled every 60 s                                                                              |

There are six refresh mechanisms in total (A8). Three of the recheck state machines are copied: `graph_release/service.py:650-672`, `origin_catalogue/service.py:150-185`, `search/catalogue/service.py:98-125`.

In-process caches: Search about 14 mechanisms. Graph about 14 caches and more than 10 executors. Datasets 4 executors plus `ByteLedger` (A2, A5, A6).

## 9. Contract sources

| Source                           | Where                                                                                                                                               | Notes                                                                                                                                                                                                                                                                                                                       |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pydantic models and FastAPI      | `src/search/models` (10,413 lines), `datasets_api`, `graph_api`, `presentation_api`, `skills_api`                                                   | Origin of every wire shape                                                                                                                                                                                                                                                                                                  |
| Generated OpenAPI                | `create_app`, served at `/openapi.json`, about 911 KB compact                                                                                       | 87 operations, 526 schemas                                                                                                                                                                                                                                                                                                  |
| Per-surface `json-schema` routes | Search, Datasets, Graph                                                                                                                             | 3 of 5 surfaces                                                                                                                                                                                                                                                                                                             |
| `capability_version` tokens      | 5 `version.py` modules                                                                                                                              | Hash of shape                                                                                                                                                                                                                                                                                                               |
| spec-kit                         | Separate repo, pinned by git rev, no tags, about 10 pins in this repo, 6 `pyproject.toml` pins in `ai`                                              | Registries: codes 278, units, limit-names 7, warning-reasons 16, flow-role-axes. Identity core, frame grammar, components catalogue, descriptions. `client-contract`: served OpenAPI snapshot (78 paths, 515 schemas at `878b296`), strict-fields, `actions.json` (12 actions), scenarios (141 plus 21 Parquet), rules (20) |
| Conformance prose                | `docs/conformance-{search,datasets,presentation}-api-v1.md`                                                                                         | 250 + 198 + 40 = 488 clauses, every one naming a test (A16). None for Graph or Skills                                                                                                                                                                                                                                       |
| Documentation                    | `docs/reference.md` (52 of 87 operations in tables), guides, Datasets README (276 KB)                                                               | `docs/guide/conventions.md` and `docs/reference.md:7` describe `/api/v1` as served by the service                                                                                                                                                                                                                           |
| SDK                              | Python `_generated/wire.py` (4,675 lines of TypedDicts), TypeScript `openapi.ts` (19,653 lines), both generated from `contract/served/openapi.json` | Hand-written public classes (`_core/types.py` 998 lines, `dataset.py` 2,908), tolerant parser, rules generated from JSON, replay tests                                                                                                                                                                                      |
| Website                          | Vendored SDK tarball `vendor/developmentfinance-client-0.10.0.tgz` (SDK `9824f604`, spec-kit `33e1a1d9`)                                            | Hand-written SSE types, Graph types (`graphExplorer/wire.ts`), copied `proxy-codes.json`, hand-copied public-paths list in `headers.ts`, `searchClient.ts` bodies typed `any`                                                                                                                                               |
| `ai` repo                        | Hand-written mirror models (`upstream/operations.py:60-100`)                                                                                        | Imports `dfo-analysis-engine` and spec-kit in process                                                                                                                                                                                                                                                                       |

### How a change travels (A13 5.3)

1. A change to a Pydantic model in `apis` makes the contract test fail.
2. The author runs spec-kit capture and record, and opens a spec-kit PR.
3. The merge SHA is the release. `apis` moves all its pins to it.
4. The SDK syncs `contract/SOURCE`, regenerates Python and TypeScript types, and hand-codes the public layer.
5. `ai` re-pins. The website re-vendors the SDK tarball.

This takes 3 to 4 PRs across 3 repos. At the time of writing the SDK pins spec-kit `33e1a1d` and `apis` pins `d8ffbc5`.
