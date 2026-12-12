# A4: The Datasets API as a client sees it

Scope: `src/datasets_api` wire surface (doors, wire models, codes, headers, principals), the five Datasets docs, the Datasets section of `docs/reference.md`, and the analysis door. Read-only. Nothing was executed (no `fastapi` importable, so no live OpenAPI generation). The route list below comes from static reading of every `@router.*` / `add_api_route` call and is cross-checked against the OpenAPI snapshot that spec-kit pins, `.venv/lib/python3.12/site-packages/dfo_client_contract/served/openapi.json` (captured from `dfo_apis.app.create_app()` at commit 878b296; it lists exactly the same 33 Datasets operations).

"Read" means I read the code or docstring. "Inferred" is marked as such.

## 1. Purpose

The Datasets API turns a canonical dataset definition (`spec_id` plus identity document, normally produced by Search) into stored, versioned, downloadable files (CSV, XLSX, Parquet, Frictionless bundle). It also: registers definitions; serves stored versions, observations and descriptions; promotes files to a permanent tier (pin, export); runs an analysis recipe engine that stores derived frames (`ops_`/`ocv_`); and takes frames published by first-party services.

It is mounted at `/api/datasets` (`app.py:~284`, `prefix="/api/datasets"`). The public address is `/api/v1/datasets`: the website rewrites it (`website/next.config.ts:95-96`) and proxies every datasets path 1:1 (`website/src/app/api/v1/datasets/[...path]/route.ts`). The service itself carries no version prefix. All docs in `docs/guide` use `/api/v1`; `docs/reference.md` and the README use `/api/datasets`.

Size of the wire surface: 33 operations on 31 paths, 19 door builders (`app.py:127-146`), 79 problem codes owned by Datasets plus 19 shared platform codes it serves. `docs/reference.md:25-42` lists 11 routes.

## 2. Contract inventory

### 2.1 Routes actually registered (33)

Legend: Auth = what the route checks (see section 8). "Writes" = state change on a GET, or a hidden write on a POST. Cache = `Cache-Control` the code sets. All error bodies are RFC 9457 `ProblemDetails` (`application/problem+json`). Success bodies are JSON unless stated. Door = the code module in `doors/`.

| # | Method and path | Door (file:line) | In reference.md? | Request | Success response | Notable statuses and codes | Auth | Cache |
|---|---|---|---|---|---|---|---|---|
| 1 | GET `/api/datasets/healthz` | meta.py:460 | yes | none | 200 `{status, build, capability_version}` | none | open | `public, max-age=300` for schema and capabilities (headers.py:3); healthz is no-store (inferred from README:36-37) |
| 2 | GET `/api/datasets/json-schema` | meta.py:467 | yes | none | 200 JSON Schema document with immutable `$id`s | none | open | `public, max-age=300` (meta.py:465) |
| 3 | GET `/api/datasets/capabilities` | meta.py:493 | yes | none | 200 `Capabilities` (caps, formats, input kinds, budgets, facet policy identity, `analysis_execution_identity`) | none | open | frozen per code index and release read time (meta.py:495-497) |
| 4 | GET `/api/datasets/operations/{operation_id}` | meta.py:499 | yes | path `op_...` | 200 `OperationResource` (pending, running, done with manifest) | 404 `operation_not_found`; failed op is **500 `operation_failed`** with `cause.code`; 503 `service_unavailable` | open | no-store, `Retry-After` while pending/running (meta.py:~528) |
| 5 | POST `/api/datasets/register` | register.py:88 | yes | `{schema_version:1, definition}` | 200 `DefinitionResponse` (echo) | 400 `request_invalid`, 422 `spec_id_mismatch`, 500 `identity_collision`/`identity_quarantined`, 503 | open | `Server-Timing` only |
| 6 | POST `/api/datasets` (the "mint") | mint.py:216 | yes | `MintRequest {schema_version, input: spec_id or statvar_set, options}`; header `X-DFO-Mint-Admission: background` | 200 `Manifest`; **202** `OperationResource` with `Location` and `Retry-After` | 400, 404 `spec_not_found`, 409 `spec_not_exportable`, 422 (`over_ceiling`, `member_not_resolvable`, `facet_not_available`, `excel_limit`...), 503, 504 | open | no-store |
| 7 | GET `/api/datasets/heads?spec_id=...` | heads.py:217 | **no** | 1 to 64 `spec_id` query values and nothing else (heads.py:61) | 200 `DatasetHeads` (per spec: stored head `content_version` or null) | 400 `request_invalid` | open | `public, max-age=300`; refusals no-store (heads.py docstring) |
| 8 | GET `/api/datasets/{id}` | definition.py:1242 | yes | path `spec_` id; **dotted query options** `format, bundle, groupby.by/op/levels/codes, pivot.index/columns, columns, layout, without_party_totals, party_totals` (query_options.py:30-45); `If-None-Match` | 200 `Manifest`; 304; **202** `OperationResource` | 404 `spec_not_found`, 400 on unknown or repeated query key, 422 refusals as mint | open | `no-cache` + strong `ETag` + `x-dfo-freshness` + `x-dfo-content-version` (headers.py:44-56); 202 and errors no-store |
| 9 | GET `/api/datasets/{id}/options` | definition.py:1250 | **no** | path; any query key refused | 200 `OptionsEnvelope` | as 8 | open | not set by the door (inferred) |
| 10 | POST `/api/datasets/{id}/options` | definition.py:1261 | **no** | `{schema_version, definition}` | 200 `OptionsEnvelope` | `spec_id_mismatch` 422, `over_ceiling` | open | not set (inferred) |
| 11 | POST `/api/datasets/{id}/members` | definition.py:1274 | **no** | optional `{schema_version, definition}` | 200 `MembersEnvelope` | `member_not_resolvable`, `over_ceiling` (`candidate_window`), 504 `timeout` | open | not set (inferred) |
| 12 | GET `/api/datasets/{id}/versions?limit&cursor` | versions.py:499 | **no** | `limit` 1..500 default 100, `cursor` | 200 `DatasetVersionsPage` (`next_cursor`, `complete`, `enrichment_stamp`) | 404 `spec_not_found`, 400 `/cursor` | open | no-store (versions.py:531) |
| 13 | GET `/api/datasets/{id}/renderings/{content_version}` | versions.py:534 | **no** | path; the content_version is the **frame's** | 200 `RenderingNameModel` | 404 `snapshot_not_found`, 410 `artifact_expired`/`snapshot_revoked` | open | no-store |
| 14 | GET `/api/datasets/{id}/{content_version}` (snapshot) | snapshot.py:565 | yes | path | 200 `Manifest` (links, nothing signed) | 404 `spec_not_found`/`snapshot_not_found`, 410 `artifact_expired`/`snapshot_revoked`, 409/422 `identity_quarantined` | open | no-store |
| 15 | GET `/api/datasets/{id}/{content_version}/definition` | snapshot.py:613 | **no** | path | 200 `VersionDefinition` | as 14 minus `artifact_expired` | open | no-store |
| 16 | GET `/api/datasets/{id}/{content_version}/description` | description.py:476 | **no** | path; `id` may be `spec_`+`cv_` or `ops_`+`ocv_` | 200 description document (spec-kit schema) | `snapshot_not_found`, `snapshot_revoked` | open | `ETag` + `max-age=60, must-revalidate`; `no-store` when graph read degraded |
| 17 | GET `/api/datasets/{id}/{content_version}/description/values?property&limit&cursor` | description.py:508 | **no** | `property` required | 200 `DescriptionValuesPage` | 400 `/property`, `/cursor` | open | same as 16 |
| 18 | GET `/api/datasets/{id}/{content_version}/files/{digest}` | files.py:784 | partly (named in prose, not in table) | path | **302** to signed URL (5 min), header `x-dfo-artifact-tier` | 404 `artifact_not_found`, 410 `artifact_expired`/`snapshot_revoked`, 422 `excel_limit` | open | no-store (files.py:823,872) |
| 19 | GET `/api/datasets/{id}/{content_version}/file?format&bundle&layout` | files.py:829 | **no** (only in get-a-dataset.md prose) | closed 3-key query | 302 to signed URL; **renders if missing** | 400 on other keys, `artifact_expired`, `excel_limit` | open | no-store |
| 20 | GET `/api/datasets/{id}/{content_version}/observations` | observations.py:586 | **no** | path | 200 `SpecObservations` | 422 `observations_unavailable`, `over_ceiling`, 503 | open | no-store |
| 21 | POST `/api/datasets/{id}/{content_version}/pin` | pin.py:352 | yes | `{schema_version, artifact_digest:"sha256:..."}` | 200 `PinResponse {pinned:{id, content_version, artifact_digest, pinned_at}}` | 429 `allowance_exhausted`, 503 budget (with `Retry-After` to next UTC midnight), 410, 404 | **open to every caller**; the `pin` grant only changes whose budget is spent (pin.py:1-30) | none set (pin.py docstring: bypasses `no_store_headers`) |
| 22 | POST `/api/datasets/exports` | exports.py:208 (door) | yes | `{frame:{spec_id[,content_version]}, format=csv, bundle=false}` | 200 `ExportResponse {export_id exp_..., url_path, file_name, bytes, rows, columns, sha256, frame, citation, licences, pinned:true}` | 422 `licence_not_redistributable`, `provenance_unavailable`, `over_ceiling`; 429/503 as pin | open; spends pin budget | no-store |
| 23 | GET `/api/datasets/exports/{export_id}` | exports.py:330 | yes | path | 302 to signed URL (5 min); never renders | 404 `not_found`, 410 `snapshot_revoked`, `licence_not_redistributable` | open | no-store |
| 24 | POST `/api/datasets/frames/publish` | publish.py:1835 | **no** | `PublishFrameRequest {spec_id ops_, content_version ocv_, role_keys, rows<=250,000, input_content_versions, steps, recipe?}` | 200 `PublishFrameResponse {published:{..., created}, recipe?}` | 403 `publish_not_permitted`, 409 `publish_conflict`, 410, 422 `over_ceiling` | `publish` grant (first-party) | not set |
| 25 | PUT `/api/datasets/frames/{spec_id}/{content_version}/recipe` | recipe.py:182 | **no** | `PostedRecipe` | 200 `RecipeWriteResponse {created}` | 403, 404 `snapshot_not_found`, 409 `publish_conflict` | `publish` grant | not set |
| 26 | GET `/api/datasets/frames/{spec_id}/{content_version}/recipe` | recipe.py:211 | **no** | path | 200 `Recipe` | 403, 404 `recipe_not_found` | `publish` grant | not set |
| 27 | GET `/api/datasets/recipes/replays/{replay_key}` | recipe.py:229 | **no** | path | 200 `{spec_id, content_version}` | 403, 404 `recipe_not_found` | `publish` grant | not set |
| 28 | POST `/api/datasets/frames/refresh` | refresh.py:742 | **no** | `{spec_id, content_version}` | **200** `{status: current / moved / pending}`; pending carries `operation_id`, `retry_after_s` | 403 `refresh_not_permitted`, 422 `frame_not_refreshable`, `rendering_not_recorded`, 404 | `refresh` grant (`LIVE_REFRESH_PRINCIPAL`) | not set |
| 29 | POST `/api/datasets/analysis` | doors/analysis.py:1622 | **no** (not in reference.md, quickstart, concepts, get-a-dataset) | `AnalysisRequest {verify, tree, latest, include, rolling, anchor_roots}` | 200 `AnalysisReady` or `AnalysisVerified`; **202** `AnalysisPendingBody` with `Retry-After` | 422 for every engine refusal (39 codes), 429 `caller_over_share` (`Retry-After: 2`), 503 `recipe_not_migrated`, 422 `recipe_frozen`, 403 `verify_not_permitted` | open; `verify:true` needs the `verify` grant | no-store (inferred) |
| 30 | POST `/api/datasets/analysis/anchor` | doors/analysis.py:1631 | **no** | `AnchorRequest {roots, populations, latest}` | 200 `AnchorAnswer` (stores nothing) | engine refusals 422 | open | not set |
| 31 | GET `/api/datasets/derived/{id}/{content_version}` | derived.py:912 | **no** | path `ops_`/`ocv_` | 200 `DerivedManifest` | `snapshot_not_found`, `snapshot_revoked`, `artifact_expired`, 500 on a bad stored recipe | open | no-store |
| 32 | GET `/api/datasets/derived/{id}/{content_version}/files/{digest}` | derived.py:962 | **no** | path | 302 + `x-dfo-artifact-tier` | as 18 | open | **`public, max-age=<n>`** (derived.py:470-540), unlike 18 |
| 33 | GET `/api/datasets/derived/{id}/{content_version}/file?format&bundle&layout` | derived.py:971 | **no** | closed query | **200 with bytes** (`Content-Disposition`, gzip for CSV) | as 18 | open | no-store |

Not public: `POST /internal/datasets/operations/{operation_id}/run` (worker_app.py:642), a separate deployment, Cloud Tasks only, OIDC bearer token, no problem-details envelope (worker_app.py:1-9). Also registered but hidden from OpenAPI: seven catch-all routes that answer 404 for malformed ids on every HTTP method (routing.py:99-118). `/codes/{code}` is a platform route shared with the other surfaces.

Counts: 33 documented in the served OpenAPI; `reference.md` lists 11 (3 are meta, 8 are domain routes). 22 routes are absent from `reference.md`: heads, options x2, members, versions, renderings, definition, description x2, file, observations, publish, recipe x3, refresh, analysis, anchor, derived x3. Of those, only the options routes, versions and `file` appear in guide prose.

### 2.2 Pagination, cursors and limits

- Pages: `versions` (limit 1..500, default 100, `VERSIONS_PAGE_MAX` versions.py:113) and `description/values`. Both use an opaque `cursor`, `next_cursor`, `complete`; cursors are bound to the path id and refuse `request_invalid` at `/cursor` for a foreign one. Read.
- `heads` is a batch lookup, not a page (64 ids, heads.py:61).
- No list-of-datasets route exists. Discovery is Search's job.
- No DELETE, PATCH, or HEAD routes exist (read: nothing registered). Pinning is irreversible (pin.py docstring). Revocation is an operator SQL action (files.py docstring).

### 2.3 Headers on the wire

| Header | Where | Meaning |
|---|---|---|
| `x-dfo-commit` | every response (README:36) | build commit |
| `x-dfo-trace-id`, `Server-Timing` | every non-public-cacheable response | trace id; per-phase timings (conformance C152, C153) |
| `x-dfo-freshness` | GET `/{id}` 200/304 | `current`, `pending`, `stale` (headers.py:20) |
| `x-dfo-content-version` | GET `/{id}` 200/304 | content version (headers.py:25); the website reads it but "does not relay it" |
| `x-dfo-artifact-tier` | 302 on file links | `pinned` or `working` (headers.py:64) |
| `ETag`, `If-None-Match`, `Cache-Control` | GET `/{id}`, description | revalidation |
| `Location`, `Retry-After` | 202 and polls | poll URL; whole seconds rounded up (submit.py:~150) |
| `Retry-After: 1` | any 503 backpressure (`BACKPRESSURE_HEADERS`, problem.py:315) | |
| `X-DFO-Mint-Admission: background` | POST mint | caller class "background", never waits (mint.py:220) |
| `x-dfo-principal` (configurable name) | grant routes, pin, exports | shared secret naming a first-party caller (principals.py:1-10) |
| `x-dfo-caller`, `x-dfo-caller-principal`, `x-dfo-surface`, `X-DFO-Client`, `x-dfo-user-agent` | all routes | caller identity for limits and logs, vouched by a second secret (caller.py:1-60) |
| `Cache-Tag` | set by website, not this service | revocation purge |

## 3. Concepts and vocabulary

### 3.1 The resource model

```
Search (other surface)
   |  returns definition {schema_version, spec_id, identity}
   v
 spec (spec_<32hex>)  = canonical definition, content-addressed hash of identity
   |  registered (POST /register, or first mint)       [datasets.spec registry]
   |  may be aliased:  posted spec_id --binds--> served spec_id (canonical form under
   |                   the current code index)           [datasets.spec_alias]
   v
 head (per served spec_id)  = pointer to the "current" version + confirmed_at + dependency fingerprint
   |
   v
 version (cv_<32hex>) = stored materialisation of the spec: canonical frame + statistics + manifest
   |    |-- base_content_version -> parent version (groupby collapse / party-totals cut = "derived version" of a dataset)
   |    |-- artifacts[] (file links, one per rendering: format x bundle x layout x pivot x columns...)
   |    |       artifact_digest sha256:..., tier working(30 d) | pinned, retention.held_until
   |    |-- description record, observations preview, move_facts, warnings, trace
   |    '-- renderings table: "frame name" rows mapping {id, cv} frame -> dataset version + file
   |
 pin    = (artifact, principal/caller) reference row + copy to pinned tier   [no resource, no URL for the pin itself]
 export = exp_<32hex> = hash(spec_id, cv, format, bundle); a pinned file + facts + licences   [resource: /exports/{id}]
 operation = op_<64hex> = hash(subject, sorted member dcids, origin catalogue build, rendering key)   [resource: /operations/{id}]

Derived (analysis) side:
 recipe tree --POST /analysis--> frame (ops_<32hex> op-spec id, ocv_<32hex> content version)
   recipe (stored, schema_version 2, normal_form_hash, replay_key)   [/frames/{ops}/{ocv}/recipe, /recipes/replays/{key}]
   derived manifest, files                                         [/derived/{ops}/{ocv}...]
   published by a client instead: POST /frames/publish
```

Real resources with stable URLs: spec (`/{id}`, as the "latest" view), version (`/{id}/{cv}`), version file links (`/{id}/{cv}/files/{digest}`), version sub-documents (`definition`, `description`, `observations`), operation, export, derived frame, recipe, replay key.

Implied or hidden (no URL, or URL means something else): head (only visible as `GET /{id}` semantics, `x-dfo-freshness`, and `GET /heads`); alias binding (`spec_alias`, only visible as "links name the id the request named", snapshot.py docstring); pin (no `GET` of a pin; only the effect via `retention.pinned` and tier header); rendering (a parameter set, not a resource; identified by `artifact.rendering` objects and digests; `/renderings/{cv}` is a lookup by *frame* version); tier (an attribute); "frame" (appears as `frames/` in URLs, as `frame` in exports and as `{ops_,ocv_}` pairs, but the dataset version's frame is `cv_` under `spec_` with no `/frames/` URL).

### 3.2 Definitions (from code)

| Term | Definition | Where |
|---|---|---|
| dataset | In URLs, the thing at `/api/datasets/{id}` is a spec. There is no separate dataset id. A "dataset" in the prose is a spec materialised over time. | README:12; concepts.md |
| spec / `spec_id` | `spec_` plus 32 hex, hash of the canonical identity document. Case-sensitive. | routing.py:21-22; mint_models.py:647 |
| subject id | The id a version, head, operation or reference is keyed on: the **served** `spec_id`. May differ from the posted id. Documented only in docstrings. | subject_ids.py:1-9; spec_id.py:498-532 |
| served id vs posted id | Canonical form depends on the code index; a posted id is bound (`spec_alias`) to the served id it resolved to; a mint with `scope` yields a different, unbound served id and links name it. | spec_id.py:524-532 |
| content version / `cv_` | Identifier of one stored materialisation (hash of resolved content). Pair `(spec_id, cv)` is the snapshot address. | manifest_models.py:1367 |
| snapshot | `GET /{id}/{cv}`: the stored manifest, no graph call. Same shape as the mint response. | snapshot.py:1-30 |
| manifest | `Manifest`: definition, content_version, coverage, citation, trace, warnings, diagnostics, artifacts, series_count, output_options, retention. The mint, GET, snapshot and done-poll all return it. | manifest_models.py:1339 |
| artifact / artefact | A stored file of a version with `artifact_digest`, `rendering`, `tier`, `url`, `bytes`, `media_type`. Docs spell it "artefact", the wire says `artifacts`. | manifest_models.py:841-873 |
| rendering | The option set that picks a file: format, bundle, layout, groupby, pivot, columns, without_party_totals, plus a "rendition" token. Part of the link key. | README:94; render.py |
| frame | The stored canonical table (frame1 / Parquet) a version renders from. Also the name of a derived (`ops_`) object and of an `ExportFrame {spec_id, content_version}`. | doors/exports.py; publish.py |
| export | Content-addressed pinned file plus facts and licences: `exp_` id. | exports.py:274 |
| operation | Async job row, `op_` plus 64 hex. Used for over-budget mints and GETs, and internally for head checks, move-facts refills, render-ahead, renewals. | submit.py; README:259-265 |
| recipe | The recorded computation behind a derived frame: tree, op-specs, `normal_form_hash`, `replay_key`, `schema_version` (1 legacy, 2 canonical). | recipe.py:1-40 |
| publish | `POST /frames/publish`: a first-party service uploads rows it computed and chose the `ops_`/`ocv_` ids for. | publish.py:1-20 |
| pin | Irreversible promotion of an artifact (and its serving frame) from the working to the pinned tier, with a reference naming the caller. | pin.py:1-60 |
| tier | `working` (30 days from `stored_at`, `WORKING_TIER_RETENTION`) or `pinned` (permanent). On the wire: `artifacts[].tier`, `x-dfo-artifact-tier`, `retention.pinned`. | capabilities.py:330; headers.py:64 |
| head | Per-subject pointer to the current version, with confirmation time and dependency fingerprint; recheck 900 s, max age 86,400 s, serve-stale ceiling 14 days. | config.py:526-544; current.py:1-70 |
| sync budget | 100,000 rows and 40 SDMX requests, estimated from the coverage index before any fetch. | config.py:311; datasets-sync-ceiling.md:19-40 |
| async ceiling | 2,000,000 rows and 800 requests; above either `over_ceiling` 422. | config.py:184,315 |
| move facts | Per-file facts about a frame (distinct cells, growth) that guard analysis; stored per file and lazily refilled by workers. Appear in the manifest as `move_facts`. | move_facts.py:1-30 |
| ledger | In-process byte-reservation admission by caller class (`studio`, `outside`, `background`). Internal, but `CallerClass` leaks via the `X-DFO-Mint-Admission` header and `caller_over_share`. | ledger.py:1-25, 109 |
| mint | Create-or-reuse a version for a spec and rendering: `POST /api/datasets`. The word is the endpoint's identity (`datasets.mint`), the code registry's key, and part of two header names. | mint.py:1-35 |
| door | One route-group module with its own classifier, executors, exemplars. Used in README headings, `door_not_implemented` (a Search code), `Server-Timing` phase labels, log lines. | app.py:127; README:14-30 |
| series / observation group | The conceptual unit of observations over time. Docs say `series`; code docs say observation group; wire says `series_count`, `series_coverage_stamp`, `series-statistics/1`. Synonyms. | concepts.md:31; manifest_models.py:1386 |

### 3.3 Identifier prefixes (all in the path)

`spec_` spec; `cv_` content version; `ops_` derived op-spec; `ocv_` derived content version; `op_` operation (64 hex, others 32); `exp_` export; `col_` collection (refused 404, README:72); `sha256:` artifact digest; `dcid:` graph node refs. Five of these are typed by a custom Starlette path convertor (routing.py:21-60) to keep static literals disjoint. README:72 says "Every route that takes `{id}` accepts `spec_` ids only". That is false for the description routes (`spec_` or `ops_`), derived routes (`ops_`) and recipe routes (`ops_`).

## 4. Life cycle of "get me this data as a file"

### 4.1 Sync case (Search already gave a definite spec)

| # | Request | Response | Notes |
|---|---|---|---|
| 0 | `POST /api/search/resolve` (other surface) | `spec.spec_id`, `spec.definition` | needed to get a definition |
| 1 | `POST /api/datasets` `{schema_version:1, input:{kind:"spec_id", spec_id, definition}, options:{format, bundle,...}}` | 200 `Manifest` | registers if unknown, materialises, stores, records version, advances head (mint.py:216-241, spec_id.py:535) |
| 2 | `GET manifest.artifacts[i].url` = `/api/datasets/{id}/{cv}/files/{digest}` | 302, `Location` signed URL, `x-dfo-artifact-tier` | link is stable; the signing happens at the click (files.py docstring) |
| 3 | `GET <signed URL>` (storage, not this API) | bytes | |

Two calls to Datasets plus one to storage, three plus one with Search. The client picks the artifact by matching `rendering` objects; "bundle" files also carry a rendition token that can change (get-a-dataset.md:112).

Alternatives:
- Other format of a stored version: `GET /{id}/{cv}/file?format=csv&bundle=false` returns 302 in one call and renders on the fly (files.py:829).
- Same via GET with options: `GET /{id}?format=...` returns the manifest (can rebuild).
- Permanent file: `POST /exports` (200, facts, `url_path`) then `GET /exports/{id}` (302) then storage. Two API calls plus storage. Spends pin budget.

### 4.2 Async case

| # | Request | Response |
|---|---|---|
| 1 | `POST /api/datasets` (or `GET /{id}`) over the sync budget, within the async ceiling | 202 `{operation:{operation_id, status, poll, retry_after_ms}}`, headers `Location`, `Retry-After` (mint.py:~165-176) |
| 2..N | `GET /api/datasets/operations/{id}` every `retry_after_ms` | 200 pending/running with `progress {rows_written, estimate_rows}` |
| N+1 | final poll | 200 `{operation:{status:"done"}, manifest}`, no `poll`, no `retry_after_ms` (meta.py:~385-410) |
| N+2 | `GET artifacts[i].url` | 302 |
| N+3 | storage | bytes |

API round trips: 1 + N + 1 where N >= 1. Poll interval is a quarter of the time since submission clamped to 1,500 to 8,000 ms (submit.py:~120-131). Operation deadline default 36,000 s (config.py:42). A failed operation is **HTTP 500** `operation_failed`, with the real code in `cause.code` and a `retryable` flag; the client must parse the problem body, not the status (meta.py:~100-150; get-a-dataset.md says `raise_for_status()` stops the script).

### 4.3 GETs that write or enqueue work

Every item is a GET a client, cache or crawler can issue. Read in code unless marked inferred.

| GET | What it can write | Evidence |
|---|---|---|
| `/api/datasets/{id}` | rebuild and record a new version; advance the head (compare-and-set); create or join an operation (202); queue a head-check operation and a Cloud Task when the head is stale; queue refills | definition.py:817-892, current.py docstring, reference.md:33 |
| `/api/datasets/{id}/options` | same rebuild-and-advance, no rendering. spec-kit's registry README calls this "the write-free preview door" (`spec-kit/schemas/registry/README.md:64`); the code says it advances the head (definition.py:1250-1259). **Docs and code differ.** | definition.py:1250-1259 |
| `/api/datasets/{id}/{cv}` (snapshot) | via `deliver_manifest`: offers move-facts refill operations and Cloud Task creates for each listed file; `with_retention` | move_facts_refill.py:451-481; snapshot.py docstring |
| `/api/datasets/{id}/{cv}/files/{digest}` | renews an expired working-tier file by server-side copy or re-renders from the frame; queues a renewal operation when within 7 days of expiry | files.py docstring; README:265 |
| `/api/datasets/{id}/{cv}/file` | renders and stores a missing file (the redirect names the new file) | files.py docstring |
| `/api/datasets/operations/{id}` | marks abandoned operations (`abandon`), fails unservable done rows, re-dispatches a lost Cloud Task (`claim_and_dispatch`), writes rendering names, offers refills | meta.py:~270-330, 410-440 |
| `/api/datasets/derived/{id}/{cv}/files/{digest}` and `/file` | renewal by copy or re-render from stored frame (derived.restore_frame_file) | derived.py docstring |
| `/api/datasets/{id}/{cv}/description` | reads only, but may degrade the response (labels "at_mint") on graph timeouts | description.py docstring |
| analysis roots read through POST (not GET) | `mark_root_read` writes `read_at` | README:259 |

GETs explicitly free of writes: `/heads` ("reads and writes nothing else", heads.py docstring), `/exports/{id}` ("never renders"), `/observations`, `/versions`, `/renderings`, `/definition`, description values (inferred read-only).

Also, POSTs that are reads: `POST /{id}/options` (but it registers and rebuilds, so not read-only), `POST /{id}/members` (read-only, writes nothing), `POST /analysis/anchor` (stores nothing), `POST /analysis` with `verify` (stores nothing). `POST /analysis` and `POST /exports` return 200 where a resource was created or looked up.

## 5. Async protocol

- Admission. `sync_estimate` prices a request from the coverage index before any network call (datasets-sync-ceiling.md:10-40). Within budget: inline. Over budget, within ceiling: operation recorded, Cloud Task created, 202. Over ceiling: 422 `over_ceiling` with `ceiling_kind` `rows`, `operation_rows`, `operation_requests`, `member_cardinality`, `candidate_window`, `bytes`.
- Operation resource (`schema.py:320-380`): `operation {operation_id op_, status pending|running|done|failed, poll, retry_after_ms, progress{rows_written, estimate_rows}}`, `manifest` once done, and `error` which is declared and **never populated** ("no code path fills it", schema.py:362-369). `poll` is absent on a done poll, so a client must keep the URL from the 202 (get-a-dataset.md prose says so).
- Idempotency. No `Idempotency-Key`. Instead identity: `op_` = hash(subject, sorted member dcids, origin catalogue build, rendering key) (schema.py:323-331). A repeat submission joins the running operation. A `done` row, a retryable `failed` row, or an expired lease is reset to `pending` as a new submission (datasets-sync-ceiling.md:~95-100). A new catalogue build changes the id. Sync builds "coalesce per API instance only" (schema.py:328).
- Retries. Cloud Tasks task name `{queue}/tasks/{operation_id}-{submission_count}`; create failure leaves `dispatched_at` null, and the next poll or joining submission retries after 30 s (`ENQUEUE_RECOVERY_SECONDS`). Worker lease and 1,800 s dispatch deadline (worker_app.py:1-30).
- `Retry-After`. 202 and polls: whole seconds from `retry_after_ms`. 503 backpressure: `1`. Pin budget 503: seconds to next UTC midnight. Analysis 202: `max(1, round(retry_after_s))` with 5 s for joins and 2 s for `caller_over_share`. Refresh: body `retry_after_s` 1.5, no header (inferred; refresh.py:720).
- Backlog. Maximum 20 live operations (`DATASETS_OPERATION_BACKLOG_MAX`, config.py:635). Full backlog re-reads the head and answers 200 from it if the head serves the request, else 503. Background mints keep one place free (submit.py docstring).
- Cancellation. None. `cancel` appears only as asyncio/executor cancellation (grep of `src/datasets_api`: door_executor, deps, maintenance, worker, task_create_pool, publish, mint). There is no `DELETE /operations/{id}` and no client-side abort.
- Expiry. Terminal operations stay pollable `operation_retention_days` = `WORKING_TIER_RETENTION.days` = 30 (capabilities.py:330); a daily job deletes older rows; an unknown id then answers `operation_not_found`. A done operation's manifest is bound by the artifact clock, so a poll after expiry fails (`fail_unservable_done`, retryable, 500 `internal_error`; datasets-sync-ceiling.md:~107-112).
- Three different "pending" protocols:
  1. Mint and GET `/{id}`: 202 + `operation` envelope + `retry_after_ms` + `Location`.
  2. Frame refresh: **200** `{status:"pending", operation_id, retry_after_s}`, no `Location`, no `poll` (refresh.py:233-236, 720).
  3. Analysis: 202 `{status:"pending", retry_after_s, operations:[op ids]}` (doors/analysis.py:486-491), may list zero operations.

## 6. Analysis feature

Exposed over HTTP: `POST /api/datasets/analysis` and `POST /api/datasets/analysis/anchor`, plus reads of its outputs under `/api/datasets/derived/...`, `/frames/{ops}/{ocv}/recipe`, `/recipes/replays/{key}`. Engine in `packages/dfo-analysis-engine` (10,673 lines); wire model and runner in `src/datasets_api/analysis.py` (5,797 lines) and `doors/analysis.py` (1,725 lines). Consumed by `ai/services/analysis-mcp/.../runner/client.py` and `data-mcp` (grep).

Request grammar (analysis.py:405-650): `AnalysisRequest {verify, tree, latest, include, rolling, anchor_roots}`. `tree` is a step node or a derived root. A step node is `{verb, arguments, inputs:{data, other?}}`; verbs are a closed set of nine: `aggregate, compare, growth, rank, share_of, join, filter, sum_of, quotient_of` (op_spec.py:108-119). `arguments` is a free `dict[str, JsonValue]` in "the caller's vocabulary", validated later into op-specs (analysis.py docstring:1-80). Roots are one of five node kinds discriminated by key shape, not by a `kind` field (analysis.py `_node_kind`): Spec `{spec_id}`, dataset version `{spec_id, content_version}`, derived `{ops_, ocv_}`, ref `{ref:{format_version, members}}`, plus step. `latest`: `false`, `true`, or `"stored"` (three-valued: pinned versions, rebuilt-newest, stored-head-no-rebuild). `include`: `manifest`, `summary`. `rolling: "tree"`. `anchor_roots`. Relative-period literal `{anchor:"latest", offset, rule:"half1"}`.

Response: 200 `AnalysisReady` (format 2 ref of the stored frame, frame `cv_`, output digest, `summary`, shape facts, `execution_identity`, `resolved_roots` when `latest:"stored"`) or 202 pending. `verify:true` returns `AnalysisVerified` and needs the `verify` grant.

Side effects: a successful run stores a frame, a recipe, a stored answer, version records (analysis door docstring). Identity of the output is computed server-side (`ops_`/`ocv_` from recipe plus `execution_identity`; capabilities publishes `analysis_execution_identity` so a client can predict ids, README:36-45).

Documentation: absent from `docs/reference.md` and `docs/guide/*` (grep found only a `VERIFY_PRINCIPAL` row). Documented in `src/datasets_api/README.md` ("Analysis verification", "Stored roots and lean answers") and the conformance matrix as "routes that postdate the V1 contract".

Codes: `codes_analysis.py` defines 39 engine refusal codes (every engine `RefusalCode` becomes a top-level wire code, all 422) plus `several_members` (422), `caller_over_share` (429), `recipe_not_migrated` (503), `recipe_frozen` (422). Refusal bodies add `retry_mode` and `fix` beside the code.

Duplication: two ways to create a derived frame. `POST /analysis` computes server-side from a recipe tree. `POST /frames/publish` accepts client-computed rows (up to 250,000) under client-chosen `ops_`/`ocv_` ids (publish.py:330). I found no non-test caller of `frames/publish` in the `ai` repo (only a generated type in `sdk`), so publish may be legacy (inferred, unverified).

## 7. Error design

Totals (counted from the catalogues):

| Catalogue file | Codes | Contents |
|---|---|---|
| `codes_core.py` | 6 | spec_id_mismatch, identity_collision, identity_quarantined, spec_not_found, operation_not_found, operation_failed |
| `codes_materialise.py` | 18 | excluded_by_registry, member_not_resolvable, definition_not_reproducible, spec_not_exportable, rollup_not_summable, pivot_*, column_*, excel_*, parquet_size_bound, default_facet_undefined, over_ceiling, collection_probe_ceiling, members_not_held (7 delegated to `materialise.*` catalogues, :80-86) |
| `codes_snapshot.py` | 5 | snapshot_not_found, artifact_expired, snapshot_revoked, observations_unavailable, artifact_not_found |
| `codes_publish.py` | 3 | publish_conflict, publish_not_permitted, recipe_not_found |
| `codes_refresh.py` | 2 | frame_not_refreshable, rendering_not_recorded |
| `codes_exports.py` | 2 | provenance_unavailable, licence_not_redistributable |
| `codes_analysis.py` | 43 | 39 engine refusals + 4 door codes |
| Datasets-owned | **79** | |
| platform shared, served here (`codes.py:35-57`) | 19 | request_invalid, unsupported_schema_version, upstream_error, service_unavailable, timeout, internal_error, facet_not_available, facet_binding_unsupported, invalid_role_ref, role_incompatible, role_signature_incompatible, recipe_not_declared, rate_coverage_gap, capability_unavailable, upstream_version_changed, refresh_not_permitted, verify_not_permitted, allowance_exhausted, not_found |

Platform catalogue has 22 entries (`dfo_platform/codes.py`; it also holds `code_not_found`, `method_not_allowed`, `resolution_ambiguous`). Search owns 22 (`search/engine/codes.py`) plus shared codes. Graph owns **1** (`node_not_held`, graph_api/codes.py:8) plus 7 shared.

The seven files are organised by door or feature, not by error family. The split makes a client's mental model hard: `spec_not_found` is in `core`, `snapshot_not_found` in `snapshot`, `recipe_not_found` in `publish`, `not_found` in platform, `operation_not_found` in `core`, `node_not_held` in Graph. Five "not found" codes with five 404/410 behaviours for what is, to a client, "that id does not resolve".

Wire shape: `ProblemDetails {type "/codes/{code}", title, status, detail, code, pointer, alternatives, truncated, issues, cause, constraint_id, ceiling_kind, count, cap, limit_name, retry_mode}` plus `retryable` in the registry. Status picks: 400 `request_invalid` (shape and query), 422 for semantic refusals, 404/410 for absence and expiry, 409 for `publish_conflict` and `spec_not_exportable`, 429 `allowance_exhausted`/`caller_over_share`, 500 `operation_failed` (even for deterministic client-caused refusals), 503 backpressure/budget/background decline, 504 `timeout`.

Consistency with Search and Graph (read): the envelope, registry endpoint, `/codes/{code}` and the exemplar check are shared (good). Divergences: Datasets codes carry door-specific constraint ids (`mint_background_declined`); Search has a `door_not_implemented` code; Datasets uses `capability_unavailable`; same pattern, different words. Datasets leaks engine codes; Search mints its own for the same concept (`unit_request_unsupported` vs Datasets `facet_binding_unsupported`, shared). A client of all three has to learn three families. `operation_not_found` text says "or it is done and this caller is not its authorized principal" (codes_core.py:31), but the poll has "no principal check" (datasets-sync-ceiling.md:106): the registry text is stale.

## 8. Auth

- No bearer, no OAuth in this service. The service ignores `Authorization`; the website proxy "passes Authorization upstream unread" and counts rate limits (README, conformance C11). Guide quickstart mentions `Authorization: Bearer <key>` or `X-API-Key`; those are website-level (quickstart.md:~37).
- Principal = the value of one request header (`DATASETS_PRINCIPAL_HEADER`, default `x-dfo-principal`) that equals a configured shared secret. `Principals.parse` constant-time compares to every secret; missing or repeated header names nobody (principals.py:116-170).
- Five grants, one secret per grant (env var): `publish` (`DATASETS_FIRST_PARTY_PRINCIPAL`; `ai` sends), `pin` (`DATASETS_PIN_FIRST_PARTY_PRINCIPAL`; website sends), `refresh` (`LIVE_REFRESH_PRINCIPAL`; website and `ai`), `share_import` (`PRESENTATION_SHARE_IMPORT_PRINCIPAL`, Presentation), `verify` (`VERIFY_PRINCIPAL`; replay probe). "First-party" means "a service in the DFO estate that holds the shared secret"; it appears in two env var names and in prose, and the word covers three different secrets.
- Routes that require a grant (checked before FastAPI validates body, `granted_route_class`, principals.py:195-215): `POST /frames/publish`, PUT/GET `/frames/.../recipe`, GET `/recipes/replays/...` (publish); `POST /frames/refresh` (refresh); `POST /analysis` only when `verify:true` (verify).
- Routes that read a principal but admit everyone: `POST /pin` and `POST /exports`. The `pin` grant means "spend the pin budget, not the open caller's allowance" (pin.py:1-30). **`docs/reference.md:34` says pin "Requires first-party principal authentication", which is false.** `docs/datasets-*` and README say "Any caller may pin".
- A second identity layer, `dfo_platform.caller`: `x-dfo-caller` is honoured only beside `x-dfo-caller-principal` matching `DFO_CALLER_PRINCIPAL`; otherwise the caller is a hash of the client IP via `X-Forwarded-For` hop position (`DFO_TRUSTED_PROXY_HOPS`). Used for pin and export limits, analysis per-caller share, delivery logs. Cloud Run ID-token claims are read unverified and "say nothing about authorisation" (caller.py:1-10).
- Every other route (including mint, analysis, observations, files) is open to the network behind the website proxy. Whether the proxy strips `x-dfo-principal` from client requests is outside this slice (not verified); the code says "nothing in front of this service sets or removes the header" (principals.py:5).

## 9. URL design observations

1. Verbs in paths: `/register`, `/frames/publish`, `/frames/refresh`, `/analysis/anchor`, `/{id}/{cv}/pin`. `POST /api/datasets` itself is "mint"; creation of a version by POSTing a spec to the collection of datasets (which has no GET).
2. Same concept under three prefixes: derived frames at `/derived/{ops}/{ocv}` (read), `/frames/{ops}/{ocv}/recipe` (recipe), and `/{id}/{cv}/description` (when `id` is `ops_`). Dataset versions live at `/{spec}/{cv}`. `frames/{spec_id}` uses a `spec_id` parameter name that must be `ops_` (publish door docs and `OpsSpecId`), while `{id}` elsewhere means `spec_`.
3. Parameter names: `{id}`, `{spec_id}`, `{content_version}`, `{digest}`, `{export_id}`, `{operation_id}`, `{replay_key}` (the README tables use `{op_id}`, meta.py uses `{operation_id}`). The served OpenAPI marks `id` in `GET /{id}` as a query parameter in my extraction; I did not verify the `in:` value.
4. Literal and capture collisions: `/{id}/{content_version}` captures `options`-like, `versions`, `members`, `renderings` as second segments; avoided by mount order (app.py docstring:30-37) and by the `spec_` prefix convertor, plus seven hidden fallback routes (routing.py:99-118) that answer 404 for malformed ids on all methods. Static first segments (`register`, `heads`, `exports`, `operations`, `healthz`, `json-schema`, `capabilities`, `analysis`, `frames`, `recipes`, `derived`) are protected because ids must start `spec_`. The reserved-literal list in routing.py:76-85 lacks `frames`, `recipes`, `derived`; inferred harmless since those paths have other fixed shapes.
5. Singular and plural: `/file` (selector, singular) and `/files/{digest}` (link, plural); `/exports` (plural) vs `/exports/{id}`; `/versions` plural; `/renderings/{cv}` plural but keyed by the frame's content version (versions.py:34-52), unlike `/{id}/{cv}`. `/recipe` singular under `/frames/.../` and `/recipes/replays` plural.
6. GET `/{id}` returns "the current version" and can build; `GET /{id}/{cv}` is the stored version. Two GETs of one resource family with different freshness semantics and different cache headers (`no-cache`+ETag vs `no-store`).
7. 200 for creation: register, mint (200 on create), publish (200, `created` flag), export (200), pin (200). No 201 anywhere; `created: true/false` used in bodies for publish and recipe.
8. `GET /{id}/{cv}/file` answers 302 after possibly rendering; `GET /derived/.../file` answers 200 with bytes. Same name, different protocol.
9. Option grammar in three shapes: JSON body `MintOptions` (mint), dotted query keys (GET `/{id}`), and a three-key subset (`file`, derived `file`), plus `ExportRequestBody {format, bundle}` with a different `bundle` default (exports.py:213 `False`; mint_models.py:574 `True`). Query keys such as `groupby.by` are parsed by hand (query_options.py) and do not appear in the OpenAPI parameters (served openapi.json lists only `id` for GET `/{id}`).
10. Request-body-for-read: `POST /{id}/options`, `POST /{id}/members`, `POST /analysis/anchor`; justified by definition size, but a reader cannot tell read from write from the verb.
11. `/api/datasets/heads?spec_id=a&spec_id=b` is a collection-by-query read, fine, but is named for an internal concept (head).
12. The same segment `{id}` accepts a posted id and resolves it to a different served id; links in the response may name either (snapshot.py, files.py docstrings).

## 10. Internal structure (wire path only)

- Composition: `datasets_surface()` (`app.py:178`) builds 19 door contributions in order (`datasets_doors`, `app.py:127-146`), merges classifiers (`app.py:103-118`), checks endpoint exemplars at startup (`app.py:~270`), flattens routers, appends the id-grammar fallback router, and exposes a `Surface(prefix="/api/datasets", codes=DATASETS_CODE_CATALOGUE, ...)` (`app.py:~345`).
- Mint flow: `mint.py:216 mint()` -> `_mint_response` (mint.py:132) -> `check_options_supported` -> `mint_spec_id`/`mint_statvar_set` on the work executor under `asyncio.wait_for(mint_timeout_seconds=120)` -> `OperationSubmitted` caught and rendered as 202, or `deliver_manifest` and 200 (mint.py:150-198).
- Definition GET flow: `definition.py:1242 get_definition` -> `_get_definition_impl` (817) -> `parse_query_options` -> read executor `serve_stored_head` -> if no servable head `serve_spec` on work executor -> `serve_current` (current.py) -> 200 + ETag or 304 (definition.py:880-892).
- Poll flow: `meta.py:499 get_operation` -> `_resolve_operation` -> `operation_store.get`, abandon check, `claim_and_dispatch`, then pending progress, or failed -> `OperationFailed` -> classifier -> 500; or done -> `_load_done_manifest` -> `read_snapshot_manifest` (meta.py:~260-420).
- Executors: read executor, work executor, analysis executors; full executor answers 503 + `Retry-After: 1`. Note that the register door writes the registry on the **read** executor (register.py:~85).
- Classification: each door owns an exception classifier; `combine_classifiers` merges (app.py:103).

## 11. Dependencies (for the wire)

Postgres via `dataset_store` and `spec_registry`; GCS (artifact store, signed URLs); Cloud Tasks (operations, head checks, refills, renewals; `task_client`, OIDC); SDMX endpoints (`dc_sdmx`); the graph (`materialise.graph`, release service, origin catalogue); `code_index`; `series_coverage`; `dfo_analysis_engine`; `dfo_platform` (Surface, problem, codes, caller). Config via `DatasetsBuildSettings.from_env()`; key limits: `DATASETS_SYNC_BUDGET_ROWS` 100,000, `DATASETS_SYNC_BUDGET_REQUESTS` 40, `DATASETS_ASYNC_MAX_ROWS` 2,000,000, `DATASETS_ASYNC_MAX_REQUESTS` 800, `DATASETS_OPERATION_BACKLOG_MAX` 20, `DATASETS_MINT_TIMEOUT_SECONDS` 120, `DATASETS_PIN_DAILY_MAX`, `DATASETS_PIN_OPEN_DAILY_MAX` 2,000/day, `DATASETS_PIN_DAILY_ALLOWANCE` 100/day. Per-grant secrets as above. Surface gated by `DFO_DATASETS_SURFACE`.

## 12. Patterns worth keeping

1. Content-addressed identities and idempotent writes: `spec_`, `cv_`, `exp_`, `op_` are hashes; repeat mint, export and operation submission are reads (mint_models, exports.py:274-284, schema.py:323). Makes retries safe without idempotency keys.
2. Stable download links that sign at click time: manifests carry no signed URL and no expiry, links never rot, signing is a 302 (files.py docstring, get-a-dataset.md:104).
3. RFC 9457 envelope with a code registry at `/codes/{code}`, JSON Pointers into the request, and startup `check_endpoint_exemplars` so every code has a mapped status per endpoint (app.py:~270; dfo_platform/problem.py).
4. Freshness protocol on `GET /{id}`: strong ETag over body+freshness, 304, `x-dfo-freshness`, serve-stale with background head check (headers.py:44-56, definition.py:30-43).
5. Retention made visible: `retention {pinned, held_until}` in the manifest, plus working/pinned tiers with a stated 30-day clock and renew-on-read.
6. `GET /heads`: cacheable batch check "what version would a stored read give", write-free (heads.py).
7. Closed schemas: `extra="forbid"` on request models, closed query namespace, `schema_version` exact 1, immutable JSON Schema `$id`s.
8. Typed 202 plus `Location`, `Retry-After`, adaptive poll interval from operation age.
9. Backpressure as a first-class, retryable, uniformly shaped 503 with `Retry-After: 1`.
10. `Server-Timing` per phase on every non-cacheable response; conformance matrix in `docs/conformance-datasets-api-v1.md` with clause ids.
11. Cursors bound to the resource they were issued for, with a `complete` flag.

## 13. Problems observed

Severity (H/M/L); Confidence: V = verified in code, I = inferred.

| # | Problem | Evidence | Category | Hurts | Sev | Conf |
|---|---|---|---|---|---|---|
| 1 | The reference table lists 11 routes; 33 are served. 22, including the whole analysis, publish, recipe, refresh, derived and observations surfaces, are not in `reference.md` or the guide. | reference.md:25-42; served openapi.json; app.py:127-146 | inconsistency | integrators, SDK authors | H | V |
| 2 | GETs mutate state: `GET /{id}`, `/{id}/options`, `/{cv}/file`, `/files/{digest}`, polls, snapshots (enqueue refills). Caches, crawlers and retries can trigger materialisation, Cloud Task creation and storage writes. | definition.py:817-892; files.py docstring; meta.py:~270-330; move_facts_refill.py:451-481 | complexity, operability | clients, CDN, cost | H | V |
| 3 | Docs and code differ on `/options` being write-free: spec-kit says "write-free preview door", code rebuilds, records the version and advances the head. | spec-kit/schemas/registry/README.md:64; definition.py:1250-1259 | inconsistency | client contract | M | V |
| 4 | reference.md says pin requires first-party principal; code admits every caller and spends an open allowance. | reference.md:34; pin.py:1-30 | inconsistency | integrators | M | V |
| 5 | A failed operation is HTTP 500 even for deterministic client-caused failures (e.g. `excel_limit`); the real code is in `cause.code`. `OperationResource.error` is declared in the schema and never populated. | meta.py:~100-150; schema.py:362-380 | inconsistency, dead code | clients, monitoring | H | V |
| 6 | Three incompatible pending protocols (operation envelope in ms, refresh 200 with `retry_after_s`, analysis 202 with seconds and op list). | schema.py:320-345; refresh.py:233,720; doors/analysis.py:486-491 | inconsistency | client authors | M | V |
| 7 | No cancellation, no `DELETE`, no idempotency key. An `op_` id depends on the origin catalogue build, so an identical request after a catalogue change is a new operation. `done` rows restart on resubmit. | schema.py:323-331; datasets-sync-ceiling.md:~95-100; grep cancel | evolvability | clients | M | V |
| 8 | Operations table is shared with internal work (head checks, refills, render-ahead, renewals) that use `op_` ids and the same table; only sweep rows are hidden from polls. 30-day operation retention is tied to artifact retention rather than stated independently. | README:259-265; meta.py:~280; capabilities.py:330 | coupling | operators, clients | M | I (partly V) |
| 9 | Posted id vs served id aliasing: the id a client sends may resolve to another; links name different ids depending on route and options; a scoped mint hands out links under an unbound id; canonical form changes with a code-index export. | spec_id.py:498-532; subject_ids.py; snapshot.py, files.py docstrings | complexity | every client that stores ids | H | V |
| 10 | Option grammars: body `MintOptions` vs dotted query keys vs 3-key file selector vs exports `{format,bundle}` (bundle default differs: exports false, mint true). Query keys are parsed manually and are not in OpenAPI parameters. `party_totals` and `without_party_totals` both accepted ("deprecated" alias). | query_options.py:30-45; exports.py:213; mint_models.py:574, 580-582; served openapi.json | inconsistency | client authors | M | V |
| 11 | Internal vocabulary on the wire and in docs: door, mint, ledger/caller class, tier, head, recipe, replay_key, move_facts, rendition, enrichment_stamp, frame1, `ops_`/`ocv_`, `x-dfo-artifact-tier`, `X-DFO-Mint-Admission`. README is organised by "doors". | README:12-30; headers.py; manifest_models.py:851 | naming | new users | M | V |
| 12 | Two ways to produce a derived frame (server analysis vs client publish with client-chosen ids). No non-test consumer of `publish` found in `ai`. Candidate dead code. | publish.py:1-60; grep in `ai` | duplication, dead code | maintainers | M | I |
| 13 | Analysis grammar is an untyped `arguments: dict` per verb, node kind inferred from key shape, three-valued `latest`, undocumented in the guide; open to every caller (compute-heavy, stores outputs) with only per-instance caller shares. | analysis.py:431-575 `_node_kind`; analysis.py `AnalysisRequest`; doors/analysis.py docstring | complexity, operability | integrators, cost | M | V |
| 14 | Error catalogue: 79 owned codes in 7 files organised by door; 39 engine codes surface verbatim as top-level wire codes; 5 not-found codes with 404 or 410; stale registry text for `operation_not_found`. Graph has 1 owned code, Search 22. | codes_*.py; codes_core.py:31; graph_api/codes.py:8; search/engine/codes.py | inconsistency | client authors | M | V |
| 15 | Mixed statuses for creation (always 200) and absence/expiry (404 vs 410 for related things); 500 for deterministic operation failure; 422 vs 400 boundary. | doors listed in 2.1 | inconsistency | client authors | L | V |
| 16 | URL design: verbs in paths, three prefixes for derived frames, `{id}` meaning different id kinds, `/renderings/{cv}` keyed by the frame's cv, singular and plural mixes, hand-rolled route convertors plus seven hidden fallback routes to keep literals disjoint, `/file` returning 302 vs 200 on the derived twin. | routing.py:21-118; app.py:30-37 | naming, complexity | REST reviewers | M | V |
| 17 | Auth: five shared-secret grants, header name configurable, "first-party" used for three different secrets; a second identity layer (`x-dfo-caller*`) for limits; no per-key auth in the service; pin and exports are "open" but budgeted by an unauthenticated caller key. | principals.py:1-45; caller.py:1-60; pin.py:1-30 | complexity | operators, integrators | M | V |
| 18 | Public base path `/api/v1` is a website rewrite; the repo's docs use `/api/v1` while the service and reference table use `/api/datasets`. | website next.config.ts:95-96; conventions.md:11; reference.md:25 | inconsistency | integrators | L | V |
| 19 | `app.py` docstring says the mint "handles four input kinds"; models and capabilities define two (`spec_id`, `statvar_set`). `statvar_set.statvars` is a list capped at exactly one. | app.py:25; mint_models.py:631-632; capabilities.py:35-37 | inconsistency | readers | L | V |
| 20 | Synonyms: `series` vs observation group, artefact vs artifact, dataset vs spec, `retry_after_ms` vs `retry_after_s`. | concepts.md:31; manifest_models.py:1386; refresh.py:235 | naming | users | L | V |
| 21 | Cache policy is per-door and inconsistent: derived file link `public, max-age=n`, dataset file link `no-store`; pin, publish, refresh, options, members and analysis set no explicit policy. | derived.py:470-540 vs files.py:823; pin.py docstring | inconsistency | CDN, clients | L | V/I |
| 22 | Register writes use the read executor ("registry writes run on the read executor"), naming misleading load control. | register.py:~85 | naming | maintainers | L | V |
| 23 | Doc size and legibility: Datasets README has 424 lines of up to 20 kB each; the Facets and GroupBy option paragraphs are several hundred words on one line (README:94-101). | README | evolvability | readers | L | V |

## 14. Not verified

- The OpenAPI document was not generated live (no importable `fastapi`). I used the pinned served snapshot (commit 878b296) and the source; the snapshot could lag the working tree. All 33 routes match source.
- Success status codes other than those I read in docstrings: for routes whose docstrings do not state `Cache-Control` (options, members, pin, publish, recipe, refresh, analysis) the header is "not set by the door" by reading, but a platform middleware may set one. Not checked.
- Whether the website proxy strips client-supplied `x-dfo-principal`/`x-dfo-caller*` headers (`website/src/lib/proxy/headers.ts:19-26` suggests yes).
- Whether operations created internally (head_check, render_ahead, renewal) are pollable by `op_` id; only `sweep_stamp` rows are hidden (meta.py:~280).
- The `in:` location of `id` in the served OpenAPI for `GET /{id}`.
- Pagination behaviour of `description/values` and `versions` was read from docstrings only.
- Runtime behaviour of any route; no tests or code run.
- Internals of `analysis.py` beyond the request grammar, the docstring, and the entry points.
- Whether `frames/publish` is still called by any production client (only test references and generated types found).
