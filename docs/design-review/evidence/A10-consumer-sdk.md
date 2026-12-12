# A10: the SDK as a consumer of the DFO APIs

Slice: `/home/user/developmentfinanceobservatory/sdk` (Python `development-finance`, imports as `dfo`; TypeScript `@developmentfinance/client`). Shallow clone, one commit (`286e347`). All paths below are relative to the sdk root unless prefixed `apis:`. "Read" means I read the code or doc; "inferred" is marked.

Size (non-generated source lines, tests excluded): Python 25,503 (plus the generated sync twin under `python/src/dfo/_sync/`), TypeScript 19,749, generated Python 5,143, generated TypeScript 20,074 (of which `typescript/src/generated/openapi.ts` is 19,653). Largest hand-written files: `python/src/dfo/_http/transport.py` (1,758 lines), `python/src/dfo/_datasets/dataset.py` (2,908), `_datasets/resolve.py` (1,449), `_datasets/build.py` (1,168), `_datasets/fetch.py` (1,182). The SDK is bigger than most of the API's surfaces (apis `skills_api` is 1,100 lines, `presentation_api` 7,400).

## 1. Purpose and what the SDK offers

Stated purpose (`README.md:3`): "Ask a question about aid, debt, or development indicators in your own words, check what DFO understood, and get a versioned table back." Intended user: a Python data analyst or pipeline author (pandas, polars, Arrow, notebooks, `dfo auth login` CLI) and a TypeScript developer building a web app or server route (`typescript/docs/web-apps.md`). `python/pyproject.toml` classifier says "Intended Audience :: Developers", Development Status Alpha, Python 3.12+.

### Public API, Python (`python/src/dfo/__init__.py:1-83`)

- Module functions over a lazily built default client (`_client/default.py:1-30`): `search`, `fetch`, `pin`, `file_url`, `share`, `snapshot`, `unshare`, `history`, `stored_versions`, `configure`, `load`, `latest_year`.
- Classes: `Client` (sync), `AsyncClient`, `Answer`, `Dataset`, `Provenance`, `DatasetRef`, `Spec`, `StoredTarget`, `StoredVersions`.
- Task modules: `dfo.analysis` (growth, rank, aggregate, filter, ... recipes run on the server), `dfo.cards` (line, table, stat charts), `dfo.lookup` (`resolve`, `node`, `error_code`, `catalogue`, `stat_vars`), `dfo.errors`, `dfo.types`, `dfo.auth`.
- CLI: `dfo auth login/status` (`_client/cli.py`).
- Optional extras: `pandas`, `polars`, `xlsx`. Disk cache (`_datasets/cache.py`), `DFO_OFFLINE=1`, `DFO_PROGRESS`, progress bar.

Typical flow (`python/README.md:11-25`):

```python
answer = dfo.search("ODA from Germany to Nigeria")   # what DFO understood; no data yet
print(answer)                                         # sentence + "Fetch: answer.fetch()"
data = answer.fetch()                                 # build, wait, download, verify
df = data.to_pandas()
growth = dfo.analysis.growth(data, window=(2015, 2024))
share = dfo.share(dfo.cards.line(data, title="..."), latest=True)
```

Other recipes: `answer.choose(0)` for ambiguous readings, `answer.follow("provenance/OECDDAC2A")` for another source, `dfo.fetch(spec, window=, entities=, facets=, currency=, price_basis=, base_year=, party_totals=)`, `data.save(path)` / `dfo.load(path)` (Parquet with `dfo.*` provenance metadata), `dfo.fetch(data.ref, latest=True)` to refresh, `answer.to_json()` / `Answer.from_json` for stateless web apps.

### Public API, TypeScript (`typescript/src/index.ts:1-17`, `typescript/README.md:11-19`)

Root exports only `Answer`, `Client`, `Dataset`, `Provenance`, `StoredVersions`, `load`, `recipe`, `latestYear`, `unitConversion`, `DatasetRef`, `Spec`, `VERSION`. There are no module-level functions: everything goes through `new Client()`, with `client.search/fetch/pin/fileUrl/share/snapshot/unshare/history/storedVersions/request` (`typescript/src/client.ts:213-460`) and sub-objects `client.analysis`, `client.cards`, `client.lookup`. Subpaths: `/errors`, `/types`, `/wire` (generated OpenAPI types), `/arrow` (`toArrow`, needs optional `apache-arrow`), `/package.json`. Parquet is read and written in pure JS (`hyparquet`, `hyparquet-writer`; `typescript/package.json:59-62`, `typescript/src/datasets/parquet.ts:1-12`). ESM only; Node 22.18+, Bun, Deno, Workers, browsers.

## 2. Route inventory: what the SDK calls

Base URL: the SDK's paths are relative to `DFO_BASE_URL`, which ends in `/api` against the service (`scripts/local-stack-journeys.sh` sets `http://127.0.0.1:58083/api`) and `/api/v1` against the website proxy (`.github/workflows/e2e.yml` matrix `base_url`). So the SDK runs against two bases and carries proxy-only error codes (`proxy-codes.json`, `python/src/dfo/_core/refusals.py:1-40`; `CHANGELOG.md` Unreleased: "The website proxy's `invalid_api_key` refusal ... raises `AuthenticationError`").

Both languages call the same set of routes. The "SDK function" column gives Python; the TypeScript twin sits at the same name in `typescript/src/...` as shown.

| Route (under base) | SDK function (Python, `python/src/dfo/`) | TypeScript |
| --- | --- | --- |
| `POST /search/resolve` (question input) | `_search/answer.py:673` (search), `answer.choose` / `follow` (same file) | `search/answer.ts:551` (`RESOLVE_PATH` `datasets/fetch.ts:70`) |
| `POST /search/resolve` (`dataset_resubmit` input, to recover a sentence for a built spec) | `_datasets/fetch.py:895-927` `_built_reading`, `:910`, `:974` | `datasets/fetch.ts:277` |
| `POST /search/resolve` (conversion: currency / price basis) | `_datasets/fetch.py:941-980` `_converted` | `datasets/fetch.ts` |
| `GET /search/catalogue` | `_search/lookups.py:452` `lookup.catalogue` | `search/lookups.ts:300` |
| `POST /graph/resolve` | `_search/lookups.py:362` `lookup.resolve` | `search/lookups.ts:211` |
| `GET /graph/node/{dcid}` | `_search/lookups.py:387` `lookup.node` | `search/lookups.ts:234` |
| `GET /graph/variables/table` (Parquet, ETag/304) | `_search/stat_vars.py` `lookup.stat_vars` (`lookups.py:71`) | `search/stat-vars.ts:39` |
| `GET /codes/{code}` (service root, not under `/api`) | `_search/lookups.py:418` `lookup.error_code` (uses `origin_url`) | `search/lookups.ts:265` |
| `POST /datasets` (build) | `_datasets/operation.py:226` `post_build` | `datasets/operation.ts:310` |
| `GET /datasets/operations/{id}` (poll) | `_datasets/operation.py:392`, `:602` | `datasets/operation.ts:460` |
| `GET /datasets/{spec_id}` (latest stored manifest, `latest="stored"`) | `_datasets/resolve.py:932` | `datasets/resolve.ts:626` |
| `GET /datasets/{spec_id}/{content_version}` (stored manifest) | `_datasets/resolve.py:1238` | `datasets/resolve.ts:765` |
| `GET /datasets/{spec_id}/versions` (paged) | `_datasets/resolve.py:1312-1350` `_newest` | `datasets/resolve.ts:882` |
| `GET /datasets/{spec_id}/{content_version}/file` (selector; 302 to signed URL) | `_datasets/resolve.py:657`, `:1211` `selector_path`; `_core/refs.py` file_url | `core/ref.ts:307-314` |
| `GET .../files/{digest}` (files route, 302 to storage) | `_datasets/analysis.py:540-545`, download in `_http/transport.py:1681` | `datasets/analysis.ts:471-477` |
| `POST /datasets/{spec_id}/{content_version}/pin` | `_datasets/pin.py:117-135` | `datasets/pin.ts:99` |
| `GET /datasets/heads` | `_datasets/stored_versions.py:39` | `datasets/stored-versions.ts:34` |
| `POST /datasets/analysis` (202 loop) | `_datasets/analysis.py:370` | `datasets/analysis.ts:288` |
| `GET /datasets/derived/{spec_id}/{cv}` and `.../files/{digest}` | `_datasets/analysis.py:540` | `datasets/analysis.ts:456` |
| `POST /presentation/components` | `_datasets/cards.py:79` | `datasets/cards.ts:107` |
| `GET /presentation/components/{id}?revision=n` | `_datasets/shares.py:316` | `datasets/shares.ts:321` |
| `GET /presentation/frames/{spec_id}/{cv}?dimension=stat_var` | `_datasets/cards.py:136` | `datasets/cards.ts:167` |
| `POST /presentation/shares`, `PUT/DELETE /presentation/shares/{id}`, `POST .../{id}/snapshot`, `GET .../{id}`, `GET .../{id}/slots/{n}`, `GET .../{id}/history` | `_datasets/shares.py:77`, `:117`, `:152`, `:204-253` | `datasets/shares.ts:74` |
| `request(method, path)` escape hatch for any other route | `_client/client.py:750-790` | `client.ts:447-460` |

Not in the table above because the SDK did not hit them in code I read: `POST /datasets/register`, `POST /datasets/exports`, `GET /datasets/exports/{id}`, `POST /search/options`, `POST /search/stated-scope`, all `healthz`, `capabilities`, `json-schema` routes (the escape hatch is documented against `/datasets/capabilities`, `client.py:766`).

### Routes of the service the SDK never uses (read from `apis:docs/reference.md:15-90`)

- Search: `options`, `stated-scope`, `healthz`, `json-schema`, `capabilities`.
- Datasets: `register`, `exports`, `exports/{export_id}`, `healthz`, `json-schema`, `capabilities`.
- Graph: `nodes` (batch), `node/{dcid}/members`, `roots`, `documentation/{dcid}`, `sources`, `variables` (JSON; the SDK uses only the Parquet `variables/table`), all of `schema/*` (`schema`, `terms`, `terms/un_system`, `usage*`, `schema/node`, `schema/search`, `schema/check`), `json-schema`, `healthz`, `capabilities`.
- Presentation: `GET /frames/{spec_id}` (newest, no version), `PATCH /components/{id}`, `release`, `healthz`, `capabilities`.
- Skills: every route (`/skills`, `/skills/{id}`, `/skills/{id}/resources/{path}`). The SDK has no concept of skills; they exist for the MCP/AI consumer.

Drift in the service's own docs: the SDK calls `POST /datasets/analysis`, `GET /datasets/heads`, `GET /datasets/{id}/versions`, `GET /datasets/derived/...`, `/datasets/{id}/{cv}/file`, `/datasets/{id}/{cv}/files/{digest}`, and all of `/presentation/shares*`. None of these appear in the `apis:docs/reference.md` route table (grep for `shares`, `analysis`, `heads`, `derived`, `versions` finds only config rows and a mention of `files/{digest}` at line 112). `apis:src/datasets_api/doors/heads.py:217` and `versions.py:499` confirm they exist. Evidence that the reference doc lags the real surface (verified for those two routes in code; the rest inferred from the SDK).

Also, the files route is documented as `/api/datasets/{id}/{content_version}/files/{digest}` (reference.md:112), while the SDK mostly uses the selector `/file` with query `format`, `bundle`, `layout` (`_generated/file_selector.py`), which the reference table does not list. Two ways to get the same bytes.

## 3. Compensation code

Format: `path:line` — what it does — what it compensates for — what a better API would do.

### 3.1 Multi-step orchestration

**C1. Fetch = search, resolve, mint, poll, manifest, download, verify, re-resolve for a sentence.** `python/src/dfo/_datasets/fetch.py:200-330` (`fetch_specs`), `operation.py:1-50`, `resolve.py:1-60`. One user call `answer.fetch()` issues: (optional) `POST /search/resolve` to convert units; `POST /datasets` with the spec's whole definition; 202 then poll `/datasets/operations/{id}`; manifest; files route 302; signed-URL download; sha256 check; then a second `POST /search/resolve` with `dataset_resubmit` to recover the sentence (`fetch.py:895-927`). Compensates for: a mint that is sync or async depending on size, the dataset artefact carrying no human sentence, and download links that are redirects. Better API: one `GET`/`POST` that returns a dataset resource (with `status`, `sentence`, `citation`, `data_url`) and a single long-running-operation pattern; the sentence belongs in the dataset manifest.

**C2. The sentence is not in the dataset.** `fetch.py:895-927` posts the built identity back to Search "to re-resolve one built definition for its sentence" (`_datasets/build.py:698-725` `resubmit_body`), and `fetch.py:593-610` raises `contract_violation` if Search does not resolve the identity "to itself with a sentence". `build.py:679-696` `_kept_entity_groups` replays entity groups because "The server drops a posted group whose members differ from the role's entities". `build.py:74-75`: a made-up `UNNAMED_PART = "dataset"` "variable text ... Search echoes it onto the part, and it does not change the sentence". Compensates for: the Datasets surface not knowing what it built (describe) and Search being the only place that writes sentences. Better: the manifest includes a sentence and citation; Search never needs to be called to describe an existing dataset.

**C3. Narrowing creates a new identity, so the SDK recomputes it.** `build.py:237-295` (`scope`), `:411-440` (`rebind`: "The server replaces a spec's entire binding with the posted one, so the client starts from the roles the spec's definition binds"), `:442-470` (`narrowings`), `:646-676` (`scoped_identity`: replicates "as the datasets mint applies it before it puts the identity in canonical form"). `fetch.py:300` merges readings that narrow to one built `spec_id`. Compensates for: PATCH-less replace semantics on `entities`, and the server canonicalising identity after the client's request. Better: window, entities and facets as first-class query parameters of the dataset resource, with merge semantics, and the response saying the resulting identity, so the client never has to predict it.

**C4. Currency conversion is routed through Search, then built.** `fetch.py:941-1010` `_converted`, `build.py:728-912` (`UnitRequest`, `conversion_body`, `converted_parts`, `echoed_reading`). The conversion is "one Search request" that returns re-specified parts, each checked for part count, `no_data`, `unsupported`; the client then builds the converted spec. `CHANGELOG.md` 0.4.1 Fixed shows two real bugs from this design: "0.4.0 posted `facets` as the converted build's `scope`, which replaces the converted identity's whole facet binding and so dropped the unit request ... returned the held spec ... in current US dollars, with no warning or error", and a narrowed conversion that raised `rate_coverage_gap` for years it leaves out. Better: unit conversion is a parameter of the dataset request (`?currency=EUR&price_basis=constant&base_year=2022`), validated by the same server.

**C5. Versions walk to find the newest plain build.** `resolve.py:1312-1350` `_newest`, `:1353-1385` `_newest_on_page`, constants `:144-147` (`_VERSIONS_PAGE = 100`, `VERSIONS_PAGE_BUDGET = 20`). Walks `GET /datasets/{id}/versions` pages and picks "the first version listed with none [`base_content_version`]". Compensates for: derived versions (groupby collapse, party-totals cut) being mixed into one version list with no "newest plain" filter. Better: `?kind=plain` or a `latest` pointer per rendering.

**C6. Ref recovery ladder.** `resolve.py:1-30` docstring: cache by digest; snapshot route and files route; file selector; fresh build; `VersionUnavailableError`. Five fallbacks for "give me version X again". `_FILE_GONE = {file_expired, artifact_not_found, not_found}` (`resolve.py:142`), `_digest_changed` warning (`:1218`). Compensates for: working-tier retention ("held until"), non-deterministic rebuild digests. Better: a version resource that is addressable and either available (with a URL) or `410 Gone` with the replacement; deterministic or explicitly flagged rebuilds.

**C7. Frame reads through share slots.** `shares.py:1-60`, `:240-260` `shown_frame`: walks `GET /presentation/shares/{id}` then `slots/{n}` or the history until the entry holds `as_of`, then reads the component revision and then the dataset. Compensates for: no "what did this share show on date D" query. Better: `GET /shares/{id}/slots/{n}?as_of=`.

**C8. Card needs the frame's variable list.** `cards.py:120-145`: if the Dataset lacks a `stat_var` column, issues `GET /presentation/frames/{spec_id}/{cv}?dimension=stat_var` "one request more", then builds a `select` binding that "draws every series". Compensates for: a card intent that cannot say "all series". Better: an unset select means all.

### 3.2 Polling, retries, backoff, timeouts

**C9. Hand-written long-running-operation client.** `operation.py:1-50` (docstring is the spec of the algorithm: poll waits taken from `Retry-After`, else `retry_after_ms` on the resource, else the last poll's `Retry-After` header, clamped 1 to 60 s, else back off 1 to 8 s; a retryable 429 spends no retry; deadline semantics; the build "is posted once more only" after a 504; failed retryable operations resubmitted once). Constants `build.py:57-60` (`BUILD_READ_TIMEOUT = 150` "The server cuts off at 120 s", `POLL_BACKOFF_FIRST = 1.0`, `POLL_BACKOFF_CAP = 8.0`). `operation.py:20-23`: "The operation id is a hash of the request, so a repeated identical build joins the running one." Analysis has a second, separate 202 loop (`analysis.py:366-380`, `while True` with `BUILD_READ_TIMEOUT`) and the contract has a `caller_over_share` 429 for it (`CHANGELOG.md` 0.8.0). Compensates for: three pacing signals (`Retry-After` header, `retry_after_ms` field, nothing), sync-or-async responses on `POST`, two different operation mechanisms (build, analysis), and a sync cutoff the client has to know (120 s). Better: every long call returns `202 + Location` of an operation resource with one pacing field, one terminal-state vocabulary, one error shape, and an explicit `Prefer: wait=` rather than an implicit sync window.

**C10. Transport retry and backoff.** `_http/transport.py:158-163` (`_BACKOFF_FIRST = 0.5`, `_BACKOFF_CAP = 8.0`, `RETRY_AFTER_MAX_S = 60`), `:573` (`retry_after` parses digits or IMF-fixdate), `:1162-1190` (`backoff`, `refusal_wait`), `:1667` (`if error.retryable and attempt < retries`). The retry decision rides on the problem document's `retryable` flag (`:1536`), which is the good part. `typescript/src/http/transport.ts:63-66` repeats all of it. Better: nothing beyond documenting the policy once; the API already sends `retryable` and `Retry-After`. What would shrink the code is idempotency keys on every `POST` (see C11).

**C11. Client-minted write tokens as idempotency.** `shares.py:116` (`"shw_" + secrets.token_urlsafe(16)`), `cards.py:78` (`"cmw_"`), `shares.py:5-9`: "The client mints the token ... which keys the create: a retry with the same token and body after a reply lost in transit answers the first share, so the create keeps the transport's retries". Also the same token is the credential for later edits (`x-dfo-write-token`, `shares.py:78`, 403 `write_token_required` / `write_token_invalid`). Compensates for: no standard `Idempotency-Key` and a bearer-less ownership model for shares. Better: `Idempotency-Key` header on all creates; ownership through the caller's identity (or an explicitly separate edit secret the server returns).

**C12. Download of a 302-redirected signed URL.** `transport.py:156` (`STORAGE_ORIGIN = https://storage.googleapis.com`), `:171` (`DOWNLOAD_STALL_S = 30`), `:863-885` (validate redirect `Location`), `:1681-1720` (fetch the signed URL "bare on the storage host", no auth header, once, with digest verify, size cap from the manifest). `fetch.py:14-17`: "A manifest artifact's `url` must be on the API's origin". `CHANGELOG.md` 0.4.1: a 200 body from the files route "had to arrive whole within the 30-second `attempt_timeout`". Compensates for: a data route that sometimes streams and sometimes redirects to another host with different auth rules. Better: one download URL in the manifest with documented auth, `Content-Digest` header, and `Range` support.

**C13. Cache with ETag.** `search/stat-vars.ts` and `python/README.md:196`: `stat_vars` keeps the Parquet "under its digest and names it in the request, so the server answers 304". `_datasets/cache.py:1-30`: a full content-addressed cache with eviction, manifests by version and rendering, a legacy-directory fallback, and `DFO_OFFLINE`. Compensates for: nothing in the API; this is a client feature. It is cheap only because artifacts are content-addressed (good API property).

### 3.3 Error mapping

**C14. Code to exception class.** `_core/refusals.py:1-40`, `_core/errors.py:33-135` (13 classes), generated `_generated/error_map.py:1-60` (12 "actions": `fix_request`, `check_id`, `choose`, `ask_data_question`, `take_newest_version`, `log_in`, `request_scope`, `stop`, `wait`, `wait_for_reset`, `report`, `upgrade`). Mapping fallbacks: a code mapped through `actions.json`; else a proxy code by status (`proxy-codes.json`); else the HTTP status (`_core/errors.py:216-226` `status_class`); a refusal without a recognisable code becomes `refusal_without_code` whose text is "the body's string `detail`, else `title`, else the `error` member older servers sent" (`refusals.py:10-15`). Also `transport.py:1380-1414` `success_problem`: a problem document with a 2xx status (JSON object, string `code`, no `kind`) is treated as an error. This is evidence that the service sometimes answers errors as 200 (inferred: the client reads "a problem document the server sent with a 2xx status"), and that the error body's shape has had at least three generations. Better: the API publishes `action` (and `retryable`) inside every problem document, so no client-side action table is needed; never a problem document under 2xx; a single error envelope (RFC 9457 with `code`, `retryable`, `action`).

**C15. Contract violation as a first-class error.** `ContractError` / `contract_violation` is raised in at least 25 places in the read code (e.g. `resolve.py:1366-1385`, `pin.py:132`, `fetch.py:593`, `build.py:988-1060`). Each checks that the server's answer has the shape the client assumed (`_core/parse.py:1-12`, strict members listed in `contract/strict-fields.json`, `_generated/strict.py`). Compensates for: types that cannot be trusted (OpenAPI marks nearly everything optional), unknown enum values, unknown part statuses (`UnknownPart`). Better: a schema whose required/nullable flags are true, and a closed or versioned enum policy.

### 3.4 Renaming, defaults, client-side validation

**C16. Role renames.** `_generated/role_keys.py:11-15` (`place` → `observationAbout`, `origin`, `destination`) and `:23-31` (column role → caller key: `provider`, `creditor`, `source`, `financingProvider`, `financingExtender` → `origin`; `recipient`, `debtor`, `target`, `financingRecipient` → `destination`). `build.py:71` (`_WIRE_SPELLINGS`), `:434`, `:663`. The SDK hides the `observationAbout` role and nine frame-column role names behind three words. `CHANGELOG.md` Unreleased: "The frame role column `financingExtender` belongs to the `entities` key `origin`". Evidence the API has two vocabularies for one idea (identity roles vs frame columns) and domain-specific column names leak into role names. Better: one role vocabulary used in identity, request, columns.

**C17. Table layout and column order chosen client-side.** `_generated/reading_order.py:1-30` (`READING_COLUMNS`: `time_period`, provider, recipient, about, purpose, `value`, unit, flow type, provenance, tried in order with `_label` first), `_datasets/dataset.py:1369-1420` (`presentation order`), `:1543` (stacks members with a `part` column first). TS has its own pure-JS Parquet stacker (`typescript/src/datasets/parquet.ts:1-12`, "widens as pyarrow's permissive promotion widens it, so a table either client stacks has the same types"). Compensates for: files whose column order and types are not stable across members, and no "stacked" artifact. Better: server returns the stacked, ordered table as the artifact (a `layout=stacked` rendering).

**C18. Defaults the SDK supplies.** `rendering_for` (`build.py:187-208`): bare Parquet, `without_party_totals = not party_totals` (so the SDK defaults to hide group and total rows; "A table of flows leaves out the rows for groups and totals ... so a sum over it counts each donor once", `python/README.md:128`). `max_retries = 2` (`transport.py:~185`), `attempt_timeout = 30 s`, search timeout 60 s (`_core/timeouts.py`), fetch timeout none, `schema_version: 1` on every body (`build.py:638-643`), `kind: "spec_id"` plus the full definition ("so a spec the server has not registered still builds", `build.py:629`). `README.md:56`: "DFO_BASE_URL" and anonymous quota default. Better: server-side defaults documented once in `capabilities`, and a `register` step that the client does not need to bypass.

**C19. Client-side validation before any request.** `build.py:67` (`WINDOW_FIRST_YEAR = 1000`, `WINDOW_LAST_YEAR = 2200`, with the comment "The server takes any integer JSON carries exactly, and a year outside these builds an identity Search cannot resolve back"), `:520-565` window forms (`"all"`, `"latest"`, pair), `:211` `check_strict`, `:187` layout, `:60-70` currency regex (`[A-Z]{3}`), `_core/periods.py:17-60` (`MIN_OFFSET = -9999`), `README.md` limits table (`Keys: visible ASCII only`, header character checks, `max_retries` 0 to 10, `base_url` must be https or loopback for a key). Compensates for: server accepting values that later break (the 1000 to 2200 comment is a direct admission), and for the SDK being an anti-footgun layer. Better: the server rejects out-of-range input at build time with `invalid_argument`, and publishes the limits in `capabilities`.

**C20. Years relative to the data.** `_core/periods.py:1-8` `latest_year(offset)`: "the newest year at least half the series hold, the rule DFO calls `half1`. DFO settles it each time a recipe runs". The SDK exposes a server rule as a client constructor. Better: that is a good API feature; keep it and expose it as a documented period expression.

**C21. Recipe tree builder (client DSL over a server tree).** `_datasets/recipe.py:1-40`: translates friendly names into engine names: `keep` → `predicates` of `category_match`, `by` → `group_by` / `entity_by` / `rank_by` / `numerator_by`, `per` → `partition_by`, `how` → `aggregation`, `window` → `window_start` + `window_end`. Every argument validated at step creation. `README.md:119-126` documents it as `dfo.analysis`. Evidence the wire vocabulary for operations is not user-fit; the SDK is the real operation API. A better API would have the friendly verbs as its wire form (one tree schema), leaving the SDK a thin builder.

**C22. Answer is stateless, so the client carries the whole thing.** `_search/answer.py:1-60` (docstring: `choose` posts a `dataset_resubmit` with one entry per part, echoing each entry, `reading_entries`, `restatement`, `assumptions`, `entity_groups`, series codes "so the new answer keeps the code each part's reading is checked against"), `CHANGELOG.md` Unreleased (answer JSON formats 2 and 3 because codes can be null; "An answer reads each part's sources once"). The client must re-send what Search sent. `python/docs/answers.md` warns "Answer JSON that comes back from a browser can carry any reading, and its build runs on your key". Better: answers (resolutions) are server resources with ids; `choose` is `POST /resolutions/{id}/choices`; the client sends an id and an option id.

**C23. Deprecated renames.** `_client/default.py:557`, `_search/lookups.py:430-440` `lookup.code` → `lookup.error_code`, "so the name no longer reads as a lookup of a publisher's codes" (`CHANGELOG.md` 0.4.0). `README.md` says "`party_totals`"; the wire first spelled it `without_party_totals: true` and moved to `options.party_totals` "the spelling DFO's API takes from dfo-apis 133262c5e on" (`CHANGELOG.md` 0.2.0), and `Rendering.without_party_totals` is still the internal name (`build.py:200`). Both are API-term churn visible to the SDK.

**C24. Many digests and refs for the same thing.** `refs.py:1-10` "The DatasetRef format ... fixed, so a ref saved by one client or language loads in another", format 1 (dataset members), format 2 (derived members), saved-file formats 1, 2, 3, answer JSON formats 1, 2, 3 (`CHANGELOG.md`). The SDK has invented its own persisted formats because the API has no portable "reference to a dataset version plus recipe". Better: the API's dataset-version URI is the ref.

### 3.5 Pagination helpers

- `shares.py:204-260`: history walk by `before` cursor, with a `read` set to detect cursor loops, until `next` is null (`:230`).
- `resolve.py:1312-1350`: versions walk by `cursor`, page 100, budget 20, loop detection (`:1344-1348`).
- `README.md` "Limits the client enforces" table: `Versions walk | Pages of 100 versions, at most 20 pages`.
- Two cursor names (`before` in history, `cursor` plus `next_cursor` in versions, `next` in the history body), no common page envelope. Better: one envelope (`items`, `next_cursor`), one param name, `Link` header.

### 3.6 Security and robustness work forced on the client

- Redaction of the key in every message and JSON body (`refusals.py:20-24`), control character stripping from server text (`_search/display.py:1-8`: "server text cannot break a line or steer a terminal"), same-origin URL checks on every server-supplied URL (`transport.py:1186-1215` `origin_url`: dot segments, backslashes, userinfo, `%`), 16 MiB JSON cap with a justification from the largest recorded body (`transport.py:173-178`; the largest is `/search/schema` at 345,617 bytes). These come from the client not trusting the service or the proxy; partly good hygiene, partly a sign that responses carry server-built URLs and free text.

## 4. Vocabulary: kept, renamed, hidden

Kept: `search`, `resolve`, `spec`/`Spec` (spec_id), `content_version` (named `contentVersion` in TS), `ref`, `digest`, `pin`, `share`, `snapshot`, `window`, `entities`, `facets`, `StatVar`, `dcid`, `provenance`, `part`, `gap`, `reading`, `candidate`, `sentence`, `layout` (`long`/`frame`), `rendering`, `recipe`, `card`, `held_until`, `freshness`, `latest="stored"`, refusal codes (kept verbatim as `error.code`).

Renamed or hidden, each is evidence of a poor API term:

| API term | SDK term | Evidence |
| --- | --- | --- |
| `observationAbout` role | `place` | `_generated/role_keys.py:11` |
| `financingProvider`, `creditor`, `provider`, `source` columns | `origin` | `role_keys.py:23-28` |
| `financingRecipient`, `debtor`, `recipient`, `target` | `destination` | `role_keys.py:29-31` |
| `without_party_totals` / `options.party_totals` | `party_totals=True/False` (default drops them) | `build.py:187-208`, `CHANGELOG.md` 0.2.0 |
| mint (`POST /datasets`) | `fetch` | the word "mint" appears only in docstrings (`build.py:648`) |
| operation, `op_...` id | "long build", progress | `operation.py:1`, `python/docs/long-builds.md` |
| `dataset_resubmit` input | hidden; users never see it | `build.py:698` |
| analysis `verb`/`group_by`/`rank_by`/`partition_by`/`aggregation`/`predicates` | `by`, `per`, `how`, `keep` | `recipe.py:11-16` |
| `frame` (wide) vs `long` layout, `rendering` object | `layout="frame"`; rendering hidden | `build.py:187` |
| `data_query` / `entry_kind` / `reading_entries` | hidden behind `choose(i)` | `answer.py:1-60` |
| `GET /codes/{code}` | `lookup.error_code` (was `lookup.code`) | `CHANGELOG.md` 0.4.0 |
| "gap" kinds `choice`, `no_data`, `not_understood`, `unsupported`, `timed_out` | surfaced as `Answer.gaps` and error classes | `error_map.py:~28` |
| `half1` rule | `latest_year()` | `periods.py:3-6` |
| manifest / artifact / `artifact_digest` | `Dataset`, `data.digest`; "member" | `dataset.py` |
| "frame", "snapshot", "derived" | `Dataset`; derived frame via `isDerived` | `typescript/README.md:19` |
| `x-dfo-write-token` / `shw_` / `cmw_` | `write_token=` | `shares.py:78` |

Also a rename the SDK does not make but should: "Search" (a model-driven resolver) is used for conversion, sentence recovery and choice, none of which is searching.

## 5. How types are produced and how the SDK stays in step

- **Wire types: generated.** From `contract/served/openapi.json`: Python `_generated/wire.py` (4,675 lines of `TypedDict`) via `scripts/gen_wire.py`, TypeScript `typescript/src/generated/openapi.ts` (19,653 lines) via `openapi-typescript` in `typescript/scripts/generate-wire.ts` (`CONTRIBUTING.md` "Generated code"). Generators post-process: open string enums to "union with any other string", keep integer enums closed, join `UnknownPart` onto the parts union, rename `Operation` to `RequestedOperation` and `_Ref` to `FieldRef` "as in Python".
- **Rules: generated from JSON in the contract.** `contract/actions.json` → error map; `client-codes.json`, `warning-codes.json`, `proxy-codes.json`, `strict-fields.json`, `rules/reading-order.json`, `rules/role-keys.json`, `rules/file-selector.json` → generated constants in both languages. `generate-contract.ts` "fails when a strict field is not required, or is nullable, in `contract/served/openapi.json`", meaning the OpenAPI's own required flags are not trusted and a second list (`strict-fields.json`) states what the client relies on.
- **Public classes: hand-written.** `Answer`, `Dataset`, `Spec`, `Part`, `Gap`, `Match` etc. are hand-written dataclasses (`_core/types.py`, 998 lines; `dataset.py` 2,908 lines) and parsed from plain dicts by a tolerant parser (`_core/parse.py:1-12`). The generated types are not the public types.
- **Python sync twin: generated.** `scripts/gen_sync.py` writes `python/src/dfo/_sync/**` and `python/tests/_sync/**` from the async modules (`CONTRIBUTING.md`). Roughly doubles source files; one generator keeps Python's two flavours in step.
- **Taken from spec-kit.** `contract/` is a copy of the `dfo_client_contract` package data from spec-kit at the commit in `contract/SOURCE` (`33e1a1d97702d6708afdd6d48475617d86805685`). Git tracks only `SOURCE`; `scripts/sync_contract.py` (288 lines) downloads the archive and extracts to `contract/` (ignored); `.synced` records the commit. The clone I read holds only `contract/SOURCE`, so `actions.json`, `scenarios/` and `served/openapi.json` were **not read** (not verified).
- **Contract replay.** `python/tests/contract/test_replay.py` (1,151 lines) replays every scenario in `contract/scenarios/` over sync and async clients and each base-URL form, with a mock transport and injected clock, and compares each step's `retry_waits`, `long_builds`, `warnings`, outcomes (`test_replay.py:1-30`). TypeScript has the equivalent replay (`typescript/test/`). The scenarios are recorded against dfo-apis; 39 were re-recorded for 0.9.0 (`CHANGELOG.md`).
- **Pin gate.** `scripts/check_contract_pin.py:1-46`: CI fails unless `contract/SOURCE` "is the spec-kit rev dfo-apis pins for `dfo-spec-kit-client-contract`, or an ancestor". So dfo-apis pins spec-kit at a git rev (`apis:pyproject.toml`), spec-kit holds the contract, the SDK pins spec-kit. `apis:tests/contract/test_client_contract.py` is the matching check on the API side.
- **Scheduled end-to-end.** `.github/workflows/e2e.yml`: cron `17 5 * * *` daily plus manual dispatch; runs `python/tests/e2e/test_journey.py` and `typescript/test/e2e/journey.e2e.ts` against the dev API on its Cloud Run URL (Google ID token minted for `dfo-dev-sdk-e2e`, only accepted from `main`) and against the dev website's `/api/v1` proxy. Python and TypeScript hand refs to each other (`ref-python.json`, `ref-typescript.json`) to test cross-language compatibility; `tests/live/long-builds.json` assigns a long-build spec per UTC day parity, language and target. `scripts/local-stack-journeys.sh` runs the same against `just local-stack` in dfo-apis with Postgres and the website dev server. Also `docs-examples.yml` runs every code block of the docs (`scripts/check_docs_examples.py`, 837 lines), `python-newest.yml`, `advisory-scan.yml`, `release.yml` with `scripts/release_preflight.py` (374 lines).
- **Release gating on the API.** `CHANGELOG.md` 0.2.0: "Release 0.2.0 needs a server that accepts `options.party_totals`, and the release workflow checks that production does before it publishes." The SDK's release depends on the deployed API's feature set, not on a version number.

### Cost of one wire change across repos (inferred from the above, with the steps as the docs state them)

A new field or code: (1) apis changes the model and records scenarios; (2) spec-kit gets the new served OpenAPI, `actions.json`/`client-codes.json`, scenarios and a commit; (3) apis bumps its pinned rev of `dfo-spec-kit-client-contract`; (4) the SDK writes the new commit to `contract/SOURCE`, runs three Python generators and `pnpm generate`, adds a constant in `dfo._core.codes` (a new code "fails `python/tests/core/test_errors.py` until `dfo._core.codes` has a constant", `CONTRIBUTING.md`), hand-codes the parser, class and docs in Python, then again in TypeScript, plus CHANGELOG entries in both; (5) `check_contract_pin` must pass; (6) release both packages and check production. That is four repos, five generators, two hand ports. The Unreleased changelog shows the cost: one feature (`sources`, `follow`) needed new fields on parts, entries, `reading_entries`, an answer-JSON format bump and 3 changed `choose` behaviours.

## 6. Python against TypeScript

Same: both follow one client contract (`README.md:40`); same seven layers and import rule (`CONTRIBUTING.md` "Package layout"); same refs, saved Parquet files, credentials file ("A dataset ref and a saved answer written by one client work in the other"); same limits and retry rules ("The TypeScript client follows the same contract", `python/README.md` limits section); same routes (section 2); same generated rule tables.

Different, with the reason:

| Difference | Reason |
| --- | --- |
| TS has no module-level functions (`dfo.search`); only `new Client()` | JS has no cheap lazy default and runs in browsers and Workers (`typescript/README.md:11`) |
| TS has no CLI (`dfo auth login`), no disk cache, no `DFO_OFFLINE` | "no CLI or disk cache" (`README.md:35`); browser and edge runtimes. Node reads the credentials file via a `node` export condition (`CONTRIBUTING.md`) |
| TS has no sync twin; Python has `Client`, `AsyncClient` and a generated `_sync/` | Python needs both flavours; the generator `gen_sync.py` pays for it |
| Python decodes Parquet values at fetch; TS "decodes a Parquet file's row values on first use" | pyarrow vs hyparquet (`python/README.md` last paragraph) |
| Python uses `None` for no limit, TS `Infinity`; TS writes refs "without spaces after separators" | language; "Each client reads the other's refs" |
| TS adds `answer.facts`, `partFacts(part)`, `specRoles`, `isDerived` helpers | typed access to the untyped `Part` members: "A part in `answer.parts` types only the members the client checks ... every other member as `unknown`" (`typescript/README.md:~85`). Reflects the weak OpenAPI typing |
| TS needs CORS guidance (`web-apps.md:557`: "Search, builds, and the other routes that spend a key answer browsers on `developmentfinance.org` alone"; "The gateway sends no CORS headers on the operation route") | the API's CORS policy; browser use needs a proxy or `baseUrl: "/api/v1"` |
| TS has pure-JS Parquet reader and writer (768 lines) that must reproduce pyarrow's type widening | no Arrow dependency in the browser |
| Python has `dfo.analysis` and `dfo.cards` as modules; TS has `client.analysis`, `client.cards` | same functions, different namespace |

Size parity: Python 25.5k, TS 19.7k source lines, both re-implementing the same logic (C1 to C24). Python and TS each have their own copy of every constant (`BACKOFF_START_MS` in `transport.ts:63`, `_BACKOFF_FIRST` in `transport.py:158`), kept together only by the scenario replay and the `contract/` rule files. That duplication is the price of the API leaving orchestration to the client.

## 7. Comments, TODOs and docs that complain about or work around API behaviour

The repo has no `TODO`/`FIXME`/`HACK` markers in source (grep over `python/src`, `typescript/src`, `scripts`, docs: none). The workarounds are written as design prose in docstrings. Quotes (with locations):

- "The longest the client reads a synchronous build. The server cuts off at 120 s." (`_datasets/build.py:56-57`, value 150 s).
- "The server replaces a spec's entire binding with the posted one, so the client starts from the roles the spec's definition binds and changes only the roles `entities` names" (`build.py:414-416`).
- "The server drops a posted group whose members differ from the role's entities." (`build.py:679-690`).
- "The years a window range may name. The server takes any integer JSON carries exactly, and a year outside these builds an identity Search cannot resolve back." (`build.py:65-67`).
- "The variable text an identity resubmit sends for a spec no answer part names; Search echoes it onto the part, and it does not change the sentence." (`build.py:73-75`).
- "The body always carries the spec's unmodified definition, so a spec the server has not registered still builds." (`build.py:629`; `typescript/src/datasets/fetch.ts:567`).
- "The selector serves a stored version ... and refuses any other key as `request_invalid`." (`build.py:229-231`).
- "Search refuses an entity the narrowed identity binds." and "Search refuses an entity of the built identity when it is resubmitted for its sentence." (`fetch.py:269`, `:325`): an error from a different surface than the one called, then relabelled by `_narrowing_refusal` (`fetch.py:389`).
- "Two specs can narrow to one built spec, which a dataset holds once." (`fetch.py:300`).
- "Search answers within its own time limit, so the conversion waits for it as a search does" (`fetch.py:971-973`): the client chooses `timeout=math.inf` for the attempt and a deadline instead.
- "A version derived from a plain build, a groupby collapse or a party-totals cut, names that build as its `base_content_version`; the newest plain build is the first version listed with none." (`resolve.py:1319-1322`).
- "The message names no other version: the newest plain build is not comparable with the version of a party-totals cut." (`resolve.py:1425-1426`).
- "A problem document is a JSON object with a string `code` and no `kind`" and "any other code gives `contract_violation`, since a success status leaves no status to map it on." (`transport.py:1383-1391`).
- "the body's string `detail`, else `title`, else the `error` member older servers sent" (`refusals.py:12-14`).
- "The client mints the token ... which keys the create: a retry with the same token and body after a reply lost in transit answers the first share" (`shares.py:5-9`).
- "No route turns a snapshot live." (`shares.py:23`; `typescript/src/datasets/shares.ts:20`).
- "Each new share counts against a daily allowance per caller, refused 429 `allowance_exhausted` once spent." (`shares.py:8`).
- "The gateway sends no CORS headers on the operation route, so on a page served from any origin but `https://developmentfinance.org` the poll fails." (`typescript/docs/web-apps.md:108`).
- "The `pyarrow` floor is `>=19.0.1`, down from `>=21`... pyarrow 19.0.0 cannot read the Parquet files the server returns, and 18 and older fail to stack struct columns with differing fields." (`python/CHANGELOG.md` 0.3.0): the artefact's Parquet schema is a client dependency problem.
- "A fetch with `currency` and `facets` returned the reading in its own unit ... with no warning or error." (`python/CHANGELOG.md` 0.4.1).
- "Under httpx2 2.16.2 such a redirect reached the caller." (0.3.0): redirects that point to non-http URLs.
- "Python clients before 0.2.0 kept the platform default root under `readerkit`" (`cache.py`): an earlier product name.
- "A fetch puts the artifacts the server lists for the file it read ahead of those the cache already held ... a cache filled before a layout change kept the file's old entry first" (0.9.0): the server changes a file's layout without a new content version, so cache keys by digest alone are not enough. Evidence of "a layout change under a stable version".
- "`GET /api/graph/sources` lists the sources and Datasets DFO holds" (`typescript/src/search/stat-vars.ts:262`): the SDK points users at a route it does not call.

## 8. The five things the SDK most needs the API to change

1. **Make "get me this dataset" one resource with one lifecycle.** Today it is search, then `POST /datasets` (200 or 202), then poll `/datasets/operations/{id}`, then manifest, then 302 to files or the selector, then a signed URL on another host, then a second Search call to get the sentence. Evidence: C1, C2, C9, C12; `operation.py:1-50` is 50 lines of prose to specify the wait; `fetch.py` is 1,182 lines. A dataset resource with `status`, `sentence`, `citation`, `artifacts[].url`, `Content-Digest`, one operation type shared with analysis, and an `Idempotency-Key`, would remove most of `fetch.py`, `operation.py` and `build.py`'s request builders in both languages.

2. **Take narrowing, unit conversion and totals as parameters of the dataset request, with merge semantics, and echo the resulting identity.** Today the client replays the server's canonicalisation (`scoped_identity`, `rebind`, `_kept_entity_groups`), routes currency through Search, and shipped silent-wrong-unit bugs (`CHANGELOG.md` 0.4.1). Evidence C3, C4, C19. Search should only produce a first reading; everything after is a dataset request with `window`, `entities`, `facets`, `currency`, `price_basis`, `base_year`, `party_totals`, all validated server-side (the 1000 to 2200 year bounds and role-existence checks move to the server).

3. **Make a resolution (answer) a stored resource and choices server-side.** Today the client re-posts every entry, restatement, assumption, entity group and series code (`answer.py:1-60`), invented JSON formats 1 to 3 to persist it, and warns that returned JSON "can carry any reading". Evidence C22, `CHANGELOG.md` Unreleased. With `POST /resolutions` returning an id and `POST /resolutions/{id}/choices` taking an option id, `Answer.choose`, `follow` and `to_json` shrink to a few lines and the website no longer has to ship a trust model.

4. **One error and pagination and long-running vocabulary.** Put `retryable` and an `action` in every problem document, never send a problem under 2xx, one error envelope (retire the `detail`/`title`/`error` fallbacks), one page envelope (`items`, `next_cursor`) and one cursor name (history uses `before`/`next`, versions uses `cursor`/`next_cursor`), one pacing signal (`Retry-After` only, drop `retry_after_ms`). Evidence C9, C10, C14, 3.5, `transport.py:1380-1414`, `refusals.py:10-15`. `actions.json` plus `error_map.py` plus `status_class` plus proxy codes is four tables doing the job of two response fields.

5. **One role vocabulary, a stable table shape, and typed schemas that tell the truth.** The SDK renames `observationAbout` to `place` and nine column role names to `origin`/`destination` (C16), picks column order (`READING_COLUMNS`) and stacking in each language (C17), keeps a second list of what is really required (`strict-fields.json`; the generator "fails when a strict field is not required"), uses open enums and `UnknownPart`, and exposes `unknown` members to TypeScript users (C15). The API should give one role name per concept across identity, request and column, deliver the stacked, ordered table as an artifact, publish a schema with honest required/nullable flags, and keep a stable file layout under one `content_version` (the 0.9.0 layout-change cache bug).

Runners-up: the shares write-token model and `Idempotency-Key` (C11); the five-step ref recovery ladder (C6) and the versions walk (C5); the route list in the reference doc lagging the real surface (section 2); two ways to get the file (`/file` selector vs `/files/{digest}`); CORS and the missing operation-route CORS headers for browsers (section 6).

## 9. Ultimate needs (answered without reference to today's routes)

### 9.1 What an SDK user is trying to get done

Python analyst (notebooks, pipelines, R-like workflows): get the right numbers for a development-finance question, with the units, coverage and source they can cite, as a dataframe; know what the system assumed; save the result so the analysis is reproducible; refresh it later and learn whether the data changed; compute a growth, rank or share without moving a million rows; make a chart or a public link to put in a report.

TypeScript developer (web app or server route): put the same data and cards on a page, live or fixed, without exposing a key; let a reader settle an ambiguous question on one request and build on the next; pin a dataset so a page never breaks; run in a browser, Worker or Node.

Both: predictable cost and wait (a 1,000,000 row table is a background job; a 65-row table is not), safe retries, errors that say what to do next, and results that carry their own provenance.

### 9.2 The ideal SDK from the user's seat

Four to five calls (names are suggestions, not today's):

```python
q  = dfo.ask("ODA from Germany to Nigeria")      # what DFO understood; settle choices here
ds = q.dataset(years=(2015, 2024), currency="EUR", constant_prices=2022)   # one blocking call, progress shown
ds.to_pandas(); ds.cite(); ds.save("x.parquet")  # table + provenance travel together
ds2 = ds.refresh()                               # same reading, newest data; ds2.changed_since(ds)
ds.rank(by="origin", top=10)  /  ds.growth(2015, 2024)   # computed on the server, returns a dataset
dfo.publish(ds.line(title="..."), live=True).url # a link that follows new data
```

Properties: the same names in Python, TypeScript and (for analysts) R; a dataset is addressed by a stable URI that is also the ref (no SDK-invented ref format); no `layout`, `rendering`, `spec_id`, `content_version` or `operation` word needed for the common path; `ask` returns something printable that says the sentence, the assumptions and the choices; no polling code visible; `refresh()` is one call; everything a user sets (years, places, units, totals) is a named argument validated once, by the server.

### 9.3 What belongs where, and how to produce the SDK

Logic now in the SDK that belongs in the API:
- The dataset sentence and citation (C2): the API should return them with the dataset.
- Narrowing semantics and canonical identity (C3, `scoped_identity`): the API should merge and echo.
- Unit conversion orchestration (C4) and the "total rows hidden by default" rule: API parameters with documented defaults.
- Window, role and currency validation (C19): server-side, with limits in `capabilities`.
- The newest-plain-version rule (C5) and the ref recovery ladder (C6): a version pointer and a `410` with the replacement.
- The stacked and ordered table (C17) and Parquet type widening: a server rendering.
- Answer state (C22): server-held resolution with ids.
- Action mapping of error codes (C14) and idempotency (C11): response fields and a standard header.
- Operation friendly verbs (C21): make the friendly vocabulary the wire vocabulary.
- Retention ("held until") and pinning: version resource states rather than client warnings.

Logic now in the API that belongs in the SDK (evidence, partly inferred):
- Graph schema routes (`schema/usage`, `schema/check`, `schema/terms`) and Skills are not used by the SDK; they serve other consumers (AI, website). Keep them out of the core data contract; an SDK should not need them.
- Nothing the SDK does today is an API duty reversed; what belongs in the SDK stays there: HTTP transport behaviour (backoff honouring `Retry-After`, deadlines, proxy, key redaction), progress display, Parquet to pandas/polars/Arrow conversion, local cache, saved-file format, CLI and credentials file, notebook rendering, language-idiomatic names, `latest_year` constructor sugar.

Generated or hand-written: a thin hand-written layer over generated code. Generate (from the API's own OpenAPI plus JSON Schema, not through a second repo) the wire types, the request builders, the error-class table and the code constants for each language; and generate the transport policy constants from the API description (retry, page sizes, limits). Hand-write only the ergonomic surface (`ask`, `dataset`, `refresh`, dataframe conversion, progress, cache, CLI) and the per-language idioms. For that to work, the OpenAPI document must be true (required, nullable, closed enums, `x-retryable` or equivalent) so `strict-fields.json` and the `UnknownPart` workaround disappear, and the API should publish the scenarios it already tests (the contract replay is a good idea worth keeping at the API, not copied into each SDK). The spec-kit hop could then be dropped: one source of truth, one pin.

### 9.4 What the SDK does only because of how the API happens to work

- Re-asking Search for a sentence, replaying entity groups and the made-up variable text `"dataset"` (C2).
- Recomputing the canonical identity the mint will produce (C3).
- Converting currency through the question-answering surface (C4).
- Walking version pages to find "newest plain" (C5).
- Five-step recovery for an expired working-tier file and the digest-changed warning (C6).
- A 150 s client read against a 120 s server cutoff, three pacing signals, two operation mechanisms, a "join the running build via request hash" assumption (C9).
- Treating a 2xx body as an error and three generations of error body shape (C14).
- Role and column renames and two role vocabularies (C16).
- Column ordering and Parquet stacking in two languages (C17); pyarrow floor 19.0.1 for the server's Parquet schema.
- Client-minted `shw_`/`cmw_` tokens as both idempotency key and credential (C11).
- Three answer-JSON formats, two ref formats and three saved-file formats (C24).
- Two base URLs (`/api`, `/api/v1`), proxy-only error codes and CORS workarounds (sections 2, 6).
- Link following across hosts (signed storage URL on another origin with different auth) (C12).
- `latest="stored"` (a second notion of "latest") and `stored_versions` / `GET /datasets/heads`: a consequence of "latest" meaning "build now" on one route and "last stored" on another (`CHANGELOG.md` 0.5.0, 0.8.0).

## 10. Patterns worth keeping (evidence)

- Problem documents with stable `code`, `retryable`, `trace_id`, `Retry-After` (`transport.py:1536`, `refusals.py:1-40`): the SDK builds retry and diagnostics entirely on them.
- Content-addressed artifacts and a manifest listing digests: enables the verify-after-download, the cache and "built once, joined by identical requests".
- `GET /graph/variables/table` as a Parquet file with a weak ETag and 304 (`python/README.md:196`): a bulk, cacheable read that needs no pagination.
- A registry of codes at `/codes/{code}` and the actions table in the contract: lets the SDK explain errors.
- Recorded scenarios and a pinned contract (`check_contract_pin.py`, `test_replay.py`): cross-language parity at scale; the idea should live in the API repo.
- `retry_after_ms`/`Retry-After` plus `progress` (`rows_written`, `estimate_rows`) in operation resources (`build.py:967-1060`): good for progress UIs.
- `latest_year` relative periods settled server-side (C20).
- Frames addressed by `(spec_id, content_version)`: stable, shareable.

## 11. Not verified

- `contract/` content (only `SOURCE` is in the clone): `actions.json`, `strict-fields.json`, scenarios and the served OpenAPI were not read. Counts of codes and scenarios come from changelog and docstrings.
- The TypeScript side was read at module header, README and docstring level, plus path constants; I did not read each TypeScript function. The claim that both languages call the same routes rests on path constants (section 2 table) and the README statement; differences in sub-flows (for example the TypeScript `fetch` of a `Share`) were not traced.
- I did not run any test, generator or scenario; nothing installed.
- Whether the service really answers errors with a 2xx status (`success_problem`) is inferred from the client check, not found in `apis` code.
- Route existence in `apis` was spot-checked only for `heads` and `versions`; the other routes missing from `docs/reference.md` (`shares`, `analysis`, `derived`, `file`) are inferred from the SDK, so the reference may be stale, or they may live under paths I did not grep.
- Production usage data (which routes real users call) is out of scope here.
