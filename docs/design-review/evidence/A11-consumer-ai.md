# A11: consumer evidence, the `ai` repo

Source: `/home/user/developmentfinanceobservatory/ai` (read-only shallow clone). All `path:line` references are relative to that root unless they start with `apis:`. "Read" means I opened the code; "inferred" is marked.

## 1. Purpose

The ai repo is the largest and most demanding consumer of the apis service. It holds the agent harness for the DFO Studio chat-and-canvas workspace, and three MCP servers (data, analysis, presentation) that wrap the apis surfaces for an LLM. The harness runs the three servers in its own process and serves them to outside MCP clients through one combined server at `/mcp/` (`docs/architecture.md`, "Harness-to-MCP traffic"). Almost everything in the repo that is not agent prompting exists to make the apis HTTP API usable by a model: retry and deadline logic, a second copy of the frame store, response digests, refusal translation, and a ledger that stops the model from starting the same mint twice.

Two framing facts. First, all call sites use the unversioned prefix `/api/...`; none uses `/api/v1`. Second, the repo pins apis' own Python package `dfo-analysis-engine` by git rev and uses it in process (section 5).

## 2. Services and packages (Q1)

Python line counts are from `wc -l` over `src/` (read).

| Member | Lines | What it is | Calls apis? |
|---|---|---|---|
| `services/harness` | 161,330 | Pydantic AI agent loop, FastAPI, SSE studio wire, plan/compile/execute pipeline, cards, the combined public MCP server `/mcp/` (`public_mcp/`: `run_steps`, `chart`, `describe`, parent middleware) | Yes, directly (refresh, stated-scope, place options, recipes) and via the child servers in process |
| `services/data-mcp` | 20,180 | Tools `search`, `get_data`, `export_data`, `describe`, `get_skill`, `sources`; the `UpstreamClient` HTTP client | Yes, Search, Datasets, Graph, Skills |
| `services/analysis-mcp` | 13,055 | Nine verbs (`aggregate`, `compare`, `growth`, `rank`, `share_of`, `join`, `filter`, `sum_of`, `quotient_of`) and `resolve_anchor`; a `RunnerClient` | Yes, Datasets analysis routes |
| `services/presentation-mcp` | 7,455 | Component authoring, `describe_frame`, `describe_component`, chart render worker | Yes, Presentation, plus refresh through `LiveApisClient` |
| `packages/common` | 12,796 | Settings, telemetry, the materialisation (frame) store, shared `LiveApisClient`, refusal grammar, moves (the `Next:` line) | Yes (`common/apis/client.py`) |
| `packages/testkit` | 2,767 | Test fakes | No |
| `evals/` | not counted | Planner and studio evals; `evals/src/evals/planner_entry/live_surface.py:92` reads a live dev apis | Yes, dev apis, by hand |
| `deploy/` | n/a | Dockerfile, `release_pair_check.py`, recipe gate | Calls dev apis in a release check (`deploy/README.md`, "Release pairing check") |

Public MCP tools named in the brief: the combined server lists `search`, `get_data`, `run_steps`, `chart`, `export_data`, `describe`, `get_skill`. The analysis verbs and `sources` are not listed publicly: verbs run as `run_steps` ops (`services/analysis-mcp/README.md`, "The combined server at `/mcp/` lists none of this server's tools"), `sources` is folded into `describe` with `ref: "sources"` (`services/harness/src/harness/public_mcp/tools/describe.py:3-30`). `docs/architecture.md` says the three services were consolidated into one Cloud Run service for min-instance cost, cold starts and "no network hops", and are called in process.

Other agent services: the harness holds a planner agent and an orchestrator agent (`services/harness/src/harness/agents/`). They reach apis only through the MCP servers' in-process surface, except the direct `LiveApisClient` uses below.

## 3. API route inventory: what the repo calls (Q3)

Route forms are as the repo sends them. "Call site" is where the request is built.

| Surface | Route | Call site | Used by |
|---|---|---|---|
| Search | `POST /api/search/resolve` | `services/data-mcp/src/data_mcp/search/tool.py:495` | `search` tool |
| Search | `POST /api/search/stated-scope` | `packages/common/src/common/apis/client.py:483` (caller `services/harness/src/harness/pipeline/stated_scope.py:216`) | harness planner, reads the scope the user's words state |
| Search | `POST /api/search/options` | `packages/common/src/common/apis/client.py:519` (caller `services/harness/src/harness/cards/units/place_options.py:195`) | card place offers |
| Search | `GET /api/search/capabilities` | `packages/common/src/common/apis/client.py:463` (callers `stated_scope.py:239`, `place_options.py:226`) | door liveness |
| Search | `GET /api/search/catalogue` | `services/data-mcp/src/data_mcp/upstream/catalogue_counts.py:79` | `search` digest, what DFO holds |
| Datasets | `POST /api/datasets` (mint) | `services/data-mcp/src/data_mcp/get_data/mint.py:1295` | `get_data` |
| Datasets | `POST /api/datasets/register` | `services/data-mcp/src/data_mcp/definitions/registration.py:65` | `get_data` re-mint, `search` |
| Datasets | `GET /api/datasets/{id}/{cv}` | `services/data-mcp/src/data_mcp/frames/stat_var_list.py:97`, `services/data-mcp/src/data_mcp/export/artifact_resource.py:355`, `services/harness/src/harness/public_mcp/tools/steps/macros.py:137-168` | artifact link lookup, StatVar list read back |
| Datasets | `GET /api/datasets/{id}/{cv}/description` | `services/data-mcp/src/data_mcp/upstream/version_description.py:156` | `get_data` digest |
| Datasets | `GET /api/datasets/{id}/{cv}/definition` | `packages/common/src/common/apis/client.py:341` | harness |
| Datasets | `GET /api/datasets/{id}/versions` | `packages/common/src/common/apis/client.py:363` (caller `studio/refresh.py:798`) | live refresh |
| Datasets | `GET /api/datasets/{id}/renderings/{frame_version}` | `packages/common/src/common/apis/client.py:394` (caller `common/materialisation/records/record_lookup.py:281`) | naming a frame minted with options |
| Datasets | `GET /api/datasets/frames/{id}/{cv}/recipe` | `packages/common/src/common/apis/client.py:209` | live refresh, `recipe_replay.py:828` |
| Datasets | `GET /api/datasets/recipes/replays/{key}` | `packages/common/src/common/apis/client.py:225` | live refresh |
| Datasets | `POST /api/datasets/frames/refresh` | `packages/common/src/common/apis/client.py:247` | live refresh, presentation rebuild |
| Datasets | `GET /api/datasets/operations/{operation_id}` | `services/data-mcp/src/data_mcp/upstream/operations.py:51,187` | poll of a 202 mint |
| Datasets | `POST /api/datasets/exports` | `services/data-mcp/src/data_mcp/export/tool.py:75,314` | `export_data` |
| Datasets | `GET /api/datasets/capabilities` | `services/data-mcp/src/data_mcp/get_data/tool.py:70,101`; `packages/common/src/common/apis/client.py:110` | breakdown check; execution identity |
| Datasets | `POST /api/datasets/analysis` | `services/analysis-mcp/src/analysis_mcp/runner/client.py:667` | every verb (`run_steps`) |
| Datasets | `POST /api/datasets/analysis/anchor` | `services/analysis-mcp/src/analysis_mcp/runner/client.py:824` | `resolve_anchor` |
| Datasets | `GET /api/datasets/derived/{id}/{cv}` and `/file?format=parquet&bundle=false` | `services/analysis-mcp/src/analysis_mcp/runner/derived.py:23-26,176,197` | read back derived frames |
| Datasets | artifact link GET (302 to signed URL) | `services/data-mcp/src/data_mcp/upstream/client.py:315` (`stream_link`), `services/data-mcp/src/data_mcp/frames/fetch.py` | Parquet download |
| Graph | `POST /api/graph/resolve` | `services/data-mcp/src/data_mcp/upstream/resolution.py:235` | `get_data` entity names |
| Graph | `POST /api/graph/nodes` | `services/data-mcp/src/data_mcp/upstream/nodes.py:108`; `services/analysis-mcp/src/analysis_mcp/runner/derived.py:148` | `describe`, labels |
| Graph | `GET /api/graph/sources` | `services/data-mcp/src/data_mcp/sources/named.py:34` | `sources` |
| Graph | `GET /api/graph/documentation/{dcid}` | `services/data-mcp/src/data_mcp/sources/named.py:299` | `sources` with ref |
| Presentation | `POST /api/presentation/components` | `services/presentation-mcp/src/presentation_mcp/assembler/client.py:494` | `chart` create |
| Presentation | `PATCH /api/presentation/components/{id}` | `.../assembler/client.py:520` | `chart` revise |
| Presentation | `GET /api/presentation/components/{id}` | `.../assembler/client.py:667`; `packages/common/src/common/apis/client.py:418` | `describe_component`, refresh |
| Presentation | `GET /api/presentation/frames/{id}/{cv}` and `/frames/{id}` | `.../assembler/client.py:575-639` | `describe_frame`, `chart` |
| Presentation | `GET /api/presentation/release` | `.../assembler/client.py:684` | startup; retry-mode table |
| Presentation | `POST .../components/{id}/revisions/{rev}/render` and `GET .../render/data` | `packages/common/src/common/apis/client.py:275,306` | live refresh |
| Skills | `GET /api/skills` | `services/data-mcp/src/data_mcp/skills/client.py:460` | skills extension list |
| Skills | `GET /api/skills/{id}` | `.../skills/client.py:475` | `get_skill` |
| Skills | `GET /api/skills/{id}/resources/{path}` | `.../skills/client.py:490` | `get_skill` with path |
| Skills / Graph / Datasets | `GET .../healthz`, `.../capabilities` as a probe | `services/data-mcp/src/data_mcp/upstream/client.py:117-125,674-709` | telling an unmounted surface from a missing id |

Routes the repo never calls (read: no call site found by grep for each path):

- Search: `GET /api/search/healthz`, `GET /api/search/json-schema`.
- Datasets: `GET /api/datasets/{id}` (latest manifest), `POST .../{cv}/pin`, `GET /api/datasets/exports/{export_id}` (handed to the user as a link, the website's gateway calls it), `GET .../files/{digest}` (reached only through manifest links), `GET /api/datasets/healthz`, `/json-schema`.
- Graph: `GET /api/graph/node/{dcid}`, `/node/{dcid}/members`, `/roots`, `/variables`, `/variables/table`, `/schema`, `/schema/terms`, `/schema/terms/un_system`, `/schema/usage*`, `/schema/node/{dcid}`, `/schema/search`, `POST /schema/check`, `/json-schema`, `/healthz`, `/capabilities` (the last two only as probes). The repo reads graph nodes through the batch `POST /nodes` only.
- Presentation: `GET /api/presentation/healthz`, `/capabilities`.
- Skills: `GET /api/skills/healthz` is a probe only.
- `GET /codes/{code}` is never called. The repo instead imports the registry as a package (`dfo_spec_kit.registry`, section 5).

## 4. MCP tool table (Q2)

"Thin" means argument checking plus one call. All the tools are heavy; the table says where the weight sits.

| Tool | What it does for the model | apis routes, in order | Logic between tool and API |
|---|---|---|---|
| `search` | Turns a data question, split into parts, into dataset definitions each with a `spec_id`, and says what exists, what is ambiguous, what has no data | `POST /api/search/resolve`; then stores every returned definition in a local definition store (GCS or memory); `GET /api/search/catalogue` for counts | Heavy. Builds the wire body from a model-friendly grammar (`search/tool.py:290-305`), registers definitions locally (`_register_definitions`), validates the envelope kind, renders a 973-line text digest (`search/digest.py`), a small structured answer under 1 KB (`search/answer.py`), lists skills to load. Whole upstream envelope rides in `_meta` for the harness |
| `get_data` | Fetches one dataset as a frame held server-side and returns a summary: coverage, source, per series first/latest/min/max/change, and a frame reference pair | (`GET /api/datasets/capabilities` only if `breakdown`) -> `POST /api/graph/resolve` for entity names -> `POST /api/datasets` (mint; 200 or 202) -> `GET /api/datasets/operations/{id}` polled -> `GET /api/datasets/{id}/{cv}` (link lookup) -> artifact GET (Parquet) -> series-statistics artifact GET -> `GET .../description` -> `POST /api/graph/nodes` for labels | Very heavy (about 5,000 lines: `get_data/` 3,138, `frames/` 2,485 incl. register, parse, fetch, statistics). Local definition read, entity resolution, deadline budgeting, mint ledger, poll loop, Parquet download, digest verification, local `Frame` decode, store write, statistics computation and digest rendering |
| `run_steps` | Checks a whole plan of ops then runs it in dependency order; the only way outside clients reach analysis verbs, and charts | per step `POST /api/datasets/analysis` (verbs); `POST /api/datasets/analysis/anchor`; presentation routes for chart steps | Heavy. `public_mcp/tools/steps/*` 2,762 lines: plan validation before any run, dependency scheduling at `CONCURRENCY`, per-step state (`ok/refused/skipped/not_run`), write tracking `may_have_written`, resend ids, a `Next:` line per frame |
| `chart` | Draws a chart or table the user sees | `GET /api/presentation/frames/...` -> `POST /api/presentation/components` -> `PATCH` on revise; render worker local | Heavy. `public_mcp/tools/chart/*` 2,843 lines; local PNG render worker (`presentation_mcp/tools.py:405`) |
| `export_data` | Gives a link to a file of every row | `POST /api/datasets/exports` (caller named in headers; spends a daily allowance) | Medium. Maps a frame pair held under a locally derived name back to the dataset version apis stored (`export/tool.py:22-35`); refuses early from local records |
| `describe` | Explains any id a result printed, or an operation | `POST /api/graph/nodes` (graph ids); `GET /api/graph/sources` / `documentation/{dcid}` (sources); `GET /api/skills*` (skill:); presentation frame/component reads | Dispatcher by id prefix (`public_mcp/tools/describe.py:3-30`); five child tools behind one |
| `get_skill` | Loads the "dfo" guide or a source skill a search result names | `GET /api/skills/{id}`; `GET .../resources/{path}` | Medium. Pages files at 32,000 chars with a sha256 digest continuation (`skills/client.py:70`), maps refusals, probes `/api/skills/healthz` on a 404 |

## 5. Compensation code (Q4, the main section)

Each item: location, what it compensates for, what a better API would do.

### 5.1 Multi-call orchestration around one logical read

- `get_data` is one tool and 9 apis calls (table above). Compensates for: "get me this series" needing resolve (names) -> mint -> poll -> link lookup -> download -> verify -> statistics -> description -> labels, each a separate route with its own failure modes. Better API: one `GET`/`POST` that returns a self-describing frame (manifest, summary statistics, labels, provenance and a download link inline), with an async-operation resource only for the slow case.
- Entity names resolved by a separate graph call before the mint: `services/data-mcp/src/data_mcp/get_data/tool.py:182-270`, `.../upstream/resolution.py:229-240`. The mint takes dcids, not names. Better: the mint (or the frame resource) accepts names or refs and returns what they resolved to.
- Artifact link lookup then download as two requests: `services/data-mcp/src/data_mcp/frames/register.py:490-500` imports `artifact_link_by_rendering` "here for the reason"; the mint response "does not" list the canonical rendering, "The snapshot route lists it" (`register.py:115-118`). Better: mint response lists every artifact and its link.
- A third read for the StatVar list: the result drops `trace.resolved_stat_vars` so it stays under one SSE event, then re-reads it off `GET /api/datasets/{id}/{cv}` for the harness (`services/data-mcp/src/data_mcp/frames/stat_var_list.py:1-20`: "about 220 bytes each"; "No model ever reads the list"). Better: a paginated or opt-in sub-resource.

### 5.2 Polling

- Operation poll loop: `services/data-mcp/src/data_mcp/upstream/operations.py:46-250`. A 202 names `retry_after_ms` only on the first response; polls after that carry none, so "every poll after the first falls back to this fixed interval" of 2 s (`settings.py:123-128`, `operation_poll_interval_s` at `settings.py:185`). The client parses and deliberately never uses the `poll` URL (`operations.py:69-75`) so a server-supplied string cannot become a request target. Polling is also clamped to what remains of the call deadline and reports progress every 10 s (`operations.py:55-58`). Better: a `Retry-After` header on every poll answer; a `Location`; server-side wait (long poll or SSE) so the client holds one request; typed progress.
- `refresh_frame` returns `current | moved | pending` with `retry_after_s` and the client branches on `status` (`packages/common/src/common/apis/client.py:247-270`). Same pattern: the caller owns the wait.
- Early mints: `services/harness/src/harness/pipeline/early_mint.py:1-40` fires `get_data` when a card is offered, "so apis has the frame, or is building it, by the time the run asks again". It sends header `X-DFO-Mint-Admission: background` (`data-mcp/.../get_data/admission.py:50`) so apis declines it when busy. The ai service's CPU is "throttled once a request ends", so the response waits (`settle`, `settle_s`) for the POST to be written. Compensates for: no cheap "prepare / warm this frame" call and no way to submit work and be told later. Better: a first-class prefetch or async-job submit that returns an id at once and a completion notification.

### 5.3 Retries, timeouts and deadlines

- Four independent HTTP clients, each with its own retry loop, jittered backoff, auth hook, problem-body parser and span code:
  - `services/data-mcp/src/data_mcp/upstream/client.py` (709 lines; docstring: "one retry loop bounded by wall-clock").
  - `packages/common/src/common/apis/client.py` (639 lines, `LiveApisClient`, `_send` at 449 area).
  - `services/presentation-mcp/src/presentation_mcp/assembler/client.py` (1,071 lines; docstring line 3: "Copies `data_mcp.upstream.client.UpstreamClient`'s shape").
  - `services/analysis-mcp/src/analysis_mcp/runner/derived.py:30-80` (`RunnerClient`) plus `packages/common/src/common/apis/derived_replay.py`.
  Compensates for: no shared client. Better: a generated or SDK client that every consumer uses (the repo has the `sdk` consumer; this repo does not use it), and a conformance-tested retry contract.
- Retry decision depends on a `retryable` flag and a code list the client hard-codes: `NON_RETRYABLE_CODES = {upstream_version_changed, operation_failed}` ("Codes that reproduce identically on retry, whatever `retryable` the body carries", `data-mcp/.../upstream/client.py:128-135`). So apis marks `retryable: true` on a 503 that retrying cannot fix. Better: `retryable` and `retry_mode` that are true to the semantics, and `Retry-After`.
- `retryable` is also the test for "is this an apis problem document at all": `packages/common/src/common/http.py:9-33` accepts a body only if `retryable` is a real bool, to tell apis from "a proxy's `{"error": "unavailable"}`". Fallback when no problem parsed: retry only 502, 503, 504 (`upstream/client.py:137-139`). Better: problem `type` URIs and `Content-Type: application/problem+json` that clients can rely on (the code ignores `Content-Type`, `http.py:10`).
- Mint is never retried (`retry=False`, `mint.py:1301`) because "a timed-out mint upstream refuses cancellation and holds one of four concurrency permits until it finishes" (`upstream/client.py:404-407`). Better: idempotency keys on mint so a repeat joins the running job (the repo rebuilt that join client-side, 5.6).
- Wall-clock budgets layered across services: apis search safety net 45 s (`settings.py:59`); `upstream_read_timeout_s` 50 s, connect 5 s, retry budget 120 s, 3 attempts (`settings.py:169-173`); mint POST 125 s because apis' synchronous mint timeout is 120 s (`deadline.py:22,97-105`); `get_data_deadline_s` 165 s under the harness's 180 s `call_timeout_s` (`harness/.../pipeline/surface/capabilities.py:199`); `search` budget under the harness's 60 s (`capabilities.py:159`, `search/tool.py:64-68`); outside callers 45 s limit minus 3 s margin = 42 s (`packages/common/src/common/service/call_limit.py:22,26`), divided into pre-mint 25 s, mint 32 s, post-mint 10 s (`deadline.py:130-140`). One whole `CallBudget` class (`deadline.py:48-95`) apportions a deadline between phases. Better: a published latency contract and a server-side `Prefer: wait=N` / deadline header so apis does the apportioning.
- Surface probe to classify a 404: `upstream/client.py:625-709`. Datasets, Graph and Skills mount behind env flags and answer `not_found` on every path when unmounted, so on a 404 the client GETs `/capabilities` or `/healthz` to tell "surface missing" from "unknown id" (`GATED_PREFIXES`, `client.py:117-125`; 5 s probe timeout; epoch and lock to avoid probe storms). Better: a distinct code (`surface_unavailable`) and status for an unmounted surface; or no optional surfaces.

### 5.4 Reshaping and trimming responses for tokens

- Digest rendering: every tool turns structured responses into a model text digest and drops the structure. Examples: `search/digest.py` (973 lines), `get_data/digest.py` (972), `statistics_digest.py` (465), `describe/digest.py`, `analysis_mcp/digest/shared.py` (1,071), `analysis_mcp/summary/models.py` (1,043). The combined server removes structured content from successful results entirely (`harness/.../public_mcp/server/middleware.py:63-110`: "without `structuredContent`, with only the `_meta` keys whose audience is the host"); `get_data/mint.py:807-811`: "the combined server drops structured content from a successful result, so the digest must stand alone for an outside model". Better: the API returns a stable `summary` object (headline, coverage, per-series stats, caveats, provenance) in a size-bounded form that a model can read directly, alongside the full data.
- Per-series statistics computed from a separate Parquet artifact: `get_data` downloads `series-statistics/1` (`frames/series_statistics.py:1-40`), checks its digest and schema, then renders a digest of "at most" N series. A row costs about 7.4 KiB as models and 0.3 KiB as Arrow at 25,000 series, so the repo keeps Arrow. Better: summary served as JSON with a cap and `next` link.
- Text caps: `RESULT_CAP_CHARS` 32,000 for the sources catalogue (`data-mcp/README.md`, `sources`), 32,000-char pages for skills with digest continuation (`skills/client.py:70`), descriptions cut at 240 chars; a digest "stays under a kilobyte for a single-part answer" (`data-mcp/README.md`, `search`). A per-status character budget baseline is committed and fails CI on growth (`docs/development.md`, "Committed baselines": `digest_baseline.json`). Better: server-side field selection and size caps (`fields=`, `max_chars=`), tested in apis.
- Echoed text sanitising: `packages/common/src/common/mcp/echoed_text.py` (`truncate_value`, `quoted_value`, `\uXXXX` escape of controls) so data text in the digest cannot inject instructions. Better: apis marks free-text fields and returns them already bounded.
- Result bounding for SSE: `data_mcp/refusals/result_bound.py`, `frames/stat_var_list.py:1-20` ("would grow the result past what one server-sent event can carry").
- Rows never reach the model: "The rows stay on the server" (MCP server instructions for DFO). The frame is held server-side and addressed by `{spec_id, content_version}`; see 5.6.

### 5.5 Vocabulary compensation

See section 8. Code: `packages/common/src/common/reading/role_nouns.py:1-40` (apis states a `noun` per coverage dimension and it wins, otherwise the repo maps `creditor`, `debtor`, origin to "provider", destination to "recipient"); `reading/figures.py` (812 lines) and `breakdown_labels.py` render units and labels in words (`SDG_CU_USD_M` to "current prices, US dollars, millions", `data-mcp/README.md`, `get_data`); `search/digest.py:757` "words, because the code itself means nothing to a model".

### 5.6 State the MCP server keeps between tool calls

- Frames held server-side: `packages/common/src/common/materialisation/stores/gcs.py:1-40`. A GCS bucket keyed `frames/v5/{spec_id}/{content_version}.parquet`, insert-only, content-addressed, with sha256, row count and footer checks on read. The model carries only a `{spec_id, content_version}` pair. Compensates for: apis has its own artifact tier (working and pinned) and its own derived-frame store, yet the ai repo keeps a second copy in its own bucket so analysis verbs and charts can address a frame the model fetched. The retention rule is owned elsewhere ("that rule ... is provisioned in `infra`", `data-mcp/src/data_mcp/settings.py:80-90`). Better: apis owns frames and sessions; one frame id is valid in every call.
- The frame is named differently from apis' own pair. `get_data` with options (`place_types`, `breakdown`, `without_party_totals`, column selection) yields a frame "held under a pair of its own, which dfo-apis never stored" (`get_data/mint.py:735-737`, `frames/register.py:1-30`, `export/tool.py:22-30`). `frame_ref_for_options` derives a new `content_version` from the options and the artifact digest locally (`common/materialisation/frame_name.py`). The repo then keeps a "mint record" beside the frame so a later call can map back to the apis version: `common/materialisation/records/mint_record.py`; `record_lookup.py:281` calls `GET .../renderings/{frame_version}` when the local record is missing. Better: apis names a rendering with a stable id and accepts it in export, analysis and presentation.
- Definition store: `data_mcp/definitions/` (`gcs.py`, `memory.py`, `holder.py`, `caching.py`). `search` mints definitions in apis' response; data-mcp stores them locally and `get_data` re-sends the full definition as a sidecar (`mint.py:1400-1406`, "`mint_spec_id` is free to serve straight from its own registry on a hit"). Local store expires at 30 days while apis' registry "rows are never deleted" (`mint.py:322-326`). With several instances and no bucket, "every other instance refuses `get_data` with `definition_not_held` for an id this instance minted" (`docs/development.md`, "Definition store in deployment"). `POST /api/datasets/register` is called to push definitions up (`registration.py:65`). Better: apis persists a definition on resolve, and `spec_id` is resolvable by apis for ever; the MCP server holds no definition state.
- Anchor records for rolling periods, stored in the same store (`analysis_mcp/runner/client.py:815-830`, `common/materialisation/records/anchor_record.py`).
- Conversation state in Postgres for the harness (`services/harness/src/harness/turn/conversation/store/`). Not an apis concern; noted for section 10 (Ultimate needs).
- A mint ledger: `services/data-mcp/src/data_mcp/get_data/ledger.py` (288 lines). Because apis "runs a synchronous mint for up to 120 s whether or not its client is still waiting", "a caller that repeats the call every few seconds starts a new mint each time", so the repo holds one slot per open POST for 120 s plus a margin, joins a repeat call to the open POST, limits `external_mint_concurrency` (default 1) and `external_mint_waiters` (4) per process, and waits at most 5 s for a slot (`mint.py:150-160`, `settings.py:137-157`). It sized the wait from measurement: "apis' mint door answers in 0.65 s at the median and 4.4 s at the 95th percentile, and 15 of 13,090 mint calls ran past 22 s" (`mint.py:150-153`). The ledger is per process, so N instances hold N times the cap. Better: idempotent mint with a request key and server-side single flight; server-side cancellation on client disconnect; per-caller admission in apis.
- Retry of one `get_data` over several calls: a repeat call after the refusal's 5 s "rejoins the operation and polls for about 30 s more, so an operation that takes 125 s finishes on the fourth call" (`deadline.py:118-123`). The agent repeats because the transport has a 45 s cap.

### 5.7 Error-to-message mapping

- `services/data-mcp/src/data_mcp/refusals/refusal.py` (1,603 lines), `upstream_map.py`, `analysis_mcp/errors/refusal.py`, `presentation_mcp/assembler/refusals.py`, `harness/public_mcp/ops/refusals.py` (1,628 lines). Total of roughly 5,000 lines mapping apis problem documents onto a "teaching" envelope `{code, retry_mode, message, fix}` with `retry_mode` in `correct_and_retry | do_not_retry | retry_after_delay | refresh_then_retry`.
- apis codes are re-worded per tool: `place_levels_mixed`, `compare_no_key_matched`, `sum_of_no_key_matched` are "written again from its `fix`" so messages name this service's calls (`analysis_mcp/runner/client.py:30-60`, `ToolRefusal.paired_no_key_matched`). `over_ceiling` becomes `frame_too_large`; unknown runner codes pass through and are logged. `RUNNER_CODES` is computed from `dfo_spec_kit.registry` mappings at import (`runner/client.py:100-107`). Better: apis problem documents already carry `retry_mode`, `fix` (a machine-readable next step), `message` in plain words and the code registry tells which tool-level name to use. Today apis lacks `retry_mode` in the problem body: the presentation client must read a `retry_modes` table from `GET /api/presentation/release` and "compose a retry mode" (`assembler/client.py:681-690,792-814`).
- `over_ceiling` carries no ceiling kind unless the poll's stored refusal has it: "a poll without them carries the code alone: `over_ceiling` then states no `fix.ceiling_kind` unless the cause is `parquet_size_bound`, and `facet_not_available` lists no alternatives" (`data-mcp/README.md`, `get_data`). The repo has a separate `ceiling_kind` mapping (`upstream_map.py:271`). A failed async operation returns `operation_failed` with the real code nested in `cause.code`; the client unwraps it (`README`, `get_data`; `upstream/client.py:128-135`). Better: the failed-operation problem is the same document the synchronous call would have returned.
- Unknown upstream cause: "Any unmapped cause refuses `upstream_error` with the cause as `upstream_code`".

### 5.6b Parsing and validating apis responses as untrusted

Because a body "that parsed as JSON but isn't an envelope" raised out of the tool and bypassed the refusal grammar, the code wraps every response parse (`search/tool.py:503-545` long comment about `json.JSONDecodeError` vs `UnicodeDecodeError`, `mint.py:553-566`). Every client carries mirror models of apis' schemas, for example `operations.py:60-100`: "This service's own mirror of apis' `datasets_api.schema.OperationEnvelope` ... mirrored here ... since this service and apis do not share a schema package". Better: a published OpenAPI and generated models; the repo's own `LiveApisClient` hand-parses with `isinstance` checks (`parsers.py`, `client.py:483-545`).

### 5.8 Caching

- `analysis_execution_identity` reads capabilities and keeps it for the `Cache-Control: max-age` (300 s) with a lock (`common/apis/client.py:432-461`). A deployment "deployed before it served one" is handled by returning `None`.
- Definition read cache `definition_store_cache_max_entries` (`settings.py`, `definitions/caching.py`). Place options cached with a TTL after a door apis "does not serve" (`cards/units/place_options.py:123`, `PLACE_OPTIONS_TTL_S`).
- No HTTP caching of dataset reads is used; instead frames are cached by content-addressed key in the store. Better: apis serves `ETag`/`Cache-Control: immutable` for content-versioned reads so ordinary HTTP caches do this.

### 5.9 Request shaping and privacy

- `caller` forwarding: every call carries `x-dfo-caller-principal`, `x-dfo-caller`, `x-dfo-surface: mcp`, `x-dfo-user-agent` (clipped to 256 chars), `x-dfo-mcp-client`, `x-dfo-turn` (`upstream/client.py:296-313`, `common/service/caller.py`, 419 lines). apis counts a pin allowance per caller ("spends one unit of the caller's daily pin allowance for a new file", `export/tool.py`), so the MCP server has to vouch for an end user to apis with a shared secret `DFO_CALLER_PRINCIPAL`. Better: delegated end-user auth (token exchange or signed assertion) instead of a shared secret plus free-form headers.
- ID-token auth: `common/apis/auth.py` (184 lines) mints a Cloud Run ID token per call; on redirect the client follows the 302 itself "with `headers` alone" because httpx "keeps custom headers across a redirect" and would "hand the ID token and the caller principal to the signed-URL host" (`upstream/client.py:315-340`). Better: signed links that need no custom redirect handling.
- Search conversational context sent in the body: `user_message` (last 4,000 chars) and `carried_entries` (`search/tool.py:290-305`, `settings.search_sends_conversation_context`).

### 5.10 Release coupling (a cost of the shared Python packages)

- A recipe schema cutover needs a coordinated release of apis and ai. `deploy/README.md` "Recipe schema version": "Between steps 2 and 3 the ai image still serving replays version 1 alone. It refuses the refresh of every migrated recipe as 422 `recipe_invalid`." The deploy has a recipe gate that runs an apis Cloud Run job (`JOB_DATASETS_REFERENCE_GATE`) and an `ai` image label `recipe-reader-version`. "Live references apis cannot refresh" section: a card whose frame apis serves without a recipe "answers 422 `recipe_missing` on every refresh".
- "Release pairing check": `deploy/release_pair_check.py` runs the prod ai commit against dev apis before an apis release merges, because "an apis release reaches prod before the ai release that reads it". It requires every response to carry `x-dfo-commit` equal to the release and calls search, get_data and every analysis verb. Better: a versioned API with a compatibility promise and a published consumer contract that apis tests (`tests/contract/test_client_contract.py` exists on the apis side for spec-kit).

## 6. In-process use of apis packages: duplicated or split logic (Q5)

The ai repo depends on four git-pinned packages: `dfo-analysis-engine` from the apis repo at rev `1d232cea...` (`packages/common/pyproject.toml:14,77`, `services/*/pyproject.toml`), and from spec-kit at rev `d8ffbc5b...`: `dfo-spec-kit`, `dfo-spec-kit-frame-grammar`, `dfo-spec-kit-client-contract`. `dfo-data-tools` is not imported. Import counts over non-test code: `dfo_frame_grammar` 69+34, `dfo_analysis_engine.place_type` 39, `hashed_fields` 20, `rolling` 18, `artifact` 16, `dfo_client_contract.analysis_summary` 15, `unit_refs` 8, `refusal` 7, `execution_identity` 7, `calls` 6, `dfo_spec_kit.registry` 5.

| Case | Evidence | What runs twice or splits |
|---|---|---|
| Frame content hash verified locally | `frames/register.py:1-30` ("registered only when `mint_content_version(frame_sha256=frame_sha256(frame))` is that `content_version`"); `dfo_frame_grammar` imports | apis computes a frame's `content_version`; the MCP server recomputes it from downloaded bytes to trust them. Also `frame_sha256` of every artifact against `artifact_digest` |
| Parquet decode and frame model | `frames/parse.py` (316 lines), `common/materialisation/frame_codec.py`, `frame_from_verified_parquet_bytes` | The MCP server holds a full in-process `Frame` implementation (the frame grammar) and enforces row, byte, uncompressed-size and footer ceilings that apis also enforces (`gcs.py:30-40`, `settings.max_frame_rows`) |
| Rolling-period logic | `dfo_analysis_engine.rolling` (`anchor_populations`, `canonical_populations`, `rolling_roots`) imported in `harness/.../pipeline/compilation/rolling.py:50`, `surface/frame_columns.py:50`, `cards/rolling/recipe_replay.py:105`, `cards/rolling/cards.py:182`, `graph/answer.py:37`, `analysis_mcp/runner/verbs.py:55` | The analysis runner in apis computes "latest period over the anchor roots"; the harness compiles populations in process to build the anchor request and recomputes the period when replaying a recipe (`recipe_replay.py:590-593`). `resolve_anchor` splits the rolling decision between a `POST /analysis/anchor` and local code that "checks the answer against its anchor record" (`runner/client.py` docstring) |
| Recipe identity and replay key | `harness/studio/refresh.py:95`: `from dfo_analysis_engine.recipe import replay_key, root_identity`; `studio/refresh.py:23-29` | The client computes the replay key and root identity to ask `GET /recipes/replays/{key}`, so apis' key derivation is a public algorithm the client must replicate; the two must agree on schema version (section 5.10) |
| Place-type levels | `dfo_analysis_engine.place_type` (`levels_of`, `PLACE_LEVELS`, `IDENTITY_KEY_AXES`, `kind_column`) in 40 files; `analysis-mcp/README.md:99-103` describes `place_levels_mixed` and NUTS rules | Place level logic (Country vs NUTS vs subdivision) lives in the engine and is re-used in process by `role_nouns.py`, `fetch.py`, `place_options.py` to decide frame columns, warnings and filters the API also applies |
| Op-spec schema and hashing | `dfo_analysis_engine.hashed_fields` (`HASHED_WHEN_SET`, 20 imports); `analysis_mcp/opspec/identity.py` `OP_SPEC_HASH_PREFIX`; `harness/agents/planner/README.md:592` | The planner builds model objects that carry fields with `HASHED_WHEN_SET`, so apis' hashing rules shape the harness's plan model. Plans are compiled in the harness to op-specs sent to `POST /analysis` |
| Verb engines | `dfo_analysis_engine.engine.{aggregate,rank,share_of,quotient_of,join,move_facts}` (imports at `frames/seed.py:11`, `common/apis/move_facts.py`, `frame_columns.py:474,523`) | The runner "computes" in apis, but the MCP server and harness import engine code to read what a verb "skips nulls" does, to compute "move facts" and to resolve units and facets (`trace.py:93`: `engine.common.resolve_unit_and_facets`) |
| Error code registry | `analysis_mcp/runner/client.py:100-107`: `RUNNER_CODES` from `dfo_spec_kit.registry` mappings; `dfo_spec_kit.units` | apis serves `GET /codes/{code}`; the repo reads the same registry as a package, so a code added in apis is unknown here until the rev is bumped ("A code outside it passes through too, and is logged") |
| Client contract | `dfo_client_contract.analysis_summary` (15 imports), `analysis-mcp/pyproject.toml:12,58` | Response shape of the analysis `summary` is shared as a package rather than as an OpenAPI schema |
| Mirrored response models | `upstream/operations.py:60-100` (mirror of `OperationEnvelope`, `OperationResource`), `common/apis/composite.py`, `common/apis/models.py` | Handwritten copies of apis schemas |
| Statistics schema | `frames/series_statistics.py:30-35`: "the producer's own schema (`materialise.statistics.SERIES_STATISTICS_SCHEMA` in apis' `dfo-data-tools`)" | Copied into `SERIES_STATISTICS_ARROW_SCHEMA` locally; schema agreement is by convention |

The pins make the two repos one release unit. `pyproject.toml:19` says the git-rev dependencies "are bumped by hand".

## 7. Agents as API consumers (Q6)

What an LLM agent needs that a web page or developer does not, each grounded in code the repo had to build:

1. Compact, bounded responses. Rows must not enter the context. The repo built a server-held frame plus a text digest with per-series first/latest/lowest/highest/change (MCP server instructions; `get_data/digest.py`, `statistics_digest.py`), a character budget per digest status, 32,000-char paging, and caps on lists (`stat_var_list.py`). The API serves full manifests (one entry per StatVar) and full envelopes.
2. Stable, copyable ids to cite. Every result ends with a frame line, `{spec_id, content_version}`, "the line a model copies the pair from" (`middleware.py:96-103`, `common/mcp/frame_line.py`). The repo replaced apis' names with its own when options change (5.6), which breaks stability across tools. A model must never guess an id, so a bare `spec_` id is refused where a version is needed (`run_steps` docs: "a bare `spec_` id would fetch inside the plan").
3. Self-describing errors that say what to do next. The repo built a refusal grammar `{code, message, retry_mode, fix}` with `fix` that names the exact next call: "closing line naming the exact next call, with its `offset` and `digest`" (`skills/client.py`), `entity_ambiguous` listing candidates by number with dcid, `default_facet_undefined` with issues and alternatives, `over_ceiling` with `fix.ceiling_kind` and `fix.remedy` "a sentence for the end user". These are built in the repo from apis codes (5.7).
4. Summaries with provenance. Digest lines carry coverage, source, unit in words, warnings with caps (a five-warning budget, `stat_vars_summed` rendered outside it), version description, "frame line" to cite. The model is told which skills to load for each spec (`search` digest tail).
5. Token and time budgets as first-class parameters. The agent loop has per-turn tool budgets (`harness/tools/budgets.py`, `turn/slots/budgets.py`), tool call timeouts (60 s `search`, 180 s `get_data`), a `Next:` line ordering the next moves for a goal (`public_mcp/server/next_line.py`, `common/moves/*`, third party "Jev" ranks moves within 0.4 s, `jev.py:36-40`). The API offers none of these; the MCP layer invents them.
6. Idempotent, retry-safe writes. The agent repeats calls, so create is idempotent only within one `create_component` call keyed on a write token (`run_steps` doc: "a create is idempotent only within one presentation-mcp `create_component` call, which mints the `cmw_` write token dfo-apis `write_component` keys its replay on"); `may_have_written` flags exist because a cut call leaves unknown state.
7. Predictable latency under a fixed transport cap. 45 s MCP call limit forces a mint to be spread across calls (5.6). A model cannot wait.
8. Discovery of next steps. `search` returns candidates and nearby specs; `Next:` lines propose verbs; moves are computed from the frame's columns (`common/moves/rules.py`, `apis/move_facts.py`). A human has a UI for this.
9. A vocabulary in the user's words (section 8), and answers in English whatever the question's language ("Labels return in English, whatever language the query was in", `data-mcp/README.md`, `describe`).
10. Prompt-injection safety for data text (`echoed_text.py`).

## 8. Vocabulary (Q7)

Reaches the model as is: `spec_id` (`^spec_[0-9a-f]{32}$`), `content_version`, frame pair `{spec_id, content_version}`, `ops_` (derived) and `ocv_` ids, `dcid` and `dcid:` marker (`describe` takes "dcid strings"), `provenance`, `rank`, `share_of`, `growth`, `aggregate`, `compare`, `breakdown {code_system, level}` (for example `crsPurpose`), `facets`, `window`, `scope.entities` by role, `observationAbout`, `financingProvider`, `financingRecipient`, `creditor`, `debtor`, error codes (`entity_ambiguous`, `over_ceiling`, `default_facet_undefined`, `rollup_not_summable`, `member_not_resolvable`...), `retry_mode`.

Renamed or hidden:

- StatVar is not a model word except in a few places; the model sees "indicator", "series", "variable" and "family". `search` takes `variable` and entity `text` in "the caller's own words" (`data-mcp/README.md`). The digest says what a spec measures in words: "Search's measure label, how many StatVars it holds, the axes they vary along, publisher codes... No member StatVar is named."
- Roles are renamed to `from` and `to` on the model side ("a word for where something originates resolves to 'from'", `README`, `search`) and apis names them `origin`, `destination`, `observationAbout`; the repo maps those to "provider", "recipient", "place" (`role_nouns.py:14-23`).
- Option and enrichment names are hidden. `place_types` is removed from the public `get_data` and forced on (`get_data/tool.py:73-80`, `PUBLIC_SHAPES`): the model never chooses whether to get the type columns. apis' `options.enrichment: "default"`, `options.columns`, `options.groupby` (with `levels`), `options.without_party_totals` are request fields the repo builds from `place_types`, `breakdown`, `stat_vars="sum"` (`mint.py:1400-1421`). The model's `stat_vars: "sum" | "separate"` turns into a groupby object.
- `stat_var_<code system>` columns and `dcid:<spec_id>` as the summed family ref are shown in digests as "the family's summed total".
- `open_roles` (the model says `["creditor"]` for "by creditor") is a repo word (`PUBLIC_SHAPES`, `server.py:179`).
- Door names: Search "doors" (`parsed door`, `raw-text door`, `mint door`) are apis' internal terms; some leak in comments and refusal text (`search/tool.py:50`, `catalogue_counts`), "door liveness" in `read_search_doors` (`common/apis/client.py:463`).
- Conflicting terms: "frame" (the model's handle, apis' `rendering`/`artifact`/`version`, the frame-grammar `Frame`); "mint" and "materialise" (apis) vs "fetch" (model); "spec", "definition", "identity" and "recipe" for different layers (`definition = {schema_version, spec_id, identity}`, `client.py:337-340`); "operation" (apis async job) vs "op" (analysis verb in a `run_steps` plan) vs `op:<name>` in `describe`; "snapshot", "version", "manifest", "artifact", "rendering" all name parts of one dataset read; "refresh" (apis) vs "replay" (recipe) vs "rebuild" (presentation).
- Tool-level renaming: `compare` with `operation="sum"` hands off to `sum_of`, `share_of` with `operation="quotient"` to `quotient_of` (`docs/architecture.md`, "run_steps steps"), so the public vocabulary is smaller than the apis one.

## 9. Latency (Q8)

Measurements and budgets found in comments (read):

- apis mint: "answers in 0.65 s at the median and 4.4 s at the 95th percentile, and 15 of 13,090 mint calls ran past 22 s (its `datasets.timings door=mint` lines)" (`get_data/mint.py:150-153`).
- apis synchronous mint timeout 120 s; the mint cap is 125 s (`deadline.py:22,97-105`). A client that gives up leaves the mint running "for about 90 s more" (`ledger.py:5-8`).
- apis search safety net 45 s (`settings.py:59`); `upstream_read_timeout_s` 50 s; `search` call budget between them and the harness's 60 s (`search/tool.py:64-68`).
- Entity options: "Asking for [coverage] adds up to about 1 s to a first read" (`common/apis/client.py:497-500`).
- Jev (third party) answers 0.17 s median, 0.21 s p95 (`jev.py:38-40`).
- Series statistics: a row costs about 7.4 KiB as models, 0.3 KiB as Arrow at 25,000 CRS-shaped series (`series_statistics.py:30-37`).
- Outside call cap 45 s with 3 s margin; budget split 25 s pre-mint, 32 s mint, 10 s post-mint; the statistics fetch runs only with 8 s left and ends with 3 s unspent (`deadline.py:110-140`, `mint.py:133-143`). "An operation that takes 125 s finishes on the fourth call" (`deadline.py:118-123`).
- Pre-mint wait for a mint slot: 5 s (`mint.py:150-160`); poll interval 2 s fallback (`settings.py:185`); artifact fetch budget 60 s (`settings.py:176`); artifact link GET 3 attempts at 0.5 s backoff, 30 s timeout (`frames/fetch.py:27-31`); surface probe 5 s; capabilities cached 300 s.
- The ai service's "CPU is throttled once a request ends" (`early_mint.py:27`), which forces a client to wait for a POST to be written before it can close a response.
- Evals and release checks call live dev apis by hand (`evals/README.md`; `release_pair_check.py` with `LONG_SERIES_SUMS`). No latency dashboards in this repo for apis calls beyond spans (`upstream.request`, `upstream.attempt` in `upstream/client.py:455-480`) and `datasets.timings` read from apis logs.

## 10. Complaints and workaround comments, quoted (Q9)

- "`upstream_version_changed` is a 503 with `retryable: true` ..., which #26 handles as `refresh_then_retry`. `operation_failed` is the poll route's answer for an operation that has ended: its `retryable` says whether submitting the mint again could succeed, and every further poll of the same operation returns the same problem." (`data-mcp/.../upstream/client.py:128-135`)
- "A mint over the coverage ceiling refuses `over_ceiling`... A refusal that names no kind data-mcp maps states no `fix.ceiling_kind`." and "A poll without them carries the code alone" (`data-mcp/README.md`, `get_data`)
- "apis' own poll route names a pacing interval (`retry_after_ms`) only on the initial 202 response, never on a later `pending`/`running` poll" (`settings.py:123-126`).
- "mirrored here as this module's own pydantic models rather than imported, since this service and apis do not share a schema package" (`operations.py:6-8`).
- "a timed-out mint upstream refuses cancellation and holds one of four concurrency permits until it finishes" (`upstream/client.py:404-407`); "apis does not cancel a mint whose client went away" (`mint.py:1270`).
- "The mint's own response does not [list the canonical frame rendering]. The snapshot route lists it." (`frames/register.py:115-118`).
- "apis keeps the `content_version` when it renders a rendering's cells another way and links a new artifact, so the digest makes that a new frame." (`register.py:20-24`)
- "apis marks the rendering of a file it rendered after a failed graph metadata read with `metadata: "incomplete"`. No request sends it." (`register.py:120-122`)
- "Both answer `not_found`, `retryable: false`, so a probe of the path `GATED_PREFIXES` names for the prefix is what tells them apart." (`upstream/client.py:625-640`)
- "Returns `None` unless `retryable` is present as a real bool, which is what separates an apis service problem from a proxy's `{"error": "unavailable"}` on the same status." (`common/http.py:10-15`)
- "`httpx` keeps custom headers across a redirect it follows itself, so automatic following would hand the ID token and the caller principal to the signed-URL host." (`upstream/client.py:321-325`)
- "`None` when the document has no such object, which an apis deployed before it served one answers" (`common/apis/client.py:432-436`).
- "A deployment without it serves no `breakdown`" and "A document without `groupby_level_axes` refuses `capability_unavailable`" (`get_data/tool.py:67-70`): feature detection by reading capabilities.
- "This service's own fetches of those links stay on `dfo_apis_url` and never read [`dfo_site_origin`]. ... the website proxies `/api/datasets/*` to dfo-apis with its own ID token, so a link there works for anyone who can reach the site, where dfo-apis itself answers only callers holding an ID token." (`settings.py:44-52`): two origins for one artifact.
- "The sidecar-free registry-fallback request above just missed apis' own registry too" and "the local store is per-process by default and even its GCS-backed form expires at 30 days, while the upstream registry's rows are never deleted" (`mint.py:322-326,1473-1478`).
- "Between steps 2 and 3 the ai image still serving replays version 1 alone." (`deploy/README.md`, "Recipe schema version"); "An apis release reaches prod before the ai release that reads it" (`deploy/README.md`, "Release pairing check").
- "With several instances behind one service, every other instance refuses `get_data` with `definition_not_held` for an id this instance minted" (`docs/development.md`).
- "a frame ... under a `content_version` of its own ... so callers take the frame reference from `frame_ref`" (`data-mcp/README.md`, `get_data` structured content).
- "The ai service's CPU is throttled once a request ends" (`early_mint.py:27-28`).
- Doc TODOs: `docs/guide/connect.md:252` and `docs/guide/what-you-can-ask.md:62,68,120`, "link when the generated Tools reference is published", "verify this get_data output against the public endpoint once it exists", "No recorded session calls compare yet." Not about apis, but they show the tool reference is hand-written.
- `docs/studio-contract-v1.md:936`: "an upstream/spec-kit identity gap on specific ..." (read only the fragment).

No `TODO`/`FIXME` markers about apis behaviour exist in code; the complaints are written as prose in docstrings.

## 11. The five things that most need to change (Q10)

1. One idempotent, observable async job model, in place of sync-or-202 mints. Evidence: the mint ledger (`get_data/ledger.py`, 288 lines), mint slots and waiters (`settings.py:137-157`), `retry=False` mint with the 125 s window, `joined`/`queued`/`background` outcomes, early mints (`early_mint.py`), the rule "a repeat call ... rejoins the operation ... finishes on the fourth call" (`deadline.py:118-123`), a poll with no pacing after the first answer (`operations.py:64-67`). Needs: request-key idempotency, single flight in apis, cancellation on disconnect, `Retry-After` on every poll, `Prefer: wait` long polling, completion webhook or event, and a failed operation that returns the same problem document as the sync path.
2. A frame as a first-class, stable, server-owned resource addressed by one id in every surface, so the MCP server stores nothing. Evidence: the second GCS frame store (`gcs.py`), locally derived `frame_ref_for` pairs apis "never stored" (`mint.py:735`), mint records, rendering-name lookups (`record_lookup.py:281`), anchor records, local content-hash verification (`register.py`). Needs: options (columns, groupby, enrichment, cut) produce a named rendering with a stable id that export, analysis and presentation accept; apis keeps the retention; no client-side hashing.
3. One response for "the data and its summary", agent-sized by default. Evidence: 9-call `get_data`, separate statistics Parquet fetch and parse, description read, StatVar list dropped then re-read, 32,000-char paging, digest baselines. Needs: a summary object (coverage, per-series first/latest/min/max/change, unit in words, warnings with a cap, provenance, the citation id) plus links to rows, with `fields`/size parameters; labels and units resolved in the response.
4. Problem documents that are the agent contract. Evidence: ~5,000 lines of refusal mapping, hard-coded `NON_RETRYABLE_CODES`, `retryable` as the only signal of "is this apis", `RUNNER_CODES` from an imported registry, presentation client composing retry modes from `GET /release`, `over_ceiling` without kind, a failed operation that nests the real code in `cause.code`. Needs: every error carries `type` URI, `code`, plain-language `detail`, `retry_mode`, `retry_after_s`, a machine-readable `fix` that names the next request, the same shape on sync and async paths; the codes served from `/codes`, not from an imported package.
5. A published, versioned, generated client contract in place of pinned Python packages and four hand-written clients. Evidence: `dfo-analysis-engine` and spec-kit git-rev pins in 4 `pyproject.toml` files, mirrored response models (`operations.py:60`), four retry loops, the recipe schema cutover and release pair check (`deploy/README.md`), `RUNNER_CODES` at import. Needs: OpenAPI with examples, one SDK with the retry/deadline/auth contract, replay key and recipe identity computed server-side, no client import of engine internals, a compatibility policy so apis and ai release independently.

Smaller items worth carrying into the design: remove optional-surface 404 ambiguity (`surface_unavailable`); signed artifact links that need no redirect-header handling; end-user delegated auth instead of `DFO_CALLER_PRINCIPAL` plus vouched headers; one origin for artifact links; stable names for coverage dimension nouns so `role_nouns.py` disappears.

## 12. Ultimate needs (added at the owner's request)

This section states needs without reference to today's routes or tools. The owner controls every repo, so the ai repo's current shape is evidence of friction and no constraint.

### 12.1 What an LLM agent and the person behind it are trying to get done

From the server instructions, tool docs and eval prompts, the jobs are:

1. Find out what data exists for a question in a person's words (a variable, places, a window, a source, a unit), including what does not exist and why, and what is ambiguous (which Congo, which source).
2. Get a number or series they can cite: the values, their unit and price basis, coverage, the publisher and dataset, the version, and the caveats, with a stable identifier for the exact snapshot so the figure can be reproduced or challenged later.
3. Compute over it without arithmetic by the model: rankings, totals, shares, growth, comparisons, joins, over places and periods, including "latest" periods defined relative to the data.
4. Show it: a chart or table the user sees, revised on request, and refreshed later when data moves (saved cards, live shares).
5. Take it away: a file with every row (CSV, xlsx, Parquet) under a link they can keep, within an allowance.
6. Understand it: what an id, an indicator, a source or an operation means; how DFO builds a dataset; what DFO does not hold.
7. Be guided: what to do next, in order, given the goal and the frame in hand; what to retry, when, and with what changed.
8. Do all this in a conversation of many turns, interrupted and resumed, by one or many users, with answers that are consistent across turns and across tools.

What the person needs that the agent only brokers: trust (provenance, versions, the same figure twice), speed on the order of seconds, no jargon, a way to see what was asked and approve a plan (the studio plan card and approval node), and ownership of what they saved.

### 12.2 Ideal division of labour between the HTTP API and the MCP server

Principle: the API owns the domain (data, identity, computation, state, validation, refusals, summaries). The MCP server owns only the model-facing surface (tool shapes, wording, token shaping, call-sequence hints) and adds no domain state or domain computation. The harness owns the conversation (plans, approvals, turn state).

Logic now in the ai repo that belongs in the API:

- Entity resolution on the way into a read (names to refs). `get_data/tool.py:182-270`.
- Definition persistence and lookup for `spec_id`s that search minted (`data_mcp/definitions/*`, `registration.py`).
- Frame naming and storage for options-selected renderings, frame retention, frame integrity and row ceilings (`frame_name.py`, `gcs.py`, `register.py`).
- Verification of content hashes, Parquet decode and series-statistics decode: the client should never need the frame grammar to trust a response.
- The summary: per-series first/latest/min/max/change, unit-in-words, coverage lines, warnings, version description, family-sum acknowledgement (`statistics_digest.py`, `digest.py`, `common/reading/figures.py`). The API should return a structured, bounded summary. Rendering that structure to prose may stay in the MCP layer, since wording for a model is a client concern, but the facts (and a default text rendering) should be served.
- Idempotency, single flight, mint admission and cancellation (`ledger.py`, `admission.py`, `early_mint.py`).
- Rolling-period resolution and recipe replay key/identity (`dfo_analysis_engine.rolling`, `recipe.replay_key`), and place-level rules used to build requests.
- The refusal taxonomy: `retry_mode`, `fix`, plain-language detail, `ceiling_kind`, nested cause (`refusals/*`, ~5,000 lines).
- Roles, nouns and unit words for coverage dimensions (`role_nouns.py`, `figures.py`), already partly served as `noun`.
- Per-end-user admission (daily allowance) via delegated identity (`caller.py`).
- Move facts and next-step candidates (`common/apis/move_facts.py`, `common/moves/rules.py`): which operations a frame admits is a property of the frame and belongs where the columns are known.

Logic now in apis that probably belongs in the MCP layer (inferred from consumer evidence, to be checked against the apis slices):

- Model-grammar translation of search input (`parts`, `members`, `open_roles`, role words "from/to", time phrases). The parsed door's `time_text_not_parsed`/`role_text_not_recognised` warnings exist to coach a grammar for a model; the API should take structured input and a separate "natural language" front door can live in the MCP layer or a clearly separate service.
- Anything whose output is a sentence for an end user (`fix.remedy`, the "teaching" messages, search-digest wording). The API should give codes and structured fix data; wording is the client's.
- The "raw-text door" of Search (`search/tool.py` refuses `kind` other than `resolution`, so the ai repo never calls it) if it is for chat clients.
- Skills (guide text for a model, 32,000-char paging). It is a content service and agent-specific; it could be served by the MCP server or by a content store, with the API holding only the data surfaces. The repo already generates a skill from a template (`public_mcp/skill/generate.py`, `serve.py`).
- Presentation components and chart render for a specific front end (the `chart` tool, render worker). Whether this is part of the data API or a separate authoring service is a design decision. The consumer evidence: the chart tool needs the frame and a component write; it already runs a render worker in the MCP process (`presentation_mcp/tools.py:405`).

MCP server shape. The evidence argues for a thin layer over the API, in the same deployment unit or the same repo as the API, with no domain state. Reasons: (a) the repo's own history merged three services into one process for cost and cold starts, so no one wants a separate network hop, yet it kept a second state store; (b) release coupling (5.10, section 6) is the dominant operational pain and disappears if the MCP layer is built from the API's own schema; (c) the model-facing wording needs fast iteration (`digest_baseline.json`) and can live behind a stable API. Options to put to the owner: (1) MCP served by the API service itself, as one more surface over the same handlers, in process, with the API's own types (no mirrored models, no HTTP between); (2) a separate thin service generated from the OpenAPI with hand-written digests; (3) keep the harness hosting it. Option 1 removes the four HTTP clients and the surface probe; option 2 keeps independent release of wording but needs the generated client and a versioned contract. In either, the harness (agent loop, plans, approvals, SSE) remains separate and consumes the same MCP or the API.

### 12.3 Server-side state the MCP server keeps today, and who should own it

| State | Where | Should the API own it? |
|---|---|---|
| Frames (rows) held by `{spec_id, content_version}` | GCS `frames/v5/...` (`gcs.py`) | Yes. One frame id valid across tools; API retention policy; no second copy |
| Rendering names and mint records | store plus `GET .../renderings` fallback | Yes. Every rendering has a server-assigned id |
| Search definitions (`spec_id` to definition) | `data_mcp/definitions` (GCS or memory, 30-day expiry) | Yes. Resolve persists; `spec_id` resolves for ever |
| Anchor records (rolling period decisions) | same store | Yes, or eliminate: the runner returns the resolved period inside the derived frame |
| Mint ledger, open POSTs, waiters | process memory (`ledger.py`, `_open_post_for`) | Yes, as server-side idempotency and single flight; the MCP layer holds nothing |
| Recipes and replay | apis holds recipes; harness computes keys | Yes, entirely, including the key |
| Conversation: plan, approvals, history, turn slots, cards | Postgres in harness (`turn/conversation/store`) | No. This is the agent's session, not the data API's. The API might offer saved-card and live-share resources (it already stores components and recipes), which the harness references |
| Per-turn tool budgets and counters | harness (`tools/budgets.py`) | No (agent policy) |
| Caller allowance (pin/export) | apis, keyed by header | API, keyed by delegated end-user identity |
| Skill read logs, request logs | MCP | MCP (telemetry) |

A session concept for the API (a named working set of frames and a ledger of what a conversation has used) could replace the per-process stores, so that a repeated call from a stateless MCP front end lands on the same state on any instance. The evidence for that is the "every other instance refuses `get_data` with `definition_not_held`" note and the per-process ledger.

### 12.4 Things the ai repo does only because of how the API happens to work

- The mint ledger, background admission header, early mint and "settle" wait: a result of non-idempotent, non-cancellable, CPU-bound mints (5.2, 5.6).
- Surface probe on 404: result of env-flag mounting and ambiguous `not_found` (5.3).
- Local content-hash verification and a second store: result of artifacts being addressed by a hash the client must recompute, and of options-selected renderings having no server name (5.6, section 6).
- Rendering of `retry_mode` from `GET /release` and the `retryable`-based "is this apis" test: result of problem bodies that lack a stable type and mode.
- `operation_failed` unwrapping, `ceiling_kind` re-derivation: result of async failures not carrying the sync problem.
- Mirrored schema models and pinned git-rev packages: result of no published schema and of engine code leaking as client logic (rolling, replay key, place levels).
- Redirect handling to avoid forwarding tokens: result of signed links reached through an authenticated redirect.
- Forcing `place_types` on and hiding the option: result of an option the model should never need to choose.
- Splitting one dataset read across link lookup, artifact, statistics, description and labels: result of the mint response not being self-contained.
- Four HTTP clients: result of having no first-party SDK usable from this repo.
- Gating deploys on an apis maintenance job (recipe gate) and a pair check against dev apis: result of a persistent recipe format shared between repos with no versioned contract.
- The 45 s outside-call cap and its three-phase budget: a transport property, but it forces multi-call jobs only because the API has no async-submit-and-notify.
- `dfo_site_origin` vs `dfo_apis_url` for artifact links: result of the website gateway proxying the API with its own token.

## 13. Concepts and vocabulary table (template section 3)

See section 8. Additional definitions the repo uses: "mint" (apis materialises a dataset version), "operation" (async mint with `op_<sha256>` id), "frame" (the held rows addressed by pair), "recipe" (stored description to recompute a derived frame), "replay" (apis recomputes from a recipe at current versions), "anchor" (the resolved latest period of a rolling call), "refusal" (the tool-level error envelope), "move" (a next-step candidate), "digest" (text a model reads), "skill" (guide bundle served by apis).

## 14. Patterns worth keeping (template section 6)

- RFC 9457 problem bodies with `code`, `retryable`, `trace_id`, `capability_version` that the client parses (`upstream/client.py:145-160`): a good base; the gaps above are about completeness, not form.
- Content-addressed snapshots with `{spec_id, content_version}`: the repo relies on it for caching, integrity and citation (`gcs.py:1-12`).
- `capabilities` documents with feature fields (`groupby_level_axes`, `analysis_execution_identity`) and `Cache-Control: max-age`: clients use them for detection (`get_data/tool.py:67`, `common/apis/client.py:432`).
- `x-dfo-commit` on every response, used to pin a release pair (`deploy/README.md`).
- Batch reads with stated limits (`POST /graph/nodes` up to 50, `/graph/resolve` `texts` chunked, `stated-scope` up to 64): the repo chunks and gathers them (`nodes.py:100-115`, `resolution.py:228-245`).
- 302 to a short-lived signed URL for downloads, with a stable path.
- Stable artifact digests (`artifact_digest`) that let a client verify bytes.
- A code registry (`dfo_spec_kit.registry`) mapping codes to endpoints and channels.

## 15. Not verified

- I did not read every file; the repo has 2,422 files and about 215,000 lines of Python in `src/`. Route call sites were found by grepping path strings and constants; a route built dynamically elsewhere could be missed. The "never calls" list is therefore high confidence but not exhaustive.
- Line numbers for `common/apis/client.py:449` (`_send`) and some range references (for example `get_data/` and `frames/` line totals) come from `wc -l` and a partial read, not a full read of each file.
- I did not open `evals/` code beyond one reference, the website's calls into the harness, `harness/studio/*` beyond the refresh call sites, the `chart` tool body, or tests. The behaviour of Jev (third-party ranking service) is from its module docstring only.
- Whether apis today serves `Retry-After` on poll responses, or `retry_mode` in problem bodies, was not checked against the apis repo; the claims are what this repo's comments say. Same for "apis keeps running the mint after the client leaves".
- Production usage figures (latency percentiles beyond the quoted comment numbers) were not available.
- `docs/studio-contract-v1.md:936` quote was cut mid-sentence in my read.
