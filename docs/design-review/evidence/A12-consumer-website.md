# A12: consumer evidence, the website and its gateway

Clone read: `/home/user/developmentfinanceobservatory/website` (HEAD `1a1aab3`). All paths below are relative to it unless prefixed `apis:`. "Read" means I opened the lines; "inferred" is marked. The website is large (1,667 files); I read the gateway (`src/lib/proxy/*`, `src/app/api/**`, `next.config.ts`, `src/proxy.ts`, `src/lib/apisAuth.ts`), the search client (`src/lib/search/*`), the Graph Explorer loaders, the share and Library code paths and `db/schema.ts` closely, and sampled the rest by grep.

## 1. Purpose

The website (developmentfinance.org) is a Next.js 16 app on Cloud Run. It is three things at once:

1. The public product: Data search (`/data`), Graph Explorer, Sources pages, Library, docs, roadmap, Studio (the AI chat that makes cards), share and embed pages.
2. The **public API gateway**. The apis service is a private Cloud Run service. The public API is `/api/v1/*` on the website's own host, and every outside caller (SDKs, scripts, partners) goes through the website's route handlers (`next.config.ts:84-98`, `src/app/api/v1/**`).
3. The MCP and Studio gateway for a second back end (`dfo-ai`, `STUDIO_API_BASE`), which is outside the apis repo.

The central finding: **the public API's auth, keys, quotas, rate limits, CDN caching, CORS, file-download redirect following, `/openapi.json` shaping, error codes for gateway refusals and usage analytics all live in the website and are invisible in the apis repo.** The apis repo sees an opaque `x-dfo-caller` digest. Meanwhile the website's own pages call the same public routes as outsiders and compensate heavily for them in about 14,000 lines under `src/lib/search` alone.

## 2. Route inventory: what the website calls

Legend: B = browser, S = server (Next route handler, server component or job), G = gateway pass-through for outside callers (the website adds no feature of its own). Paths are the apis paths (`/api/...`); the website's public alias is `/api/v1/...`; the unversioned `/api/search|datasets|graph|studio/*` is a rewrite alias of the same handlers (`next.config.ts:92-97`). The browser uses the unversioned alias (e.g. `src/lib/search/searchClient.ts:816`).

### 2.1 Search

| Route | Caller (path:line) | Side | Feature |
|---|---|---|---|
| `POST /api/search/resolve` (SSE, `Accept: text/event-stream`) | `src/lib/search/searchClient.ts:1115` (`resolveStream`), driven by `src/components/organisms/DataSearch/useSearchRun.ts` | B | Ask a question on /data; progressive result |
| `POST /api/search/options` | `searchClient.ts:816` | B | Entity (place) picker, on demand |
| `GET /api/search/catalogue` | `src/lib/search/catalogueLoader.ts:29,41-56` (server, cached 300 s); `searchClient.ts:937` (`?place=`, browser); `src/app/api/data-availability/counts` | S and B | Homepage and /data counts, example sentences, "What data is available?" drawer |
| `GET /api/search/capabilities`, `healthz`, `json-schema`, `stated-scope` | none in page code (only a docs index link, `src/components/organisms/DocsShell/DocsApiIndex.tsx:14`) | G | Never used by pages |

### 2.2 Datasets

| Route | Caller | Side | Feature |
|---|---|---|---|
| `POST /api/datasets` (mint; 200 manifest or 202 operation) | `searchClient.ts:894` (`mintDataset`); `src/lib/search/snapshot.ts:192-201` (`captureSnapshot`) | B and S | Download from search; snapshot shares |
| `GET /api/datasets/operations/{id}` | `src/lib/search/operationPoll.ts:51`; `shareDownload.ts` (`awaitOperation`); `snapshot.ts` | B and S | Poll an over-budget mint |
| `GET /api/datasets/{spec}/{cv}/files/{digest}` (302 to signed GCS URL) | browser link from manifest `artifacts[].url` (`searchClient.ts:865`); gateway follows the 302 (`src/lib/proxy/datasetReads.ts:37-47`) | B (via gateway) | File download |
| `GET /api/datasets/{spec}/{cv}` | `searchClient.ts:1304`, `src/lib/search/storedFile.ts:63`, `snapshot.ts:113`, `shareDownload.ts:198` | B and S | Version links, share download page, snapshot reads |
| `GET /api/datasets/{spec}?format=&bundle=` (definition door) | `shareDownload.ts:217` | S | `/s/{id}/download` for a live share |
| `GET/POST /api/datasets/{spec}/options` | `searchClient.ts:983`, `:1305` | B | What formats and columns a dataset can produce; "latest data" version link |
| `POST /api/datasets/{spec}/members` | `searchClient.ts:1029` | B | The StatVar members behind a definition |
| `GET /api/datasets/{spec}/{cv}/observations` | `searchClient.ts:1452`, `snapshot.ts:8` | B and S | Replay a snapshot share's rows |
| `POST /api/datasets/register` | `src/lib/search/registerDefinitions.ts:35` | S | Create a live search share (one call per part, sequential) |
| `POST /api/datasets/{spec}/{cv}/pin` (needs `x-dfo-principal`) | `snapshot.ts:132-143`; `src/app/api/download-pin/route.ts`; `versionPin.ts` | S | Keep a downloaded or shared version past the 30-day working tier |
| `GET /api/datasets/heads?spec_id=...` | gateway-only (`datasetReads.ts:23-26,172`); no page caller found in `src/` | G | Cached head probe for prototype pages |
| `GET /api/datasets/derived/{ops}/{ocv}/files/{digest}`, `exports`, `exports/{id}` | gateway handles derived files (`datasetReads.ts:19-22`); `exports` reached through the Presentation card export route (below) | G | Cards' derived data |
| `capabilities`, `healthz`, `json-schema` | none | G | Never used |

### 2.3 Graph

| Route | Caller | Side | Feature |
|---|---|---|---|
| `POST /api/graph/nodes` (batch, max 50) | `src/lib/search/graphReads.ts:35` | B | "i" info icons in search menus |
| `GET /api/graph/documentation/{dcid}`, `GET /api/graph/sources` | `src/lib/sources/graph.ts:158` (server, `apisFetch`); `src/app/api/source-doc/[...dcid]/route.ts`; `src/app/api/data-availability/sources` | S | Sources pages, Studio "More info" panel, availability drawer |
| `GET /api/graph/schema`, `/schema/usage`, `/schema/usage/base`, `/schema/usage/un_system`, `/schema/terms`, `/schema/terms/un_system` | `src/components/organisms/GraphExplorer/useExplorerData.tsx:40-45` | B | Graph Explorer, whole-model loads |
| `GET /api/graph/schema/node/{dcid}` | `src/lib/graphExplorer/load.ts:494` | B | Explorer node view |
| `GET /api/graph/schema/search` | `src/lib/graphExplorer/graphSearch.ts:41` | B | Explorer search box (debounced 350 ms) |
| `POST /api/graph/schema/check` | `src/lib/graphExplorer/check.ts:37` | B | Check sheet: validate up to 2,000 candidate StatVars |
| `GET /api/graph/variables`, `/variables/table` | none in page code; gateway marks them public-CORS (`src/lib/proxy/headers.ts:102`) | G | Third-party pages |
| `GET /api/graph/node/{dcid}`, `/node/{dcid}/members`, `/roots`, `POST /api/graph/resolve`, `capabilities`, `healthz`, `json-schema` | none found | G | Never used by pages |

### 2.4 Presentation

| Route | Caller | Side | Feature |
|---|---|---|---|
| `POST/GET/DELETE /api/presentation/shares`, `/{id}`, `/{id}/history`, `/{id}/snapshot`, `/{id}/slots/{n}`, `/{id}/slots/{n}/data` | `src/lib/chat/apisShares.ts:23-31` (the only module that knows these paths) | S | Studio and search shares, `/s/{id}`, `/embed/{id}`, Library |
| `GET /api/presentation/components/{id}?revision=N` | `src/lib/studio/liveBackend.ts:3-5`; the website route `src/app/api/presentation/components/[id]/route.ts` (browser reads it when a Studio frame carries no payload) | B and S | Studio card re-read; check a card before a live share |
| `GET /api/presentation/components/{id}/revisions/{rev}/data?format=&bundle=` | `src/app/api/presentation/components/[id]/revisions/[revision]/data/route.ts:26-29`, `src/lib/studio/cardDownload.ts` | B | Card "download the data behind this" |
| `POST/PATCH /api/presentation/components` | gateway pass-through (`src/app/api/v1/presentation/components/[[...path]]/route.ts`); Studio creates cards through dfo-ai, not through this | G | Outside callers |
| `PUT /api/presentation/shares/{id}/import` | `scripts/share-migration-round-trip.ts`, `db/share-migrate.ts` (one-off migration job) | S | Moving shares from the website DB into apis |
| `frames/{spec}`, `release`, `capabilities`, `healthz` | none | G or none | Never used |

### 2.5 Skills

No Skills API route is called or proxied. `src/lib/proxy/surfaces.ts:9-15` lists the proxied surfaces (search, datasets, graph, presentation/components, presentation/shares), and `src/lib/proxy/openapi.ts:12-13` states that the skills API and the rest of the Presentation API are dropped from the public `/openapi.json`. The website's skills pages are docs pages from a separate docs corpus (`src/lib/docs/nav.ts:17-18`, `start/skills`, `start/add-skills`), and skill zips come from the corpus: `next.config.ts:79` rewrites `/docs/<path>.zip` to `src/app/docs-files` ("skill's zip"; `src/app/docs-files/[...path]/route.ts:6,18`). So the apis Skills surface has **no website consumer**; skills reach users through the docs repo and dfo-ai's MCP.

### 2.5b Other apis-served paths used by the site

`GET /openapi.json` (`src/app/openapi.json/route.ts:13`, and in process by the docs reference build, `src/lib/docs/reference/served.ts:49`) and `GET /codes/{code}` (`src/app/codes/[code]/route.ts`, `src/lib/proxy/codes.ts:14`).

### 2.6 Service routes the website never uses (from pages or server code)

Skills (all 4); `capabilities`, `healthz`, `json-schema` on every surface; `POST /api/search/stated-scope`; `GET /api/graph/node/{dcid}`, `.../members`, `/roots`, `POST /api/graph/resolve`; `GET /api/datasets/{id}` bare latest manifest (except via the definition door in `shareDownload.ts:217`); `POST /api/datasets/exports` and `GET exports/{id}` directly; `GET /api/presentation/frames/*`, `/release`. Outside callers may use them through the gateway; no website page does. The only runtime "feature detection" is absent: `capabilities` is never read (grep of `src/` finds one docs link). Instead `searchClient.ts:858-863` says the 202 operation path is "dormant until `operation_envelope_active` flips true on the capability document, but this door already answers it, so `mintDataset` handles it unconditionally rather than gating on that flag".

Note also: `apis:docs/reference.md` lists none of `datasets/{id}/options`, `datasets/{id}/members`, `datasets/heads`, `datasets/{spec}/{cv}/observations`, `datasets/derived/*` or any `presentation/shares` route (verified by grep), all of which the website depends on (routes exist in `apis:src/datasets_api/doors/definition.py:1250,1261,1274`, `heads.py:217`, `apis:src/presentation_api/routes.py:58`). The reference page does not describe the API the main consumer uses.

## 3. The gateway

### 3.1 How requests reach apis

| Step | Evidence |
|---|---|
| Public address `/api/v1/<surface>/*`, unversioned alias `/api/<surface>/*` rewritten onto it, "Only these four families move"; site-own endpoints (auth, events, share...) stay directly under `/api` | `next.config.ts:84-98` (rewrites `afterFiles`) |
| One catch-all route handler per surface calls `forward()` with `target: ${SEARCH_API_BASE}/api/<surface>${rest}${search}` and path rewrite `/api/v1/x` -> `/api/x` | `src/app/api/v1/search/[...path]/route.ts:33-37`, `datasets/[...path]/route.ts:21-26`, `datasets/route.ts:10-14`, `graph/[...path]/route.ts:23-30`, `presentation/components/[[...path]]/route.ts:20-25`, `presentation/shares/[[...path]]/route.ts:22-27` |
| Any other `/api/v1/*` answers a problem document 404 and is not forwarded ("the APIs the site does not publish stay out of reach") | `src/app/api/v1/[[...path]]/route.ts:5-17` |
| `/openapi.json` and `/codes/{code}` forwarded at the same address; the OpenAPI document is cut to the public surfaces, paths renamed to `/api/v1`, API-key security scheme injected, `servers` omitted | `src/app/openapi.json/route.ts:13`, `src/lib/proxy/openapi.ts:1-18,22-27,53-60`; cache `private, max-age=300` (`openapi.ts:24`) |
| Dot-segment and encoded-path guards on every catch-all | `src/lib/proxy/surfaces.ts:24-37` |
| Pages (not `/api`) pass through `src/proxy.ts` (Next 16 "proxy" = middleware); the matcher excludes `/api`, `/mcp`, `/codes`, `/openapi.json` (`src/proxy.ts:136-142`), so there is **no middleware on API calls**; everything API-related is in the route handlers | `src/proxy.ts:128-143` |
| apis is a private Cloud Run service. The website adds `X-Serverless-Authorization: Bearer <Google ID token>` (minted from the metadata server, cached, refreshed 5 min early) to every call to the apis origin, and follows redirects itself so the token never leaves the origin | `src/lib/apisAuth.ts:1-33,166-189` |
| Studio and MCP go to a different back end (dfo-ai) with its own token | `src/app/api/v1/studio/[...path]/route.ts:5-7`; `src/lib/proxy/forward.ts:101-125` |

### 3.2 What the gateway adds or changes (behaviours absent from the apis repo)

| Behaviour | Evidence | In apis repo? |
|---|---|---|
| **API keys**: `Authorization: Bearer dfo_...` or `X-API-Key: dfo_...`, signed key tag checked first, Better Auth `apikey` table in the website's Postgres, verifier cache, per-key daily cap, `user.api_daily_limit`; key never forwarded | `src/lib/proxy/apiKey.ts`, `src/lib/proxy/access.ts:1-86`, `src/lib/proxy/keyVerifier.ts`, `db/auth-schema.ts:102` (`apikey`), `forward.ts:84-93,414-456`, `docs/design/api-keys.md:30-60` | No. apis gets only `x-dfo-caller: user:<hmac>` |
| **Rate limits**: per-IP and per-visitor fixed window in Postgres (`limit_counter`); defaults api 120/min, datasets 300/min, anonymous-without-cookie 20/min, mcp 300/min, preflight 600/min, pin 10/min; per-IP daily 1,000 per visitor and 5,000 per address; keyed 600/min and 10,000/day; in-memory fallback when the DB is slow (400 ms DB, 500 ms client, 2 s pool) | `src/lib/proxy/rateLimit.ts:21-139`, `limitCounter.ts`, `limitFallback.ts`, `db/schema.ts` `limitCounter` | No. apis has its own separate per-caller daily allowances (`apis:src/presentation_api/README.md:98`, `DATASETS_SHARE_DAILY_ALLOWANCE`), so two uncoordinated limiters exist |
| **Rate-limit response**: `X-RateLimit-*`, `x-dfo-limit-tier`, RFC 9457 429 problems with codes `allowance_exhausted`, `conflicting_keys`, etc. | `src/lib/proxy/rateHeaders.ts`, `problem.ts`, `proxy-codes.json`, `src/lib/proxy/proxyCodes.ts:1-25` | No. apis `/codes/{code}` does not know these; the website serves them itself and copies the JSON from spec-kit (`docs/development.md`, "API client package", last paragraph) |
| **Visitor cookie** `dfo_v` issued on every page request so browser calls are counted per visitor, not per address | `src/proxy.ts:117-126`, `src/lib/proxy/visitor.ts` | No |
| **Caller naming**: `x-dfo-caller: ip:<hmac(/64 bucket)>` or `user:<hmac>`, `x-dfo-caller-principal` shared secret, `x-dfo-surface: website|api` (client-claimed, "for counting only"), `x-dfo-source: docs-playground`; X-Forwarded-For hop trust configured by `TRUSTED_PROXY_HOPS` | `src/lib/proxy/caller.ts:1-80`, `forward.ts:458-463` | Partly: apis reads `DFO_CALLER_PRINCIPAL` (`apis:packages/dfo-data-tools/src/dfo_platform/config.py:122`) but the digest algorithm and trust rules are duplicated, "dfo-apis computes the same digest for a caller that reaches it directly" (`caller.ts:5-9`) |
| **Header whitelist both ways**: only content-type, accept, user-agent, `x-dfo-client` (cleaned to apis's 256-char rule), `mcp-*` go up; response whitelist of 11 headers plus per-route extras; internal `x-dfo-*` stripped; strong ETag made weak when encoded | `src/lib/proxy/headers.ts:34-62,165-235` | No. Which headers are "public" is defined by a docs file in another repo (`headers.ts:17-19`) |
| **CORS**: Graph and Presentation: apis answers CORS itself, gateway forwards Origin and ACR-* headers and passes ACA-* back, and adds `Access-Control-Allow-Origin: *` to its own 429/502 on public graph paths; Datasets: gateway answers preflight and allows only DFO origins (hard-coded list) with logging of refused third parties | `headers.ts:76-112`, `datasetReads.ts:89-93,224-290` | Partly: public path list "mirrors the `public_paths` dfo-apis declares" (`headers.ts:94-101`), copied by hand |
| **Caching and CDN rules for Datasets**: `PINNED_CACHE` `public, max-age=3600, s-maxage=31536000`; `SHORT_CACHE` `public, max-age=60, s-maxage=300`; `CURRENT_CACHE` 60/60; selector and every non-listed answer `no-store`; `Cache-Tag: <cv>` for purge by content version; `Vary: Origin`; credentialed calls forced `private, no-store`; cacheable answers drop per-request headers. The rules match Cloudflare cache rules in another repo (`dfo-infra`) | `datasetReads.ts:60-75,143-146,207-221,700-716`, `forward.ts:84-93,335-390` | **No.** apis sends only a 302 and a tier header (`x-dfo-artifact-tier`, `x-dfo-content-version`, `datasetReads.ts:51-69`); the caching policy of immutable content-addressed files lives only here |
| **File-download redirect following**: apis answers a file with 302 to a 5-minute signed `storage.googleapis.com` URL; the gateway follows it and streams the bytes back as a 200 "so the edge can cache one stable URL and a browser makes one request"; bounded hop (headers deadline, stall detection) with fallback to the 302 | `datasetReads.ts:37-47,294-480` | No |
| **Delivery analytics**: `gateway.delivery` log line per file, manifest, current, heads read, with apis `datasets.delivery` field names and `served_by: "gateway"`; one `request` JSON line per visitor request with caller digest, bot/agent classification, tier; `account` line per resolve; `api key call` line | `datasetReads.ts:96-102`, `src/lib/proxy/requestLog.ts:1-50`, `forward.ts:177-194`, `src/app/api/v1/search/[...path]/route.ts:23-31`, `docs/analytics.md` | No (a reader must join two logs by trace id) |
| **Streaming**: SSE and downloads relayed unbuffered; non-SSE bodies peeked for first chunk so an early upstream failure becomes a logged 502 problem; client abort propagates; upstream-unreachable becomes a 502 problem with `upstream_status` | `forward.ts:267-296,469-533` | No |
| **Gateway-made errors**: 404 for unknown `/api/v1` paths, dot-segment refusal, 502 unreachable, 429, 401 invalid key | `problem.ts`, `src/app/api/v1/[[...path]]/route.ts` | Codes live in a vendored `proxy-codes.json` from spec-kit |
| **Redirects**: only page redirects (`/privacy`, `/terms`, `/insights/*`, `/graph-explorer/new-sheet`); the API has none besides the file 302 the gateway absorbs | `next.config.ts:55-80` | n/a |
| **Docs playground**: `/api/docs/playground` re-dispatches a call to the site's own handlers so the docs page can try the API without CORS, tagged `x-dfo-source: docs-playground` | `src/app/api/docs/playground/route.ts:1-60`, `src/lib/proxy/playground.ts` | No |
| **Sentry tunnel, noindex headers** for share and API paths | `next.config.ts:27-36,106-113`, `src/lib/crawl.ts` | n/a |

Size of the gateway: `src/lib/proxy/*.ts` is 6,131 lines (wc), with `datasetReads.ts` 765, `forward.ts` 600, `access.ts` 462, `limitCounter.ts` 476, `requestLog.ts` 535, `caller.ts` 366.

### 3.3 Behaviours of the public API that are really implemented here

Keys and quotas; the whole rate-limit contract (limits, headers, 429 bodies); anonymous-versus-visitor identity; `/api/v1` versioning and the unversioned alias; Datasets download caching and CDN tags; following the signed-URL redirect (so the public contract of a file URL is a 200, not the 302 `apis:docs/reference.md:37` documents); CORS for three of the five surfaces; the published OpenAPI document (a filtered rewrite of apis's); the code registry entries for gateway refusals; usage analytics. An SDK conforming to the apis repo alone would not get any of these.

## 4. Features and the call sequence behind one user action

### 4.1 Ask a question on /data (search)

1. Server render of `/data` reads `GET /api/search/catalogue` (cached 300 s in `unstable_cache`, 3 s timeout, failure remembered 60 s; `catalogueLoader.ts:22-27,41-56,75-85`).
2. User submits text. Browser `POST /api/search/resolve` with `Accept: text/event-stream`; response is parsed by hand off a `ReadableStream` (`searchClient.ts:1100-1200`, "EventSource can't POST", `:5-6`). Events: `interpretation`, `frame`, `shape`, `sentence`, `step`, `response`, `route`, `slot_options`, `facet_options`, `entity_options`, `place_options`, `observations`, `done`, `error` (`searchClient.ts:89-232`). Heartbeat `: ping`; client gives up after 45 s of silence (`searchClient.ts:1055`).
3. The `response` event body is `normalizeResponse`d: every nested wire `Spec` is flattened (`searchClient.ts:291-293,346-411,621-681`), then `src/lib/search/view.ts` (2,897 lines, 90 exported functions) turns it into rows and captions.
4. Picker interactions: `POST /api/search/options` (place candidates) or prefetched `place_options` events (`useSearchRun.ts:337-340`); `POST /api/datasets/{spec}/members` for the members list; `GET /api/graph/nodes` batched through a client queue for info icons.
5. Edits re-run `resolve` with `dataset_resubmit` (see `searchClient.ts:1256`, `kind: 'search'`), whose result events differ from a full resolve.

### 4.2 Download data from search

1. `POST /api/datasets` with `{schema_version:1, input:{kind:'spec_id', spec_id, definition}, options:{format, bundle, columns}}` (`searchClient.ts:894-913`).
2. If 202: poll `GET /api/datasets/operations/{id}` with `retry_after_ms` hint, x1.5 backoff, floor 250 ms, deadline 35 min (`operationPoll.ts:57-68`), progress text "N of M rows written" (`:39-42`).
3. Browser navigates to `artifacts[].url` (root-relative); gateway follows the 302 to storage and streams bytes (`datasetReads.ts`).
4. After the download "reports finished", the browser `POST /api/download-pin` (website route) which runs server-side `POST /api/datasets/{spec}/{cv}/pin` with `x-dfo-principal`; retries 5xx up to 3 times, 55 s per attempt, 60 s overall (`searchClient.ts:1325-1331`, `download-pin/route.ts:1-30`, `versionPin.ts`). The browser cannot pin, so a "pin" step is bolted on to every download "to keep the version link in the bundle opening".

### 4.3 Share a search

`POST /api/share` (website) -> live: `POST /api/datasets/register` once per part, sequentially (`registerDefinitions.ts:23-27`: "write capacity is a few slots") -> store share in apis (`POST /api/presentation/shares`, `apisShares.ts:387`). Snapshot: per part `POST /api/datasets` (+poll up to 50 s, `searchShare.ts:57`), `POST .../pin`, then store (`searchShare.ts:11-23`). Opening `/s/{id}`: read share, then for a live share replay `resolve`/`dataset_resubmit`; for a snapshot read `GET /api/datasets/{spec}/{cv}/observations` (`searchClient.ts:1442-1452`). Download from the share page: `GET /s/{id}/download` -> definition door or pinned file (`src/app/s/[id]/download/route.ts:30-60`, `shareDownload.ts` up to 130 s hold and 240 s operation wait, `:307-311`).

### 4.4 Studio, charts and presentation

Studio talks to dfo-ai (`/api/v1/studio/*`, SSE frames, `src/lib/studio/studioClient.ts`), not apis. Cards are made by the harness; the website then touches apis for: reading a revision (`GET /api/presentation/components/{id}?revision=`), exporting its data file, and creating shares (`POST /api/presentation/shares` with a payload the website builds, `src/lib/chat/sharePayload.ts:179`). `/s/{id}` and `/embed/{id}` render shares by reading `shares/{id}`, `/slots/{n}` and `/slots/{n}/data` per card, cached with `unstable_cache` under a per-share tag (`src/lib/share/cachedReads.ts:1-60`). The website draws the charts itself from `resolved_payload` and `fact_summary` (`src/lib/studio/liveBackend.ts:30-60`); no apis-rendered image or chart route is used.

### 4.5 Graph Explorer

Page load: `GET schema/terms`, `schema/terms/un_system`, `schema/usage`, `usage/base`, `usage/un_system`, `schema` (six whole-document reads, each with a 30 s request limit and 2 min total limit, waiting out 503 `schema_building` or `check_busy` and 429 up to 60 s; `src/lib/graphExplorer/load.ts:16-28`, `useExplorerData.tsx:40-45`). Then per node `GET schema/node/{dcid}`; search box `GET schema/search` 350 ms after typing pauses, 12 s timeout (`graphSearch.ts:15-21`). Check sheet: `POST schema/check` up to 2,000 rows, 5 min limit (`check.ts:44-47`).

### 4.6 Sources and data-availability drawer

`GET graph/sources` and `graph/documentation/{dcid}` server-side; the drawer reads counts and sources through two website routes and shows each half when it arrives; a failed half shows as empty (`src/lib/studio/dataAvailability.ts:1-20`).

### 4.7 Docs

The reference pages are generated at runtime from apis's `GET /openapi.json` read in process, held 5 min, stale-while-revalidate, 5 s timeout, failure remembered 60 s (`src/lib/docs/reference/served.ts:1-36,49`). Corpus pages come from the separate docs repo; the website serves each page as HTML or markdown by `Accept` (`src/proxy.ts:29-61`).

## 5. Compensation code

Each row: what it does (path:line), what it compensates for, what a better API would do.

| # | Compensation | Evidence | Compensates for | A better API |
|---|---|---|---|---|
| C1 | Hand-written SSE event union and an SSE parser built on `fetch` | `searchClient.ts:13-14` ("hand-written, since the OpenAPI document does not describe the stream"), `:89-232`, `:1100-1200` | The stream is not in OpenAPI; POST SSE | Publish the stream as an AsyncAPI or OpenAPI `text/event-stream` schema with a typed event union; or a resumable job + GET stream |
| C2 | Stall timer and synthetic `NOT_A_STREAM`, `STALL_TIMEOUT`, `UNREADABLE_RESPONSE` error events | `searchClient.ts:1055-1060,1083-1090,1120-1135,1185-1195` | A server may buffer or ignore `Accept` ("a gut-check finding in itself", `:1129`); silent dead connections | Contract: a resolve either streams or returns JSON, always with `retry`/heartbeat; a job resource whose state can be polled |
| C3 | `normalizeResponse`, `flattenSpec`, `unflattenSpec`, `flattenPart` | `searchClient.ts:346-411,621-681` | Every `Spec` nested inside `parts[]`, `candidates`, `no_data` shapes; the page needs one flat Spec | One flat, uniform resource shape; a stable "reading" type |
| C4 | `view.ts` view-model mapper, 2,897 lines, "Deliberately defensive... falls back to em dashes" | `src/lib/search/view.ts:1-6`; `types.ts:1-18` (three kinds of hand-built types) | The response is a contract for engine consumers, not a display model; many optional members and open enums | A small, closed answer model with display-ready labels, units and captions computed server-side |
| C5 | `Known<T>` closing open string enums everywhere the site writes a value | `src/lib/search/types.ts:19-25`, `hasKey` | Open unions on the wire (`string & {}` tails) | Versioned closed enums with an explicit `unknown` handling rule |
| C6 | Version-skew fallbacks for old servers | `searchClient.ts:110-114` ("A server that predates the field omits it"), `view.ts:1692` ("an API that predates the field still sends"), `departures.ts:93`, `sources.ts:155` ("Only a part with no list (an older API)"), `studio/wire.ts:563,678,729,854` | Website and apis deploy independently; no negotiation | Capabilities used at runtime, or version pinning; additive-only rules with a documented minimum version |
| C7 | Retry of retryable refusals with backoff, only for documented-safe POSTs | `src/lib/search/datasetsFetch.ts:1-62` (503 `service_unavailable` with `retryable:true`, 429), regex allow-list of repeatable POSTs `:39-43` | Capacity refusals ("a ninth simultaneous read, a fifth simultaneous mint") surfaced to clients; no idempotency keys | `Idempotency-Key` on POST, documented `Retry-After`, queueing server-side, a `retryable` flag in a standard header |
| C8 | Operation polling with `retry_after_ms`, x1.5 backoff, floor, 35-min deadline | `operationPoll.ts:57-68` | 202 + operation envelope for big mints | A job resource with a standard `Location` and `Retry-After`; or webhooks/SSE for completion |
| C9 | Client-side request queue for graph reads: max 2 in flight, one retry, batch up to 50 dcids per tick, promise sharing and dcid cache | `src/lib/search/graphReads.ts:1-50` ("The graph admits a few concurrent reads (`GRAPH_NODE_POOL_SIZE`, 4 on dev) and answers the rest 503 at once") | Per-instance pool cap leaking into the public contract | Server-side queueing or a cheap read path; a batch route as the primary read |
| C10 | Wait-and-retry on 503 `schema_building`/`check_busy` and 429 for up to a minute, with bespoke wait messages | `src/lib/graphExplorer/load.ts:1-60` | Schema documents are built per graph generation and 503 while building | Build before serve (atomic swap); serve the previous generation; ETag + `Retry-After` |
| C11 | `cause.code`-based error mapping to user-facing states (NOT_HELD, ORIGIN_NOT_SERVED, NOT_SERVED, TOO_LARGE, NOT_ADVANCING) | `load.ts:495-533` ("NOT_SERVED (the API lacks the route)") | Distinct meanings hidden in `404`/`500` `cause.code`; 404 also means "route does not exist" | Stable machine-readable code at top level; distinct status classes; no 500 for a size cap |
| C12 | Hand-written response guards per document | `src/lib/graphExplorer/wire.ts:1-12` ("a guard per response that refuses an unexpected shape"), `src/lib/graph/wire.ts` | Schema documents have no generated types in the vendored client (only `NodesResponse`, `GraphNode` come from the client) | Complete OpenAPI response schemas for every route, in the generated client |
| C13 | Server-side catalogue cache plus own failure memory | `catalogueLoader.ts:1-13,27,31-45,75-85` ("Next's fetch cache keys on the request headers, and the apis token changes at every refresh") | The endpoint can answer 503 until a catalogue build exists (`AGENTS.md`: "answers 503 until the catalogue job republishes") | Serve the last good catalogue; static publishable artifact on the CDN |
| C14 | Registering definitions one at a time before a live share | `registerDefinitions.ts:23-27` ("the door's write capacity is a few slots... parallel calls could trip its retryable 503") | A single-definition `register` door with small write capacity | Batch register, or let `shares` accept definitions inline and register them |
| C15 | Download-pin as a second request after the file is fetched; `x-dfo-principal`, `DFO_PRINCIPAL` secret, once-per-version-per-instance memo | `download-pin/route.ts:1-30`, `versionPin.ts:5,26-37`, `snapshot.ts:120-143,186` | Working tier expires in 30 days; only a first-party principal may pin; pin is a separate write | A download option or share creation that carries a retention request in one call; retention policy decided by the API |
| C16 | `captureSnapshot`: mint, poll, then pin, in a server request with a 50 s poll deadline, stored with digest | `snapshot.ts:160-215`, `searchShare.ts:11-23,56-58` | No single "make a durable snapshot" operation | One `POST` that returns a durable, citable, immutable snapshot id |
| C17 | Gateway follows the file 302 and re-serves bytes so the CDN can cache a stable URL | `datasetReads.ts:37-47,294-480` | 302 to a 5-minute signed URL cannot be cached; every download is a signed URL mint | Stable public, content-addressed file URLs with immutable cache headers (or a CDN-signed URL) served by the API itself |
| C18 | Whole Datasets caching policy re-derived from two internal headers | `datasetReads.ts:51-69,143-146,207-221` (`x-dfo-artifact-tier`, `x-dfo-content-version`, "an internal header the gateway reads and does not relay") | apis does not emit usable `Cache-Control`/`Cache-Tag` | API sets `Cache-Control`, `ETag`, `Cache-Tag` or `Surrogate-Key` itself |
| C19 | Derived frames deliberately cached no longer than working files | `datasetReads.ts:60-67` ("a revocation cannot yet name the derived frames it reaches") | Revocation graph incomplete | Revocation closure computed server-side |
| C20 | Public graph path list mirrored by hand | `headers.ts:94-102` ("mirrors the `public_paths` dfo-apis declares ... in dfo-apis") | CORS policy lives in two repos | Publish public/CORS policy in `capabilities` or OpenAPI extension |
| C21 | `/openapi.json` rewritten: path renames, prose rewriting of `/api/<surface>` mentions, schema pruning, security scheme injection | `src/lib/proxy/openapi.ts:1-18,53-67,278-308` | apis's document describes internal paths and no keys | API serves a per-audience document, or no path prefix difference at all |
| C22 | Rate-limit contract implemented outside; apis keeps its own per-caller budgets too | `rateLimit.ts`, `access.ts`; `apis:src/presentation_api/README.md:98` | No shared policy layer | One enforcement point; limits declared in `capabilities`; standard `RateLimit-*` headers (IETF) |
| C23 | Share write tokens, owner mapping and orphan-cleanup table held in the website DB | `db/schema.ts:159-188` (`share_token`, `share_cleanup`), `src/lib/chat/apisShares.ts:36-45` ("the website mints each create's `shw_` write token so a create that failed on the way can be sent again") | No owner concept in apis; idempotent create had to be hand-made with a client-minted token | First-class owners/accounts in the API; `Idempotency-Key` |
| C24 | Share cache with explicit tags and a fill deadline | `src/lib/share/cachedReads.ts:1-60` (`FILL_DEADLINE_MS` 10 s) | Share reads cost several calls per page (shares/{id}, then slots) | A share endpoint returning page-ready cards and data in one cacheable response with ETag |
| C25 | Two stacked timeouts documented as constraint | `AGENTS.md` (Traps): "keep each hop's cap a few seconds under its caller's timeout"; client 45 s stall; pin 55/60 s; definition door 130 s; operations 240 s; `apis:src/graph_api/doors/schema_search.py:107` ("The website's proxy sets no timeout of its own") | Timeouts form a chain with no declared budget in the API | Declare server deadline in `capabilities`; propagate `Deadline` or `Retry-After` |
| C26 | Reads of the public API from the website's own server code through the public path rules, then counted as `website` via a client-claimed `Sec-Fetch-Site`/Referer heuristic | `src/lib/proxy/caller.ts:30-55` ("The site's pages call the same /api/v1 routes outside callers do, so the route cannot tell them apart") | No first-party identity separate from public access | Distinct first-party credential (service identity) vs public; the website as a trusted client |

### Workaround comments worth keeping in sight (quotes)

- `src/lib/search/searchClient.ts:8-10`: "Base URL: same-origin '/api/search/*' everywhere — nginx routes it to :8083 in the container, and next.config.mjs rewrites it to the local engine in dev" (a stale comment: there is no nginx or `.mjs` config in this clone; evidence that the client was written against an earlier gateway).
- `searchClient.ts:1129`: "Server ignored the Accept header — a gut-check finding in itself."
- `AGENTS.md` Traps: "A change that reads new search catalogue fields merges only after the `dfo-apis` change that serves them is live. After a catalogue format bump, `GET /api/search/catalogue` answers 503 until the catalogue job republishes".
- `AGENTS.md` Traps: "When changing a resolve timeout here or in `dfo-apis`, keep each hop's cap a few seconds under its caller's timeout."
- `docs/design/api-keys.md:386`: "A dfo-apis that predates `user:` refuses it with a 400 when it arrives with the shared secret. So dfo-apis ships first, and the website starts sending keyed callers last."
- `src/lib/proxy/rateLimit.ts:106-111`: "dfo-apis bounds the analyses it runs at once and answers 503 past that".
- `src/lib/proxy/forward.ts:74-75`: "dfo-apis gets no caller Authorization at all."

## 6. Back-end-for-frontend routes hidden in apis (candidates)

Evidence comes from the apis repo's own comments naming the website, plus the website's single-consumer use.

| Candidate | Evidence | Why it looks website-only |
|---|---|---|
| `PUT /api/presentation/shares/{id}/import` and `PRESENTATION_SHARE_IMPORT_PRINCIPAL` | `apis:src/presentation_api/README.md:107` ("stores one of the website's shares... for the website's share migration job"); `apis:src/datasets_api/config.py:607` | One-off migration; belongs in a maintenance tool, not the API |
| `POST /api/datasets/{spec}/{cv}/pin` with a first-party principal (`DATASETS_PIN_FIRST_PARTY_PRINCIPAL`) | `apis:src/datasets_api/doors/pin.py:6`; `snapshot.ts:120` | Only the website's download and share flows call it |
| Presentation shares with `kind: search` and "the website's payload", `LIVE_SHARE_MAX_DATA_CARDS` | `apis:src/presentation_api/README.md:98` ("the website's `LIVE_SHARE_MAX_DATA_CARDS`"), `searchSharePayload.ts`, `sharePayload.ts:179` | The apis share store holds an opaque website payload and mirrors a website constant |
| `GET /api/search/catalogue?place=` with example sentences | `apis:docs/reference.md:23`; only the website reads it (`catalogueLoader.ts`, `searchClient.ts:937`) | Homepage content, counts and "checked example sentences" are marketing UI |
| Search SSE events `place_options`, `facet_options`, `entity_options`, `slot_options`, `sentence`, `shape` | `searchClient.ts:151-200` (prefetch "so PlaceEditor can open with no round trip", `useSearchRun.ts:337-340`) | Named after a UI component (PlaceEditor); event design is tied to the menus |
| `POST /api/search/options` | `searchClient.ts:777-835`; `reference.md:18` | Exists for the entity picker |
| Graph `schema/*` (eight routes) | `useExplorerData.tsx:40-45`, `graphSearch.ts`, `check.ts`; `apis:docs/reference.md:58-66` | Feed the Graph Explorer page; `schema/search` is "Graph nodes a search box query reaches... up to 10 StatVars from each" (a search-box route); `schema/check` takes 2,000 rows and 4 MB for the Check sheet |
| `POST /api/graph/nodes` batch with `max_node_batch_dcids` 50 | `graphReads.ts:31-35` | Shaped for the menu's info icons that mount together |
| `GET /api/datasets/heads` | `datasetReads.ts:23-26,172` ("prototype pages... up to 34 of them", `rateLimit.ts:103-111`) | Built for prototype pages' version checks; no site page calls it |
| `presentation/shares/{id}/slots/{n}` and `/data`, `/history` | `apisShares.ts:23-31` | Shaped to the share page's per-card reads |
| `datasets/{spec}/{cv}/observations` | `searchClient.ts:1442` | "stored rows alone" for replaying a snapshot share |
| `x-dfo-freshness`, `x-dfo-checked-at`, `x-dfo-turn-index` response headers | `headers.ts:121-124,131-134` | Only the share and Studio pages read them |

## 7. The website's own database (`db/schema.ts`, `db/auth-schema.ts`)

Postgres (Cloud SQL), Drizzle, migrations in `db/migrations`.

| Table | Stores | Duplicates or shadows apis state? |
|---|---|---|
| `user`, `session`, `account`, `verification`, `apikey` (`db/auth-schema.ts:12-102`) | Better Auth identities, sessions, **API keys** | **Source of truth for users and keys; apis has none.** The public API's identity model lives here. |
| `conversation`, `studio_session_owner` (`schema.ts:34-54` region) | Saved Studio conversations; `agentSessionId` is dfo-ai's server session; owner map used by the Studio proxy | Shadows dfo-ai state (not apis) |
| `share`, `share_ref` | Public shares (legacy local copy): kind, mode, pruned data, per-part `spec_id`, `identity`, `entity_groups`, `operations`, `content_version`, `artifact_digest` | **Shadows apis.** Shares are now held in apis (`apisShares.ts`); these tables are the pre-migration store, and `docs/share-export.md`, `db/share-migrate.ts`, `PUT .../import` migrate them. The `share_ref` columns copy apis identifiers (spec id, content version, digest) and the resolver's identity. |
| `share_token`, `share_cleanup` | The apis write token for each signed-in owner's share; failed take-downs | **Mirrors apis state** (`share_token`: "The share itself lives in dfo-apis, so `share_id` references no table here"). Stores a secret per share to compensate for apis having no owner concept. `share_cleanup` stores the token plus reason for an operator to run `datasets-maintenance take-down-share`. |
| `library_artifact`, `library_topic`, `library_artifact_topic` | Staff-published citable pages: `share_id` into apis, `share_write_token`, plus **copies** of sources, steps, card dates, card cites, kind, mode | Duplicates derived data from the apis card and share (`sources`, `steps`, `card_dates`, `card_cites` "copied from the published cards' descriptions... so the Library's list, filters and pages read this table alone", `schema.ts:374-396` region). Denormalised because reading cards through apis is too costly or unfilterable. A `library_artifact_erase_withdrawn` trigger erases text when withdrawn. |
| `limit_counter`, `day_salt` | Rate-limit counters, daily visitor salt | Gateway state; no apis equivalent |
| `event` | Usage events (`search.query`, Studio turn, sign-in), consent-gated visitor id | Analytics; overlaps apis request logs but with different keys |
| `roadmap_vote`, `feedback`, `webmail_domain` | Site-only | No |

No dataset or component catalogue is mirrored. Datasets and components are never stored in the website DB beyond identifiers (`spec_id`, `content_version`, digest) and the card cite fields above.

## 8. Types: how the TypeScript types for responses are produced

- Wire types: `@developmentfinance/client/wire` and `/types` from a **vendored tarball** `vendor/developmentfinance-client-0.10.0.tgz` (`package.json:37`), built from the `sdk` repo's `typescript/` package, itself generated from the served OpenAPI document (`searchClient.ts:14-16`, `types.ts:3-5`).
- Sync mechanism: manual. `docs/development.md` ("API client package") steps: build the sdk, `pnpm pack`, copy into `vendor/`, write `vendor/developmentfinance-client.provenance.json` with `sdk.commit` and `spec_kit.commit` (current provenance: sdk `9824f604`, spec-kit `33e1a1d9`), `just relock-client`. `scripts/check-client-provenance.mjs` in CI only checks the tarball and the commit message name the sdk commit; it does **not** compare against the live service.
- Not covered by generated types: the SSE stream (hand-written, `searchClient.ts:13-14`, `types.ts:11-12`), all Graph schema documents (hand-written types and guards, `src/lib/graphExplorer/wire.ts`), `Frame` and `LateDepartures`, and the Studio and dfo-ai wire (`src/lib/studio/wire.ts`). The comment in `docs/development.md` also notes the client carries "the statuses of the codes the proxy raises itself and not their descriptions", so `src/lib/proxy/proxy-codes.json` is copied by hand from spec-kit.
- Defensiveness: `searchClient.ts:1` disables `no-explicit-any` ("turns unvalidated response bodies and stream events into the page's shapes, so bodies are `any`"); `AGENTS.md` says "Narrow `unknown` and parsed JSON at the boundary."
- Drift guard: none against a live apis, except the gateway-side rule that a website change reading new catalogue fields "merges only after the `dfo-apis` change that serves them is live" (`AGENTS.md`).

## 9. Performance

What the website caches:
- Catalogue: `unstable_cache` 300 s, 3 s read timeout, 60 s failure memory (`catalogueLoader.ts:22-27`).
- OpenAPI-derived docs reference: 300 s fresh, stale-while-revalidate, 5 s timeout, 60 s failure memory (`served.ts`).
- Share cards and slot checks: `unstable_cache` per share tag, 10 s fill deadline (`cachedReads.ts:46`).
- Graph reads: client dcid cache, shared promises (`graphReads.ts:15-21`); the apis ID token held until 5 min before expiry (`apisAuth.ts:44-46`).
- Datasets files: CDN (pinned `s-maxage` one year, working 300 s), manifest 300 s, "current" 60 s (`datasetReads.ts:143-145`).
- Everything else: `Cache-Control: no-cache` default from the gateway (`forward.ts:518`), and `private, no-store` for any credentialed call.

Timeouts (all hard-coded):

| Where | Value |
|---|---|
| resolve stall | 45 s (`searchClient.ts:1055`) |
| catalogue read | 3 s (`catalogueLoader.ts:25`) |
| docs OpenAPI read | 5 s (`served.ts`) |
| asset fetch | 10 s (`forward.ts:558`) |
| register | 20 s each (`registerDefinitions.ts:15`) |
| door and version reads | 20 s (`snapshot.ts:90`, `storedFile.ts:20`) |
| mint | 120 s (`snapshot.ts:89`) |
| share capture poll | 50 s (`searchShare.ts:57`) |
| pin attempt / total | 55 s / 60 s (`searchClient.ts:1330-1331`) |
| definition door hold | 130 s; operation wait 240 s; poll 20 s (`shareDownload.ts:307-311`) |
| operation poll deadline | 35 min (`operationPoll.ts:59`) |
| graph request / load | 30 s / 2 min; check 5 min (`load.ts:25-28`, `check.ts:44-47`) |
| graph search | 12 s (`graphSearch.ts:21`) |
| rate-limit DB count | 400 ms DB, 500 ms client, 2 s pool (`rateLimit.ts:25-30`) |
| share call | 35 s (`apisShares.ts` header) |

Loading states that reveal slow calls: a download button shows "N of M rows written" while a polled operation runs (`operationPoll.ts:39-42`); Graph Explorer shows "still building the schema for this graph" with a countdown (`load.ts:30-60`); the stall timeout and the 2-minute whole-load limit imply cold or build-time delays of tens of seconds; the Graph schema page needs six whole-document reads before it can draw.

Measurements: none in the repo. The only latency figures are rate-limit sizing arguments ("A prototype page reads in one load up to 34 of them", `rateLimit.ts:103-110`) and a status-page mock (`StatusTracker/statusData.ts:98`, "p95 response times to exceed 2s", mock data). `Server-Timing` is passed through (`headers.ts:55`). Nothing records per-call latency from the browser.

## 10. Other friction recorded in docs and comments

- `src/lib/proxy/rateLimit.ts:114-119`: MCP limit is "above the /api default on purpose... a 429 reaches such a user as a failed connection."
- `rateLimit.ts:121-127`: browsers send a CORS preflight before every cross-origin read carrying `X-DFO-Client` "until it caches dfo-apis's answer for its max-age" (so a required SDK header costs a preflight per call).
- `docs/design/api-keys.md:310`: "The proxy does not call `verifyApiKey`. That call writes to the key's row on every verification, with no way to turn the writes off, and it reports a database outage as an invalid key." (the website had to write its own key verifier).
- `forward.ts:78-82`: Next "drops the Content-Encoding and Content-Length of a route handler's Response and does not compress one, so compression for clients comes from Cloudflare in front of production" (an infrastructure dependency of the public API).
- `datasetReads.ts:60-67`: "a revocation cannot yet name the derived frames it reaches".
- `AGENTS.md` trap: a `<Link>` to a force-dynamic page renders the page on scroll-in (an unrelated Next quirk, but `prefetch={false}` is required for per-item pages).

## 11. Patterns worth keeping

1. RFC 9457 problem documents with a stable `code`, `retryable` flag and `/codes/{code}` registry: the website reuses them everywhere (`datasetsFetch.ts:3-8`, `apisShares.ts:36-45` "No free text of a refusal leaves this module").
2. Content-addressed, versioned dataset ids (`spec_`, `cv_`, digest) that make shares and caches stable (`datasetReads.ts:11-30`).
3. `ETag`/`If-None-Match` support on graph and slot data (`headers.ts:76-92`).
4. `retry_after_ms` and operation envelope for long mints (`operationPoll.ts`).
5. Same public contract used by the site and by outsiders (one set of routes; `caller.ts:30-35`).
6. Batch node read with `not_held` per-entry status (`graphReads.ts:20-26`).
7. SSE heartbeat comments `: ping` (the client relies on them, `searchClient.ts:1055`).
8. Per-account call attribution through an opaque, HMAC-digested caller id (no raw IP crossing the boundary, `caller.ts:1-20`).

## 12. Problems observed

| # | Problem | Evidence | Category | Hurts | Severity | Confidence |
|---|---|---|---|---|---|---|
| P1 | Public API policy (keys, quotas, rate limits, CDN cache, CORS, redirect following, OpenAPI shaping, gateway error codes) implemented only in the website | section 3.2 | coupling, operability | SDK authors, operators, anyone reading apis | high | verified |
| P2 | Two uncoordinated limiters (website Postgres counters, apis per-caller allowances) plus Cloudflare edge rules in a third repo | `rateLimit.ts:101-110`, `docs/design/api-keys.md:40-60`, `apis:src/presentation_api/README.md:98` | inconsistency | Callers get 429s from three layers with different codes | high | verified |
| P3 | Hand-typed SSE contract and no runtime negotiation | C1, C2, C6 | evolvability | Website, SDKs | high | verified |
| P4 | Response shape unsuited to a UI: nested Spec, open enums, 2,897-line mapper | C3-C5 | complexity | Website | high | verified |
| P5 | Public contract differs from the real one: file 302 vs 200, header whitelist, version prefix, OpenAPI document filtered | 3.2, 3.3 | inconsistency | SDKs generated from apis docs | high | verified |
| P6 | `docs/reference.md` omits routes the site depends on (options, members, heads, observations, derived, shares) | section 2 note | docs drift | New clients | medium | verified |
| P7 | No owner/account model in apis, so website keeps write tokens, owners and cleanup rows | `schema.ts:159-188`, C23 | coupling | Website, users (orphan shares) | high | verified |
| P8 | Durability handled outside: pin requires a principal, a separate request after every download | C15, C16 | complexity | Website | medium | verified |
| P9 | Capacity limits leak as 503s that clients must retry (datasets, graph pool, schema build, write slots) | C7, C9, C10, C14 | performance, operability | Every client | high | verified |
| P10 | Whole-document schema endpoints (six reads) as the Explorer's boot path, with 2-minute limits | `useExplorerData.tsx:40-45`, `load.ts:25-28` | performance | Explorer users | medium | verified |
| P11 | Library table denormalises card data from apis | `schema.ts` library_artifact | duplication | Staff, correctness over time | medium | verified |
| P12 | Version skew managed by hand (vendored tarball, `predates` fallbacks, ship-order rules) | section 8, C6, `api-keys.md:386` | evolvability | Both repos | medium | verified |
| P13 | No measurements; slow calls surface as timeouts and countdown copy | section 9 | operability | Everyone | medium | verified (absence) |
| P14 | Skills surface has no first-party consumer and is not in the public contract | 2.5 | dead code or undefined audience | Maintainers | low | verified for this clone; MCP may use it (not checked) |
| P15 | `capabilities` unused at runtime; flags like `operation_envelope_active` handled unconditionally | `searchClient.ts:858-863` | design not realised | SDK authors | medium | verified |
| P16 | Surface classification (`website`/`api`) relies on client-claimed headers | `caller.ts:30-55` | trust | Analytics, abuse | low | verified |

## 13. Not verified

- Cloudflare rules (`dfo-infra`), nginx references, the live deployment, real latency and traffic: not in the clone.
- `dfo-ai` (Studio and MCP back end) and what it calls on apis: out of this clone; `e2e/studio-replay` was not read.
- Whether the SDKs or MCP call the Skills surface: out of scope.
- The merits of the Better Auth `apikey` plugin versus alternatives; I read the design doc excerpts only.
- Files I did not read in full: `view.ts` (sampled the header and one function), `searchEvents.ts`, `searchClient.ts` between 230 and 780, `useChat.ts`, `shareDownload.ts` body, most Studio libs, `limitCounter.ts` and `keyVerifier.ts` internals (read headers only), `docs/analytics.md`.
- apis routes were taken from `docs/reference.md` and spot greps of `apis:src`, not the generated OpenAPI document.

## 14. The five things about the API that most need to change (website's view)

1. **Own the public-API policy in one place and declare it.** Keys, quotas, rate limits, CORS, cache policy, the file URL form and error codes are in the website (section 3.2). Evidence: 6,131 lines in `src/lib/proxy`, a hand-copied `proxy-codes.json`, a mirrored `public_paths` list, header whitelists, Cloudflare rules in a third repo. The service should either implement these or publish them in a machine-readable form (`capabilities` or OpenAPI), and the gateway should become thin.
2. **Make the stream and the answer model explicit and display-oriented.** Typed, published event schema (C1-C2), one flat resolved-answer shape, closed enums with a version rule, and display-ready labels so a 2,897-line mapper and a flatten/unflatten pair are not needed (C3-C6).
3. **Stop leaking capacity and build state to clients.** Replace "503 with retryable:true" and per-instance pool sizes (C7, C9, C10, C14) with server-side queueing, idempotency keys, pre-built or last-good documents (graph schema, catalogue), batch registration, and published deadlines. Today the website carries five retry loops with different budgets.
4. **First-class ownership, durability and sharing.** Owners/accounts, write tokens, retention and "make this durable" belong to the API (P7, P8, C15, C16, C23). Today the website mints write tokens, keeps them in its DB with a cleanup table, and pins in a second call with a first-party secret.
5. **Serve cacheable, stable, public resources.** A stable file URL with immutable cache headers and tags emitted by the API (C17-C19), share and card reads that arrive page-ready in one ETag-able response (C24), and a reference that matches the routes clients actually use (P6). Today the gateway rebuilds the file 302 into a 200 and derives caching from two internal headers.

## 15. Ultimate needs

Stated without reference to today's routes. These are inferred from what each feature does today and are the website's needs, not the final design.

### 15.1 What a visitor is trying to get done

| Feature | Jobs |
|---|---|
| Ask a question | State a data question in plain words and get a sensible answer fast; see the first useful result while the rest resolves. |
| Check the interpretation | See which indicator, countries, years and unit the system chose; change any of them (pick another country, group, source, unit, period) and see the result update; know what was assumed or left out and why. |
| See a chart | See the data as a chart or table with title, unit, source and "data through" date; compare series; trust that numbers equal the downloaded file. |
| Download data | Get a file (CSV, Excel, Parquet) of exactly what is shown, optionally bundled with citation and metadata; know it will still be there later and that it is citable; wait a visible time for big files. |
| Share and embed | Send a link that shows the same answer, either as it is now or as it was; embed a card on another site; for staff, publish a citable page. |
| Explore what exists | See how much data there is, by source and topic; browse sources and their documentation; inspect the schema, terms and how each provenance uses them; check candidate variable definitions against the model; look up one code or country. |
| Read docs | Read human docs, the API reference and skill guides; try a call without CORS or key setup; get markdown for an LLM. |
| Build with the API | Get a key, see limits and use, call from a browser or script with clear error codes and cacheable file links. |

### 15.2 What the pages need from a back end

- Latency: first meaningful result in a few seconds for a question; below 200 ms for picker menus, info icons, schema search (350 ms debounce is the current design, `graphSearch.ts:15`); no page boot that needs six large document reads.
- Streaming: progressive results for a resolve (the stream clearly earns its place; heartbeats and a defined end), plus progress for long downloads. A way to resume or poll the same job after a dropped connection.
- Cacheable pages: server-rendered catalogue and sources pages that survive an API hiccup (last-good copy); every immutable object (a version, a file, a snapshot) with immutable cache headers; revocation by tag.
- Shareable URLs: a share or version link must open with one cheap, cacheable read and reproduce the same answer (snapshot) or recompute (live) with the freshness stated.
- Stable ids: spec, version and digest ids that never change meaning; ids that can be pasted into a URL and into a citation; the ownership of a share separate from its id.
- Honest errors: machine-readable, stable codes that distinguish "not here", "not allowed", "too many", "busy, try in N s", "building" so the UI can speak in plain words.
- Typed contract: complete, generated types for every route and for the stream.

### 15.3 Ideal division of labour

Belongs in the **API** (public, reusable by SDKs and MCP):
- The answer model with display-ready labels and units, caption and "data through" facts currently computed in `view.ts`, `resultNotes.ts`, `unitLabel.ts`, `ceilingMessage.ts` (inferred from names; partly read).
- One durable "snapshot" operation (mint + pin + digest) and retention policy (C15-C16).
- Ownership, write tokens, idempotent create, take-down, so the website needs no `share_token` or `share_cleanup` (C23).
- Batch register and batch read, server-side queueing and deadlines (C9, C14).
- Cache headers, `ETag`, `Cache-Tag` or `Surrogate-Key` on files and manifests; stable public file URLs (C17-C18).
- Schema documents built ahead and versioned; last-good catalogue (C10, C13).
- Typed stream schema and `capabilities` that clients actually read (C1, C6, P15).
- The rate-limit contract, if the API is public: limits and keys declared and enforced where the data is.

Belongs in a **back end for the website**, out of the public API:
- Page-shaped composition: the home and /data counts and example sentences (candidate section 6), the "What data is available?" drawer, the Library's denormalised list, search-box composition (`schema/search`), the Explorer's whole-model boot document, share-page bundles (shares/{id} + slots + data in one response), "more info" panels.
- Studio and chat history, conversation ownership, roadmap votes, feedback, visitor events, Library publishing and topics, staff admin.
- Prototype-page and docs-playground helpers (`heads`, playground relay).
- One-off migrations (`share import`).

The **gateway** should own: TLS and edge concerns, API-key verification only if the API itself does not (preferably a verified identity passed to the API as a signed header), the CDN and its purge, compression, public CORS policy applied from API-declared metadata, versioned paths (`/api/v1` as a prefix, no rewrite alias), request logging and trace ids, bot classification. It should **not** own: per-surface rate-limit tables copied into Postgres, dataset caching rules derived from internal headers, content-addressed file semantics, response-header whitelists that mean "internal vs public", error-code definitions (a vendored JSON), OpenAPI document surgery, path renaming between internal and public forms, following the storage redirect, or anything that makes the public contract differ from the service's own.

Note: whether keys and limits should move into the service or stay in a gateway is a design decision for the coordinator; the evidence is only that today they are split three ways and described in none of the service's docs.

### 15.4 Things the website does today only because of how the API happens to work

- Flatten and unflatten nested Specs; strip `any`; hand-type the stream (C1-C5).
- Retry loops on capacity refusals, per-endpoint allow-lists of safe POSTs (C7).
- Client-side queue with `MAX_IN_FLIGHT = 2` and batching because the graph's pool is 4 (C9).
- Wait up to a minute for the schema to build (C10).
- Sequential register calls because write capacity is a few slots (C14).
- Pin after every download with a secret principal (C15).
- Re-serving files from storage and re-deriving cache policy because the API answers with a 5-minute signed redirect (C17-C18).
- Registering `SEARCH_API_BASE` as the single "gateway to private service" setting and minting Google ID tokens because apis is only reachable as a private Cloud Run service (`apisAuth.ts`).
- Maintaining write-token and cleanup tables because shares have no owner in the API (C23).
- Library table with copied cite fields because card metadata cannot be listed or filtered through the API (inferred, `schema.ts` comment).
- Rewriting `/api/*` to `/api/v1/*` and `/api/v1` to `/api` and editing OpenAPI to hide it (C21, `next.config.ts:84-98`).
- Hand-copying `public_paths`, header lists, proxy codes and header semantics from other repos (C20, `headers.ts:17-19`).
- Treating a failed catalogue as "no counts" and remembering failure for 60 s because the endpoint answers 503 until a build exists (C13).
