# 06 Target architecture

This document states the internal architecture that serves the `/v2` contract in `05-target-contract.md`. The names are fixed there: answer, dataset (`ds_`), version (`cv_`), job (`job_`), node and card (`card_`), plus the protocol terms problem, key, owner and release. Infrastructure facts come from `evidence/A17-infra.md` (A17) and latency facts from `evidence/A18-performance.md` (A18). Problems (P-), patterns to keep (G-), needs (N-), scenarios (Q-), invariants (I-), constraints (K-) and lessons are defined in `03-problems.md`, `02-needs.md` and `evidence/A16-rationale-invariants.md` (A16).

Every latency and cost figure carries a label. [M] is measured, with its source named. [E] is estimated from structure or arithmetic. [A] is assumed, either a design parameter or a list price not checked against billing.

## 1. The architecture in one page

```
 Browsers      SDK and scripts      MCP hosts      Studio harness (ai)
     \               |                  |                 /
      v              v                  v                v
 Cloudflare   api.developmentfinance.org   mcp.developmentfinance.org/mcp
   WAF, per-IP backstop, cache of public GETs, purge by Cache-Tag
      |  adds x-dfo-edge-auth
      v
 External ALB -> Cloud Armor (edge header) -> host rule api. -> serverless NEG
      |
      v
 api  (Cloud Run, 2 to 5 instances, 2 vCPU, CPU always allocated)
   http, mcp           adapters: routes, policy, views, SSE, MCP tools
   interpret datasets build compute cards access      domain
   graph               release, nodes, one Data Commons client and read cache
   platform            settings, budget, memo, jobs, storage, telemetry, LLM port
      |  job row + task                 |  Gemini, Jev        |  Data Commons mixer
      v                                 |                     |  (graph, SDMX), UN DC
 Cloud Tasks (one queue) --OIDC--> worker (Cloud Run, 1 to 4 instances, 2 vCPU)
                                    builds, derived datasets, refreshes
 Postgres `dfo`: datasets, versions, jobs, cards, access, memo
 GCS: frames (canonical Parquet, renderings), releases (release parts, current)
 release job (scheduled): builds and gates the graph release and catalogue
 admin job (deploy or by hand): migrate, takedown, backfill, purge
 Website: pages, sign-in, guest cookie, issues short-lived tokens (JWKS)
```

Five rules shape it.

1. **The API never builds.** Fetching upstream rows and writing a new version happens on the worker. The `api` process interprets questions, reads stored state and streams stored bytes. CPU-bound frame work no longer shares a process with interpretation (A18 C8).
2. **One rule in one module.** Facet election, held-back years, identity, units, summable axes and card tracing each have one owning module that every reader calls (G-05, A16 lesson 1). Import contracts in CI hold this.
3. **Reads change nothing.** A `GET` changes no resource. Two named writes are allowed and tested by name. The answer route inserts the content-addressed datasets it names, and the limiter counts the request.
4. **One request budget.** Each request class has one deadline, set at admission and divided among every downstream call. No layer adds its own timeout on top (A18 C19).
5. **Everything a request can wait on is loaded before ready.** An instance answers `/readyz` only when the release, issuer keys, model key check and policy are loaded. No request waits on lazily built state (A18 C14).

## 2. Deployable units

All units run one image. Today's values are from A17 §2 and §3.

| Unit              | Today                                                                                                                                                                                                                     | Target                                                                                                                                                                                                                                                                                                            | Serves                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `api` service     | `dfo-<env>-apis`: 1 vCPU, 4 GiB, min 1, max 5, request-based CPU throttled between requests, concurrency default 80, TCP startup probe 240 s one try, no liveness probe, timeout 300 s, ingress all with IAM invoker only | 2 vCPU, 4 GiB, min 2, max 5 (shared across revisions), CPU always allocated, startup CPU boost, concurrency 40, HTTP startup probe on `/readyz` every 2 s up to 180 s, liveness on `/livez`, timeout 300 s, ingress internal and load balancer in prod, authentication in the application                         | All 27 routes, `POST /v2/mcp`, SSE, file bytes, the `/api/v1` adapter until removal |
| `worker` service  | `datasets-worker`: 2 vCPU, 6 GiB, min 0 dev and 1 prod, max 4, concurrency 1, request-based CPU, no probe, timeout 1,860 s, internal ingress                                                                              | 2 vCPU, 6 GiB, min 1 in both environments, max 4, concurrency 4 under the byte ledger, request-based CPU (all work runs inside the task request), HTTP startup probe on `/readyz`, timeout 1,860 s, internal ingress, invoker the Cloud Tasks account                                                             | Builds, derived datasets, refreshes, default renderings                             |
| `release` job     | `graph-release` (2 vCPU, 8 GiB, every 2 min), `origin-catalogue` and its candidate (1 vCPU, 2 GiB, every 15 min), `search-catalogue` (1 vCPU, 4 GiB)                                                                      | One job, 2 vCPU, 8 GiB, 1,800 s, scheduled every 2 min. A run exits at once when no upstream changed. It rebuilds only changed parts, gates the release, flips `current`, enqueues background refresh jobs for datasets that live cards draw on, and deletes expired memo rows and terminal jobs over 30 days old | Graph release, catalogue, entity pack, model document                               |
| `admin` job       | `datasets-migrate`, `presentation-migrate`, `datasets-reference-gate`, `datasets-maintenance` (2 vCPU, 6 GiB, four schedules)                                                                                             | 1 vCPU, 2 GiB, run by deploy or by hand: `migrate`, `takedown`, `backfill`, `purge`                                                                                                                                                                                                                               | Schema migrations, takedown, one-off copies                                         |
| Cloud Tasks queue | 4 concurrent dispatches, 4 per second, 3 attempts, backoff 1,680 s                                                                                                                                                        | One queue, 16 concurrent dispatches (4 instances by 4 slots), 16 per second [A], 3 attempts, backoff 1,680 s kept for a dead worker                                                                                                                                                                               | Build dispatch and retries                                                          |

Deployable moving parts go from 2 services, 8 jobs, 6 scheduler triggers and 1 queue to 2 services, 2 jobs, 1 trigger and 1 queue. The `dc-workshop` backend and the website and ai units are outside this count.

Running cost of each change at list prices for europe-west1 before discounts. Prices are [A]: Cloud Run instance-based billing $0.000018 per vCPU-second and $0.000002 per GiB-second, Standard storage $0.020 per GB-month, internet egress $0.085 to $0.12 per GB, load balancer data processing $0.008 per GB, Cloud Trace $0.20 per million spans after 2.5 million free.

| Change                                                                 | Arithmetic                                                                                                                 | Prod, per month                                             | Dev, per month                                                                                                |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `api` at 2 warm instances, 2 vCPU, 4 GiB, CPU always allocated         | 2 x (2 x 0.000018 + 4 x 0.000002) x 2.63 million s = about $231, less today's idle-billed instance and its request billing | +$180 to +$200 [E]                                          | +$70 to +$90 [E] for one always-allocated instance, so the nightly benchmark measures the production CPU mode |
| `worker` min 1, concurrency 4                                          | Prod already keeps one instance. Concurrency changes only time billed under load                                           | $0 at the floor [E]                                         | +$40 to +$60 [E] for one idle-billed instance                                                                 |
| Every version kept in `frames`                                         | 5 MB per version, 10,000 new versions a month [A]                                                                          | about +$1 a month per month of growth, $12 after a year [E] | negligible [E]                                                                                                |
| Bytes streamed through `api` on edge misses                            | Volume unmeasured (risk 1)                                                                                                 | about $10 per 100 GB of first reads [E]                     | none                                                                                                          |
| ALB host rule and serverless NEG                                       | Data processing only                                                                                                       | under $1 [E]                                                | none (dev has no load balancer)                                                                               |
| Cloud Trace spans                                                      | 30 spans per answer [A], 100,000 requests a month [A]                                                                      | under $5 [E]                                                | under $1 [E]                                                                                                  |
| Memo, access and job tables in the existing Postgres                   | a few GB at $0.17 per GB-month [A]                                                                                         | under $2 [E]                                                | under $1 [E]                                                                                                  |
| Retired jobs and schedules, the website no longer relaying API traffic | Unmeasured                                                                                                                 | small saving, not counted                                   | small saving, not counted                                                                                     |
| **Total**                                                              |                                                                                                                            | **+$190 to +$230 [E]**, excluding unmeasured egress         | **+$110 to +$150 [E]**                                                                                        |

No Memorystore, no new database instance and no new network path are added.

## 3. Edge and public policy

**Hostnames.** `api.developmentfinance.org` is a new proxied Cloudflare record, covered by the existing wildcard certificate (A17 §8). `mcp.developmentfinance.org/mcp` routes to `api` path `/v2/mcp`, replacing the route through the website to ai. The apex stays the website.

**Load balancer.** The existing external ALB gains one host rule, `api.` to a serverless NEG for `dfo-<env>-api`. The default service stays the website. The `api` service moves to ingress "internal and load balancer" in prod and allows unauthenticated invocation, because a NEG calls Cloud Run without an identity token (A17 §8). Authentication happens in the application. Dev has no load balancer or Cloudflare (A17 §1), so dev `api` keeps ingress all with the same application authentication.

**Cloud Armor.** The existing policy stays. It admits only requests carrying `x-dfo-edge-auth`, so nothing reaches the origin around Cloudflare.

**Cloudflare cache.** One rule on the `api.` host for `GET` and `HEAD`. Origin `Cache-Control` is authoritative. The cache key is the URL with its query and ignores `Authorization`, because every cacheable route returns the same bytes for every caller and sends `public` with `s-maxage` (RFC 9111 §3.5). Answers are cached only when `Accept` is JSON. SSE and markdown go to the origin, where the memo answers repeats.

| Class          | Routes                                                                                                  | Origin header                                                       | Invalidated by                           |
| -------------- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ---------------------------------------- |
| Immutable      | `/v2/datasets/{id}/versions/{cv}`, `.../rows`, `/v2/releases/{release}`, `/v2/releases/{release}/model` | `public, max-age=31536000, immutable`                               | Takedown only, purge by tag              |
| Release-scoped | `/v2/answers?q=` (JSON), `/v2/nodes*`, `/v2/datasets/{id}/options`, `/v2`, `/v2/openapi.json`           | `public, s-maxage=300`, strong `ETag` from release and engine build | ETag change, engine purge by tag         |
| Revisable      | `/v2/datasets/{id}`, `/v2/datasets/{id}/versions`, `/v2/cards/{id}`                                     | `public, s-maxage=60`, `ETag`                                       | Purge by tag on card revise and withdraw |
| Never          | `/v2/keys*`, `/v2/jobs/*`, every `POST`, `PATCH`, `DELETE`, `/v2/mcp`, `/v2/releases/current` (307)     | `no-store` or `private`                                             | n/a                                      |

Every cacheable response carries `Cache-Tag` with its `ds_`, `cv_`, `card_`, release and engine-build tags. Takedown, card withdrawal and an engine purge call Cloudflare purge by tag. Logpush extends to `/v2` so edge hits are counted (A17 §8).

**Where each check runs.**

| Check               | Where             | How                                                                                                                                                                                                                                                                                                          |
| ------------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Denial of service   | Cloudflare        | Per-IP rule at ten times the anonymous rate, WAF managed rules as today                                                                                                                                                                                                                                      |
| Origin reachability | Cloud Armor       | Edge header                                                                                                                                                                                                                                                                                                  |
| API key             | `api`, `access`   | `Authorization: Bearer` key hashed and looked up in `access.key`, one indexed read [E 2 to 5 ms]                                                                                                                                                                                                             |
| Issuer token        | `api`, `access`   | Short-lived JWT verified locally against the published keys of two issuers, the website and the Studio harness. `iss`, `aud` and `exp` checked, lifetime at most 15 minutes [A]. Issuer keys load before ready and reload on an unknown `kid`                                                                |
| Owner               | `cards`, `access` | Every card and key row names its owner. `PATCH` needs the owner and `If-Match`                                                                                                                                                                                                                               |
| Limits              | `api`, `access`   | One limiter. `policy.yaml` maps tier (anonymous, key, first-party) and class (answer, build, read, write) to a per-minute rate and daily write allowances. One Postgres upsert per origin request [E 2 to 5 ms]. Per-instance concurrency per class with a queue of up to 2 s, then `503` with `Retry-After` |
| Anonymous tier      | `api`, `access`   | No `Authorization`: every read, answers, dataset edits and version requests at the anonymous rate, counted per HMAC of the client address Cloudflare reports (G-14). Card and key writes need a key or an issuer token                                                                                       |

Edge hits never reach the limiter, so per-key usage in `GET /v2/keys` covers origin requests only.

**What the website keeps.** Pages, Better Auth sign-in and sessions, the guest cookie and consent, the Studio prompt allowance and relay to ai, issuing short-lived tokens for signed-in and guest visitors and publishing its JWKS, drawing cards from their payload, analytics. The browser calls `api.` directly. The website's gateway is removed with `/api/v1`.

## 4. Modules and the dependency rule

One Python distribution from one image. Modules are stated by responsibility and dependency rule. A separate code reorganisation that moves files with no behaviour change is in flight, and these boundaries can inform its layout.

```
 mcp  ->  http                                   adapters
            |
            v
 interpret -> datasets <- build <- cards         domain
     |          |          |
     |          v          v
     |       compute    compute                  (pure, imports nothing)
     v
 graph                                           reference graph and Data Commons
 platform                                        infrastructure ports
 access                                          (domain, imports platform only)
```

| Module      | Responsibility                                                                                                                                                                                                                                                                            | May import                                                                       | Owns alone                                                                                          |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `platform`  | Settings, request budget and structured concurrency (G-16), problem type and code registry, one ETag recipe, Postgres pools, GCS, Cloud Tasks, job lease and fencing (G-07), memo store, LLM port with model memo and token accounting, telemetry                                         | Third-party SDKs only                                                            | Async fencing, deadlines, memo                                                                      |
| `graph`     | Release loading and swap, nodes, members, the model document, release checks, entity resolution, code index, coverage, origin catalogue views. One Data Commons client (graph, SDMX, UN) with bounded, hedged reads and the one read cache. A builder half used only by the `release` job | `platform`                                                                       | Release gating, every Data Commons read                                                             |
| `datasets`  | Identity version 2 (canonicalise, hash, vectors), the old-id map, registry (insert if absent, server recompute, byte compare), edits as document surgery, members from the identity alone, derived definitions from steps                                                                 | `graph`, `compute`, `platform`                                                   | Identity (I-01 to I-11), members (I-12)                                                             |
| `build`     | Materialise (SDMX fetch, frame build), facet election and latest period, held-back years, units and conversion, content version, facts (series summary, citation, licence, trace), rendering and cell safety, the version store, `read_frame`                                             | `datasets`, `compute`, `graph`, `platform`                                       | Facet election (I-49 to I-55), held-back years (I-37), units (I-44 to I-48), content version (I-15) |
| `compute`   | The analysis engine: verbs, step grammar, rolling periods, summable axes                                                                                                                                                                                                                  | Nothing in this repo (G-11)                                                      | Summable axes (I-41), rolling periods                                                               |
| `interpret` | The question pipeline behind one facade (section 8), the sentence and honest outcomes, part folding, previews                                                                                                                                                                             | `datasets`, `build.elect`, `build.held_back`, `build.units`, `graph`, `platform` | Sentence and outcomes (I-23 to I-35)                                                                |
| `cards`     | Cards and pages, revisions, `If-Match`, assembly of intent into a resolved payload, limits                                                                                                                                                                                                | `datasets`, `build.read_frame`, `graph`, `platform`                              | Card tracing (I-42, I-65 to I-67)                                                                   |
| `access`    | Keys, issuer tokens, owners, tiers, the policy file, the limiter, the address digest                                                                                                                                                                                                      | `platform`                                                                       | Access and rationing (I-62, I-63)                                                                   |
| `http`      | Routes, middleware (trace, auth, limiter, budget, problems, cache headers, compression, CORS), the brief and full views, the one markdown renderer, the SSE writer, the committed OpenAPI document, the `/api/v1` adapter until removal                                                   | All domain modules, `graph`, `platform`                                          | Representation of every resource                                                                    |
| `mcp`       | Seven tools over the `http` handlers in process, stateless Streamable HTTP at `/v2/mcp`, guides read from files in the image                                                                                                                                                              | `http`, `platform`                                                               | Tool shapes and the 2,000-character budget                                                          |

Entry points (`api`, `worker` task route, `release`, `admin`) are thin and import adapters or domain modules. No serving module imports the `graph` builder half.

**CI contracts.** import-linter runs on every pull request with a layers contract (adapters over domain over `graph` over `platform`), an independence contract over the domain modules with the edges above as the only exceptions, and a forbidden contract that keeps FastAPI, Starlette, Gemini, httpx and Google Cloud SDKs out of domain modules. A rule-owner test lists each owned rule's entry point and fails when another module defines or imports the owner's internals. The other gates are `oasdiff` against the last tag, Schemathesis over the committed document, "GET changes nothing" (a write counter on the connection, with the two named writes exempt), the cache-header matrix, "stream result equals buffered body" over the eval corpus, brief views under 2,000 characters, the route budget (every route appears in a journey or disposition table), API calls per MCP tool call on the eval corpus, every documented example run against dev, the invariant grids and the eval gate.

**Where today's responsibilities go.**

| Today                                                                                                        | Goes to                                                                                                                                                                                                                    |
| ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Search engine pipeline, render prose, unit binder                                                            | `interpret`. Its Data Commons clients and SDMX caches go to `graph`. Its LLM client goes to the `platform` LLM port. Its response caches and stores go to the memo. The search catalogue builder goes to the `release` job |
| Datasets identity, `spec_registry`, definition reads                                                         | `datasets`                                                                                                                                                                                                                 |
| Datasets build core, `materialise`, current version, render, statistics, `dataset_store`, `artifact_store`   | `build`                                                                                                                                                                                                                    |
| Datasets operations, lease, dispatch                                                                         | `platform` jobs and the `worker` entry point                                                                                                                                                                               |
| Datasets doors, tiers, pins, signing, exports, publish, maintenance sweeps, allowances, principals           | Deleted. Sweeps become `admin` subcommands, allowances become `policy.yaml`                                                                                                                                                |
| Datasets analysis binding, recipes, `analysis_answer`                                                        | `datasets` derived definitions and `build` jobs. The engine stays in `compute`                                                                                                                                             |
| Graph routes and node views                                                                                  | `graph` serving half                                                                                                                                                                                                       |
| Graph schema documents, usage, terms, variables                                                              | The model document, built by the `release` job                                                                                                                                                                             |
| `graph_release`, `origin_catalogue`, `code_index`, `series_coverage`, `statvar_members`, `entity_resolution` | `graph`, split into serving views and the builder half                                                                                                                                                                     |
| `graph_generation` (Cloud Run revision stamp)                                                                | Deleted. The release id keys every cache                                                                                                                                                                                   |
| `unit_words`                                                                                                 | `build.units`                                                                                                                                                                                                              |
| Presentation, `presentation_store`, `assembler`, `description`                                               | `cards`, with descriptions composed in `interpret` and `http` views                                                                                                                                                        |
| Skills surface and `skills_index`                                                                            | Deleted. Guides are files read by `mcp`                                                                                                                                                                                    |
| `dfo_platform`                                                                                               | `platform` and the `http` middleware. Its domain content (roles, columns) moves to `datasets`                                                                                                                              |

**The two cycles.** The 12-package cycle (A8 §5) ends for three reasons. Builders leave the serving packages, `graph_generation` is deleted so `platform` imports nothing above it, and `materialise` reads the release through `graph` ports instead of binding the catalogue itself. The Datasets and Presentation cycle (P-13) ends because `cards` imports `datasets` and `build.read_frame` one way, and nothing writes `artifact_reference` once every version is kept.

## 5. State and stores

One Postgres database, `dfo`, on the existing shared instance (prod `db-custom-2-7680`, 300 connections, A17 §3). Six schemas, one per owner.

| Schema     | Tables                                                                                                                                                                                                                                    | Mutability                                                                                |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `datasets` | `dataset` (`ds_`, canonical definition, identity version), `id_map` (old `spec_` to `ds_`)                                                                                                                                                | Append-only                                                                               |
| `versions` | `version` (`cv_`, `ds_`, frame digest, facts JSON, citation, rows, bytes), `takedown` (`cv_`, time, reason), `head` (`ds_` to latest `cv_`, dependency fingerprint, last check), `rendering` (`cv_`, format, layout, columns, object key) | `version`, `takedown` and `rendering` append-only. `head` moves by compare-and-set (G-07) |
| `jobs`     | `job` (`job_`, kind, `ds_`, fingerprint, priority, status, attempt as fencing token, lease, progress, result `cv_`, problem JSON, owner)                                                                                                  | Mutable state machine. Terminal rows kept 30 days                                         |
| `cards`    | `card` (`card_`, kind, owner, current revision, withdrawn), `revision` (intent, resolved payload, `ds_` and `cv_` references)                                                                                                             | `revision` append-only. `card` pointer moves with `If-Match`                              |
| `access`   | `owner`, `key` (hash, tier, revoked), `usage` (key or address digest, class, window, count)                                                                                                                                               | Counters mutable. Windows kept 35 days                                                    |
| `memo`     | `entry` (key hash, kind, release, engine build, value, created, expires)                                                                                                                                                                  | Rows written once, expire after 7 days                                                    |

About 14 tables replace 27 in `datasets`, 9 in `presentation` and the website's share and key tables. The website keeps its own database for sign-in and Library editorial content, and ai keeps `ai_sessions`.

Two buckets replace seven. `frames` holds canonical Parquet and stored renderings, content-addressed, with no age rule and soft delete at 90 days. It replaces the working and pinned buckets and the ai `definition_store` and `materialisation_store`. `releases` holds release parts, the catalogue, the entity pack and the model document under a `current` pointer, and replaces the graph release, origin catalogue and search catalogue buckets. Takedown deletes the objects and purges the edge. Soft delete keeps an operator copy for 90 days that is never served.

**Connection budget.**

| Unit                                           | Pool | Instances | Connections    |
| ---------------------------------------------- | ---- | --------- | -------------- |
| `api`                                          | 10   | 5         | 50             |
| `api` listener for job wake (later, section 7) | 1    | 5         | 5              |
| `worker`                                       | 6    | 4         | 24             |
| `release` job                                  | 5    | 1         | 5              |
| `admin` job                                    | 5    | 1         | 5              |
| website                                        | 5    | 5         | 25             |
| ai                                             | 10   | 2         | 20             |
| Reserve                                        |      |           | 10             |
| **Total**                                      |      |           | **144 of 300** |

A request holds a connection only for its statements. A request held by `Prefer: wait` holds none (section 7).

## 6. Caches

Three caches replace about 30 mechanisms.

| Cache       | Where                                                | Key                                                                                                                                                                                                        | Stored                                                                                                     | Invalidation                                                                                                                                                        |
| ----------- | ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Edge        | Cloudflare                                           | URL and query                                                                                                                                                                                              | Responses of the cacheable routes in section 3                                                             | Immutable never. Release-scoped by ETag and TTL. Purge by `Cache-Tag` on takedown, withdrawal and engine purge                                                      |
| Memo        | Postgres `memo.entry`                                | Answers: normalised input, release, engine build, view, and the UTC day only for relative dates. Model calls: prompt hash, model, sample. Extraction and exclusion readings: normalised text, engine build | Complete answers whose samples agree and whose reads all finished. Model call outputs. Agreed readings     | A new release or engine build makes old keys unreachable. Rows expire after 7 days. `admin purge --engine-build` deletes a bad build's rows and purges its edge tag |
| Graph reads | In process, one per instance, shared by every module | Release id, endpoint, canonical arguments                                                                                                                                                                  | Data Commons responses, bounded at 256 MiB [A], single flight per key, failures and cut reads never stored | Release change. At most 86,400 s for UN reads (K-23)                                                                                                                |

The engine build is a hash of the interpretation code, prompts, model names and answer-changing settings, computed at image build. Any change that can change an answer changes the key (risk 5).

What today's mechanisms become (A3a §5.1, A6 §9.3, `01-current-system.md` §8):

| Today                                                                                                                          | Becomes                                                              |
| ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------- |
| Search response cache L1 and L2                                                                                                | Memo, kind answer, and the edge for JSON `GET`                       |
| Search LLM memo, Studio verdict memo                                                                                           | Memo, kind model                                                     |
| Extraction store, exclusion-read store                                                                                         | Memo, kinds extraction and exclusion                                 |
| Part memo                                                                                                                      | Deleted. Edits read the stored dataset                               |
| Options response cache, options population memo                                                                                | Graph read cache, and the edge for `GET .../options`                 |
| SDMX role-series cache, materialise SDMX cache, graph client LRUs, default place scope memo                                    | Graph read cache                                                     |
| Graph `node_entries`, `provenance_docs`, `node_views` and miss caches, `schema_search`, card reads, shared facet profile cache | Graph read cache                                                     |
| Graph `schema`, `dataset_usage`, `un_terms`, `origin_usage`, `variables`, `sources`, `members` lists, `json_schema`            | Release artefacts built by the `release` job and loaded before ready |
| Conversion catalogue, entity resolver pack, rate tables                                                                        | Release state loaded before ready                                    |
| Request-scoped memos and ContextVars                                                                                           | Values held in the request's interpretation context                  |
| Datasets head                                                                                                                  | `versions.head`, a stored fact                                       |
| Signed URL reuse, `analysis_answer`                                                                                            | Deleted                                                              |
| Website gateway CDN rules                                                                                                      | The `api.` cache rule                                                |
| ai frame store and definition store                                                                                            | Deleted. Versions and datasets live in the API                       |
| Lazily generated OpenAPI document                                                                                              | A committed file                                                     |

## 7. Jobs and the build path

**Admission.** `POST /v2/datasets/{id}/versions` reads the dataset and its `head` before any graph read. A head checked within 15 minutes answers at once. An older head gets one bounded fingerprint read and answers if unchanged. Otherwise the exact cost estimate from the coverage index runs (G-07). Over 2,000,000 rows or 800 requests refuses with a problem (K-25). Within the ceiling, the API inserts or finds the job row keyed by dataset and fingerprint under an advisory lock, so an identical request joins the running job (Q-03). Queued interactive jobs are capped at 64 [A] and background jobs at 20 (today's backlog), each answering `503` with `Retry-After` when full.

**Dispatch.** After the commit the API creates one Cloud Task named by job and attempt. Background jobs stay in the table without a task until a worker slot is free and Data Commons read latency is under its threshold (risk 6). A worker that finishes a job dispatches the oldest waiting background job. Interactive jobs are always dispatched at once.

**Lease and fencing.** The worker claims with a fenced update: attempt count as fencing token, lease 1,620 s over a 1,500 s work deadline, a task name unique per attempt. Transient failures retry after 60 s and then 900 s. The queue's 1,680 s backoff exists only to outlast a dead worker's lease (A16 §4, lesson 5).

**Progress, cancel, failure.** The worker builds in 8,192-row slices, writes rows written against rows estimated every 1.5 s, and checks for `cancelling` between slices. `DELETE /v2/jobs/{id}` sets `cancelling`. The job ends `cancelled` at the next slice and every joined waiter sees it. A client that disconnects cancels nothing, because others may have joined. A failure stores the same problem document the synchronous path would raise (Q-08). The job is marked `succeeded` only after the version, its facts and its default rendering are readable (I-22).

**Priorities.** Interactive is the default. Background is for work prepared ahead of need, such as Studio preparing a dataset when a card is offered (F-60, lesson 16). Background never takes the last free worker slot.

**Holding `Prefer: wait`.** The request registers its job id with one poller per `api` instance and holds no database connection. The poller reads every awaited job in one statement every 200 ms [A] and wakes the waiters whose job changed. A request is released on a terminal state or when its wait ends, which is capped at 60 s [A] inside the 300 s request timeout. On release without a result it answers `202` with `Location` and a `Retry-After` computed from the estimate and progress (O10). `GET /v2/jobs/{id}` with `Prefer: wait` uses the same poller. When poller queries exceed 50 per second per instance or wake latency p95 exceeds 300 ms, the poller is replaced by `LISTEN job_done` on one dedicated connection per instance, with the worker sending `NOTIFY` on commit.

**Small builds.** Every build goes through this path, including tables of a few hundred rows. The gate in `07-migration.md` measures created-to-claimed time. Dispatch p95 above 1 s, or interactive builds waiting behind background or bulk ones, switches builds under the synchronous estimate (100,000 rows, 40 requests, K-25) to a direct OIDC call from `api` to the worker, with Cloud Tasks kept for retries and large builds.

**Rendering.** The worker writes the canonical Parquet and the default CSV at build. Other formats, layouts and column choices are rendered by `api` as a stream from the canonical Parquet in 8,192-row slices with pyarrow, which releases the GIL. The output is cached at the edge under its immutable URL and is never written by the API. This is a representation of a stored version, so no `GET` starts a build.

## 8. The answer path

**One facade.** `interpret` exposes two entry points to the adapters: `answer(question or parts, context)` yields events, and `describe(dataset)` composes the answer for an edited or derived dataset without a model call (I-14). The `http` routes, the MCP tools and the `/api/v1` adapter call only these.

**Pipeline.** Normalise the input. Look up the memo. Emit `accepted`. Run the exclusion read and extraction in parallel (first sample served, second off the critical path, A18 §2a). Emit `interpretation`. Fan out one task per part (at most 8): recall, shapes and place probe, the Gemini quantity read started before recall (O3), bind, settle, unit hold, then `build.elect` and `build.held_back` choose the series, then a hedged observations preview. Emit `part`. Combine, insert the named datasets (insert if absent, content-addressed), emit `result`. Write the memo after the response, with CPU still allocated.

**Stream events.** Five kinds: `accepted` before any upstream call, `interpretation`, `part` (the last per index wins), `result` (equal to the buffered body, tested over the corpus, Q-17) and `error` after the stream has started. A heartbeat comment every 15 s.

**The request budget.** One 15 s deadline per answer request [A, from Q-01's hard deadline], carried by the request context. Each call takes the smaller of its own cap and the time left less the finalise reserve.

| Component                            | Cap                                                       | Basis                                  |
| ------------------------------------ | --------------------------------------------------------- | -------------------------------------- |
| Admission, key, limiter, memo lookup | 50 ms                                                     | [A], typical 10 to 20 ms [E]           |
| Exclusion read and extraction        | 5 s                                                       | [A], typical 1.0 to 1.4 s [M A18 §1]   |
| Each Data Commons graph read         | 2.5 s, one hedge after 0.5 s, hedges at most 10% of reads | [A], mixer p95 0.39 s [M K-09]         |
| Each Gemini call                     | 4 s                                                       | [A], bind 1.0 to 1.7 s cold [M A18 §1] |
| Each Jev call                        | 1.5 s                                                     | [A], p95 0.62 s [M A18 §1]             |
| Observations preview                 | 3 s                                                       | [A], typical 0.6 to 1.5 s [M A18 §1]   |
| Finalise reserve                     | 1 s                                                       | [A], today 2 s                         |

A read that is cut marks its part partial in one field and makes the answer unstorable in the memo (Q-16, lesson 6). The other request classes carry their own single budgets: version request at the caller's wait plus 1 s, read 10 s, write 10 s, MCP tool call 44 s under the 45 s host cap (K-27) [A].

**Bounded and hedged graph reads.** Every Data Commons graph read (detect, arcs, observation probes, node reads) gets the 2.5 s cap and one hedge, as SDMX `/data` reads have today (O1). The client is shared by every module and reads through the one cache (O6).

**Refactoring inside, in order.** Each step preserves behaviour and passes the eval gate with paired base and head runs before merge.

1. Bound and hedge graph reads, emit `accepted`, move caches to the memo. Gate: eval gate, invariant grids, and a latency benchmark showing no 30 s reads.
2. Replace the hand-threaded dependencies with one frozen interpretation context. The 56-parameter `_run_variables_streaming` and its 20 to 52-parameter callers take the context and their own arguments. Gate: byte-identical corpus outputs.
3. Delete the resubmit and promote assemblers (4,784 lines, A3b) once edits read stored datasets. Gate: the 10 resubmit corpus cases and the grids reproduce through `describe`.
4. Split the 207-field `ResolveState` (367 mutation sites) into per-phase results, one phase at a time. Each phase returns a value and the state becomes a fold of them. Gate: byte-identical outputs and stream equals buffered.
5. Start the quantity read early (O3). Then, once pass counts are logged (A18 §6 item 7), start the UN gap-fill and default-after-others passes beside the first pass and keep the existing precedence rules (O4). Gate: byte-identical answers and the nightly benchmark.

## 9. Performance design

| Opportunity (A18 §4)                               | Status                                                                                         | Scenario          | Expected gain as A18 states it                                                   |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ----------------- | -------------------------------------------------------------------------------- |
| O1 Bound and hedge every graph read                | Adopted                                                                                        | Q-01, Q-16        | Large on the tail, engine p99 from about 21 s towards 8 to 10 s [E]              |
| O2 Shared, durable Search caches                   | Adopted, Postgres memo                                                                         | Q-01 repeat, Q-14 | Repeats from 2.7 s engine p50 to about 0.1 to 0.2 s on every instance [E from M] |
| O3 Quantity read before recall                     | Adopted                                                                                        | Q-01              | 0.3 to 0.8 s off each part per pass [E]                                          |
| O4 Extra passes speculative and parallel           | Adopted later, after pass counts are measured                                                  | Q-01 no-data tail | Medium to large on no-data answers [E]                                           |
| O5 Warm everything before traffic                  | Adopted. Guides become static files and the model document a release artefact                  | Q-01 cold, Q-16   | Removes waits up to 22.5 s and 20 s or more [M from code bounds]                 |
| O6 One graph client and read cache                 | Adopted                                                                                        | Q-02              | 0.3 to 1.5 s on a cold build after a search [E]                                  |
| O7 Head first, then resolve                        | Adopted. Seeding the build from the interpreting process is moot once builds run on the worker | Q-02              | Small to medium on built versions [E]                                            |
| O8 CPU-heavy work off the latency path             | Adopted. pyarrow CSV and gzip off the event loop first, async Data Commons clients after       | Q-02, Q-09        | Medium on contention tails [E]                                                   |
| O9 No trace export inside the response             | Adopted, export after the response with CPU allocated                                          | Q-01              | Up to 1 s per traced request [E]                                                 |
| O10 Pacing from the job's estimate                 | Adopted with long poll                                                                         | Q-02, Q-03        | Removes up to 25% poll quantisation, at most 8 s [E]                             |
| O11 Sign longer, reuse longer                      | Declined. No signed URL on the main path                                                       | Q-02              | Small [E]                                                                        |
| O12 Compress the stream                            | Adopted later, after the smaller events ship and Cloudflare pass-through is tested             | Q-01              | 58 KB p50 event to about 10 KB [M sizes]                                         |
| O13 One read returns data and summary              | Adopted as `POST .../versions` with facts                                                      | Q-02, Q-15        | 0.8 to 2 s per `get_data` plus poll quantisation [E]                             |
| O14 Cacheable answer `GET`                         | Adopted as `GET /v2/answers?q=`                                                                | Q-01, Q-04        | About 3 s to under 0.2 s from the edge [E]                                       |
| O15 Long poll and single flight for builds         | Adopted                                                                                        | Q-02, Q-03, Q-15  | Completion seen in milliseconds, no duplicate builds [E]                         |
| O16 Early event and agent-sized answer             | Adopted, `accepted` and the brief view                                                         | Q-01, Q-15        | First event from 1 to 1.4 s to under 0.3 s [E]                                   |
| O17 Memorystore Redis                              | Declined, flip condition in section 15                                                         | Q-01              | Same as O2 with sub-millisecond reads [E]                                        |
| O18 Minimum instances, CPU always allocated        | Adopted                                                                                        | Q-01, Q-12        | Medium, removes cold waits and throttled background work [E]                     |
| O19 Split interpretation from builds into services | Declined. Builds leave the API instead                                                         | Q-01, Q-09        | Medium on mixed-load tails [E]                                                   |
| O20 Upstream asks                                  | Adopted later, owned by others                                                                 | All               | Medium per Data Commons read if the federation hop goes [E]                      |
| O21 Distributed tracing                            | Adopted                                                                                        | Q-12, Q-14        | None alone. Makes O1 to O8 measurable                                            |

Totals: 15 adopted, 3 adopted later, 3 declined.

**Cold question, streamed (browser or SDK).**

| Hop                                             | Budget                                                 | Basis                                         |
| ----------------------------------------------- | ------------------------------------------------------ | --------------------------------------------- |
| Client to Cloudflare to ALB to `api`            | 30 to 80 ms                                            | [E]. The Next.js gateway hop of today is gone |
| Key or token check, limiter upsert, memo lookup | 10 to 20 ms                                            | [E] three indexed Postgres statements         |
| `accepted` flushed                              | by 0.1 s server time, 0.1 to 0.3 s at the client       | [E]                                           |
| Exclusion read and extraction in parallel       | 1.0 to 1.4 s                                           | [M A18 §1]                                    |
| `interpretation` flushed                        | about 1.3 s at the client                              | [E]                                           |
| Recall                                          | 0.3 to 0.6 s, capped 2.5 s                             | [M K-07], cap [A]                             |
| Shapes and place probe                          | 0.3 to 0.6 s, capped 2.5 s                             | [M K-07], cap [A]                             |
| Quantity read (overlapped) and bind             | 1.0 to 1.7 s Gemini, 0.28 s p50 Jev                    | [M A18 §1]                                    |
| `part` flushed                                  | about 3.0 to 3.2 s at the client                       | [E]                                           |
| Observations preview, hedged                    | 0.6 to 1.5 s                                           | [M A18 §1]                                    |
| Dataset inserts, `result`                       | 10 to 20 ms. Memo write after the response             | [E]                                           |
| Total                                           | p50 about 4 s complete, p95 under 10 s, hard stop 15 s | [E]                                           |

**Agent data on a stored version (`get_data` on a known dataset, or `POST .../versions`).**

| Hop                                                                                 | Budget                             | Basis                              |
| ----------------------------------------------------------------------------------- | ---------------------------------- | ---------------------------------- |
| MCP host or client to `api`                                                         | 30 to 80 ms, host location unknown | [E]                                |
| JSON-RPC dispatch, auth, limiter                                                    | 5 to 10 ms                         | [E]                                |
| Dataset and head rows                                                               | 5 to 10 ms, one query              | [E]                                |
| Fingerprint check, only when the last is over 15 minutes old                        | 0, or 0.5 to 1 s capped 2.5 s      | [M K-02], cap [A]                  |
| Facts from stored JSON, labels from the release in memory, brief or markdown render | under 5 ms                         | [E]                                |
| Total                                                                               | p50 0.1 to 0.2 s, p95 1.2 s        | [E] against target 0.6 s and 1.5 s |

**All journeys against A18 §5.**

| Journey                               | A18 target p50 / p95            | Design budget                                                            | Mechanism                                                                                                   |
| ------------------------------------- | ------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| a. First event                        | 0.3 s / 0.5 s                   | 0.1 to 0.3 s [E]                                                         | `accepted` before any upstream call                                                                         |
| a. Interpretation shown               | 1.3 s / 2.5 s                   | 1.3 s / 2.5 s [E from M]                                                 | Extraction stage capped at 5 s                                                                              |
| a. First definite part                | 3 s / 6 s                       | 3.0 to 3.2 s / 6 s [E]                                                   | O1, O3, warm instances                                                                                      |
| a. Complete with observations         | 4 s / 10 s, hard 15 s           | 4 s / 10 s, hard 15 s [E]                                                | O1, hedged preview, one budget                                                                              |
| a. Repeat wording                     | 0.2 s / 0.5 s                   | 0.1 s edge, 0.1 to 0.2 s memo [E]                                        | Edge for JSON, memo for SSE and MCP                                                                         |
| b. Refine                             | 0.6 s / 2 s                     | 0.6 s / 2 s [E]                                                          | Edit by surgery, graph cache, no model                                                                      |
| c. Bytes of a stored version, browser | 0.3 s TTFB / 1 s                | 0.1 s edge hit, 0.3 s miss [E]                                           | Immutable URL at the edge, GCS TTFB 30 to 100 ms on a miss [E]                                              |
| c. Small build under 100k rows        | 5 s / 15 s                      | 5 s / 15 s [E]                                                           | Worker, dispatch 0.1 to 0.5 s [A], 44-member fetch 4.1 s [M K-07]                                           |
| c. Async build, completion seen       | build + 1 s / build + 3 s       | build + 0.2 to 0.5 s [E]                                                 | Long poll, 200 ms poller                                                                                    |
| d. Agent, stored version              | 0.6 s / 1.5 s                   | 0.1 to 0.2 s / 1.2 s [E]                                                 | One call, stored facts                                                                                      |
| d. Agent, small build                 | 5 s / 15 s                      | 5 s / 15 s [E]                                                           | `Prefer: wait` within one tool call                                                                         |
| e. Studio turn                        | API tools under 20% of the turn | one in-region hop per tool call, 20 to 60 ms [E] against a 38 s turn [M] | Fewer tool calls, faster tool p90                                                                           |
| f. Explorer usable                    | 1 s / 2 s                       | under 1 s [E]                                                            | Immutable model document per release at the edge                                                            |
| f. Node read                          | 0.3 s cached, 1.5 s cold / 3 s  | same [E]                                                                 | Graph cache, parallel bounded reads                                                                         |
| g. Instance ready                     | 10 s / 20 s                     | 6 to 20 s [E]                                                            | Imports 3.3 s [M offline], release load, heap freeze 0.6 to 0.8 s [M], no runtime OpenAPI build (1.1 s [M]) |
| g. Request on a new instance          | no extra wait                   | no extra wait [E]                                                        | Startup probe on `/readyz`                                                                                  |

## 10. Cold start and readiness

Lifespan loads, in parallel where independent: settings validation, the policy file, Postgres pools and a schema version check (the instance refuses to start against a database older than its image expects, K-24), issuer keys, the release (graph views, code index, coverage, origin catalogue part, conversion catalogue, model document, entity pack), the Gemini and Jev key checks (token-free, 10 s, only 400, 401, 403 and 404 block start, K-13, G-15), and then the heap freeze. Guides are files in the image and the OpenAPI document is a committed file, so neither is built at runtime.

`/livez` returns a constant and tells Cloud Run the process is alive. `/readyz` returns 200 only after lifespan completes. The startup probe polls it every 2 s for up to 180 s, so scale-out instances take traffic only when warm. With two warm instances and CPU always allocated, release swaps, memo writes and trace export run between requests (K-28).

A release swap rechecks the `current` pointer every 60 s on a background task, builds the new views in a thread, drains requests bound to the old release, and refreezes the heap. The instance keeps serving the old release throughout and stays ready. A deploy needs no warm-up probe script.

The worker uses the same lifespan without the interpretation state. The `release` and `admin` jobs load only what their subcommand needs.

## 11. Configuration

One `Settings` object, validated at start. An unknown, missing or invalid setting stops start-up and names itself (Q-12). The settings reference page is generated from the class in CI.

| Kind                               | Examples                                                                                           | Count [E]                      |
| ---------------------------------- | -------------------------------------------------------------------------------------------------- | ------------------------------ |
| Upstream locations and model names | mixer graph and SDMX URLs, UN Data Commons URL, Jev URL, extraction, bind and decision model names | 8                              |
| Secrets (Secret Manager)           | Gemini key, Jev key, client-address HMAC key, Langfuse keys                                        | 5                              |
| Store locations                    | Cloud SQL instance, database, `frames` and `releases` buckets, queue, worker URL, invoker account  | 7                              |
| Request budgets                    | answer, wait cap, read, write, MCP tool call                                                       | 5                              |
| Worker capacity                    | slots, byte ledger, background reserve                                                             | 3                              |
| Identity                           | website and Studio JWKS URLs, audience                                                             | 3                              |
| Telemetry                          | project, trace sampling, log level, Langfuse host and environment                                  | 5                              |
| Deployment facts                   | CORS origins, public base URL, build commit, environment name                                      | 4                              |
| **Total**                          |                                                                                                    | **about 40 against 289 today** |

Everything else is a constant with a test, or an entry in `policy.yaml` in the repo: limits per tier and class, daily allowances, list caps, job backlog caps, card limits (I-66), and the hedge share, about 20 entries. The six principal secrets, the share-import, verify and live-refresh secrets, the caller HMAC vouching and every `DFO_*_SURFACE` flag go.

## 12. Observability

**Trace propagation.** W3C `traceparent` is accepted from every caller and propagated to the worker (task header), Gemini, Jev and Data Commons calls as OpenTelemetry spans exported to Cloud Trace (O21). The website and the Studio harness send it, so one Studio turn shows model time against tool time against API time. Langfuse keeps prompt-level traces for evaluation, linked by trace id. Every response, cached ones included, carries `Trace-Id` and `Server-Timing`.

**One log line per request** with route template, method, status, problem code, tier, key id, cache result (memo and graph cache hits, edge hits from Logpush), model calls, tokens in and out, model milliseconds, Data Commons calls, hedges fired, reads cut, Postgres milliseconds, compute (CPU) milliseconds, wall milliseconds, time to first event, instance age, a cold flag, release and engine build. The worker writes one line per job phase: created, dispatched, claimed, built, readable, first waiter released.

**Metrics.** Log-based distributions per route class, time to first event, memo and graph cache hit ratios, graph reads cut at 2.5 s, hedges sent, job dispatch latency, job queue length by priority, share of `429` and `503` with `Retry-After`, Postgres CPU from memo and access writes, and Cloud Run CPU, concurrency and instance count joined to latency.

**Latency objectives**, with burn-rate alerts to the existing channel.

| Objective                             | Target             | From |
| ------------------------------------- | ------------------ | ---- |
| First event                           | p95 0.5 s          | Q-01 |
| First definite part, cold             | p95 6 s            | Q-01 |
| Complete answer                       | p95 10 s           | Q-01 |
| Repeat wording                        | p95 0.5 s          | Q-01 |
| Stored version, agent                 | p95 1.5 s          | Q-02 |
| Small build                           | p95 15 s           | Q-02 |
| Background build completion seen      | p50 1 s after done | Q-02 |
| Overload responses with `Retry-After` | 100%               | Q-09 |
| Cost recorded per answer and build    | 100% of requests   | Q-14 |

**Nightly benchmark.** The A18 §6 protocol runs in dev beside the eval: 60 raw questions matched to the production outcome mix, 20 parsed requests, 10 refinements, 10 datasets at 10k, 100k and 250k rows, the Explorer documents and 20 nodes, each cold and warm, JSON and SSE, plus a concurrency sweep at 1, 4, 8 and 16 with a 250k build running in half the runs, and a cold-start run on a tagged revision. Results are kept as JSON baselines with commit, release and engine build. A p95 regression over 20% [A] fails the nightly job.

**What becomes answerable.** The production distribution of every step, how often a graph read is cut, the Studio turn split, cold-start frequency and duration, hit rates per cache, job lifecycle timings, passes per part, and model calls, tokens and compute per answer and per build. None of these can be read today (A18 §6, P-15).

## 13. Where each invariant family lives

| Family (`02-needs.md` §4)                                                 | Home                                                                    | Change                                                                                                                                                                                                                                                                          |
| ------------------------------------------------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. One computed id (I-01 to I-07, I-09 to I-11)                           | `datasets` identity and registry                                        | I-02 is repaired. Identity version 2 keys slots from a fixed taxonomy, so ids no longer move with a graph release (issue #177). New `ds_` prefix, old `spec_` ids map once. I-11's reason ("keep resolve free of writes") no longer holds, because an answer inserts the datasets it names |
| 2. Deterministic edits and replays (I-08, I-12 to I-14, I-29, I-30, I-33) | `datasets` edits, `interpret.describe`, memo stores only agreed answers | I-14 and I-30 change form. A replay reads the stored dataset, so parts stop carrying resubmit entries                                                                                                                                                                           |
| 3. Immutable versions (I-15 to I-22)                                      | `build` content version and store, `platform` jobs                      | I-18 and I-20 simplify. There are no tiers, every version is kept and "pin" means nothing. I-19 takedown is immediate at the origin and reaches the edge within purge latency [A seconds]                                                                                                       |
| 4. Sentence and honest outcomes (I-23 to I-28, I-31, I-32, I-34, I-35)    | `interpret`                                                             | None                                                                                                                                                                                                                                                                            |
| 5. When a number may be stated (I-36 to I-43)                             | `build` held-back years, election, facts, `compute` summable axes       | I-43 is strengthened. The series summary is a stored fact of every version                                                                                                                                                                                                         |
| 6. Units (I-24, I-44 to I-48)                                             | `build.units`, unit binder in `interpret`                               | None                                                                                                                                                                                                                                                                            |
| 7. One facet election (I-49 to I-55)                                      | `build.elect` only                                                      | The second and third copies are deleted (P-06)                                                                                                                                                                                                                                  |
| 8. Provenance and citation (I-56 to I-59)                                 | `build` facts and bundle                                                | None                                                                                                                                                                                                                                                                            |
| 9. Safe files and links (I-60, I-61)                                      | `build` rendering                                                       | I-61 changes. The main path has no signed URL. The size-threshold fallback, if enabled, keeps five-minute, single-object, `no-store` URLs                                                                                                                                       |
| 10. Access and refusals (I-62 to I-64)                                    | `access`, the code registry in `contract/`                              | I-62 changes. A card id still grants read, and write needs the owner. I-63 keeps per-caller daily rationing in one policy, with first-party keys in their own tier                                                                                                              |
| 11. Cards trace to data (I-42, I-65 to I-67)                              | `cards` assembly                                                        | None. A live card whose latest version fails I-67 draws on the last compatible version and says so                                                                                                                                                                              |

IW-01 (closed request schemas) stays as a convention. IW-02 to IW-10 describe today's wire and are replaced by `05-target-contract.md`.

## 14. The new boundary with each consumer

| Consumer                                                                | Owns afterwards                                                                                                                                                                                   | Deletes                                                                                                                                                                                                                                                                                                              |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SDK, Python 25,503 and TypeScript 19,749 hand-written lines today (A10) | Types generated from the released OpenAPI document, `ask`, `edit`, `data` to a dataframe, `compute`, `cards`, one job wait helper, three exception classes by `action`, local cache by `cv_`, CLI | `fetch.py` (1,182 lines) and its TypeScript twin, `strict-fields.json`, the version walk and five-step recovery ladder, redirect and storage handling, identity prediction, four code-to-action tables, the second Search call for the sentence, hand ports of member stacking and column order                      |
| MCP adapter                                                             | Lives in `api` as `mcp`: seven tools, the brief text from the shared renderer, `get_skill` over files in the image, waits inside the 45 s host cap                                                | From ai: data, analysis and presentation MCP services, `get_data` (about 5,000 lines), `run_steps` (2,762), `chart` (2,843), refusal mapping (about 5,000), digests (about 4,500), four HTTP clients (about 2,400), the mint ledger (288), frame and definition stores, engine and spec-kit pins                     |
| Studio harness (ai)                                                     | Agent loop, planner, plan cards, approvals, conversation store, turn budgets, its token issuer and JWKS. Calls `/v2/mcp` over one in-region hop                                                   | Early-build settle, live-refresh principal, recipe replay, the release pairing check, caller-principal forwarding                                                                                                                                                                                                    |
| Website                                                                 | Section 3 list                                                                                                                                                                                    | The 6,131-line gateway when `/api/v1` is removed, rate-limit counters, `proxy-codes.json`, the OpenAPI rewrite, share and share-token tables, share clean-up job, download pin, write-token storage, the hand-written stream union, `view.ts` (2,897 lines) replaced by a small mapper over the brief and full views |
| spec-kit                                                                | Retired                                                                                                                                                                                           | Identity vectors (138 plus version 2), the code registry, unit vectors and scenarios move into `apis/contract/`. The 1.3 MB OpenAPI snapshot and ten pins go. The SDK pulls the document and vectors from tagged apis releases                                                                                       |

## 15. Decisions and the alternatives considered

**AD-1. A Postgres memo, no Redis.** The memo lives in the existing Postgres, which stayed under 15% CPU in 99% of dev minutes (A17 §7). Alternatives: Memorystore Basic 1 GB at about $35 to $40 a month [E], rejected because it needs private services access the applier lacks (A17 §8) and adds a failure mode. Per-instance caches, rejected because they cause C2. Reversal: memo lookup p95 above 20 ms, or memo and access writes above 30% of database CPU.

**AD-2. One API service and one worker.** Alternatives: splitting interpretation into its own service (O19), rejected because once builds leave the API the remaining contention is interpretation with itself, and a second warm service doubles the floor cost and splits the graph cache. A separate synchronous build service, and two queues, rejected as more moving parts than the gate needs. Reversal: interactive p95 above the Q-01 objectives under load with no builds in the process splits the service. For small builds, dispatch p95 above 1 s, or interactive builds waiting behind bulk ones, switches them to a direct call from `api` to the worker.

**AD-3. Every build runs off the API.** Alternatives: inline small builds as today, rejected because CSV parsing under the GIL shares a process with interpretation (C8, the eval-gate stall at 45 s). Cost: a dispatch hop on every first build, 0.1 to 0.5 s [A]. Reversal: the AD-2 gate.

**AD-4. The MCP adapter in the API process.** Alternatives: MCP in ai as a thin HTTP client, rejected because it keeps a hop, a deploy and a contract mirror. Tools generated from OpenAPI, rejected for poor agent ergonomics (`04-state-of-the-art.md`). Cost: MCP specification changes land in an API release. Reversal: a second MCP product with different tools.

**AD-5. One database.** Today Presentation reads the Datasets database through a second pool, and two migration jobs run. Alternatives: keep the two databases, rejected for the cross-database pool and the coupled migrations. A database per module, rejected for the connection budget. Reversal: one schema's load above 40% of instance CPU, or a schema needing different availability, moves that schema to its own instance. Schemas make that a move without a rewrite.

**AD-6. File bytes streamed by `api` and cached at the edge.** Alternatives: the Files door with a 302 to a five-minute signed URL, rejected for the extra hop, `signBlob`, and redirect handling in two repos (A12 C17). A public bucket behind Cloud CDN, rejected because takedown and access policy would live in two places. Cost: first reads of large files hold an `api` connection and pay Cloud Run egress. Reversal: files over 100 MB above 5% of first reads, or `api` memory alerts during streams, adds a 307 to a signed URL above a size threshold.

**AD-7. CPU always allocated with two warm instances.** Alternatives: request-based CPU at min 1 as today, rejected because background work stalls (C15, K-28) and scale-out instances start cold. One always-allocated instance, rejected because a single instance has no redundancy during a release swap or crash. Reversal: a month with peak concurrency under 10 per instance and no request routed to a starting instance allows min 1.

**AD-8. One graph read cache per process.** Alternatives: per-module caches (C9), rejected for repeated reads. A shared Redis read cache, rejected with AD-1. Reversal: Data Commons read volume dominated by repeats across instances, measured by the per-request log line.

**AD-9. The origin authenticates every caller.** Alternatives: a gateway Cloud Run service in front of an IAM-only API (A17 §8), rejected because public policy belongs in the API and a gateway adds a hop. Keeping the website gateway, rejected by P-07. Reversal: Cloud Armor logs showing origin requests without the edge header, or a compliance need for IAM at the service.

**AD-10. Guides static, the model document a release artefact.** Alternatives: the Skills routes and in-memory index, rejected for a 22.5 s cold wait (C14) for content that changes only with commits. Reversal: guides that must vary per release.

**AD-11. Renderings streamed by `api` from the canonical Parquet.** Alternatives: rendering on the worker on request, rejected because a `GET` would start a build. Every format stored at build, rejected for storage. Reversal: rendering above 20% of `api` CPU, or render p95 above 1 s for files under 10,000 rows, adds formats to the build.

## 16. Risks and what is unverified

| #   | Risk                                                                                                               | Measurement that retires it                                                                                                                                                  |
| --- | ------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Storage and egress for keeping every version and streaming files are unmeasured                                    | Version count, bytes per version and first-read bytes per month from the first migration step. Flip at 2 TB a year (Archive class after 180 days unread) or AD-6's threshold |
| 2   | Small builds wait behind large ones in one queue                                                                   | Created-to-claimed p95 and queued time by priority, the AD-2 gate                                                                                                            |
| 3   | Identity version 2 touches every stored dataset, card and share                                                    | A rehearsal on a production snapshot that checks every reference maps to exactly one new id                                                                                  |
| 4   | The API becomes a public, authenticating service for the first time. Guest users are about half of Studio sessions | Token verification failures, anonymous model calls per day and cost per anonymous answer in the first month. A penetration test before the website moves                     |
| 5   | A shared memo serves a wrong answer on every instance until its key changes                                        | Only complete, agreed answers stored. Key on release and engine build. A purge drill per release                                                                             |
| 6   | Data Commons mixer capacity is one or two instances in prod, and 16 concurrent builds plus hedges multiply reads   | Mixer read p95 and concurrent read count. Background admission off when mixer p95 exceeds 1 s [A]                                                                            |
| 7   | Per-step production latency is unreadable today                                                                    | The log line and traces of section 12 in the first step                                                                                                                      |
| 8   | Cloudflare purge by tag on the current plan is unverified [A]                                                      | A purge test on the `api.` host before takedown depends on it. Fallback is purge by URL prefix                                                                               |
| 9   | Cloudflare does not key the cache on `Accept` [A]                                                                  | A test that SSE and markdown requests to `/v2/answers` never receive a cached JSON body                                                                                      |
| 10  | Streaming renders cost `api` CPU                                                                                   | Render CPU share and p95 by size, AD-11                                                                                                                                      |
| 11  | The 256 MiB graph read cache and release state fit in 4 GiB with 40 concurrent requests [A]                        | Memory p99 under the existing 80% alert in the concurrency sweep                                                                                                             |
| 12  | Issuer key rotation or a website outage blocks signed-in writes                                                    | Token failure rate. Issuers publish the next key before use                                                                                                                  |

## 17. Trace

| Decision                                     | Problems               | Needs              | Scenarios              |
| -------------------------------------------- | ---------------------- | ------------------ | ---------------------- |
| AD-1 Postgres memo                           | P-03                   | N-01, N-10         | Q-01, Q-14             |
| AD-2 One API service and one worker          | P-05, P-11, P-15       | N-03a, N-13        | Q-02, Q-09, Q-12       |
| AD-3 Builds off the API, `Prefer: wait`      | P-03, P-05             | N-03a, N-03b, N-10 | Q-02, Q-03, Q-09, Q-15 |
| AD-4 MCP in process                          | P-01, P-04, P-08, P-09 | N-10               | Q-08, Q-15             |
| AD-5 One database                            | P-13, P-16             | N-13, N-15         | Q-10, Q-12             |
| AD-6 Edge-streamed bytes                     | P-07, P-11             | N-03a, N-04        | Q-02, Q-04             |
| AD-7 CPU always allocated, two warm          | P-03                   | N-01, N-13         | Q-01, Q-12, Q-16       |
| AD-8 One graph read cache                    | P-03, P-06             | N-01, N-03a        | Q-01, Q-02             |
| AD-9 Origin authenticates                    | P-07                   | N-11, N-15         | Q-09, Q-13             |
| AD-10 Static guides, model artefact          | P-03, P-13, P-16       | N-06, N-10, N-12   | Q-01, Q-16             |
| AD-11 Streamed renderings                    | P-03, P-05             | N-03a              | Q-02, Q-04             |
| Five rules (section 1)                       | P-01, P-03, P-06, P-11 | N-01, N-03a        | Q-01, Q-04, Q-10       |
| Module boundaries and CI contracts           | P-06, P-12, P-13       | N-14               | Q-10, Q-11             |
| One job protocol with cancel and joining     | P-01, P-05             | N-03b, N-10        | Q-03, Q-08             |
| One request budget, bounded hedged reads     | P-03                   | N-01               | Q-01, Q-16             |
| One settings object, policy file             | P-11, P-14             | N-13               | Q-12                   |
| Tracing, log line, objectives, benchmark     | P-15                   | N-13               | Q-12, Q-14             |
| One limiter, keys, issuer tokens, owners     | P-05, P-07             | N-11, N-15         | Q-09, Q-13             |
| Six schemas, two buckets, every version kept | P-01, P-10             | N-04, N-09         | Q-04, Q-05             |

## Points for the coordinator

1. **Readiness probe.** The fixed choices name an HTTP readiness probe. Cloud Run offers startup and liveness probes. The design uses an HTTP startup probe on `/readyz` and a liveness probe on `/livez`, and keeps an instance serving its old release during a swap.
2. **Public ingress.** Public policy in the API conflicts with today's IAM-only `apis` service, since a load balancer NEG sends no identity token (A17 §8 infers a gateway service as the likelier path). The design sets ingress to internal and load balancer, allows unauthenticated invocation and authenticates in the application, with Cloud Armor's edge header as the network gate. Dev has no edge and keeps ingress all.
3. **Edge cache and bearer keys.** Every caller sends a bearer, and today's Cloudflare rule bypasses the cache when `Authorization` is present. The design caches routes whose bytes are the same for every caller regardless of `Authorization`. Edge hits are then not counted per key, so key usage in `GET /v2/keys` covers origin requests only. `05-target-contract.md` should say so.
4. **Answers and `Accept`.** Cloudflare does not vary its cache on `Accept` [A], so only JSON answers are edge-cached. SSE and markdown repeats are served from the memo.
5. **Two writes on reads.** The rule "GET changes nothing" carries two named exceptions: the answer route inserts the datasets it names, and the limiter counts every origin request. The CI test exempts both by name.
6. **Rendering versus "no GET builds".** `GET .../rows` renders formats and layouts from the canonical Parquet in `api` as a stream. The design treats this as a representation and keeps the default CSV on the worker, with a measured flip (AD-11).
7. **Release cadence.** The fixed choices are silent on it. Folding the three catalogue jobs into one `release` job at a 15-minute tick would delay new imports compared with today's 2-minute tick (K-23). The design keeps the 2-minute tick, with each run exiting at once when nothing changed.
8. **Schema list.** "Schemas for datasets, versions and jobs, cards, access, memo" is read as six schemas: `datasets`, `versions`, `jobs`, `cards`, `access`, `memo`.
9. **Worker concurrency and dev cost.** The fixed choices give the worker min 1 and max 4 without a concurrency. The design sets concurrency 4 under the byte ledger and 16 dispatches, which multiplies concurrent mixer reads (risk 6). Min 1 in dev adds about $40 to $60 a month [E].
10. **Backlog cap.** Today's cap of 20 applies to asynchronous builds only. With every build passing through jobs, interactive jobs get a cap of 64 [A] and background jobs keep 20.
11. **`interpret` imports from `build`.** The earlier rule allowed `build.elect` and `build.held_back` only. The unit binder also needs the declared unit recipes, so the design allows `build.units` as a third entry point.
