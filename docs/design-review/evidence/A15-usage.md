# A15: production usage evidence

Collected 2026-12-12. All PostHog calls were read-only (`projects-get`, `project-get`, `read-data-schema`, `execute-sql`, `query-llm-traces-list`). Aggregates only; no person rows, no IP addresses, no query text.

## Bottom line

PostHog holds browser and website-server analytics for the DFO website. It holds no API-call, SDK, MCP-tool or LLM-trace data. Nothing in PostHog shows how `/api/v1` routes are called, by whom, how often, how slowly, or how they fail. The only API-shaped signal is the website's own Search and Studio product events, and one timing pair (`ms`, `engineMs`) on Search events.

## 1. Which PostHog project

- One project is visible: id 290095, name "Default project", EU cloud (`eu.i.posthog.com`), created 2026-10-01, timezone UTC. `projects-get` returned only this one, so no other project needed checking.
- It holds DFO data. Evidence: the event names (`search.query`, `studio.prompt`, `guest.wall_hit`, `share.create`, `embed.view`) match `website/src/lib/events/track.ts`, `browserEvents.ts` and `docs/analytics.md` in the website clone. That doc states `track()` forwards every event server-side to PostHog (EU cloud) via `sendEventToPosthog()` in `src/lib/events/posthog.ts`, adding `environment`, `page`, `signed_in`, `country`. Page paths are `/docs`, `/data`, `/studio`, `/graph-explorer`, `/embed`, `/login`.
- Project settings: autocapture off (`autocapture_opt_out: true`), session recording off, IP anonymised, console-log and performance capture on. Product intents recorded: product analytics (onboarded), endpoints and LLM analytics (intent only, no data).
- The `environment` property splits production from staging. Staging is about 2,100 of 31,000 events in 90 days. Internal engineers are flagged by `internal_eng`.

## 2. Events captured

Window: 90 days to 2026-12-12 (all environments, all traffic). Events with no data in 30 days (all PostHog system or LLM or MCP events) are listed at the end. People are `uniq(person_id)`; a non-consenting, signed-out visitor gets a fresh random id per event, so people counts are upper bounds on visitors.

| Event | 30d | 90d | First seen | Class |
|---|---:|---:|---|---|
| `page.view` | 17,127 | 17,127 | 2026-11-26 | page view |
| `studio.prompt` | 1,208 | 3,939 | 2026-10-07 | question (Studio) |
| `studio.card` | 1,085 | 3,832 | 2026-10-07 | result (Studio chart, table or key number) |
| `studio.session_end` | 586 | 1,731 | 2026-10-07 | Studio session |
| `search.query` | 449 | 1,650 | 2026-10-07 | search question answered |
| `search.empty` | 188 | 596 | 2026-10-07 | search, no result |
| `embed.view` | 13 | 496 | 2026-10-14 | embed render |
| `share.create` | 119 | 293 | 2026-10-07 | share |
| `search.edit` | 186 | 252 | 2026-10-21 | search refinement |
| `share.open` | 119 | 228 | 2026-10-23 | share |
| `studio.sheet` | 226 | 226 | 2026-11-30 | Studio layout control |
| `auth.signin` | 85 | 215 | 2026-10-07 | auth |
| `guest.wall_hit` | 66 | 200 | 2026-10-07 | guest limit reached |
| `gallery.open` | 66 | 147 | 2026-10-26 | gallery (none after 2026-11-20) |
| `search.studio_handoff` | 47 | 139 | 2026-10-08 | search to Studio |
| `studio.panel_page` | 138 | 138 | 2026-11-29 | Studio layout |
| `search.abandon` | 60 | 94 | 2026-10-21 | search |
| `search.action` | 39 | 73 | 2026-10-24 | search |
| `studio.plan` | 64 | 64 | 2026-11-29 | Studio layout |
| `studio.card_select` | 64 | 64 | 2026-11-30 | Studio layout |
| `studio.new_session` | 43 | 43 | 2026-11-30 | Studio layout |
| `studio.focus` | 32 | 32 | 2026-11-30 | Studio layout |
| `feedback.submit` | 5 | 31 | 2026-10-07 | feedback |
| `studio.panel` | 23 | 23 | 2026-11-30 | Studio layout |
| `share.copy` | 19 | 19 | 2026-11-24 | share |
| `studio.change` | 17 | 17 | 2026-11-29 | Studio layout |
| `studio.download` | 17 | 17 | 2026-11-24 | download |
| `data.view` | 13 | 13 | 2026-11-28 | embed data card |
| `search.error` | 3 | 12 | 2026-10-24 | error |
| `studio.route_back` | 2 | 2 | 2026-11-28 | Studio to search |

Classification against the brief:
- Page views: `page.view` (path in `page`; started 2026-11-26, so volume before that is not recorded).
- Search and question: `search.query`, `search.empty`, `search.edit`, `search.abandon`, `search.action`, `search.error`, `studio.prompt`.
- Dataset and download: `studio.download` (17 in 90 days), `data.view`, `share.*`, `embed.view`. There is no event for a Datasets API export, bulk download or mint.
- Chart: `studio.card` (kind `chart`, `table`, `key_number`), `studio.card_select`. No graph or explorer event exists, although `/graph-explorer` has page views.
- Graph or explorer events: none.
- API-call events: none. MCP or agent events: none. SDK events: none.
- Errors: `search.error` only (12). No `$exception` event exists in the taxonomy, and Sentry carries browser errors per `docs/analytics.md`.

Not seen in 365 days: every `$ai_*`, `$mcp_*`, `mcp*`, `api*`, `sdk*` event and `$exception`. The only entries in the taxonomy are PostHog defaults with no data.

## 3. Is server-side API traffic instrumented in PostHog?

No. PostHog holds only events the website's `track()` emits. They fire from browser code (via `POST /api/events`) or website server code. No event carries a route, HTTP status, latency, caller or client type for `/api/v1`. Calls from the Python SDK, the TypeScript SDK, the MCP server (the `/mcp` endpoint) and third-party scripts leave no PostHog event. `$virt_mcp_harness` exists as a property but is empty everywhere, as no MCP event exists.

The tool `query-llm-traces-list` over 90 days (no test-account filter) returned zero traces. LLM analytics holds no data for DFO.

Where API-level data is recorded (from `website/docs/analytics.md`, not readable by this session):
- Website request log: one JSON line per request in Cloud Logging, with `caller`, `method`, `path`, `kind`, `status`, `finished`, `bot`, `agent` (browser or other), `agent_name`, `tier` (key, visitor, address), `source` (`docs_playground`).
- API key usage line: `keyId`, `accountId`, `surface` (`api` or `datasets`), `outcome` (`allowed`, `limited`, `invalid`).
- Event lines: every `track()` event is also written to stdout as `message = "event"`.
- Website database: an `event` table, with the same events plus rows PostHog does not receive.
- Search service: one INFO line per resolve carrying `trace_id` (conformance C181); Langfuse holds eval experiments.
- Datasets API: `Server-Timing` headers report `db_transactions`, `sign_blob_calls`, `permit_wait_ms`, `sdmx_requests`, `graph_requests`.

## 4. Aggregates

### Data quality caveats (read first)

1. Production only, non-internal, unless stated. All-environment figures are higher (staging about 2,100 events; internal engineers about 980).
2. Oct 7 to Oct 23: events were forwarded without a user agent, so PostHog labels 6,972 events "Automation" (category `no_user_agent`). That is a forwarding artefact, not automated callers. Of `studio.prompt` events labelled bot, all 2,065 fall in Oct 7 to Oct 23 and none carry a recognisable crawler UA. Later events are labelled Regular. Real bots are about 90 events (Headless Chrome 75 on one afternoon, spoofed Edge 8, curl 2, Asana 2). Treat the Oct 7 to 23 window as unclassified, not as bot traffic.
3. `ms`, `engineMs` and `outcome` on search events exist only from 2026-10-21. `page.view` exists only from 2026-11-26. Studio layout events exist only from 2026-11-29. Weeks before those dates are not comparable.
4. First and last weeks are partial (week of 2026-10-05 starts Oct 7; week of 2026-12-07 ends Dec 12).
5. Week of 2026-10-12 contains the launch spike: 508 `search.query` and 1,115 `studio.prompt`. It also holds 480 `embed.view` from a single visitor id, so read that as one embed on a heavily viewed page or a test, not 480 readers.
6. Consent: events from a signed-out, non-consenting visitor are still sent but with a random per-event id, so uniqueness cannot be established. Page views are sent whatever the consent.

### Weekly volumes (production, non-internal; weeks start Monday)

| Week | search.query | search.empty | search.edit | studio.prompt | studio.card | studio.session_end | share.create | share.open | page.view |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10-05 (partial) | 55 | 20 | 0 | 266 | 321 | 82 | 30 | 0 | n/a |
| 10-12 | 508 | 191 | 0 | 1,115 | 1,092 | 409 | 63 | 0 | n/a |
| 10-19 | 138 | 40 | 3 | 403 | 421 | 185 | 26 | 7 | n/a |
| 10-26 | 129 | 38 | 25 | 237 | 246 | 116 | 13 | 79 | n/a |
| 11-02 | 118 | 50 | 21 | 231 | 196 | 145 | 14 | 16 | n/a |
| 11-09 | 115 | 48 | 13 | 329 | 255 | 143 | 24 | 18 | n/a |
| 11-16 | 116 | 46 | 97 | 300 | 292 | 123 | 54 | 43 | n/a |
| 11-23 | 43 | 20 | 16 | 154 | 130 | 56 | 10 | 19 | 3,219 |
| 11-30 | 36 | 15 | 6 | 70 | 68 | 29 | 3 | 15 | 7,714 |
| 12-07 (partial) | 34 | 9 | 3 | 168 | 169 | 92 | 4 | 14 | 5,420 |

Other weekly series (same filter): `auth.signin` 9 to 51 a week (peak week 10-12 with 51; 9 in the last week); `guest.wall_hit` 5 to 63 a week (63 in week 10-12, about 13 a week since); `search.studio_handoff` 3 to 49 a week (49 in week 10-12, 3 to 13 since); `search.abandon` 1 to 13 a week; `feedback.submit` 1 to 13 a week (stopped after week 11-23); `studio.download` 7, 1, 9 in the last three weeks.

Reading: Search and Studio demand peaked at launch (week of Oct 12) and settled at roughly 115 searches and 250 to 330 Studio prompts a week through mid-November. Both then fell by about half, with the lowest week at Nov 30. Website page views are 3,000 to 7,700 a week but only since Nov 26 and mostly the home page.

### Funnel: question, result, download or chart

Window: 2026-10-24 to 2026-12-12, production, non-internal. Steps are event counts, because person-level joins are unreliable (see caveat 6).

Data Search (joined on `searchId`):

| Step | Count | Conversion |
|---|---:|---:|
| Searches answered (`search.query` or `search.empty`) | 838 | 100% |
| With a result (`search.query`) | 608 | 72.6% |
| With no result (`search.empty`) | 230 | 27.4% |
| Handed to Studio (`search.studio_handoff`) | 52 | 6.2% of answered |
| Refined in place (`search.edit`) | 107 | 12.8% of answered |
| Abandoned (`search.abandon`) | 56 | 6.7% of answered |

There is no PostHog event for downloading or charting from a data search result. Downstream steps happen in Studio.

Studio:

| Step | Count | Ratio |
|---|---:|---:|
| Prompts (`studio.prompt`: 818 new, 680 follow-up, 26 apply-choice) | 1,524 | 100% |
| Cards shown (`studio.card`: 908 chart, 351 key number, 130 table) | 1,389 | 0.91 cards per prompt |
| Sessions ended (`studio.session_end`) | 715 | median 1 turn, p90 4 turns |
| Sessions with zero cards | 218 | 30.5% of sessions |
| Sessions with at least one pin | 25 | 3.5% of sessions |
| Guest sessions | 345 | 48.3% of sessions |
| Downloads (`studio.download`: 10 chart, 7 table) | 17 | 1.2% of cards |
| Shares created (`share.create`) | 128 | 9.2% of cards |

Share kinds created: conversation snapshot 65, canvas live 17, search live 14, card live 12, card snapshot 10, canvas snapshot 5, search snapshot 4. Opens: conversation snapshot 186, card 16, canvas 4, search 1. Shared conversations are the dominant reuse path; downloads are rare.

Caveat: `studio.download` is only 17 events and began 2026-11-24, so it is mostly unobserved for the earlier window. Datasets API exports from other callers are invisible here.

### Traffic by feature or page group

`page.view` since 2026-11-26 (production, non-internal; 16,353 views):

| First path segment | Views | Share |
|---|---:|---:|
| `/` (home) | 14,605 | 89.3% |
| `/docs` | 711 | 4.3% |
| `/data` | 422 | 2.6% |
| `/studio` | 351 | 2.1% |
| `/login` | 85 | 0.5% |
| `/s` (shared item) | 47 | 0.3% |
| `/about` | 37 | 0.2% |
| `/library` | 32 | 0.2% |
| `/graph-explorer` | 28 | 0.2% (7 visitors) |
| `/ai-policy`, `/embed.js`, others | under 10 each | |

Home page dominates, likely because Search and Studio are launched from the home page, so page views understate feature use. Docs get 711 views. `/graph-explorer` gets 28.

Studio card sources (production, since 2026-10-24; 1,389 cards): provenance-tagged sources 922 (66%), UN Data Commons-style `undata/p/*` 253 (18%), `dc/base/*` 198 (14%), ad-hoc `spec_*` ids 16 (1%). Top provenance sources: OECD Creditor Reporting System 116 chart cards, World Bank International Debt Statistics 82, OECD DAC1 58, OECD DAC2A 49. Top `dc/base` source: World Development Indicators (42 chart cards). Health and SDG series (WHO, SDG, UNICEF) account for about 190 cards. Units seen most: US Dollar, Percent, International Dollar.

Traffic by API route: not available (section 3).

### Split by client type

No property separates website, SDK, MCP and other API callers. All PostHog events are website-originated.
- `signed_in` and `guest` separate signed-in from guest users (48% of Studio sessions are guests; `guest.wall_hit` 200 times in 90 days shows the 5-prompts-a-day guest limit is reached).
- `$virt_traffic_type` is Regular for about 99.9% of events since 2026-10-24.
- `source` on search events: `typed` 297 queries, `example` 136, `permalink` 109 plus 7, `share` 39, `refine` 1, `version_link` 1 (from the events that carry it, since 2026-10-21). Example chips account for 136 of about 590 sourced searches (about 23%).

### Latency (search only; production, non-internal; since 2026-10-21)

`ms` is client time from the post start to the event; `engineMs` is the engine's `done.elapsed_ms`.

| Event | n with timing | p50 ms | p90 ms | p99 ms | engine p50 / p90 / p99 ms |
|---|---:|---:|---:|---:|---|
| `search.query` | 611 | 3,112 | 7,647 | 23,487 | 2,738 / 6,774 / 20,890 |
| `search.empty` | 230 | 3,452 | 9,623 | 87,550 | 2,979 / 8,665 / 36,225 |
| `search.edit` | 184 | 801 | 2,429 | 8,688 | 649 / 1,992 / 8,567 |
| `search.abandon` | 68 | 2,033 | 10,209 | 59,735 | not recorded |
| `search.error` | 11 | 279 | 38,129 | 54,311 | not recorded |

Engine time is about 88% of client time, so the transport and website hop add roughly 350 to 450 ms at the median. The no-result tail is the slowest: a p99 of 88 seconds against the engine's 45-second deadline (`SEARCH_REQUEST_TIMEOUT_S`) suggests client-side waiting, retries or a stalled connection; engine p99 on the same events is 36 s. No timing exists for dataset reads, mints, exports, Graph or Presentation calls, or for Studio turns.

### Errors and outcomes

Search outcomes (events carrying `outcome`; production, non-internal, since 2026-10-21):

| Outcome | Count | Share |
|---|---:|---:|
| `definite` (resolved) | 552 | 64% |
| `no_data` | 216 | 25% |
| `catalogue` (catalogue answer) | 41 | 5% |
| `mixed` | 18 | 2% |
| `declined` | 9 | 1% |
| `candidates` | 5 | 0.6% |
| `unsupported` | 0 | not observed |

Another 655 `search.query` and 246 `search.empty` events (before 2026-10-21) carry no `outcome`; their `kind` was `resolution` (655) and `catalogue` (26) for queries, `resolution` 227 and `declined` 19 for empties. Caveat: `candidates` is emitted by `search.empty` (5), so a candidates result counts as an empty event; `unsupported` never appears and may be folded into `no_data` or `declined`.

Failures: `search.error` 12 in 90 days (permalink 7, retry 2, typed 2, 1 unset), 0.4 a week in the last month. That is 1.4% of answered searches. Studio turn failures, HTTP statuses, 429s (`limited`) and API errors are not captured in PostHog.

Examples of question types (paraphrased, not verbatim): bilateral aid to a named country by year; a debt indicator for a group of countries; a health-spending or SDG indicator for a region; a ranking of donors. No query text was read.

### Rarely or never used

Used 30 times or fewer in 90 days, production: `studio.route_back` (2), `studio.change` (17, 2 users), `studio.download` (17), `data.view` (13, only 2026-11-28 to 11-30), `share.copy` (19), `studio.focus` (32), `studio.panel` (23). Zero: any `unsupported` search outcome; any graph explorer event; any SDK, MCP or API event. `gallery.open` has been silent since 2026-11-20. `embed.view` has 13 views in 30 days (480 of its 496 came from one visitor in one week). `/graph-explorer` has 28 page views from 7 visitors in 16 days.

## 5. LLM analytics

`query-llm-traces-list` returned no traces for the last 90 days (filter test accounts off). The taxonomy lists `$ai_generation`, `$ai_trace`, `$ai_span` and the rest as "not seen in the last 30 days", and a 365-day count of every `$ai_*` event is zero. The search engine's LLM calls (Gemini; Langfuse experiments in the nightly eval) are traced in Langfuse, not PostHog. No trace counts, latency or cost per day can be reported from PostHog.

## 6. Other sources checked from the shell

### GitHub workflows

`gh api repos/DevelopmentFinanceObservatory/apis/actions/workflows` lists 15 repo workflows: advisory-scan, bundle-round-trip, CI, datasets-bench, deploy-dev, deploy-prod, deploy, eval-gate, eval-nightly, eval-request, eval-sync, full-grids, migrations, prose, sdmx-live.
- Eval nightly: runs daily at about 04:28 UTC, last five all `success` (2026-12-08 to 12-12). The 2026-12-12 run reports "645 eligible cases; 167 unmarked failing checks; 0 checks lost to infrastructure", recorded as a Langfuse experiment (`apis-search/nightly-20261212T042819Z ...`) and a run record uploaded to GCS (`gs://<bucket>/apis-search/<run_id>/`). The run summary measures answer correctness, not latency; a latency series is not published by the workflow.
- Datasets bench: `workflow_dispatch` only; no runs exist (`gh run list` is empty). It would upload a JSON report with p50 and p95 and `Server-Timing` counts as an artifact. No stored measurement.

### Recorded latency and load measurements in the repo

| Source | What it measured | Numbers |
|---|---|---|
| `baselines/eval-latency.json` (committed 2026-10-05; script `scripts/measure_corpus_latency.py`) | Live engine, 4 golden Search cases, 5 runs each, 45 s deadline | Per-case wall time 19.2 s minimum, median of case maxima 23.2 s, worst 34.1 s; no run timed out; all statuses `definite` |
| `docs/dcp-api-usage.md` | 44-member dataset fetch against the SDMX upstream | One request per member: median 10.2 s; one request naming all 44 variables: 5.4 s; four concurrent chunks of about 11: 4.1 s (fastest). A single combined request fails past about 70 to 80 variables on a 254-entity scope |
| `docs/sdmx-standard-coverage-probe.md` | Per-pair SDMX round trips (`LifeExpectancy_Person`) | 1 call 0.191 s; 10 calls 1.911 s; 60 sequential calls 11.857 s (0.198 s each); a single batched graph call for the same shape 0.302 s; verdict: inside the 45 s timeout with a 3.8x margin |
| `docs/mint-member-concurrency-measurement.txt` and `.json` (measured 2026-08-10, 0.15 s simulated per member) | Mint member concurrency | 8 members: 1.235 s at concurrency 1 (speedup 0.97); 0.311 s at concurrency 4 (3.85x); 4 members at concurrency 4: 3.87x. It is a simulated 0.15 s fetch, not production |
| `docs/datasets-sync-ceiling.md` | Admission and the async worker (design limits, not measurements) | Sync budget 100,000 rows and 40 requests; async ceiling 2,000,000 rows and 800 requests; run deadline 1,500 s after claim; slow sender capped at 30 s. These are configured limits |
| `docs/dcp-api-usage.md` (limits) | Concurrency caps | Datasets read 8, work 6 (4 for outside callers), mint member 16; Search variable 8, SDMX total 20; Presentation components and frames 4 each |
| `scripts/README.md` | `bench_datasets.py` | Describes cold and warm mint, definition GET, snapshot read and 20 concurrent warm GETs reported as p50 and p95; no stored results in the repo |
| `deploy/README.md` | Cloud Run service concurrency | No latency number recorded |

Search latency from these two sources agrees roughly with production: golden queries take 19 to 34 s in the 5-run live bench while the production median is 3.1 s and p99 23.5 s. The goldens are deliberately timing-claim cases and are slow by selection, so they are not a production sample.

## 7. What the data cannot show

- Anything about `/api/v1`, per route, per surface (Search, Datasets, Graph, Presentation, Skills): volumes, status codes, latency, payload sizes, rate-limit hits.
- Who calls: SDK versus MCP versus website versus scripts. Python and TypeScript SDK adoption, versions, retries.
- MCP use: tool-call counts, which tools, failure rates, agent intents, harness mix.
- Dataset exports, mints and async operations: counts, sizes, durations, failure kinds.
- Graph API and Presentation API use in any form; only the page `/graph-explorer` has any traffic.
- Any funnel that begins outside the website. Returning-user behaviour (visitor ids are per-consent or random).
- Latency for anything except Search events, and for the live Studio turn.
- Cost of LLM calls.
- The period before 2026-10-21 (no outcome and no timing) and before 2026-11-26 (no page views).

## 8. Unanswered usage questions and where the answers probably live

| Question | Probable source |
|---|---|
| Requests, status codes and latency by `/api/v1` route and surface | Cloud Logging request logs of the `apis` Cloud Run service (`dfo-apis`); the website proxy's `request` lines with `kind`, `path`, `status`, `agent` |
| Split by caller type (browser, SDK, MCP, other) | Website request log `agent` and `agent_name`; `/mcp` lines; user-agent of SDK clients; `x-dfo-commit` header |
| API key usage, rate-limit pressure, 429s | `api key call` lines (`outcome`: allowed, limited, invalid); `tier` on request lines |
| Search latency in the service, outcome mix and warnings | dfo-apis `resolve` log line with `trace_id` (C181); Langfuse for LLM spans and cost |
| LLM cost and tokens per day | Langfuse (the nightly eval writes experiments there); provider billing for Gemini |
| Datasets mint, export and async-operation counts and durations | Datasets API `Server-Timing`; `datasets.operation` table in the Postgres store; job logs |
| Studio turn failures and latency | Website request log for `POST /api/studio/turn`; website `event` table; Sentry |
| SDK and MCP adoption, versions | PyPI and npm download statistics; MCP server logs in the `ai` repo; the `sdk` repo issue tracker |
| Raw question text and its categories | Website `event` table (first 500 characters of search queries); needs a privacy review before use |
| Per-user retention | Website `event` table with signed-in `user_id`; PostHog is too thin because of anonymous ids |
| Whether Search, Datasets and Graph are used independently or via Studio | Request logs joined on path and caller |

Suggested next steps for the design review, in order of value: (1) read Cloud Logging for 30 days (route, status, latency, `agent`) and report volumes by route and caller type; (2) confirm in the website's `event` table the pre-2026-10-21 period and the 480-view `embed.view` visitor; (3) decide whether the redesign adds server-side per-request events to PostHog (route, status, latency, client, SDK version), since PostHog cannot answer any API question today.

## Appendix: method

- Skills loaded with `learn`: querying, analytics, hogql. Events confirmed by `read-data-schema` before each query. Test filter: `properties.environment = 'production'` and `internal_eng` not true, applied in SQL (the project's default test-account cohort was not used, so counts may differ slightly from the PostHog UI).
- Funnel windows start 2026-10-24 to avoid the no-user-agent forwarding period and the period before outcomes existed.
- Property types: `ms` and `engineMs` numeric. `studio.session_end` carries `cards`, `turns`, `pins`, `guest`. No event carries a route, status or client property.
