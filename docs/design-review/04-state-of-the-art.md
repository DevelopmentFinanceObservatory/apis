# State of the art: standards and practices for the DFO API

Source is evidence file A14 (2026-12-12). A14 could not read datatracker.ietf.org, rfc-editor.org, spec.openapis.org or modelcontextprotocol.io. Most statuses below rest on A14's prior knowledge (tag K) or search summaries (tag S). Where A14 marks a status as unconfirmed, this list marks it "status unverified", and the design must not depend on the draft's final form.

Audience is agents and developers first. Public policy (keys, limits, versioning, cache rules) sits in the API service. The stack stays on GCP, with additions costed.

## Resource modelling and naming

- Recommendation: model nouns with a small fixed set of methods (Get, List, Create, Update by `PATCH`, Delete). Use `POST ...:verb` only for actions with no resource shape, such as `:resolve`, `:check`, `:refresh`, `:cancel`. A result with identity and a lifecycle is a resource.
- Source: Google AIP-121, 122, 131 to 136 (vendor guideline); Azure and Zalando REST guidelines (vendor guidelines). All K.
- DFO: no `GET` writes. `GET /datasets/{id}` becomes a pure read, and a `POST` creates a version. One JSON naming convention (snake_case, as today), and one conventions page that lists standard and custom methods.

## Errors

- Recommendation: RFC 9457 problem details with an absolute, stable `type` URL, a machine-readable code registry, and a recovery block (`retryable`, `retry_after_seconds`, `alternatives`, `next_actions`). Three classes: fix the input, retry or choose, service fault.
- Source: RFC 9457 (published RFC, July 2024, K); Google AIP-193, Stripe and GitHub error shapes (vendor guidelines); W3C Trace Context for `trace_id`.
- DFO: keeps RFC 9457 and `/codes/{code}`. Declares per route which codes it can return, and lets the MCP server pass problems through nearly unchanged. Addresses Q-08.

## Long-running work

- Recommendation: `202` with `Location` and `Retry-After` pointing to an operation resource (`status`, progress, `response` link, `error` as a problem, cancel). Poll returns `200` while running. The client states patience with `Prefer: respond-async` and `Prefer: wait=N`, and the server echoes `Preference-Applied`.
- Source: RFC 9110 section 15.3.3 and RFC 7240 (published RFCs, K); Google AIP-151 and Azure status monitor (vendor guidelines).
- DFO: one operation shape for every `202`, one job protocol with cancel (Q-03). A successful operation links to the immutable `content_version` URL. Budgets are advertised in `capabilities`. Webhooks deferred (see the last section).
- MCP tasks moved to an extension in a 2026-07-28 revision per one search result, status unverified. Do not tie the operation resource to that form.

## Idempotency and retries

- Recommendation: make `POST /datasets` naturally idempotent by deriving the id from a canonical hash of the spec. Accept `Idempotency-Key` on operations and exports, stored 24 hours with a request fingerprint. Retry only safe or idempotent calls, with backoff, jitter and `Retry-After`.
- Source: draft-ietf-httpapi-idempotency-key-header, IETF draft, revision -09 per search, status unverified; the design must not depend on its final form. Stripe (vendor, K), Google AIP-155 `request_id`, Azure `Repeatability-Request-ID`. RFC 9110 section 9.2 on safe methods (K).
- HTTP QUERY: one search result gives RFC 10008, status unverified. Tooling support is thin. Keep `POST` for body reads, mark them safe (`readOnlyHint`, an `x-safe` extension), and plan a `QUERY` alias behind a flag.
- DFO: P-01 and P-05. A timed-out mint should not leave callers keeping a ledger.

## HTTP caching, validators and immutable content

- Recommendation: content-addressed URLs per `content_version` with `Cache-Control: public, max-age=31536000, immutable`, strong `ETag` and `Repr-Digest`. The "latest" pointer gets a 60 second TTL plus `stale-while-revalidate` and answers `304` on `If-None-Match`. Send `Vary: Accept` only where needed. Keep trace ids out of shared-cacheable responses.
- Source: RFC 9110, 9111, 8246, 5861, 9213, 9211, 9530 (published RFCs, K); RFC 5829 `latest-version` links and RFC 7089 Memento (published RFCs, K).
- DFO: Q-04. A cache matrix by route class, tested in CI. For public files, a stable public URL replaces the five-minute signed `302`. Signed URLs stay for non-public tiers. Verify `CDN-Cache-Control` support on the actual front, which A14 did not.

## Pagination and partial responses

- Recommendation: opaque cursor tokens bound to the query (`page_size`, `page_token`, `next_page_token`), one list envelope, a `next` URL in the body plus `Link: rel=next`. Partial responses by `fields` or named `view=summary|full`. Equality filters plus `q`. `expand` with a depth cap, only where a second call is the common case.
- Source: Google AIP-157, 158, 160, 161; Stripe `expand`; JSON:API sparse fieldsets (vendor guidelines); RFC 8288 `Link` (published RFC). All K.
- DFO: one envelope across Graph, Skills and new lists. Named views cache better than free field masks. No full filter grammar until a consumer needs it.

## Streaming versus buffered answers

- Recommendation: one URL, `Accept` selects JSON or SSE. The final `result` event equals the buffered body, proved by a conformance test. Typed events (`start`, `progress`, `result`, `error`, `done`), a sequence `id` on every event, `Last-Event-ID` replay for a short window, heartbeats about every 15 seconds. Mid-stream failure is an `error` event, since the status is already sent.
- Source: WHATWG HTML Standard, server-sent events (living standard, K); Anthropic and OpenAI streaming APIs (vendor guidelines).
- DFO: Q-17. Check the gateway and Cloud Run pass the stream unbuffered. A14 marks that unconfirmed.

## Versioning, deprecation and sunset

- Recommendation: one major mechanism, `/api/v1`, with additive evolution inside it and a tolerant-reader rule for new enum members. Publish a compatibility policy. Signal retirement with `Deprecation`, `Sunset` and `Link: rel="deprecation"`, and mark `deprecated: true` in the description.
- Source: RFC 9745 `Deprecation` (published RFC, March 2025, Proposed Standard, S); RFC 8594 `Sunset` (published RFC, K); Google AIP-180, 181; Kubernetes deprecation policy (vendor policy).
- DFO: Q-06 asks six months' notice. Make the unversioned `/api` a `308` to `/api/v1`. Keep `schema_version` only inside stored artefacts. oasdiff `breaking` is a required CI check against the last released spec.

## Rate limiting and overload

- Recommendation: `429` with `Retry-After`, and `503` with `Retry-After` for shed load. Tiers published in `capabilities`: anonymous, identified, first-party. Cost-based admission and per-route concurrency limits for expensive routes (resolve, materialisation). Problem-details bodies on `429`.
- Source: RFC 6585 and RFC 9110 (published RFCs, K). `RateLimit` and `RateLimit-Policy` fields: draft-ietf-httpapi-ratelimit-headers, IETF draft, revisions -09 to -11 per search, syntax changed between drafts, status unverified. If emitted, pin a revision and treat as informational. GitHub headers are the pre-standard practice.
- DFO: Q-09 wants one declared policy. Behind the gateway the origin sees the gateway's IP, so forward a trusted client IP or use a signed internal principal. A global LLM spend cap returns `503`.

## Authentication and API keys

- Recommendation: soft identification for keyless callers (`User-Agent`, optional `mailto`, optional free key) that moves them to a higher tier. First-party callers use a signed internal principal.
- Source: OpenAlex polite pool, Crossref polite pool, Data Commons `X-API-Key` (vendor practice, K). For MCP over HTTP, A14 names an OAuth resource-server model with RFC 8707 and RFC 9728 (published RFCs, K, revision dates unverified).
- DFO: P-07. Not surveyed further. A14 has no section on key issuance, rotation, scopes or write tokens such as `x-dfo-write-token`. Designers need other evidence.

## Description formats and contract testing

- Recommendation: one OpenAPI document as the contract, committed to the repo, with explicit `operation_id`, every problem code declared per route, and `deprecated` flags. Gate with Spectral (a DFO ruleset), oasdiff and Schemathesis (stateful, using `links`). Describe multi-step flows in Arazzo. Generate SDK cores from the description.
- Source: OpenAPI 3.1 with JSON Schema 2020-12 (published specifications, K). OpenAPI 3.2 (September 2025 per search, adds `query` and `itemSchema` for SSE) has status unverified. The primary page was not read, so do not depend on 3.2. Arazzo 1.0.1, January 2025 (S); a 1.1.0 is unconfirmed. Tooling is vendor practice.
- DFO: P-02, Q-07 and N-11. FastAPI emits 3.1. Describe SSE with `itemSchema` or an `x-` extension on 3.1.

## Agent-facing design

- Recommendation: a few task-level MCP tools, not one per endpoint. Concise and detailed response modes, default responses small, truncation markers that say how to fetch more, bulk data by file link. Tool descriptions written as prompts and tested on realistic tasks. `outputSchema`, `structuredContent` and tool annotations (`readOnlyHint`, `idempotentHint`). Errors that say what was wrong, what is valid and what to do next. `next_actions` links in responses.
- Source: Anthropic, "Writing effective tools for agents" (vendor guideline, K); MCP specification. Latest revision 2026-07-28 and its changes rest on one search result, status unverified, so pin tool contracts to features, not a revision date. `llms.txt` (community convention with no standards body, use by providers unconfirmed).
- DFO: Q-15. Keep MCP a thin adapter over the HTTP API. Curated tools, since OpenAPI-generated servers scored poorly for agent ergonomics (A14, K). `/llms.txt` is cheap and unproven.

## Statistical data conventions

- Recommendation: per-version dataset metadata in a standard form with unit, scale, frequency, coverage, licence, source, provenance and a citation string. Units and observation status as columns in CSV and Parquet. Vintage addressing (`content_version` plus `as_of`), an availability-style query, bulk files per dataset.
- Source: SDMX 3.1, release 1.0 May 2025 (S). Frictionless Data Package v2, CSVW, DCAT 3 (published W3C Recommendation for DCAT and CSVW, K); Croissant (K, later versions unconfirmed); FORCE11 data citation principles and DataCite (K). FRED and DBnomics as vintage examples.
- DFO: N-04 and N-09. Publish a `datapackage.json` per version. SDMX output only if consumers ask, since the Data Commons graph is the native model.

## Internal architecture practice

- Recommendation: a modular monolith with one module per bounded context (Interpretation, Dataset, Graph, Presentation, Skills). Boundaries checked in CI with import-linter or tach, plus a forbidden-import contract keeping domain code free of FastAPI, Gemini and storage SDKs. Fitness functions in CI: oasdiff, Schemathesis, a "GET never writes" test, a cache-header test, an SSE-equals-JSON test. Migrate by strangler fig and expand and contract. Long work runs as operation rows plus Cloud Tasks or Cloud Run jobs with idempotent handlers.
- Source: Fowler, StranglerFigApplication and ParallelChange; Ford, Parsons and Kua on fitness functions; Cockburn hexagonal architecture; OpenTelemetry with W3C `traceparent` (vendor and community practice, K). tach maintenance status in 2026 unconfirmed.
- DFO: P-09, P-13, Q-10. Ship new routes beside old ones, count use per old route, then retire. Shared cache and warm instances are allowed additions, with a stated cost for both.

## Declined on purpose

- GraphQL and gRPC for public callers: A14 does not assess either. They are listed for the owner to confirm. HTTP plus OpenAPI already serves SDKs and MCP.
- HATEOAS in full: A14 recommends `next_actions` and `Link` relations only, which agents follow more reliably than rebuilt URLs.
- Webhooks: A14 defers them. A keyless public API has SSRF and abuse risk, so polling comes first.
- Full AIP-160 or OData filter grammar: A14 advises waiting until a consumer needs it.
- Date-header versioning (Stripe, Azure): A14 keeps the path major, which suits caching and logs.
- `QUERY` as the only read method now: tooling support lags and status is unverified.
- WebSockets: A14 judges duplex unnecessary.
- SDMX REST facade: only on consumer demand, since verbose and the graph is native.
- Offset pagination: breaks under writes. Fine only for small stable lists.
- MCP servers generated from OpenAPI without curation: broad coverage, poor agent ergonomics.
