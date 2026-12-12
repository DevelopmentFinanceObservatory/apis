# A14 State of the art in API design (outside view)

Date of research: 2026-12-12. Author: research agent A14.

## Method and confidence

- Live fetch of primary sources was mostly blocked in this session: `datatracker.ietf.org`, `rfc-editor.org`, `spec.openapis.org`, `modelcontextprotocol.io` and others did not resolve through the proxy. Only web search worked.
- Every claim below carries one of three tags.
  - [S] confirmed in this session from a search result that quotes or links a primary or near-primary source (URL given).
  - [K] from the author's prior knowledge of the primary source (URL given, not re-read today). Details such as rule numbers can be stale.
  - [?] could not be confirmed; treat as a lead.
- Where a standard is a moving draft, the status line says what search showed on 2026-12-12 and that the datatracker page itself was not read.
- Facts about DFO come from /home/user/apis/README.md, docs/reference.md and docs/guide/conventions.md (skimmed).

DFO facts used throughout:
- Routes under `/api/v1` and `/api`; surfaces Search, Datasets, Graph, Presentation, Skills.
- `POST /api/search/resolve` returns JSON or SSE depending on `Accept`.
- `POST /api/datasets` mints a dataset; over a sync budget (100,000 rows or 40 SDMX requests) it returns `202` and an operation to poll; ceilings 2,000,000 rows and 800 requests.
- `GET /api/datasets/{id}` "rechecks the head and can materialise a new version" (a GET with a write side effect).
- `GET /api/datasets/{id}/{content_version}` is the immutable snapshot with CSV, Parquet and XLSX links.
- `GET /api/datasets/exports/{id}` answers `302` to a five-minute signed file.
- `PATCH /api/presentation/components/{id}` needs `x-dfo-write-token`, returned once at create.
- Each surface has `healthz`, `capabilities` and `json-schema`.
- Errors are RFC 9457 with `code`, `retryable`, `trace_id`, `pointer`, `alternatives`.
- Application responses carry `x-dfo-trace-id` except shared-cacheable ones.

---

## 1. Resource-oriented API design guidelines

### Recommended practice
- Model nouns (resources) with a small set of standard methods; add custom methods only when no standard method fits. Google AIPs are the most complete rule set.
- Google [K]:
  - AIP-121 resource-oriented design: resources form a hierarchy, with a small fixed set of standard methods.
  - AIP-122 resource names: full path names (`publishers/123/books/456`), a `name` field as identifier, collection ids plural lowerCamel.
  - AIP-131 to 135 standard methods Get, List, Create, Update (field mask, `PATCH`), Delete.
  - AIP-136 custom methods: `POST /v1/{name}:verb`, used when the action is not CRUD, has side effects beyond a resource, or has no clean resource mapping.
  - AIP-127 HTTP and gRPC transcoding.
  - AIP-151 long-running operations, AIP-155 request IDs, AIP-158 pagination, AIP-160 filtering, AIP-161 field masks, AIP-180 backwards compatibility, AIP-181 stability levels, AIP-185 versioning, AIP-193 errors.
  - Source: https://google.aip.dev/ (index), e.g. https://google.aip.dev/121, /122, /136.
- Microsoft Azure REST API Guidelines [K]: https://github.com/microsoft/api-guidelines/blob/vNext/azure/Guidelines.md
  - Resources named by ARM-style paths.
  - `api-version` query parameter with date-based versions and `-preview` suffix.
  - LRO via `202` plus `Operation-Location` (see topic 2).
  - Idempotent repeatable requests via `Repeatability-Request-ID` and `Repeatability-First-Sent` headers.
  - Error body `{error: {code, message, target, details[], innererror}}`.
  - Separate Microsoft REST guidelines (not Azure-specific): https://github.com/microsoft/api-guidelines/blob/vNext/Guidelines.md
- Zalando RESTful API Guidelines [K]: https://opensource.zalando.com/restful-api-guidelines/
  - Strongly opinionated and machine-checkable with Zally and a Spectral port.
  - snake_case JSON properties, kebab-case path segments, plural nouns.
  - "Must not use URI versioning"; prefer media-type versioning and compatibility.
  - Cursor-based pagination preferred over offset.
  - `application/problem+json` for errors.
  - `Idempotency-Key` supported.
  - `Deprecation`/`Sunset` headers.
  - "May use POST for safe requests with a body" (the QUERY gap).
  - A "be liberal in what you accept, conservative in what you send" style of compatibility rules.

### Where they agree
- Plural nouns, no verbs in paths for standard behaviour.
- `PATCH` for partial update, `POST` for create.
- Server-assigned or client-supplied ids, never leaking storage details.
- Cursor (opaque token) pagination, not offset.
- Additive evolution only within a version.
- Structured errors with a machine code and a human message.
- `202` plus a status resource for long work.
- Declared stability levels or preview markers.

### Where they differ
| Point | Google AIP | Azure | Zalando |
|---|---|---|---|
| Versioning | major in path (`/v1`), stable channel and alpha/beta | `api-version=YYYY-MM-DD` query | no URI versions, media type or none |
| Custom methods | `:verb` suffix, first-class | `POST .../action` style segments | `POST` on sub-resource noun |
| Naming | camelCase JSON (proto3 JSON) | camelCase | snake_case |
| LRO | `google.longrunning.Operation` resource | `Operation-Location` plus status monitor | not prescribed beyond `202` and `Location` |
| Update | `PATCH` plus `update_mask` | `PATCH` merge-patch | `PATCH` merge-patch or JSON Patch |

### When RPC-style custom methods are right
- The operation is not idempotent state change on one resource, for example `:cancel`, `:undelete`, `:export`, `:validate`, `:resolve`, `:translate`.
- The work is a computation or interpretation that does not create a durable resource (natural-language resolve, dry-run validation).
- A batch operation across resources.
- Rule of thumb in AIP-136 [K]: use `POST`, name the verb after the action, keep the request/response messages named `VerbResourceRequest`; do not use a custom method where Create/Update/Delete expresses it.
- Counter-pattern: model the result as a resource when it has identity and a lifecycle (Stripe `PaymentIntent`, Azure operations). A "resolve" that returns a spec which clients later reference by id should be a resource.

### Exemplars
- Google Cloud APIs (AIP-conformant), Stripe REST API (noun resources, `/v1/payment_intents/{id}/confirm` as custom actions), GitHub REST (resource paths, `POST .../merge`).

### Implication for DFO
1. Keep the five surfaces but state in one conventions doc which methods are standard and which are custom. Treat `/search/resolve`, `/graph/resolve` and `/graph/schema/check` as explicit custom methods (`POST ...:resolve`, `:check`), and make `POST /datasets` and `exports` real resource creation with a stable id.
2. Replace the GET-with-side-effect `GET /datasets/{id}` ("can materialise a new version") with: a pure `GET` that returns the current head pointer, plus an explicit `POST /datasets/{id}:refresh` (or `POST /datasets/{id}/versions`) that creates a version. Spec-level resources `spec_*` and `content_version` already match AIP-122-style names; give them a full resource name (`datasets/{spec}/versions/{cv}`).
3. Pick one naming convention for JSON members and keep it everywhere; DFO already has snake_case, which matches Zalando.

---

## 2. Long-running operations

### Recommended practice
- Google AIP-151 [K]: https://google.aip.dev/151
  - A custom or standard method that cannot finish quickly returns an `Operation` resource: `name`, `metadata` (typed progress), `done`, then `response` or `error` (a `Status`).
  - Clients poll `GET /v1/operations/{id}`; AIP-151 and the `google.longrunning` service define `Get`, `List`, `Cancel`, `Delete`, `Wait`.
  - The operation outlives the call; metadata carries progress; the final `response` is the same type the sync method would return.
- Azure [K]: https://github.com/microsoft/api-guidelines/blob/vNext/azure/Guidelines.md#long-running-operations--jobs
  - `202 Accepted` with `Operation-Location` (status monitor URL) and optional `Retry-After`.
  - Status monitor body has `status` of `NotStarted`, `Running`, `Succeeded`, `Failed`, `Canceled`, optional `error`, and for create-style operations a `result` or `Location` of the created resource.
  - Status monitor itself is a resource that can be GET many times, returns `200` always (even when the operation failed; failure is in the body).
- HTTP semantics [K]: RFC 9110 section 15.3.3 defines `202` as accepted but not completed; the representation should point to a status monitor. https://www.rfc-editor.org/rfc/rfc9110
- Prefer header, RFC 7240 [K]: https://www.rfc-editor.org/rfc/rfc7240
  - `Prefer: respond-async` lets the client permit a `202`.
  - `Prefer: wait=N` asks the server to wait up to N seconds before answering async.
  - Server echoes `Preference-Applied`.
  - It is the standards-based way to implement sync-with-async-fallback: the client states a patience budget; the server returns the result if ready in time, else `202`.
- Webhooks/callbacks: OpenAPI 3.1 `callbacks` and `webhooks` describe them. Stripe signs webhook events with a timestamped HMAC and retries with backoff [K]: https://docs.stripe.com/webhooks. For a keyless public API, callbacks carry SSRF and abuse risk; offer polling first.
- SSE progress: stream `progress` events from the operation resource; polling stays the contract, SSE is an optimisation. OpenAI Responses `background: true` returns a response id to poll and can resume a stream from a sequence cursor [K]: https://platform.openai.com/docs/guides/background (not re-read).
- MCP tasks [S]: tasks started as an experimental core feature in 2025-11-25 and, per the MCP blog, moved to an extension `io.modelcontextprotocol/tasks` with poll-based `tasks/get` and `tasks/update` in the 2026-07-28 revision. https://blog.modelcontextprotocol.io/posts/2026-07-28-release-candidate/ (found by search, page not opened).

### Alternatives and trade-offs
| Design | Pros | Cons |
|---|---|---|
| Always async (`202` every time) | one code path | wasteful latency for small work |
| Sync until budget then `202` (DFO today) | fast common case | client must handle two shapes; budgets are server-chosen and invisible unless declared |
| Client-driven `Prefer: wait` | client chooses; one URL | proxies and gateways may strip or time out; need a server cap |
| Webhook completion | no polling | needs registration, signatures, retries, SSRF defence |
| SSE on operation | live progress | long connections on Cloud Run and gateways; resumption needed |

### Exemplars
- Azure Resource Manager LRO (status monitor plus `Retry-After`).
- Google Cloud `Operation` (with `metadata` and `Wait`).
- OpenAI background responses (poll or stream, `starting_after`).
- Stripe has almost no LRO; it keeps calls fast.

### Implication for DFO
1. Make the sync-or-async decision explicit and client-controllable: accept `Prefer: respond-async` and `Prefer: wait=N` on `POST /datasets`, return `Preference-Applied`, always return the same operation shape on `202` with `Location` and `Retry-After`, and advertise budgets in the operation or capability document. Keep today's budget as the server's default when no `Prefer` is sent.
2. Align the operation resource with AIP-151/Azure: `done`/`status`, `metadata.progress`, `response` link to the snapshot, `error` as a problem object, plus `DELETE` or `:cancel`. Poll `GET` returns `200` while running (failure inside the body as a problem), and a successful operation points at the immutable `content_version` URL rather than inlining the manifest.
3. Defer webhooks; offer an optional operation SSE stream with `Last-Event-ID` resumption only if polling load justifies it.

---

## 3. Errors

### Recommended practice
- RFC 9457 Problem Details for HTTP APIs, July 2024, obsoletes RFC 7807 [K]: https://www.rfc-editor.org/rfc/rfc9457
  - Members `type`, `title`, `status`, `detail`, `instance`, plus extension members.
  - New in 9457: guidance for multiple problems in one response (use a general type plus an extension array), `type` URIs should be stable and, if dereferenceable, point to documentation; an IANA "HTTP Problem Types" registry; clarified that clients must not parse `detail`.
  - Validation errors: use an extension array with a JSON pointer per item (DFO's `pointer`/`issues` do this).
- Error code registry: dereferenceable `type` URIs plus a short stable `code`. DFO already has `/codes/{code}`; the stronger form is `type` as an absolute, versioned URL on a docs host (relative `/codes/...` resolves against the request, which breaks when copied).
- Machine-actionable errors:
  - Google `google.rpc.Status` (code, message, `details[]` with typed payloads `ErrorInfo{reason, domain, metadata}`, `RetryInfo`, `BadRequest{field_violations}`, `Help`, `LocalizedMessage`), AIP-193 [K]: https://google.aip.dev/193 . `ErrorInfo.reason` is the stable, UPPER_SNAKE enum clients branch on.
  - Stripe [K]: https://docs.stripe.com/api/errors . `error` object with `type` (coarse class: `invalid_request_error`, `card_error`, `api_error`, `idempotency_error`), `code`, `message`, `param`, `doc_url`, `request_log_url`, `decline_code`; request id in `Request-Id` header.
  - GitHub [K]: https://docs.github.com/en/rest/using-the-rest-api/troubleshooting-the-rest-api . `message`, `documentation_url`, `status`, and for validation `errors[{resource, field, code}]` where `code` is `missing`, `missing_field`, `invalid`, `already_exists`, `custom`; rate limits yield `403`/`429` with headers.
- Designing errors an LLM agent can recover from (Anthropic guidance [K]): https://www.anthropic.com/engineering/writing-tools-for-agents . Error text should say what was wrong, what is valid, and what to do next, not stack traces or opaque codes. Concretely:
  - `detail` in plain language written for a reader who cannot see the code.
  - the offending input echoed (`pointer`, `value`);
  - the valid alternatives (`alternatives`, enum members, nearest ids);
  - an explicit `retryable` plus `retry_after`;
  - a `next_actions` list of `{rel, method, href, description}` the caller can follow (a structured form of AIP-193 `Help` links).
  - Never mix classes: user-correctable (fix the input), agent-recoverable (retry or choose a candidate), service fault (report `trace_id`).
- Align `trace_id` with W3C Trace Context so one id appears in the problem body, response header and server logs [K]: https://www.w3.org/TR/trace-context/

### Alternatives
- JSON:API errors object (`id`, `status`, `code`, `source.pointer`): similar, vendor-neutral, https://jsonapi.org/format/#errors [K].
- Azure `error{code,message,details[],innererror}`: nesting of inner errors allows progressive detail.
- Plain `{message}` (many APIs): easy, not machine-actionable.

### Exemplars
- Stripe (code plus param plus doc_url), Google (ErrorInfo plus RetryInfo), GitHub (resource-field-code triples), Zalando (problem+json mandated).

### Implication for DFO
1. Keep RFC 9457 and the code registry, but make `type` an absolute stable URL and publish the registry as a machine-readable document (also in OpenAPI components) so SDKs generate a typed `code` enum and an exhaustive `match`; declare which codes each route can return.
2. Add one uniform, documented recovery block to every problem: `retryable`, `retry_after_seconds`, `alternatives`, and `next_actions` (links to `/graph/resolve`, `/search/catalogue`, the doc page). The MCP server can then pass the problem through almost verbatim.
3. Pin down the error taxonomy in three classes (input, recoverable, service fault) and test it in CI with Schemathesis so every documented response validates against the problem schema.

---

## 4. Versioning and evolution

### Recommended practice
- Pick one major-version mechanism and make most change additive.
- Path version (`/v1`): Google, GitHub (also date header), most public APIs. Simple, cacheable, visible in logs. Cost: a major bump forks the whole surface.
- Header or query date versioning: Stripe (`Stripe-Version: 2025-08-27.basil` [S] search result for docs.stripe.com/api-versions), GitHub `X-GitHub-Api-Version: 2022-11-28` [K], Azure `api-version` [K]. Per-request pinning lets breaking changes ship without a new path; it needs per-version transformation code (Stripe) and complicates caching (needs `Vary`).
- Stripe model and its 2024 to 2025 change [S]: https://stripe.com/blog/introducing-stripes-new-api-release-process and https://docs.stripe.com/api-versions . Since 2024-09-30.acacia, Stripe ships a named major release (Acacia, then Basil in 2025, [S]: "2025-08-27.basil" is shown in the docs) about twice a year containing breaking changes, and monthly releases with the same name that contain no breaking changes. SDK majors follow the named releases and SDK minors follow monthly versions. Accounts stay pinned to their first version; an upgrade is explicit. I did not confirm today's current Stripe release name [?].
- Additive-only evolution rules [K]: new optional fields, new enum members (only if clients are told to tolerate unknown values), new endpoints, looser validation are non-breaking; removing, renaming, tightening, changing types or semantics is breaking. Google AIP-180 formalises this. Declare "tolerant reader" in the conventions and enforce with a client test.
- Deprecation signalling:
  - `Deprecation` header, RFC 9745, March 2025, Proposed Standard, authors Dalal and Wilde [S]: https://www.rfc-editor.org/rfc/rfc9745 . Carries a structured-field date; a `deprecation` link relation points to documentation.
  - `Sunset` header, RFC 8594: https://www.rfc-editor.org/rfc/rfc8594 [K]. Sunset must not be earlier than Deprecation [S].
- Compatibility policy: publish it. Examples: Stripe's changelog and upgrade guide; Google AIP-181 stability levels alpha/beta/stable with different compatibility promises; Kubernetes API deprecation policy [K]: https://kubernetes.io/docs/reference/using-api/deprecation-policy/ .
- OpenAPI diffing in CI [K]:
  - oasdiff: https://github.com/oasdiff/oasdiff — `breaking` and `changelog` commands, 100+ breaking-change rules, GitHub Action.
  - openapi-changes (pb33f), Bump.sh diff, Optic (acquired by Atlassian in 2025 [?]), Redocly CLI `lint`/`diff`.
  - Gate: PR fails when oasdiff reports an ERR-level breaking change against the last released spec, unless the PR carries a declared exception.

### Alternatives and trade-offs
| Approach | Good for | Cost |
|---|---|---|
| Path major only (DFO today) | simple public API, CDN friendly | infrequent, large breaking jumps |
| Path major plus date opt-ins | granular change within `v1` | per-request behaviour, more tests |
| Header version | clean URLs | cache keys, harder to see in curl |
| No versions, evolve forever | small APIs | cannot remove anything |

DFO's body field `schema_version` duplicates path versioning; Stripe-like pinning is useful only if behaviour, not shape, changes.

### Implication for DFO
1. Keep `/api/v1` as the single major mechanism; drop the unversioned `/api` alias for links (it makes cached URLs ambiguous) or make it a `308` to `/api/v1`. Keep `schema_version` only inside persisted artefacts (specs, manifests) where it versions the data format, not the API.
2. Publish a compatibility policy (what counts as breaking, 6 to 12 months notice, tolerant-reader rule for enums), emit `Deprecation` and `Sunset` plus a `Link: <...>; rel="deprecation"` on any deprecated route or field, and put `deprecated: true` in OpenAPI.
3. Add oasdiff `breaking` as a required CI check against the last tagged OpenAPI, and commit the generated OpenAPI file to the repo so diffs are reviewable.

---

## 5. Pagination, filtering and field selection

### Recommended practice
- Cursor pagination, Google AIP-158 [K]: https://google.aip.dev/158 . Request `page_size` (max enforced, default documented) and `page_token`; response `next_page_token`, empty when done. Tokens are opaque, short-lived is acceptable, must bind to the query so a changed filter invalidates the token (DFO's "bound cursor" matches this).
- Stripe style [K]: `limit`, `starting_after`/`ending_before`, response `has_more`, `data[]`, `object: "list"`. Cursors are object ids, so they are stable under inserts.
- `Link` header, RFC 8288 [K]: https://www.rfc-editor.org/rfc/rfc8288 . GitHub paginates with `Link: <...>; rel="next", rel="last"` and rate-limit headers [K]: https://docs.github.com/en/rest/using-the-rest-api/using-pagination-in-the-rest-api . Advantage: body stays an array; disadvantage: JSON clients must read headers. Best practice: provide both a `next` URL in the body (agents and SDKs) and `Link`.
- JSON:API 1.1 cursor pagination profile [K]: https://jsonapi.org/profiles/ethanresnick/cursor-pagination/
- Filtering:
  - AIP-160 filter string grammar (`field = value AND ...`, `:` has, comparison, parentheses) [K]: https://google.aip.dev/160 . One parameter `filter`, typed and validated, parse errors reported with position.
  - OData `$filter`, `$select`, `$expand`, `$top`: https://www.odata.org/ (OData v4.01, OASIS) [K]; large grammar.
  - Simple equality parameters (`?source=wb&year=2020`): best for a small, fixed set of filters; DFO's lists today.
  - RSQL/FIQL, JSON:API `filter[...]`: ad hoc.
- Partial responses:
  - Google AIP-157 and AIP-161: `read_mask`/`fields` parameter with a `FieldMask`; `X-Goog-FieldMask` header on newer Google APIs [K]: https://google.aip.dev/157 , https://google.aip.dev/161 .
  - JSON:API sparse fieldsets `fields[type]=a,b` [K]: https://jsonapi.org/format/#fetching-sparse-fieldsets
  - GraphQL selects fields by design.
- Expansion: Stripe `expand[]=customer` replaces an id with the full object; limited to depth 4 [K]: https://docs.stripe.com/expand . Reduces round trips; also in JSON:API `include`, OData `$expand`.
- Batch reads: AIP-231 BatchGet [K]; DFO has `POST /graph/nodes` (up to 50).

### Alternatives and trade-offs
- Offset pagination: simple, random access, breaks under writes, expensive deep; fine for small stable lists.
- Page count and total: expensive; offer `total` only when cheap, otherwise `total_estimate`.
- Field selection raises cache fragmentation: normalise parameter order, or serve a few named "views" (`view=summary|full`, AIP-157 views) that cache well.

### Implication for DFO
1. Standardise one list envelope across Graph, Skills and any new list route: `items`, `next_page_token` (or `next` URL), `page_size`, plus a `Link: rel=next` header; document the bound-cursor behaviour and the token expiry.
2. For `graph/variables`, `members` and `schema/terms`, add a `fields` (or `view=summary|full`) parameter and a documented small filter grammar (equality on named fields plus `q` text); do not adopt a full AIP-160 or OData grammar until a consumer needs it.
3. Offer `expand` only where a second call is the common case (dataset manifest with artefact metadata, or `members` with node labels), with a cap on depth.

---

## 6. HTTP caching and conditional requests

### Recommended practice
- Specifications [K]: RFC 9110 (semantics, conditional requests, validators) https://www.rfc-editor.org/rfc/rfc9110 ; RFC 9111 (caching) https://www.rfc-editor.org/rfc/rfc9111 ; RFC 8246 `immutable` https://www.rfc-editor.org/rfc/rfc8246 ; RFC 5861 `stale-while-revalidate`, `stale-if-error` https://www.rfc-editor.org/rfc/rfc5861 ; RFC 9213 Targeted HTTP Cache Control (`CDN-Cache-Control`, `Surrogate-Control` successor) https://www.rfc-editor.org/rfc/rfc9213 ; RFC 9211 `Cache-Status` https://www.rfc-editor.org/rfc/rfc9211 ; RFC 9530 `Content-Digest`/`Repr-Digest` https://www.rfc-editor.org/rfc/rfc9530 .
- Immutable content: serve each versioned artefact at a URL that names its content (`.../versions/{content_version}/data.parquet`) with `Cache-Control: public, max-age=31536000, immutable`, a strong `ETag` and `Repr-Digest`. Immutable resources never need revalidation.
- Mutable pointers ("latest"): short TTL plus `stale-while-revalidate`, strong `ETag`, conditional `If-None-Match` answered `304` without body. Best: the mutable pointer is a `302/307` to the immutable URL or returns a small JSON with the immutable link, so heavy bytes are always cached forever.
- CDN control: `Cache-Control` for browsers, `CDN-Cache-Control` for the CDN so the CDN may hold longer than browsers. Support varies; Cloudflare and Fastly honour `CDN-Cache-Control` [K]; verify for the actual front (Vercel, Google Cloud CDN) [?].
- `Vary`: send `Vary: Accept` if representation depends on `Accept`; avoid `Vary: Cookie` or varied headers that fragment the cache. Do not put per-request ids (`x-dfo-trace-id`) in cacheable responses; DFO already omits them for shared-cacheable responses.
- `Cache-Status` response header from CDN or origin says hit, miss, stored, ttl; useful for debugging [K].
- Signed redirects: a `302` to a five-minute signed URL (DFO exports) must itself be `Cache-Control: private, no-store` (or short) and the signed target is not shareable; prefer a stable public immutable URL when the data are public, because signing defeats CDN caching. For public datasets a content-addressed public bucket URL is simpler and cacheable.
- Range requests and `Accept-Ranges` for Parquet: allow clients to read footers via `Range` (RFC 9110 section 14) [K]; CDNs cache ranges of large objects if configured.
- Time travel: Memento (RFC 7089) `Accept-Datetime` and `Memento-Datetime` is the standard for "give me the representation as of this date" [K]: https://www.rfc-editor.org/rfc/rfc7089 . Fits "dataset version as of date X".
- Link relations for version history, RFC 5829 `latest-version`, `predecessor-version`, `successor-version` [K]: https://www.rfc-editor.org/rfc/rfc5829

### Making an immutable versioned dataset API fully cacheable
1. Identify: `spec_id` (what is asked) and `content_version` (what was built), a hash of inputs plus source data versions.
2. Immutable URLs for manifests and files per `content_version`: one-year TTL, `immutable`, strong ETag.
3. "Latest" and search-style reads: `Cache-Control: public, max-age=60, stale-while-revalidate=600` and ETag; `304` on match.
4. POST creation is not cacheable, but if the spec is content-addressed, repeat POST returns the same id; a read-only `GET /datasets/by-spec/{spec_id}` can then carry the cache headers.
5. Errors: `404` for unknown ids cacheable briefly (`max-age=30`), `410` for revoked cacheable for a long time.
6. Never write on GET.

### Implication for DFO
1. Publish and test a cache matrix (route class by `Cache-Control`, `ETag`, `Vary`): immutable snapshot and file URLs one year and `immutable`; head pointers 60 s plus SWR; healthz/capabilities short; POST none. Emit `ETag` and honour `If-None-Match` on every `GET`.
2. Replace the five-minute signed `302` for public files with a stable public content-addressed file URL (keep signed URLs only for non-public tiers), and add `Repr-Digest`.
3. Use `CDN-Cache-Control` where the Next.js gateway or CDN supports it, expose `Cache-Status`, and add `Link: rel="latest-version"/"predecessor-version"` between versions; consider Memento `Accept-Datetime` later.

---

## 7. Idempotency and safety

### Recommended practice
- Idempotency-Key header (IETF) [S]: draft-ietf-httpapi-idempotency-key-header. Search on 2026-12-12 shows revision -09 dated 21 November 2026, still an active Internet-Draft in the httpapi WG (no RFC number); -07 expired in April 2026 and -08 revived it with updated references (RFC 9110, RFC 9651 Structured Fields). Retry-case text (issue 48) still open at IETF 127. https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/ (datatracker page itself not fetched).
  - Semantics: client generates a unique key (UUID or similar) per logical operation; server stores key plus request fingerprint plus result for a window; same key with different payload is an error (`422`); concurrent duplicate returns `409`.
  - Stripe is the reference implementation [K]: https://docs.stripe.com/api/idempotent_requests . Keys up to 255 chars, kept 24 h, applies to `POST`; `GET`/`DELETE` are idempotent by definition.
  - Azure uses `Repeatability-Request-ID` plus `Repeatability-First-Sent` (OASIS Repeatable Requests) [K]; Google uses `request_id` field (AIP-155) [K]: https://google.aip.dev/155 .
- Safe methods [K]: RFC 9110 section 9.2 defines safe methods as read-only semantics; a GET must not have significant side effects the client is accountable for. Caches, crawlers, prefetchers and LLM tool runners assume `GET` is safe and retry it freely. A GET that materialises a new version violates this. Server-side logging and lazy caches are tolerated; building and persisting new data is not.
- HTTP QUERY method [S]: search showed the Datatracker page for draft-ietf-httpbis-safe-method-w-body stating it "became RFC 10008 (Proposed Standard)", authors Reschke, Snell, Bishop; QUERY is safe and idempotent, carries a body, is cacheable with the body as part of the cache key, and servers advertise `Accept-Query`. Single source; RFC number not confirmed on rfc-editor.org [?]. Tooling support lags: OpenAPI 3.2 adds `query` operations and `additionalOperations` [S] https://nordicapis.com/whats-new-in-openapi-specification-v3-2-0/ ; many proxies, CDNs, browsers' fetch, and generated SDKs may still reject unknown methods [?].
- Retries: retry only safe or idempotent requests automatically; for `POST` rely on an idempotency key or a naturally idempotent design; use exponential backoff with jitter and honour `Retry-After` [K]. Report `retryable` in errors (DFO does).

### Design options for POST-with-body reads (resolve, graph/resolve, nodes batch)
| Option | Trade-off |
|---|---|
| `POST` marked safe in docs (Zalando style) | works everywhere, uncacheable by default, SDKs may retry blindly |
| `QUERY` | correct semantics, cacheable, poor support today |
| `GET` with a long query string | cacheable, URL length limits, bodies leak into logs |
| `POST` to create a stored query resource, then `GET` it | cacheable via id, two calls |

### Implication for DFO
1. Make `POST /datasets` naturally idempotent: derive the dataset id from a canonical hash of the spec, so repeating the request returns the same resource; also accept `Idempotency-Key` for operations and exports, store the key for 24 h with a request fingerprint, and mark in OpenAPI which `POST`s are safe to retry.
2. Remove every write from `GET` (head rechecks, materialisation), and state "GET is safe" in the conventions. Reads that need heavy compute become `POST ...:refresh` or start an operation.
3. Keep `POST` for body-carrying reads now, annotate them `x-safe: true` (and as MCP `readOnlyHint`), and plan a `QUERY` alias behind a feature flag once the front stack supports it.

---

## 8. Rate limiting and overload

### Recommended practice
- `429 Too Many Requests` and `Retry-After` (RFC 6585, RFC 9110) [K]: https://www.rfc-editor.org/rfc/rfc6585 ; `503` plus `Retry-After` for overload or maintenance.
- IETF RateLimit header fields [S]: draft-ietf-httpapi-ratelimit-headers. Search 2026-12-12 shows revisions -09 (March 2025), -10 (Sept 2025), -11 (23 May 2026, expiry 24 Nov 2026, so lapsed unless a newer revision exists), still not an RFC. Defines `RateLimit-Policy` (the quota policies: quota, window, partitioning) and `RateLimit` (current remaining quota and reset). The syntax changed between drafts: -09/-10 describe `RateLimit-Policy` as Structured Fields list items (e.g. `"burst";q=100;w=60`), an April 2026 working copy shows a different definition. Pin to a revision if you implement [?]. https://www.ietf.org/archive/id/draft-ietf-httpapi-ratelimit-headers-10.html
  - Pre-standard in practice: GitHub `x-ratelimit-limit|remaining|reset|used|resource` [K]: https://docs.github.com/en/rest/rate-limit/rate-limit ; Stripe documents `429` and backoff [K].
- Load shedding and overload [K]: return `503` quickly when queue depth or latency exceeds a threshold rather than queueing; protect expensive routes (LLM-backed resolve, materialisation) with a separate concurrency limit; use admission control on cost, not only count (DFO's row and request budgets are cost-based admission).
- Keyless public API:
  - Identify callers softly: `User-Agent` and an optional contact. OpenAlex "polite pool" with `mailto` parameter and an optional API key; Crossref "polite" pool [K]: https://docs.openalex.org/how-to-use-the-api/rate-limits-and-authentication . Wikimedia asks for a descriptive User-Agent [K].
  - Limit per client IP at the edge (Cloud Armor, Cloudflare), but behind a Next.js gateway the origin sees the gateway's IP; trust and use a forwarded client IP only from the gateway, with a shared secret, otherwise all users share one bucket.
  - Tiers: anonymous (low, shared), identified-by-email or key (higher), first-party (internal principal). Publish the numbers in `capabilities`.
  - Cost controls: Cloud Run `max-instances`, per-route concurrency, and a global LLM spend cap (circuit-breaker returning `503` with `Retry-After`).
  - Keep `429` bodies as problem details with `retry_after_seconds`.

### Alternatives
- Token bucket (burst plus sustained), sliding window, concurrency limit (best for expensive requests), daily quota. Use token bucket per IP for cheap reads and concurrency limits for LLM and materialisation.

### Exemplars
- GitHub (headers, primary and secondary limits), OpenAlex (polite pool for keyless), Stripe (clear 429 handling and advice).

### Implication for DFO
1. Publish rate-limit tiers in `capabilities` and emit `RateLimit-Policy`/`RateLimit` (pinned to the draft revision) plus `Retry-After` on `429` and `503`; treat the headers as informational, never required.
2. Add an optional identification channel (`User-Agent` convention or `mailto`/free key) that moves callers to a higher tier; first-party site and MCP server use a signed internal principal instead of IP.
3. Put separate admission limits on `search/resolve` (LLM spend, concurrency) and on materialisation, with shed-load `503`; ensure the gateway forwards a trusted client IP.

---

## 9. Streaming

### Recommended practice
- SSE is specified in the WHATWG HTML Standard [K]: https://html.spec.whatwg.org/multipage/server-sent-events.html . Fields `event`, `data`, `id`, `retry`; clients reconnect with `Last-Event-ID`; media type `text/event-stream`; send comment heartbeats (`: ping`).
- Anthropic Messages streaming [K]: https://docs.anthropic.com/en/docs/build-with-claude/streaming . Same endpoint with `stream: true`. Typed events: `message_start`, `content_block_start`, `content_block_delta` (with delta types `text_delta`, `input_json_delta`, `thinking_delta`), `content_block_stop`, `message_delta` (stop reason, usage), `message_stop`, `ping`, `error`. SDKs accumulate into the same `Message` object the non-streaming call returns (`get_final_message()`), so streaming and non-streaming have exact parity. Errors can arrive mid-stream as an `error` event after a `200`.
- OpenAI Responses API streaming [K]: https://platform.openai.com/docs/guides/streaming-responses . Semantic events named like `response.created`, `response.output_text.delta`, `response.output_item.done`, `response.completed`, `response.failed`, `error`, each with a `sequence_number`; `response.completed` carries the entire final response object. Background mode allows resuming a stream by `starting_after` sequence [K, not re-read].
- NDJSON/JSON Lines alternative: simpler to parse in non-browser clients, works with `fetch` streams, no automatic reconnect or event names; OpenAPI 3.2 now describes `application/jsonl`, `application/json-seq` and `text/event-stream` items with `itemSchema` [S]: https://learn.openapis.org/specification/media-types (via search).
- WebSockets: bidirectional, unneeded here.
- Design rules for an LLM-backed endpoint:
  1. One URL, content negotiation or `stream` flag; the final event carries the complete result in exactly the non-streaming response schema (DFO's goal).
  2. Typed event taxonomy, documented in OpenAPI (`itemSchema`): `start` (ids, trace id), `progress`/`stage` (resolving, matching, previewing), `partial` (optional), `result` (complete), `error` (problem object), `done`.
  3. `id:` on every event with a monotonic sequence; server keeps the run for N minutes, so `Last-Event-ID` resumes by replay; if not replayable, say so with a problem.
  4. Heartbeats every 15 s; `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`; disable compression middleware on the route.
  5. Do not rely on HTTP status for mid-stream failure; use an `error` event and close.
  6. Operational: Cloud Run supports streaming responses within the request timeout; the Next.js gateway must pass the stream through without buffering (`[?]` check Next.js route handlers and any CDN buffering).

### Alternatives
| Format | Pros | Cons |
|---|---|---|
| SSE | native browser `EventSource`, resume, standard | GET only for `EventSource` (POST needs `fetch` reader), proxies buffer |
| NDJSON | trivial parse, POST friendly | no resume, no event names |
| Poll operation | universal | latency |
| WebSocket | duplex | infrastructure cost |

### Implication for DFO
1. Specify the resolve event taxonomy in OpenAPI 3.2 style (or an x-extension on 3.1), with `result` equal to the sync body byte for byte and a conformance test that the final SSE event equals the JSON response for the same input.
2. Give each resolve run an id and sequence ids; support `Last-Event-ID` replay for a short window (store events in the operation store), and send heartbeats; add `error` events carrying the problem document.
3. Verify the Next.js gateway and Cloud Run path stream unbuffered; add a synthetic end-to-end streaming probe to monitoring.

---

## 10. API description and contract-first development

### Recommended practice
- OpenAPI 3.1 (Feb 2021) aligns schema with JSON Schema 2020-12 [K]: https://spec.openapis.org/oas/v3.1.0 ; JSON Schema 2020-12: https://json-schema.org/draft/2020-12 .
- OpenAPI 3.2.0 [S]: released September 2025 as a feature release over 3.1; adds native `query` method and `additionalOperations`, streaming media types with `itemSchema` (SSE, JSON Lines, JSON-seq, multipart/mixed), `querystring` parameter location, hierarchical tags, OAuth 2.0 device flow, discriminator and XML clarifications. Swagger announced support on 10 April 2026. Sources via search: https://nordicapis.com/whats-new-in-openapi-specification-v3-2-0/ , https://learn.openapis.org/upgrading/v3.1-to-v3.2.html , https://swagger.io/blog/swagger-launches-support-for-openapi-3-2-0/ . Primary spec page https://spec.openapis.org/oas/v3.2 not opened.
  - FastAPI emits OpenAPI 3.1 [K]; whether it emits 3.2 is unconfirmed [?].
- Arazzo (workflows over OpenAPI) [S]: 1.0.0 May 2024, 1.0.1 January 2025 (patch, no structural changes); search also hints at 1.1.0 [?, no announcement found]. https://spec.openapis.org/arazzo/v1.0 . Use for documented multi-step flows (resolve, create dataset, poll, download) that docs and agents can execute.
- TypeSpec (Microsoft) [K]: https://typespec.io ; concise API-first DSL emitting OpenAPI 3.x, JSON Schema, protobuf, and SDK stubs; 1.0 reached 2025 [?]. Used by Azure for its specs.
- Contract-first against code-first:
  - Code-first with FastAPI and Pydantic v2 is productive and keeps schema and code in sync, but the contract is only as good as annotations and tends to leak internal types, unstable operationIds and schema names. Mitigation: committed OpenAPI file, golden-file diff in CI, explicit `operation_id`, `response_model` everywhere, `responses=` for every problem code, custom `generate_unique_id_function`, and a post-processing step.
  - Contract-first (hand-written OpenAPI or TypeSpec, then generate server stubs or validate) yields better design review and documentation but risks drift unless the server is tested against the contract (Schemathesis).
  - Hybrid, often best for a Python team: code-first models, but treat the generated OpenAPI as a reviewed artefact with breaking-change gating.
- SDK generation [K]:
  - Stainless (https://www.stainless.com) generates the OpenAI, Anthropic, and Cloudflare SDKs, strong on pagination, retries, streaming, typed errors.
  - Fern (https://buildwithfern.com), Speakeasy (https://www.speakeasy.com), Microsoft Kiota (https://learn.microsoft.com/openapi/kiota), openapi-python-client (https://github.com/openapi-generators/openapi-python-client), Hey API `openapi-ts` for TypeScript (https://heyapi.dev).
  - Generators need: stable operationIds, tags, pagination and retry extensions, `x-` hints, examples. Hand-written thin wrappers over generated cores are common.
- Contract testing:
  - Schemathesis: property-based tests and stateful tests from OpenAPI (uses links) [K]: https://schemathesis.readthedocs.io . Finds 5xx and schema mismatches.
  - Pact consumer-driven contracts, with bi-directional contract testing against OpenAPI [K]: https://docs.pact.io .
- Linting [K]: Spectral (https://github.com/stoplightio/spectral) with rule sets `spectral:oas`, Zalando's ruleset, Adidas API guidelines ruleset (https://github.com/adidas/api-guidelines), Google AIP-style rules are mainly protobuf (`api-linter`); Redocly CLI and Vacuum (https://quobix.com/vacuum) are alternatives. Write a DFO ruleset: operationId present, problem response declared, pagination shape, no `GET` with body, `Cache-Control` documented.

### Implication for DFO
1. Keep FastAPI/Pydantic v2 code-first but commit `openapi.json`, require explicit `operation_id`, declare all problem codes per route, and add Spectral (DFO ruleset) plus oasdiff plus Schemathesis (stateful, using OpenAPI `links` from create to poll) as required CI checks. Replace the per-surface `json-schema` routes with the OpenAPI document (one contract) and keep per-surface schema routes only as thin views.
2. Describe SSE with `itemSchema` and the sync-or-async behaviour with `Prefer` in the contract; publish an Arazzo workflow for "question to files" so docs, SDK tests and agents share one canonical flow.
3. Generate the Python and TypeScript SDK cores from OpenAPI (Stainless/Fern/Speakeasy or openapi-python-client plus Hey API), and keep hand-written convenience layers (poll until done, pagination iterators, stream accumulator).

---

## 11. APIs for AI agents

### Recommended practice
- Anthropic, Writing effective tools for agents (Sept 2025) [K]: https://www.anthropic.com/engineering/writing-tools-for-agents . Key points:
  - Build few, high-impact tools matching tasks, not one tool per endpoint; consolidate chained calls (for example search plus get plus summarise).
  - Namespace tool names consistently.
  - Return meaningful, high-signal context: human-readable names rather than opaque ids, with an option for ids (`response_format: concise|detailed`).
  - Optimise for token efficiency: pagination, filtering, truncation with sensible defaults and steering hints.
  - Prompt-engineer tool descriptions; evaluate tools with realistic tasks and transcripts.
  - Error messages should be actionable and steer agents toward better calls.
- MCP specification [S for revision, K for features]: the search found revision 2026-07-28 as the latest stable (release candidate 2026-05-29), cadence March and September, next targets 2027-03-30 and 2027-09-28 (Microsoft security guide page, dated 2026-11-26) https://microsoft.github.io/mcp-azure-security-guide/whats-new/ ; official changelog https://modelcontextprotocol.io/specification/latest/changelog (page not fetched). Reported changes in 2026-07-28 [S]: Tasks moved to extension `io.modelcontextprotocol/tasks`; server-initiated requests (sampling, elicitation, roots) replaced by Multi Round-Trip Requests (`input_required` result with `inputRequests`, client retries with `inputResponses`, `requestState`). Earlier features [K]:
  - 2025-03-26: Streamable HTTP transport (replaced HTTP+SSE), tool annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`).
  - 2025-06-18: tool `outputSchema` and `structuredContent` in results, resource links in tool results, elicitation, OAuth resource-server model (RFC 8707 resource indicators, RFC 9728 protected resource metadata).
  - 2025-11-25: experimental tasks, URL-mode elicitation, sampling with tools, icons, and further auth changes [?].
  - Tools return `content[]` (text, image, resource_link, embedded resource) plus `structuredContent`; errors via `isError: true` for tool execution failures (visible to the model) versus JSON-RPC errors for protocol faults.
  - Resources are application-controlled context (URIs, templates), prompts are user-controlled; tools are model-controlled.
- llms.txt [K]: https://llmstxt.org , proposed by Jeremy Howard in Sept 2024; a markdown index at `/llms.txt` with links and short descriptions, optionally `/llms-full.txt`. It is a convention without standards-body status; whether major LLM providers actually read it is unconfirmed [?]. Cheap to publish. Related: serve `.md` versions of docs and `Accept: text/markdown`.
- Token-efficient responses: compact default JSON (no null padding), short field names only if documented, summaries over rows (DFO MCP `get_data` returns a summary and keeps rows on server, a strong pattern), pagination with `has_more`, truncation markers with the way to fetch more, file or resource link for bulk.
- Self-describing next actions: include `next_actions` or HATEOAS-like links (`rel`, `href`, `method`, `description`) in successful responses and errors; RFC 8288 `Link` relations; RFC 9457 `type` links. Agents follow links more reliably than they reconstruct URLs.
- Thin MCP over HTTP or richer? Evidence and consensus [K, partly opinion]:
  - A well-designed HTTP API with a stable contract can back both SDKs and MCP; the MCP layer should be thin in transport and logic (auth, mapping, error pass-through), but not thin in tool shape: tools should be task-oriented compositions (search, get summary, run steps, chart) rather than mirrors of endpoints, per Anthropic's guidance. Auto-generated MCP servers from OpenAPI (e.g. FastMCP `from_openapi`, Stainless MCP generator) give broad coverage but poor agent ergonomics unless curated [K].
  - Keep business logic and caching in the HTTP API so website, SDKs and agents behave identically.

### Implication for DFO
1. Keep MCP as a thin adapter over the HTTP API with curated task-level tools (current `search`, `get_data`, `run_steps`, `chart`, `export_data`, `describe`, `get_skill` are already this shape); declare `outputSchema` and `structuredContent`, annotate read-only tools with `readOnlyHint` and idempotent ones with `idempotentHint`, and pass problem details through with `isError`.
2. Add `next_actions` and concise/detailed (`view`) controls to the HTTP responses, so the MCP layer does not invent them; add token-budget guards (row caps, `truncated`, `fetch_more`).
3. Publish `/llms.txt` (index of API docs, skills catalogue, OpenAPI link) and keep the skills catalogue as the agent guidance channel; treat llms.txt as low-cost and unproven.

---

## 12. Statistical data API standards and comparable APIs

### What a data consumer expects (synthesis)
- Discovery: list sources and datasets, search, browse hierarchy, availability of what exists for a selection.
- Selection by dimensions with a compact key or filter language; wildcard and time-range selection.
- Rich metadata attached to values: unit, scale, frequency, observation status, source, provenance, licence, last updated, revisions.
- Reproducibility: version or vintage addressing; citation string and DOI or stable URL.
- Formats: tabular CSV and Parquet for bulk, JSON for apps, SDMX or JSON-stat for interoperability.
- Bulk download that does not require paging through API calls.
- Predictable limits and errors.

### Standards
- SDMX 3.0 and 3.1 REST API [S/K]: https://github.com/sdmx-twg/sdmx-rest (spec repo), https://sdmx.org/ . SDMX 3.1 public release 1.0 May 2025, a minor revision of 3.0 (dataflows over a subset of dimensions among changes) [S] https://sdmx.org/wp-content/uploads/SDMX_3-1-0_Major_Changes_FINAL-1_0.pdf . 3.0 reduced the REST API to five resources (data, structure, schema, availability, metadata) with a single `structure` resource; breaking relative to 2.1 [S].
  - Data query: `GET /data/{context}/{agencyID}/{resourceID}/{version}/{key}?c[DIM]=...&attributes=&measures=&updatedAfter=&firstNObservations=&lastNObservations=`; `Accept` selects `application/vnd.sdmx.data+json;version=2.0.0`, `+csv`, `+xml` [K].
  - Structure query: `GET /structure/{type}/{agencyID}/{id}/{version}?references=&detail=` for codelists, data structures, dataflows.
  - Availability query: `GET /availability/{context}/{agency}/{id}/{version}/{key}/{componentID}` returns which values exist for a partial selection (drives faceted UIs) [S] https://docs.datacommons.org/api/sdmx/availability.html (Data Commons documents an SDMX availability endpoint).
  - Strengths: formal model of dimensions, attributes, codelists, units, versioned artefacts with semver ranges. Weaknesses: verbose, steep learning curve, uneven server support, long URLs.
- Frictionless Data Package v2 (2024) [K]: https://specs.frictionlessdata.io/ ; `datapackage.json` plus Table Schema for CSV with types and constraints.
- CSVW (W3C Rec 2015-2016) [K]: https://www.w3.org/TR/tabular-data-primer/ ; metadata JSON-LD for CSV.
- DCAT 3 (W3C Rec, 2024) [K]: https://www.w3.org/TR/vocab-dcat-3/ ; catalogue vocabulary, includes dataset series and versioning.
- Croissant (MLCommons, 1.0 in 2024) [K]: https://mlcommons.org/working-groups/data/croissant/ ; schema.org-based dataset description for ML, supported by Hugging Face and Kaggle. Later version numbers unconfirmed [?].
- Data citation: FORCE11 Joint Declaration of Data Citation Principles (2014) [K]; DataCite metadata and DOIs; versioned DOIs.

### Comparable APIs [K unless noted]
- Data Commons v2 REST API: `https://api.datacommons.org/v2/{node,observation,resolve,event,sparql}` with `X-API-Key`; entity `dcid`; `select` and `entity.dcids`, `variable.dcids`, `date`; response keyed by variable then entity with `facets` listing provenance (importName, provenanceUrl, measurementMethod, unit, observationPeriod) [https://docs.datacommons.org/api/rest/v2/ ]. Python client `datacommons-client` (v2, Pandas support) [https://docs.datacommons.org/api/python/v2/ ]. Data Commons also publishes an MCP server [?] and an SDMX endpoint [S]. DFO is built on this graph.
- World Bank Indicators API v2: `https://api.worldbank.org/v2/country/{codes}/indicator/{id}?format=json&date=&per_page=&page=`; response is a two-element array `[paging, data]`; keyless; source metadata by `source` id; Data360 API is the newer platform API [?, details unconfirmed]. https://datahelpdesk.worldbank.org/knowledgebase/topics/125589
- OECD Data Explorer SDMX API: `https://sdmx.oecd.org/public/rest/data/...` SDMX 2.1 REST, CSV and JSON, rate limited per hour [?, number unconfirmed] https://gitlab.algobank.oecd.org/public-documentation/dotstatsuite-documentation/-/blob/master/content/en/api/ (unconfirmed path).
- IMF: legacy `dataservice.imf.org` JSON RESTful, SDMX Central web services; a newer SDMX 3.0 portal and `api.imf.org` exist [?]. Guide: https://dsbb.imf.org/content/pdfs/IMFSDMXCentralWebServicesGuide.pdf [S, listed by search].
- Eurostat: SDMX 2.1 and 3.0 REST, JSON-stat 2.0, `Dissemination API`; user guide https://ec.europa.eu/eurostat/web/user-guides/data-browser/api-data-access/api-detailed-guidelines/sdmx3-0 [S, listed]. Bulk download via TSV/SDMX-ML files with a table of contents.
- FRED API: `https://api.stlouisfed.org/fred/series/observations?series_id=&api_key=&realtime_start=&realtime_end=`; requires a free key; `realtime_start/end` give vintage ("as known on date") data, with ALFRED as the vintage store; series metadata `series`, `series/categories`, `release`. Best example of explicit revision addressing for statistical data. https://fred.stlouisfed.org/docs/api/fred/
- Our World in Data: chart pages download as `https://ourworldindata.org/grapher/{slug}.csv`, `.metadata.json`, `.zip`; query parameters `tab`, `country`, `csvType=full|filtered`; catalog in the `owid-catalog` Python package and a public Datasette instance; each chart has JSON metadata with `origins`, `citation`, `unit`, `description`. https://docs.owid.io/projects/etl/api/ [K, not re-read; details [?]].
- IATI Datastore: `https://api.iatistandard.org/datastore/` Solr-based search over activities, transactions, budgets; API key (subscription) required [?]; Datastore Classic had keyless endpoints. https://developer.iatistandard.org/
- DBnomics: `https://api.db.nomics.world/v22/series/{provider}/{dataset}/{series}`; aggregates many providers into one uniform series model with `provider/dataset/series` ids, versioned dataset revisions kept in git repos; client packages for Python, R. https://docs.db.nomics.world/web-api/ [K].

### What the best ones do
- Discovery: SDMX availability and structure queries; Data Commons search and resolve; OWID catalog.
- Metadata: SDMX attributes, Data Commons facets, OWID metadata JSON with unit and citation.
- Units: explicit `unit` and `scale` on every series (Data Commons `unit`, SDMX `UNIT_MEASURE`, `UNIT_MULT`).
- Provenance and citations: per-series source, retrieval date, licence, and a ready citation string (OWID, DBnomics); versioned identifier.
- Bulk: files per dataset (Eurostat TSV, OWID zip, World Bank bulk, DBnomics git).
- Versioning: SDMX semantic versions with ranges, FRED vintages, DBnomics revisions, content-addressed snapshots (DFO).

### Implication for DFO
1. Map the snapshot manifest to standard dataset metadata: publish a Frictionless `datapackage.json` (or CSVW) and a DCAT 3/Croissant JSON-LD document with each `content_version` (unit, scale, frequency, coverage, licence, sources, `provenance`, creation time, citation string, DOI when pinned), and include per-column unit and observation-status columns in CSV and Parquet.
2. Offer an availability-style endpoint ("what exists for this selection") and a `citation` field with a stable versioned URL; consider an SDMX 3.0 read facade or at least SDMX-CSV output only if consumers ask, since the Data Commons graph is the native model.
3. Provide per-dataset bulk files and a catalogue file (Parquet or JSON listing) for offline discovery, and adopt FRED/DBnomics-style vintage addressing (`content_version` plus `as_of`) in the docs.

---

## 13. Natural-language-to-data interfaces

### Patterns observed [K unless noted]
- Wolfram|Alpha Full Results API [K]: https://products.wolframalpha.com/api/documentation ; returns pods, including an "Input interpretation" pod echoing how the query was understood, `assumptions` (alternative interpretations the client can select via the `assumption` parameter), `didyoumeans`, `tips`, `futuretopic`, and `success`/`error` flags. Short Answers and Spoken Results APIs return one string; the LLM API (2025) returns text tailored to LLM tools [?]. Pattern: always return the interpretation, with alternative assumptions as re-queryable tokens.
- Data Commons natural-language search (website "Ask" and NL API) maps questions to statistical variables and places, returning charts and an explanation; its programmatic NL endpoint is not part of the stable public v2 REST API [?]. The v2 `resolve` and node `search` endpoints give programmatic entity and variable resolution [K].
- Snowflake Cortex Analyst REST API [K]: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-analyst ; message response has `content` items of type `text` (interpretation), `sql` (statement), and `suggestions` when the question is ambiguous; semantic model plus "verified queries".
- Databricks Genie Conversation API [K]: https://docs.databricks.com/en/genie/conversation-api.html ; start conversation, poll message status, attachments with query text and result, suggested follow-up questions.
- Google BigQuery Conversational Analytics API [?]; Vanna and other text-to-SQL libraries expose a `generate_sql` step separate from `run_sql`.
- Disambiguation patterns:
  1. Return the interpreted query as a first-class, editable object (a spec) next to a plain-language sentence for confirmation (DFO's "confirmation sentence").
  2. Return ranked candidates with scores and reasons when ambiguous, each directly executable (a spec id or token), so the client picks without re-asking.
  3. Return a clarifying question only when no candidate is good enough, with options.
  4. Separate resolve (cheap, interprets) from execute (costly, builds data); execute takes the resolved spec, not the text, making it deterministic, cacheable and auditable.
  5. State what was not understood or not available (DFO: `no_data`, `unsupported`, `candidates`).
  6. Use graded confidence with a documented meaning; avoid raw model logits.
  7. Provide the exact scope used (entities, indicators, years) and gaps, so the user can check coverage before downloading.

### Implication for DFO
1. Keep the two-phase design (resolve then materialise) and state it as the contract: `resolve` never writes and is replayable; `datasets` accepts only specs. Make every part status (`resolved`, `candidates`, `no_data`, `unsupported`) a discriminated union with a documented schema, each candidate carrying an executable spec and a one-line reason.
2. Return the interpretation as both structured spec and `confirmation_sentence`, plus `assumptions` the client may override by posting a patch to the spec (Wolfram-style assumption tokens), avoiding another LLM call.
3. Record `model`, `prompt_version` and `graph_build` in the resolve response for audit, and cache resolve results keyed by normalised question plus graph build.

---

## 14. Service architecture for a Python API of this size

### Recommended practice
- Modular monolith [K]: one deployable, strongly separated modules with explicit public interfaces. Sources: Simon Brown "Modular monoliths" talk, Kamil Grzybek's modular monolith with DDD (https://github.com/kgrzybek/modular-monolith-with-ddd), Shopify's engineering write-ups on componentisation [K]. Fits a team that deploys one container, which DFO does.
- Hexagonal (ports and adapters), Alistair Cockburn [K]: https://alistair.cockburn.us/hexagonal-architecture/ ; domain core has no imports of HTTP, SDMX, LLM or storage; adapters implement ports (`Protocol` classes). Python text: Cosmic Python https://www.cosmicpython.com/ [K].
- Vertical slice [K]: organise by feature (resolve, create dataset, export) containing handler, models and persistence, reducing cross-layer coupling (Jimmy Bogard) https://www.jimmybogard.com/vertical-slice-architecture/ . Hybrid: vertical slices on top of a small shared kernel plus ports.
- Enforce boundaries in CI [K]:
  - import-linter: contracts `layers`, `independence`, `forbidden`; https://import-linter.readthedocs.io
  - tach: Rust-based, module interfaces and dependency rules, `tach check`; https://github.com/gauge-sh/tach (project status in 2026 [?]).
  - Plus ruff `TID251` banned imports, and `pydeps` for graphs.
- DDD bounded contexts and ubiquitous language [K]: Evans, Domain-Driven Design (2003); Vernon, Implementing DDD. Contexts for DFO: Interpretation (question to spec), Dataset (spec, versions, artefacts), Graph (knowledge graph lookups), Presentation (component specs), Skills. Define a glossary (spec, snapshot, content version, frame, facet, provenance) and use the same terms in code, API and docs. Anti-corruption layers around Data Commons/SDMX and Gemini.
- Background work on Cloud Run [K; verify at https://cloud.google.com/run/docs]:
  - In-process tasks (FastAPI `BackgroundTasks`, `asyncio.create_task`) are unreliable on Cloud Run with request-based CPU billing: CPU is throttled after the response and instances can be stopped at any time; they are acceptable only for best-effort work with instance-based CPU.
  - Cloud Tasks: durable queue delivering HTTP requests to a Cloud Run service with OIDC auth, retry and rate controls, dedup by task name; good for operation execution with at-least-once delivery (needs idempotent handlers).
  - Cloud Run jobs: run-to-completion containers, up to many hours, triggered by API, Scheduler or Workflows; good for large materialisations and maintenance (DFO already has a worker and maintenance job).
  - Cloud Run worker pools: for pull-based queue consumers without HTTP; availability level in 2026 unconfirmed [?].
  - Pattern: API writes an operation row, enqueues a Cloud Task or starts a job execution, worker updates operation state with heartbeat and lease, API polls. Keep the operation store as source of truth, handlers idempotent by `operation_id`.
- FastAPI at scale [K]: https://fastapi.tiangolo.com
  - Dependency injection via `Depends` for request-scoped resources; `lifespan` context manager for startup and shutdown state (`app.state`), replacing `on_event`; routers per module with `APIRouter` and tags; settings via `pydantic-settings` (https://docs.pydantic.dev/latest/concepts/pydantic_settings/) with a single typed `Settings` object, env prefix, and `lru_cache` dependency.
  - Keep route handlers thin; call application services; avoid global singletons; make composition root explicit so tests swap adapters.
  - Avoid blocking calls in async paths (Pydantic validation and pandas/pyarrow in threadpool or worker).
- Observability with OpenTelemetry [K]: https://opentelemetry.io/docs/languages/python/ ; HTTP semantic conventions stable; `opentelemetry-instrumentation-fastapi`; export to Cloud Trace via OTLP; propagate W3C `traceparent` from the Next.js gateway so one trace spans gateway, API and worker; put trace id in problem details and logs (structured JSON with `logging.googleapis.com/trace`); custom metrics: operation duration, queue depth, cache hit rate, LLM latency and tokens; GenAI semantic conventions exist but are in development status [?] https://opentelemetry.io/docs/specs/semconv/gen-ai/ . Define SLOs per surface.

### Implication for DFO
1. Declare the module boundaries as import-linter (or tach) contracts, one per bounded context plus a forbidden-import contract keeping domain code free of FastAPI, Gemini and storage SDKs; run them in `just check`. Write a one-page glossary used by code and API.
2. Move all long work off the request path: operations are rows plus Cloud Tasks (or job) executions with idempotent handlers and heartbeats; do not rely on in-process background tasks, and document the CPU-allocation setting if any remain.
3. Adopt OpenTelemetry end to end with `traceparent` from the gateway, trace ids in problems and logs, and SLO dashboards for resolve latency, dataset build duration and cache hit rate; keep settings in one `pydantic-settings` class loaded in `lifespan`.

---

## 15. Architecture review method

### Recommended practice [K]
- ATAM (SEI, Kazman, Klein, Clements) [https://www.sei.cmu.edu/library/atam-architecture-tradeoff-analysis-method-collection/ ]: elicit business drivers, build a quality attribute utility tree, express each attribute as a scenario (stimulus, source, environment, artefact, response, response measure), analyse architectural approaches for sensitivity points, trade-off points and risks, and prioritise. Lightweight version for a small team: 6 to 10 scenarios, one workshop, a risks and non-risks list.
- Example scenarios for DFO:
  - Availability: Gemini is down; `/search/resolve` returns a documented `503` with `Retry-After` within 2 s and other surfaces are unaffected.
  - Performance: a cached snapshot file request is served from the CDN in under 100 ms p95 without touching the origin.
  - Modifiability: adding a new data source requires changes in one module and no OpenAPI breaking change.
  - Evolvability: a breaking change reaches clients only with 6 months of `Deprecation` notice.
  - Cost: anonymous traffic cannot exceed a daily LLM spend.
- ADRs: Michael Nygard format; MADR 4.0 (2024) is the common markdown template [K]: https://adr.github.io/madr/ . Store in `docs/decisions/`, one per decision, status and consequences, link to evidence.
- C4 model (Simon Brown) [K]: https://c4model.com ; context, container, component, code views; diagrams as code with Structurizr DSL or Mermaid; keep context and container diagrams current.
- Fitness functions (Ford, Parsons, Kua, Building Evolutionary Architectures, 2nd ed. 2022) [K]: automated checks of architecture characteristics in CI: import-linter contracts, oasdiff breaking check, latency budgets in load tests, cache-header tests, no `GET` that writes (test asserts no store mutation), response size ceilings.
- Strangler-fig [K]: Fowler, https://martinfowler.com/bliki/StranglerFigApplication.html ; route traffic through a facade and replace functionality piece by piece, retire the old path last. Fits moving from today's routes to a redesigned `/api/v1` or `/api/v2`.
- Expand and contract (parallel change) [K]: https://martinfowler.com/bliki/ParallelChange.html ; add the new shape beside the old (expand), migrate clients, remove the old (contract). For APIs: add new fields or routes, dual-write or dual-serve, emit `Deprecation`/`Sunset`, monitor usage per old route via the gateway, then remove.

### Implication for DFO
1. Run a half-day ATAM-lite on six to eight scenarios (resolve availability, cache hit, anonymous abuse, breaking change, data-source addition, LLM cost) and record each risk and trade-off in an ADR.
2. Turn the decisions into fitness functions in CI: import-linter, oasdiff, Schemathesis, a cache-header conformance test, a "GET never writes" test, and an SSE-equals-JSON parity test.
3. Migrate by expand and contract behind the existing gateway (strangler-fig): ship new routes and headers alongside the old, mark old ones deprecated with usage metrics, and keep a C4 container diagram plus a migration ADR as the map.

---

## Ten practices that would most distinguish a state-of-the-art design for DFO

1. Safe `GET`: no read route writes or builds; materialisation is an explicit `POST` creating an operation or version, and a content-addressed spec makes repeats idempotent.
2. Immutable, content-addressed artefact URLs with `Cache-Control: immutable`, strong ETag and `Repr-Digest`, plus a short-TTL head pointer, so nearly all bytes are served from the CDN.
3. One standard sync-or-async contract: `Prefer: respond-async|wait`, `202` with `Location`/`Retry-After`, an AIP-151/Azure-style operation resource pointing at the immutable snapshot.
4. RFC 9457 problems with absolute dereferenceable `type` URLs, a published machine-readable code registry, `retryable`/`retry_after`, `alternatives` and `next_actions`, designed for agent recovery.
5. Streaming parity: SSE with a documented event taxonomy, ids and `Last-Event-ID` replay, heartbeats, and a final `result` event identical to the JSON body, verified by a conformance test.
6. A single OpenAPI document (3.1 now, 3.2 for `query` and `itemSchema` when tooling allows) as the contract, gated by Spectral, oasdiff and Schemathesis, with generated SDK cores and an Arazzo workflow for the main flow.
7. A published compatibility and deprecation policy using `Deprecation` (RFC 9745) and `Sunset` (RFC 8594), additive evolution, and tolerant-reader rules, with one version mechanism (`/api/v1`).
8. Dataset descriptions in standard forms: Frictionless or CSVW plus DCAT/Croissant per version, per-column units and observation status, citation string, vintage addressing, and availability queries.
9. Two-phase natural-language design: resolve returns interpretation, candidates, assumptions and executable specs; execute takes only specs; audit fields (model, prompt version, graph build) are returned.
10. Architecture held by fitness functions: import-linter module contracts by bounded context, durable background work (Cloud Tasks or jobs), end-to-end OpenTelemetry with trace ids in problems, and ADRs plus an expand-and-contract migration plan.

## Items not confirmed from a primary source

- All datatracker, rfc-editor, openapis.org and modelcontextprotocol.io pages were unreachable; statuses of the Idempotency-Key, RateLimit and QUERY drafts and the MCP and OpenAPI 3.2 facts come from search-result summaries only.
- QUERY becoming RFC 10008 rests on one search result; verify.
- Whether any RateLimit draft revision newer than -11 exists; whether Arazzo 1.1.0 is released.
- Current Stripe release name after 2025-08-27.basil.
- Exact status of Cloud Run worker pools, tach maintenance, Croissant versions, TypeSpec 1.0, Optic acquisition, Data Commons MCP server, OECD/IMF/IATI/Data360 current API details.
- Whether llms.txt is read by major LLM providers.
- Rule numbers in Zalando and Azure guidelines were not re-read; section names given from memory.
