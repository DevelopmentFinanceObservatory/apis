# Red-team review: `05-target-contract.md` (DFO API v2)

Reviewer: independent, adversarial. Read: 05 in full, 06 in full, 07 phases and migration tables, 02 (Q- scenarios, K-27), 03 (G- list), 04, A12, A16 (I-15, I-19, I-62, I-63, K-25), A2 and A11 excerpts. Checked in code: `apis/src/datasets_api/frame_name.py`, `apis/src/presentation_api/doors/components.py`, website `src/lib/proxy/caller.ts`, `src/lib/proxy/apiKey.ts`, `src/lib/studio/promptAllowance.ts`. Did not read `run/`, `proposals/` or `.claude/`.

Counts: **6 critical, 24 major, 24 minor.** Ranked by severity, then confidence.

---

## Critical

### C1. Any anonymous request can poison immutable and short-cached URLs at the edge for up to a year
- **Rests on.** §7 Caching: "Routes 3, 8 and 10 send `Vary: Accept`, but the edge is assumed not to vary on `Accept`, so for route 3 only the JSON form is edge-cached". Rule 5: "The brief view is also served as `text/markdown`" on *every read*. Route 10 is class I (`max-age=31536000, immutable`). Route 22 serves `Accept: image/png` under class S. 06 §3 limits the JSON-only rule to answers.
- **Scenario.** An attacker sends `GET /v2/datasets/ds_X/versions/cv_Y` with `Accept: text/markdown` before anyone else reads it. Cloudflare stores the markdown under the URL, which is the cache key. Every SDK, website and agent that reads the version's JSON facts gets markdown for a year, because immutable content is never revalidated. The same applies to `GET /v2/cards/{id}` (a PNG served to the website's JSON reader), and to routes 6, 14 and 15 if they also serve markdown.
- **Confidence.** High. The contract states both premises. 06 risk 9 tests only route 3.
- **Fix.** Put the representation in the URL for every cacheable route (`.md`, `?format=png`, `?view=`), or have the edge bypass the cache for any `Accept` other than JSON on all cacheable routes. Add a CI test on every route that sends each `Accept` and checks that no cached body crosses representations.

### C2. The anonymous tier amplifies cost and load without bound: model calls, 2M-row builds, permanent storage
- **Rests on.** Rule 6: "Reads need no credential". Routes 3, 4, 5, 8 and 19 accept callers marked "any". 06 §7: builds are admitted up to 2,000,000 rows and 800 requests, and queued interactive jobs are capped at 64 *globally*. §10: "Cost is recorded per request but has no ceiling". §7 limits are per minute only, with daily allowances for writes only. Anonymous callers are counted by "an HMAC of the client address".
- **Scenario.** A script rotates through a /64 of IPv6 addresses (2^64 keys) and sends `GET /v2/answers?q=<random wording>`. Each wording misses both the edge and the memo, and each runs extraction plus bind for up to 8 parts, with two samples. Gemini spend is unbounded. In parallel, `POST /v2/datasets` with a definition whose `window.from` varies by year, then `POST .../versions`, admits 64 near-2M-row builds. Each build makes up to 800 SDMX reads against a Data Commons mixer that runs 1 or 2 instances (06 risk 6). Every legitimate build then answers `503`, the mixer saturates, and every version and dataset is kept forever (F-28, "Every version is kept").
- **Confidence.** High on the text. Medium on the exact spend, because no rates are published in 05.
- **Fix.** Give the anonymous tier no builds above the synchronous estimate (100k rows), or none at all. Cap queued jobs per caller. Set a daily model-call allowance per tier and per address bucket, plus a global model-spend circuit breaker. Key IPv6 callers by /64. Make answers with a fresh wording cost more limiter units than repeats.

### C3. The primary audience, agents in hosted MCP clients, collapses into one anonymous bucket per host and loses `chart`
- **Rests on.** §7 Authentication: only a static `Authorization: Bearer` key or a DFO-issued token. Route 20 requires a bearer. "Anonymous callers are counted by an HMAC of the client address". "Cloudflare's per-IP rule stays as a flood guard at ten times the anonymous rate". §9 defers OAuth: "Reverse to an OAuth resource-server model if MCP clients outside DFO need delegated user access".
- **Scenario.** A user adds `https://api.developmentfinance.org/v2/mcp` as a connector in a hosted assistant. Hosted connectors offer OAuth or no auth, not a static header (from my knowledge of current hosts, not verified here). Every user of that host therefore arrives from the host's few egress addresses, in one anonymous bucket. At the journey (i) example rate of 60 answers a minute, the whole host shares 60 a minute, and the Cloudflare flood rule can block the host's addresses outright. `chart` (route 20) refuses with `401` for all of them. Today the public MCP `chart` works with no session: components take write tokens, not sessions (`presentation_api/doors/components.py` docstring, A11 §3).
- **Confidence.** Medium. The contract text is certain. The behaviour of hosted connectors comes from outside knowledge.
- **Fix.** Ship MCP authorisation as an OAuth 2.1 resource server (RFC 9728 metadata) in v2.0, not as a reversal condition. Key the anonymous MCP tier on `Mcp-Session-Id` or the client identity rather than the IP. Allow anonymous card creation at a small daily cap with an unguessable id, as v1 does.

### C4. Takedown cannot be honoured: withdrawn data survives in card payloads, derived versions, bundles and year-long caches
- **Rests on.** §5 Card: `payload` holds "resolved values, one per frame row", `revision=n` is immutable and class I. 06 §5: `revision` is append-only. Rule 3: "returns the same bytes for ever, or `410`". I-19 (A16): "A revoked base version revokes derived downloads". 05 says nothing on cascading to derived versions. Class I sends `max-age=31536000, immutable` to browsers. 06 §14: the SDK keeps a "local cache by `cv_`".
- **Scenario.** A source asks DFO to withdraw `cv_A`. The admin job purges `cv_A` by tag. But a fixed card drawn on `cv_A` still serves the same values from its stored payload at `/v2/cards/card_X?revision=3`, under an immutable class I URL. A derived version built from `cv_A` (rank, share) still serves its rows. Bundles downloaded earlier carry them, browsers keep the rows for a year without revalidating, and SDK caches keep them indefinitely. Compared with v1, this regresses I-19 for derived data.
- **Confidence.** High on the text. Medium on legal impact.
- **Fix.** Define takedown as a closure over derived versions, card revisions and page expansions, recorded in a `takedown` table that every read checks first. Remove `immutable` and cap browser `max-age` on rows and revisions (for example `max-age=86400, s-maxage=31536000`). Redact payloads of card revisions that reference a withdrawn version.

### C5. A single trusted LLM-agent service can mint tokens for any user
- **Rests on.** §7: "The issuers are the website ... and the Studio harness ... Both sign subjects in the website's account namespace". 06 §3 checks only `iss`, `aud` and `exp`. Route 25 accepts an "owner (user token)" without saying from which issuer. §5 Card ownership transfer works by a `guest` claim.
- **Scenario.** The harness runs a model loop with tools, so a bug, a prompt-injection path into its token code, or a stolen harness signing key lets it sign `sub=user_<anyone>`. Owner ids appear in every public card body (`"owner":"user_9f2c"`). The attacker reads a victim's id from a published card, mints a token, then `PATCH`es or withdraws every card the victim owns, and calls `POST /v2/keys` if route 25 accepts harness tokens. That gives durable key access. The design also gives no per-issuer scope, no `jti` and no replay limit.
- **Confidence.** Medium. This is design-level trust concentration, not a demonstrated exploit.
- **Fix.** Scope each issuer: the harness may sign only `scope=cards:write` for subjects the website delegated to it, via a website-signed delegation token or token exchange (RFC 8693). Accept only website tokens on routes 25 to 27 and on ownership transfer. Hide `owner` from non-owners.

### C6. `Idempotency-Key` on `POST /v2/keys` either stores the plaintext secret for 24 h or breaks the replay promise
- **Rests on.** §7 Idempotency: "`POST /v2/cards` and `POST /v2/keys` take `Idempotency-Key` ... A repeat with the same body returns the first response". §5 Key: "The secret `dfo_live_...` is returned once at creation, and only its hash is stored". G-13: "only the write token's digest stored". The key's scope (per owner or global) is unstated.
- **Scenario.** To replay the first response, the server must keep the secret in the idempotency store for 24 hours, so a database read leaks live keys. If keys are not scoped per owner, user B sending A's `Idempotency-Key` with the same body (`{"name":"laptop script"}`) receives A's response. For cards that is A's card id. For keys it would be A's secret.
- **Confidence.** High on the contradiction. Medium on the cross-owner case, which depends on implementation.
- **Fix.** Scope idempotency records to (owner, key). For `POST /v2/keys`, a repeat returns the key metadata without the secret, plus `409` with action `stop` telling the caller to revoke and reissue.

---

## Major

### M1. Answers cut by the 15 s budget are cached at the edge, and today's slow no-data answers become partial
- **Rests on.** §5 Answer: "A part cut by the 15 s budget sets `partial: true`, and the answer is not memoised". Route 3 is class R (`max-age=300, stale-while-revalidate=3600`) with no exception for partial answers. A15/03: no-data answers take p99 36 s in the engine today.
- **Scenario.** A slow Data Commons read cuts a part, and the partial JSON answer is cached publicly. For about an hour everyone gets the partial answer. Questions that need the UN gap-fill pass, and that v1 answers after 20 to 36 s, are now `partial` or `no_data`.
- **Confidence.** High on the caching gap. Medium on how often parts are cut.
- **Fix.** Send `no-store` (or `max-age=0`) on any answer with `partial: true`. Report the share of answers that lose data against v1 on the eval corpus before choosing 15 s.

### M2. The 2,000-character brief view cannot hold what the contract puts in it, and agents cannot page
- **Rests on.** Rule 5. §5 Version: "The brief view lists at most ten series". Answers hold up to 8 parts (06 §8). MCP tool parameters have no paging or view argument. I-43: never compute by hand.
- **Scenario.** I computed the brief facts with ten realistic CRS series: **3,462 characters**, while one series is 274. An 8-part answer is about 4,400. Either the CI size test fails or the server truncates by an unstated rule. A model asked about series 11 of 44 has no MCP route to its facts, so it computes by hand or invents.
- **Confidence.** High (computed).
- **Fix.** State the truncation rule (about five series, then `series_total` plus a `next`), and add `page` or `series=` to `get_data`. Or raise the cap and test the real maximum.

### M3. `get_data` with a question bypasses assumptions, departures, candidates and refusals
- **Rests on.** §4 MCP `get_data`: "Pass a question ...". The §3 example result has only `sentence` and `series`. Behaviour on `candidates`, `mixed`, `declined` or multi-part answers is unspecified. I-25 says every assumption names its edit.
- **Scenario.** A model told to minimise calls passes "aid to Congo" straight to `get_data`. The answer is ambiguous, or it assumes current USD while the user wanted constant prices. The tool returns a figure, or an undefined error, and the model states it with no assumption shown. Models will skip `search` because the description says one call is enough.
- **Confidence.** High on the gap.
- **Fix.** When a question is given and the answer is not a single `definite` part with no assumptions, return the answer, with no data, and a "choose or confirm" line. Always echo `assumptions` in the `get_data` result.

### M4. MCP annotations are wrong, so hosts will ask approval on every call and retry `chart`
- **Rests on.** §4 MCP: "Annotations mark `describe` and `get_skill` as `readOnlyHint` and every tool as `idempotentHint`". In the MCP schema, `destructiveHint` defaults to true when a tool is not read-only.
- **Scenario.** Hosts treat `search`, `get_data` and `refine` as potentially destructive and prompt the user on each call. `chart` creates a new card each call yet claims to be idempotent, so a host retry after a timeout makes duplicate cards and spends the 500 a day allowance.
- **Confidence.** High on spec defaults (my knowledge of the MCP schema).
- **Fix.** Mark `search`, `get_data`, `refine` and `describe` `readOnlyHint: true` (their dataset inserts are content-addressed). Mark `chart` `idempotentHint: false, destructiveHint: false`, and give `chart` an idempotency key.

### M5. Long polls let anyone exhaust the API's concurrency
- **Rests on.** Route 12 is open to "any". §7: "`Prefer: wait=N` (default 25, maximum 60)". 06 §2: concurrency 40, at most 5 instances (200 slots). SSE holds a slot up to 15 s, and file streams hold slots.
- **Scenario.** The attacker starts one 2M-row job, then opens 200 `GET /v2/jobs/{id}` requests with `Prefer: wait=60`, renewed every minute. The API is full. Per-class queues of 2 s then turn legitimate requests into `503`. No build needs to run beyond the first.
- **Confidence.** High (arithmetic from 06).
- **Fix.** Count held waits per caller and per job. Cap concurrent waits per caller at 2 or 3. Serve waits from a separate class with its own small cap, or use SSE progress with a per-caller limit.

### M6. A `GET` on a job blocks 25 s by default, so progress bars and curl polls hang
- **Rests on.** §7: "Route 8 and the job read take `Prefer: wait=N` (RFC 7240, default 25 ...)". 06 §7: "A request is released on a terminal state or when its wait ends". Progress is written every 1.5 s.
- **Scenario.** The website polls `GET /v2/jobs/job_…` to show "910,000 of 1,840,000 rows". Each poll hangs 25 s, so progress updates every 25 s. A curl user sees a 25 s hang on a status read.
- **Confidence.** High.
- **Fix.** Default to wait 0 on route 12 when `Prefer` is absent. Release a waiter on any progress change when it asks for `Prefer: wait=N; progress`.

### M7. API readiness depends on the website, the Studio harness and Gemini
- **Rests on.** 06 rule 5 and §10: `/readyz` needs "issuer keys" from both issuers' JWKS, and the Gemini and Jev key checks, where "400, 401, 403 and 404 block start". This conflicts with K-13 and §6 (i): "every other route keeps working".
- **Scenario.** The website deploy is broken, or the harness is down, so its JWKS fails. Gemini answers `403` because billing lapsed or the key was restricted. Any API scale-out, crash restart or deploy then never becomes ready, and reads, rows and MCP all die.
- **Confidence.** High on the text.
- **Fix.** Keep the last good JWKS on disk or in Postgres and start without a fresh fetch. Only a missing setting should block readiness. Report a model failure as degraded, not unready.

### M8. Postgres sits in front of every origin request with no fail-open rule
- **Rests on.** §7 Rate limits: "One Postgres upsert per origin request" (06 §3). Answers insert datasets. Today the website limiter has an in-memory fallback (A12 §3.2: 400 ms DB deadline, fallback).
- **Scenario.** A Cloud SQL failover or a maintenance restart takes 30 to 90 s. Every origin request fails, including `rows` whose bytes sit in GCS and stored answers. That contradicts §6 (i) graceful degradation.
- **Confidence.** High.
- **Fix.** State a fail-open limiter (per-instance token bucket when the upsert exceeds 50 ms). Answer reads that need no write when the database is unavailable.

### M9. "Immutable" version facts and renders are not byte-stable
- **Rests on.** Route 10 is class I with a strong ETag, while 06 §9 says "Facts from stored JSON, labels from the release in memory". Rows are "rendered by `api` as a stream" (06 §7), and §3 promises `Repr-Digest`.
- **Scenario.** A label changes in a new release, so the origin's facts bytes for the same `cv_` change while the edge keeps the old copy under the same strong ETag for a year. Different instances disagree. An xlsx render embeds zip timestamps, and Parquet writes `created_by` with the pyarrow version, so a library upgrade changes the bytes of "the same rows URL for ever" and its `Repr-Digest`.
- **Confidence.** Medium-high. The Parquet footer fact is from my knowledge of pyarrow.
- **Fix.** Store labels in the facts at build. Promise byte stability only for the canonical Parquet and the default CSV. Give other renders weak ETags and pinned renderer settings, and put the renderer version in their URL.

### M10. Render permutations are a cheap CPU denial of service
- **Rests on.** Route 11 takes `format`, `layout`, `columns`, `group_by` and `totals`. 06 AD-11 renders each combination on demand on `api` (2 vCPU).
- **Scenario.** An anonymous caller requests a 1.8M-row version as `format=xlsx` with 500 orderings of `columns=`. Each is an edge miss and a full render in `api`.
- **Confidence.** High.
- **Fix.** Canonicalise `columns` (sort) and redirect other orderings to the canonical URL. Limit on-demand renders by size per tier. Make large non-default renders a job.

### M11. Storage, rows and refresh work grow without bound from cheap requests
- **Rests on.** "Every dataset an answer names, candidates included, is stored" (on `GET`). "A dataset is never deleted". "Every version is kept". Free guest identities may create 500 cards a day each. 06 §2: the release job "enqueues background refresh jobs for datasets that live cards draw on".
- **Scenario.** A crawler following answer links inserts datasets. A guest script makes 500 live cards a day on distinct definitions, so every release enqueues hundreds of refresh builds for ever. The $12 a month storage estimate assumes 10,000 versions a month [A] with no abuse.
- **Confidence.** High on the text.
- **Fix.** Make datasets inserted by answers expire unless a version, card or key-holder references them. Refresh only for cards read in the last N days. Give guests a small card allowance.

### M12. Shared addresses and IPv6 regress against v1 keying, and daily caps are gone
- **Rests on.** "Anonymous callers are counted by an HMAC of the client address". Today the website keys IPv6 by /64 and browsers by a visitor cookie (`website/src/lib/proxy/caller.ts:6,185-207`), with daily caps of 1,000 per visitor, 5,000 per address and 10,000 per key (A12 §3.2).
- **Scenario.** Under university or carrier-grade NAT, one bucket throttles a whole campus. Over IPv6, one subscriber gets 2^64 buckets. Without daily caps, a free key or an address runs at the per-minute rate all day.
- **Confidence.** High (verified in code).
- **Fix.** Key IPv6 by /64. Give browsers a cheap website-issued visitor token with its own bucket. Restore daily caps on the `answer` and `build` classes.

### M13. The private card list can be served from the public cache
- **Rests on.** Route 21: "P for `owner=me`, else S". §7: the edge cache ignores `Authorization`, and "the origin marks caller-dependent responses private".
- **Scenario.** `GET /v2/cards?owner=me&published=true` (or `owner=user_x`, if accepted). If the class rule matches `published=true` first, the private list goes out as `public, max-age=60` and the next caller with a different token gets it.
- **Confidence.** Medium.
- **Fix.** Make `owner=` and `published=` mutually exclusive (refuse with `request_invalid`). Make any request carrying credentials on route 21 private. Add a cache-matrix case.

### M14. Anyone can publish to the first-party Library, with no moderation
- **Rests on.** `GET /v2/cards?published=true` lists everyone's published cards. 07 phase 5: "The Library lists published pages". Free guest identities. The format of page `text` is unspecified.
- **Scenario.** A spammer publishes 500 pages a day with phishing text or links. They appear in the Library on developmentfinance.org. If `text` is markdown or HTML rendered by the website, this is stored XSS on the first-party origin.
- **Confidence.** Medium.
- **Fix.** Separate "published" (link-shareable) from "listed" (editorially approved). Define `text` as plain text, or a restricted markdown subset, rendered with sanitisation.

### M15. A content-addressed `cv_` can belong to several datasets, but the contract treats it as one dataset's
- **Rests on.** I-15: "Distinct definitions can share one version". `frame_name.py` hashes only frame content. Takedown, `Cache-Tag: cv_…`, `replaced_by` and the version table (`cv_`, `ds_`) assume one owner dataset. Facts carry a dataset-specific `sentence`.
- **Scenario.** Datasets A and B produce identical bytes. Taking down A's version withdraws B's. `replaced_by` names A's URL for B's readers. After takedown, a rebuild of A from unchanged upstream regenerates the withdrawn `cv_`, which is then either served again (breaking takedown) or a permanent `410` that points to itself.
- **Confidence.** Medium-high.
- **Fix.** Key the facts and the takedown record on (`ds_`, `cv_`). Define rebuild-after-takedown: the build refuses with `version_withdrawn` and the dataset reports `withdrawn_upstream`.

### M16. Node ids with slashes cannot be path parameters in OpenAPI 3.1
- **Rests on.** `/v2/nodes/{id}` and `/v2/nodes/{id}/members`, with ids such as `country/KEN` and `dc/s/OECD_CRS`. §14 says SDK types are generated from OpenAPI. OpenAPI forbids unescaped `/` in path parameter values (my knowledge of the spec).
- **Scenario.** Generated clients send `/v2/nodes/country%2FKEN`. Some proxies reject or decode `%2F`. A hand-written client calls `/v2/nodes/dc/s/OECD_CRS/members`, which can be routed ambiguously.
- **Confidence.** High.
- **Fix.** Take the node id as a query parameter (`/v2/nodes/describe?id=`), or specify percent-encoding and test it through Cloudflare and Cloud Run.

### M17. `no_data` is overloaded for ambiguity and for invalid edits
- **Rests on.** Journey (i): "Congo" returns `"status":"no_data"` with `entity_ambiguous`. Journey (b): "An impossible edit is a part with `status: no_data`". Part statuses include `candidates`.
- **Scenario.** The website and agents branch on `status`, show "No data", or tell the user DFO has nothing for Congo, while the alternatives sit unread.
- **Confidence.** High.
- **Fix.** Ambiguity is `candidates` (or a new `needs_choice`). An invalid edit is a refusal with status `refused`. `no_data` means only that the data is absent.

### M18. The search page loses its data preview and pays a build per result
- **Rests on.** §5: `preview` is one value (`label`, `period`, `value`, `unit`) in the full view only. Today the stream carries `observations` events, a `headline` and `years_with_data` (A2 lines 101, 173, 181). The stream example shows brief fields. Whether SSE supports `view=full` is unstated. `members.items` are ids only.
- **Scenario.** To draw the result chart the page must `POST .../versions` (5 to 15 s cold, a build and a stored version) for every search a visitor views. It needs `view=full` for tokens and candidates, which may not stream, and batched node reads (50 ids a call) for member labels.
- **Confidence.** Medium.
- **Fix.** Put a bounded preview (for example 50 rows) in the full view and allow `view=full` on SSE. Add labels to `members.items`.

### M19. The quickstart's second call is wrong for a first-time caller, and a CSV caller gets no warnings
- **Rests on.** §3: "-> 200, the rows". Journey (c): `201` with the bytes, or `202` with a JSON job. §6 (i): "serves the last stored version with a warning `upstream_unavailable`".
- **Scenario.** A developer runs `curl ... -H 'Accept: text/csv' > data.csv` on a fresh dataset and gets a JSON job document in `data.csv` with exit code 0. When Data Commons is down, the CSV is stale with no sign, since the warning has no place in CSV.
- **Confidence.** High.
- **Fix.** Make the quickstart show all three outcomes. With `Accept: text/csv`, add a warning header (or a `Warning`-style link) and make a `202` answer `406`-like with action `retry` only when `Prefer: respond-async` is absent, or document it.

### M20. The `action` vocabulary contradicts itself
- **Rests on.** §7: the three actions are `retry`, `fix` and `stop`, and "a client switches on it and needs no code table". `version_withdrawn` has action `stop` but carries `replaced_by`. 07 §migration: "`/api/v1/*` answers 410 with `action: upgrade`". `job_expired` is to name the version, but 06 §2 deletes terminal jobs over 30 days old.
- **Scenario.** An agent that obeys `stop` never follows `replaced_by`. An SDK whose exception classes are built "by `action`" meets the unknown `upgrade`.
- **Confidence.** High.
- **Fix.** Give `version_withdrawn` the action `fix` with `next`. Add `upgrade`, or map it to `fix`. Keep a tombstone for expired jobs.

### M21. The guest-to-user ownership transfer cannot be carried out as written
- **Rests on.** §5 Card: "A guest's cards move ... by a `PATCH` of `owner` to `"me"`". "Revise and withdraw need the owner and `If-Match`". `GET /v2/cards?owner=me` lists only the caller's cards.
- **Scenario.** On sign-in the website must transfer the guest's cards. It cannot list them (the guest token has expired, and `owner=me` with the user token lists the user's cards). Each card needs its own `PATCH`, its `If-Match`, and an exception to "owner only". Guest cards made in Studio are lost.
- **Confidence.** High.
- **Fix.** Add one `POST /v2/owners/me/claims` with the guest claim, which moves all of the guest's cards atomically.

### M22. The stream recovery claim is false
- **Rests on.** Journey (a): "A dropped stream is recovered by repeating the GET, which the shared memo answers". The memo stores only complete answers whose samples agree, and is written "after the response" (06 §8). Events carry `id`, but resumption is not defined.
- **Scenario.** A stream drops at 4 s. The memo is empty, so the repeat reruns cold, with model cost twice and possibly a different interpretation. Browser `EventSource` reconnects on its own after a normal close, so it repeats the request after `result`, and sends `Last-Event-ID`, which the server ignores.
- **Confidence.** High.
- **Fix.** Single-flight in-progress answers by memo key so a repeat joins the running computation. Send `retry:` and document closing the stream on `result`, or drop `id:`.

### M23. Who a limit counts is unclear: tiers and key-versus-owner keying contradict 06
- **Rests on.** 05 §7 lists tiers `anonymous`, `guest`, `user` and `first_party`. 06 §3 lists "anonymous, key, first-party". "A user may hold 10 keys and issue 10 a day".
- **Scenario.** If limits are per key, one user with 10 keys gets 10 times the rate. Sign-up is free, so accounts multiply further.
- **Confidence.** High on the contradiction.
- **Fix.** Count per owner, publish the tier list once, and make 06 match.

### M24. The "same body from edge, memo or fresh run" promise cannot hold
- **Rests on.** §5 Answer: "The same question under the same release and engine build gives the same body, whether from the edge, the shared memo or a fresh run". The §8 test compares stream and buffered output byte for byte. The model samples, and the memo stores only agreed samples. Preview values are live reads. Deploys overlap two engine builds.
- **Scenario.** A fresh run whose samples disagree is still served, and differs from the next run. The CI comparison is flaky unless both runs hit the memo. During a rolling deploy, two instances return different bodies and ETags for one URL.
- **Confidence.** Medium.
- **Fix.** Promise equality of stream and buffer within one request, and of repeats only once memoised. Make the CI test use recorded model responses.

### M25. The migration phases cannot deliver the MCP tools they promise
- **Rests on.** 07 phase 1 ships "`POST /v2/mcp` with the seven tools", but routes 3 and 4 (`search`), 7 (`refine`) and 14 and 15 (`describe`) ship in phase 3, and cards (`chart`) in phase 5. Phase-1 "preview" `ds_` ids contradict rule 3 ("Ids are permanent") and "anyone can recompute" (§7).
- **Scenario.** Phase 1 either ships four of seven tools or runs `search` and `chart` on v1 internals with different ids. Agents cite preview ids that later redirect.
- **Confidence.** Medium-high.
- **Fix.** Make phase 1 ship `get_data` (by id) and `describe` only, or move identity version 2 and answers into phase 1.

---

## Minor

1. **05 and 06 disagree on cache headers.** 05 class R is `public, max-age=300, stale-while-revalidate=3600`; 06 is `public, s-maxage=300`. Class S is `max-age=60, swr=600` against `s-maxage=60`. `/v2/releases/current` is class S in 05 and no-store in 06. With 05's `max-age`, an owner who revises a card, or a client that builds a new version, sees the old copy in its own browser for up to 11 minutes despite the edge purge. *High.* Fix: `s-maxage` for S, plus `max-age=0, must-revalidate` for browsers.
2. **Issuer token lifetime.** 05 says at most 10 minutes, 06 says at most 15. *High.* Fix: one number.
3. **Several rules in §1 are false as written.** Rule 6, "Writes need a bearer credential", is false for routes 4, 5, 8 and 19, which take any caller and write datasets, jobs and versions. Rule 5, "every read has two views", is false for rows, `openapi.json` and the model document. Rule 1 names three writes on reads, while 06 says two, and point 6 adds `last_used_at`. *High.* Fix: restate each rule with its scope.
4. **"One code has one status everywhere" is broken.** `upstream_unavailable` is both a `200` warning and a `503` problem. The status for the build ceiling (K-25) is unspecified. 413 means request content too large, not result too large. *High.* Fix: separate warning codes from problem codes, and give the ceiling `422 too_many_rows`.
5. **`DELETE /v2/jobs/{id}` cancels, but the job stays readable.** It answers `200` with `cancelling`, and a later read shows `cancelled`. Clients that assume `DELETE` removes the resource are misled, and the `409 job_shared` reply leaks that someone else is waiting. *Medium.* Fix: `POST /v2/jobs/{id}/cancel`, or document it.
6. **Anonymous callers never see their quota until they hit a `429`.** Rate-limit headers are sent only on non-public responses, and the headers come from a draft whose status is unverified. *High.* Fix: send `RateLimit` on `429` and `503` and on `/v2`, and pin the draft revision.
7. **Answers by `GET` have side effects and leak questions.** Link unfurlers and crawlers that follow `/v2/answers?q=` trigger model calls and dataset inserts. Questions land in logs, Referer headers and browser history, and the URL length at which a client must switch to `POST` is not stated. *Medium.* Fix: `robots`/`X-Robots-Tag`, `Referrer-Policy`, a stated maximum `q` length, and model work only for callers that pass the limiter's `answer` class.
8. **Edge copies carry the trace id of the origin request that produced them.** On call, a user's report then points at a trace made hours earlier by another caller. *Medium.* Fix: a fresh request id plus an `origin-trace` member.
9. **Data text is not consistently marked as data (F-59).** Journey (e) prints labels in markdown unfenced, `structuredContent` has no fence, and `describe` returns upstream source documentation. *Medium.* Fix: fence every data-derived string in the text, and add `x-untrusted` markers in the schema.
10. **The MCP result shapes drift from the rest of the contract.** The `get_data` `structuredContent` example (`cite`, no `coverage` or `citation`) is not the version brief view, although the contract says it is. The text content is markdown, not the serialised JSON the MCP spec suggests. `get_skill` guides cannot fit 2,000 characters. File links appear elided or relative. *Medium.* Fix: one schema, absolute URLs, and an exemption for guides.
11. **v1 key handling regresses.** v1 accepts `X-API-Key` (`website/src/lib/proxy/apiKey.ts:5`), and v2 drops it. Migrated `dfo_` keys do not match the `dfo_live_` prefix or the `key_` ULID ids. *High.* Fix: accept both headers until v1 removal and document legacy prefixes.
12. **Release ids may run out, and release-scoped caches may churn.** The id grammar `rel-` plus date plus one letter allows 26 releases a day, while the release job ticks every 2 minutes. Each release also resets class R caches and the memo. Release frequency is unmeasured. *Low.* Fix: `rel-YYYYMMDD-NNN`, and measure releases per day.
13. **Dev is an open model endpoint.** Dev is public (ingress all) with an anonymous tier and Gemini, and has no Cloudflare. The client address comes from headers a caller can spoof, and CI runs the quickstart against it. *Medium.* Fix: require a key on dev.
14. **An empty `POST .../versions` is undefined.** The quickstart sends no body. Whether an empty body passes the closed schema, or needs `Content-Length: 0` behind Google's front end, is unspecified. *Low.* Fix: say "the body is empty or `{}`".
15. **The answer cache can serve a relative date past midnight.** "max-age up to the next UTC midnight" still allows `swr=3600` beyond it, so "last year" is served stale on 1 January. *High.* Fix: no SWR on relative-date answers.
16. **Member labels need extra calls.** Members are node ids in the full view, so a 254-member dataset needs six node batch calls for labels. *High.* Fix: labels inline.
17. **Job reads expose what others are building.** Jobs are readable by anyone holding the id, which reveals the dataset another user is building. *Low.* Fix: make jobs readable by their starter and its joiners, or accept and document this.
18. **`PATCH` is underspecified.** The media type is unstated (merge patch handles `null` differently), and `owner: "me"` is a magic value. *Medium.* Fix: declare `application/merge-patch+json`.
19. **CORS is unspecified.** Browser calls carrying `Authorization`, `Prefer`, `If-Match` or `Idempotency-Key` trigger preflights. If the origin reflects `Origin` with `Vary: Origin`, the edge, which ignores `Vary`, caches the wrong `Access-Control-Allow-Origin`. *Medium.* Fix: `Access-Control-Allow-Origin: *` on public reads, an allow-list on writes, and `Access-Control-Max-Age`.
20. **`change` is undefined at zero or negative bases.** As a relative figure it has no meaning when the first value is 0 or negative, and net flows can be negative. *Medium.* Fix: `null` plus an absolute change.
21. **Excel's row limit is not handled.** xlsx for versions over 1,048,576 rows (K-25) is unspecified. *High.* Fix: refuse with `too_many_rows` and action `fix`, pointing to Parquet.
22. **Unknown-`kid` refetches can be abused.** "Reload on an unknown `kid`" lets random-`kid` tokens drive JWKS fetches against the website. *Medium.* Fix: at most one refetch per issuer a minute.
23. **Two MCP URLs are given.** 05 gives `api…/v2/mcp`, 06 gives `mcp…/mcp`, and 07 forwards `/mcp`. *High.* Fix: one canonical URL.
24. **Account deletion is undefined.** What happens to an owner's cards, keys and published pages when the website deletes the account is unspecified. *Medium.* Fix: define it.

---

## Three findings I would refuse to ship with

1. **C1, cache poisoning through `Accept`.** One anonymous request corrupts an immutable URL for a year for every client.
2. **C2, anonymous cost and load amplification.** Model spend has no ceiling, anonymous callers get 2M-row builds, the job cap is shared globally, and IPv6 rotation defeats the limiter.
3. **C4, takedown that does not reach card payloads, derived versions or browser caches.** It is a legal-exposure regression against I-19.

C3 (hosted agents squeezed into one anonymous bucket) is a close fourth, because it breaks the audience the contract names as primary.
