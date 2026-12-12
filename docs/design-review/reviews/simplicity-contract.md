# Simplicity review: `05-target-contract.md`

Reviewer brief: find what is more than the job needs. Correctness is someone else's job. Evidence read: the contract, `02-needs.md`, `03-problems*.md`, `07-migration.md` (sizes only), `evidence/A10`, `A11`, `A12`, `A15`, and a grep of the consumer clones. Effort figures are my estimates [E], in engineer-weeks, against the migration's own 40 to 90 week total.

Setting that drives every call below: ten weeks old, small team, no known outside callers, every consumer repo owned by the same team. Year-one callers are the website (search box, `/s/{id}`, `/embed/{id}`, Library, Graph Explorer), Studio and the public MCP server (both now in-process adapters), and the Python and TypeScript SDKs. Usage that matters: 293 shares and 496 embed views in 90 days (cards are a real product); Graph Explorer 28 page views from 7 visitors in 16 days; no recorded API, SDK or MCP traffic from outside (A15).

## 1. Cut candidates, ranked by saving

| # | Item | Need it claims | Year-one caller | Recommendation | Saved | Lost | Confidence |
|---|---|---|---|---|---|---|---|
| 1 | Routes 18 and 19, release model and checks | N-12, F-65, F-66 | Graph Explorer and its check sheet: 7 visitors in 16 days, ONE staff only | **Defer** out of the public v2 contract. Keep today's routes behind the website as an internal back end until owner question 7 is answered, or an outside data engineer appears | 2 routes, the "POST to `current`" special case, `413 too_many_rows`, origin narrowing, an immutable model document to design and test; 1.5 to 2.5 wk | A public, versioned model read nobody outside ONE has asked for | High |
| 2 | Keys routes 25 to 27, key `usage`, `last_used_at`, user key quota (10 held, 10 a day), `Idempotency-Key` on keys | N-11, F-62 | Website account page only. No outside developer is known | **Defer** self-service until a named outside developer needs a higher rate or writes. Keep key verification for operator-issued keys (the contract already has an operator command for first-party keys). Drop `usage` and `last_used_at`, which make every read a write | 3 routes, the key resource, a quota, the key-side read-write exemption, the usage counter by class; 1.5 to 2 wk of the "access and public host" phase | Self-service for developers who do not exist yet. Note: as written, an anonymous outside MCP agent cannot `chart`, so a few operator-issued keys may be needed early | Medium-high |
| 3 | Two views (`view=brief` and `view=full`) on answers, datasets, versions and nodes | F-56, Q-15 | `brief` is consumed by the MCP adapter, which runs in process. `full` by the website | **Simplify** to one shape per route. Apply the 2,000-character budget in the MCP adapter, where Q-15 measures it. The answer is already 72 fields. The facts block keeps its 10-series cap and `series_total` | A parameter on 8 routes, two schemas per resource, the per-route size test, the `406` rule; about 1.5 wk | Plain-HTTP agents get the full answer (a few KB). No consumer is asking for it smaller | Medium |
| 4 | `text/markdown` representation over HTTP on routes 3, 8 and 10 | N-10, F-56 | None over HTTP. The MCP adapter and the SDK's printed form render in process | **Cut** from HTTP and keep the renderer as an internal function of the MCP adapter. Add a route representation later if a plain-HTTP agent asks | 1 representation on 3 routes, `Vary: Accept` on route 3, the "only JSON is edge-cached, the memo serves the rest" special case, `406` for full+markdown; 0.5 to 1 wk | A curl-friendly summary | High |
| 5 | Job cancel (route 13), `cancelling` and `cancelled` statuses, `409 job_shared`, "credential that started it" | F-14, Q-03 (medium rank) | Nobody named. The MCP tool returns a job id at 25 s and does not cancel. The SDK might on Ctrl-C | **Defer** until builds abandoned by their caller measurably occupy worker slots. Builds are deduplicated, so an abandoned one is mostly wasted CPU, not wrong data | 1 route, 2 statuses, 1 problem code, job ownership (anonymous callers start jobs, so ownership is a new rule), cooperative stop in the build slices; 1 to 1.5 wk | Q-03's "can be cancelled" stays a no. Q-03 is medium rank | High |
| 6 | `Idempotency-Key` on `POST /v2/cards`: 24 h store, RFC 8785 fingerprint, `409 idempotency_key_in_use`, `422 idempotency_key_reused`, an unverified IETF draft | Q-13, F-51 | MCP `chart` and Studio retries | **Simplify**: a create whose owner and canonical body match one made in the last 24 h returns that card. Idempotent by construction, like datasets. No header, no new codes | A header, a table, 2 problem codes, a concurrency rule; about 1 wk | A user cannot deliberately make two identical cards within a day, which nobody wants | Medium |
| 7 | Card list (route 21) filters `published`, `kind`, `source`, `since`, `q`, and the public `published=true` listing | N-15, F-50 | Website "my items". The Library keeps its own topic tables (publishing and topics stay website-owned, A12), so it still filters in its own database | **Simplify** to `owner=me`, newest first, paged. Defer `published` and filters until the Library drops its own table | A public listing across owners (a cache and abuse surface), 5 filter parameters, a `published` field and its semantics; 0.5 to 1 wk | Library continues to read its own table, as today | Medium |
| 8 | `as_of=` on cards | F-46, N-15 | SDK `history` helper (A10 C7). No website screen | **Defer**. `revision=n` plus `created_at` on revisions covers citation. Add when a user asks "what did this show on date D" | A time-travel query that needs each live card's version history per day; 0.5 to 1 wk | The SDK keeps a small revision walk | Medium |
| 9 | Guest-to-user transfer (`PATCH owner:"me"` with a `guest` claim in the user token) | Q-13, Contract point 2 | Website sign-in after a guest Studio session | **Defer**, or do it as a first-party server call at sign-in rather than a public `PATCH` of an ownership field | A token claim, a special case in PATCH, an authorization rule to security-review; about 0.5 wk | Guests who sign in mid-session lose edit rights to earlier cards until it ships (they keep read by id) | Medium |
| 10 | Two token issuers (website and Studio harness) | Q-13 | Studio harness | **Simplify** to one issuer, the website, if the harness can refresh a user's token through the website. Keep two only if it cannot | One trust configuration and key-rotation path | Possibly a refresh hop for long Studio sessions | Low |
| 11 | `RateLimit-Policy` and `RateLimit` headers, syntax redefined from an unverified draft | F-62 | No consumer reads them. Every client already obeys `Retry-After` | **Cut**. Keep `Retry-After` and the problem body on every 429 and 503. Publish limits in `GET /v2` | 2 headers, a private syntax to document and test; about 0.5 wk | Callers cannot see remaining quota before hitting it | High |
| 12 | Rate-limit policy of 4 tiers (anonymous, guest, user, first_party) by 4 classes (answer, build, read, write) | Q-09, F-69 | Limiter only | **Simplify** to anonymous / authenticated / first-party, and to two metered classes: `answer` (model cost) and `build` (worker cost). Reads ride the Cloudflare flood guard and the per-instance concurrency cap | 10 of 16 cells, a guest tier distinct from users, a per-read counter write | Fine-grained fairness nobody has measured a need for | Medium |
| 13 | `text` form of `POST /v2/datasets` | F-08, N-02 | Studio harness stated-scope; MCP `refine` | **Simplify**: move it to `POST /v2/answers` with `base` and `text`. It is an interpretation (a model call) and belongs with interpretation. `POST /v2/datasets` then never calls a model, which is what I-13 promises | One of four body shapes, a model dependency on the datasets route | Nothing | Medium-high |
| 14 | `200` with a `no_data` part and refusal for a failed edit or derive on `POST /v2/datasets` | Q-08 | SDK, MCP | **Simplify**: return the dataset resource on success and a `422` problem with `alternatives` on refusal. Keep `200`-with-refusal for answers only, where multi-part and streaming justify it | A second reason for "200 means maybe"; dataset create returning an answer envelope | One parser for both, which the problem document already gives | Medium-high |
| 15 | Route 8 picks facts JSON, CSV, Parquet, xlsx or markdown by `Accept`, while route 11 picks by `format=` | N-03a | SDK, website, MCP | **Simplify** to `format=` on both (default facts JSON). One mechanism, visible in logs and URLs, no `Vary` | `Vary: Accept` on routes 8 and 10, a second format-selection mechanism | Nothing | High |
| 16 | Five cache classes (I, R, S, P, N) | Q-04 | Edge | **Simplify** to three: immutable; public short (one max-age for release-scoped and dataset-scoped reads, the ETag carries the release where it matters); `no-store` (covers private lists too) | 2 classes in the contract, architecture matrix and CI matrix | Some edge hits between 60 s and 300 s | Medium |
| 17 | `changes` diff in `GET .../versions?since=` | F-23 | SDK refresh | **Cut** the diff object. Keep the list and `since` as a filter. The client compares facts blocks it already has | A diff computation and its schema; about 0.5 wk | `series_changed` count | Medium-high |
| 18 | `Deprecation` (RFC 9745), `Sunset` (RFC 8594), `Link rel=deprecation` on `/api/v1` from day one, six-month removal rule | F-64, Q-06 (medium, "high if third parties exist") | No outside caller is known; the owner moves all first-party consumers | **Simplify** to `oasdiff breaking` in CI plus a changelog. Add the headers when the first outside key is seen in logs | 3 headers, a policy, tests; about 0.25 wk, plus the ongoing habit | Notice to callers who are believed not to exist | High |
| 19 | `layout=wide` on rows | F-16 | None found in sdk, ai or website (grep) | **Defer** | A second column order per format, its tests across 5 formats | A pivot in the client, one line of pandas | High |
| 20 | `Prefer: wait=N` (0 to 60), `Preference-Applied`, `Prefer: respond-async` and `priority=background` | F-60, Q-15 | MCP adapter (in process), SDK, Studio early builds | **Simplify**: a fixed server wait (25 s on route 8, 60 s on the job read); `priority=background` returns `202` at once. One knob for prefetch, not two | Header parsing and echo, a range rule, `respond-async` | Per-call tuning of the wait | Medium |
| 21 | Card image by `Accept: image/png` on route 22 | F-42 | MCP `chart` (in process) | **Simplify** to a separate path, `GET /v2/cards/{id}/image`. Route 22 is edge-cached as S or I but is not in the `Vary: Accept` list, and the contract assumes the edge ignores `Accept`, so JSON and PNG would share one cache entry | A negotiation branch and a caching hazard | Nothing | High |
| 22 | `next` and `alternatives` both on problems, refusals and answers | F-55 | MCP adapter | **Simplify** to one list of ready follow-ups | One field, one concept | Nothing | Medium |
| 23 | `GET /v2/nodes` with four query modes, including `q=` search over model terms | F-34, F-35, F-37, F-65 | `id=`: website info icons. `name=`: SDK `resolve`. `kind=`: sources pages, SDK bulk list. `q=` model-term search: Graph Explorer only | **Defer** `q=` with item 1. Keep the other three. The route still does three jobs by parameter, against the contract's own "one job per route" argument, but splitting would add routes | One search index exposed publicly | Explorer keeps its internal search | Medium |
| 24 | `308` maps for `ops_` and `ocv_` ids | Contract point 4 | Studio card records, website shares | **Cut**: rewrite stored references once in the consumer databases, which the team owns. Keep the `spec_` redirect, which outside citations may hold | A permanent mapping for derived ids | Redirects for derived links pasted outside in the last ten weeks | Low |
| 25 | Nine operations, where `sum` and `ratio` are today's tool-level renames of `compare` and `share` | F-38 | `run_steps` | **Simplify** to seven, with an argument on `compare` and `share` | 2 operations to document and test | Nothing | Low |
| 26 | Job readable 30 days, then `410 job_expired` naming the version | Q-03 | Nobody named | **Simplify**: a 7-day `404`. The version is reachable from the dataset | A status code and a pointer field | Nothing | Low |

Keep, after looking:

| # | Item | Why it earns its weight |
|---|---|---|
| 27 | `GET` and `POST /v2/answers`, JSON and SSE, five events | Q-01 (high) needs the stream. Website search uses it. `POST` carries parts, which MCP `search` sends |
| 28 | `ds_` and `cv_` content-hash ids, identity version 2, published vectors | Q-05 (high). This is the product's promise |
| 29 | Every version kept, `410` with `replaced_by` | Removes pins, tiers and the recovery ladder (A10 C6). Simpler than what it replaces |
| 30 | Facts block stored with each version | Q-15 and N-03b; deletes about 4,500 lines of ai digest code |
| 31 | `POST .../versions` returning rows when quick, else a job | Q-02 (high) asks for one round trip. Worth the 200/201/202 split |
| 32 | `GET /v2/jobs/{id}` with long poll | Replaces three hand-written poll loops (A10 C9, A11 5.2, A12 C8) |
| 33 | Problem documents with `action` (`retry`, `fix`, `stop`) | Q-08 (high); deletes four SDK tables and about 5,000 lines in ai |
| 34 | Derived data is a dataset, with the steps grammar | One identity, version and citation scheme for all data; `run_steps` is Studio's core |
| 35 | Cards with revisions, `If-Match`, owners and the `page` kind with `expand=items` | Shares and embeds are used; `page` replaces today's share-with-slots and gives Q-04 its one-read share page. It removes the website's token and cleanup tables |
| 36 | Seven MCP tools | Same count as today. `refine` replaces `export_data`. `get_data` taking a question overlaps `search` on purpose, for Q-15 |
| 37 | Options under datasets (route 7) | Website picker and Studio place offers call it today |
| 38 | Node describe and members (routes 15, 16) and the bulk indicator list | SDK `lookup`, website sources pages and info icons |
| 39 | `spec_` to `ds_` `308` | Cheap, and protects citations already made |
| 40 | Trace id, `Server-Timing` and one log line per request | Q-12 and Q-14; nothing outside the response shape is added for callers |

Count: 4 cut, 7 defer, 15 simplify, 14 keep. Item 1 also folds route 17 into `GET /v2`.

## 2. Where the contract is too clever

1. **One `POST /v2/datasets`, four bodies, four behaviours.** It stores a definition, applies an edit with no model, reads text with a model, or derives. All four reply with an answer envelope, refusals included, with status `200`. A dataset create should return a dataset or a `422`. Move `text` to answers (items 13, 14).
2. **Content negotiation decides behaviour.** Route 8 returns facts, CSV, Parquet, xlsx or markdown by `Accept`, route 11 uses `format=`, route 3 switches between JSON, markdown and a stream, and route 22 returns a PNG. The edge is said not to vary on `Accept`, so the contract then needs special rules about which representation is cached. Route 22 falls through that gap. Use `format=` and a separate image path (items 15, 21).
3. **A `200` that carries a refusal** outside answers (item 14).
4. **Cancel that works until someone joins.** Whether `DELETE` succeeds depends on who else is waiting, which the caller cannot see. Defer cancel (item 5).
5. **Ownership transfer by `PATCH owner:"me"`** authorised by a claim in a different token. A first-party server step at sign-in is plainer (item 9).
6. **`current` as a release id** that answers `307` on `GET` but runs in place on `POST`. Goes with item 1.
7. **`GET /v2/nodes` doing four jobs by parameter**, with four item shapes, beside a decision record that argues for one job per route (item 23).
8. **Idempotency with three outcomes and an RFC 8785 fingerprint** where body-hash dedupe gives the same protection (item 6).
9. **Rate-limit header syntax redefined in the contract** because the draft is unstable. If the syntax has to be redefined, the header is not worth sending (item 11).

## 3. Too stripped down (callers will rebuild it)

- **A dataset request cannot take names.** A plain-HTTP developer who skips answers must hand-assemble the definition grammar (`identity_version`, `shape`, `slots`, `facets` with null as a binding). That is the "SDK predicts the id" pattern from A10 C3. At least publish a builder in the SDK and a worked example, or accept names in `set`.
- **No list of a card's revisions.** With `as_of` deferred, a client wanting history will probe `revision=1..n`. Add `revisions` (number, time, version) to the card body instead of a route.
- **No batch "latest version" read.** The SDK refresh will loop one `GET` per dataset. Acceptable while lists are short.
- **Website picker loses prefetched options.** The website will fire route 7 in parallel with the answer, which is client logic.

## 4. Minimum viable v2

### Strict: only what the six high scenarios need

Q-01, Q-02, Q-04, Q-05, Q-08 and Q-15. 10 routes and MCP.

| Route | Scenario |
|---|---|
| `GET /v2/openapi.json` | Q-08 (codes declared) |
| `GET /v2/answers?q=` (JSON, SSE) | Q-01, Q-15 |
| `GET /v2/datasets/{id}` | Q-05 |
| `POST /v2/datasets/{id}/versions` | Q-02, Q-15 |
| `GET /v2/datasets/{id}/versions/{cv}` | Q-04, Q-05 |
| `GET .../versions/{cv}/rows?format=` | Q-02, Q-04 |
| `GET /v2/jobs/{id}` | Q-02 (build over the wait) |
| `POST /v2/cards` | Q-04 (card revision to read) |
| `GET /v2/cards/{id}` (`revision=`, `expand=items`) | Q-04 |
| `GET /v2/cards/{id}/image` | Q-15 (`chart`) |
| `POST /v2/mcp` with `search`, `get_data`, `chart`, `describe`, `get_skill` | Q-15 |

This drops refine, compute, discovery and card editing, so it does not keep today's first-party screens working. It shows the floor.

### Practical: the high scenarios plus every first-party screen that exists today

21 routes and MCP (20 if the card image stays inside the MCP adapter), against 27 and MCP.

| Proposed (27) | Minimum viable (20) |
|---|---|
| 1 `GET /v2` | kept, also carries release id, counts, sources and examples (absorbs 17) |
| 2 openapi | kept |
| 3, 4 answers | kept; `POST` also takes `base` + `text` |
| 5 `POST /v2/datasets` | kept with 3 bodies: `definition`, `base`+`set`, `derive`; `422` on refusal |
| 6, 7 dataset, options | kept |
| 8 `POST .../versions` | kept, `format=` not `Accept`, fixed wait |
| 9 version list | kept, no `changes` |
| 10, 11 version, rows | kept, no `layout=wide`, no markdown |
| 12 job read | kept |
| 13 job cancel | deferred |
| 14 to 16 nodes | kept, `q=` deferred |
| 17 to 19 releases, model, checks | 17 folded into `/v2`; 18, 19 deferred to an internal back end |
| 20 to 24 cards | kept; list is `owner=me` only; no `as_of`; image on its own path (counted below) |
| 25 to 27 keys | deferred; operator-issued keys verified |
| | `GET /v2/cards/{id}/image` added (+1) |

Count: 27 − 1 (13) − 3 (17 to 19) − 3 (25 to 27) + 1 (image) = 21. Taking the image back into the MCP adapter only, as today, gives 20.

### Concepts a caller learns

| Proposed (about 30) | Minimum viable (15) |
|---|---|
| Nouns: answer, dataset, version, job, node, card, problem, key, owner, release (10) | answer, dataset, version, job, node, card, problem (7) |
| Two views, markdown representation | none |
| `Prefer: wait`, `respond-async`, `priority=background` | `priority=background` |
| `Idempotency-Key` | none (dedupe by body) |
| Edit forms `set` and `text`, derive steps | `set`, derive steps |
| `If-Match` and revisions, `as_of`, page with `expand` | `If-Match` and revisions, page with `expand` |
| Five cache classes | three |
| Four tiers by four classes, `RateLimit` headers | anonymous or bearer; `Retry-After` |
| Keys and two issuers, guest transfer | bearer token (website-issued or operator key) |
| Deprecation, Sunset, release `current` | none |
| Five SSE events, action vocabulary | five SSE events, action vocabulary |

Saved by the practical cut, all [E]: 6 to 7 routes, about 15 caller-facing concepts, 8 to 13 engineer-weeks, and the security review of key issuance and ownership transfer.

## 5. Surest three cuts

1. **Release model and checks out of the public contract (routes 18, 19), release document folded into `GET /v2` (route 17).** Seven visitors, all ONE staff, and the owner has not ruled that these are public.
2. **Markdown over HTTP and format by `Accept`.** The only markdown consumer runs in process, and `Accept` switching causes the edge-caching special cases, including an unhandled one on route 22.
3. **`RateLimit` headers and the `/api/v1` deprecation header set.** Nobody reads the first, and the second notifies callers believed not to exist. `Retry-After` and `oasdiff` do the real work.

## 6. Three things that are worth their weight

1. **Content-hash identity with every version kept.** It costs a hash and storage of about $12 a month [A], and it removes pins, tiers, the head/latest confusion, the recovery ladder and the second frame store in ai.
2. **The `action` field on every problem.** It is one enum, and it deletes four SDK tables and about 5,000 lines of refusal mapping.
3. **Derived data as a dataset, and the `page` card.** Each folds a separate resource family (analysis recipes and `ops_`, shares with slots) into one that already exists. Both are simplifications, not additions.
