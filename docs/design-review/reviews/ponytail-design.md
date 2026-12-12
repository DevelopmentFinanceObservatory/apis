# Ponytail review of the `/v2` design and its migration

Reviewed: `docs/design-review/05-target-contract.md` (05), `06-target-architecture.md` (06) and `07-migration.md` (07), read against `02-needs*.md`, `03-problems*.md`, `01-current-system.md`, evidence A15, A17, A18 and A19, and `src/datasets_api/doors/pin.py` for one fact. Earlier reviews, proposals and run notes were not read. Labels: [M] measured, from the cited evidence; [E] my estimate; [A] assumed.

**What this design does:** It replaces `/api/v1` (87 public routes, five surfaces, a 6,131-line website gateway) with a 27-route `/v2` built on six concepts, one API service plus one worker, one Postgres database and an edge cache, and moves the MCP tools into the API. The migration runs a four-week latency step on today's contract, then nine phases over about 5 to 10 months [E, 07 §9], with both contracts served by one process until every first-party consumer has moved.

## How the method was translated to a design

Ponytail reviews code in the order correct, safe, holds under load, tested, fast, lean, and climbs a six-rung ladder before accepting new code: (1) does it need to exist, (2) is it already in this codebase, (3) does the standard library or platform do it, (4) does an installed dependency do it, (5) can it be one line, (6) only then the minimum new code. For a design I read "code" as a route, concept, header, table, unit, job, gate or phase. Rung 1 asks whether a stated need or scenario (N-, Q-, F-) requires it. Rung 2 asks whether today's system already has it (a bucket, a door, a job, a table). Rung 3 asks whether Cloud Run, Cloud Tasks, GCS, Cloudflare, Postgres or an HTTP RFC already does it. Rung 4 is a library already in the stack. Rung 5 is one setting or one policy line. The method's rule that a `shortcut:` comment naming its limit is "a decision, not a finding, unless the expected load already crosses it" maps to the documents' reversal conditions: a stated flip with a threshold is left alone unless the evidence already crosses the threshold. "Bug" maps to two documents stating different values, or a stated rule that contradicts a settled owner direction. "Every finding needs a concrete case" is kept: each finding names the section and the situation that goes wrong or costs more.

**Load assumed.** The method judges scale against the real load. A15 shows about 35 to 120 website searches a week, 70 to 330 Studio prompts a week, 17 downloads and 128 shares in the funnel window, 7 Graph Explorer visitors in 16 days, no API, SDK or MCP events, and no known outside caller [M, A15 §4]. Postgres stayed under 15% CPU in 99% of dev minutes [M, A17 §7]. That is well under one origin request a minute on average [E]. Latency is an explicit goal, and latency is not load: mechanisms that cut latency for one user at a time stay; mechanisms sized for many concurrent users are the ones questioned.

## Findings

Numbered across groups. Each has the method's four parts, plus where, type (delete, reuse, platform or standard, do less, defer), what is saved and lost, and confidence.

### Must fix

1. **"Every version is kept" contradicts the owner's settled retention rule** (05 §1 rule 3, §5 Version "Every version is kept", §9 "Every version is kept", journey (h); 06 §5 `frames` bucket "no age rule", §13 family 3, §16 risk 1; 07 §6 row 2, §8 row 2)
   - **What this is:** The design stores every built version for ever in one merged `frames` bucket and promises that every version URL returns the same bytes for ever.
   - **Problem:** The owner now wants data temporary by default and permanent only after an action. Every place above states the opposite, and the design deletes the one mechanism that already does what the owner wants: today's `datasets-working` bucket deletes at 30 days through a GCS lifecycle rule and `datasets-pinned` keeps what the pin door copies into it [M, A17 §3; `src/datasets_api/doors/pin.py:1-26`]. A caller who cites a version under the new rule gets a `410` with no way to say "keep this".
   - **Fix:** Reuse the two existing buckets and their lifecycle rule (rung 2). A version is kept when an owner saves something that names it: a card revision of any kind (a `source` card is a plain citation) or the refresh job for a live card's dataset. The card-create path does one server-side GCS copy of the canonical Parquet and default CSV and sets `kept_at` on the version row. An expired version answers `410 version_expired`, action `fix`, `next` the build request. See "Simplest form of temporary by default" below.
   - **If we skip it:** The contract ships a promise the owner has withdrawn, citations break silently, and the bucket merge and backfill (finding 9) are built for nothing.
   - Type: reuse. Saves: the `frames` merge, the working-bucket backfill, the archive-class flip and its measurement, and the risk row "30-day rule deletes versions during the merge" (07 §10). Loses: anonymous callers cannot make a version permanent. Confidence: high.

2. **The three documents state different values for the same thing** (05 §7 Authentication "at most 10 minutes" against 06 §3 "at most 15 minutes [A]"; 05 §6(d) "checks the job row every 250 ms" against 06 §7 "every 200 ms [A]"; 05 §7 tiers `anonymous, guest, user, first_party` against 06 §3 tiers `anonymous, key, first-party`; 06 §14 "138 plus version 2" identity vectors against 07 §5 and §7 "137")
   - **What this is:** Token lifetime, wait-poll interval, the tier list and the vector count each appear in more than one document.
   - **Problem:** An implementer following 06 issues 15-minute tokens that a verifier following 05 should refuse, and builds a policy file with tiers the contract does not publish in `GET /v2`. This is the P-14 failure the design sets out to end.
   - **Fix:** State each value once, in the contract or in `policy.yaml`, and have the other documents point to it. Delete the copies.
   - **If we skip it:** Two teams build to two numbers and the first token or limiter bug is a spec bug.
   - Type: delete. Saves: one source of truth per value. Loses: nothing. Confidence: high (all four verified by grep).

3. **Anonymous callers can start the largest builds and model-backed edits** (05 §7 Authentication "may call every route except card writes and keys"; 06 §3 "Anonymous tier", §7 Admission ceiling 2,000,000 rows and 800 requests; 06 §16 risk 4)
   - **What this is:** With no credential a caller may `POST .../versions` up to the async ceiling and `POST /v2/datasets` with `text`, which calls the model.
   - **Problem:** One script on a few addresses can hold worker slots for up to 1,500 s each and multiply reads on a mixer that runs one or two instances [M, A17 §3, §7]. At today's load a single such caller is most of the traffic. The design names the risk and plans to measure it after launch.
   - **Fix:** One policy line: anonymous builds are limited to the synchronous estimate (100,000 rows, 40 requests, K-25); larger builds and `text` edits need a sign-in or guest token, which every website and Studio user already has.
   - **If we skip it:** Cost and mixer saturation are discovered in production, after the API becomes public for the first time.
   - Type: do less. Saves: a class of abuse and the "cost per anonymous answer" watch. Loses: an anonymous script cannot fetch 2 million rows without signing in. Confidence: medium.

### Should fix

4. **The limiter writes Postgres on every origin request, reads included** (05 §1 rule 2, §7 "Rate limits and overload", §10 last bullet; 06 §3 Limits row, §5 `access.usage`; coordinator points 05-6, 06-5)
   - **What this is:** One Postgres upsert per origin request counts usage per key or per address digest.
   - **Problem:** It is the reason "reads change nothing" needs a named exception and a special CI exemption, it adds 2 to 5 ms [E, 06 §3] to every request on a design whose goal is latency, and it exists to count usage per key, which finding 6 defers. At under one request a minute there is nothing to coordinate across instances.
   - **Fix:** An in-process token bucket per instance, at the tier rate divided by the instance cap (5), plus the Cloudflare per-IP rule that is already deployed [M, A17 §1] (rung 3). Keep `429` with `Retry-After` and a problem body.
   - **If we skip it:** Every GET pays a database write, and the cleanest rule in the contract carries a permanent exception.
   - Type: platform or standard. Saves: `access.usage`, its 35-day retention, one exemption, a Postgres write per request. Loses: exact global counts across instances; the limit can be exceeded by up to the instance count during scale-out [E]. Confidence: medium-high.

5. **A hand-built scheduler sits on top of Cloud Tasks** (06 §2 worker and queue rows, §7 Admission, Dispatch, Priorities; coordinator points 06-9 and 06-10; 07 §5 phase 1 "queue cap rises from 4 to 16", §8 mixer row)
   - **What this is:** Background jobs wait in the table without a task until a worker slot is free and mixer p95 is under a threshold; a finishing worker dispatches the next; interactive and background caps of 64 and 20; worker concurrency 4 under a byte ledger; 16 concurrent dispatches.
   - **Problem:** This is a scheduler with a feedback loop on another team's service, sized for load that A15 does not show (17 downloads in the funnel window). The 16-way concurrency is also what creates risk 6, the mixer overload the scheduler then has to guard against.
   - **Fix:** Keep today's queue settings (4 dispatches, worker concurrency 1) and, if F-60 background preparation is wanted, a second Cloud Tasks queue with `max_concurrent_dispatches = 1` (rung 3). The queue's own rate limits are the admission control. Keep the job row, lease and fencing, progress, join and cancel, which exist today or are needed by Q-03.
   - **If we skip it:** A component nobody needs at this load has to be built, tested and tuned against a mixer whose capacity this team does not own.
   - Type: platform or standard. Saves: the table-held dispatch loop, the mixer-latency gate, the byte ledger at concurrency 4, two cap settings and their `503`s. Loses: adaptive admission when the mixer slows. Confidence: medium.

6. **API keys are built before any outside caller exists** (05 §4 routes 25 to 27, §5 Key, §7 Idempotency for keys; 06 §3 API key row, §5 `access.key`; 07 §5 phase 4 "Key hashes copied")
   - **What this is:** The API issues, lists, counts and revokes its own keys, with daily issue limits and per-key usage.
   - **Problem:** Reads need no credential, website and Studio users act through issuer tokens, and A15 shows no API caller at all. The only holder of a key would be an outside script, which nobody has found. The design itself plans a step 0 query of the website's key table to find one (07 §4).
   - **Fix:** Rung 1: defer routes 25 to 27 and the `key` concept until that query finds an outside holder. Until then the anonymous tier serves scripts and a signed-in token serves writes.
   - **If we skip it:** Three routes, a table, a secret format and their tests ship for zero callers, and phase 4 carries a key-hash migration.
   - Type: defer. Saves: 3 routes, `access.key`, the key half of the limiter, idempotency on keys, the hash copy. Loses: an outside developer cannot raise their rate or write cards from a script until keys are added. Confidence: medium-high.

7. **Two token issuers where one already exists** (05 §7 Authentication; 06 §3 Issuer token row, §14 Studio harness row "its token issuer and JWKS", §16 risk 12; 07 §5 phase 4)
   - **What this is:** Both the website and the Studio harness sign JWTs and publish key sets the API trusts.
   - **Problem:** Every Studio prompt already passes through the website, which relays it to ai (06 §3 "What the website keeps"). A second issuer doubles key rotation, adds a JWKS to ai and splits the owner namespace that coordinator point 05-3 then has to reconcile.
   - **Fix:** Rung 2: one issuer, the website. The website mints a short-lived token for the user or guest on each relayed Studio turn and the harness forwards it. Harness runs with no user (evals) use the existing service identity.
   - **If we skip it:** Two signing services must stay correct for every write, and an outage of either blocks cards.
   - Type: reuse. Saves: an issuer and JWKS in ai, half of risk 12, one trust entry. Loses: a Studio turn longer than the token lifetime needs a fresh token from the relay [E: turns are bounded at 600 s, A18 §2e, so a 10-minute token covers one]. Confidence: medium.

8. **Two warm instances at a load the design's own reversal already allows one** (06 §2 `api` row and cost table, AD-7; 07 §4 Step 0 row 4)
   - **What this is:** `api` at min 2 with CPU always allocated in prod, and one always-allocated instance in dev so the benchmark matches.
   - **Problem:** AD-7 says "a month with peak concurrency under 10 per instance ... allows min 1". A15's weekly volumes are far below that already [M]. The method treats a stated threshold as a decision unless the load already crosses it; here it does.
   - **Fix:** Rung 5, one setting: prod min 1 with CPU always allocated, startup CPU boost and the `/readyz` startup probe; dev request-based CPU. Flip to 2 when the logged concurrency approaches the AD-7 threshold.
   - **If we skip it:** About $90 to $115 a month in prod and $70 to $90 in dev [E, from 06 §2 prices] buy redundancy for traffic that does not yet exist.
   - Type: do less. Saves: about $160 to $205 a month [E]. Loses: if the one instance dies, requests in flight fail and the replacement starts in 6 to 20 s [E, 06 §9 g]. Confidence: medium.

9. **The migration copies and replays state that the retention rule lets expire** (07 §6 rows 2 and 3, §7 "Content-version equality after the bucket merge", §10 working-bucket risk; 06 §5 buckets)
   - **What this is:** An `admin backfill` copies every working and pinned version into `frames`, and every stored `ops_` recipe is replayed and compared byte for byte so `ocv_` ids can be mapped.
   - **Problem:** Under the owner's rule, working-tier versions and unreferenced derived frames are temporary by definition. Copying them, and first removing the 30-day rule so they survive the copy, preserves exactly what the owner wants to lapse.
   - **Fix:** Migrate only what an owner kept: objects already in `datasets-pinned` and versions or derived frames named by a stored component or share (07 §6 row 4 already enumerates those). Everything else expires on its existing lifecycle. With finding 1, nothing moves between buckets at all.
   - **If we skip it:** A rehearsed bulk copy and a replay of every recipe, with their own risk row, protect data nobody kept.
   - Type: do less. Saves: the backfill, the recipe replay for unreferenced recipes, one gate and one risk. Loses: unreferenced `ocv_` and working ids answer `410` instead of `308` once expired. Confidence: high.

10. **Preview `ds_` ids are invented and then mapped** (07 §5 phase 1 "Ids", phase 2 map rows, coordinator point 07-1)
    - **What this is:** Phase 1 issues preview ids that phase 2 maps to final ids along with `spec_` and `ops_`.
    - **Problem:** 07 says "Nothing outside a conversation stores them". Mapping ids that nothing durable holds adds a third id form to the map and the rehearsal.
    - **Fix:** Delete the mapping of preview ids. They are temporary data under the owner's rule and answer `410` with action `fix` after the switch; or land the identity rule before phase 1 issues any id.
    - **If we skip it:** The map, the rehearsal and the "preview id rule" deletion step carry a form that never needed to persist.
    - Type: delete. Saves: one id form in the map and its tests. Loses: an old Studio conversation from the preview window may show a dead dataset id, which 07 §6 already accepts for ai frames. Confidence: medium.

11. **The migration is sequenced for an unknown installed base the evidence does not show** (07 §5 ordering note "SDK moves ahead of the website", phase 8 preconditions, §6 SDK row "410 ... for 12 months", coordinator point 07-7)
    - **What this is:** SDK 1.0 ships before the website moves "so installed SDKs have the longest window", the gateway lives until phase 8, and `/api/v1` answers `410` for a year after removal.
    - **Problem:** The setting is a small team that owns every consumer repo, with no API, SDK or MCP events recorded [M, A15 §2]. Keeping two contracts and the gateway for 5 to 10 months to protect callers nobody has seen is the largest cost in the plan. The planned key-table query also cannot see anonymous v1 callers, who need no key.
    - **Fix:** Rung 1. In step 0, read 30 days of Cloud Run and website request logs by route and user agent (A15 §8 names where), not only the key table. If they show only first-party clients, move the website and the SDK in parallel, delete each v1 route group and its gateway forwarding as soon as its last first-party caller moves, and keep a catch-all `410` with `action: upgrade` for a short stated period.
    - **If we skip it:** The months of dual running and the twelve-month `410` window are paid for whether or not anyone is on the other end.
    - Type: do less. Saves: months of dual running [E], the 12-month window, the phase 6 before 7 constraint. Loses: protection for an installed SDK user the logs did not catch. Confidence: medium.

12. **A two-week shadow comparison on a platform that sees about 35 searches a week** (07 §7 "Shadow comparison for two weeks")
    - **What this is:** v1 resolves are mirrored to `/v2` and dataset ids compared.
    - **Problem:** Two weeks of today's traffic is roughly 70 to 250 questions [E, A15 §4], fewer than the 645 eligible eval cases the gate already runs through both contracts. The document itself says it cannot show "rare questions in two weeks of a young platform".
    - **Fix:** Delete it. The eval gate through both contracts proves the same thing on more cases.
    - **If we skip it:** Mirroring code, doubled model calls and two weeks on the calendar for a sample smaller than the gate.
    - Type: delete. Saves: a mirror path and its Gemini cost. Loses: a check on real wording outside the corpus. Confidence: medium-high.

13. **Thirteen CI gates, several testing documents or doubling the eval** (06 §4 "CI contracts"; 05 §8)
    - **What this is:** import-linter (three contracts), a custom rule-owner test, `oasdiff`, Schemathesis, GET changes nothing, the cache-header matrix, stream equals buffer over the corpus, brief size, a route budget, API calls per tool call over the corpus, examples against dev, invariant grids, the eval gate.
    - **Problem:** The method asks for one good test per risk. "Stream equals buffer over the eval corpus" runs every case twice through Gemini on a gate that passed 10 of its last 30 runs [M, 07 §9]. The route-budget test checks that a route appears in a document table. The rule-owner test duplicates what an import-linter forbidden contract expresses. "API calls per tool call over the eval corpus" needs live runs to count in-process calls.
    - **Fix:** Build the buffered body by draining the same event generator the stream uses, so equality holds by construction, and keep one test of it. Count calls per tool with a counting fake in a unit test. Delete the route-budget test and the custom rule-owner test in favour of import-linter forbidden contracts. Keep the eval gate, grids, identity vectors, GET changes nothing, cache headers, brief size, examples against dev, and `oasdiff` once `/v2` is stable.
    - **If we skip it:** Slower, flakier merges and a doubled model bill on every gated pull request.
    - Type: delete. Saves: four gates and one full corpus run per gate [E]. Loses: a byte comparison of live stream and buffer on real model output. Confidence: medium.

14. **Observability sized for traffic that would make burn-rate alerts meaningful** (06 §12 Metrics, Latency objectives, Nightly benchmark; 06 §2 dev cost row; 07 §4 "Start the benchmark protocol")
    - **What this is:** OpenTelemetry spans to Cloud Trace beside Langfuse, nine objectives with burn-rate alerts, and a nightly benchmark with a concurrency sweep at 1, 4, 8 and 16 with a 250k build in half the runs, plus a cold-start run.
    - **Problem:** At tens of origin requests a day, a burn-rate alert turns on one or two slow requests [E]. The concurrency sweep tests load that does not exist and is the stated reason for an always-allocated dev instance.
    - **Fix:** Reuse the existing log sink to BigQuery [M, A17 §5]: the one log line per request with stage timings, `traceparent` propagated, `Server-Timing`, and a weekly percentile query against the Q targets. Run the nightly benchmark single-user for the Q-01, Q-02 and Q-15 journeys. Defer burn-rate alerts, span export and the sweep until daily volume can support them.
    - **If we skip it:** Alert noise, a dev bill, and a benchmark that costs Gemini calls nightly to measure contention nobody causes.
    - Type: defer. Saves: about $70 to $90 a month in dev [E], nightly model cost, nine alert policies. Loses: Q-09 "interactive p95 under background saturation" is not measured before it happens. Confidence: medium.

15. **A shared wait poller with a planned LISTEN/NOTIFY upgrade** (06 §7 "Holding `Prefer: wait`", §5 connection budget row "listener for job wake (later)")
    - **What this is:** One poller per instance reads every awaited job every 200 ms and wakes waiters; above 50 queries a second it is replaced by `LISTEN job_done`.
    - **Problem:** At today's load there is rarely more than one waiter. A registry of waiters and an upgrade path are built for hundreds.
    - **Fix:** Each waiting request reads its own job row every 250 ms with a pooled connection it releases between reads, about five lines. Delete the upgrade plan and the listener row.
    - **If we skip it:** A concurrency component with its own wake-latency metric guards a loop of one.
    - Type: do less. Saves: the waiter registry, the upgrade, 5 reserved connections. Loses: at 40 concurrent waiters this is 160 small reads a second per instance [E], still light for Postgres. Confidence: medium-high.

16. **A draft-standard idempotency store where today's mechanism is simpler** (05 §7 Idempotency, statuses `409 idempotency_key_in_use` and `422 idempotency_key_reused`)
    - **What this is:** `Idempotency-Key` with an RFC 8785 body fingerprint kept 24 hours and three outcomes.
    - **Problem:** With keys deferred (finding 6) it protects one write, card create. Today's cards are already idempotent through client-minted ids [M, 02-needs Q-13, A7 5.1]. The header comes from a draft "whose status is unverified" and the contract redefines its behaviour.
    - **Fix:** Reuse the client-minted id: `PUT /v2/cards/{card_id}` with `If-None-Match: *` (RFC 9110). A retry gets `412` and reads the card.
    - **If we skip it:** A store, a fingerprint routine and two problem codes for one route.
    - Type: reuse. Saves: the 24-hour key store and two codes. Loses: server-chosen card ids. Confidence: medium.

17. **Format chosen by `Accept` behind a cache that ignores `Accept`** (05 §7 Views and Caching; 06 §3 Cloudflare cache, §16 risk 9; coordinator point 06-4)
    - **What this is:** Routes 3, 8 and 10 serve JSON, markdown and (route 3) SSE from one URL by `Accept`, and the edge is assumed not to vary on it.
    - **Problem:** Correctness of every markdown and SSE response depends on a Cloudflare rule never caching the wrong body. Route 11 already chooses its format with `format=`, so the contract has two mechanisms for one job.
    - **Fix:** Reuse `format=` for markdown on routes 3, 8 and 10, so the URL is the cache key. Keep SSE on `Accept: text/event-stream`, which browsers send, with the cache rule bypassing it.
    - **If we skip it:** A misconfigured rule serves a cached JSON body to a markdown or MCP reader, and the test of risk 9 is the only guard.
    - Type: reuse. Saves: one negotiation path and most of risk 9. Loses: pure content negotiation on those routes. Confidence: medium.

18. **The orchestration refactor is in this programme though no high scenario needs it** (06 §8 "Refactoring inside, in order" steps 2 to 4; 07 §5 phase 9, §9 "Large, open-ended")
    - **What this is:** A frozen interpretation context, splitting the 207-field `ResolveState`, and a re-keyed model bank.
    - **Problem:** P-12 is ranked medium and none of Q-01, Q-02, Q-04, Q-05, Q-08 or Q-15 depends on it. 07 already puts it last and off the calendar.
    - **Fix:** Defer it out of this design. Keep 06 §8 step 1 (bounded reads, `accepted`, memo), O3 from step 5, and step 3's deletion of the resubmit assemblers, which phase 3 needs.
    - **If we skip it:** An open-ended large item sits in a plan the owner will read as committed.
    - Type: defer. Saves: 8,994 tests in scope stay untouched for now [M, A19 §6b]. Loses: the 56-parameter functions stay. Confidence: high.

### Nice to have

19. **A release resource family for one current release** (05 §4 routes 17 to 19, §5 Release, `current` `307`, `previous`; coordinator point 05-5)
    - **What this is:** Immutable release documents, a model per release, and checks posted to a named release.
    - **Problem:** The stated needs (F-30, F-65, F-66, N-12) are met by the current release; nothing asks to read an old release's model. `/v2` already names the release, and the `current` redirect forces the POST special case in point 05-5. Graph Explorer had 7 visitors in 16 days [M, A15].
    - **Fix:** `GET /v2/model` and `POST /v2/checks`, release-scoped with the release in the ETag, and the release counts in `GET /v2`.
    - **If we skip it:** One route, one redirect rule and one special case more than the need.
    - Type: do less. Saves: one route and the `307` rule. Loses: reading an earlier release's model. Confidence: low-medium.

20. **`POST /v2/answers` duplicates the GET** (05 §4 route 4)
    - **What this is:** A POST for questions split into parts or longer than a URL.
    - **Problem:** Questions are short; parts can be repeated `part=` parameters; the MCP `search` tool calls in process.
    - **Fix:** Delete route 4; accept repeated `part=` on route 3.
    - **If we skip it:** A second, uncacheable entry to the same function.
    - Type: delete. Saves: one route. Loses: questions over about 8 KB [E]. Confidence: medium.

21. **Draft rate-limit headers with self-defined syntax** (05 §7 "Rate limits and overload", journey (i); coordinator point 05-7)
    - **What this is:** `RateLimit-Policy` and `RateLimit` from an IETF draft "whose syntax changed between revisions", defined by the contract itself.
    - **Problem:** F-62 is met by published limits in `GET /v2` and `Retry-After`, which is the standard. Self-defined syntax for a moving draft is a future breaking change.
    - **Fix:** Defer the two headers until the draft is final.
    - **If we skip it:** Clients may parse a syntax that later changes.
    - Type: defer. Saves: two headers and their tests. Loses: clients cannot see remaining quota before a `429`. Confidence: medium.

22. **A `rendering` table for objects the API never writes** (06 §5 `versions` schema)
    - **What this is:** A table mapping `cv_`, format, layout and columns to an object key.
    - **Problem:** The worker writes only the canonical Parquet and the default CSV; everything else is streamed (06 §7 Rendering, AD-11). Both object keys follow from the `cv_`.
    - **Fix:** Delete the table; derive keys by convention (`{cv}/canonical.parquet`, `{cv}/default.csv`).
    - **If we skip it:** A table that can disagree with the bucket.
    - Type: delete. Saves: one table and its writes. Loses: a lookup if AD-11 ever stores more formats. Confidence: low-medium.

**Counts by type:** delete 6 (2, 10, 12, 13, 20, 22); reuse 4 (1, 7, 16, 17); platform or standard 2 (4, 5); do less 6 (3, 8, 9, 11, 15, 19); defer 4 (6, 14, 18, 21). Total 22.

## Where the largest items should have stopped on the ladder

| Item | Where the design went | Rung it should have stopped at | Smallest thing that meets the stated need |
| --- | --- | --- | --- |
| Retention (findings 1, 9) | Rung 6: a new merged bucket, every version kept, archive flip, backfill | Rung 2, reuse: the working bucket's 30-day rule and the pinned bucket exist | Two buckets as they are, one `kept_at` column, one copy in the card-create path, `410 version_expired` naming the rebuild |
| Access (findings 4, 6, 7, 16, 21) | Rung 6: keys, two issuers, a Postgres limiter, draft headers, an idempotency store | Rung 1 for keys and draft headers; rung 2 for one issuer and client-minted ids; rung 3 for the limiter | Anonymous tier plus website-issued JWT for writes; per-instance token bucket plus the deployed Cloudflare rule; `Retry-After` |
| Job machinery (findings 5, 15) | Rung 6: table-held scheduler, mixer gate, shared poller, LISTEN upgrade | Rung 3: Cloud Tasks queues already do dispatch, rate and concurrency | Today's queue and lease, a second queue only if background preparation is wanted, a per-request poll loop |
| Observability and gates (findings 13, 14) | Rung 6: span export, nine burn-rate SLOs, concurrency sweep, thirteen gates | Rung 2: the BigQuery log sink and the eval gate exist; rung 1 for the rest | One log line, `traceparent`, a weekly query, single-user nightly journeys, eight gates |
| Coexistence of two contracts (findings 11, 12) | Rung 6: months of dual running, shadow mirror, twelve-month `410` | Rung 1: no outside caller is known, and logs can confirm it in step 0 | Move each consumer, delete each v1 group as it empties, short catch-all `410` |
| Warm capacity (finding 8) | Two always-allocated instances in prod and one in dev | Rung 5: one setting, min 1 | Min 1, CPU always allocated, startup probe on `/readyz` |

## The smallest design that meets Q-01, Q-02, Q-04, Q-05, Q-08 and Q-15

- **Q-01 interactive answer:** step 0 as written (07 §4): bounded and hedged graph reads with one request budget, the Postgres memo keyed on release and engine build, the `accepted` event, warm-before-ready, CPU always allocated on one instance. Then `GET /v2/answers?q=` so JSON repeats are edge hits.
- **Q-02 small data in one step:** `POST /v2/datasets/{id}/versions` with `Prefer: wait`, head first (O7), the build on the worker through today's queue and lease, the bytes in the response with `Content-Location` to the immutable rows URL.
- **Q-04 cacheable reads:** no GET that builds or moves a pointer; immutable headers and `ETag` on `.../versions/{cv}` and `.../rows`; one Cloudflare rule extended to the `/v2` paths. Unkept versions are still immutable while they live.
- **Q-05 reproducible identity:** identity version 2 with published vectors and the `spec_` to `ds_` map; `cv_` hashes bytes, so a rebuild of unchanged data returns the same id; kept versions stay for ever.
- **Q-08 actionable errors:** one problem type with `code` and `action`, one registry, refusals in a `200` with the same members, a failed job carrying the same problem.
- **Q-15 agent efficiency:** the MCP adapter in process, `get_data` as one answer read plus one version request, facts stored with each version, a 2,000-character brief view and its markdown.

That is 10 routes: `GET /v2`, `GET /v2/openapi.json`, `GET /v2/answers`, `POST /v2/datasets`, `GET /v2/datasets/{id}`, `POST /v2/datasets/{id}/versions`, `GET .../versions/{cv}`, `GET .../versions/{cv}/rows`, `GET /v2/jobs/{id}` and `POST /v2/mcp`. Stores: `dataset`, `id_map`, `version`, `head`, `job`, `memo`, and the two existing buckets. Units: `api`, `worker`, one `release` job, today's queue. No access tables. Options, nodes, cards, cancel and checks serve medium-ranked needs and follow in the order the owner ranks them; cards are the first of these, because they carry the "keep" action.

## Simplest form of "temporary by default, permanent after an action"

Treated as settled. Under the method it is mostly reuse.

1. **Default.** A built version's canonical Parquet and default CSV go to `datasets-working`, whose GCS lifecycle rule deletes at 30 days [M, A17 §3]. No sweep code. Jobs (30 days) and memo rows (7 days) are already temporary in the design.
2. **The action.** An owner saves something that names the version: creating or revising a card whose revision names a `cv_` (a `source` card is a citation with no chart), or the existing refresh job for a dataset a live card draws on. That write does one server-side copy to `datasets-pinned` and sets `version.kept_at`. No new route and no new concept. An SDK `keep()` is a `source` card.
3. **Expiry.** A read of an expired, unkept version answers `410 version_expired`, action `fix`, `next` the build request. Because `cv_` hashes the bytes, a rebuild on unchanged upstream data returns the same id, so most old citations heal with one call.
4. **Edge.** Cap `max-age` on version-addressed URLs at the working lifetime (30 days), or accept that an edge copy of public bytes may outlive the origin copy; takedown purges by tag either way.
5. **Definitions.** `ds_` rows are kilobytes and are the citation key (F-28), so they stay. If the owner means them too, add `expires_at` and let the release job's existing clean-up delete rows no card or kept version references.
6. **What this needs from the documents.** 05 §1 rule 3, §5 Version, §9 and journey (h); 06 §5 buckets and §16 risk 1; 07 §6 rows 2 and 3 and §8 row 2.

What it costs: anonymous callers cannot keep data; a caller who cites without saving a card may meet a `410` later.

## Examined and left alone

- **The MCP adapter inside the API (AD-4) and the deletion of ai's three MCP services** (06 §14, 07 §5 phase 1). The largest deletion in the plan, about 20,000 lines in ai [M, 06 §14], and it is what makes Q-15 one tool call.
- **Bounded, hedged graph reads and one request budget** (06 §8, O1). New code, but it is the measured cause of the Q-01 tail [M, A18 §0].
- **Postgres memo, no Redis (AD-1).** Reuses the existing database, which has headroom [M, A17 §7]. The Redis flip is a stated threshold the load does not cross.
- **One database with six schemas (AD-5) and three caches replacing about 30** (06 §6). Deletion beats addition.
- **Bytes streamed through the API to the edge from one immutable URL (AD-6).** It deletes the Files door, `signBlob` and redirect handling in two repos, and the 307 fallback is a threshold not crossed.
- **Problems with `action`, refusals as a `200` with the same members.** Exactly Q-08, through RFC 9457.
- **Content-addressed `ds_` and `cv_`, identity version 2 and permanent `308`s for `spec_`.** Required by Q-05.
- **The answer GET inserting the datasets it names.** Without it, a `ds_` read from an edge-cached answer could not be resolved; the insert is idempotent and content-addressed.
- **Job lease and fencing, progress, join, cancel with `409 job_shared`.** Lease and fencing exist today (K-16); cancel and join are Q-03.
- **Stored facts per version and the brief view with markdown.** They carry Q-15 and I-43.
- **Static guides (AD-10), committed OpenAPI file, settings cut from 289 to about 40.** All deletions.
- **Rewrite the contract, keep and refactor the core** (07 §1 to §2). The test evidence supports it [E, A19 §6].
- **Step 0 on today's contract** (07 §4). It pays today's callers whatever follows.
- **The `api.` host, NEG and ingress change.** Small by A17 §8; the security posture is already flagged for the owner.
- **One `release` job folding three catalogue jobs and the clean-ups.** Fewer units.
- **Card `as_of=` and revisions.** F-46 is a stated need and append-only revisions make it a query.

## Where the method's bias would give a wrong answer here

- **Identity version 2** is a medium-to-large change to the engine. "Do less" would keep `spec_id`, which rotates on a graph release and fails Q-05 (issue #177). Keep it.
- **Hedging, bounded reads and the early quantity read** add code to the hot path. Cutting them leaves the 21 s p99 [M] and fails Q-01.
- **Warm capacity.** Judged against load alone the method would scale to zero; the latency goal forbids that. Finding 8 stops at one warm instance, not none.
- **Temporary versions.** The method likes deleting stored data, but an expired version a paper cited is a broken Q-05 promise unless keeping is one easy action and the `410` names the rebuild. Finding 1's form depends on both.
- **Deferring keys (finding 6) and shortening coexistence (finding 11)** are right only while no outside caller exists. If the step 0 logs show one, N-11 and Q-06 rise and both findings reverse.
- **Cutting the concurrency sweep (finding 14)** leaves Q-09 unmeasured until real contention appears.
- **The per-instance limiter (finding 4)** can over-admit by up to five times during scale-out; acceptable at this load, wrong once paid tiers exist.
- **Stream equals buffer by construction (finding 13)** trusts that both paths share one generator; if a later change splits them, the dropped corpus comparison was the guard.

Verdict: fix 1, 2 and 3 first, then 4 to 11.
Lean: about 5 routes fewer (4, 17, 25, 26, 27), about 5 tables and stores fewer (`access.key`, `access.usage`, the idempotency store, `rendering`, the merged `frames` bucket), 4 CI gates fewer, one scheduler and one poller fewer, the shadow mirror and two bulk migrations fewer, and about $160 to $205 a month less running cost [E].
Not checked: production request logs (A15 could not read them), whether any key in the website's `apikey` table belongs to an outside caller, Cloudflare's plan features for purge by tag and header-based cache rules, and whether today's card create is client-id idempotent beyond what 02-needs Q-13 states.
